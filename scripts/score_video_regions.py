#!/usr/bin/env python3
"""Score five windows and optional disjoint 2×2 crops of a 121-frame video."""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path


WINDOW_INDICES = (
    (0, 3, 7, 10, 14, 17, 21, 24),
    (25, 28, 32, 35, 38, 41, 45, 48),
    (49, 52, 56, 59, 62, 65, 69, 72),
    (73, 76, 80, 83, 86, 89, 93, 96),
    (97, 100, 104, 107, 110, 113, 117, 120),
)
WHOLE_INDICES = (0, 13, 27, 40, 53, 67, 80, 93, 107, 120)
DIMS = ("VQ", "MQ", "TA")


def crop_boxes(height: int, width: int, layout: str) -> list[tuple[int, int, int, int]]:
    if layout == "none":
        return []
    if layout != "disjoint2x2":
        raise ValueError(f"Unknown crop layout: {layout}")
    if min(height, width) < 2:
        raise ValueError("A 2×2 grid requires at least two pixels per spatial dimension")
    return [
        (row * height // 2, (row + 1) * height // 2,
         col * width // 2, (col + 1) * width // 2)
        for row in range(2) for col in range(2)
    ]


def normalize(raw: dict[str, float], stats: dict) -> dict[str, float]:
    result = {dim: (raw[dim] - stats[dim]["mean"]) / stats[dim]["std"] for dim in DIMS}
    result["Overall"] = sum(result.values()) / len(DIMS)
    return result


def score(model, frames, prompt: str, torch) -> dict[str, float]:
    with torch.inference_mode():
        values = model.reward_from_frames([frames], [prompt], use_norm=False)
    result = {dim: float(values[dim][0].item()) for dim in DIMS}
    result["Overall"] = sum(result.values()) / len(DIMS)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True, help="Released step-881 model directory")
    parser.add_argument("--video", type=Path, required=True, help="121-frame, 24-FPS source MP4")
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--crop-layout", choices=("none", "disjoint2x2"), default="none",
        help="Score windows only or add four disjoint crops on a 2×2 grid.",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), help="Override the device's default precision")
    parser.add_argument(
        "--videoreward-root", type=Path,
        help="Optional VideoReward model directory with checkpoint-11352 for whole-video scoring.",
    )
    args = parser.parse_args()

    import decord
    import torch
    from densereward.inference import VideoVLMRewardInference

    reader = decord.VideoReader(str(args.video))
    if len(reader) != 121 or not math.isclose(reader.get_avg_fps(), 24.0, abs_tol=0.1):
        parser.error(f"Expected 121 frames at 24 FPS, got {len(reader)} frames at {reader.get_avg_fps():g} FPS")
    video = torch.from_numpy(reader.get_batch(list(range(121))).asnumpy()).permute(0, 3, 1, 2)
    height, width = map(int, video.shape[-2:])
    boxes = crop_boxes(height, width, args.crop_layout)
    calibration = json.loads((args.model_root.parent / "calibration.json").read_text())
    window_stats = calibration["generator_posttraining"]
    output: dict = {
        "protocol": "121 frames at 24 FPS; five aligned windows",
        "calibration": "generator_posttraining",
        "crop_layout": args.crop_layout,
        "window_frame_indices": WINDOW_INDICES,
        "whole_frame_indices": WHOLE_INDICES,
        "windows": [],
    }

    dtype = getattr(torch, args.dtype) if args.dtype else None
    with redirect_stdout(sys.stderr):
        model = VideoVLMRewardInference(str(args.model_root), load_from_pretrained_step=881,
                                        device=args.device, dtype=dtype)
    for window_index, indices in enumerate(WINDOW_INDICES):
        frames = video[list(indices)].contiguous()
        raw = score(model, frames, args.prompt, torch)
        entry = {"window_index": window_index, "raw": raw, "calibrated": normalize(raw, window_stats)}
        if boxes:
            entry["crops"] = []
            for crop_index, (top, bottom, left, right) in enumerate(boxes):
                crop = frames[:, :, top:bottom, left:right].contiguous()
                crop_raw = score(model, crop, args.prompt, torch)
                entry["crops"].append({
                    "crop_index": crop_index,
                    "box_top_bottom_left_right": (top, bottom, left, right),
                    "raw": crop_raw,
                    "calibrated": normalize(crop_raw, window_stats),
                })
        output["windows"].append(entry)
    del model
    if args.device == "cuda":
        torch.cuda.empty_cache()

    if args.videoreward_root is not None:
        with redirect_stdout(sys.stderr):
            whole_model = VideoVLMRewardInference(str(args.videoreward_root), load_from_pretrained_step=11352,
                                                 device=args.device, dtype=dtype)
        whole_raw = score(whole_model, video[list(WHOLE_INDICES)].contiguous(), args.prompt, torch)
        whole = normalize(whole_raw, calibration["whole_video_videoreward"])
        window_mean = {
            dim: sum(entry["calibrated"][dim] for entry in output["windows"]) / 5
            for dim in DIMS
        }
        global_scores = {dim: whole[dim] + window_mean[dim] for dim in DIMS}
        global_scores["Overall"] = sum(global_scores.values()) / len(DIMS)
        output["whole_video"] = {"raw": whole_raw, "calibrated": whole}
        output["global_reward"] = global_scores
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
