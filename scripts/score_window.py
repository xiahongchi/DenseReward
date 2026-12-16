#!/usr/bin/env python3
"""Score one native 24-frame, one-second window with raw DenseReward heads."""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

OFFSETS = (0, 3, 7, 10, 13, 16, 20, 23)


def parse_checkpoint_step(value: str) -> int | str:
    if value == "final":
        return value
    if value.isascii() and value.isdecimal():
        return int(value)
    raise argparse.ArgumentTypeError("expected a nonnegative checkpoint step or 'final'")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--checkpoint-step", type=parse_checkpoint_step, default=881, metavar="STEP",
                        help="Numbered checkpoint step or 'final' (default: 881)")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--window-index", type=int, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), help="Override the device's default precision")
    args = parser.parse_args()
    if args.window_index < 0:
        parser.error("--window-index must be nonnegative")

    import decord
    import torch
    from densereward.inference import VideoVLMRewardInference

    reader = decord.VideoReader(str(args.video))
    if not math.isclose(reader.get_avg_fps(), 24.0, abs_tol=0.1):
        parser.error("Expected a video at 24 FPS")
    indices = [24 * args.window_index + offset for offset in OFFSETS]
    if indices[-1] >= len(reader):
        parser.error("The video does not contain the requested full window")
    frames = torch.from_numpy(reader.get_batch(indices).asnumpy()).permute(0, 3, 1, 2)
    dtype = getattr(torch, args.dtype) if args.dtype else None
    with redirect_stdout(sys.stderr):
        model = VideoVLMRewardInference(str(args.model_root), load_from_pretrained_step=args.checkpoint_step,
                                        device=args.device, dtype=dtype)
    with torch.inference_mode():
        scores = model.reward_from_frames([frames], [args.prompt], use_norm=False)
    output = {key: float(scores[key][0].item()) for key in ("VQ", "MQ", "TA")}
    output["Overall"] = sum(output.values()) / 3.0
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
