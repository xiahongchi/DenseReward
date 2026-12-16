---
name: densereward
description: Score videos with the released DenseReward model. Use for scoring short windows or spatial crops and for integrating DenseReward into a video evaluation workflow.
---

# Score videos with DenseReward

Run commands from the repository root. Use the video's generation prompt or the caption supplied by the user. Follow the [installation instructions](../../../README.md#installation) if the environment needs setup. The examples use CPU. Use `--device cuda` when CUDA is available.

## Model

Reuse a local DenseReward snapshot if available. To download the complete checkpoint, use the steps in the [README](../../../README.md#download).

```bash
hf download hongchix/DenseReward --local-dir checkpoints/DenseReward
```

Pass the `dense_reward_step881` subdirectory as `--model-root`. Keep `calibration.json` in its parent directory for regional scoring.

## Preference evaluation

Use `score_window.py` for short-window and spatial-crop preference evaluation. Each standalone evaluation clip contains 24 frames at 24 FPS. Spatial-crop pairs use matching cells of a disjoint 2×2 grid. Score each clip with `--window-index 0` and a supplied caption. The script returns raw scores.

For validation IDs ending in `w01` through `w05`, use window indices `0` through `4`.

```bash
PYTHONPATH="$PWD" python scripts/score_window.py \
  --model-root checkpoints/DenseReward/dense_reward_step881 \
  --video /path/to/clip.mp4 --prompt "A person folds a paper airplane." \
  --window-index 0 --device cpu
```

## Generator regional scoring

For the generator's 121-frame video layout at 24 FPS, use `score_video_regions.py` with `--crop-layout disjoint2x2`. This scores four disjoint crops per window on a 2×2 grid. The output includes raw scores, scores calibrated for generator post-training, and the crop coordinates.

```bash
PYTHONPATH="$PWD" python scripts/score_video_regions.py \
  --model-root checkpoints/DenseReward/dense_reward_step881 \
  --video /path/to/clip.mp4 --prompt "A person folds a paper airplane." \
  --crop-layout disjoint2x2 --device cpu
```

## Results and integration

`VQ` measures visual quality, `MQ` motion quality, and `TA` alignment to the supplied caption. `Overall` is their arithmetic mean. Report the scored window or crop and label the results as raw or calibrated. Use the same scoring script, layout, and calibration across a comparison.

For repeated scoring in Python, load `densereward.inference.VideoVLMRewardInference` once. Follow the frame selection in the corresponding script to obtain `frames` as a `[T, C, H, W]` uint8 RGB tensor. Inside `torch.inference_mode()`, call `scorer.reward_from_frames([frames], [prompt], use_norm=False)` to match the raw CLI scores. Each score tensor contains one value per input.
