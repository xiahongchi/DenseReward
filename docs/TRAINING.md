# Training

Follow the installation in the [README](../README.md). For the reference training run, download the [pinned base checkpoint](../THIRD_PARTY_NOTICES.md#training-initialization) and the VideoReward initialization.

```bash
hf download KlingTeam/VideoReward model_config.json checkpoint-11352/model.pth \
  --revision 4f26600130683e6f1de9f5d463887f28e8ef995c \
  --local-dir checkpoints/VideoReward
```

Supply training and monitoring CSVs with `prompt`, `path_A`, `path_B`, `VQ`, `MQ`, and `TA`, plus one pair of frame-sampling columns as described below. Use paths relative to `DATA_DIR`. Each preference is `A`, `B`, `same`, or `invalid`.

The Hub metadata supplies video pairs and preference labels. Supply matching prompts from your own records. To use the Hub train or validation pairs, set `DATA_DIR` to the dataset root and map `video_a_file_name` and `video_b_file_name` to `path_A` and `path_B` with the matching `train/` or `validation/` prefix. The ID suffix `w01` through `w05` gives the one-based window number. Use the JSON frame indices `[0, 3, 7, 10, 13, 16, 20, 23]` plus `24 * (window_number - 1)` for both `frame_indices_A` and `frame_indices_B`.

For pairs that are already cut to one-second videos, set `num_frames_A` and `num_frames_B` to `8` for uniform sampling. The reference run used 80 monitoring pairs. The launcher evaluates before training, every 50 steps, and at the end. The reference export used the terminal step 881.

The reference setup uses eight GPUs with FlashAttention 2. Install a compatible FlashAttention 2 build for that setup, or set `DISABLE_FLASH_ATTN2=true` to use PyTorch SDPA. Use `NUM_GPUS` to set the GPU count.

```bash
export BASE_MODEL_DIR=/path/to/pinned-base-checkpoint
export VIDEOREWARD_DIR="$PWD/checkpoints/VideoReward"
export DATA_DIR=/path/to/dataset
export TRAIN_CSV=/path/to/train.csv
export EVAL_CSV=/path/to/monitoring.csv
export OUTPUT_DIR="$PWD/checkpoints/densereward-training"
bash scripts/train_reward_model.sh
```

To score the final export, use `--model-root "$OUTPUT_DIR" --checkpoint-step final`.
