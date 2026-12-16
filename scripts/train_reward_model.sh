#!/usr/bin/env bash
set -euo pipefail

# Local paths are deliberate: this script never reads a repository-specific
# cache, credential file, or scheduler configuration.
: "${DATA_DIR:?Set DATA_DIR to the root containing the source MP4s}"
: "${TRAIN_CSV:?Set TRAIN_CSV to the training preference CSV}"
: "${EVAL_CSV:?Set EVAL_CSV to the validation preference CSV}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-${QWEN_DIR:-}}"
: "${BASE_MODEL_DIR:?Set BASE_MODEL_DIR to the pinned base checkpoint}"
: "${VIDEOREWARD_DIR:?Set VIDEOREWARD_DIR to the pinned VideoReward snapshot}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a new writable run directory}"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
code_dir="$(cd -- "$script_dir/.." && pwd -P)"
export PYTHONPATH="$code_dir${PYTHONPATH:+:$PYTHONPATH}"
export FORCE_QWENVL_VIDEO_READER=decord
export DENSEREWARD_DISABLE_TORCHAO=1
export DENSEREWARD_FINAL_EVAL=true
export DENSEREWARD_EVAL_MAX_SAMPLES=0

for input_file in "$TRAIN_CSV" "$EVAL_CSV" "$BASE_MODEL_DIR/config.json" \
  "$VIDEOREWARD_DIR/checkpoint-11352/model.pth"; do
  [[ -f "$input_file" ]] || { echo "Missing input: $input_file" >&2; exit 2; }
done
[[ -d "$DATA_DIR" ]] || { echo "Missing data directory: $DATA_DIR" >&2; exit 2; }
[[ ! -e "$OUTPUT_DIR" ]] || { echo "Output already exists: $OUTPUT_DIR" >&2; exit 2; }

num_gpus="${NUM_GPUS:-8}"
report_to="${REPORT_TO:-none}"
deepspeed_args=()
if [[ "${USE_DEEPSPEED:-0}" == 1 ]]; then
  deepspeed_args=(--deepspeed "$code_dir/configs/zero2.json")
fi

torchrun --nproc_per_node "$num_gpus" -m densereward.train_reward \
  --meta_data "$TRAIN_CSV" \
  --meta_data_test "$EVAL_CSV" \
  --data_dir "$DATA_DIR" \
  --max_length 6144 \
  --eval_dim VQ MQ TA \
  --prompt_template_type detailed_special \
  --fps 2.0 \
  --num_frames 8 \
  --max_frame_pixels 200704 \
  --sample_type uniform \
  --use_tied_data true \
  --model_name_or_path "$BASE_MODEL_DIR" \
  --processor_name_or_path "$BASE_MODEL_DIR" \
  --local_files_only true \
  --output_dim 1 \
  --use_special_tokens true \
  --expected_reward_token_ids 151657 151658 151659 \
  --reward_token special \
  --loss_type btt \
  --btt_theta 5.0 \
  --torch_dtype bfloat16 \
  --freeze_vision_tower true \
  --freeze_llm false \
  --tune_merger true \
  --lora_enable true \
  --vision_lora false \
  --lora_r 64 \
  --lora_alpha 128 \
  --lora_dropout 0.05 \
  --lora_namespan_exclude '["lm_head","rm_head","embed_tokens","visual"]' \
  --lora_task_type CAUSAL_LM \
  --load_from_pretrained "$VIDEOREWARD_DIR" \
  --load_from_pretrained_step 11352 \
  --output_dir "$OUTPUT_DIR" \
  --overwrite_output_dir false \
  --num_train_epochs 1.0 \
  --optim adamw_torch_fused \
  --seed 42 \
  --data_seed 42 \
  --learning_rate 3e-7 \
  --merger_lr 3e-7 \
  --special_token_lr 3e-7 \
  --lr_scheduler_type constant_with_warmup \
  --warmup_ratio 0.05 \
  --weight_decay 0.0 \
  --max_grad_norm 1.0 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --gradient_checkpointing false \
  --bf16 true \
  --tf32 true \
  --disable_flash_attn2 "${DISABLE_FLASH_ATTN2:-false}" \
  --dataloader_num_workers 2 \
  --dataloader_pin_memory true \
  --remove_unused_columns false \
  --conduct_eval true \
  --eval_on_start true \
  --eval_strategy steps \
  --eval_steps 50 \
  --logging_strategy steps \
  --logging_steps 5 \
  --save_strategy steps \
  --save_steps 50 \
  --save_only_model true \
  --save_safetensors true \
  --report_to "$report_to" \
  --ddp_find_unused_parameters false \
  "${deepspeed_args[@]}"
