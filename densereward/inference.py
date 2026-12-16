import ast
import json
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import pdb
from collections.abc import Mapping
from pathlib import Path
import pandas as pd

import torch
from densereward.vision_process import process_vision_info, process_wanvideo_tensor

from densereward.data import DataConfig
from densereward.utils import ModelConfig, PEFTLoraConfig, TrainingConfig
from densereward.utils import load_model_from_checkpoint
from densereward.train_reward import create_model_and_processor
from densereward.prompt_template import build_prompt

import numpy as np
from PIL import Image
import imageio

def load_configs_from_json(config_path):
    with open(config_path, "r") as f:
        config_dict = json.load(f)

    merged_step = config_dict.get("merged_checkpoint_step")
    if merged_step is not None:
        model_dir = str(Path(config_path).resolve().parent)
        config_dict["model_config"].update(
            model_name_or_path=model_dir, processor_name_or_path=model_dir, local_files_only=True
        )
    else:
        base_model_dir = os.environ.get("DENSEREWARD_BASE_MODEL_DIR") or os.environ.get("DENSEREWARD_QWEN_DIR")
        if base_model_dir:
            config_dict["model_config"].update(
                model_name_or_path=base_model_dir, processor_name_or_path=base_model_dir, local_files_only=True
            )

    del config_dict["data_config"]["meta_data"]
    del config_dict["data_config"]["data_dir"]

    return (
        config_dict["data_config"], merged_step, config_dict["model_config"],
        config_dict["peft_lora_config"], config_dict.get("inference_config"),
    )

class VideoVLMRewardInference():
    def __init__(self, load_from_pretrained, load_from_pretrained_step=-1, device="cuda", dtype=None):
        config_path = os.path.join(load_from_pretrained, "model_config.json")
        data_config, merged_step, model_config, peft_lora_config, inference_config = load_configs_from_json(config_path)
        data_config = DataConfig(**data_config)
        model_config = ModelConfig(**model_config)
        peft_lora_config = PEFTLoraConfig(**peft_lora_config)
        if merged_step is not None:
            if load_from_pretrained_step not in (None, -1, merged_step):
                raise FileNotFoundError(
                    f"Requested checkpoint {load_from_pretrained_step} is not in the merged model at {load_from_pretrained}"
                )
            if peft_lora_config.lora_enable:
                raise ValueError("Merged model configuration must disable adapters")

        use_cpu = torch.device(device).type == "cpu"
        if dtype is None:
            dtype = torch.float32 if use_cpu or merged_step is not None else torch.bfloat16
        model_config.torch_dtype = str(dtype).removeprefix("torch.")
        disable_flash_attn2 = use_cpu or os.environ.get(
            "DENSEREWARD_DISABLE_FLASH_ATTN2", "1"
        ).lower() in {"1", "true", "yes", "on"}

        training_args = TrainingConfig(
            load_from_pretrained=load_from_pretrained,
            load_from_pretrained_step=load_from_pretrained_step,
            gradient_checkpointing=False,
            disable_flash_attn2=disable_flash_attn2,
            use_cpu=use_cpu,
            bf16=True if dtype == torch.bfloat16 else False,
            fp16=True if dtype == torch.float16 else False,
            output_dir="",
        )

        model, processor, peft_config = create_model_and_processor(
            model_config=model_config,
            peft_lora_config=peft_lora_config,
            training_args=training_args,
            require_complete_checkpoint=merged_step is not None,
        )

        self.device = device

        if merged_step is None:
            model, _ = load_model_from_checkpoint(model, load_from_pretrained, load_from_pretrained_step)
        model.eval()

        self.model = model
        self.processor = processor

        self.model.to(self.device)

        self.data_config = data_config

        self.inference_config = inference_config

    def _scores(self, vq, mq, ta, *, use_norm):
        scores = {"VQ": vq, "MQ": mq, "TA": ta}
        if use_norm and self.inference_config is not None:
            for dimension, value in scores.items():
                mean = self.inference_config[f"{dimension}_mean"]
                std = self.inference_config[f"{dimension}_std"]
                scores[dimension] = (value - mean) / std
        scores["Overall"] = (scores["VQ"] + scores["MQ"] + scores["TA"]) / 3
        return scores

    def _pad_sequence(self, sequences, attention_mask, max_len, padding_side='right'):
        """
        Pad the sequences to the maximum length.
        """
        assert padding_side in ['right', 'left']
        if sequences.shape[1] >= max_len:
            return sequences, attention_mask

        pad_len = max_len - sequences.shape[1]
        padding = (0, pad_len) if padding_side == 'right' else (pad_len, 0)

        sequences_padded = torch.nn.functional.pad(sequences, padding, 'constant', self.processor.tokenizer.pad_token_id)
        attention_mask_padded = torch.nn.functional.pad(attention_mask, padding, 'constant', 0)

        return sequences_padded, attention_mask_padded

    def _prepare_input(self, data):
        """
        Prepare `inputs` before feeding them to the model, converting them to tensors if they are not already and
        handling potential state.
        """
        if isinstance(data, Mapping):
            return type(data)({k: self._prepare_input(v) for k, v in data.items()})
        elif isinstance(data, (tuple, list)):
            return type(data)(self._prepare_input(v) for v in data)
        elif isinstance(data, torch.Tensor):
            kwargs = {"device": self.device}
            ## TODO: Maybe need to add dtype
            # if self.is_deepspeed_enabled and (torch.is_floating_point(data) or torch.is_complex(data)):
            #     # NLP models inputs are int/uint and those get adjusted to the right dtype of the
            #     # embedding. Other models such as wav2vec2's inputs are already float and thus
            #     # may need special handling to match the dtypes of the model
            #     kwargs.update({"dtype": self.accelerator.state.deepspeed_plugin.hf_ds_config.dtype()})
            return data.to(**kwargs)
        return data

    def _prepare_inputs(self, inputs):
        """
        Prepare `inputs` before feeding them to the model, converting them to tensors if they are not already and
        handling potential state.
        """
        inputs = self._prepare_input(inputs)
        if len(inputs) == 0:
            raise ValueError
        return inputs

    def prepare_batch_from_frames(self, video_tensors, prompts):
        """
        直接从帧张量准备batch（跳过视频文件加载）
        Args:
            video_tensors: List[torch.Tensor], 每个张量形状为 [T, C, H, W]
            prompts: List[str], 提示文本列表
        """
        # 构建包含视频占位符的文本模板
        chat_data = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": "file://dummy_path"},  # 占位符
                        {"type": "text", "text": build_prompt(prompt, self.data_config.eval_dim, self.data_config.prompt_template_type)},
                    ],
                }
            ] for prompt in prompts
        ]
        processed_videos = []
        # Match the reference resize: dynamic smart_resize bounded by the model's
        # data_config.max_frame_pixels (instead of the legacy fixed 336x588). For our 480x832 gen
        # this resolves to 336x588 (no change); for any other resolution it follows the official
        # aspect-preserving transform.
        _max_px = getattr(self.data_config, "max_frame_pixels", None)
        for tensor in video_tensors:
            # 对每个视频单独处理
            processed = process_wanvideo_tensor(tensor, max_pixels=_max_px)
            processed_videos.append(processed)
        video_tensors = processed_videos  # 保持为列表
        # print(video_tensors[0].shape)
        # print(video_tensors[1].shape)
        # print(video_tensors[2].shape)
        batch = self.processor(
            text=self.processor.apply_chat_template(chat_data, tokenize=False, add_generation_prompt=True),
            images=None,  # 没有图像输入
            videos=video_tensors,  # 直接传入帧张量
            padding=True,
            return_tensors="pt",
            videos_kwargs={"do_rescale": True},  # 确保进行归一化
        )
        return self._prepare_inputs(batch)



    def reward_from_frames(self, video_tensors, prompts, use_norm=True):
        """Score a batch of sampled frame tensors with three heads and their mean."""
        batch = self.prepare_batch_from_frames(video_tensors, prompts)
        rewards = self.model(**batch, return_dict=True)["logits"].float()  # [B, 3]
        return self._scores(rewards[:, 0], rewards[:, 1], rewards[:, 2], use_norm=use_norm)
    def prepare_batch(self, video_paths, prompts, fps=None, num_frames=None, max_pixels=None, video_end=None, video_start=None):
        # The time bounds select a segment before frame sampling.
        if fps is None and num_frames is None:
            fps = self.data_config.fps
            num_frames = self.data_config.num_frames
        max_pixels = self.data_config.max_frame_pixels if max_pixels is None else max_pixels

        if num_frames is None:
            chat_data = [
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                "video": f"file://{video_path}",
                                "max_pixels": max_pixels,
                                "fps": fps,
                                "sample_type": self.data_config.sample_type,
                                "video_end": video_end,
                                "video_start": video_start,
                            },
                            {"type": "text", "text": build_prompt(prompt, self.data_config.eval_dim, self.data_config.prompt_template_type)},
                        ],
                    },
                ] for video_path, prompt in zip(video_paths, prompts)
            ]
        else:
            chat_data = [
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                "video": f"file://{video_path}",
                                "max_pixels": max_pixels,
                                "nframes": num_frames,
                                "sample_type": self.data_config.sample_type,
                                "video_end": video_end,
                                "video_start": video_start,
                            },
                            {"type": "text", "text": build_prompt(prompt, self.data_config.eval_dim, self.data_config.prompt_template_type)},
                        ],
                    },
                ] for video_path, prompt in zip(video_paths, prompts)
            ]
        image_inputs, video_inputs = process_vision_info(chat_data)

        batch = self.processor(
            text=self.processor.apply_chat_template(chat_data, tokenize=False, add_generation_prompt=True),
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            videos_kwargs={"do_rescale": True},
        )
        batch = self._prepare_inputs(batch)
        return batch

    def reward(self, video_paths, prompts, fps=None, num_frames=None, max_pixels=None, use_norm=True, video_end=None, video_start=None):
        """
        Inputs:
            video_paths: List[str], B paths of the videos.
            prompts: List[str], B prompts for the videos.
            fps: Optional sampling rate for the video or segment.
            num_frames: Optional frame count. When neither sampling argument is set, use the model defaults.
            max_pixels: int, maximum pixels of the videos. If None, use the default value in the config.
            use_norm: bool, whether to rescale the output rewards
        Outputs:
            Rewards: List[dict], N + 1 rewards of the B videos.
        """
        assert fps is None or num_frames is None, "fps and num_frames cannot be set at the same time."

        batch = self.prepare_batch(video_paths, prompts, fps, num_frames, max_pixels, video_end=video_end, video_start=video_start)
        rewards = self.model(
            return_dict=True,
            **batch
        )["logits"]

        return [
            self._scores(vq.item(), mq.item(), ta.item(), use_norm=use_norm)
            for vq, mq, ta in rewards
        ]
