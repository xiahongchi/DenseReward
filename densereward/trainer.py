# coding=utf-8
# Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import pdb
import warnings
import time
import math
# from training.train_utils import get_peft_state_maybe_zero_3, get_peft_state_non_lora_maybe_zero_3
from typing import List, Optional, Dict, Union, Any

import pandas as pd
import safetensors
import numpy as np
import torch
import torch.nn as nn
import datasets
from torch.utils.data import Dataset, DataLoader
from peft import PeftModel
from transformers import Qwen2VLForConditionalGeneration as VisionLanguageGenerator
from transformers import Trainer
from transformers import AutoConfig
from transformers.modeling_utils import PreTrainedModel
from transformers.trainer import TrainerCallback
from transformers.trainer import (
    is_sagemaker_mp_enabled,
    is_peft_available,
    is_datasets_available,
    WEIGHTS_NAME,
    TRAINING_ARGS_NAME,
    SAFE_WEIGHTS_NAME,
    TRAINER_STATE_NAME,
    PREFIX_CHECKPOINT_DIR,
    logger,
    speed_metrics,
    deepspeed_init,
    speed_metrics,
    has_length,
    EvalPrediction,
    EvalLoopContainer,
    PredictionOutput,
    is_torch_xla_available,
    denumpify_detensorize,
    PredictionOutput,
    EvalLoopOutput,
    DistributedTensorGatherer,
    SequentialDistributedSampler,
    nested_concat,
)
from transformers.trainer_callback import TrainerControl, TrainerState

from transformers.trainer_pt_utils import nested_detach, find_batch_size
from transformers.training_args import TrainingArguments
try:
    from trl import RewardTrainer
except ImportError:
    class RewardTrainer:
        """Fallback base class for inference-only VideoReward use."""

        pass
from densereward.utils import get_peft_state_non_lora_maybe_zero_3


if is_torch_xla_available():
    import torch_xla.core.xla_model as xm
else:
    IS_XLA_FSDPV2_POST_2_2 = False

class DenseRewardModel(VisionLanguageGenerator):
    def __init__(self, config, output_dim=4, reward_token="last", special_token_ids=None):
        super().__init__(config)
        # pdb.set_trace()
        self.output_dim = output_dim
        self.rm_head = nn.Linear(config.hidden_size, output_dim, bias=False)
        self.reward_token = reward_token

        self.special_token_ids = special_token_ids
        if self.special_token_ids is not None:
            self.reward_token = "special"

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.FloatTensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        rope_deltas: Optional[torch.LongTensor] = None,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        # pdb.set_trace()
        if inputs_embeds is None:
            #inputs_embeds = self.model.embed_tokens(input_ids)
            inputs_embeds = self.get_input_embeddings()(input_ids)
            if pixel_values is not None:
                pixel_values = pixel_values.type(self.visual.get_dtype())
                image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
                image_mask = (input_ids == self.config.image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

            if pixel_values_videos is not None:
                pixel_values_videos = pixel_values_videos.type(self.visual.get_dtype())
                video_embeds = self.visual(pixel_values_videos, grid_thw=video_grid_thw)
                video_mask = (input_ids == self.config.video_token_id).unsqueeze(-1).expand_as(inputs_embeds)
                video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
                inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

            if attention_mask is not None:
                attention_mask = attention_mask.to(inputs_embeds.device)

        outputs = self.model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0]  # [B, L, D]

        logits = self.rm_head(hidden_states)    # [B, L, N]

        if input_ids is not None:
            batch_size = input_ids.shape[0]
        else:
            batch_size = inputs_embeds.shape[0]

        ## get sequence length
        if self.config.pad_token_id is None and batch_size != 1:
            raise ValueError("Cannot handle batch sizes > 1 if no padding token is defined.")
        if self.config.pad_token_id is None:
            sequence_lengths = -1
        else:
            if input_ids is not None:
                # if no pad token found, use modulo instead of reverse indexing for ONNX compatibility
                sequence_lengths = torch.eq(input_ids, self.config.pad_token_id).int().argmax(-1) - 1
                sequence_lengths = sequence_lengths % input_ids.shape[-1]
                sequence_lengths = sequence_lengths.to(logits.device)
            else:
                sequence_lengths = -1

        ## get the last token's logits
        if self.reward_token == "last":
            pooled_logits = logits[torch.arange(batch_size, device=logits.device), sequence_lengths]
        elif self.reward_token == "mean":
            ## get the mean of all valid tokens' logits
            valid_lengths = torch.clamp(sequence_lengths, min=0, max=logits.size(1) - 1)
            pooled_logits = torch.stack([logits[i, :valid_lengths[i]].mean(dim=0) for i in range(batch_size)])
        elif self.reward_token == "special":
            # special_token_ids = self.tokenizer.convert_tokens_to_ids(self.special_tokens)
            # create a mask for special tokens
            special_token_mask = torch.zeros_like(input_ids, dtype=torch.bool)
            for special_token_id in self.special_token_ids:
                special_token_mask = special_token_mask | (input_ids == special_token_id)
            pooled_logits = logits[special_token_mask, ...]
            pooled_logits = pooled_logits.view(batch_size, 3, -1)   # [B, 3, N] assert 3 attributes
            if self.output_dim == 3:
                pooled_logits = pooled_logits.diagonal(dim1=1, dim2=2)
            pooled_logits = pooled_logits.view(batch_size, -1)

            # pdb.set_trace()
        else:
            raise ValueError("Invalid reward_token")

        return {"logits": pooled_logits}


def _convert_A_B_to_chosen_rejected(rewards_A, rewards_B, scores_A, scores_B, chosen_label, label_dim=None):
    """
    Inputs:
        rewards_A: [B, N]
        rewards_B: [B, N]
        scores_A: [B, N]
        scores_B: [B, N]
        chosen_label: [B, N]
    Outputs:
        rewards_chosen: [B, N]
        rewards_rejected: [B, N]
        scores_chosen: [B, N]
        scores_rejected: [B, N]
        nontied_mask: [B, N] (preference labels that is not tied)
        valid_mask: [B, N]  (all valid labels)
    """
    chosen_mask = (chosen_label == 1)
    # rejected_mask = (chosen_label == -1)
    rejected_mask = (chosen_label != 1)
    if label_dim is not None:
        N = chosen_label.size(1)
        chosen_mask = chosen_mask[:, label_dim].unsqueeze(1).expand(-1, N)
        rejected_mask = rejected_mask[:, label_dim].unsqueeze(1).expand(-1, N)

    rewards_chosen = torch.where(chosen_mask, rewards_A, rewards_B)
    rewards_rejected = torch.where(rejected_mask, rewards_A, rewards_B)
    scores_chosen = torch.where(chosen_mask, scores_A, scores_B)
    scores_rejected = torch.where(rejected_mask, scores_A, scores_B)

    nontied_mask = ((chosen_label == 1) | (chosen_label == -1)).float()
    if label_dim is not None:
        nontied_mask = nontied_mask[:, label_dim].unsqueeze(1).expand(-1, N)

    valid_mask = (chosen_label != 22).float()
    if label_dim is not None:
        valid_mask = valid_mask[:, label_dim].unsqueeze(1).expand(-1, N)
    # rewards_chosen = rewards_chosen * valid_mask
    # rewards_rejected = rewards_rejected * valid_mask

    return rewards_chosen, rewards_rejected, scores_chosen, scores_rejected, nontied_mask, valid_mask


def btt_loss_from_rewards(rewards_A, rewards_B, labels, theta=5.0):
    """Bradley-Terry-with-ties NLL, averaged per dimension then across dimensions."""
    if theta <= 1.0:
        raise ValueError("BTT theta must be greater than 1")
    if rewards_A.shape != rewards_B.shape or rewards_A.shape != labels.shape:
        raise ValueError(
            "BTT rewards and labels must have identical [batch, dimension] shapes"
        )
    delta = rewards_A - rewards_B
    log_theta = math.log(theta)
    log_p_a = nn.functional.logsigmoid(delta - log_theta)
    log_p_b = nn.functional.logsigmoid(-delta - log_theta)
    log_p_same = math.log(theta**2 - 1.0) + log_p_a + log_p_b

    valid = (labels == 1) | (labels == -1) | (labels == 0)
    negative_log_likelihood = torch.where(
        labels == 1,
        -log_p_a,
        torch.where(labels == -1, -log_p_b, -log_p_same),
    )
    valid_float = valid.to(negative_log_likelihood.dtype)
    valid_per_dimension = valid_float.sum(dim=0)
    loss_per_dimension = (negative_log_likelihood * valid_float).sum(dim=0) / (
        valid_per_dimension.clamp_min(1.0)
    )
    usable_dimensions = valid_per_dimension > 0
    if not torch.any(usable_dimensions):
        return (rewards_A.sum() + rewards_B.sum()) * 0.0
    return loss_per_dimension[usable_dimensions].mean()


class PartialEmbeddingUpdateCallback(TrainerCallback):
    """
    Callback to update the embedding of special tokens
    Only the special tokens are updated, the rest of the embeddings are kept fixed
    """
    def __init__(self, special_token_ids):
        super().__init__()
        self.special_token_ids = special_token_ids
        self.orig_embeds_params = None

    def on_train_begin(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        self.orig_embeds_params = model.get_input_embeddings().weight.clone().detach()

    def on_step_end(self, args, state, control, **kwargs):
        # pdb.set_trace()
        model = kwargs.get("model")
        tokenizer = kwargs.get("processing_class") or kwargs.get("tokenizer")
        if tokenizer is None:
            raise RuntimeError("PartialEmbeddingUpdateCallback requires a tokenizer/processing class.")

        embedding_weight = model.get_input_embeddings().weight
        index_no_updates = torch.ones(
            (len(tokenizer),), dtype=torch.bool, device=embedding_weight.device
        )
        index_no_updates[self.special_token_ids] = False
        with torch.no_grad():
            original = self.orig_embeds_params.to(
                device=embedding_weight.device, dtype=embedding_weight.dtype
            )
            embedding_weight[index_no_updates] = original[index_no_updates]



class VideoVLMRewardTrainer(Trainer):
    def __init__(self, loss_type="regular", btt_theta=5.0, enable_noise_in_eval=False, *args, **kwargs):
        # The model is already wrapped with PEFT before trainer construction. Calling
        # TRL's RewardTrainer here would re-process our video-pair dataset as a text
        # chosen/rejected dataset, and its constructor API changes across TRL releases.
        kwargs.pop("peft_config", None)
        super(VideoVLMRewardTrainer, self).__init__(*args, **kwargs)

        self.loss_type = loss_type
        self.btt_theta = btt_theta
        self.enable_noise_in_eval = enable_noise_in_eval
        self.model_accepts_loss_kwargs = False
        self.can_return_loss = True
        self.label_names = []

        self.rewards_chosen_accumulated = []
        self.rewards_rejected_accumulated = []
        self.scores_chosen_accumulated = []
        self.scores_rejected_accumulated = []


    def get_eval_dataloader(self, eval_dataset: Optional[Union[str, Dataset]] = None) -> DataLoader:
        """
        Returns the evaluation [`~torch.utils.data.DataLoader`].

        Subclass and override this method if you want to inject some custom behavior.

        Args:
            eval_dataset (`str` or `torch.utils.data.Dataset`, *optional*):
                If a `str`, will use `self.eval_dataset[eval_dataset]` as the evaluation dataset. If a `Dataset`, will override `self.eval_dataset` and must implement `__len__`. If it is a [`~datasets.Dataset`], columns not accepted by the `model.forward()` method are automatically removed.
        """
        if eval_dataset is None and self.eval_dataset is None:
            raise ValueError("Trainer: evaluation requires an eval_dataset.")

        # If we have persistent workers, don't do a fork bomb especially as eval datasets
        # don't change during training
        dataloader_key = eval_dataset if isinstance(eval_dataset, str) else "eval"
        if (
            hasattr(self, "_eval_dataloaders")
            and dataloader_key in self._eval_dataloaders
            and self.args.dataloader_persistent_workers
        ):
            return self.accelerator.prepare(self._eval_dataloaders[dataloader_key])

        eval_dataset = (
            self.eval_dataset[eval_dataset]
            if isinstance(eval_dataset, str)
            else eval_dataset
            if eval_dataset is not None
            else self.eval_dataset
        )
        data_collator = lambda features: self.data_collator(features, enable_noise=self.enable_noise_in_eval)

        if is_datasets_available() and isinstance(eval_dataset, datasets.Dataset):
            eval_dataset = self._remove_unused_columns(eval_dataset, description="evaluation")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="evaluation")

        dataloader_params = {
            "batch_size": self.args.eval_batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(eval_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_eval_sampler(eval_dataset)
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        # accelerator.free_memory() will destroy the references, so
        # we need to store the non-prepared version
        eval_dataloader = DataLoader(eval_dataset, **dataloader_params)
        if self.args.dataloader_persistent_workers:
            if hasattr(self, "_eval_dataloaders"):
                self._eval_dataloaders[dataloader_key] = eval_dataloader
            else:
                self._eval_dataloaders = {dataloader_key: eval_dataloader}

        return self.accelerator.prepare(eval_dataloader)

    def create_optimizer(self):
        """
        Setup the optimizer.
        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()

        opt_model = self.model

        if self.optimizer is None:
            special_token_embeddings = (
                opt_model.get_input_embeddings().weight
                if self.model.special_token_ids
                else None
            )
            if special_token_embeddings is not None and not special_token_embeddings.requires_grad:
                raise RuntimeError(
                    "Special-token embeddings must be enabled before optimizer creation"
                )

            decay_parameters = self.get_decay_parameter_names(opt_model)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            lr_mapper = {}
            visual_parameters = []
            merger_parameters = []

            if self.args.vision_lr is not None:
                lr_mapper["visual"] = self.args.vision_lr
                visual_parameters = [name for name, _ in opt_model.named_parameters() if "visual" in name and "merger" not in name]
            if self.args.merger_lr is not None:
                lr_mapper["merger"] = self.args.merger_lr
                merger_parameters = [name for name, _ in opt_model.named_parameters() if "merger" in name]

            if len(lr_mapper) > 0:
                special_lr_parameters = merger_parameters + visual_parameters

                optimizer_grouped_parameters = [
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n not in special_lr_parameters and p.requires_grad and p is not special_token_embeddings)],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n not in special_lr_parameters and p.requires_grad and p is not special_token_embeddings)],
                        "weight_decay": 0.0,
                    },
                ]

                if visual_parameters:
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in visual_parameters and p.requires_grad)],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.vision_lr,
                            },
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in visual_parameters and p.requires_grad)],
                                "weight_decay": 0.0,
                                "lr": self.args.vision_lr,
                            },
                        ]
                    )

                if merger_parameters:
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in merger_parameters and p.requires_grad)],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.merger_lr,
                            },
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in merger_parameters and p.requires_grad)],
                                "weight_decay": 0.0,
                                "lr": self.args.merger_lr,
                            },
                        ]
                    )
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and p.requires_grad and p is not special_token_embeddings)],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and p.requires_grad and p is not special_token_embeddings)],
                        "weight_decay": 0.0,
                    },
                ]

            if special_token_embeddings is not None:
                optimizer_grouped_parameters.extend([
                    {
                        "params": [special_token_embeddings],
                        "lr": self.args.special_token_lr or self.args.learning_rate,
                        "weight_decay": 0.0,
                    },
                ])

            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)

            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

        return self.optimizer

    # def training_step(self, model, inputs, num_items_in_batch=None):
    #     pdb.set_trace()
    #     return super(VideoVLMRewardTrainer, self).training_step(model, inputs, num_items_in_batch)

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        **kwargs,
    ):
        rewards_A = model(
            return_dict=True,
            **inputs['A']
        )["logits"]
        rewards_B = model(
            return_dict=True,
            **inputs['B']
        )["logits"]
        # calculate loss, optionally modulate with margin
        # get chosen and rejected rewards from the chosen label
        rewards_chosen, rewards_rejected, scores_chosen, scores_rejected, nontied_mask, valid_mask = _convert_A_B_to_chosen_rejected(
            rewards_A, rewards_B, inputs["A_scores"], inputs["B_scores"], inputs["chosen_label"]
        )
        # pdb.set_trace()
        inputs["margin"] = scores_chosen - scores_rejected

        loss_dict = {}

        if self.loss_type == "bt":
            # Bradley-Terry model
            loss = -nn.functional.logsigmoid(rewards_chosen - rewards_rejected)
            out_mask = nontied_mask
        elif self.loss_type == "margin":
            # Bradley-Terry model with margin
            loss = -nn.functional.logsigmoid(rewards_chosen - rewards_rejected - inputs["margin"])
            out_mask = nontied_mask
        elif self.loss_type == "constant_margin":
            # Bradley-Terry model with constant margin
            loss = -nn.functional.logsigmoid(rewards_chosen - rewards_rejected - 0.57)
            out_mask = nontied_mask
        elif self.loss_type == "scaled":
            # Bradley-Terry model with scaled margin
            loss = (-(inputs["margin"] + 0.0) * nn.functional.logsigmoid(rewards_chosen - rewards_rejected))
            out_mask = nontied_mask
        elif self.loss_type == "reg":
            # regression loss
            rewards = torch.stack([rewards_A, rewards_B], dim=1)
            scores = torch.stack([inputs["A_scores"], inputs["B_scores"]], dim=1)
            out_mask = scores != 0.0
            scores = (scores - 3.0)     # rescale
            # pdb.set_trace()
            loss = nn.functional.mse_loss(rewards, scores, reduction="none")
        elif self.loss_type == "btt":
            loss = btt_loss_from_rewards(
                rewards_A,
                rewards_B,
                inputs["chosen_label"],
                theta=self.btt_theta,
            )
            out_mask = None
        else:
            raise NotImplementedError(f"Loss type {self.loss_type} not implemented.")

        if out_mask is not None:
            loss = (loss * out_mask).mean()
        loss_dict.update({"loss": loss.item()})

        if return_outputs:
            ## return rewards_A/B instead of chosen/rejected
            ## easier to calculate metrics for multi-attribute
            return loss, {
                "rewards_A": rewards_A,
                "rewards_B": rewards_B,
            }
        return loss

    def prediction_step(
        self,
        model,
        inputs,
        prediction_loss_only,
        ignore_keys = None,
    ):
        inputs = self._prepare_inputs(inputs)
        if ignore_keys is None:
            if hasattr(self.model, "config"):
                ignore_keys = getattr(self.model.config, "keys_to_ignore_at_inference", [])
            else:
                ignore_keys = []

        with torch.no_grad():
            loss, logits_dict = self.compute_loss(model, inputs, return_outputs=True)

        if prediction_loss_only:
            return (loss, None, None)
        loss = loss.detach()
        logits = tuple(v for k, v in logits_dict.items() if k not in ignore_keys)
        logits = nested_detach(logits)
        logits = torch.stack(logits).permute(1, 0, 2)   # [B, 2, N]

        labels = inputs["chosen_label"]   # [B, N], values in {-1, 0, 1}

        return loss, logits, labels

    def _save_checkpoint(self, model, trial, metrics=None):

        if isinstance(self.model, PeftModel):
            checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

            if self.hp_search_backend is None and trial is None:
                self.store_flos()

            run_dir = self._get_output_dir(trial=trial)
            output_dir = os.path.join(run_dir, checkpoint_folder)
            os.makedirs(output_dir, exist_ok=True)

            # TODO: Just Temp
            self.save_model(output_dir, _internal_call=True)
            # pdb.set_trace()

            if not self.args.save_full_model:
                non_lora_weights = get_peft_state_non_lora_maybe_zero_3(self.model.named_parameters(), require_grad_only=True)
                if self.args.should_save:
                    torch.save(non_lora_weights, os.path.join(output_dir, "non_lora_state_dict.pth"))
            # safetensors.torch.save(non_lora_weights, os.path.join(output_dir, "non_lora_model.safetensors"))

            if not self.args.save_only_model:
                # Save optimizer and scheduler
                self._save_optimizer_and_scheduler(output_dir)
                # Save RNG state
                self._save_rng_state(output_dir)

        else:
            super()._save_checkpoint(model, trial)


    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        # If we are executing this function, we are the process zero, so we don't check for that.
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Saving model checkpoint to {output_dir}")
        # pdb.set_trace()

        # Transformers 4.57 calls the overridden _save() without a state_dict.
        # Older Trainer versions populated it before entering this method, which
        # is what the reference implementation assumed.  Materialize
        # it here so both versions save the PEFT adapter correctly.
        if state_dict is None:
            state_dict = self.model.state_dict()

        supported_classes = (PreTrainedModel,) if not is_peft_available() else (PreTrainedModel, PeftModel)
        # Save a trained model and configuration using `save_pretrained()`.
        # They can then be reloaded using `from_pretrained()`
        if not isinstance(self.model, supported_classes):
            if state_dict is None:
                state_dict = self.model.state_dict()

            if isinstance(self.accelerator.unwrap_model(self.model), supported_classes):
                self.accelerator.unwrap_model(self.model).save_pretrained(
                    output_dir, state_dict=state_dict, safe_serialization=self.args.save_safetensors
                )
            else:
                logger.info("Trainer.model is not a `PreTrainedModel`, only saving its state dict.")
                if self.args.save_safetensors:
                    safetensors.torch.save_file(
                        state_dict, os.path.join(output_dir, SAFE_WEIGHTS_NAME), metadata={"format": "pt"}
                    )
                else:
                    torch.save(state_dict, os.path.join(output_dir, WEIGHTS_NAME))
        else:
            if not self.args.save_full_model:
                state_dict = {k:v for k, v in state_dict.items() if "wte" not in k}
                self.model.save_pretrained(
                    output_dir, state_dict=state_dict, safe_serialization=self.args.save_safetensors
                )
            else:
                torch.save(state_dict, os.path.join(output_dir, 'model.pth'))

        processing_class = getattr(self, "processing_class", None)
        if processing_class is None:
            processing_class = getattr(self, "tokenizer", None)
        if processing_class is not None:
            os.makedirs(os.path.join(output_dir, "tokenizer"), exist_ok=True)
            processing_class.save_pretrained(os.path.join(output_dir, "tokenizer"))

        # Good practice: save your training arguments together with the trained model
        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))
        # pdb.set_trace()

def _sigmoid_numpy(value):
    value = np.clip(value, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-value))


def btt_three_class_predictions(delta, theta=5.0):
    """Return labels in {-1, 0, 1} by maximizing the three BTT probabilities."""
    log_theta = math.log(theta)
    probability_a = _sigmoid_numpy(delta - log_theta)
    probability_b = _sigmoid_numpy(-delta - log_theta)
    probability_same = (theta**2 - 1.0) * probability_a * probability_b
    probabilities = np.stack([probability_b, probability_same, probability_a], axis=-1)
    return np.asarray([-1, 0, 1], dtype=np.int64)[np.argmax(probabilities, axis=-1)]


def _macro_f1(labels, predictions):
    scores = []
    for target in (-1, 0, 1):
        true_positive = np.sum((labels == target) & (predictions == target))
        false_positive = np.sum((labels != target) & (predictions == target))
        false_negative = np.sum((labels == target) & (predictions != target))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else (2.0 * true_positive) / denominator)
    return float(np.mean(scores))


def compute_multi_attr_accuracy(
    eval_pred,
    metainfo_idxs=None,
    eval_dims=None,
    save_path=None,
    btt_theta=5.0,
) -> Dict[str, float]:
    predictions, labels = eval_pred
    metrics = {}
    for idx, eval_dim in enumerate(eval_dims):
        pred_curr = predictions[:, :, idx]
        label_curr = labels[:, idx]
        delta = pred_curr[:, 0] - pred_curr[:, 1]
        nontied_mask = (label_curr == 1) | (label_curr == -1)
        valid_mask = nontied_mask | (label_curr == 0)

        predicted_nontie = np.where(delta >= 0.0, 1, -1)
        nontie_count = int(np.sum(nontied_mask))
        nontie_accuracy = (
            float(np.mean(predicted_nontie[nontied_mask] == label_curr[nontied_mask]))
            if nontie_count
            else 0.0
        )
        predicted_three_class = btt_three_class_predictions(delta, theta=btt_theta)
        valid_count = int(np.sum(valid_mask))
        three_class_accuracy = (
            float(np.mean(predicted_three_class[valid_mask] == label_curr[valid_mask]))
            if valid_count
            else 0.0
        )
        macro_f1 = (
            _macro_f1(label_curr[valid_mask], predicted_three_class[valid_mask])
            if valid_count
            else 0.0
        )

        rewards_chosen = np.where(label_curr == 1, pred_curr[:, 0], pred_curr[:, 1])
        rewards_rejected = np.where(label_curr == 1, pred_curr[:, 1], pred_curr[:, 0])
        rewards_chosen_avg = (
            float(np.mean(rewards_chosen[nontied_mask])) if nontie_count else 0.0
        )
        rewards_rejected_avg = (
            float(np.mean(rewards_rejected[nontied_mask])) if nontie_count else 0.0
        )

        metrics.update({
            f"pairwise_accuracy_nontie_{eval_dim}": nontie_accuracy,
            f"three_class_accuracy_{eval_dim}": three_class_accuracy,
            f"three_class_macro_f1_{eval_dim}": macro_f1,
            f"nontie_count_{eval_dim}": nontie_count,
            f"valid_count_{eval_dim}": valid_count,
            f"rewards_chosen_avg_{eval_dim}": rewards_chosen_avg,
            f"rewards_rejected_avg_{eval_dim}": rewards_rejected_avg,
        })

    if eval_dims:
        metrics["mean_pairwise_accuracy_nontie"] = float(
            np.mean([metrics[f"pairwise_accuracy_nontie_{dim}"] for dim in eval_dims])
        )
        metrics["mean_three_class_accuracy"] = float(
            np.mean([metrics[f"three_class_accuracy_{dim}"] for dim in eval_dims])
        )
        metrics["mean_three_class_macro_f1"] = float(
            np.mean([metrics[f"three_class_macro_f1_{dim}"] for dim in eval_dims])
        )

    if save_path is not None and metainfo_idxs is not None:
        df = pd.DataFrame(metainfo_idxs, columns=["metainfo_idx"])
        for idx, eval_dim in enumerate(eval_dims):
            rewards_A = predictions[:, 0, idx]
            rewards_B = predictions[:, 1, idx]
            df[f"reward_A_{eval_dim}"] = rewards_A
            df[f"reward_B_{eval_dim}"] = rewards_B

        df.to_csv(save_path, index=False)
        print(f"===> Inference results saved to {save_path}")

    # pdb.set_trace()
    return metrics
