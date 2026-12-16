import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from peft import PeftModel
from transformers import Trainer

from densereward.data import DataConfig
from densereward.inference import VideoVLMRewardInference
from densereward.train_reward import create_model_and_processor
from densereward.trainer import VideoVLMRewardTrainer
from densereward.utils import ModelConfig, load_model_from_checkpoint


class InferenceTest(unittest.TestCase):
    def setUp(self):
        self.scorer = VideoVLMRewardInference.__new__(VideoVLMRewardInference)
        self.scorer.model = Mock(return_value={"logits": torch.tensor([[2.0, 5.0, 10.0]])})
        self.scorer.prepare_batch = Mock(return_value={})
        self.scorer.prepare_batch_from_frames = Mock(return_value={})
        self.scorer.inference_config = {
            "VQ_mean": 2.0, "VQ_std": 1.0,
            "MQ_mean": 1.0, "MQ_std": 2.0,
            "TA_mean": 4.0, "TA_std": 3.0,
        }

    def test_raw_and_calibrated_heads_use_mean_overall(self):
        for use_norm, heads in [(False, (2, 5, 10)), (True, (0, 2, 2))]:
            with self.subTest(use_norm=use_norm):
                expected = dict(zip(("VQ", "MQ", "TA"), heads))
                expected["Overall"] = sum(heads) / len(heads)
                by_path, = self.scorer.reward(["clip.mp4"], ["prompt"], use_norm=use_norm)
                by_frame = self.scorer.reward_from_frames([None], ["prompt"], use_norm=use_norm)
                self.assertEqual(by_path, expected)
                for name, value in expected.items():
                    self.assertAlmostEqual(by_frame[name].item(), value, places=6)

    def test_unnormalized_model_scores_frames_with_default_arguments(self):
        self.scorer.inference_config = None
        actual = self.scorer.reward_from_frames([None], ["prompt"])
        self.assertAlmostEqual(actual["Overall"].item(), 17 / 3, places=6)

    def test_explicit_video_sampling_overrides_checkpoint_defaults(self):
        scorer = VideoVLMRewardInference.__new__(VideoVLMRewardInference)
        scorer.data_config = DataConfig(fps=2.0, num_frames=8)
        cases = (
            ({}, "nframes", 8, "fps"),
            ({"num_frames": 6}, "nframes", 6, "fps"),
            ({"fps": 5.0}, "fps", 5.0, "nframes"),
        )
        with patch("densereward.inference.process_vision_info", side_effect=RuntimeError("sampling captured")) as decode:
            for arguments, key, value, absent in cases:
                with self.subTest(arguments=arguments):
                    with self.assertRaisesRegex(RuntimeError, "sampling captured"):
                        scorer.reward(["clip.mp4"], ["prompt"], **arguments)
                    options = decode.call_args.args[0][0][0]["content"][0]
                    self.assertEqual(options[key], value)
                    self.assertNotIn(absent, options)

    def test_explicit_step_cannot_fall_back_to_another_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "checkpoint-900").mkdir()
            with self.assertRaisesRegex(FileNotFoundError, r"checkpoint-881"):
                load_model_from_checkpoint(None, directory, 881)

    def test_explicit_final_checkpoint_uses_final_adapter_and_non_lora_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "checkpoint-900").mkdir()
            final = root / "final_checkpoint"
            with self.assertRaisesRegex(FileNotFoundError, r"final_checkpoint"):
                load_model_from_checkpoint(None, root, "final")

            final.mkdir()
            model = Mock()
            model.state_dict.return_value = {}
            with (
                patch("densereward.utils.safetensors.torch.load_file", return_value={}) as load_adapter,
                patch("densereward.utils.torch.load", return_value={}) as load_weights,
            ):
                loaded, step = load_model_from_checkpoint(model, root, "final")
            self.assertIs(loaded, model)
            self.assertEqual(step, "final")
            load_adapter.assert_called_once_with(str(final / "adapter_model.safetensors"))
            load_weights.assert_called_once_with(final / "non_lora_state_dict.pth", map_location="cpu", weights_only=True)

    def test_shared_processor_uses_model_revision(self):
        config = ModelConfig(
            model_name_or_path="example/base",
            processor_name_or_path="example/base",
            model_revision="pinned-revision",
            local_files_only=False,
        )
        args = SimpleNamespace(gradient_checkpointing=False)
        with patch("densereward.train_reward.AutoProcessor.from_pretrained") as load_processor:
            load_processor.side_effect = RuntimeError("processor call captured")
            with self.assertRaisesRegex(RuntimeError, "processor call captured"):
                create_model_and_processor(config, None, args)
        self.assertEqual(load_processor.call_args.kwargs["revision"], config.model_revision)

    def test_merged_checkpoint_loads_only_the_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / "model_config.json").write_text(json.dumps({
                "merged_checkpoint_step": 881,
                "data_config": {"meta_data": "", "data_dir": ""},
                "model_config": {"local_files_only": True},
                "peft_lora_config": {"lora_enable": False},
            }))
            model = Mock()
            with (
                patch.dict("os.environ", {"DENSEREWARD_BASE_MODEL_DIR": "/unavailable-model"}),
                patch("densereward.inference.create_model_and_processor", return_value=(model, None, None)) as load,
                patch("densereward.inference.load_model_from_checkpoint") as load_adapter,
            ):
                scorer = VideoVLMRewardInference(root, 881, device="cpu")
                self.assertIs(scorer.model, model)
                self.assertEqual(load.call_args.kwargs["model_config"].model_name_or_path, str(root))
                self.assertEqual(load.call_args.kwargs["model_config"].processor_name_or_path, str(root))
                self.assertTrue(load.call_args.kwargs["require_complete_checkpoint"])
                load_adapter.assert_not_called()
                with self.assertRaisesRegex(FileNotFoundError, "checkpoint 900"):
                    VideoVLMRewardInference(root, 900, device="cpu")
                self.assertEqual(load.call_count, 1)


class CheckpointSaveTest(unittest.TestCase):
    def test_only_writer_saves_non_lora_weights(self):
        trainer = VideoVLMRewardTrainer.__new__(VideoVLMRewardTrainer)
        trainer.model = Mock(spec=PeftModel)
        trainer.args = SimpleNamespace(save_full_model=False, save_only_model=True, should_save=False)
        trainer.state = SimpleNamespace(global_step=50)
        trainer.hp_search_backend = None
        trainer.store_flos = Mock()
        trainer.save_model = Mock()
        weights = {"rm_head.weight": torch.ones(1)}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("densereward.trainer.get_peft_state_non_lora_maybe_zero_3", return_value=weights) as gather,
            patch("densereward.trainer.torch.save") as save,
        ):
            trainer._get_output_dir = Mock(return_value=directory)
            trainer._save_checkpoint(trainer.model, None)
            gather.assert_called_once()
            save.assert_not_called()
            trainer.args.should_save = True
            trainer._save_checkpoint(trainer.model, None)
            self.assertEqual(gather.call_count, 2)
            save.assert_called_once_with(weights, str(Path(directory) / "checkpoint-50/non_lora_state_dict.pth"))

    def test_non_peft_model_uses_trainer_checkpoint_writer(self):
        trainer = VideoVLMRewardTrainer.__new__(VideoVLMRewardTrainer)
        trainer.model = Mock()
        with patch.object(Trainer, "_save_checkpoint", autospec=True) as save:
            trainer._save_checkpoint(trainer.model, None)
        save.assert_called_once_with(trainer, trainer.model, None)


if __name__ == "__main__":
    unittest.main()
