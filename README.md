# DenseReward

**Improving Video Generation with Learned Dense Rewards**

[Hongchi Xia](https://xiahongchi.github.io/)<sup>1,2*</sup>&nbsp;&nbsp;
[Zhonghao Wang](https://zhonghaowang.com/)<sup>1</sup>&nbsp;&nbsp;
[Xiang Li](https://ryanxli.github.io/)<sup>1</sup>&nbsp;&nbsp;
[Akash Gokul](https://scholar.google.com/citations?user=MYRUJkUAAAAJ&hl=en)<sup>1</sup><br>
[Jinwei Gu](https://www.gujinwei.org/)<sup>1</sup>&nbsp;&nbsp;
[Chen-Hsuan Lin](https://chenhsuanlin.bitbucket.io/)<sup>1</sup>&nbsp;&nbsp;
[Ming-Yu Liu](https://mingyuliu.net/)<sup>1</sup>&nbsp;&nbsp;
[Qianli Ma](https://qianlim.github.io/)<sup>1</sup>

<sup>1</sup>NVIDIA&nbsp;&nbsp;&nbsp;<sup>2</sup>University of Illinois at Urbana-Champaign

<sup>*</sup>Work done during internship at NVIDIA

[Paper](https://arxiv.org/pdf/2612.26930) · [Website](https://xiahongchi.github.io/DenseReward/) · [Model](https://huggingface.co/hongchix/DenseReward) · [Preference Dataset](https://huggingface.co/datasets/hongchix/DenseReward)

## Overview

DenseReward learns regional quality preferences and uses them to guide video post-training. The released reward model scores short windows and spatial crops for visual quality, motion quality, and text alignment.

## Installation

Use Python 3.12. For a CUDA 12.8 setup, install PyTorch and then the remaining dependencies.

```bash
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

For CPU scoring, use the PyTorch CPU wheel index at `https://download.pytorch.org/whl/cpu` and pass `--device cpu`.

## Download

Sign in with `hf auth login` when downloading from a private repository.

```bash
hf download hongchix/DenseReward --local-dir checkpoints/DenseReward
```

## Inference

```bash
PYTHONPATH="$PWD" python scripts/score_window.py \
  --model-root checkpoints/DenseReward/dense_reward_step881 \
  --video /path/to/video.mp4 --prompt "A person folds a paper airplane." --window-index 0
```

The example returns raw scores for the first one-second window of a 24 FPS video. Use the same command for the standalone short windows and spatial crops in the [preference evaluation guide](.agents/skills/densereward/SKILL.md#preference-evaluation).

## Coding Agents

Open this repository in your coding agent and ask it to score a video with DenseReward. The [DenseReward skill](.agents/skills/densereward/SKILL.md) covers setup and scoring. In Codex, you can invoke it with `$densereward`.

## Training

The training entry point is `scripts/train_reward_model.sh`. See [the training guide](docs/TRAINING.md) for the required inputs.

## Citation

If you find our work useful in your research, please consider citing:

```bibtex
@article{xia2026densereward,
  title={Improving Video Generation with Learned Dense Rewards},
  author={Xia, Hongchi and Wang, Zhonghao and Li, Xiang and Gokul, Akash and Gu, Jinwei and Lin, Chen-Hsuan and Liu, Ming-Yu and Ma, Qianli},
  journal={arXiv preprint arXiv:2612.26930},
  year={2026}
}
```

## Acknowledgements

[Third-party notices](THIRD_PARTY_NOTICES.md)
