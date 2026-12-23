<div align="center">

# FaithRS

**Hallucination-aware Faithful Reasoning in Remote Sensing**

<p align="center">
  <a href="https://arxiv.org/abs/2610.18369"><img src="https://img.shields.io/badge/arXiv-2610.18369-b31b1b.svg" alt="arXiv"></a>
  <a href="https://aaai.org/"><img src="https://img.shields.io/badge/AAAI-2027-4b44ce.svg" alt="AAAI 2027"></a>
  <a href="https://github.com/MiliLab/FaithRS/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="License"></a>
</p>

<p align="center">
  Yi Liu<sup>1,2,3,4,5</sup>,
  Jing Zhang<sup>1,2,*</sup>,
  Xiang Feng<sup>1</sup>,
  Xiaoyu Tian<sup>7</sup>,
  Haonan Guo<sup>2,6</sup>,
  Di Wang<sup>1,2,3,4,5</sup>,
  Zengmao Wang<sup>1</sup>,
  Bo Du<sup>1,2,3,4,5,*</sup>
</p>

<p align="center">
  <sup>1</sup>School of Computer Science, Wuhan University &nbsp;·&nbsp;
  <sup>2</sup>Zhongguancun Academy<br>
  <sup>3</sup>NERCMS, WHU &nbsp;·&nbsp;
  <sup>4</sup>Institute of AI, WHU &nbsp;·&nbsp;
  <sup>5</sup>Hubei Key Lab of MMNCC, WHU &nbsp;·&nbsp;
  <sup>6</sup>LIESMARS, WHU &nbsp;·&nbsp;
  <sup>7</sup>Chongqing University<br>
  <sup>*</sup>Corresponding authors: <code>jingzhang.cv@gmail.com</code>, <code>dubo@whu.edu.cn</code>
</p>

<p align="center">
  <a href="README_CN.md">简体中文</a> ·
  <a href="PIPELINE.md">Full Pipeline</a> ·
  <a href="docs/method.md">Method Notes</a> ·
  <a href="#citation">Citation</a>
</p>

</div>

---

## News & Release Plan

- **[2026.12]** Accepted to **AAAI 2027**!
- **[2026.10]** Paper available on [arXiv:2610.18369](https://arxiv.org/abs/2610.18369).
- **Release Checklist:**
  - [x] Codebase (data construction, detector & generator training, inference, evaluation)
  - [ ] **SFHD-43K** dataset *(Coming soon)*
  - [ ] **Hallucination Detector** (`Qwen3.5-2B`) checkpoint *(Coming soon)*
  - [ ] **FaithRS** checkpoints (`0.8B`, `4B`, `9B`) *(Coming soon)*

---

## Overview

<img width="1632" height="600" alt="image" src="https://github.com/user-attachments/assets/6747424b-d1d6-4664-ae62-ae38cb44ae4f" />

Overview of the structured fine-grained hallucination diagnosis pipeline.

<img width="1641" height="606" alt="image" src="https://github.com/user-attachments/assets/bbb7a4c7-5910-4c83-b1e2-86c1ca607f15" />

Overviewofthehallucination-awareself-reflectiontrainingframework.

**FaithRS** is a hallucination-aware self-reflection framework for faithful multimodal reasoning in remote sensing:

- **SFHD-43K & Hallucination Detector ($D_\phi$):** A dataset of 43K structured, fine-grained hallucination annotations and a `Qwen3.5-2B` detector trained via two-stage SFT + RL to diagnose hallucination types, causes, and supporting visual evidence.
- **Safe Detector-Guided Corrective Rollout:** A training-time **Safe Gate** selectively retains faithful responses, rewrites hallucinated incorrect responses, and revises only the reasoning chain when the initial answer is already correct.
- **Composite Reward & GSPO:** Jointly optimizes answer accuracy, visual faithfulness, hallucination reduction, format validity, and revision safety (`0.4 / 0.2 / 0.2 / 0.1 / 0.1`). At inference time, FaithRS runs in a **single pass** without invoking the detector or Safe Gate.

<!-- Optional: place framework PNGs in assets/ and uncomment
<p align="center">
  <img src="assets/pipeline.png" width="95%" alt="FaithRS Overview">
</p>
-->

---

## Models & Dataset

| Resource | Base / Scale | Link |
| --- | --- | --- |
| SFHD-43K Dataset | 38,339 SFT / 4,917 RL / 996 Eval | *(Coming soon)* |
| FaithRS-Detector | `Qwen3.5-2B` | *(Coming soon)* |
| FaithRS-0.8B / 4B / 9B | `Qwen3.5-0.8B / 4B / 9B` | *(Coming soon)* |

---

## Repository Structure

```text
faithrs/
├── data/          # SFHD-43K and generator dataset construction
├── rewards/       # Faithfulness scoring, detector inference & Safe Gate rollout
├── training/      # Detector and generator training launchers
├── inference/     # Local/API inference and baseline adapters
├── evaluation/    # Benchmark, detector, and hallucination metrics
├── prompts/       # Reasoning and detector prompt templates
└── config.py      # Path and API configuration
scripts/           # Launch wrappers and source checks
tests/faithrs/     # Lightweight CPU unit tests
swift/             # Bundled ms-swift runtime (Apache-2.0)
docs/              # Method notes and migration map
```

---

## Installation

Use an isolated **Python 3.11** (Linux + CUDA) environment. Install PyTorch/torchvision (and vLLM for RL/inference) for your hardware first, then install `faithrs`:

```bash
git clone https://github.com/MiliLab/FaithRS.git
cd FaithRS
python -m pip install -e .

cp .env.example .env
# Edit paths / API settings in .env, then export:
set -a && source .env && set +a
```

Key environment variables (overrideable via CLI flags): `FAITHRS_DATA_ROOT` (`./data`), `FAITHRS_MODEL_ROOT` (`./models`), `FAITHRS_OUTPUT_ROOT` (`./outputs`), `OPENAI_API_KEY`, `OPENAI_BASE_URL`.

---

## Quick Start

Run any module with `--help` for full arguments, or `--dry-run` to inspect training commands without loading weights. See [PIPELINE.md](PIPELINE.md) for the complete end-to-end workflow.

```bash
# 1. Train Hallucination Detector (short SFT -> full SFT -> RL)
python -m faithrs.training.detector --stage short --model "$FAITHRS_MODEL_ROOT/Qwen/Qwen3.5-2B" --gpus 0,1,2,3
python -m faithrs.training.detector --stage full  --checkpoint "$FAITHRS_OUTPUT_ROOT/detector_short/<ckpt>"
python -m faithrs.training.detector --stage rl    --checkpoint "$FAITHRS_OUTPUT_ROOT/detector_full/<ckpt>"

# 2. Train FaithRS (cold-start SFT -> self-reflection GSPO)
python -m faithrs.training.generator --stage sft --model "$FAITHRS_MODEL_ROOT/Qwen/Qwen3.5-4B"
python -m faithrs.training.generator --stage rl \
  --model "$FAITHRS_MODEL_ROOT/Qwen/Qwen3.5-4B" \
  --checkpoint "$FAITHRS_OUTPUT_ROOT/generator_sft/<ckpt>" \
  --detector "$FAITHRS_OUTPUT_ROOT/detector_rl/<ckpt>" \
  --dataset "$FAITHRS_DATA_ROOT/generator/rl_hard.jsonl" --gpus 0,1,2,3

# 3. Single-pass Inference & Evaluation (tasks: mme_realworld_rs, rsvqa_hr, choice, lhrs)
python -m faithrs.inference.predict --help
python -m faithrs.evaluation.score_benchmarks --help
```

### Sanity Checks (CPU only)

```bash
python scripts/check_source.py
python -m unittest discover -s tests/faithrs -v
```

---

## Citation

```bibtex
@inproceedings{liu2027faithrs,
  title={Hallucination-aware Faithful Reasoning in Remote Sensing},
  author={Liu, Yi and Zhang, Jing and Feng, Xiang and Tian, Xiaoyu and Guo, Haonan and Wang, Di and Wang, Zengmao and Du, Bo},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

---

## License & Acknowledgements

- Released under the [Apache License 2.0](LICENSE).
- The bundled `swift/` runtime is adapted from [ModelScope ms-swift](https://github.com/modelscope/ms-swift); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full provenance and notices.
- Built upon [Qwen3.5](https://qwen.ai/blog?id=qwen3.5) and [GeoLLaVA-8K](https://arxiv.org/abs/2505.21375).
