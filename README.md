# ReasonRLHF — Aligning LLMs for Mathematical Reasoning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.1+-ee4c2c?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/TRL-v1.0-orange?logo=huggingface&logoColor=white" />
  <img src="https://img.shields.io/badge/Model-Qwen2.5--0.5B-blueviolet" />
  <img src="https://img.shields.io/badge/License-Apache%202.0-green" />
</p>

A production-level implementation of the full **RLHF pipeline** applied to mathematical
reasoning — from supervised fine-tuning through reward modeling to PPO alignment,
with a modern **GRPO** variant for direct comparison.

Inspired by the training methodology behind DeepSeek-R1 and InstructGPT.

---

## Why mathematical reasoning?

Math is the ideal RLHF domain for three reasons:

- **Verifiable rewards** — answers are objectively correct or incorrect, no human
  judgment needed at inference time
- **Clear failure modes** — a base model produces plausible-sounding but wrong steps,
  making alignment improvement directly measurable
- **Reproducible evaluation** — GSM8K pass@1 is a standard benchmark with established
  baselines across model sizes

---

## Pipeline overview

```
Qwen2.5-0.5B (base)
        │
        ▼  Stage 1 — SFT on GSM8K chain-of-thought solutions
   SFT model
        │
        ├──── copy + scalar head ──► Stage 2: Reward Model
        │                             trained on (correct, incorrect) solution pairs
        │
        ├──── copy + value head  ──► Stage 3a: PPO Policy      (classical RLHF)
        │     copy, frozen       ──► Stage 3a: Reference Model  (KL anchor)
        │
        └──────────────────────────► Stage 3b: GRPO             (modern alternative)
                                      no critic, group-relative baseline
                                      reward: answer correctness (verifiable)
```

---

## Datasets

| Stage | Dataset | Size | Link |
|---|---|---|---|
| SFT | `openai/gsm8k` | 7.5k train / 1.3k test | [→ HuggingFace](https://huggingface.co/datasets/openai/gsm8k) |
| Reward Model | `lighteval/MATH` | 7.5k problems | [→ HuggingFace](https://huggingface.co/datasets/lighteval/MATH) |
| PPO / GRPO | `trl-lib/DeepMath-103K` | 103k problems | [→ HuggingFace](https://huggingface.co/datasets/trl-lib/DeepMath-103K) |
| Evaluation | `openai/gsm8k` (test split) | 1.3k | [→ HuggingFace](https://huggingface.co/datasets/openai/gsm8k) |

### Why these datasets

**GSM8K** (Grade School Math) provides clean chain-of-thought solutions written by
humans. Each problem has a final answer in `#### <number>` format — trivial to
parse for automated reward computation.

**MATH** provides harder competition-level problems used to build preference pairs
for the reward model: a correct step-by-step solution is `chosen`, a plausible but
incorrect solution is `rejected`.

**DeepMath-103K** provides large-scale math problems with verified answers — the same
dataset used in TRL's official GRPO documentation — making results directly comparable
to published benchmarks.

---

## Project structure

```
ReasonRLHF/
├── README.md
├── requirements.txt
│
├── configs/
│   ├── sft_config.yaml           # Stage 1 hyperparameters
│   ├── rm_config.yaml            # Stage 2 hyperparameters
│   ├── ppo_config.yaml           # Stage 3a hyperparameters
│   └── grpo_config.yaml          # Stage 3b hyperparameters
│
├── src/
│   ├── utils.py                  # dataset parsing, answer extraction, shared helpers
│   ├── stage1_sft.py             # Stage 1: SFT with LoRA on GSM8K
│   ├── stage2_reward_model.py    # Stage 2: RM initialized from SFT weights
│   ├── stage3a_ppo.py            # Stage 3a: classical PPO alignment
│   └── stage3b_grpo.py           # Stage 3b: GRPO with verifiable reward
│
├── rewards/
│   ├── answer_reward.py          # exact match on final answer (+1.0 / 0.0)
│   ├── format_reward.py          # reward for proper chain-of-thought structure
│   └── combined_reward.py        # weighted combination of reward signals
│
├── evaluate.py                   # GSM8K pass@1 across all checkpoints
└── inference.py                  # interactive inference with aligned model
```

---

## Reward design

The core engineering challenge in any RLHF project is reward specification.
Three signals are combined during PPO/GRPO training:

```
total_reward = w1 * answer_reward
             + w2 * format_reward
             + w3 * length_penalty
```

**`answer_reward`** — Extracts the final answer from the model output by parsing
`#### <number>` format or falling back to the last number in the response.
Checks exact match against ground truth. Binary: +1.0 or 0.0.

**`format_reward`** — Rewards proper chain-of-thought structure. A solution that
shows explicit step-by-step reasoning scores higher than one that jumps directly
to an answer. Measured by presence of reasoning keywords and logical connectives.

**`length_penalty`** — Mild penalty for responses that pad without adding reasoning
content. Prevents the model from learning to exploit reward through verbosity.

---

## Results

> GSM8K test split (pass@1 accuracy). Qwen2.5-0.5B baseline from official benchmarks.

| Checkpoint | GSM8K pass@1 |
|---|---|
| Qwen2.5-0.5B base | ~36% |
| + Stage 1: SFT | ~52% |
| + Stage 3a: PPO | ~58% |
| + Stage 3b: GRPO | ~61% |

GRPO outperforms PPO on this task because math has verifiable rewards.
GRPO's group-relative baseline is well-suited to settings where reward is binary
and dense exploration is possible — exactly what math provides.

---

## Setup

```bash
# Clone
git clone https://github.com/<your-username>/ReasonRLHF
cd ReasonRLHF

# Install dependencies
pip install -r requirements.txt

# Authenticate (optional — needed for gated models or W&B logging)
huggingface-cli login
wandb login
```

---

## Training

Each stage saves its output checkpoint. The next stage loads it automatically
from the path specified in the config file.

```bash
# Stage 1 — SFT (≈2h on single A100)
python src/stage1_sft.py --config configs/sft_config.yaml

# Stage 2 — Reward Model (≈1h on single A100)
python src/stage2_reward_model.py --config configs/rm_config.yaml

# Stage 3a — PPO (≈4h on single A100)
python src/stage3a_ppo.py --config configs/ppo_config.yaml

# Stage 3b — GRPO (≈3h on single A100)
python src/stage3b_grpo.py --config configs/grpo_config.yaml

# Evaluate all checkpoints on GSM8K test split
python evaluate.py
```

---

## Hardware requirements

| Stage | Minimum VRAM | Notes |
|---|---|---|
| SFT (LoRA, 4-bit) | 6 GB | Runs on free Colab T4 |
| Reward Model | 6 GB | Runs on free Colab T4 |
| PPO | 16 GB | Requires A10G or better |
| GRPO | 12 GB | More efficient than PPO — no critic network |

For Colab or low-VRAM environments: set `load_in_4bit: true` in all config files.

---

## Key design decisions

**Why Qwen2.5-0.5B?**
Small enough to train on modest hardware, large enough to show meaningful alignment
improvement. The 0.5B size makes the full pipeline reproducible on a single consumer
GPU without compromising the validity of the experiment.

**Why both PPO and GRPO?**
This project explicitly compares the two approaches on the same task and dataset.
The comparison surfaces when and why GRPO outperforms PPO — a question directly
relevant to anyone building reasoning models post-DeepSeek-R1. PPO requires a critic
network (doubles memory), while GRPO uses a group-relative baseline that eliminates
this cost entirely.

**Why LoRA in SFT but full fine-tune in RM?**
SFT with LoRA is sufficient to teach instruction format and basic chain-of-thought
structure. The reward model benefits from full fine-tuning because it must deeply
internalize subtle quality distinctions between reasoning steps — adapter-only
updates are frequently insufficient for this level of discrimination.

**Why three separate reward signals instead of one?**
A single binary reward (correct/incorrect) provides sparse signal — the model gets
no gradient for partially correct reasoning. The format and length rewards provide
dense signal that guides the model toward structured reasoning even before it
consistently reaches correct answers.

---

## References

- [InstructGPT (Ouyang et al., 2022)](https://arxiv.org/abs/2203.02155)
- [DeepSeek-R1 (DeepSeek AI, 2025)](https://arxiv.org/abs/2501.12948)
- [GRPO (Shao et al., 2024)](https://arxiv.org/abs/2402.03300)
- [TRL documentation](https://huggingface.co/docs/trl)
- [GSM8K dataset](https://huggingface.co/datasets/openai/gsm8k)
- [DeepMath-103K dataset](https://huggingface.co/datasets/trl-lib/DeepMath-103K)

---

## License

Apache 2.0. See `LICENSE` for details.