# Integer arithmetic with LoRA and GRPO

NYU Tandon Deep Learning Project 2, Fall 2026  
Siyuan Wang (sw7090) and Chenxuan Xu (cx2026)

Both models adapt Qwen2.5-0.5B-Instruct on the 1,800 course training expressions. Each model generates one greedy completion per test row. Each directory contains its own final adapter, submission, scripts, logs and results notebook.

| Model | Trainable | SFT | SFT + GRPO | Public | Private |
|---|---:|---:|---:|---:|---:|
| [A · Grid](model_a/) | 540,672 | 294/300 | 295/300 | 0.9833 | 0.97380 |
| [B · Partial products](model_b/) | 921,600 | 296/300 | 297/300 | 0.97222 | 0.98571 |

Siyuan reported Model A scores. Chenxuan submitted only [Model B](model_b/submission.csv), using GRPO round 30. The two submissions are independent. Leaderboard columns show Kaggle scores as reported by each author.

## Reproduce

Obtain the original data ZIP from the course. Use separate CUDA environments for the two directories. Follow the [Model A instructions](model_a/README.md) for the supplied baseline, Grid and controlled variants, or [Model B instructions](model_b/README.md) for the shorter traces. Run `python verify.py` from the repository root to validate saved adapter sizes, file hashes, submission IDs and reported validation counts without a GPU.

The course dataset is excluded. Only the trained updates are distributed. The base model is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Methods follow [Hu et al.](https://arxiv.org/abs/2106.09685) and [Shao et al.](https://arxiv.org/abs/2402.03300). We used the NYU starter kit, OpenAI ChatGPT and Codex for implementation, debugging, analysis and documentation.
