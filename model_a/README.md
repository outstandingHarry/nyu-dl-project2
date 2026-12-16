# Model A — Grid multiplication

Siyuan Wang (sw7090) · NYU Tandon Deep Learning, Project 2

This folder reproduces the V6 Grid entry. The submitted adapter reached 295/300 on validation and 0.9833 on the public Kaggle leaderboard. The two scores cover different sets of questions. Siyuan reported a private score of 0.97380.

## Reproduce the submission

Start in this folder on a CUDA machine with GPU-enabled PyTorch installed. The original run used a Tesla T4 and FP16. The scripts automatically select BF16 on newer GPUs. Use the course data ZIP to place train.csv, validation.csv, test.csv and sample_submission.csv directly in data/. The first run needs access to Qwen/Qwen2.5-0.5B-Instruct on Hugging Face. PEFT loads the two files in adapter/. The tokenizer comes from the base model.

```bash
python -m pip install -r requirements.txt
python original_reward.py
python baseline.py predict --adapter adapter --data data/test.csv --output reproduced.csv --batch 8
python -c "import csv; read=lambda p:list(csv.reader(open(p))); assert read('submission.csv')==read('reproduced.csv'); print('All rows match')"
```

The original prediction entry point is baseline.py predict. It imports the fixed prompt from reward.py and the parser from original_reward.py. It uses one greedy completion per row with at most 128 new tokens. The training-only target formatter is in warm.py. Keep submission.csv as the archived prediction file. GPU, precision and package changes can affect individual tokens.

## Reproduce the experiments

Run the commands separately. Each creates a new directory under runs/. Pass --output with a fresh directory to repeat a run. The starter command evaluates frozen Qwen and the course GRPO baseline. The grid command trains Model A from the original base, evaluates both SFT epochs and initializes GRPO from the second epoch used in the recorded run.

```bash
python reproduce.py starter
python reproduce.py grid
```

Grid uses rank 8, alpha 16, q_proj and v_proj in all 24 layers, 540,672 trainable parameters, seed 42 and two supervised epochs with batch size 8 and AdamW at 5e-5. The training formatter creates intermediate equations only for the provided training expressions. GRPO uses 120 steps, initial learning rate 8e-6, four completions per prompt, temperature 0.9 and KL coefficient 0.02. The parser awards 1 for a correct answer, 0.1 for a valid wrong integer and 0 for an invalid answer. See results/ for recorded training statistics, logs and per-difficulty counts.

Optional controlled experiments from Table 4 use the same runner and replace the supervised training script.

```bash
python reproduce.py v7_early
python reproduce.py v7_complement
python reproduce.py v8_grid
python reproduce.py v9_grid
```

V7 changes the order of subtraction, V8 triples the loss weight for the final subtraction equation, and V9 subtracts from the last two digits first. The archived result tables include the prior reference row. No variant is ensembled with the final adapter.

## Inspect results without a GPU

Open results.ipynb in this directory. It contains executed analysis of the recorded logs, including the parameter count, validation scores and sampled reward curve. For local execution install matplotlib and a Jupyter kernel. The course data are supplied separately. SHA256SUMS records hashes for the deliverable files.

## Sources and assistance

The NYU Tandon Fall 2026 Deep Learning Project 2 starter kit supplied the baseline scripts, dependency pins, reward and parsing logic. The Grid implementation adapts the starter code. Model: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Methods: [LoRA](https://arxiv.org/abs/2106.09685) and [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300). OpenAI ChatGPT assisted with code generation, debugging, experiment analysis and documentation.
