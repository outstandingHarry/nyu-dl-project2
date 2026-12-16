# Model B · Partial products

Chenxuan Xu (cx2026)

## Greedy inference

Use a CUDA Python environment with PyTorch installed. The recorded Colab Tesla T4 run used torch 2.14.1+cu130 in FP16. Run from this directory with the original course ZIP extracted to `data/`. Keep the reference adapter and submission intact by running in a fresh directory.

```bash
python -m pip install -r requirements.txt
python reward.py
mkdir -p runs/infer
cd runs/infer
cp -r ../../adapter .
cp ../../data/{test,sample_submission}.csv .
python ../../model.py --infer
cmp submission.csv ../../submission.csv
```

The script loads the saved adapter, uses a fixed prompt and allows 88 new tokens. It uses the starter parser. Differences in precision, CUDA kernels or package versions may affect tokens. The training-only formatter is defined after the inference exit.

## Training

From model_b in Bash, use a new folder for each experiment.

```bash
mkdir -p runs/train
cd runs/train
cp ../../data/{train,validation}.csv .
python -u ../../model.py
```

The training script records all validation outputs, selects the first best SFT epoch and saves the first highest-scoring GRPO checkpoint. The recorded selection was epoch 2 then round 30. Run `results.ipynb` from model_b to inspect archived metrics without the course data. The optional `train_colab.ipynb` runs the same pipeline on a fresh GPU runtime and prompts for the course ZIP.

Seed 7123. Rank 10, alpha 20, Q/K/V in all 24 layers. Six SFT epochs at 1e-4 followed by 120 GRPO rounds at 4e-6. Each round samples eight prompts with relative weights 1, 2 and 6 by increasing difficulty and four completions per prompt. Two clipped updates occur only if at least one group has variable reward. Rewards compare final answers with training labels. All 300 frozen outputs failed the parser under this prompt. The report separately presents the course starter baseline.

The implementation uses the NYU starter parser and was developed with OpenAI Codex. See the repository README for sources.
