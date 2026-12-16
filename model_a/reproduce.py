"""Run one experiment from the team report in a new output directory."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VARIANTS = {p.stem: p for p in (ROOT / "experiments").glob("*.py")}
VARIANTS["grid"] = ROOT / "warm.py"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["starter", *VARIANTS])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = args.data.resolve()
    for name in ["train.csv", "validation.csv"]:
        if not (data / name).is_file():
            parser.error(f"Missing {data / name}")
    output = (args.output or ROOT / "runs" / args.method).resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(data / "train.csv", output / "train.csv")
    work = output / "run"
    work.mkdir()

    def run(*cmd):
        subprocess.run([sys.executable, "-u", *map(str, cmd)], cwd=work, check=True)

    def validate(tag, adapter=None):
        command = ["baseline.py", "predict", "--data", data / "validation.csv",
                   "--output", work / f"{tag}.csv"]
        if adapter:
            command.extend(["--adapter", adapter])
        run(*command)

    if args.method == "starter":
        for name in ["baseline.py", "reward.py"]:
            shutil.copy2(ROOT / "starter" / name, work / name)
        validate("frozen")
        run("baseline.py", "train", "--data", "../train.csv", "--steps", 150,
            "--lr", 2e-5, "--rank", 8, "--seed", 42, "--output", "base_run")
        validate("supplied_grpo", "base_run/adapter")
        return

    for name in ["baseline.py", "reward.py", "original_reward.py", "grpo.py"]:
        shutil.copy2(ROOT / name, work / name)
    shutil.copy2(VARIANTS[args.method], work / "warm.py")
    run("warm.py")
    for epoch in ["sft1", "sft2"]:
        validate(epoch, epoch + "/adapter")
    # These are the selected epochs in the archived runs. V9 epoch 2 won 258 to 257.
    run("grpo.py", "train", "--init", "sft2/adapter", "--data", "../train.csv",
        "--steps", 120, "--lr", 8e-6, "--rank", 8, "--seed", 42, "--output", "post")
    validate("grpo", "post/adapter")


if __name__ == "__main__":
    main()
