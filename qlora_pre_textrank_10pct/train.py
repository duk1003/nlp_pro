"""Inspect or train Qwen2.5-0.5B QLoRA on the restored data2 10% decision texts."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = HERE / "data"

sys.path.insert(0, str(PROJECT))
from qlora_pre_textrank.train import main


if __name__ == "__main__":
    main(data_dir=DATA, experiment_dir=HERE, description=__doc__,
         default_gradient_accumulation=2, default_eval_steps=300)
