"""Train Qwen2.5-0.5B QLoRA on inputs selected by weighted TextRank and MMR."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from qlora_mmr.prepare import HYBRID_DATASET_VARIANT
from qlora_mmr.train import main


if __name__ == "__main__":
    main(experiment_dir=HERE, dataset_variant=HYBRID_DATASET_VARIANT, textrank=True, description=__doc__)
