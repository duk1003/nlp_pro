"""Apply weighted TextRank and MMR to the complete data100 court judgments."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DATASET_VARIANT = "weighted_textrank_mmr_data100"
sys.path.insert(0, str(HERE.parent))

from qlora_textrank_100pct.prepare import main


if __name__ == "__main__":
    main(destination=DATA, dataset_variant=DATASET_VARIANT, default_mmr_lambda=0.8,
         description=__doc__)
