"""Restore the complete, cleaned decision texts from the data2 10% bundle."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
BUNDLE = PROJECT / "data2/sft115_10pct_cpt1.8_share"
DATA = HERE / "data"

sys.path.insert(0, str(PROJECT))
from qlora_pre_textrank.prepare import prepare


if __name__ == "__main__":
    prepare(DATA, bundle=BUNDLE)
