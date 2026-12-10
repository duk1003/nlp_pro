"""Apply MMR to the restored data2 10% decision texts."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from qlora_mmr.prepare import main
from qlora_pre_textrank_10pct.prepare import DATA as PRE_TEXTRANK_DATA


if __name__ == "__main__":
    main(output=HERE / "data", input_dir=PRE_TEXTRANK_DATA, description=__doc__)
