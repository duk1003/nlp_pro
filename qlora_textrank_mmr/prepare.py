"""Apply weighted TextRank and MMR to complete pre-TextRank Qwen inputs."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from qlora_mmr.prepare import main


if __name__ == "__main__":
    main(output=HERE / "data", weighted_textrank=True, description=__doc__)
