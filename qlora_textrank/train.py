"""Run the shared QLoRA recipe with the packaged TextRank chat inputs."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
BUNDLE = PROJECT / "data"
DATA = BUNDLE / "data"

sys.path.insert(0, str(PROJECT))
from qlora_pre_textrank.prepare import bundle_manifest
from qlora_pre_textrank.train import main


def dataset_manifest():
    return bundle_manifest(BUNDLE, textrank=True)


if __name__ == "__main__":
    main(data_dir=DATA, experiment_dir=HERE, dataset_manifest=dataset_manifest())
