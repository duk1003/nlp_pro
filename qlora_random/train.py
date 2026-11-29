"""Inspect or train Qwen2.5-0.5B QLoRA on the random sentence extraction bundle."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
BUNDLE = PROJECT / "data/sft115_3pct_cpt1.8_random"
DATA = BUNDLE / "data"

sys.path.insert(0, str(PROJECT))
from qlora_pre_textrank.prepare import bundle_manifest
from qlora_pre_textrank.train import main


def dataset_manifest():
    manifest = bundle_manifest(BUNDLE, textrank=False)
    manifest["dataset_variant"] = "random_sentence_extraction"
    return manifest


if __name__ == "__main__":
    main(data_dir=DATA, experiment_dir=HERE, dataset_manifest=dataset_manifest(), description=__doc__)
