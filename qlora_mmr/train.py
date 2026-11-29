"""Train the shared Qwen2.5-0.5B QLoRA recipe on pre-TextRank inputs selected by MMR."""

if __package__:
    from .prepare import DATA, DATASET_VARIANT, HERE, shared
else:
    from prepare import DATA, DATASET_VARIANT, HERE, shared


def dataset_manifest():
    path = DATA / "manifest.json"
    if not path.is_file():
        return None
    manifest = shared.read_json(path)
    if (manifest.get("dataset_variant") != DATASET_VARIANT
            or manifest.get("textrank") is not False
            or manifest.get("model") != shared.MODEL_ID
            or manifest.get("revision") != shared.REVISION):
        raise ValueError(f"Unexpected MMR dataset manifest: {path}")
    return manifest


if __name__ == "__main__":
    try:
        shared.main(data_dir=DATA, experiment_dir=HERE, dataset_manifest=dataset_manifest(), description=__doc__)
    except FileNotFoundError as error:
        if error.filename != str(DATA / "manifest.json"):
            raise
        raise SystemExit(f"Prepare the MMR dataset first: {HERE / 'prepare.py'}") from error
