"""Train Qwen2.5-0.5B QLoRA on the data100 weighted TextRank inputs."""

if __package__:
    from .prepare import DATA, DATASET_VARIANT, HERE, shared
else:
    from prepare import DATA, DATASET_VARIANT, HERE, shared


def dataset_manifest():
    path = DATA / "manifest.json"
    if not path.is_file():
        return None
    manifest = shared.read_json(path)
    if (manifest["dataset_variant"] != DATASET_VARIANT or manifest["textrank"] is not True
            or manifest["model"] != shared.MODEL_ID or manifest["revision"] != shared.REVISION):
        raise ValueError(f"Unexpected TextRank dataset manifest: {path}")
    return manifest


if __name__ == "__main__":
    try:
        shared.main(data_dir=DATA, experiment_dir=HERE, dataset_manifest=dataset_manifest(),
                    description=__doc__, default_gradient_accumulation=4, default_eval_steps=2250)
    except FileNotFoundError as error:
        if error.filename != str(DATA / "manifest.json"):
            raise
        raise SystemExit(f"Prepare the dataset first: {HERE / 'prepare.py'}") from error
