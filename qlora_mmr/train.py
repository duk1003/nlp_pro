"""Train the shared Qwen2.5-0.5B QLoRA recipe on pre-TextRank inputs selected by MMR."""

if __package__:
    from .prepare import DATA, DATASET_VARIANT, HERE, shared
else:
    from prepare import DATA, DATASET_VARIANT, HERE, shared


def dataset_manifest(data_dir=None, *, dataset_variant=DATASET_VARIANT, textrank=False):
    path = (DATA if data_dir is None else data_dir) / "manifest.json"
    if not path.is_file():
        return None
    manifest = shared.read_json(path)
    if (manifest.get("dataset_variant") != dataset_variant
            or manifest.get("textrank") is not textrank
            or manifest.get("model") != shared.MODEL_ID
            or manifest.get("revision") != shared.REVISION):
        raise ValueError(f"Unexpected MMR dataset manifest: {path}")
    return manifest


def main(*, experiment_dir=HERE, dataset_variant=DATASET_VARIANT, textrank=False, description=__doc__,
         default_gradient_accumulation=4, default_eval_steps=shared.DEFAULT_EVAL_STEPS):
    data_dir = experiment_dir / "data"
    try:
        shared.main(data_dir=data_dir, experiment_dir=experiment_dir, description=description,
                    dataset_manifest=dataset_manifest(data_dir, dataset_variant=dataset_variant, textrank=textrank),
                    default_gradient_accumulation=default_gradient_accumulation,
                    default_eval_steps=default_eval_steps)
    except FileNotFoundError as error:
        if error.filename != str(data_dir / "manifest.json"):
            raise
        raise SystemExit(f"Prepare the dataset first: {experiment_dir / 'prepare.py'}") from error


if __name__ == "__main__":
    main()
