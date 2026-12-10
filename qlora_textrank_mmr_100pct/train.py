"""Train Qwen2.5-0.5B QLoRA on the data100 weighted TextRank and MMR inputs."""

if __package__:
    from .prepare import DATASET_VARIANT, HERE
else:
    from prepare import DATASET_VARIANT, HERE

from qlora_mmr.train import main


if __name__ == "__main__":
    main(experiment_dir=HERE, dataset_variant=DATASET_VARIANT, textrank=True, description=__doc__,
         default_gradient_accumulation=4, default_eval_steps=2250)
