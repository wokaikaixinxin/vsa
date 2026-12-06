import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HUB_DISABLE_XET"] = "1"

from pathlib import Path

import torch

from lerobot.configs import DatasetConfig, NormalizationMode, WandBConfig
from lerobot.configs.accelerator import AcceleratorConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.scripts.lerobot_train import train
from lerobot.utils.import_utils import register_third_party_plugins


def main() -> None:
    # Set PI05_TOKENIZER_PATH to a local PaliGemma tokenizer directory, including in PyCharm.
    tokenizer_path = os.environ.get("PI05_TOKENIZER_PATH")
    if tokenizer_path:
        local_tokenizer_dir = Path(tokenizer_path).expanduser().resolve()
        if not local_tokenizer_dir.is_dir():
            raise FileNotFoundError(f"PI05_TOKENIZER_PATH is not a directory: {local_tokenizer_dir}")
        tokenizer_name = str(local_tokenizer_dir)
    else:
        # tokenizer_name = "/root/paligemma-3b-pt-224"
        tokenizer_name = "/root/autodl-tmp/paligemma-3b-pt-224"

    register_third_party_plugins()

    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id="lerobot/libero",
            episodes=[0],
        ),
        policy=PI05Config(
            text_tokenizer_name=tokenizer_name,
            paligemma_variant="gemma_2b",
            action_expert_variant="gemma_300m",
            dtype=torch.float32,
            device="cuda",
            freeze_vision_encoder=True,
            train_expert_only=True,
            gradient_checkpointing=True,
            normalization_mapping={
                "VISUAL": NormalizationMode.IDENTITY,
                "STATE": NormalizationMode.MEAN_STD,
                "ACTION": NormalizationMode.MEAN_STD,
            },
            push_to_hub=False,
        ),
        output_dir=Path("outputs/train/pi05_debug"),
        job_name="pi05_debug",
        steps=2,
        batch_size=1,
        num_workers=0,
        persistent_workers=False,
        save_checkpoint=False,
        accelerator=AcceleratorConfig(mixed_precision="fp16"),
        wandb=WandBConfig(enable=False),
    )
    train(cfg)


if __name__ == "__main__":
    main()
