"""Small, IDE-friendly training entry point for debugging EVO1."""

# The environment setup intentionally precedes Hugging Face imports.
# ruff: noqa: E402

from __future__ import annotations

import os
from pathlib import Path

import torch

# Keep downloads reproducible on machines that use the Hugging Face mirror. Users can override
# either setting before starting the debugger.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from lerobot.configs import DatasetConfig, NormalizationMode, WandBConfig
from lerobot.configs.accelerator import AcceleratorConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.evo1.configuration_evo1 import Evo1Config
from lerobot.scripts.lerobot_train import train
from lerobot.utils.import_utils import register_third_party_plugins


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return default if value is None else int(value)


def _env_dtype(name: str = "EVO1_DTYPE") -> torch.dtype:
    value = os.environ.get(name, "bfloat16")
    dtype = getattr(torch, value, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"{name} must be a torch dtype name, got {value!r}.")
    return dtype


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized not in {"1", "0", "true", "false", "yes", "no"}:
        raise ValueError(f"{name} must be a boolean, got {value!r}.")
    return normalized in {"1", "true", "yes"}


def _episodes() -> list[int]:
    value = os.environ.get("EVO1_EPISODES", "0")
    episodes = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not episodes:
        raise ValueError("EVO1_EPISODES must contain at least one episode index.")
    return episodes


def main() -> None:
    """Run a tiny EVO1 training job suitable for stepping through in a debugger.

    The defaults intentionally mirror the documented EVO1 stage-1 setup. Override values without
    editing this file, for example ``EVO1_VLM_MODEL_NAME=/models/InternVL3-1B-hf``.
    """
    register_third_party_plugins()

    device = os.environ.get("EVO1_DEVICE", "cuda")
    dtype = _env_dtype()
    model_name = os.environ.get("EVO1_VLM_MODEL_NAME", "OpenGVLab/InternVL3-1B-hf")
    dataset_repo_id = os.environ.get("EVO1_DATASET_REPO_ID", "lerobot/libero")
    output_dir = Path(os.environ.get("EVO1_OUTPUT_DIR", "outputs/train/evo1_debug"))
    training_stage = os.environ.get("EVO1_TRAINING_STAGE", "stage1")

    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(
            repo_id=dataset_repo_id,
            episodes=_episodes(),
            return_uint8=True,
            use_imagenet_stats=True,
        ),
        policy=Evo1Config(
            training_stage=training_stage,
            vlm_model_name=model_name,
            dtype=dtype,
            device=device,
            use_amp=True,
            use_flash_attn=_env_bool("EVO1_USE_FLASH_ATTN", True),
            image_resolution=(448, 448),
            chunk_size=50,
            n_action_steps=50,
            max_state_dim=24,
            max_action_dim=24,
            normalization_mapping={
                "VISUAL": NormalizationMode.IDENTITY,
                "STATE": NormalizationMode.MIN_MAX,
                "ACTION": NormalizationMode.MIN_MAX,
            },
            push_to_hub=False,
        ),
        output_dir=output_dir,
        job_name="evo1_debug",
        steps=_env_int("EVO1_STEPS", 2),
        batch_size=_env_int("EVO1_BATCH_SIZE", 1),
        num_workers=0,
        persistent_workers=False,
        save_checkpoint=False,
        # EVO1 manages its CUDA bfloat16 autocast internally; avoid nesting another AMP context
        # while stepping through the model.
        accelerator=AcceleratorConfig(mixed_precision="no"),
        wandb=WandBConfig(enable=False),
    )
    train(cfg)


if __name__ == "__main__":
    main()
