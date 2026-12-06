#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Run one VSA batch through the LeRobot dataset, processors, model and backward pass.

Configure the script arguments in an IDE Run Configuration, then set breakpoints in
``run_one_batch``. The dataset must be LeRobot v3 and the audio sidecar must have a
``manifest.json`` that maps each dataset task string to a 16 kHz mono PCM16 WAV file,
or it must include an ``observation.audio`` waveform feature.

Example IDE script parameters::

    --repo-id local/libero --root /data/lerobot/libero --audio-dir /data/libero/vsa_audio
    --dinov3-path facebook/dinov3-vitb16-pretrain-lvd1689m --hubert-path /models/hubert-base-ls960
    --episode 0 --device cuda
"""

from __future__ import annotations


import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ["HF_HUB_DISABLE_XET"] = "1"

import argparse
from pathlib import Path
from typing import Any

# Must be set before importing torch for useful CUDA tracebacks in an IDE.
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")

import torch
from torch.utils.data import DataLoader

from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata, resolve_delta_timestamps
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.vsa.configuration_vsa import VSAConfig


def _tensor_summary(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return f"shape={tuple(value.shape)} dtype={value.dtype} device={value.device}"
    return type(value).__name__


def run_one_batch(args: argparse.Namespace) -> tuple[torch.Tensor, dict[str, float]]:
    """Load one sample batch and execute the production VSA processor and policy paths."""
    root = Path(args.root).expanduser().resolve() if args.root else None
    audio_dir = Path(args.audio_dir).expanduser().resolve() if args.audio_dir else None
    if audio_dir is not None and not (audio_dir / "manifest.json").is_file():
        raise FileNotFoundError(
            f"VSA audio manifest not found: {audio_dir / 'manifest.json'}"
        )

    metadata = LeRobotDatasetMetadata(args.repo_id, root=root, revision=args.revision)
    dinov3_path = args.dinov3_path
    hidden_dim = getattr(args, "hidden_dim", 256)
    nheads = getattr(args, "nheads", 8)
    vla_feature_enhancer_layers = getattr(args, "vla_feature_enhancer_layers", 6)
    act_num_layers = getattr(args, "act_num_layers", 3)
    config = VSAConfig(
        device=args.device,
        dinov3_path=dinov3_path,
        hubert_path=args.hubert_path,
        audio_dir=str(audio_dir) if audio_dir is not None else None,
        horizon=args.chunk_size,
        n_action_steps=args.n_action_steps,
        hidden_dim=hidden_dim,
        nheads=nheads,
        vla_feature_enhancer_layers=vla_feature_enhancer_layers,
        act_num_layers=act_num_layers,
        local_files_only=not args.allow_hf_download,
        allow_hf_download=args.allow_hf_download,
        freeze_vision_encoder=args.freeze_vision_encoder,
        freeze_speech_encoder=args.freeze_speech_encoder,
    )
    delta_timestamps = resolve_delta_timestamps(config, metadata)
    dataset = LeRobotDataset(
        repo_id=args.repo_id,
        root=root,
        revision=args.revision,
        episodes=[args.episode] if args.episode >= 0 else None,
        delta_timestamps=delta_timestamps,
        return_uint8=True,
    )
    if not dataset.meta.camera_keys:
        raise ValueError("The dataset has no camera features; VSA requires at least one image feature.")
    if "observation.state" not in dataset.meta.features or "action" not in dataset.meta.features:
        raise ValueError(
            "The dataset must contain observation.state and action. Convert it to LeRobot v3 first."
        )
    if audio_dir is None and config.audio_feature_key not in dataset.meta.features:
        raise ValueError(
            f"The dataset has no {config.audio_feature_key!r} waveform feature; "
            "pass --audio-dir for the audio sidecar."
        )

    policy = make_policy(config, ds_meta=dataset.meta)
    preprocessor, _ = make_pre_post_processors(config, dataset_stats=dataset.meta.stats)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    raw_batch = next(iter(loader))
    processed_batch = preprocessor(raw_batch)

    print("Dataset features:", sorted(dataset.meta.features))
    print("Processed batch:")
    for key, value in sorted(processed_batch.items()):
        print(f"  {key}: {_tensor_summary(value)}")

    if args.pause_at == "after_preprocess":
        breakpoint()
    policy.train()
    if args.pause_at == "before_forward":
        breakpoint()
    loss, metrics = policy(processed_batch)
    print(f"loss={loss.detach().item():.6f} metrics={metrics}")
    if args.pause_at == "before_backward":
        breakpoint()
    if not args.no_backward:
        policy.zero_grad(set_to_none=True)
        loss.backward()
        grad_norms = {
            name: float(parameter.grad.detach().norm().item())
            for name, parameter in policy.named_parameters()
            if parameter.grad is not None
        }
        print(f"parameters_with_grad={len(grad_norms)}")
        print("sample_grad_norms:", dict(list(grad_norms.items())[:12]))
    return loss.detach(), metrics


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=os.environ.get("VSA_DATASET_REPO_ID", "lerobot/libero"))
    parser.add_argument("--root", default=os.environ.get("VSA_DATASET_ROOT"))
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--audio-dir",
        default=os.environ.get("VSA_AUDIO_DIR", default="/root/lerobot/data/libero/vaa_audio"),
    )
    parser.add_argument(
        "--vision-backbone",
        "--dinov3-path",
        dest="dinov3_path",
        default=os.environ.get(
            "VSA_DINOV3_PATH",
            os.environ.get("VSA_VISION_BACKBONE", "/root/TurboVLA/dinov3-vitb16-pretrain-lvd1689m"),
        ),
        help="Hugging Face DINOv3 model ID or local model path; --vision-backbone is a compatibility alias.",
    )
    parser.add_argument(
        "--hubert-path", default=os.environ.get("VSA_HUBERT_PATH", "/root/hubert-base-ls960")
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--episode", type=int, default=-1, help="Episode index; -1 uses all episodes.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=12)
    parser.add_argument("--n-action-steps", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--nheads", type=int, default=8)
    parser.add_argument("--vla-feature-enhancer-layers", type=int, default=6)
    parser.add_argument("--act-num-layers", type=int, default=3)
    parser.add_argument("--freeze-vision-encoder", action="store_true")
    parser.add_argument(
        "--freeze-speech-encoder", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--allow-hf-download", action="store_true")
    parser.add_argument("--no-backward", action="store_true", help="Only run forward and loss calculation.")
    parser.add_argument(
        "--pause-at",
        choices=("none", "after_preprocess", "before_forward", "before_backward"),
        default="none",
        help="Enter pdb at the selected point; IDE source breakpoints work independently.",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    run_one_batch(args)
    print("Debug VSA run completed: one batch was processed. Use lerobot-train for a full training loop.")


if __name__ == "__main__":
    main()
