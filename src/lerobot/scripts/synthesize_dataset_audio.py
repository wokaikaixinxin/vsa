#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Synthesize LeRobot task instructions with Piper and write a VSA audio sidecar.

The output directory contains one WAV file per unique task and a ``manifest.json``
that is consumed by :class:`lerobot.policies.vsa.processor_vsa.VSAAudioProcessorStep`.
The dataset can be local (pass ``--root``) or loaded from the Hugging Face Hub.

Example::

    uv run lerobot-synthesize-dataset-audio \
        --repo-id lerobot/libero \
        --output-dir data/libero/vsa_audio \
        --piper-model /root/TurboVLA/models/piper/en/en_US/lessac/medium/en_US-lessac-medium.onnx

Install Piper separately, for example with ``uv pip install piper-tts``. The
Piper model and its adjacent JSON config are not bundled with LeRobot.
"""

from __future__ import annotations
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import json
import logging
import subprocess
import wave
from pathlib import Path

import numpy as np

from lerobot.datasets import LeRobotDatasetMetadata

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16_000
MANIFEST_SCHEMA_VERSION = 1


def _task_names(repo_id: str, root: Path | None, revision: str | None) -> list[str]:
    """Read unique task strings from LeRobot metadata without decoding videos."""
    metadata = LeRobotDatasetMetadata(repo_id, root=root, revision=revision)
    if metadata.tasks is None or len(metadata.tasks.index) == 0:
        raise ValueError(
            f"Dataset {repo_id!r} has no task metadata. Record or convert it as a LeRobot v3 dataset first."
        )
    tasks = [str(task).strip() for task in metadata.tasks.index]
    tasks = sorted({task for task in tasks if task})
    if not tasks:
        raise ValueError(f"Dataset {repo_id!r} contains no non-empty task instructions.")
    return tasks


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file and return float32 mono samples plus its sample rate."""
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        if sample_width != 2:
            raise ValueError(f"Piper output must be 16-bit PCM, got {sample_width * 8}-bit at {path}")
        raw = wav.readframes(wav.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels < 1 or samples.size % channels:
        raise ValueError(f"Invalid WAV channel layout at {path}")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if samples.size == 0:
        raise ValueError(f"Piper produced an empty WAV: {path}")
    return np.clip(samples, -1.0, 1.0), sample_rate


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample mono audio using linear interpolation for the small TTS files."""
    if source_rate == target_rate:
        return samples
    if source_rate < 1 or target_rate < 1:
        raise ValueError(f"Invalid sample rate conversion {source_rate} -> {target_rate}")
    target_length = max(1, round(samples.size * target_rate / source_rate))
    source_positions = np.linspace(0.0, 1.0, samples.size, endpoint=False)
    target_positions = np.linspace(0.0, 1.0, target_length, endpoint=False)
    return np.interp(target_positions, source_positions, samples).astype(np.float32)


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> int:
    """Write mono PCM16 WAV and return the number of samples."""
    pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return int(pcm.size)


def _piper_command(args: argparse.Namespace, model: Path, output_path: Path) -> list[str]:
    command = [args.piper_executable, "--model", str(model), "--output_file", str(output_path)]
    if args.piper_config:
        command.extend(["--config", str(args.piper_config)])
    if args.speaker is not None:
        command.extend(["--speaker", str(args.speaker)])
    for option, value in (
        ("--length_scale", args.length_scale),
        ("--noise_scale", args.noise_scale),
        ("--noise_w_scale", args.noise_w_scale),
        ("--sentence_silence", args.sentence_silence),
    ):
        if value is not None:
            command.extend([option, str(value)])
    return command


def _synthesize_one(
    task: str, index: int, args: argparse.Namespace, model: Path, audio_root: Path
) -> dict[str, object]:
    relative_path = Path("audio") / f"{index:06d}.wav"
    output_path = audio_root / relative_path
    temporary_path = audio_root / "audio" / f".{index:06d}.piper.wav"
    temporary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path.unlink(missing_ok=True)
    try:
        command = _piper_command(args, model, temporary_path)
        result = subprocess.run(
            command,
            input=f"{task}\n",
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            details = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"Piper failed for task {task!r} (exit {result.returncode}): {details}")
        if not temporary_path.is_file():
            raise RuntimeError(f"Piper did not create the expected output file: {temporary_path}")
        samples, source_rate = _read_wav(temporary_path)
        samples = _resample(samples, source_rate, TARGET_SAMPLE_RATE)
        sample_count = _write_wav(output_path, samples, TARGET_SAMPLE_RATE)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Piper executable {args.piper_executable!r} was not found. "
            "Install piper-tts or pass --piper-executable."
        ) from exc
    finally:
        temporary_path.unlink(missing_ok=True)
    return {
        "path": relative_path.as_posix(),
        "sample_rate": TARGET_SAMPLE_RATE,
        "num_samples": sample_count,
        "source_sample_rate": source_rate,
    }


def synthesize_dataset_audio(args: argparse.Namespace) -> Path:
    """Synthesize all unique task instructions and write the sidecar manifest."""
    output_dir = Path(args.output_dir).expanduser().resolve()
    root = Path(args.root).expanduser().resolve() if args.root else None
    model = Path(args.piper_model).expanduser().resolve()
    if not model.is_file():
        raise FileNotFoundError(f"Piper model not found: {model}")
    if args.piper_config and not Path(args.piper_config).expanduser().is_file():
        raise FileNotFoundError(f"Piper config not found: {args.piper_config}")
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"Output directory is not empty; choose another path or pass --overwrite: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "audio").mkdir(parents=True, exist_ok=True)
    logger.info("Writing Piper audio files under %s", output_dir / "audio")

    tasks = _task_names(args.repo_id, root, args.revision)
    instructions: dict[str, dict[str, object]] = {}
    for index, task in enumerate(tasks):
        logger.info("Synthesizing %d/%d: %s", index + 1, len(tasks), task)
        instructions[task] = _synthesize_one(task, index, args, model, output_dir)

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "sample_rate": TARGET_SAMPLE_RATE,
        "channels": 1,
        "sample_width": 2,
        "backend": "piper",
        "repo_id": args.repo_id,
        "revision": args.revision,
        "model": str(model),
        "instructions": instructions,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %d instruction WAV files and %s", len(instructions), manifest_path)
    return output_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id", default="lerobot/libero", help="LeRobot dataset ID on Hub or in the local cache."
    )
    parser.add_argument("--root", help="Local LeRobot dataset root; omit to use the default cache or Hub.")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--output-dir", required=True, help="Directory for manifest.json and audio/*.wav.")
    parser.add_argument("--piper-executable", default="piper", help="Piper CLI executable.")
    parser.add_argument("--piper-model", required=True, help="Path to a Piper .onnx voice model.")
    parser.add_argument("--piper-config", help="Optional Piper model JSON config path.")
    parser.add_argument("--speaker", type=int, help="Piper speaker ID for a multi-speaker model.")
    parser.add_argument("--length-scale", type=float)
    parser.add_argument("--noise-scale", type=float)
    parser.add_argument("--noise-w-scale", type=float)
    parser.add_argument("--sentence-silence", type=float)
    parser.add_argument(
        "--overwrite", action="store_true", help="Allow writing into a non-empty output directory."
    )
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    synthesize_dataset_audio(_build_parser().parse_args())


if __name__ == "__main__":
    main()
