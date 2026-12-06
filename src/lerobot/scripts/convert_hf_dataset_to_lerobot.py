#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Convert a local Hugging Face ``datasets`` directory to LeRobot v3.

Example for a LIBERO dataset produced by ``datasets.save_to_disk``::

    python -m lerobot.scripts.convert_hf_dataset_to_lerobot \
        --source-dir /data/libero_object_no_noops/1.0.0 \
        --output-root /data/lerobot/libero_object_no_noops \
        --repo-id local/libero_object_no_noops \
        --fps 20

The default columns are ``observation.state``, ``action``, ``task`` and
``episode_index``. Images named ``observation.images.*`` are detected
automatically. Use ``--image-map SOURCE=observation.images.NAME`` when the
source uses other image column names.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset, DatasetDict, load_from_disk
from PIL import Image

from lerobot.datasets import LeRobotDataset

logger = logging.getLogger(__name__)


def _get_field(row: Mapping[str, Any], key: str) -> Any:
    """Read a flattened or nested column using a dotted feature name."""
    if key in row:
        return row[key]
    value: Any = row
    for part in key.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise KeyError(f"Dataset row has no column {key!r}.")
        value = value[part]
    return value


def _discover_image_fields(row: Mapping[str, Any]) -> list[str]:
    """Find image-valued leaves in either flattened or nested HF rows."""
    fields: list[str] = []

    def visit(value: Any, path: str) -> None:
        if isinstance(value, Mapping) and not ("bytes" in value or "path" in value):
            for name, child in value.items():
                visit(child, f"{path}.{name}" if path else str(name))
        elif "image" in path.lower():
            fields.append(path)

    for key, value in row.items():
        visit(value, str(key))
    return sorted(set(fields))


def _image_array(value: Any, key: str) -> np.ndarray:
    """Convert a Hugging Face Image/PIL/array value to RGB uint8 HWC."""
    if isinstance(value, Mapping):
        if value.get("bytes") is not None:
            value = Image.open(BytesIO(value["bytes"]))
        elif value.get("path") is not None:
            value = Image.open(value["path"])
        else:
            raise ValueError(f"Image column {key!r} has neither bytes nor path.")
    if isinstance(value, Image.Image):
        value = value.convert("RGB")
    image = np.asarray(value)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    elif image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
        image = np.moveaxis(image, 0, -1)
    if image.ndim != 3 or image.shape[-1] not in (1, 3, 4):
        raise ValueError(
            f"Image column {key!r} must be HWC or CHW with 1, 3, or 4 channels; got {image.shape}."
        )
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    elif image.shape[-1] == 4:
        image = image[..., :3]
    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        if image.size and image.max() <= 1.0:
            image *= 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def _vector(value: Any, key: str) -> np.ndarray:
    """Convert a state or action value to a flat float32 vector."""
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError(f"Column {key!r} must contain a non-empty finite vector.")
    return vector


def _parse_image_map(values: list[str] | None, columns: list[str]) -> list[tuple[str, str]]:
    if not values:
        mappings = [(key, key) for key in columns if key.startswith("observation.images.")]
        if not mappings:
            raise ValueError(
                "No observation.images.* columns were found. Specify image columns with "
                "--image-map SOURCE=observation.images.NAME."
            )
        return mappings

    mappings = []
    for value in values:
        source, separator, target = value.partition("=")
        if not separator or not source or not target.startswith("observation.images."):
            raise ValueError(f"Invalid --image-map {value!r}; expected SOURCE=observation.images.NAME.")
        mappings.append((source, target))
    if len({target for _, target in mappings}) != len(mappings):
        raise ValueError("Each --image-map must use a unique LeRobot output key.")
    return mappings


def _load_dataset(source_dir: Path, split: str) -> Dataset:
    loaded = load_from_disk(str(source_dir))
    if isinstance(loaded, DatasetDict):
        if split not in loaded:
            raise ValueError(f"Split {split!r} not found; available splits: {list(loaded)}.")
        return loaded[split]
    if not isinstance(loaded, Dataset):
        raise TypeError(f"Expected Dataset or DatasetDict from {source_dir}, got {type(loaded).__name__}.")
    return loaded


def convert_dataset(args: argparse.Namespace) -> Path:
    source_dir = Path(args.source_dir).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Hugging Face datasets directory not found: {source_dir}")
    if output_root.exists():
        raise FileExistsError(f"Output already exists; choose a new directory: {output_root}")
    if args.fps < 1:
        raise ValueError("--fps must be a positive integer.")
    if args.video_batch_episodes < 1:
        raise ValueError("--video-batch-episodes must be a positive integer.")
    if args.max_episodes < 0:
        raise ValueError("--max-episodes must be zero (all episodes) or a positive integer.")

    source = _load_dataset(source_dir, args.split)
    columns = list(source.column_names)
    if len(source) == 0:
        raise ValueError(f"The selected dataset split {args.split!r} is empty.")
    first_row = source[0]
    required = [args.state_key, args.action_key, args.task_key, args.episode_key]
    for key in required:
        try:
            _get_field(first_row, key)
        except KeyError as exc:
            raise ValueError(f"Missing required source field {key!r}; available columns: {columns}.") from exc

    if args.episode_key not in columns:
        raise ValueError(f"Episode field {args.episode_key!r} must be a top-level HF column to group frames.")

    if args.image_map:
        image_map = _parse_image_map(args.image_map, columns)
    else:
        image_fields = _discover_image_fields(first_row)
        image_map = [(key, key) for key in image_fields if key.startswith("observation.images.")]
        if not image_map:
            image_map = _parse_image_map(None, columns)
    for source_key, _ in image_map:
        try:
            _get_field(first_row, source_key)
        except KeyError as exc:
            raise ValueError(
                f"Image field {source_key!r} was not found; available columns: {columns}."
            ) from exc
    if not image_map:
        raise ValueError("VSA conversion requires at least one image column.")

    state = _vector(_get_field(first_row, args.state_key), args.state_key)
    action = _vector(_get_field(first_row, args.action_key), args.action_key)
    images = {
        output_key: _image_array(_get_field(first_row, input_key), input_key)
        for input_key, output_key in image_map
    }

    features: dict[str, dict[str, Any]] = {
        "observation.state": {"dtype": "float32", "shape": list(state.shape), "names": None},
        "action": {"dtype": "float32", "shape": list(action.shape), "names": None},
    }
    for key, image in images.items():
        features[key] = {
            "dtype": "video" if args.use_videos else "image",
            "shape": list(image.shape),
            "names": ["height", "width", "channels"],
        }

    sort_columns = [args.episode_key]
    if args.frame_key and args.frame_key in columns:
        sort_columns.append(args.frame_key)
    elif args.frame_key:
        logger.info(
            "Source has no %r column; preserving source row order within each episode.", args.frame_key
        )
    source = source.sort(sort_columns)

    audio_dir = Path(args.audio_dir).expanduser().resolve() if args.audio_dir else None
    if audio_dir is not None:
        manifest_path = audio_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"VSA audio manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1 or int(manifest.get("sample_rate", 0)) != 16000:
            raise ValueError(
                f"Expected VSA audio manifest schema_version=1 and sample_rate=16000: {manifest_path}"
            )
        instructions = manifest.get("instructions", {})
        task_values = source.unique(args.task_key) if args.task_key in columns else None
        if task_values is not None:
            missing_tasks = sorted({str(task).strip() for task in task_values} - set(instructions))
            if missing_tasks:
                preview = missing_tasks[:5]
                raise ValueError(
                    f"Audio manifest has no entry for {len(missing_tasks)} task(s), including {preview}."
                )

    logger.info(
        "Converting %d rows (%d state dims, %d action dims, %d cameras) from %s",
        len(source),
        state.size,
        action.size,
        len(image_map),
        source_dir,
    )
    output = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=output_root,
        fps=args.fps,
        features=features,
        robot_type=args.robot_type,
        use_videos=args.use_videos,
        batch_encoding_size=args.video_batch_episodes,
    )

    current_episode: int | None = None
    converted_episodes = 0
    for row_index in range(len(source)):
        row = source[row_index]
        episode = int(_get_field(row, args.episode_key))
        if current_episode != episode:
            if current_episode is not None:
                output.save_episode(parallel_encoding=False)
                converted_episodes += 1
                if args.max_episodes and converted_episodes >= args.max_episodes:
                    break
            current_episode = episode

        frame = {
            "observation.state": _vector(_get_field(row, args.state_key), args.state_key),
            "action": _vector(_get_field(row, args.action_key), args.action_key),
            "task": str(_get_field(row, args.task_key)),
        }
        frame.update(
            {
                output_key: _image_array(_get_field(row, input_key), input_key)
                for input_key, output_key in image_map
            }
        )
        output.add_frame(frame)

    if current_episode is not None and (not args.max_episodes or converted_episodes < args.max_episodes):
        output.save_episode(parallel_encoding=False)
        converted_episodes += 1
    output.finalize()
    logger.info("Wrote %d episodes to %s", converted_episodes, output_root)
    return output_root


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, help="Local path created by datasets.save_to_disk().")
    parser.add_argument(
        "--output-root", required=True, help="New output directory for the LeRobot v3 dataset."
    )
    parser.add_argument(
        "--repo-id", default="local/libero", help="Dataset identifier stored in LeRobot metadata."
    )
    parser.add_argument("--split", default="train", help="DatasetDict split to convert.")
    parser.add_argument("--fps", type=int, default=20, help="Frame rate recorded in the source dataset.")
    parser.add_argument("--state-key", default="observation.state")
    parser.add_argument("--action-key", default="action")
    parser.add_argument("--task-key", default="task")
    parser.add_argument("--episode-key", default="episode_index")
    parser.add_argument(
        "--frame-key", default="frame_index", help="Optional source field used to order frames."
    )
    parser.add_argument(
        "--audio-dir", help="Optional VSA sidecar directory; validates its manifest and task coverage."
    )
    parser.add_argument(
        "--image-map",
        action="append",
        help="Image column mapping SOURCE=observation.images.NAME; repeat for multiple cameras.",
    )
    parser.add_argument("--robot-type", default="libero")
    parser.add_argument("--video-batch-episodes", type=int, default=8)
    parser.add_argument(
        "--max-episodes", type=int, default=0, help="Convert only the first N episodes (0 = all)."
    )
    parser.add_argument("--use-videos", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    convert_dataset(_build_parser().parse_args())


if __name__ == "__main__":
    main()
