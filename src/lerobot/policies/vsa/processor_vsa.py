
from __future__ import annotations

import json
import wave
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor import (
    ObservationProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)

from .configuration_vsa import VSAConfig


@ProcessorStepRegistry.register(name="vsa_image_processor")
@dataclass
class VSAImageProcessorStep(ObservationProcessorStep):
    """Resize and normalize camera images for the DINOv3 backbone."""

    resize_to: tuple[int, int] = (256, 256)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    def observation(self, observation: dict[str, Any]) -> dict[str, Any]:
        output = dict(observation)
        mean = torch.tensor(self.mean, dtype=torch.float32)
        std = torch.tensor(self.std, dtype=torch.float32)
        for key, value in observation.items():
            if "image" not in key or not isinstance(value, torch.Tensor):
                continue
            image = value
            if image.ndim < 3:
                continue
            if image.dtype == torch.uint8 or (image.is_floating_point() and image.detach().amax() > 1.5):
                image = image.float() / 255.0
            else:
                image = image.float()
            if image.shape[-3] == 1:
                image = image.repeat_interleave(3, dim=-3)
            if image.shape[-3] != 3:
                raise ValueError(f"VSA image {key!r} must have 1 or 3 channels, got {tuple(image.shape)}")
            lead_shape = image.shape[:-3]
            image = F.interpolate(
                image.reshape(-1, 3, image.shape[-2], image.shape[-1]),
                size=self.resize_to,
                mode="bilinear",
                align_corners=False,
            ).reshape(*lead_shape, 3, *self.resize_to)
            image = (image - mean.to(device=image.device).view(3, 1, 1)) / std.to(device=image.device).view(3, 1, 1)
            output[key] = image
        return output

    def get_config(self) -> dict[str, Any]:
        return {"resize_to": list(self.resize_to), "mean": list(self.mean), "std": list(self.std)}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        result = {key: dict(value) for key, value in features.items()}
        observations = result[PipelineFeatureType.OBSERVATION]
        for key, feature in observations.items():
            if "image" in key:
                channels = 3 if feature.shape[0] == 1 else feature.shape[0]
                observations[key] = PolicyFeature(type=feature.type, shape=(channels, *self.resize_to))
        return result


@ProcessorStepRegistry.register(name="vsa_audio_processor")
@dataclass
class VSAAudioProcessorStep(ProcessorStep):
    """Provide padded waveforms, optionally loaded from a LIBERO audio sidecar."""

    audio_key: str = "observation.audio"
    attention_mask_key: str = "observation.audio_attention_mask"
    audio_dir: str | None = None
    audio_cache_size: int = 128
    sample_rate: int = 16000

    def __post_init__(self) -> None:
        self._audio_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._instruction_audio: dict[str, dict[str, Any]] = {}
        if self.sample_rate != 16000:
            raise ValueError("VSA audio sidecars must use a 16000 Hz sample rate.")
        if self.audio_dir is None:
            return
        root = Path(self.audio_dir).expanduser().resolve()
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"VSA audio manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1 or int(manifest.get("sample_rate", 0)) != self.sample_rate:
            raise ValueError(f"unsupported VSA audio manifest: {manifest_path}")
        self.audio_dir = str(root)
        self._instruction_audio = manifest.get("instructions", {})
        if not self._instruction_audio:
            raise ValueError(f"VSA audio manifest has no instructions: {manifest_path}")

    def _load_audio(self, instruction: str) -> torch.Tensor:
        if instruction in self._audio_cache:
            self._audio_cache.move_to_end(instruction)
            return self._audio_cache[instruction]
        if self.audio_dir is None:
            raise KeyError(f"No waveform was provided under {self.audio_key!r} and audio_dir is unset.")
        entry = self._instruction_audio.get(instruction)
        if entry is None:
            raise KeyError(f"No synthesized audio for instruction {instruction!r}")
        root = Path(self.audio_dir).resolve()
        audio_path = (root / Path(entry["path"])).resolve()
        if root not in audio_path.parents:
            raise ValueError(f"audio path escapes audio directory: {entry['path']!r}")
        with wave.open(str(audio_path), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != self.sample_rate:
                raise ValueError(f"expected 16 kHz mono PCM16 audio at {audio_path}")
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").copy()
        waveform = torch.from_numpy(samples).to(torch.float32).div_(32768.0)
        if waveform.numel() == 0:
            raise ValueError(f"empty audio file: {audio_path}")
        self._audio_cache[instruction] = waveform
        if len(self._audio_cache) > max(1, self.audio_cache_size):
            self._audio_cache.popitem(last=False)
        return waveform

    @staticmethod
    def _tasks(transition: EnvTransition) -> list[str]:
        tasks = transition.get(TransitionKey.COMPLEMENTARY_DATA, {}).get("task")
        if tasks is None:
            return []
        if isinstance(tasks, str):
            return [tasks]
        return [str(task) for task in tasks]

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        if TransitionKey.OBSERVATION not in transition or transition[TransitionKey.OBSERVATION] is None:
            raise ValueError("VSA audio processing requires an observation dictionary.")
        output = transition.copy()
        observation = dict(output[TransitionKey.OBSERVATION])
        waveform = observation.get(self.audio_key)
        if waveform is None:
            tasks = self._tasks(output)
            if not tasks:
                raise ValueError(
                    f"VSA requires {self.audio_key!r} or a task string for an audio sidecar in audio_dir."
                )
            waveforms = [self._load_audio(task.strip()) for task in tasks]
            max_len = max(item.numel() for item in waveforms)
            waveform = torch.zeros((len(waveforms), max_len), dtype=torch.float32)
            mask = torch.zeros_like(waveform, dtype=torch.long)
            for index, item in enumerate(waveforms):
                waveform[index, : item.numel()] = item
                mask[index, : item.numel()] = 1
            observation[self.audio_key] = waveform
            observation[self.attention_mask_key] = mask
        else:
            if not isinstance(waveform, torch.Tensor):
                waveform = torch.as_tensor(waveform, dtype=torch.float32)
            waveform = waveform.float()
            if waveform.ndim == 1:
                waveform = waveform.unsqueeze(0)
            if waveform.ndim not in (2, 3):
                raise ValueError(f"VSA audio must have shape [S], [B,S], or [B,T,S], got {tuple(waveform.shape)}")
            observation[self.audio_key] = waveform
            if self.attention_mask_key not in observation:
                observation[self.attention_mask_key] = torch.ones_like(waveform, dtype=torch.long)
        output[TransitionKey.OBSERVATION] = observation
        return output

    def get_config(self) -> dict[str, Any]:
        return {
            "audio_key": self.audio_key,
            "attention_mask_key": self.attention_mask_key,
            "audio_dir": self.audio_dir,
            "audio_cache_size": self.audio_cache_size,
            "sample_rate": self.sample_rate,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


def make_vsa_pre_post_processors(
    config: VSAConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[PolicyProcessorPipeline[dict[str, Any], dict[str, Any]], PolicyProcessorPipeline[PolicyAction, PolicyAction]]:
    steps = make_default_policy_processor_steps(config, dataset_stats)
    input_steps: list[ProcessorStep] = [
        steps.rename_observations,
        VSAAudioProcessorStep(
            audio_key=config.audio_feature_key,
            attention_mask_key=config.audio_attention_mask_key,
            audio_dir=config.audio_dir,
            audio_cache_size=config.audio_cache_size,
            sample_rate=config.audio_sample_rate,
        ),
        steps.add_batch_dim,
        VSAImageProcessorStep(resize_to=(config.expected_image_size, config.expected_image_size)),
        steps.to_device,
        steps.normalize,
    ]
    return make_policy_processor_pipelines(
        input_steps=input_steps,
        output_steps=[steps.unnormalize, steps.to_cpu],
    )


__all__ = ["VSAAudioProcessorStep", "VSAImageProcessorStep", "make_vsa_pre_post_processors"]
