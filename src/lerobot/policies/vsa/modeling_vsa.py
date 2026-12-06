
from __future__ import annotations

from collections import deque
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_STATE

from .configuration_vsa import VSAConfig
from .vsa_model import VSA


class VSAPolicy(PreTrainedPolicy):
    """Vision-Speech-Action policy compatible with LeRobot training and inference."""

    config_class = VSAConfig
    name = "vsa"

    def __init__(self, config: VSAConfig, **kwargs) -> None:
        super().__init__(config)
        config.validate_features()
        self.model = VSA(config)
        self.reset()

    def get_optim_params(self) -> list[Tensor]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]

    def reset(self) -> None:
        self._action_queue: deque[Tensor] = deque(maxlen=self.config.n_action_steps)

    @property
    def _image_keys(self) -> list[str]:
        return list(self.config.image_features)

    def _image_batch(self, batch: dict[str, Any]) -> Tensor:
        keys = self._image_keys
        if not keys:
            raise ValueError("VSA requires visual observations.")
        views: list[Tensor] = []
        for key in keys:
            image = batch.get(key)
            if image is None:
                raise KeyError(f"VSA image feature {key!r} is missing from the batch.")
            if not isinstance(image, Tensor):
                image = torch.as_tensor(image)
            if image.ndim not in (4, 5):
                raise ValueError(f"VSA image {key!r} must be [B,C,H,W] or [B,T,C,H,W], got {tuple(image.shape)}")
            views.append(image)
        temporal = views[0].ndim == 5
        if any(view.ndim == 5 for view in views) != temporal:
            raise ValueError("all VSA camera inputs must have the same temporal rank")
        return torch.stack(views, dim=2 if temporal else 1)

    def _audio_batch(self, batch: dict[str, Any]) -> tuple[Tensor, Tensor | None]:
        audio = batch.get(self.config.audio_feature_key)
        if audio is None:
            for key in ("audio", "observation.audio", "hubert"):
                if key in batch:
                    audio = batch[key]
                    break
        if audio is None:
            raise KeyError(
                f"VSA audio feature {self.config.audio_feature_key!r} is missing. "
                "Provide a waveform or configure `audio_dir` for the sidecar processor."
            )
        if not isinstance(audio, Tensor):
            audio = torch.as_tensor(audio)
        mask = batch.get(self.config.audio_attention_mask_key)
        if mask is None:
            mask = batch.get("audio_attention_mask")
        if mask is not None and not isinstance(mask, Tensor):
            mask = torch.as_tensor(mask)
        return audio, mask

    def _model_inputs(self, batch: dict[str, Any]) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        state = batch.get(OBS_STATE)
        if state is None:
            raise KeyError("VSA requires `observation.state`.")
        if not isinstance(state, Tensor):
            state = torch.as_tensor(state)
        audio, audio_mask = self._audio_batch(batch)
        return audio, self._image_batch(batch), state, audio_mask

    def _predict(self, batch: dict[str, Any]) -> Tensor:
        audio, images, state, audio_mask = self._model_inputs(batch)
        return self.model(speech=audio, pixel_values=images, state=state, audio_attention_mask=audio_mask)

    def forward(self, batch: dict[str, Any], reduction: str = "mean") -> tuple[Tensor, dict[str, float]]:
        predicted = self._predict(batch)
        target = batch.get(ACTION)
        if target is None:
            return predicted, {}
        if not isinstance(target, Tensor):
            target = torch.as_tensor(target, device=predicted.device)
        else:
            target = target.to(device=predicted.device)
        if target.ndim == 2:
            target = target.unsqueeze(1)
        if target.shape != predicted.shape:
            raise ValueError(f"VSA prediction shape {tuple(predicted.shape)} != target shape {tuple(target.shape)}")

        pad = batch.get("action_is_pad")
        if pad is None:
            valid = torch.ones(target.shape[:2], dtype=torch.bool, device=target.device)
        else:
            if not isinstance(pad, Tensor):
                pad = torch.as_tensor(pad, device=target.device)
            else:
                pad = pad.to(device=target.device)
            if pad.ndim == 1:
                pad = pad.unsqueeze(0)
            if pad.shape != target.shape[:2]:
                raise ValueError(f"action_is_pad shape {tuple(pad.shape)} does not match {tuple(target.shape[:2])}")
            valid = ~pad.bool()
        per_sample = (F.l1_loss(predicted, target, reduction="none") * valid.unsqueeze(-1)).sum(dim=(1, 2))
        denominator = valid.sum(dim=1).clamp_min(1).to(per_sample.dtype) * target.shape[-1]
        per_sample = per_sample / denominator
        if reduction == "none":
            return per_sample, {"l1_loss": per_sample.detach().mean().item()}
        if reduction != "mean":
            raise ValueError(f"unsupported reduction={reduction!r}; expected 'mean' or 'none'")
        loss = per_sample.mean()
        return loss, {"l1_loss": loss.detach().item()}

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Any], **kwargs) -> Tensor:
        self.eval()
        return self._predict(batch).float()

    @torch.no_grad()
    def select_action(self, batch: dict[str, Any], **kwargs) -> Tensor:
        self.eval()
        if not self._action_queue:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()


__all__ = ["VSAPolicy"]
