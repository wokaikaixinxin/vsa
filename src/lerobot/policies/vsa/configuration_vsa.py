

from __future__ import annotations

from dataclasses import dataclass, field
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim import AdamWConfig, LRSchedulerConfig
from lerobot.optim.schedulers import ConstantWithWarmupSchedulerConfig
from lerobot.utils.constants import ACTION, OBS_STATE


@PreTrainedConfig.register_subclass("vsa")
@dataclass
class VSAConfig(PreTrainedConfig):
    """Configuration for the self-contained Vision-Speech-Action model.

    Audio is supplied as a waveform under ``audio_feature_key``.  A processor can
    optionally populate that key from a LIBERO ``manifest.json`` sidecar using
    ``audio_dir``.
    """

    n_obs_steps: int = 1
    n_action_steps: int = 12

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MIN_MAX,
        }
    )

    # Common
    hidden_dim: int = 256
    expected_image_size: int = 256  # todo 需要吗

    # Speech Encoder
    hubert_path: str = "facebook/hubert-base-ls960"
    audio_sample_rate: int = 16000
    freeze_speech_encoder: bool = True
    normalize_waveform: bool = True

    # Vision Encoder
    dinov3_path: str = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    freeze_vision_encoder: bool = False
    vision_dropout: float = 0.1

    # Interaction
    nheads: int = 8
    enhancer_inner_dim: int = 1024
    vla_feature_enhancer_layers: int = 6
    fusion_speech_dropout: float = 0.0
    fusion_dropout: float = 0.0
    fusion_droppath: float = 0.1
    padding_strategy: str = "key_padding_mask"

    # Action head.
    action_dim: int = 7
    state_dim: int = 8
    horizon: int = 12
    act_num_layers: int = 3
    act_mlp_hidden_dim: int = 512
    act_dropout: float = 0.1
    dim_feedforward: int = 2048 # todo: 和interaction中的要一样

    # Backbone locations and loading behavior.
    local_files_only: bool = True
    allow_hf_download: bool = False

    # LeRobot input key and optional synthesized-audio sidecar.
    audio_feature_key: str = "observation.audio"
    audio_attention_mask_key: str = "observation.audio_attention_mask"
    audio_dir: str | None = None
    audio_cache_size: int = 128

    # Optimizer and scheduler presets.
    optimizer_lr: float = 5e-5
    optimizer_weight_decay: float = 1e-10
    optimizer_grad_clip_norm: float = 1.0
    scheduler_warmup_steps: int = 10_000

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.allow_hf_download:
            self.local_files_only = False
        if self.n_action_steps > self.horizon:
            raise ValueError("`n_action_steps` must be <= `horizon`.")
        if self.audio_sample_rate != 16_000:
            raise ValueError("HuBERT VSA audio must use a 16000 Hz sample rate.")
        # if self.num_views < 1:
        #     raise ValueError("`num_views` must be positive.")
        # if self.expected_image_size < 1:
        #     raise ValueError("`expected_image_size` must be positive.")
        if self.audio_cache_size < 1:
            raise ValueError("`audio_cache_size` must be positive.")
        if self.dtype not in {None, torch.float32, torch.float16, torch.bfloat16}:
            raise ValueError("VSA dtype must be float32, float16, bfloat16, or None.")

    def validate_features(self) -> None:
        if not self.image_features:
            raise ValueError("VSA requires at least one visual input feature.")
        if self.action_feature is None:
            raise ValueError("VSA requires an `action` output feature.")
        if self.robot_state_feature is None:
            raise ValueError("VSA requires an `observation.state` input feature.")

        self.action_dim = self.action_feature.shape[0]
        self.state_dim = self.robot_state_feature.shape[0]
        # The architecture has one view embedding per camera. Resolve this from the
        # dataset so a single-camera LeRobot dataset remains usable.
        self.num_views = len(self.image_features)

    def set_dataset_feature_metadata(self, dataset_features: dict[str, dict]) -> None:
        """Refresh state/action dimensions from the dataset used by ``make_policy``."""
        if OBS_STATE in dataset_features:
            self.state_dim = int(dataset_features[OBS_STATE]["shape"][0])
        if ACTION in dataset_features:
            self.action_dim = int(dataset_features[ACTION]["shape"][0])

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> LRSchedulerConfig | None:
        return ConstantWithWarmupSchedulerConfig(num_warmup_steps=self.scheduler_warmup_steps)

    @property
    def observation_delta_indices(self) -> list[int]:
        return [0]

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.horizon))

    @property
    def reward_delta_indices(self) -> None:
        return None


__all__ = ["VSAConfig"]
