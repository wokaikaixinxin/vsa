from __future__ import annotations

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import VSAConfig
from lerobot.policies.factory import get_policy_class, make_policy_config
from lerobot.policies.vsa.modeling_vsa import VSAPolicy


def test_vsa_config_is_registered_and_exported() -> None:
    assert PreTrainedConfig.get_choice_class("vsa") is VSAConfig
    assert isinstance(make_policy_config("vsa"), VSAConfig)


def test_vsa_policy_is_resolved_lazily() -> None:
    assert get_policy_class("vsa") is VSAPolicy
