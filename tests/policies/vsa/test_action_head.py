from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from lerobot.policies.vsa.action_head import ACTDecoder, VSAActionHead  # noqa: E402


def _decoder(num_layers: int = 3) -> ACTDecoder:
    return ACTDecoder(
        action_dim=2,
        horizon=5,
        num_layers=num_layers,
        mlp_hidden_dim=16,
        dropout=0.0,
        hidden_dim=8,
        nheads=2,
        dim_feedforward=16,
    )


def _action_head() -> VSAActionHead:
    return VSAActionHead(
        action_dim=2,
        state_dim=4,
        horizon=5,
        num_state_tokens=2,
        num_layers=3,
        mlp_hidden_dim=16,
        state_hidden_dim=8,
        dropout=0.0,
        hidden_dim=8,
        nheads=2,
        dim_feedforward=16,
    )


def test_act_decoder_returns_action_chunk() -> None:
    decoder = _decoder()
    memory = torch.randn(2, 7, 8)

    actions = decoder(memory)

    assert actions.shape == (2, 5, 2)


def test_act_decoder_projection_receives_gradients() -> None:
    decoder = _decoder()
    memory = torch.randn(2, 7, 8)
    target = torch.randn(2, 5, 2)

    predictions = decoder(memory)
    loss = torch.nn.functional.l1_loss(predictions, target)
    loss.backward()

    assert decoder.action_projection.layers[-1].weight.grad is not None


def test_vsa_action_head_accepts_explicit_parameters() -> None:
    action_head = _action_head()
    vision_language_tokens = torch.randn(2, 7, 8)
    state = torch.randn(2, 4)

    actions = action_head(vision_language_tokens, state)

    assert actions.shape == (2, 5, 2)
