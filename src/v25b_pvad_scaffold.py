"""Minimal, default-path-independent V25b Personal VAD scaffold.

This module defines the frozen Phase 0 architecture and parameter accounting only.
It is not imported by ``src.infer`` and does not train or alter the submission path.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PVADArchitecture:
    mel_dim: int = 80
    wake_embedding_dim: int = 192
    channels: int = 64
    film_dim: int = 32
    blocks: int = 4
    kernel_size: int = 5
    classes: int = 3


def _linear_parameters(in_features: int, out_features: int) -> int:
    return in_features * out_features + out_features


def _conv_parameters(in_channels: int, out_channels: int, kernel_size: int, groups: int = 1) -> int:
    return out_channels * (in_channels // groups) * kernel_size + out_channels


def expected_parameter_count(spec: PVADArchitecture = PVADArchitecture()) -> int:
    """Return the exact parameter count of the frozen v0.1 module."""

    input_projection = _conv_parameters(spec.mel_dim, spec.channels, spec.kernel_size)
    wake_projection = _linear_parameters(spec.wake_embedding_dim, spec.film_dim)
    one_block = (
        _conv_parameters(spec.channels, spec.channels, spec.kernel_size, groups=spec.channels)
        + _conv_parameters(spec.channels, spec.channels, 1)
        + 2 * spec.channels
        + _linear_parameters(spec.film_dim, 2 * spec.channels)
    )
    frame_head = _conv_parameters(spec.channels, spec.classes, 1)
    utterance_head = _linear_parameters(spec.channels, 1)
    return input_projection + wake_projection + spec.blocks * one_block + frame_head + utterance_head


def build_torch_module(spec: PVADArchitecture = PVADArchitecture()):
    """Build the optional PyTorch module for shape/parameter smoke tests.

    Importing torch is delayed so Phase 0 audits remain runnable without a training
    environment. Inputs are ``mel: [B,T,80]`` and ``wake_embedding: [B,192]``.
    """

    import torch
    from torch import nn

    class FiLMBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.depthwise = nn.Conv1d(
                spec.channels,
                spec.channels,
                spec.kernel_size,
                padding=spec.kernel_size - 1,
                groups=spec.channels,
            )
            self.pointwise = nn.Conv1d(spec.channels, spec.channels, 1)
            self.norm = nn.GroupNorm(1, spec.channels)
            self.film = nn.Linear(spec.film_dim, 2 * spec.channels)

        def forward(self, x, condition):
            length = x.shape[-1]
            residual = x
            x = self.depthwise(x)[..., :length]
            x = self.pointwise(x)
            x = self.norm(x)
            gamma, beta = self.film(condition).chunk(2, dim=-1)
            x = x * (1.0 + gamma.unsqueeze(-1)) + beta.unsqueeze(-1)
            return residual + torch.nn.functional.silu(x)

    class PVAD(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_projection = nn.Conv1d(
                spec.mel_dim,
                spec.channels,
                spec.kernel_size,
                padding=spec.kernel_size - 1,
            )
            self.wake_projection = nn.Linear(spec.wake_embedding_dim, spec.film_dim)
            self.blocks = nn.ModuleList(FiLMBlock() for _ in range(spec.blocks))
            self.frame_head = nn.Conv1d(spec.channels, spec.classes, 1)
            self.utterance_head = nn.Linear(spec.channels, 1)

        def forward(self, mel, wake_embedding):
            x = mel.transpose(1, 2)
            x = self.input_projection(x)[..., : mel.shape[1]]
            condition = self.wake_projection(wake_embedding)
            for block in self.blocks:
                x = block(x, condition)
            frame_logits = self.frame_head(x).transpose(1, 2)
            utterance_logit = self.utterance_head(x.mean(dim=-1)).squeeze(-1)
            return {
                "frame_logits": frame_logits,
                "target_present_logit": utterance_logit,
            }

    model = PVAD()
    actual = sum(parameter.numel() for parameter in model.parameters())
    expected = expected_parameter_count(spec)
    if actual != expected:
        raise AssertionError(f"PVAD parameter accounting mismatch: actual={actual}, expected={expected}")
    return model


if __name__ == "__main__":
    spec = PVADArchitecture()
    print({"parameter_count": expected_parameter_count(spec), "preferred_limit": 500000})
