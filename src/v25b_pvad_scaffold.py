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


def build_torch_module(
    spec: PVADArchitecture = PVADArchitecture(),
    pooling: str = "mean_unmasked",
    top_k_ratio: float = 0.25,
    temperature: float = 0.50,
):
    """Build the optional PyTorch module for shape/parameter smoke tests.

    Importing torch is delayed so Phase 0 audits remain runnable without a training
    environment. Inputs are ``mel: [B,T,80]`` and ``wake_embedding: [B,192]``.
    The default ``mean_unmasked`` path preserves Phase 1 behavior. The optional
    ``masked_topk_normalized_logsumexp`` path is used only by V25b v0.2.
    """

    import torch
    from torch import nn

    if pooling not in {"mean_unmasked", "masked_topk_normalized_logsumexp"}:
        raise ValueError(f"unknown pooling mode: {pooling}")
    if not 0.0 < float(top_k_ratio) <= 1.0:
        raise ValueError("top_k_ratio must be in (0, 1]")
    if float(temperature) <= 0.0:
        raise ValueError("temperature must be positive")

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

        def forward(self, mel, wake_embedding, frame_mask=None):
            x = mel.transpose(1, 2)
            x = self.input_projection(x)[..., : mel.shape[1]]
            condition = self.wake_projection(wake_embedding)
            for block in self.blocks:
                x = block(x, condition)
            frame_logits = self.frame_head(x).transpose(1, 2)
            utterance_frame_logits = self.utterance_head(x.transpose(1, 2)).squeeze(-1)
            if pooling == "mean_unmasked":
                utterance_logit = utterance_frame_logits.mean(dim=-1)
            else:
                if frame_mask is None:
                    frame_mask = torch.ones(
                        utterance_frame_logits.shape,
                        dtype=torch.bool,
                        device=utterance_frame_logits.device,
                    )
                if frame_mask.shape != utterance_frame_logits.shape:
                    raise ValueError(
                        "frame_mask shape must match utterance frame logits: "
                        f"{tuple(frame_mask.shape)} != {tuple(utterance_frame_logits.shape)}"
                    )
                pooled = []
                for values, mask in zip(utterance_frame_logits, frame_mask, strict=True):
                    valid = values[mask]
                    if valid.numel() == 0:
                        valid = values[:1]
                    k = max(1, int(torch.ceil(valid.new_tensor(valid.numel() * top_k_ratio)).item()))
                    top_values = torch.topk(valid, min(k, valid.numel()), largest=True, sorted=False).values
                    temp = float(temperature)
                    pooled.append(
                        temp * torch.logsumexp(top_values / temp, dim=0)
                        - temp * torch.log(top_values.new_tensor(float(top_values.numel())))
                    )
                utterance_logit = torch.stack(pooled, dim=0)
            return {
                "frame_logits": frame_logits,
                "target_present_logit": utterance_logit,
                "utterance_frame_logits": utterance_frame_logits,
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
