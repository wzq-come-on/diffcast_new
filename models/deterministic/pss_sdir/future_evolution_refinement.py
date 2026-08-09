"""Future Evolution Refinement Module for SDIR future latent states."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel


def _to_temporal_sequences(value: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    batch, steps, height, width, channels = value.shape
    sequences = value.permute(0, 2, 3, 1, 4).reshape(
        batch * height * width, steps, channels
    )
    return sequences, (batch, steps, height, width, channels)


def _from_temporal_sequences(
    sequences: torch.Tensor, shape: tuple[int, ...]
) -> torch.Tensor:
    batch, steps, height, width, channels = shape
    return sequences.reshape(batch, height, width, steps, channels).permute(
        0, 3, 1, 2, 4
    )


class TemporalEvolutionBranch(nn.Module):
    """Fuse future-state and explicit first/second-order transition streams."""

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.state_norm = nn.LayerNorm(hidden_dim)
        self.transition_projection = nn.Linear(2 * hidden_dim, hidden_dim)
        self.transition_norm = nn.LayerNorm(hidden_dim)
        self.state_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True
        )
        self.transition_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True
        )
        self.fusion_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.fusion_candidate = nn.Linear(2 * hidden_dim, hidden_dim)

    @staticmethod
    def transitions(state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        velocity = torch.cat(
            (
                torch.zeros_like(state[:, :1]),
                state[:, 1:] - state[:, :-1],
            ),
            dim=1,
        )
        acceleration = torch.cat(
            (
                torch.zeros_like(velocity[:, :1]),
                velocity[:, 1:] - velocity[:, :-1],
            ),
            dim=1,
        )
        return velocity, acceleration

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        velocity, acceleration = self.transitions(state)
        transition = self.transition_projection(
            torch.cat((velocity, acceleration), dim=-1)
        )

        state_sequence, shape = _to_temporal_sequences(self.state_norm(state))
        transition_sequence, _ = _to_temporal_sequences(
            self.transition_norm(transition)
        )
        # cuDNN SDPA has no execution plan for this bf16 [B*H*W,T,C]
        # layout on the Stage 4B H800 runtime. Keep attention on PyTorch's
        # supported fused/efficient kernels, with the math backend as fallback.
        with sdpa_kernel(
            [
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ]
        ):
            state_update, _ = self.state_attention(
                state_sequence,
                state_sequence,
                state_sequence,
                need_weights=False,
            )
            transition_update, _ = self.transition_attention(
                transition_sequence,
                transition_sequence,
                transition_sequence,
                need_weights=False,
            )
        state_update = _from_temporal_sequences(state_update, shape)
        transition_update = _from_temporal_sequences(transition_update, shape)

        joined = torch.cat((state_update, transition_update), dim=-1)
        gate = torch.sigmoid(self.fusion_gate(joined))
        candidate = self.fusion_candidate(joined)
        return gate * state_update + (1.0 - gate) * candidate


class MultiScaleSpatialEvolutionBranch(nn.Module):
    """Model local and medium-range spatial evolution without a large decoder."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.local_depthwise = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            padding=1,
            groups=hidden_dim,
        )
        self.medium_depthwise = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            padding=2,
            dilation=2,
            groups=hidden_dim,
        )
        self.fusion = nn.Conv2d(2 * hidden_dim, hidden_dim, kernel_size=1)
        self.activation = nn.GELU()

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        batch, steps, height, width, channels = state.shape
        spatial = self.norm(state).reshape(
            batch * steps, height, width, channels
        ).permute(0, 3, 1, 2)
        local = self.activation(self.local_depthwise(spatial))
        medium = self.activation(self.medium_depthwise(spatial))
        update = self.fusion(torch.cat((local, medium), dim=1))
        return update.permute(0, 2, 3, 1).reshape(
            batch, steps, height, width, channels
        )


class StateTransitionEvolutionBlock(nn.Module):
    """Couple temporal transition and multi-scale spatial evolution updates."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: int,
    ) -> None:
        super().__init__()
        self.temporal = TemporalEvolutionBranch(hidden_dim, num_heads)
        self.spatial = MultiScaleSpatialEvolutionBranch(hidden_dim)
        self.temporal_spatial_gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.fusion_projection = nn.Linear(hidden_dim, hidden_dim)
        expanded_dim = hidden_dim * int(mlp_ratio)
        self.channel_norm = nn.LayerNorm(hidden_dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(hidden_dim, expanded_dim),
            nn.GELU(),
            nn.Linear(expanded_dim, hidden_dim),
        )
        self.evolution_scale = nn.Parameter(torch.ones(()))
        self.channel_scale = nn.Parameter(torch.ones(()))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        temporal_update = self.temporal(state)
        spatial_update = self.spatial(state)
        joined = torch.cat((temporal_update, spatial_update), dim=-1)
        gate = torch.sigmoid(self.temporal_spatial_gate(joined))
        mixed = gate * temporal_update + (1.0 - gate) * spatial_update
        state = state + self.evolution_scale * self.fusion_projection(mixed)
        return state + self.channel_scale * self.channel_mlp(
            self.channel_norm(state)
        )


class FutureEvolutionRefinementModule(nn.Module):
    """Refine SDIR future tokens with explicit latent evolution corrections."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 320,
        depth: int = 3,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        gate_init: float = 1e-3,
        output_init_std: float = 1e-5,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if depth <= 0:
            raise ValueError("depth must be positive")
        if gate_init == 0.0 or output_init_std == 0.0:
            raise ValueError("gate and output initialization must both be non-zero")

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            StateTransitionEvolutionBlock(hidden_dim, num_heads, mlp_ratio)
            for _ in range(int(depth))
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, input_dim)
        self.alpha = nn.Parameter(torch.tensor(float(gate_init)))
        self._last_delta_z: torch.Tensor | None = None
        self._last_correction: torch.Tensor | None = None

        nn.init.normal_(
            self.output_projection.weight,
            mean=0.0,
            std=float(output_init_std),
        )
        nn.init.zeros_(self.output_projection.bias)

    @property
    def last_delta_z(self) -> torch.Tensor:
        if self._last_delta_z is None:
            raise RuntimeError("delta_z is available only after forward")
        return self._last_delta_z

    @property
    def last_correction(self) -> torch.Tensor:
        if self._last_correction is None:
            raise RuntimeError("correction is available only after forward")
        return self._last_correction

    def _validate(self, future_tokens: torch.Tensor) -> None:
        if future_tokens.ndim != 5 or future_tokens.shape[-1] != self.input_dim:
            raise ValueError(
                "future_tokens must have shape "
                f"[B,T,H,W,{self.input_dim}], got {tuple(future_tokens.shape)}"
            )
        if future_tokens.shape[1] < 2:
            raise ValueError("at least two future steps are required")

    def compute_delta_z(self, future_tokens: torch.Tensor) -> torch.Tensor:
        self._validate(future_tokens)
        hidden = self.input_projection(self.input_norm(future_tokens))
        for block in self.blocks:
            hidden = block(hidden)
        delta_z = self.output_projection(self.output_norm(hidden))
        self._last_delta_z = delta_z.detach()
        return delta_z

    def correction(self, future_tokens: torch.Tensor) -> torch.Tensor:
        correction = self.alpha * self.compute_delta_z(future_tokens)
        self._last_correction = correction.detach()
        return correction

    def forward(self, future_tokens: torch.Tensor) -> torch.Tensor:
        return future_tokens + self.correction(future_tokens)


FERM = FutureEvolutionRefinementModule
