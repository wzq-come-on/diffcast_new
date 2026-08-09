"""Lightweight future latent evolution refinement for PSS-SDIR."""

from __future__ import annotations

import torch
from torch import nn


class FutureEvolutionAdapter(nn.Module):
    """Model temporal, spatial, and channel residuals on SDIR future tokens."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        gate_init: float = 1e-3,
        output_init_std: float = 1e-5,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if gate_init == 0.0 or output_init_std == 0.0:
            raise ValueError("gate and output initialization must both be non-zero")

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.temporal_norm = nn.LayerNorm(hidden_dim)
        self.temporal_attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.spatial_norm = nn.LayerNorm(hidden_dim)
        self.spatial_depthwise = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim)
        self.spatial_pointwise = nn.Conv2d(hidden_dim, hidden_dim, 1)
        self.spatial_activation = nn.GELU()
        expanded_dim = hidden_dim * int(mlp_ratio)
        self.channel_norm = nn.LayerNorm(hidden_dim)
        self.channel_mlp = nn.Sequential(
            nn.Linear(hidden_dim, expanded_dim),
            nn.GELU(),
            nn.Linear(expanded_dim, hidden_dim),
        )
        self.output_projection = nn.Linear(hidden_dim, input_dim)
        self.alpha = nn.Parameter(torch.tensor(float(gate_init)))
        self._last_delta_z: torch.Tensor | None = None
        nn.init.normal_(self.output_projection.weight, mean=0.0, std=output_init_std)
        nn.init.zeros_(self.output_projection.bias)

    @property
    def last_delta_z(self) -> torch.Tensor:
        if self._last_delta_z is None:
            raise RuntimeError("delta_z is available only after an enabled forward")
        return self._last_delta_z

    def forward(self, future_tokens: torch.Tensor) -> torch.Tensor:
        if future_tokens.ndim != 5 or future_tokens.shape[-1] != self.input_dim:
            raise ValueError(
                f"future_tokens must be [B,T,H,W,{self.input_dim}], got {tuple(future_tokens.shape)}"
            )
        batch, steps, height, width, _ = future_tokens.shape
        hidden = self.input_projection(self.input_norm(future_tokens))

        temporal = self.temporal_norm(hidden)
        temporal = temporal.permute(0, 2, 3, 1, 4).reshape(
            batch * height * width, steps, self.hidden_dim
        )
        temporal, _ = self.temporal_attention(temporal, temporal, temporal, need_weights=False)
        temporal = temporal.reshape(
            batch, height, width, steps, self.hidden_dim
        ).permute(0, 3, 1, 2, 4)
        hidden = hidden + temporal

        spatial = self.spatial_norm(hidden).reshape(
            batch * steps, height, width, self.hidden_dim
        ).permute(0, 3, 1, 2)
        spatial = self.spatial_pointwise(
            self.spatial_activation(self.spatial_depthwise(spatial))
        )
        spatial = spatial.permute(0, 2, 3, 1).reshape(
            batch, steps, height, width, self.hidden_dim
        )
        hidden = hidden + spatial
        hidden = hidden + self.channel_mlp(self.channel_norm(hidden))

        delta_z = self.output_projection(hidden)
        self._last_delta_z = delta_z.detach()
        return self.alpha * delta_z

