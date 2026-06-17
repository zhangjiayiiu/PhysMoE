from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PhysMoEConfig:
    """Configuration for the implementation exactly aligned with the Method section."""

    seq_len: int = 96
    pred_len: int = 32
    num_features: int = 5
    target_idx: int = 0

    d_model: int = 64
    router_hidden: int = 32

    # The current paper uses P=S=1 so that N_p=L and the existing
    # time-aligned routing/attention figures remain applicable.
    patch_len: int = 1
    stride: int = 1

    trend_kernel: int = 3
    router_tau: float = 0.05
    revin_affine: bool = True
    revin_eps: float = 1e-5

    @property
    def num_exogenous(self) -> int:
        return self.num_features - 1

    @property
    def n_patches(self) -> int:
        if self.seq_len < self.patch_len:
            raise ValueError("seq_len must be greater than or equal to patch_len.")
        return 1 + (self.seq_len - self.patch_len) // self.stride

    def validate(self) -> None:
        if self.num_features < 2:
            raise ValueError("PhysMoE requires one target and at least one exogenous variable.")
        if not 0 <= self.target_idx < self.num_features:
            raise ValueError("target_idx is outside the valid feature range.")
        if self.patch_len < 1 or self.stride < 1:
            raise ValueError("patch_len and stride must be positive.")
        if self.trend_kernel < 1:
            raise ValueError("trend_kernel must be positive.")
        if self.router_tau <= 0:
            raise ValueError("router_tau must be positive.")
        if self.d_model < 1 or self.router_hidden < 1:
            raise ValueError("d_model and router_hidden must be positive.")


class RevIN(nn.Module):
    """Affine reversible instance normalization for tensors shaped [B, L, C]."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.eps = float(eps)
        self.affine = bool(affine)

        if self.affine:
            self.gamma = nn.Parameter(torch.ones(1, 1, num_features))
            self.beta = nn.Parameter(torch.zeros(1, 1, num_features))

        self._mean: Optional[torch.Tensor] = None
        self._stdev: Optional[torch.Tensor] = None

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        # mu_c and sigma_c are calculated along the temporal dimension.
        self._mean = x.mean(dim=1, keepdim=True).detach()
        variance = x.var(dim=1, keepdim=True, unbiased=False).detach()
        self._stdev = torch.sqrt(variance + self.eps)

        normalized = (x - self._mean) / self._stdev
        if self.affine:
            normalized = normalized * self.gamma + self.beta
        return normalized

    def denormalize_target(self, y: torch.Tensor, target_idx: int) -> torch.Tensor:
        """Apply the inverse RevIN formula to [B, H] or [B, H, 1]."""
        if self._mean is None or self._stdev is None:
            raise RuntimeError("normalize() must be called before denormalize_target().")

        squeeze_last = False
        if y.ndim == 2:
            y = y.unsqueeze(-1)
            squeeze_last = True
        if y.ndim != 3 or y.shape[-1] != 1:
            raise ValueError("y must have shape [B, H] or [B, H, 1].")

        mean = self._mean[:, :, target_idx : target_idx + 1]
        stdev = self._stdev[:, :, target_idx : target_idx + 1]

        if self.affine:
            gamma = self.gamma[:, :, target_idx : target_idx + 1]
            beta = self.beta[:, :, target_idx : target_idx + 1]
            y = (y - beta) / (gamma + self.eps)

        output = y * stdev + mean
        return output.squeeze(-1) if squeeze_last else output


class MutationAwareMeteorologicalEncoder(nn.Module):
    """Raw + first difference + centered moving-average meteorological features."""

    def __init__(self, kernel_size: int = 3) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError("kernel_size must be positive.")
        self.kernel_size = int(kernel_size)

    def forward(self, x_ex: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # x_ex: [B, L, C-1]
        if x_ex.ndim != 3:
            raise ValueError("x_ex must have shape [B, L, C_ex].")

        # X_ex^(Delta): first position is zero, remaining positions are first differences.
        previous = torch.cat([x_ex[:, :1], x_ex[:, :-1]], dim=1)
        difference = x_ex - previous

        # X_ex^(mu): centered, length-preserving average pooling.
        # Replication padding is used to make the boundary rule deterministic.
        left = self.kernel_size // 2
        right = self.kernel_size - 1 - left
        channel_first = x_ex.transpose(1, 2)
        padded = F.pad(channel_first, (left, right), mode="replicate")
        trend = F.avg_pool1d(
            padded,
            kernel_size=self.kernel_size,
            stride=1,
        ).transpose(1, 2)

        augmented = torch.cat([x_ex, difference, trend], dim=-1)
        return augmented, {"difference": difference, "trend": trend}


class TimeStepProjection(nn.Module):
    """Implement E = Linear(X) before patch construction."""

    def __init__(self, input_dim: int, d_model: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class PatchEncoding(nn.Module):
    """Implement Z[n,:] = Linear^(p)(vec(E[a_n:a_n+P-1,:]))."""

    def __init__(
        self,
        seq_len: int,
        patch_len: int,
        stride: int,
        d_model: int,
    ) -> None:
        super().__init__()
        self.seq_len = int(seq_len)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.n_patches = 1 + (self.seq_len - self.patch_len) // self.stride
        self.linear = nn.Linear(self.patch_len * d_model, d_model)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        # e: [B, L, d] -> patches: [B, N_p, P, d] -> [B, N_p, P*d]
        if e.ndim != 3:
            raise ValueError("e must have shape [B, L, d].")
        if e.shape[1] != self.seq_len:
            raise ValueError(
                f"Expected sequence length {self.seq_len}, received {e.shape[1]}."
            )

        patches = e.unfold(dimension=1, size=self.patch_len, step=self.stride)
        # PyTorch returns [B, N_p, d, P].
        patches = patches.permute(0, 1, 3, 2).contiguous()
        patch_vectors = patches.flatten(start_dim=2)
        return self.linear(patch_vectors)


class PhysicsGuidedDynamicRouter(nn.Module):
    """Two-layer ReLU router driven only by Z_ex, exactly as defined in the paper."""

    def __init__(self, d_model: int, hidden_dim: int, tau: float) -> None:
        super().__init__()
        if tau <= 0:
            raise ValueError("tau must be positive.")
        self.tau = float(tau)
        self.hidden = nn.Linear(d_model, hidden_dim)
        self.output = nn.Linear(hidden_dim, 2)

    def forward(self, z_ex: torch.Tensor) -> torch.Tensor:
        # H_R = ReLU(Z_ex W_R1 + b_R1)
        hidden = F.relu(self.hidden(z_ex))
        # G = Softmax_expert((H_R W_R2 + b_R2) / tau)
        logits = self.output(hidden)
        return torch.softmax(logits / self.tau, dim=-1)


class ProjectedScaledDotProductAttention(nn.Module):
    """Single-head projected scaled dot-product attention used in Eqs. (SSE/MVE)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        # The Method equations define W^Q, W^K, W^V and produce a d-dimensional output.
        self.d_k = int(d_model)
        self.query_projection = nn.Linear(d_model, d_model, bias=False)
        self.key_projection = nn.Linear(d_model, d_model, bias=False)
        self.value_projection = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.query_projection(query)
        k = self.key_projection(key)
        v = self.value_projection(value)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.d_k ** 0.5)
        weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(weights, v)
        return output, weights


class SteadyStateExpert(nn.Module):
    """O_SSE = Attention(Z_en, Z_en, Z_en), with no unreported operations."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.attention = ProjectedScaledDotProductAttention(d_model)

    def forward(self, z_en: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.attention(z_en, z_en, z_en)


class MeteorologicalVolatilityExpert(nn.Module):
    """Meteorological self-attention followed by weather-guided cross-attention."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.weather_self_attention = ProjectedScaledDotProductAttention(d_model)
        self.weather_power_cross_attention = ProjectedScaledDotProductAttention(d_model)

    def forward(
        self,
        z_en: torch.Tensor,
        z_ex: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # H_ex = Attention(Z_ex, Z_ex, Z_ex)
        h_ex, weather_weights = self.weather_self_attention(z_ex, z_ex, z_ex)
        # O_MVE = Attention(Z_en, H_ex, H_ex)
        o_mve, cross_weights = self.weather_power_cross_attention(z_en, h_ex, h_ex)
        return o_mve, h_ex, weather_weights, cross_weights


class PhysMoE(nn.Module):
    """PhysMoE implementation whose operations follow the Method equations one by one."""

    def __init__(self, config: PhysMoEConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        self.revin = RevIN(
            num_features=config.num_features,
            eps=config.revin_eps,
            affine=config.revin_affine,
        )
        self.weather_encoder = MutationAwareMeteorologicalEncoder(
            kernel_size=config.trend_kernel
        )

        # E_en = Linear_en(X_en), E_ex = Linear_ex([X_ex || Delta || Mu]).
        self.endogenous_projection = TimeStepProjection(1, config.d_model)
        self.exogenous_projection = TimeStepProjection(
            3 * config.num_exogenous,
            config.d_model,
        )

        # Z_en and Z_ex are obtained by separate patch-level linear mappings.
        self.endogenous_patch_encoding = PatchEncoding(
            seq_len=config.seq_len,
            patch_len=config.patch_len,
            stride=config.stride,
            d_model=config.d_model,
        )
        self.exogenous_patch_encoding = PatchEncoding(
            seq_len=config.seq_len,
            patch_len=config.patch_len,
            stride=config.stride,
            d_model=config.d_model,
        )

        self.router = PhysicsGuidedDynamicRouter(
            d_model=config.d_model,
            hidden_dim=config.router_hidden,
            tau=config.router_tau,
        )
        self.steady_expert = SteadyStateExpert(config.d_model)
        self.volatility_expert = MeteorologicalVolatilityExpert(config.d_model)

        # Y_MoE = W_out vec(O) + b_out.
        self.output_projection = nn.Linear(
            config.n_patches * config.d_model,
            config.pred_len,
        )
        # Y_sc = W_sc vec(X_en) + b_sc.
        self.linear_shortcut = nn.Linear(config.seq_len, config.pred_len)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        if x.ndim != 3:
            raise ValueError("x must have shape [B, L, C].")
        if x.shape[1] != self.config.seq_len:
            raise ValueError("Input sequence length does not match config.seq_len.")
        if x.shape[2] != self.config.num_features:
            raise ValueError("Input feature count does not match config.num_features.")

        # RevIN and channel partition.
        x_normalized = self.revin.normalize(x)
        x_en = x_normalized[
            ...,
            self.config.target_idx : self.config.target_idx + 1,
        ]
        exogenous_indices = [
            index
            for index in range(self.config.num_features)
            if index != self.config.target_idx
        ]
        x_ex = x_normalized[..., exogenous_indices]

        # Mutation-aware meteorological feature encoding.
        x_ex_augmented, dynamic_features = self.weather_encoder(x_ex)
        e_en = self.endogenous_projection(x_en)
        e_ex = self.exogenous_projection(x_ex_augmented)

        # Patch Encoding.
        z_en = self.endogenous_patch_encoding(e_en)
        z_ex = self.exogenous_patch_encoding(e_ex)

        # Patch-level routing probabilities G=[g_SSE, g_MVE].
        routing_weights = self.router(z_ex)

        # Dual experts.
        o_sse, sse_attention = self.steady_expert(z_en)
        o_mve, h_ex, weather_attention, cross_attention = self.volatility_expert(
            z_en,
            z_ex,
        )

        # O = g_SSE \odot O_SSE + g_MVE \odot O_MVE.
        g_sse = routing_weights[..., 0:1]
        g_mve = routing_weights[..., 1:2]
        fused = g_sse * o_sse + g_mve * o_mve

        # Normalized expert prediction and linear shortcut.
        y_moe = self.output_projection(fused.flatten(start_dim=1))
        y_shortcut = self.linear_shortcut(x_en.squeeze(-1))
        y_normalized = y_moe + y_shortcut

        # Inverse RevIN to the original PV power scale.
        y = self.revin.denormalize_target(
            y_normalized,
            target_idx=self.config.target_idx,
        )

        if not return_aux:
            return y

        auxiliary = {
            "x_en_normalized": x_en,
            "x_ex_normalized": x_ex,
            "difference": dynamic_features["difference"],
            "trend": dynamic_features["trend"],
            "e_en": e_en,
            "e_ex": e_ex,
            "z_en": z_en,
            "z_ex": z_ex,
            "routing_weights": routing_weights,
            "h_ex": h_ex,
            "o_sse": o_sse,
            "o_mve": o_mve,
            "fused": fused,
            "y_moe_normalized": y_moe,
            "y_shortcut_normalized": y_shortcut,
            "y_normalized": y_normalized,
            "sse_attention": sse_attention,
            "weather_self_attention": weather_attention,
            "weather_power_cross_attention": cross_attention,
        }
        return y, auxiliary


class PhysMoELoss(nn.Module):
    """MSE with optional capacity and night-time regularization in original scale."""

    def __init__(self, lambda_cap: float = 0.0, lambda_night: float = 0.0) -> None:
        super().__init__()
        self.lambda_cap = float(lambda_cap)
        self.lambda_night = float(lambda_night)

    def forward(
        self,
        y_hat: torch.Tensor,
        y_true: torch.Tensor,
        cmax: Optional[torch.Tensor] = None,
        night_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        # y_hat is already inverse-normalized by PhysMoE.forward().
        mse = F.mse_loss(y_hat, y_true)

        capacity_loss = y_hat.new_zeros(())
        if self.lambda_cap > 0 and cmax is not None:
            capacity_loss = F.relu(y_hat - cmax).mean()

        night_loss = y_hat.new_zeros(())
        if self.lambda_night > 0 and night_mask is not None:
            night_loss = ((night_mask * y_hat) ** 2).mean()

        total = (
            mse
            + self.lambda_cap * capacity_loss
            + self.lambda_night * night_loss
        )
        statistics = {
            "mse": float(mse.detach()),
            "capacity": float(capacity_loss.detach()),
            "night": float(night_loss.detach()),
        }
        return total, statistics


def count_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# Compatibility alias for forecasting frameworks that import a class named Model.
Model = PhysMoE
