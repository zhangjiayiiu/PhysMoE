from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .model import PhysMoE, PhysMoEConfig, TimeStepProjection


SUPPORTED_ABLATIONS = {
    "none",
    "early_concat",
    "wo_physical_guidance",
    "wo_mutation_gradient",
    "static_router",
    "wo_sse",
    "wo_mve",
    "wo_linear",
    "wo_sse_mve",
    "early_concat_static_router",
    "wo_mutation_gradient_mve",
}


class AblationPhysMoE(PhysMoE):
    """Operational definitions of the ablations reported in the paper.

    Base-model behavior is unchanged when mode='none'. The exact definitions are
    documented in docs/ABLATIONS.md so every reported number is reproducible.
    """

    def __init__(self, config: PhysMoEConfig, mode: str = "none") -> None:
        super().__init__(config)
        if mode not in SUPPORTED_ABLATIONS:
            raise ValueError(f"Unsupported ablation mode: {mode}")
        self.mode = mode
        self.raw_weather_projection = TimeStepProjection(config.num_exogenous, config.d_model)
        self.raw_trend_projection = TimeStepProjection(2 * config.num_exogenous, config.d_model)
        self.early_concat_projection = TimeStepProjection(1 + 3 * config.num_exogenous, config.d_model)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        if self.mode == "none":
            return super().forward(x, return_aux=return_aux)

        x_normalized = self.revin.normalize(x)
        x_en = x_normalized[..., self.config.target_idx : self.config.target_idx + 1]
        exogenous_indices = [i for i in range(self.config.num_features) if i != self.config.target_idx]
        x_ex = x_normalized[..., exogenous_indices]
        x_ex_augmented, dynamic = self.weather_encoder(x_ex)

        e_en = self.endogenous_projection(x_en)
        if self.mode == "wo_physical_guidance":
            e_ex = self.raw_weather_projection(x_ex)
        elif self.mode in {"wo_mutation_gradient", "wo_mutation_gradient_mve"}:
            raw_and_trend = torch.cat([x_ex, dynamic["trend"]], dim=-1)
            e_ex = self.raw_trend_projection(raw_and_trend)
        elif self.mode in {"early_concat", "early_concat_static_router"}:
            mixed = torch.cat([x_en, x_ex_augmented], dim=-1)
            e_mix = self.early_concat_projection(mixed)
            e_en = e_mix
            e_ex = e_mix
        else:
            e_ex = self.exogenous_projection(x_ex_augmented)

        z_en = self.endogenous_patch_encoding(e_en)
        z_ex = self.exogenous_patch_encoding(e_ex)
        routing = self.router(z_ex)
        if self.mode in {"static_router", "early_concat_static_router"}:
            routing = torch.full_like(routing, 0.5)

        o_sse, sse_attn = self.steady_expert(z_en)
        o_mve, h_ex, weather_attn, cross_attn = self.volatility_expert(z_en, z_ex)

        if self.mode == "wo_sse":
            routing = torch.cat([torch.zeros_like(routing[..., :1]), torch.ones_like(routing[..., 1:2])], dim=-1)
        elif self.mode in {"wo_mve", "wo_mutation_gradient_mve"}:
            routing = torch.cat([torch.ones_like(routing[..., :1]), torch.zeros_like(routing[..., 1:2])], dim=-1)

        if self.mode == "wo_sse_mve":
            fused = z_en
        else:
            fused = routing[..., 0:1] * o_sse + routing[..., 1:2] * o_mve

        y_moe = self.output_projection(fused.flatten(start_dim=1))
        y_shortcut = torch.zeros_like(y_moe) if self.mode == "wo_linear" else self.linear_shortcut(x_en.squeeze(-1))
        y_norm = y_moe + y_shortcut
        y = self.revin.denormalize_target(y_norm, target_idx=self.config.target_idx)

        if not return_aux:
            return y
        return y, {
            "routing_weights": routing,
            "difference": dynamic["difference"],
            "trend": dynamic["trend"],
            "z_en": z_en,
            "z_ex": z_ex,
            "h_ex": h_ex,
            "o_sse": o_sse,
            "o_mve": o_mve,
            "fused": fused,
            "sse_attention": sse_attn,
            "weather_self_attention": weather_attn,
            "weather_power_cross_attention": cross_attn,
            "ablation_mode": self.mode,
        }
