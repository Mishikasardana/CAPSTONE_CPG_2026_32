import types

import torch
import torch.nn.functional as F

from sutradhar_bitnet_model_v2 import BitLinear


def _labs_pqh_forward(self, x):
    threshold_mix = self.labs_threshold_mix
    scale_strength = self.labs_scale_strength
    soft_fraction = self.pqh_soft_fraction
    temperature = self.pqh_temperature

    # Exact original BitNet behavior at initialization.
    if (
        threshold_mix == 0.0
        and scale_strength == 0.0
        and soft_fraction == 0.0
    ):
        return BitLinear.forward(self, x)

    w = self.weight

    # Quantization statistics are treated as constants
    # for the straight-through gradient.
    with torch.no_grad():
        scale0 = w.abs().mean().clamp_min(1e-5)

        q0 = (w / scale0).round().clamp(-1, 1)

        positive = w.clamp_min(0)
        negative = (-w).clamp_min(0)

        gp = positive.sum(dim=1, keepdim=True) / (
            (w > 0).sum(dim=1, keepdim=True).clamp_min(1)
        )
        gn = negative.sum(dim=1, keepdim=True) / (
            (w < 0).sum(dim=1, keepdim=True).clamp_min(1)
        )

        # Asymmetric positive/negative ternary thresholds.
        tp = 0.5 * gp
        tn = 0.5 * gn

        q_labs = torch.where(
            w >= tp,
            torch.ones_like(w),
            torch.where(
                w <= -tn,
                -torch.ones_like(w),
                torch.zeros_like(w)
            )
        )

        q = torch.lerp(q0, q_labs, threshold_mix)

        # Smooth approximation for experimental PQH warmup.
        # Intermediate values are NOT hard ternary.
        if soft_fraction > 0:
            tau = (temperature * scale0).clamp_min(1e-7)
            q_soft = 0.5 * (
                torch.tanh((w - tp) / tau)
                + torch.tanh((w + tn) / tau)
            )
            q = torch.lerp(q, q_soft, soft_fraction)

        # Bounded positive/negative channel-derived scaling.
        channel_scale = ((gp + gn) / 2).clamp_min(1e-5)
        ratio = (channel_scale / scale0).clamp(0.5, 1.5)

        effective_scale = scale0 * (
            1.0 + scale_strength * (ratio - 1.0)
        )

        effective_w = q * effective_scale

    # Hard forward values with STE gradient through
    # the underlying trainable full-precision weights.
    w_ste = w + (effective_w - w).detach()

    x = self.norm(x)
    xs = x.detach().abs().amax(
        dim=-1, keepdim=True
    ).clamp_min(1e-5) / 127.0

    xq = (x / xs).round().clamp(-128, 127) * xs
    xq = x + (xq - x).detach()

    return F.linear(xq, w_ste)


def configure_labs_pqh(
    model,
    threshold_mix=0.0,
    scale_strength=0.0,
    soft_fraction=0.0,
    temperature=1.0,
):
    assert 0 <= threshold_mix <= 1
    assert 0 <= scale_strength <= 0.10
    assert 0 <= soft_fraction <= 1
    assert 0.05 <= temperature <= 1.0

    count = 0

    for layer in model.modules():
        if not isinstance(layer, BitLinear):
            continue

        layer.labs_threshold_mix = float(threshold_mix)
        layer.labs_scale_strength = float(scale_strength)
        layer.pqh_soft_fraction = float(soft_fraction)
        layer.pqh_temperature = float(temperature)

        layer.forward = types.MethodType(
            _labs_pqh_forward, layer
        )

        count += 1

    return count
