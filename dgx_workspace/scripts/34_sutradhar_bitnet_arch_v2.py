import json
from dataclasses import dataclass, asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 32000
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_layers: int = 16
    num_heads: int = 32
    num_kv_heads: int = 8
    rope_theta: float = 10000.0


class BitLinear(nn.Module):
    def __init__(self, inp, out):
        super().__init__()
        self.norm = nn.RMSNorm(inp)
        self.weight = nn.Parameter(torch.empty(out, inp))
        nn.init.normal_(self.weight, std=inp ** -0.5)

    def forward(self, x):
        w = self.weight

        # BitNet b1.58 AbsMean weight quantization.
        scale = w.detach().abs().mean().clamp_min(1e-5)
        wq = (w / scale).round().clamp(-1, 1) * scale
        wq = w + (wq - w).detach()

        # Per-token 8-bit activation quantization.
        x = self.norm(x)
        xs = x.detach().abs().amax(
            dim=-1, keepdim=True
        ).clamp_min(1e-5) / 127.0

        xq = (x / xs).round().clamp(-128, 127) * xs
        xq = x + (xq - x).detach()

        return F.linear(xq, wq)


def rotary(x, theta):
    d = x.shape[-1]
    t = x.shape[-2]

    inv = 1.0 / (
        theta ** (
            torch.arange(0, d, 2, device=x.device).float() / d
        )
    )

    positions = torch.arange(t, device=x.device).float()
    angles = torch.outer(positions, inv)

    cos = angles.cos()[None, None]
    sin = angles.sin()[None, None]

    a, b = x.float()[..., ::2], x.float()[..., 1::2]
    y = torch.stack(
        (a * cos - b * sin, a * sin + b * cos),
        dim=-1
    ).flatten(-2)

    return y.to(x.dtype)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()

        h = c.hidden_size
        self.heads = c.num_heads
        self.kv_heads = c.num_kv_heads
        self.head_dim = h // self.heads
        self.theta = c.rope_theta

        assert h % self.heads == 0
        assert self.heads % self.kv_heads == 0

        kv = self.kv_heads * self.head_dim

        self.qkv = BitLinear(h, h + 2 * kv)
        self.attn_out = BitLinear(h, h)

        self.gate_up = BitLinear(
            h, 2 * c.intermediate_size
        )
        self.down = BitLinear(
            c.intermediate_size, h
        )

    def forward(self, x):
        b, t, h = x.shape
        kv = self.kv_heads * self.head_dim

        q, k, v = self.qkv(x).split(
            [h, kv, kv], dim=-1
        )

        def shape(z, heads):
            return z.reshape(
                b, t, heads, self.head_dim
            ).transpose(1, 2)

        q = rotary(shape(q, self.heads), self.theta)
        k = rotary(shape(k, self.kv_heads), self.theta)
        v = shape(v, self.kv_heads)

        attn = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            enable_gqa=True
        )

        attn = attn.transpose(1, 2).reshape(b, t, h)
        x = x + self.attn_out(attn)

        gate, up = self.gate_up(x).chunk(2, dim=-1)
        x = x + self.down(F.silu(gate) * up)

        return x


class SutradharBitNet(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab_size, c.hidden_size)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList(
            [Block(c) for _ in range(c.num_layers)]
        )
        self.final_norm = nn.RMSNorm(c.hidden_size)
        self.lm_head = nn.Linear(
            c.hidden_size, c.vocab_size, bias=False
        )

        # Floating-point embedding/output exception.
        self.lm_head.weight = self.embed.weight

    def forward(self, ids):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))


configs = {
    "1B": Config(),
    "8B": Config(
        hidden_size=4096,
        intermediate_size=14336,
        num_layers=36,
        num_heads=32,
        num_kv_heads=8
    )
}

result = {}

for name, config in configs.items():
    with torch.device("meta"):
        model = SutradharBitNet(config)

    params = sum(p.numel() for p in model.parameters())

    result[name] = {
        "parameters": params,
        "config": asdict(config),
    }

    print(
        f"SUTRADHAR-{name}: "
        f"{params:,} parameters"
    )

# Actual forward/backward on a small architecture.
small = Config(
    vocab_size=256,
    hidden_size=128,
    intermediate_size=512,
    num_layers=2,
    num_heads=4,
    num_kv_heads=2
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SutradharBitNet(small).to(device)

ids = torch.randint(0, 256, (2, 17), device=device)

logits = model(ids[:, :-1])
loss = F.cross_entropy(
    logits.reshape(-1, 256),
    ids[:, 1:].reshape(-1)
)

loss.backward()

assert torch.isfinite(loss)
assert all(
    p.grad is not None and torch.isfinite(p.grad).all()
    for p in model.parameters()
)

print(f"Forward/backward: PASS ({device})")
print(f"Test loss: {loss.item():.5f}")
assert loss.item() < 12.0, "Initialization sanity check failed"

out = Path("configs/sutradhar_bitnet_arch_v2.json")
out.write_text(json.dumps(result, indent=2))

print("Saved:", out)
print("SUTRADHAR_BITNET_ARCH_PASS")
