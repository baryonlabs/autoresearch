"""Reference: dependency-free chunked (gated) linear attention — O(L) compute & memory.

A self-contained starting point for agents iterating on `train.py`. This is NOT wired into the repo's
GPT block; it shows the math. Adapt it into `CausalSelfAttention` (keep rotary / GQA / value-embeddings;
swap only the token-mixing core). For exact recall, keep the data-dependent decay gate (set `gated=True`)
— pure linear attention (gated=False) is weak at associative recall.

Equivalence: the chunked form below matches a naive O(L²) decayed-linear-attention reference to ~1e-6
(validated in hongsw/pi-agent-webservice-kit). Inference can run as an O(1)-state recurrence (no KV cache).

For a vetted, kernel-optimized version use `flash-linear-attention` (DeltaNet/GatedDeltaNet/RetNet, bf16).
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class ChunkedLinearAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, chunk: int = 64, gated: bool = True,
                 decay_floor: float = 0.9):
        super().__init__()
        assert d_model % n_head == 0
        self.h, self.dh, self.chunk = n_head, d_model // n_head, chunk
        self.gated, self.decay_floor = gated, decay_floor
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        if gated:
            self.decay = nn.Linear(d_model, n_head)
            nn.init.constant_(self.decay.bias, 4.0)  # start ~no forgetting

    def forward(self, x):                                   # x: [B, L, d] -> [B, L, d]
        B, L, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        sh = lambda t: t.view(B, L, self.h, self.dh).transpose(1, 2)   # [B,H,L,dh]
        q, k, v = sh(q), sh(k), sh(v)
        qf, kf = F.elu(q) + 1.0, F.elu(k) + 1.0            # feature map (>=0)
        if self.gated:
            a = torch.sigmoid(self.decay(x)).transpose(1, 2)
            a = self.decay_floor + (1 - self.decay_floor) * a          # [B,H,L] decay in (floor,1)
        else:
            a = torch.ones(B, self.h, L, device=x.device, dtype=x.dtype)
        S = torch.zeros(B, self.h, self.dh, self.dh, device=x.device, dtype=x.dtype)  # running state
        z = torch.zeros(B, self.h, self.dh, device=x.device, dtype=x.dtype)
        out = torch.empty(B, self.h, L, self.dh, device=x.device, dtype=x.dtype)
        for c0 in range(0, L, self.chunk):                 # O(L) chunks, no L x L matrix
            c1 = min(c0 + self.chunk, L); C = c1 - c0
            qc, kc, vc, ac = qf[:, :, c0:c1], kf[:, :, c0:c1], v[:, :, c0:c1], a[:, :, c0:c1]
            g = torch.cumprod(ac, -1)                                   # within-chunk decay
            idx = torch.arange(C, device=x.device)
            causal = (idx[None, :] <= idx[:, None])[None, None]
            ratio = torch.where(causal, g[..., :, None] / g[..., None, :], torch.zeros(1, device=x.device))
            sc = (qc @ kc.transpose(-1, -2)) * ratio                    # intra-chunk [B,H,C,C]
            o_in = sc @ vc; den_in = sc.sum(-1)
            o_cr = g[..., :, None] * (qc @ S)                           # carry contribution
            den_cr = g * (qc * z[:, :, None, :]).sum(-1)
            out[:, :, c0:c1] = (o_in + o_cr) / (den_in + den_cr).clamp_min(1e-6)[..., None]
            gC = g[..., -1]; re = gC[..., None] / g                     # update carry to chunk end
            kf_s = kc * re[..., None]
            S = gC[..., None, None] * S + torch.einsum("bhcd,bhce->bhde", kf_s, vc)
            z = gC[..., None] * z + kf_s.sum(2)
        return self.o(out.transpose(1, 2).reshape(B, L, -1))


if __name__ == "__main__":
    m = ChunkedLinearAttention(256, 4, chunk=64)
    x = torch.randn(2, 192, 256)
    print("out:", tuple(m(x).shape))   # (2, 192, 256)
