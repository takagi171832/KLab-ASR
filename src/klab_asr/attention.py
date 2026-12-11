"""Inference forward for NeMo's ``RelPositionMultiHeadAttention`` (rel_pos, SDPA path).

Differences from NeMo's forward, none of which change the outputs at valid frames:

- the [B, T, T] attention mask is reduced to a key-padding mask [B, 1, 1, T] (row 0 of the
  mask, which is never a padded query). Rows of padded queries are not needed: they feed only
  padded positions, which the convolution module and the next layers mask out again.
- q, k, v come from one fused projection GEMM; both positional biases are added in one pass.
- no fp32 casts, cache handling or all-masked-row fix-ups (no row is fully masked any more).
- with ``flex=True`` the positional term is read inside FlexAttention's ``score_mod`` from the
  unshifted [B, H, T, 2T-1] matrix (``rel_shift`` is the index ``j - i + T - 1``), so the
  shifted, masked [B, H, T, T] bias is never written to memory.
"""

from __future__ import annotations

import math
import types

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import flex_attention


def _forward_flex(self, query, key, value, mask, pos_emb, cache=None):
    b, t, _ = query.shape
    h, dk = self.h, self.d_k
    qkv = F.linear(query, self._qkv_w, self._qkv_b).view(b, t, 3, h, dk)
    q, k, v = qkv.unbind(2)
    p = self.linear_pos(pos_emb).view(pos_emb.shape[0], -1, h, dk).transpose(1, 2)
    q_u = (q + self.pos_bias_u).transpose(1, 2)
    q_v = (q + self.pos_bias_v).transpose(1, 2)
    bd = torch.matmul(q_v, p.transpose(-2, -1)) * (1.0 / math.sqrt(dk))  # [B, H, T, 2T-1]
    # valid keys are a prefix, so the key mask is a per-sequence length (a reduction, which
    # inductor materializes instead of inlining it into the attention kernel)
    if mask is not None:
        klen = (~mask[:, 0, :]).sum(-1, dtype=torch.int32)
    else:
        klen = torch.full((b,), t, dtype=torch.int32, device=query.device)

    def score_mod(score, bi, hi, qi, kj):
        s = score + bd[bi, hi, qi, kj - qi + t - 1]
        return torch.where(kj >= klen[bi], -10000.0, s)

    out = flex_attention(q_u, k.transpose(1, 2), v.transpose(1, 2), score_mod=score_mod)
    return self.linear_out(out.transpose(1, 2).reshape(b, t, h * dk))


def _forward(self, query, key, value, mask, pos_emb, cache=None):
    b, t, _ = query.shape
    h, dk = self.h, self.d_k
    qkv = F.linear(query, self._qkv_w, self._qkv_b).view(b, t, 3, h, dk)
    q, k, v = qkv.unbind(2)  # [B, T, H, dk]
    p = self.linear_pos(pos_emb).view(pos_emb.shape[0], -1, h, dk).transpose(1, 2)  # [1,H,2T-1,dk]
    q_u = (q + self.pos_bias_u).transpose(1, 2)
    q_v = (q + self.pos_bias_v).transpose(1, 2)
    bd = self.rel_shift(torch.matmul(q_v, p.transpose(-2, -1)))[..., :t]
    bd = bd * (1.0 / math.sqrt(dk))
    if mask is not None:
        bd = bd.masked_fill(mask[:, :1, :].unsqueeze(1), -10000.0)
    out = F.scaled_dot_product_attention(q_u, k.transpose(1, 2), v.transpose(1, 2), attn_mask=bd)
    return self.linear_out(out.transpose(1, 2).reshape(b, t, h * dk))


def patch_rel_pos_attention(module: nn.Module, flex: bool = True) -> int:
    """Swap the forward of every rel_pos attention block under ``module``; returns the count."""
    n = 0
    for m in module.modules():
        if type(m).__name__ != "RelPositionMultiHeadAttention":
            continue
        w = torch.cat([m.linear_q.weight, m.linear_k.weight, m.linear_v.weight])
        bias = [m.linear_q.bias, m.linear_k.bias, m.linear_v.bias]
        m._qkv_w = nn.Parameter(w.detach().clone(), requires_grad=False)
        m._qkv_b = (
            nn.Parameter(torch.cat(bias).detach().clone(), requires_grad=False)
            if all(x is not None for x in bias)
            else None
        )
        m.forward = types.MethodType(_forward_flex if flex else _forward, m)
        n += 1
    return n
