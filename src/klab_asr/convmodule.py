"""Channels-last inference forward for NeMo's ``ConformerConvolution``.

NeMo transposes [B, T, D] to channels-first for 1x1 / depthwise ``Conv1d`` calls and back
around the LayerNorm (four transposes, each a full copy). Here everything stays [B, T, D]:
the pointwise convolutions are GEMMs and the depthwise convolution is a sum of shifted slices,
which ``torch.compile`` fuses with GLU, padding mask, bias and the LayerNorm input.
With ``batch_norm`` (inference statistics) the normalization is folded into the depthwise
weights and bias. Same function as NeMo's forward (no cache).
"""

from __future__ import annotations

import types

import torch
import torch.nn.functional as F
from torch import nn


def _forward(self, x, pad_mask=None, cache=None):
    x = F.glu(F.linear(x, self._pw1_w, self.pointwise_conv1.bias), dim=-1)  # [B, T, D]
    if pad_mask is not None:
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)
    t = x.shape[1]
    xp = F.pad(x, (0, 0, self._lpad, self._rpad))
    y = self._dw_b if self._dw_b is not None else 0.0
    for i in range(self._k):
        y = y + xp[:, i : i + t, :] * self._dw_w[i]
    if self._ln is not None:
        y = self._ln(y)
    y = y * torch.sigmoid(y)
    return F.linear(y, self._pw2_w, self.pointwise_conv2.bias)


def patch_conv_modules(module: nn.Module) -> int:
    n = 0
    for m in module.modules():
        if type(m).__name__ != "ConformerConvolution":
            continue
        dc = m.depthwise_conv
        lpad, rpad = getattr(dc, "_left_padding", None), getattr(dc, "_right_padding", None)
        if (
            m.pointwise_activation != "glu_"
            or m.norm_type not in ("layer_norm", "batch_norm")
            or type(m.activation).__name__ not in ("Swish", "SiLU")
            or dc.groups != dc.in_channels
            or dc.stride != (1,)
            or dc.dilation != (1,)
            or lpad is None
            or tuple(dc.padding) != (0,)
        ):
            continue

        def p(t: torch.Tensor) -> nn.Parameter:
            return nn.Parameter(t.detach().clone(), requires_grad=False)

        m._pw1_w = p(m.pointwise_conv1.weight[:, :, 0])
        m._pw2_w = p(m.pointwise_conv2.weight[:, :, 0])
        w = dc.weight[:, 0, :].float()  # [D, K]
        b = dc.bias.float() if dc.bias is not None else None
        if m.norm_type == "batch_norm":
            bn = m.batch_norm
            scale = (bn.weight.float() if bn.affine else 1.0) / torch.sqrt(
                bn.running_var.float() + bn.eps
            )
            shift = (bn.bias.float() if bn.affine else 0.0) - bn.running_mean.float() * scale
            w = w * scale[:, None]
            b = shift if b is None else b * scale + shift
            m._ln = None
        else:
            m._ln = m.batch_norm  # NeMo's name for the LayerNorm
        dt = dc.weight.dtype
        m._dw_w = p(w.t().to(dt))  # [K, D]
        m._dw_b = p(b.to(dt)) if b is not None else None
        m._k, m._lpad, m._rpad = dc.kernel_size[0], lpad, rpad
        m.forward = types.MethodType(_forward, m)
        n += 1
    return n
