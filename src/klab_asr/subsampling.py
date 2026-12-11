"""Faster equivalent of NeMo's masked ``dw_striding`` ConvSubsampling (inference only).

NeMo runs the 8x ``dw_striding`` stack as channels-first convolutions and multiplies the full
[B, C, T, F] activation by a time mask before *every* layer (9 passes). Two changes:

- Masks in front of pointwise convolutions and ReLUs only zero positions that the next mask
  zeros anyway, so masking once after each strided stage gives the same output.
- Everything runs channels-last ([B, T, F, C]). The 1->C stem and the depthwise convolutions
  are written as sums of strided slices and the pointwise convolutions as GEMMs, so
  ``torch.compile`` fuses stem + bias + ReLU + mask into one kernel instead of a cuDNN call on
  a single input channel followed by separate elementwise passes. The output projection
  weight is permuted once so the flatten needs no transpose.

Same function as NeMo's module; bf16 rounding differs by at most an ulp.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _out_len(lengths: torch.Tensor) -> torch.Tensor:
    # kernel 3, stride 2, padding 1 (all three strided convs of dw_striding)
    return torch.div(lengths - 1, 2, rounding_mode="floor") + 1


def _tmask(lengths: torch.Tensor, t: int, dtype: torch.dtype) -> torch.Tensor:
    """[B, t, 1, 1] time mask."""
    return (torch.arange(t, device=lengths.device)[None, :] < lengths[:, None]).to(dtype)[
        :, :, None, None
    ]


def _conv3x3_s2(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """3x3 / stride 2 / padding 1 per channel. x [B, T, F, C] or [B, T, F, 1]; w [C, 3, 3]."""
    t, f = x.shape[1], x.shape[2]
    t1, f1 = (t - 1) // 2 + 1, (f - 1) // 2 + 1
    xp = F.pad(x, (0, 0, 1, 1, 1, 1))
    out = b
    for i in range(3):
        for j in range(3):
            out = out + xp[:, i : i + 2 * t1 - 1 : 2, j : j + 2 * f1 - 1 : 2, :] * w[:, i, j]
    return out


class FastDwStriding(nn.Module):
    def __init__(self, pre_encode: nn.Module):
        super().__init__()
        c = pre_encode.conv
        ch = c[0].out_channels

        def p(t: torch.Tensor) -> nn.Parameter:
            return nn.Parameter(t.detach().clone(), requires_grad=False)

        self.w0, self.b0 = p(c[0].weight[:, 0]), p(c[0].bias)  # stem 1 -> C
        self.w1, self.b1 = p(c[2].weight[:, 0]), p(c[2].bias)  # depthwise
        self.pw1w, self.pw1b = p(c[3].weight[:, :, 0, 0]), p(c[3].bias)
        self.w2, self.b2 = p(c[5].weight[:, 0]), p(c[5].bias)
        self.pw2w, self.pw2b = p(c[6].weight[:, :, 0, 0]), p(c[6].bias)
        ow = pre_encode.out.weight
        f3 = ow.shape[1] // ch
        # NeMo flattens (C, F); channels-last flattens (F, C)
        self.ow = p(ow.reshape(-1, ch, f3).transpose(1, 2).reshape(ow.shape[0], -1))
        self.ob = p(pre_encode.out.bias)
        # tap-major fp32 copies for the fused Triton stem (see stem_triton.py)
        self.register_buffer("_w0t", self.w0.detach().float().reshape(ch, 9).t().contiguous())
        self.register_buffer("_w1t", self.w1.detach().float().reshape(ch, 9).t().contiguous())
        self.register_buffer("_b0f", self.b0.detach().float().clone())
        self.register_buffer("_b1f", self.b1.detach().float().clone())
        self.use_triton = True

    @staticmethod
    def supports(pre_encode: nn.Module) -> bool:
        c = getattr(pre_encode, "conv", None)
        if type(c).__name__ != "MaskedConvSequential" or len(c) != 8:
            return False
        kinds = [type(m).__name__ for m in c]
        convs = [c[i] for i in (0, 2, 5)]
        return (
            kinds == ["Conv2d", "ReLU", "Conv2d", "Conv2d", "ReLU", "Conv2d", "Conv2d", "ReLU"]
            and c[0].in_channels == 1
            and c[2].groups == c[2].in_channels
            and c[5].groups == c[5].in_channels
            and all(
                m.kernel_size == (3, 3) and m.stride == (2, 2) and m.padding == (1, 1)
                for m in convs
            )
            and c[3].kernel_size == (1, 1)
            and c[6].kernel_size == (1, 1)
        )

    @torch.compiler.disable
    def _stem(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        from .stem_triton import stem

        # the buffers follow .to(dtype); the kernel wants fp32 weights
        return stem(
            x, lengths, self._w0t.float(), self._b0f.float(), self._w1t.float(), self._b1f.float()
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        """x: [B, T, F] features, lengths: [B] -> ([B, T/8, d_model], [B])."""
        l1 = _out_len(lengths)
        l2 = _out_len(l1)
        if self.use_triton and x.is_cuda:
            y = self._stem(x, lengths)
        else:
            x = (x * _tmask(lengths, x.shape[1], x.dtype)[..., 0]).unsqueeze(-1)
            y = _conv3x3_s2(x, self.w0, self.b0)
            y = torch.relu(y) * _tmask(l1, y.shape[1], y.dtype)
            y = _conv3x3_s2(y, self.w1, self.b1)
        y = torch.relu(F.linear(y, self.pw1w, self.pw1b)) * _tmask(l2, y.shape[1], y.dtype)
        l3 = _out_len(l2)
        y = _conv3x3_s2(y, self.w2, self.b2)
        y = torch.relu(F.linear(y, self.pw2w, self.pw2b)) * _tmask(l3, y.shape[1], y.dtype)
        b, t, f, c = y.shape
        return F.linear(y.reshape(b, t, f * c), self.ow, self.ob), l3
