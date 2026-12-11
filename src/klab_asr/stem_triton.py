"""Fused Triton kernel for the first two stages of the dw_striding subsampling.

Computes, for every output position of the second stage,

    dw3x3_s2( mask1 * relu( conv3x3_s2_1toC( mask0 * x ) ) )

without writing the C-channel first-stage activation (the largest tensor in the whole
encoder: [B, T/2, F/2, C]) to memory. The first stage is recomputed per tap in fp32
registers instead (81 MACs per output, negligible next to the memory traffic it saves).
Output layout is channels-last [B, T/4, F/4, C].
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _stem_kernel(
    x_ptr,
    len_ptr,
    w0_ptr,
    b0_ptr,
    w1_ptr,
    b1_ptr,
    y_ptr,
    T,
    F,
    T1,
    F1,
    T2,
    F2,
    C: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(1)
    pos = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
    n_out = T2 * F2
    valid = pos < n_out
    t2 = pos // F2
    f2 = pos % F2
    c = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    l0 = tl.load(len_ptr + b)
    l1 = (l0 - 1) // 2 + 1
    b0 = tl.load(b0_ptr + c)
    acc = tl.zeros((BLOCK_P, BLOCK_C), dtype=tl.float32) + tl.load(b1_ptr + c)[None, :]
    x_base = x_ptr + b.to(tl.int64) * T * F
    for i in tl.static_range(3):
        for j in tl.static_range(3):
            t1 = 2 * t2 + i - 1
            f1 = 2 * f2 + j - 1
            in1 = valid & (t1 >= 0) & (t1 < T1) & (t1 < l1) & (f1 >= 0) & (f1 < F1)
            h = tl.zeros((BLOCK_P, BLOCK_C), dtype=tl.float32) + b0[None, :]
            for a in tl.static_range(3):
                for k in tl.static_range(3):
                    t0 = 2 * t1 + a - 1
                    f0 = 2 * f1 + k - 1
                    in0 = in1 & (t0 >= 0) & (t0 < T) & (t0 < l0) & (f0 >= 0) & (f0 < F)
                    xv = tl.load(x_base + t0 * F + f0, mask=in0, other=0.0).to(tl.float32)
                    w = tl.load(w0_ptr + (a * 3 + k) * C + c)
                    h += xv[:, None] * w[None, :]
            h = tl.where(in1[:, None], tl.maximum(h, 0.0), 0.0)
            acc += h * tl.load(w1_ptr + (i * 3 + j) * C + c)[None, :]
    y_off = (b.to(tl.int64) * n_out + pos)[:, None] * C + c[None, :]
    tl.store(y_ptr + y_off, acc.to(y_ptr.dtype.element_ty), mask=valid[:, None])


def stem(
    x: torch.Tensor,
    lengths: torch.Tensor,
    w0,
    b0,
    w1,
    b1,
    block_p: int = 32,
    block_c: int = 32,
    num_warps: int = 4,
):
    """x [B, T, F] (any float dtype), lengths [B] -> [B, T2, F2, C] in x.dtype.

    w0, w1: [9, C] fp32 (tap-major), b0, b1: [C] fp32.
    """
    bsz, t, f = x.shape
    c = w0.shape[1]
    t1, f1 = (t - 1) // 2 + 1, (f - 1) // 2 + 1
    t2, f2 = (t1 - 1) // 2 + 1, (f1 - 1) // 2 + 1
    y = torch.empty((bsz, t2, f2, c), device=x.device, dtype=x.dtype)
    assert c % block_c == 0
    grid = (triton.cdiv(t2 * f2, block_p), bsz, c // block_c)
    _stem_kernel[grid](
        x.contiguous(),
        lengths.to(torch.int32).contiguous(),
        w0,
        b0,
        w1,
        b1,
        y,
        t,
        f,
        t1,
        f1,
        t2,
        f2,
        C=c,
        BLOCK_P=block_p,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return y
