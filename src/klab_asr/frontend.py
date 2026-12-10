"""Log-mel frontend numerically equivalent to NeMo's AudioToMelSpectrogramPreprocessor (eval).

Self-contained (no NeMo import) so the optimized engines only need torch + the backend.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

N_FFT = 512
HOP = 160
WIN = 400
PREEMPH = 0.97
LOG_GUARD = 2.0**-24
STD_EPS = 1e-5
PAD_TO = 16


class LogMelFrontend(nn.Module):
    def __init__(self, fb: np.ndarray, window: np.ndarray):
        super().__init__()
        self.register_buffer("fb", torch.as_tensor(fb, dtype=torch.float32).reshape(80, -1))
        win = torch.as_tensor(window, dtype=torch.float32)
        # torch.stft centers a win_length window inside n_fft; do it once up front.
        lpad = (N_FFT - WIN) // 2
        self.register_buffer("window", nn.functional.pad(win, (lpad, N_FFT - WIN - lpad)))

    @staticmethod
    def feat_lengths(num_samples: torch.Tensor) -> torch.Tensor:
        return torch.div(num_samples, HOP, rounding_mode="floor")

    @torch.no_grad()
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B, T] float32 waveform, lengths: [B] int64 -> ([B, 80, T'], [B])."""
        x = x.float()
        seq_len = self.feat_lengths(lengths)
        tmask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        x = torch.cat((x[:, :1], x[:, 1:] - PREEMPH * x[:, :-1]), dim=1).masked_fill(~tmask, 0.0)
        spec = torch.stft(
            x,
            n_fft=N_FFT,
            hop_length=HOP,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        power = spec.real.square() + spec.imag.square()
        feats = torch.log(torch.matmul(self.fb, power) + LOG_GUARD)

        # per-feature normalization over the valid frames (unbiased std, like NeMo)
        t = feats.shape[-1]
        valid = (torch.arange(t, device=x.device)[None, :] < seq_len[:, None]).unsqueeze(1)
        n = seq_len.to(feats.dtype)[:, None]
        mean = feats.masked_fill(~valid, 0.0).sum(-1) / n
        centered = (feats - mean.unsqueeze(-1)).masked_fill(~valid, 0.0)
        std = torch.sqrt(centered.square().sum(-1) / (n - 1.0)).nan_to_num(0.0) + STD_EPS
        feats = centered / std.unsqueeze(-1)

        rem = t % PAD_TO
        if rem:
            feats = nn.functional.pad(feats, (0, PAD_TO - rem))
        return feats, seq_len
