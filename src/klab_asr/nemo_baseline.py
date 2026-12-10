"""Baseline: stock NeMo ``ASRModel.transcribe()`` as documented in the model card.

On GPU the weights are cast to bf16 like ``haas_asr.load_model`` does for Haas/Parakeet,
so the baseline is measured the same way as the comparison models.
"""

from __future__ import annotations

import numpy as np
import torch

from . import nemo_path

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class NemoBaseline:
    def __init__(
        self, model: str = "", device: str = "cuda", dtype: str = "bf16", batch_size: int = 4
    ):
        from nemo.collections.asr.models import ASRModel

        self.name = f"nemo-{device}-{dtype}-bs{batch_size}"
        self.device = device
        self.batch_size = batch_size
        self.model = ASRModel.restore_from(
            nemo_path(model) if model else nemo_path(), map_location=device
        ).eval()
        if dtype != "fp32":
            self.model = self.model.to(DTYPES[dtype])

    def transcribe(self, audios: list[np.ndarray]) -> list[str]:
        out = self.model.transcribe(audios, batch_size=self.batch_size, verbose=False)
        if isinstance(out, tuple):
            out = out[0]
        return [(h.text if hasattr(h, "text") else h).strip() for h in out]

    def synchronize(self) -> None:
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
