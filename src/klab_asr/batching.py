"""Length-sorted dynamic batching."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch


def length_batches(
    lengths: list[int], max_batch: int, max_samples: int | None = None
) -> Iterator[list[int]]:
    """Yield index batches, longest first, bounded by count and padded sample budget."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batch: list[int] = []
    for i in order:
        if batch:
            padded = lengths[batch[0]] * (len(batch) + 1)
            if len(batch) >= max_batch or (max_samples and padded > max_samples):
                yield batch
                batch = []
        batch.append(i)
    if batch:
        yield batch


def collate(audios: list[np.ndarray], idx: list[int], pad_multiple: int = 1, pin: bool = False):
    """Pad a batch into one [B, T] float32 tensor (page-locked if ``pin``, for async H2D)."""
    lens = [len(audios[i]) for i in idx]
    t = max(lens)
    t = -(-t // pad_multiple) * pad_multiple
    x = torch.empty((len(idx), t), dtype=torch.float32, pin_memory=pin)
    xn = x.numpy()
    for j, i in enumerate(idx):
        xn[j, : lens[j]] = audios[i]
        xn[j, lens[j] :] = 0.0
    return x, torch.tensor(lens, dtype=torch.int64, pin_memory=pin)
