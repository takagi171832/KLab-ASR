"""Greedy CTC decoding + SentencePiece detokenization."""

from __future__ import annotations

import numpy as np
import sentencepiece as spm
import torch


class CTCDecoder:
    def __init__(self, sp: spm.SentencePieceProcessor | str):
        """``sp``: a SentencePiece processor or the path of its ``.model`` file."""
        if not isinstance(sp, spm.SentencePieceProcessor):
            sp = spm.SentencePieceProcessor(model_file=str(sp))
        self.sp = sp
        self.blank = self.sp.get_piece_size()  # NeMo puts blank last

    def _ids_to_texts(self, ids: np.ndarray, keep: np.ndarray, lengths: np.ndarray) -> list[str]:
        out = []
        for row, k, n in zip(ids, keep, lengths, strict=True):
            out.append(self.sp.decode(row[:n][k[:n]].tolist()))
        return out

    def decode_torch(self, logits: torch.Tensor, lengths: torch.Tensor) -> list[str]:
        """logits: [B, T, V] (any float dtype, any device)."""
        ids = logits.argmax(-1)
        keep = ids != self.blank
        keep[:, 1:] &= ids[:, 1:] != ids[:, :-1]
        return self._ids_to_texts(ids.cpu().numpy(), keep.cpu().numpy(), lengths.cpu().numpy())

    def decode_ids(self, ids: np.ndarray, lengths: np.ndarray) -> list[str]:
        """ids: [B, T] argmax token ids."""
        keep = ids != self.blank
        keep[:, 1:] &= ids[:, 1:] != ids[:, :-1]
        return self._ids_to_texts(ids, keep, lengths)

    def decode_numpy(self, logits: np.ndarray, lengths: np.ndarray) -> list[str]:
        return self.decode_ids(logits.argmax(-1), lengths)
