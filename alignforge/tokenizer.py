"""Character-level tokenizer: tiny, deterministic and lets the whole lab run on a CPU."""

from __future__ import annotations

import torch

PAD, BOS, EOS, UNK = 0, 1, 2, 3
ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,:?!'-\n"


class CharTokenizer:
    def __init__(self, alphabet: str = ALPHABET):
        self.alphabet = alphabet
        self.stoi = {c: i + 4 for i, c in enumerate(alphabet)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.vocab_size = len(alphabet) + 4
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = PAD, BOS, EOS, UNK

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        ids = [self.stoi.get(c, UNK) for c in text]
        return ([BOS] if bos else []) + ids + ([EOS] if eos else [])

    def decode(self, ids, skip_special: bool = True) -> str:
        out = []
        for i in (ids.tolist() if isinstance(ids, torch.Tensor) else ids):
            if i == EOS and skip_special:
                break
            if i in self.itos:
                out.append(self.itos[i])
            elif not skip_special:
                out.append({PAD: "<pad>", BOS: "<bos>", EOS: "<eos>", UNK: "<unk>"}.get(i, "?"))
        return "".join(out)

    def pad_batch(self, seqs: list[list[int]], length: int | None = None) -> torch.Tensor:
        n = length or max(len(s) for s in seqs)
        return torch.tensor([s + [PAD] * (n - len(s)) for s in seqs], dtype=torch.long)
