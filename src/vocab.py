import json
from collections import Counter
from typing import List, Dict

PAD = "<pad>"
SOS = "<sos>"
EOS = "<eos>"
UNK = "<unk>"

class Vocab:
    def __init__(self, min_freq: int = 3, max_size: int = None):
        self.min_freq = min_freq
        self.max_size = max_size
        self.stoi: Dict[str, int] = {}
        self.itos: List[str] = []

    def build(self, corpus_tokens: List[List[str]]):
        counter = Counter()
        for toks in corpus_tokens:
            counter.update(toks)
        # special tokens first
        self.itos = [PAD, SOS, EOS, UNK]
        for w, c in counter.most_common():
            if c < self.min_freq:
                continue
            if w in set(self.itos):
                continue
            self.itos.append(w)
            if self.max_size and len(self.itos) >= self.max_size:
                break
        self.stoi = {w:i for i, w in enumerate(self.itos)}

    @property
    def pad_idx(self): return self.stoi[PAD]
    @property
    def sos_idx(self): return self.stoi[SOS]
    @property
    def eos_idx(self): return self.stoi[EOS]
    @property
    def unk_idx(self): return self.stoi[UNK]

    def encode(self, tokens: List[str], max_len: int) -> List[int]:
        ids = [self.sos_idx] + [self.stoi.get(t, self.unk_idx) for t in tokens][:max_len-2] + [self.eos_idx]
        # pad
        if len(ids) < max_len:
            ids += [self.pad_idx] * (max_len - len(ids))
        else:
            ids = ids[:max_len]
            if ids[-1] != self.eos_idx:
                ids[-1] = self.eos_idx
        return ids

    def decode(self, ids: List[int]) -> List[str]:
        inv = self.itos
        toks = []
        for i in ids:
            tok = inv[i]
            if tok in (PAD, SOS, EOS):
                if tok == EOS:
                    break
                continue
            toks.append(tok)
        return toks

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.itos, "min_freq": self.min_freq}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        d = json.load(open(path, "r", encoding="utf-8"))
        v = cls(min_freq=d.get("min_freq", 1))
        v.itos = d["itos"]
        v.stoi = {w:i for i,w in enumerate(v.itos)}
        return v
