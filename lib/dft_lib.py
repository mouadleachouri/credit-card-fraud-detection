"""PyTorch port of the target-first GPT-2 (TPU storyteller format) + tools to fine-tune it on the fraud objective.
Row text: 'is_fraud is <y>, <col> is <v>, ...' in a random column order. LLR = log p(row|1) - log p(row|0)."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from common import DATA, ROOT, folds, load

dev = "cuda"
TARGET = "is_fraud"
DV = ROOT / "external/k_davutkursun_s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep"
MJ = ROOT / "external/k_mojjeed_gpt-2-storyteller-on-a-tpu-v5e-8"
NTR, NTE = 699960, 299984


def value_strings(s):
    if s.dtype == bool:
        return np.where(s.to_numpy(), "True", "False").astype(object)
    if s.dtype.kind == "f":
        return np.array([str(float(v)) for v in s], dtype=object)
    if s.dtype.kind in "iu":
        return np.array([str(int(v)) for v in s], dtype=object)
    return s.astype(str).to_numpy(dtype=object)


class Texts:
    """Fragment tables on the GPU. Rows 0..NTR-1 = train, NTR..NTR+NTE-1 = test."""

    def __init__(self):
        tr, te = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
        og = pd.read_csv(next(p for p in (ROOT / "original").rglob("*.csv") if "transaction_id" in open(p).readline()))
        self.cols = [c for c in og.columns if c not in ("transaction_id", TARGET)]
        self.y = tr[TARGET].astype(int).to_numpy()
        fr = pd.concat([tr[self.cols], te[self.cols], og[self.cols]], ignore_index=True)
        tok = Tokenizer.from_file(str(DV / "hf/openai-community__gpt2__tokenizer.json"))
        frags, later = [], np.zeros((len(fr), len(self.cols)), np.int32)
        enc = lambda L: [e.ids for e in tok.encode_batch(L, add_special_tokens=False)]
        extra = []
        for j, c in enumerate(self.cols):
            codes, uniq = pd.factorize(value_strings(fr[c]), sort=False)
            later[:, j] = len(frags) + codes
            frags += enc([f", {c} is {v}" for v in uniq])
            extra += enc([f"{c} is {v}" for v in uniq])
        lab = enc([f"{TARGET} is 0", f"{TARGET} is 1", f", {TARGET} is 0", f", {TARGET} is 1"])
        self.lab_id = torch.tensor([len(frags), len(frags) + 1], device=dev)
        frags += lab[:2]
        used = sorted({t for f in frags + extra + lab for t in f} | {50256})
        self.vocab = np.array(used)
        rm = {t: i for i, t in enumerate(used)}
        self.eos = rm[50256]
        self.lab_len = len(lab[0])
        self.fmax = max(map(len, frags))
        G = np.full((len(frags), self.fmax), self.eos, np.int16)
        for i, f in enumerate(frags):
            G[i, :len(f)] = [rm[t] for t in f]
        self.G = torch.tensor(G, device=dev)
        self.GL = torch.tensor([len(f) for f in frags], device=dev, dtype=torch.int16)
        self.later = torch.tensor(later[: NTR + NTE], device=dev)
        self.nf = len(self.cols)
        self.L = 240

    def build(self, rows, perm, label):
        """rows [B], perm [B, nf], label [B] -> ids [B, L'], length [B] (EOS included); L' = longest text in the batch."""
        B = len(rows)
        fr = torch.cat([self.lab_id[label][:, None], torch.gather(self.later[rows].long(), 1, perm)], 1)
        tk, ln = self.G[fr].long(), self.GL[fr].long()
        valid = torch.arange(self.fmax, device=dev)[None, None] < ln[..., None]
        fl, va = tk.reshape(B, -1), valid.reshape(B, -1)
        pos = torch.cumsum(va, 1) - 1
        tot = ln.sum(1)
        Lb = int(tot.max()) + 1
        out = torch.full((B, Lb + 1), self.eos, device=dev)
        out.scatter_(1, torch.where(va, pos, torch.full_like(pos, Lb)), torch.where(va, fl, torch.full_like(fl, self.eos)))
        return out[:, :Lb], tot + 1


class Block(nn.Module):
    def __init__(s, d=768, h=12):
        super().__init__()
        s.h = h
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.fc, s.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(s, x):
        B, L, D = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B, L, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        x = x + s.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, L, D))
        return x + s.fc2(F.gelu(s.fc(s.ln2(x)), approximate="tanh"))


class GPT2(nn.Module):
    def __init__(s, V=1466, L=240, d=768, n=12):
        super().__init__()
        s.wte, s.wpe = nn.Embedding(V, d), nn.Embedding(L, d)
        s.h, s.lnf = nn.ModuleList([Block(d) for _ in range(n)]), nn.LayerNorm(d)

    def hidden(s, ids):
        x = s.wte(ids) + s.wpe.weight[: ids.shape[1]][None]
        for b in s.h:
            x = b(x)
        return s.lnf(x)

    def ll(s, ids, length, start):
        """sum of log p(token) over positions start..length-1."""
        hid = s.hidden(ids[:, :-1])
        lg = hid.float() @ s.wte.weight.float().T
        lp = -F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ids[:, 1:].reshape(-1), reduction="none").view(len(ids), -1)
        pos = torch.arange(1, ids.shape[1], device=ids.device)[None]
        return (lp * ((pos >= start) & (pos < length[:, None]))).sum(1)


def load_params(path):
    z = np.load(path, allow_pickle=False)
    m = GPT2(*z["wte"].shape[:1], z["wpe"].shape[0])
    T = lambda a: torch.tensor(np.asarray(a, dtype=np.float32))
    with torch.no_grad():
        m.wte.weight.copy_(T(z["wte"])); m.wpe.weight.copy_(T(z["wpe"]))
        m.lnf.weight.copy_(T(z["lnf_g"])); m.lnf.bias.copy_(T(z["lnf_b"]))
        for i, b in enumerate(m.h):
            for ln, k in ((b.ln1, "ln1"), (b.ln2, "ln2")):
                ln.weight.copy_(T(z[k + "_g"][i])); ln.bias.copy_(T(z[k + "_b"][i]))
            for lin, k in ((b.qkv, "attn"), (b.proj, "proj"), (b.fc, "fc"), (b.fc2, "fc2")):
                lin.weight.copy_(T(z[k + "_w"][i]).T); lin.bias.copy_(T(z[k + "_b"][i]))
    return m.to(dev)


def llr(m, tx, rows, perm):
    """per-row log p(row|1) - log p(row|0) for one column order."""
    B = len(rows)
    z, o = torch.zeros(B, dtype=torch.long, device=dev), torch.ones(B, dtype=torch.long, device=dev)
    ids, ln = tx.build(torch.cat([rows, rows]), torch.cat([perm, perm]), torch.cat([z, o]))
    s = m.ll(ids, ln, tx.lab_len)
    return s[B:] - s[:B], s


@torch.no_grad()
def score(m, tx, rows, K, seed, bs=192):
    m.eval()
    out = torch.zeros(len(rows), K, 2)
    for k in range(K):
        g = torch.Generator(device=dev).manual_seed(seed * 1000 + k)
        perm = torch.rand(len(rows), tx.nf, device=dev, generator=g).argsort(1)
        for i in range(0, len(rows), bs):
            with torch.autocast("cuda", torch.bfloat16):
                _, s = llr(m, tx, rows[i:i + bs], perm[i:i + bs])
            B = len(s) // 2
            out[i:i + B, k, 0], out[i:i + B, k, 1] = s[:B].float().cpu(), s[B:].float().cpu()
    return out.numpy()
