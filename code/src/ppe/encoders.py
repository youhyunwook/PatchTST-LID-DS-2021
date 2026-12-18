"""PatchTST encoders with different patch embeddings (P2).

recording_level / round4 PatchTST (hids.models.PatchTSTEncoder) turns a patch of P events into ONE vector by
AVERAGING the event embeddings, and turns the patch output back into P event outputs by REPEATING it. Both steps
throw away the order of the events inside a patch (a patch is a bag of syscalls). The original PatchTST instead
projects the flattened patch linearly. Since the attack signal of LID-DS 2021 is the exact order of a few syscalls
inside a thread (new 3-grams), this order loss is a confound in every earlier PatchTST result.

  mean  = hids.models.PatchTSTEncoder (control, identical computation)
  lin   = flattened patch [P * d] -> Linear -> d  (order-preserving patch embedding, PatchTST style)
          patch output d -> Linear -> [P * d]     (order-preserving "flatten head" back to event outputs)
          patch stride S (S = P: no overlap; S < P: overlapping patches, event output = mean over covering patches)
Transformer stack, positional embedding, norm, depth and width are the same as the control.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinPatchEncoder(nn.Module):
    def __init__(self, cfg, patch, stride):
        super().__init__()
        m = cfg["model"]
        d = m["dim"]
        self.p, self.s, self.d = int(patch), int(stride), d
        max_seq = cfg["data"]["seq_len"]
        n_patch = (max(max_seq, self.p) - self.p + self.s - 1) // self.s + 1
        self.inp = nn.Linear(self.p * d, d)
        self.out = nn.Linear(d, self.p * d)
        self.pos = nn.Parameter(torch.zeros(1, n_patch, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=m["heads"], dim_feedforward=d * 3, dropout=m["dropout"],
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=m["layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out_norm = nn.LayerNorm(d)

    def forward(self, x, lengths=None):
        b, length, d = x.shape
        need = max(length, self.p)
        pad = (-(need - self.p)) % self.s + (need - length)
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        L = x.shape[1]
        y = x.unfold(1, self.p, self.s)                      # [b, n, d, p]
        n = y.shape[1]
        y = y.permute(0, 1, 3, 2).reshape(b, n, self.p * d)  # event order kept inside the patch
        y = self.encoder(self.inp(y) + self.pos[:, :n])
        y = self.norm(y)
        z = self.out(y)                                      # [b, n, p * d]
        if self.s == self.p:
            ev = z.reshape(b, n * self.p, d)
        else:                                                # overlap: average the outputs of covering patches
            cols = z.reshape(b, n, self.p, d).permute(0, 3, 2, 1).reshape(b, d * self.p, n)
            ev = F.fold(cols, (L, 1), (self.p, 1), stride=(self.s, 1)).reshape(b, d, L).transpose(1, 2)
            cnt = F.fold(torch.ones(1, self.p, n, device=x.device, dtype=cols.dtype), (L, 1), (self.p, 1),
                         stride=(self.s, 1)).reshape(1, L, 1)
            ev = ev / cnt
        return self.out_norm(ev[:, :length])


# encoder name -> (kind, patch, stride); every PatchTST variant is bidirectional (no next-event SSL head)
VARIANTS = {
    "pt_mean": ("mean", 8, 8),
    "pt_lin": ("lin", 8, 8),
    "pt_lin_p4": ("lin", 4, 4),
    "pt_lin_ov": ("lin", 8, 4),
}


def make(name, cfg):
    kind, p, s = VARIANTS[name]
    if kind == "mean":
        from hids.models import PatchTSTEncoder
        c = {**cfg, "model": {**cfg["model"], "patch_size": p}}
        return PatchTSTEncoder(c)
    return LinPatchEncoder(cfg, p, s)
