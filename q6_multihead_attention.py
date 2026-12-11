import math

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim=300, heads=6):
        super().__init__()
        if heads < 1 or emb_dim % heads != 0:
            raise ValueError("emb_dim must be divisible by a positive heads")
        self.heads = heads
        self.head_dim = emb_dim // heads
        self.toqueries = nn.Linear(emb_dim, emb_dim)
        self.tokeys = nn.Linear(emb_dim, emb_dim)
        self.tovalues = nn.Linear(emb_dim, emb_dim)
        self.unifyheads = nn.Linear(emb_dim, emb_dim)

    def forward(self, x, mask=None, causal=False):
        b, t, e = x.shape
        h, d = self.heads, self.head_dim
        q = self.toqueries(x).reshape(b, t, h, d).transpose(1, 2)
        k = self.tokeys(x).reshape(b, t, h, d).transpose(1, 2)
        v = self.tovalues(x).reshape(b, t, h, d).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        if causal:
            future = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(future, float("-inf"))
        assert scores.shape == (b, h, t, t)
        # Avoid NaNs if a query has no valid keys (e.g. all-padding input).
        valid = torch.isfinite(scores).any(dim=-1, keepdim=True)
        scores = torch.where(valid, scores, torch.zeros_like(scores))
        weights = torch.softmax(scores, dim=-1)
        weights = weights.masked_fill(~valid, 0.0)
        z = weights @ v
        assert z.shape == (b, h, t, d)
        z = z.transpose(1, 2).reshape(b, t, e)
        z = self.unifyheads(z)
        if mask is not None:
            z = z.masked_fill(~mask.unsqueeze(-1), 0.0)
        return z


class FullAttentionClassifier(nn.Module):
    def __init__(self, vocab_size, pad_idx, emb_dim=300, num_classes=2,
                 heads=6, pool="select"):
        super().__init__()
        if pool not in {"max", "select"}:
            raise ValueError(f"Unknown pooling type: {pool}")
        self.pad_idx = pad_idx
        self.pool = pool
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.embedding.weight[pad_idx].zero_()
        self.attention = MultiHeadAttention(emb_dim, heads)
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, tokens):
        mask = tokens != self.pad_idx
        x = self.attention(self.embedding(tokens), mask)
        if self.pool == "max":
            x = x.masked_fill(~mask.unsqueeze(-1), torch.finfo(x.dtype).min)
            pooled = x.max(dim=1).values
            pooled = torch.where(mask.any(dim=1, keepdim=True), pooled, 0.0)
        else:
            pooled = x[:, 0, :]
        return self.classifier(pooled)
