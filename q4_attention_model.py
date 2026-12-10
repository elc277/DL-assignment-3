import torch
from torch import nn


class AttentionClassifier(nn.Module):
    def __init__(
        self, vocab_size, pad_idx, emb_dim=300, num_classes=2, pool="max"
    ):
        super().__init__()
        if pool not in {"max", "select"}:
            raise ValueError(f"Unknown pooling type: {pool}")

        self.pad_idx = pad_idx
        self.pool = pool
        self.embedding = nn.Embedding(
            vocab_size, emb_dim, padding_idx=pad_idx
        )
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.embedding.weight[pad_idx].zero_()
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, tokens):
        mask = tokens != self.pad_idx
        x = self.embedding(tokens)

        scores = torch.bmm(x, x.transpose(1, 2))
        scores = scores.masked_fill(
            ~mask.unsqueeze(1), torch.finfo(scores.dtype).min
        )
        weights = torch.softmax(scores, dim=-1)
        attended = torch.bmm(weights, x)

        if self.pool == "max":
            attended = attended.masked_fill(
                ~mask.unsqueeze(-1), torch.finfo(attended.dtype).min
            )
            pooled = attended.max(dim=1).values
        else:
            pooled = attended[:, 0, :]

        return self.classifier(pooled)