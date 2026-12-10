import torch
from torch import nn


class BaselineClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        pad_idx,
        emb_dim=300,
        num_classes=2,
        pool="mean",
    ):
        super().__init__()

        if pool not in {"mean", "max", "select"}:
            raise ValueError(f"Unknown pooling type: {pool}")

        self.pad_idx = pad_idx
        self.pool = pool
        self.embedding = nn.Embedding(
            vocab_size, emb_dim, padding_idx=pad_idx
        )
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, tokens):
        x = self.embedding(tokens)  # (batch, time, emb)
        mask = (tokens != self.pad_idx).unsqueeze(-1)

        if self.pool == "mean":
            x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        elif self.pool == "max":
            x = x.masked_fill(~mask, torch.finfo(x.dtype).min)
            x = x.max(dim=1).values
        else:  
            x = x[:, 0, :]

        return self.classifier(x)  #(batch, num_classes)
    
    
#test
if __name__ == "__main__":
    model = BaselineClassifier(vocab_size=20, pad_idx=0)
    tokens = torch.tensor([[3, 4, 0], [5, 6, 7]])
    logits = model(tokens)
    print(logits.shape)