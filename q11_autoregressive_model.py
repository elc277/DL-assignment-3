import torch
from torch import nn

from q9_transformer_model import TransformerBlock


class AutoregressiveTransformer(nn.Module):
    def __init__(self, vocab_size, emb_dim=120, heads=6,
                 max_length=256, dropout=0.1, layers=3):
        super().__init__()
        self.max_length = max_length
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.position_embedding = nn.Embedding(max_length, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(emb_dim, heads, dropout)
            for _ in range(layers)
        ])
        self.classifier = nn.Linear(emb_dim, vocab_size)

    def forward(self, tokens):
        if tokens.ndim != 2 or not 1 <= tokens.size(1) <= self.max_length:
            raise ValueError("expected tokens of shape (B, T), 1 <= T <= max_length")
        positions = torch.arange(tokens.size(1), device=tokens.device)
        x = self.embedding(tokens) + self.position_embedding(positions)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, causal=True)
        return self.classifier(x)
