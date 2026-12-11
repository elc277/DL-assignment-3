import torch
from torch import nn

from q6_multihead_attention import MultiHeadAttention


class TransformerBlock(nn.Module):
    def __init__(self, emb_dim=300, heads=6, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(emb_dim, heads)
        self.norm1 = nn.LayerNorm(emb_dim)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.ReLU(),
            nn.Linear(4 * emb_dim, emb_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None, causal=False):
        x = self.norm1(x + self.dropout(self.attention(x, mask, causal)))
        x = self.norm2(x + self.dropout(self.feedforward(x)))
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        return x


class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, pad_idx, emb_dim=300, num_classes=2,
                 heads=6, max_length=256, dropout=0.1, layers=3):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.position_embedding = nn.Embedding(max_length, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(emb_dim, heads, dropout) for _ in range(layers)
        ])
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, tokens):
        mask = tokens != self.pad_idx
        positions = torch.arange(tokens.size(1), device=tokens.device)
        x = self.embedding(tokens) + self.position_embedding(positions).unsqueeze(0)
        x = self.dropout(x)
        for block in self.blocks:
            x = block(x, mask)
        return self.classifier(x[:, 0, :])
