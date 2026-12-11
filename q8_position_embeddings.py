import torch
from torch import nn

from q4_attention_model import AttentionClassifier


class PositionAttentionClassifier(AttentionClassifier):
    """Q4 simple attention with optional learned position embeddings."""

    def __init__(self, vocab_size, pad_idx, emb_dim=300, num_classes=2,
                 max_length=256, use_positions=True):
        super().__init__(vocab_size, pad_idx, emb_dim, num_classes, pool="select")
        self.use_positions = use_positions
        if use_positions:
            self.position_embedding = nn.Embedding(max_length, emb_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.05)

    def forward(self, tokens):
        if not self.use_positions:
            return super().forward(tokens)
        mask = tokens != self.pad_idx
        x = self.embedding(tokens)
        positions = torch.arange(tokens.size(1), device=tokens.device)
        x = x + self.position_embedding(positions).unsqueeze(0)
        scores = torch.bmm(x, x.transpose(1, 2))
        scores = scores.masked_fill(~mask.unsqueeze(1), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        attended = torch.bmm(weights, x)
        return self.classifier(attended[:, 0, :])
