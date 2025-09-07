import torch.nn as nn
import torch

class TemporalTransformer(nn.Module):
    def __init__(self, embed_dim=512, num_layers=2, num_heads=4, sequence_len=5):
        super(TemporalTransformer, self).__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, sequence_len, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        x = x + self.pos_embed[:, :x.size(1), :]
        return self.transformer(x)