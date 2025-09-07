import torch.nn as nn
import torch

class FusionTransformer(nn.Module):
    def __init__(self, embed_dim=512, num_heads=4, num_layers=2, sequence_len=5):
        super(FusionTransformer, self).__init__()
        self.fusion_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, sequence_len + 1, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        B = x.shape[0]
        fusion_token = self.fusion_token.expand(B, -1, -1)
        x = torch.cat([fusion_token, x], dim=1)
        x = x + self.pos_embed[:, :x.size(1), :]
        out = self.encoder(x)
        return out[:, 0]