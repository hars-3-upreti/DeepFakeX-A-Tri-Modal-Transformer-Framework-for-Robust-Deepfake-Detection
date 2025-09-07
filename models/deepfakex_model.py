import torch
import torch.nn as nn
from models.spatial_encoder import SpatialEncoder
from models.frequency_encoder import FrequencyEncoder
from models.temporal_module import TemporalTransformer
from models.fusion_transformer import FusionTransformer

class DeepFakeXModel(nn.Module):
    def __init__(self, embed_dim=512, sequence_len=5):
        super(DeepFakeXModel, self).__init__()
        self.sequence_len = sequence_len
        self.embed_dim = embed_dim

        self.spatial_encoder = SpatialEncoder(output_dim=embed_dim)
        self.freq_encoder = FrequencyEncoder(output_dim=embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.fusion_proj = nn.Linear(embed_dim * 2, embed_dim)

        self.temporal_transformer = TemporalTransformer(embed_dim=embed_dim, sequence_len=sequence_len)
        self.fusion_transformer = FusionTransformer(embed_dim=embed_dim, sequence_len=sequence_len)

        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

    def forward(self, spatial_input, freq_input):
        B, T, C, H, W = spatial_input.shape
        spatial_input = spatial_input.view(B * T, C, H, W)
        freq_input = freq_input.view(B * T, 1, H, W)

        spatial_feats = self.spatial_encoder(spatial_input)
        freq_feats = self.freq_encoder(freq_input)

        fused_feats = torch.cat([spatial_feats, freq_feats], dim=-1)
        fused_feats = self.fusion_proj(fused_feats)
        fused_feats = fused_feats.view(B, T, self.embed_dim)
        fused_feats = self.norm(fused_feats)

        temporal_out = self.temporal_transformer(fused_feats)
        fused = self.fusion_transformer(temporal_out)

        return self.classifier(fused)