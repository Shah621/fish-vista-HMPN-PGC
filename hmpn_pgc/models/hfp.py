import torch
import torch.nn as nn
from .csaf import CrossScaleAttentionFusion

class HierarchicalFeaturePyramid(nn.Module):
    def __init__(self, in_channels_list, out_channels=256):
        super().__init__()
        
        # 1x1 convolutions to unify channel dimensions across scales
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_c, out_channels, kernel_size=1)
            for in_c in in_channels_list
        ])
        
        # Cross-Scale Attention Fusion (CSAF) blocks between adjacent scales
        self.csaf_blocks = nn.ModuleList([
            CrossScaleAttentionFusion(embed_dim=out_channels, num_heads=8)
            for _ in range(len(in_channels_list) - 1)
        ])
        
    def forward(self, features):
        """
        features: list of 4 tensors from backbone [F1, F2, F3, F4]
        F1 is finest scale (e.g., 112x112), F4 is coarsest (e.g., 14x14).
        """
        # Apply 1x1 convs to unify channel dimension to out_channels (e.g., 256)
        fused_features = [conv(f) for conv, f in zip(self.lateral_convs, features)]
        
        # Apply CSAF sequentially between adjacent levels
        # Pass 1: F1 <-> F2, F2 <-> F3, F3 <-> F4
        for i in range(len(self.csaf_blocks)):
            f_fine, f_coarse = self.csaf_blocks[i](fused_features[i], fused_features[i+1])
            fused_features[i] = f_fine
            fused_features[i+1] = f_coarse
            
        return fused_features
