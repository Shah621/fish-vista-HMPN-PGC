import torch
import torch.nn as nn

class PhylogenyGuidedContrastiveHead(nn.Module):
    def __init__(self, in_channels=256, hidden_dim=512, out_dim=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )
        
    def forward(self, f4):
        """
        f4: coarsest feature map (B, C, H, W)
        Returns:
            z: species embedding (B, out_dim)
        """
        # Global average pooling over spatial dimensions
        pooled = f4.mean(dim=[2, 3]) # (B, C)
        z = self.mlp(pooled) # (B, out_dim)
        return z
