import torch
import torch.nn as nn

class CrossScaleAttentionFusion(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Attention from finer (query) to coarser (key, value)
        self.attn_f2c = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        # Attention from coarser (query) to finer (key, value)
        self.attn_c2f = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, f_fine, f_coarse):
        """
        f_fine: (B, C, H_f, W_f)
        f_coarse: (B, C, H_c, W_c)
        """
        B, C, H_f, W_f = f_fine.shape
        _, _, H_c, W_c = f_coarse.shape
        
        # Flatten spatial dimensions
        fine_flat = f_fine.flatten(2).transpose(1, 2)  # (B, H_f*W_f, C)
        coarse_flat = f_coarse.flatten(2).transpose(1, 2)  # (B, H_c*W_c, C)
        
        # Finer query, Coarser key/value (Global context informs fine-grained detection)
        fine_fused, _ = self.attn_f2c(fine_flat, coarse_flat, coarse_flat)
        fine_out = self.norm1(fine_flat + fine_fused)
        
        # Coarser query, Finer key/value (Fine-grained anomalies up-weight global features)
        coarse_fused, _ = self.attn_c2f(coarse_flat, fine_flat, fine_flat)
        coarse_out = self.norm2(coarse_flat + coarse_fused)
        
        # Reshape back to spatial feature maps
        f_fine_out = fine_out.transpose(1, 2).view(B, C, H_f, W_f)
        f_coarse_out = coarse_out.transpose(1, 2).view(B, C, H_c, W_c)
        
        return f_fine_out, f_coarse_out
