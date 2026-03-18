import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialTraitPrototypeMemory(nn.Module):
    def __init__(self, n_traits=9, n_proto=8, dim=256):
        super().__init__()
        self.n_traits = n_traits
        self.n_proto = n_proto
        self.dim = dim
        
        # Prototypes bank M: [9, 8, 256]
        self.prototypes = nn.Parameter(torch.randn(n_traits, n_proto, dim))
        
        # We need a refinement convolutional block when working with F4
        self.refine_conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim),
            nn.ReLU()
        )
        
    def forward(self, f1, f4):
        """
        f1: finest scale features (B, 256, H_f1, W_f1)
        f4: coarsest scale features (B, 256, H_f4, W_f4)
        Returns:
            trait_activations: (B, 9, H_f1, W_f1)
        """
        B, C, H, W = f1.shape
        
        # Normalize prototypes and features for cosine similarity
        norm_protos = F.normalize(self.prototypes, p=2, dim=-1) # [9, 8, 256]
        
        # F1 processing
        f1_norm = F.normalize(f1, p=2, dim=1)
        f1_flat = f1_norm.view(B, C, -1).transpose(1, 2) # [B, H*W, 256]
        
        # F4 processing (interpolate to F1 resolution and refine)
        f4_upsampled = F.interpolate(f4, size=(H, W), mode='bilinear', align_corners=False)
        f4_refined = self.refine_conv(f4_upsampled)
        f4_norm = F.normalize(f4_refined, p=2, dim=1)
        f4_flat = f4_norm.view(B, C, -1).transpose(1, 2) # [B, H*W, 256]
        
        trait_activations = []
        
        for t in range(self.n_traits):
            # 6: Head, 7: Dorsal Fin, 8: Caudal Fin (Coarse traits)
            feat = f1_flat if t < 6 else f4_flat
            
            # Compute similarity with all K prototypes for this trait
            proto_t = norm_protos[t].unsqueeze(0).transpose(1, 2) # [1, 256, 8]
            sim = torch.bmm(feat, proto_t.expand(B, -1, -1)) # [B, H*W, 8]
            
            # Max pooling over the K prototypes
            max_sim, _ = sim.max(dim=2) # [B, H*W]
            
            activation = max_sim.view(B, 1, H, W)
            trait_activations.append(activation)
            
        trait_activations = torch.cat(trait_activations, dim=1) # [B, 9, H, W]
        # Map bounded [-1, 1] cosine similarity to unnormalized logit-like values 
        # that will later be processed by BCE or Sigmoid
        scaled_activations = trait_activations * 10.0
        
        return scaled_activations

    @torch.no_grad()
    def ema_update(self, f1, f4, gt_masks, alpha=0.99):
        """
        EMA update logic for prototypes using ground-truth masks.
        To be called in the training loop.
        """
        B, C, H, W = f1.shape
        f1_norm = F.normalize(f1, p=2, dim=1).view(B, C, -1).transpose(1, 2) # [B, H*W, 256]
        
        f4_upsampled = F.interpolate(f4, size=(H, W), mode='bilinear', align_corners=False)
        f4_refined = self.refine_conv(f4_upsampled)
        f4_norm = F.normalize(f4_refined, p=2, dim=1).view(B, C, -1).transpose(1, 2) # [B, H*W, 256]
        
        masks_flat = gt_masks.view(B, self.n_traits, -1) # [B, 9, H*W]
        
        for t in range(self.n_traits):
            feat = f1_norm if t < 6 else f4_norm
            
            mask_t = masks_flat[:, t, :] # [B, H*W]
            valid_feats = feat[mask_t > 0.5] # [N, 256]
            
            if valid_feats.shape[0] == 0:
                continue
                
            protos_t = self.prototypes[t] # [8, 256]
            norm_protos_t = F.normalize(protos_t, p=2, dim=-1)
            
            sim = torch.matmul(valid_feats, norm_protos_t.T) # [N, 8]
            assignments = sim.argmax(dim=1) # [N]
            
            for k in range(self.n_proto):
                k_feats = valid_feats[assignments == k]
                if k_feats.shape[0] > 0:
                    mean_feat = k_feats.mean(dim=0)
                    self.prototypes.data[t, k].mul_(alpha).add_(mean_feat, alpha=1 - alpha)
