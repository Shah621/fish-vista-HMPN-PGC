import torch
import torch.nn as nn

class SharedFPNDecoder(nn.Module):
    def __init__(self, in_channels=256, out_channels=256):
        super().__init__()
        # Progressive upsampling laterals from F4 down to F1 resolution
        self.up4 = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
        
        self.conv4 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        
    def forward(self, features):
        f1, f2, f3, f4 = features
        
        p4 = self.conv4(f4)
        p3 = self.conv3(f3) + self.up4(p4)
        p2 = self.conv2(f2) + self.up3(p3)
        p1 = self.conv1(f1) + self.up2(p2)
        
        # p1 is the Unified feature map U at F1 resolution
        return p1

class JointTaskDecoder(nn.Module):
    def __init__(self, n_species=1758, n_id_traits=4, n_seg_traits=9, in_channels=256):
        super().__init__()
        self.shared_decoder = SharedFPNDecoder(in_channels=in_channels, out_channels=in_channels)
        
        # Classification Head (CH)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.cls_head = nn.Sequential(
            nn.Linear(in_channels, in_channels),
            nn.ReLU(),
            nn.Linear(in_channels, n_species)
        )
        
        # Identification Head (IH)
        self.id_pool = nn.AdaptiveAvgPool2d(1)
        
        # Segmentation Head (SH)
        # 1x1 conv on trait activations
        self.seg_head = nn.Conv2d(n_seg_traits, n_seg_traits, kernel_size=1)
        
    def forward(self, features, trait_activations=None):
        u = self.shared_decoder(features)
        
        u_pooled = self.avgpool(u).flatten(1)
        class_logits = self.cls_head(u_pooled)
        
        if trait_activations is not None:
            # Trait probabilities (pooled from first 4 trait activations)
            id_activations = trait_activations[:, :4, :, :]
            id_logits = self.id_pool(id_activations).flatten(1)
            
            # Segmentation masks
            seg_logits = self.seg_head(trait_activations)
        else:
            id_logits, seg_logits = None, None
            
        return class_logits, id_logits, seg_logits
