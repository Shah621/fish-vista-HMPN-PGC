import torch
import torch.nn as nn
from .backbone import MaxViTBackbone
from .hfp import HierarchicalFeaturePyramid
from .stpm import SpatialTraitPrototypeMemory
from .pgch import PhylogenyGuidedContrastiveHead
from .jtd import JointTaskDecoder

class HMPN_PGC(nn.Module):
    def __init__(self, n_species=1758, n_id_traits=4, n_seg_traits=9, backbone_name='maxvit_tiny_tf_224.in1k', pretrained=True):
        super().__init__()
        
        # Module 1: Backbone & Hierarchical Feature Pyramid
        self.backbone = MaxViTBackbone(model_name=backbone_name, pretrained=pretrained)
        self.hfp = HierarchicalFeaturePyramid(in_channels_list=self.backbone.out_channels, out_channels=256)
        
        # Module 2: Spatial Trait Prototype Memory
        self.stpm = SpatialTraitPrototypeMemory(n_traits=n_seg_traits, n_proto=8, dim=256)
        
        # Module 3: Phylogeny-Guided Contrastive Head
        self.pgch = PhylogenyGuidedContrastiveHead(in_channels=256, hidden_dim=512, out_dim=128)
        
        # Module 5: Joint Task Decoder
        self.jtd = JointTaskDecoder(n_species=n_species, n_id_traits=n_id_traits, n_seg_traits=n_seg_traits, in_channels=256)
        
    def forward(self, x, gt_masks=None):
        """
        Input: (B, 3, H, W) e.g., (B, 3, 448, 448)
        gt_masks: optional ground truth segmentation masks for EMA prototype update
        Returns:
            cls_logits: (B, n_species)
            id_logits: (B, 4)
            seg_logits: (B, 9, H/4, W/4) 
            z: (B, 128) species embeddings
        """
        # Backbone & HFP
        raw_features = self.backbone(x) # [F1, F2, F3, F4]
        hfp_features = self.hfp(raw_features) # [F1', F2', F3', F4']
        f1, f2, f3, f4 = hfp_features
        
        # STPM
        trait_activations = self.stpm(f1, f4) # (B, 9, H_f1, W_f1)
        
        if self.training and gt_masks is not None:
            self.stpm.ema_update(f1, f4, gt_masks, alpha=0.99)
        
        # PGCH
        z = self.pgch(f4) # (B, 128)
        
        # JTD
        cls_logits, id_logits, seg_logits = self.jtd(hfp_features, trait_activations)
        
        return cls_logits, id_logits, seg_logits, z
