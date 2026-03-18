import torch
import torch.nn as nn
import timm

class MaxViTBackbone(nn.Module):
    def __init__(self, model_name='maxvit_tiny_tf_224.in1k', pretrained=True):
        super().__init__()
        # Extract features at 4 scales
        self.backbone = timm.create_model(model_name, pretrained=pretrained, features_only=True)
        # Determine output channels by passing dummy data
        # MaxViT typically outputs 4 feature maps at different resolutions
        dummy = torch.randn(1, 3, 448, 448)
        features = self.backbone(dummy)
        # Drop the first feature map (stride 2) which is too large for Cross-Scale Attention Fusion
        self.out_channels = [f.shape[1] for f in features[1:]]
        
    def forward(self, x):
        """
        Returns a list of 4 feature maps: F1, F2, F3, F4
        F1 corresponds to the finest resolution (stride 4, e.g., H/4 x W/4)
        F4 corresponds to the coarsest resolution (stride 32, e.g., H/32 x W/32)
        """
        features = self.backbone(x)
        return features[1:]
