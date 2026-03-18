import torch
import torch.nn as nn

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        """
        pred: (B, H, W) probabilities [0, 1]
        target: (B, H, W) ground truth binary masks
        """
        pred = pred.contiguous().view(pred.size(0), -1)
        target = target.contiguous().view(target.size(0), -1)

        intersection = (pred * target).sum(dim=1)
        union = pred.sum(dim=1) + target.sum(dim=1)

        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1. - dice.mean()

class BoundaryLoss(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, pred, target_dist_map):
        """
        pred: (B, H, W) probabilities
        target_dist_map: (B, H, W) pre-computed signed distance map of target 
        """
        # Element-wise multiplication of prediction and the boundary distance map
        loss = (pred * target_dist_map).mean()
        return loss
