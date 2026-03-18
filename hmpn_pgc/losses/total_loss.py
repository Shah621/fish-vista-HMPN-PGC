import torch
import torch.nn as nn
from .soft_infonce import SoftInfoNCELoss
from .dice_boundary import DiceLoss, BoundaryLoss

class TotalLoss(nn.Module):
    def __init__(self, lambda_id=1.0, lambda_seg=2.0, lambda_phylo=0.3, lambda_align=0.1, lambda_boost=0.5):
        super().__init__()
        self.lambda_id = lambda_id
        self.lambda_seg = lambda_seg
        self.lambda_phylo = lambda_phylo
        self.lambda_align = lambda_align
        self.lambda_boost = lambda_boost
        
        self.cls_criterion = nn.CrossEntropyLoss()
        self.id_criterion = nn.BCEWithLogitsLoss()
        self.seg_criterion = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss()
        self.boundary_loss = BoundaryLoss()
        
        self.phylo_contrastive_loss = SoftInfoNCELoss()
        
    def forward(self, outputs, targets, epoch_pct=1.0):
        cls_logits, id_logits, seg_logits, embeddings = outputs
        cls_target, id_target, seg_target, seg_dist_map, species_ids, phylo_dist_matrix = targets
        
        l_cls = self.cls_criterion(cls_logits, cls_target)
        
        l_id = self.id_criterion(id_logits, id_target) if id_logits is not None else 0.0
        
        l_seg = 0.0
        l_boost = 0.0
        if seg_logits is not None:
            l_seg = self.seg_criterion(seg_logits, seg_target)
            
            # small_traits corresponds to barbel and adipose fin
            small_traits = [7, 8] # Adjust indices depending on actual mapping
            pred_probs = torch.sigmoid(seg_logits)
            
            for t in small_traits:
                l_boost += self.dice_loss(pred_probs[:, t], seg_target[:, t])
                if seg_dist_map is not None:
                    l_boost += 0.5 * self.boundary_loss(pred_probs[:, t], seg_dist_map[:, t])
        
        l_phylo = self.phylo_contrastive_loss(embeddings, species_ids, phylo_dist_matrix) if phylo_dist_matrix is not None else 0.0
        
        l_align = 0.0
        
        cur_lambda_phylo = self.lambda_phylo * min(1.0, epoch_pct)
        
        total_loss = l_cls + self.lambda_id * l_id + self.lambda_seg * l_seg + \
                     cur_lambda_phylo * l_phylo + self.lambda_align * l_align + \
                     self.lambda_boost * l_boost
                     
        return total_loss, {
            'l_cls': l_cls.item() if isinstance(l_cls, torch.Tensor) else l_cls,
            'l_id': l_id.item() if isinstance(l_id, torch.Tensor) else l_id,
            'l_seg': l_seg.item() if isinstance(l_seg, torch.Tensor) else l_seg,
            'l_boost': l_boost.item() if isinstance(l_boost, torch.Tensor) else l_boost,
            'l_phylo': l_phylo.item() if isinstance(l_phylo, torch.Tensor) else l_phylo
        }
