import torch
import numpy as np
from .metrics import compute_iou

def evaluate_segmentation(model, dataloader, device, n_seg_traits=9):
    model.eval()
    iou_per_trait = {i: [] for i in range(n_seg_traits)}
    
    with torch.no_grad():
        for batch in dataloader:
            images, _, _, seg_target, _, _ = batch
            images = images.to(device)
            
            _, _, seg_logits, _ = model(images)
            
            # Upsample seg_logits to match target full resolution
            seg_logits_up = torch.nn.functional.interpolate(
                seg_logits, size=seg_target.shape[-2:], mode='bilinear', align_corners=False
            )
            
            preds = torch.sigmoid(seg_logits_up).cpu().numpy()
            targets = seg_target.numpy()
            
            for t in range(n_seg_traits):
                iou = compute_iou(preds[:, t], targets[:, t])
                iou_per_trait[t].append(iou)
                
    mean_ious = {t: np.nanmean(ious) for t, ious in iou_per_trait.items()}
    overall_miou = np.nanmean(list(mean_ious.values()))
    
    return {'mIoU': overall_miou, 'per_trait_iou': mean_ious}
