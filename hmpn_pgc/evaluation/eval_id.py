import torch
import numpy as np
from .metrics import compute_map

def evaluate_identification(model, dataloader, device):
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in dataloader:
            images, _, id_target, _, _, _ = batch
            images = images.to(device)
            
            _, id_logits, _, _ = model(images)
            preds = torch.sigmoid(id_logits)
            
            all_preds.append(preds.cpu().numpy())
            all_targets.append(id_target.numpy())
            
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    mAP = compute_map(all_preds, all_targets)
    return {'mAP': mAP}
