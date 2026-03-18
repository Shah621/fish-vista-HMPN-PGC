import numpy as np
from sklearn.metrics import f1_score, average_precision_score

def compute_f1_score(preds, targets, average='macro'):
    return f1_score(targets, preds, average=average)

def compute_map(preds, targets):
    """
    preds: (N, num_classes) probabilities
    targets: (N, num_classes) binary targets
    """
    aps = []
    for i in range(targets.shape[1]):
        if targets[:, i].sum() > 0:
            ap = average_precision_score(targets[:, i], preds[:, i])
            aps.append(ap)
    return np.mean(aps) if len(aps) > 0 else 0.0

def compute_iou(preds, targets, threshold=0.5):
    """
    preds: (N, H, W) probabilities
    targets: (N, H, W) binary masks
    """
    preds_bin = (preds > threshold).astype(np.float32)
    intersection = (preds_bin * targets).sum(axis=(1, 2))
    union = preds_bin.sum(axis=(1, 2)) + targets.sum(axis=(1, 2)) - intersection
    
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.mean()
