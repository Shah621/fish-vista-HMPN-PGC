import torch
from .metrics import compute_f1_score

def evaluate_classification(model, dataloader, device):
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in dataloader:
            images, cls_target, _, _, _, _ = batch
            images = images.to(device)
            
            cls_logits, _, _, _ = model(images)
            preds = torch.argmax(cls_logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(cls_target.numpy())
            
    f1 = compute_f1_score(all_preds, all_targets)
    return {'macro_f1': f1}
