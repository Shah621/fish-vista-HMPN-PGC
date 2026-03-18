import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from hmpn_pgc.models.hmpn_pgc import HMPN_PGC
from hmpn_pgc.losses.total_loss import TotalLoss
from hmpn_pgc.data.fish_vista_dataset import FishVistaDataset
from hmpn_pgc.data.phylogeny import load_phylogenetic_distance_matrix
from hmpn_pgc.training.scheduler import WarmupCosineAnnealingLR

def train_one_epoch(model, dataloader, criterion, optimizer, scaler, epoch_pct, device):
    model.train()
    total_loss_val = 0
    loss_dict_avg = {}
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        images, cls_target, id_target, seg_target, seg_dist_map, species_ids = batch
        images = images.to(device)
        cls_target = cls_target.to(device)
        id_target = id_target.to(device)
        seg_target = seg_target.to(device)
        seg_dist_map = seg_dist_map.to(device)
        species_ids = species_ids.to(device)
        
        phylo_dist_matrix = load_phylogenetic_distance_matrix().to(device)
        
        targets = (cls_target, id_target, seg_target, seg_dist_map, species_ids, phylo_dist_matrix)
        
        optimizer.zero_grad()
        
        with torch.amp.autocast('cuda'):
            gt_masks = seg_target if epoch_pct >= 1.0 else None
            outputs = model(images, gt_masks=gt_masks)
            loss, loss_dict = criterion(outputs, targets, epoch_pct=epoch_pct)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss_val += loss.item()
        for k, v in loss_dict.items():
            loss_dict_avg[k] = loss_dict_avg.get(k, 0) + v
            
        pbar.set_postfix({'loss': loss.item()})
        
    num_batches = len(dataloader)
    return total_loss_val / num_batches, {k: v / num_batches for k, v in loss_dict_avg.items()}

from hmpn_pgc.data.label_propagation import propagate_labels, threshold_labels
import faiss
import numpy as np

def run_wslp_update(model, dataset, device, epoch, config):
    print(f"Running WSLP Update for Epoch {epoch}...")
    model.eval()
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=4)
    
    all_features = []
    all_species_labels = []
    all_species_ids = []
    
    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            for batch in tqdm(dataloader, desc="WSLP Feature Extraction"):
                images = batch[0].to(device)
                id_target = batch[2] # (B, 4)
                species_id = batch[-1] # (B,)
                
                # F4 pooled features
                hfp_features = model.hfp(model.backbone(images))
                f4 = hfp_features[3]
                f4_pooled = f4.mean(dim=[2,3])
                
                all_features.append(f4_pooled.cpu())
                all_species_labels.append(id_target.cpu())
                all_species_ids.append(species_id.cpu())
            
    features = torch.cat(all_features, dim=0).numpy().astype(np.float32)
    species_labels = torch.cat(all_species_labels, dim=0)
    species_ids = torch.cat(all_species_ids, dim=0)
    
    faiss.normalize_L2(features)
    index = faiss.IndexFlatIP(features.shape[1])
    index.add(features)
    
    k = config.get('wslp', {}).get('k', 15)
    sims, indices = index.search(features, k)
    
    phylo_dist_matrix = load_phylogenetic_distance_matrix()
    
    refined_labels = propagate_labels(
        torch.tensor(features), 
        species_labels, 
        torch.tensor(indices), 
        torch.tensor(sims), 
        phylo_dist_matrix, 
        species_ids, 
        k=k
    )
    
    hard_labels = threshold_labels(refined_labels).tolist()
    dataset.update_labels(hard_labels)
    model.train()

def main_train_loop(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = HMPN_PGC(
        n_species=config['model']['n_species'],
        n_id_traits=config['model']['n_id_traits'],
        n_seg_traits=config['model']['n_seg_traits'],
        backbone_name=config['model']['backbone_name'],
        pretrained=config['model']['pretrained']
    ).to(device)
    
    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if 'backbone' in name:
            backbone_params.append(param)
        else:
            head_params.append(param)
            
    optimizer = AdamW([
        {'params': backbone_params, 'lr': float(config['training']['backbone_lr'])},
        {'params': head_params, 'lr': float(config['training']['base_lr'])}
    ], weight_decay=float(config['training']['weight_decay']))
    
    scheduler = WarmupCosineAnnealingLR(
        optimizer, 
        warmup_epochs=config['training']['warmup_epochs'], 
        max_epochs=config['training']['epochs']
    )
    
    criterion = TotalLoss(
        lambda_id=config['loss_weights']['lambda_id'],
        lambda_seg=config['loss_weights']['lambda_seg'],
        lambda_phylo=config['loss_weights']['lambda_phylo'],
        lambda_align=config['loss_weights']['lambda_align'],
        lambda_boost=config['loss_weights']['lambda_boost']
    ).to(device)
    
    dataset = FishVistaDataset(root_dir='data/fish-vista', split='train', return_masks=True)
    dataloader = DataLoader(dataset, batch_size=config['training']['batch_size'], shuffle=True, drop_last=True)
    
    scaler = torch.amp.GradScaler('cuda')
    
    for epoch in range(config['training']['epochs']):
        if epoch > 0 and config.get('wslp', {}).get('enabled', True):
            run_wslp_update(model, dataset, device, epoch, config)
            
        epoch_pct = epoch / max(1, config['training']['warmup_epochs'])
        loss, loss_dict = train_one_epoch(model, dataloader, criterion, optimizer, scaler, epoch_pct, device)
        print(f"Epoch {epoch+1}/{config['training']['epochs']} - Loss: {loss:.4f} - LR: {scheduler.get_last_lr()[0]:.2e}")
        scheduler.step()
        
if __name__ == '__main__':
    pass
