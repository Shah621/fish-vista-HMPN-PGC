import torch
import argparse
from hmpn_pgc.models.hmpn_pgc import HMPN_PGC
from hmpn_pgc.data.fish_vista_dataset import FishVistaDataset
from torch.utils.data import DataLoader
from tqdm import tqdm

def precompute_features(model_path=None, batch_size=64, save_path='features.pt'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HMPN_PGC(pretrained=False).to(device)
    
    if model_path:
        # Load weights if valid pretrained path
        pass
    model.eval()
        
    dataset = FishVistaDataset(root_dir='.', split='train', return_masks=False)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    all_features = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting features"):
            images = batch[0].to(device)
            # Forward pass up to HFP (F4_unified captures context)
            hfp_features = model.hfp(model.backbone(images))
            f4_unified = hfp_features[3]
            pooled = f4_unified.mean(dim=[2,3])
            
            all_features.append(pooled.cpu())
            
    all_features = torch.cat(all_features, dim=0)
    torch.save(all_features, save_path)
    print(f"Saved {all_features.shape} features to {save_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='')
    parser.add_argument('--save_path', type=str, default='features.pt')
    args = parser.parse_args()
    precompute_features(args.model_path, save_path=args.save_path)
