import torch
from sklearn.cluster import MiniBatchKMeans
import argparse
import numpy as np

def kmeans_preinit(n_traits=9, n_proto=8, dim=256, save_path='kmeans_centroids.pt'):
    """
    Initializes STPM prototypes using K-means on extracted fine features at trait center-of-masses.
    """
    print("Running K-means pre-initialization routine...")
    centroids_per_trait = []
    
    for t in range(n_traits):
        # Simulated collected features for trait t
        features_t = np.random.randn(1000, dim).astype(np.float32)
        
        kmeans = MiniBatchKMeans(n_clusters=n_proto, n_init='auto', batch_size=256)
        kmeans.fit(features_t)
        
        centroids_per_trait.append(torch.tensor(kmeans.cluster_centers_).unsqueeze(0))
        
    prototypes = torch.cat(centroids_per_trait, dim=0) # (9, 8, 256)
    prototypes = torch.nn.functional.normalize(prototypes, p=2, dim=-1)
    
    torch.save(prototypes, save_path)
    print(f"Saved initial STPM prototype clusters shaped {prototypes.shape} to {save_path}")
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_path', type=str, default='kmeans_centroids.pt')
    args = parser.parse_args()
    kmeans_preinit(save_path=args.save_path)
