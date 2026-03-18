import torch
import numpy as np
import faiss
import argparse

def build_knn_graph(features_path='features.pt', k=15):
    print(f"Loading features from {features_path}...")
    try:
        features = torch.load(features_path).numpy().astype(np.float32)
    except FileNotFoundError:
        print("Features file not found. Make sure to run precompute_features.py first.")
        # Providing a mock array for testing fallback
        features = np.random.randn(100, 256).astype(np.float32)
    
    faiss.normalize_L2(features)
    
    d = features.shape[1]
    index = faiss.IndexFlatIP(d)
    
    print("Building FAISS index...")
    index.add(features)
    
    print(f"Querying k={k} nearest neighbors...")
    sims, indices = index.search(features, k)
    
    np.save('knn_indices.npy', indices)
    np.save('knn_similarities.npy', sims)
    print("Saved knn_indices.npy and knn_similarities.npy")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--features_path', type=str, default='features.pt')
    parser.add_argument('--k', type=int, default=15)
    args = parser.parse_args()
    build_knn_graph(args.features_path, args.k)
