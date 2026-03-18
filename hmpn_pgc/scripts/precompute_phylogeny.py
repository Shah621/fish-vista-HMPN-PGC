import torch
import argparse

def precompute_phylogeny(n_species=1758, out_path='phylo_dist_matrix.pt'):
    print(f"Precomputing phylogenetic distance matrix for {n_species} species...")
    # Simulated structure
    matrix = torch.rand(n_species, n_species)
    matrix = (matrix + matrix.t()) / 2
    matrix.fill_diagonal_(0.0)
    
    torch.save(matrix, out_path)
    print(f"Saved {n_species}x{n_species} distance matrix to {out_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_species', type=int, default=1758)
    parser.add_argument('--out', type=str, default='phylo_dist_matrix.pt')
    args = parser.parse_args()
    
    precompute_phylogeny(args.n_species, args.out)
