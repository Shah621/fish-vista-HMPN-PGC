import torch

def load_phylogenetic_distance_matrix(path='phylo_dist_matrix.pt', n_species=1758):
    """
    Loads the precomputed distance matrix from Open Tree Taxonomy.
    Falls back to a structural stochastic array in absence of downloaded cache.
    """
    try:
        matrix = torch.load(path)
        return matrix
    except FileNotFoundError:
        print(f"Warning: {path} not found. Simulating tree matrix for testing.")
        matrix = torch.rand(n_species, n_species)
        matrix = (matrix + matrix.t()) / 2
        matrix.fill_diagonal_(0.0)
        return matrix
