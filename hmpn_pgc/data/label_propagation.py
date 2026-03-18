import torch
import numpy as np

def propagate_labels(features, species_labels, knn_indices, knn_sims, phylo_dist_matrix, species_ids_per_image, k=15, gamma=0.4, beta=5.0):
    """
    WSLP Module - Weak-to-Strong Label Propagation
    
    features: (N, 256) feature matrix of all training images
    species_labels: (N, 4) weak species-level labels used as priors
    knn_indices: (N, k) indices of nearest neighbors for each image
    knn_sims: (N, k) cosine similarity values of the neighbors
    phylo_dist_matrix: (N_species, N_species) phylogenetic distance matrix
    species_ids_per_image: (N,) mapping from image index to species ID
    k: number of neighbors
    gamma: weight for neighbor evidence
    beta: temperature for phylogenetic similarity
    
    Returns:
        refined_labels: (N, 4) soft pseudo-labels in [0, 1]
    """
    N = features.shape[0]
    n_traits = species_labels.shape[1]
    
    refined_labels = torch.zeros_like(species_labels, dtype=torch.float32)
    device = species_labels.device
    
    phylo_dist_matrix = phylo_dist_matrix.to(device)
    species_ids_per_image = species_ids_per_image.to(device)
    
    for i in range(N):
        neighbors = knn_indices[i] # (k,)
        
        # Fetch species IDs to compute explicit phylogenetic weighting terms
        sp_i = species_ids_per_image[i]
        sp_neighbors = species_ids_per_image[neighbors]
        
        distances = phylo_dist_matrix[sp_i, sp_neighbors] # (k,)
        w_ij = torch.exp(-beta * distances) # (k,)
        w_ij = w_ij / (w_ij.sum() + 1e-8) # normalize weights
        
        neighbor_labels = species_labels[neighbors] # (k, 4)
        weighted_neighbor_evidence = (neighbor_labels * w_ij.unsqueeze(1)).sum(dim=0) # (4,)
        
        refined_labels[i] = (1 - gamma) * species_labels[i] + gamma * weighted_neighbor_evidence
        
    return refined_labels

def threshold_labels(soft_labels, pos_threshold=0.85, neg_threshold=0.15):
    """
    Converts confident soft labels into hard constraints.
    """
    sharpened = torch.where(soft_labels > pos_threshold, torch.tensor(1.0, device=soft_labels.device), soft_labels)
    sharpened = torch.where(sharpened < neg_threshold, torch.tensor(0.0, device=soft_labels.device), sharpened)
    return sharpened
