import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftInfoNCELoss(nn.Module):
    def __init__(self, tau=0.07, beta=5.0):
        super().__init__()
        self.tau = tau
        self.beta = beta
        
    def forward(self, embeddings, species_ids, phylo_dist_matrix):
        """
        embeddings: (B, 128)
        species_ids: (B,) labels corresponding to rows/cols in the distance matrix
        phylo_dist_matrix: (N_species, N_species) precomputed distance matrix
        """
        B = embeddings.size(0)
        
        # Normalize embeddings
        z = F.normalize(embeddings, p=2, dim=1) # (B, 128)
        
        # Compute cosine similarity between all pairs in the batch
        sim_matrix = torch.matmul(z, z.t()) # (B, B)
        
        # Get phylogenetic distances for the pairs in the batch
        dist_batch = phylo_dist_matrix[species_ids][:, species_ids] # (B, B)
        
        # Compute soft targets y_{ij} = exp(-beta * D[i,j])
        y = torch.exp(-self.beta * dist_batch) # (B, B)
        
        # Mask to remove self-pairs (i == j)
        mask = torch.eye(B, dtype=torch.bool, device=embeddings.device)
        
        # Compute numerator term
        numerator_term = torch.exp(sim_matrix / self.tau) * y # (B, B)
        numerator = (numerator_term * (~mask)).sum(dim=1)
        
        # Compute denominator
        denominator = (torch.exp(sim_matrix / self.tau) * (~mask)).sum(dim=1)
        
        eps = 1e-8
        loss = -torch.log(numerator / (denominator + eps) + eps).mean()
        
        return loss
