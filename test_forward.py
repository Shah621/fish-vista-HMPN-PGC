import torch
from hmpn_pgc.models.hmpn_pgc import HMPN_PGC
from hmpn_pgc.losses.total_loss import TotalLoss
import torch.nn.functional as F

def test():
    print("Testing HMPN-PGC instantiation...")
    model = HMPN_PGC(n_species=1758, n_id_traits=4, n_seg_traits=9, pretrained=False)
    
    print("Generating dummy inputs...")
    B = 2
    dummy_input = torch.randn(B, 3, 448, 448)
    
    print("Running forward pass...")
    outputs = model(dummy_input)
    cls_logits, id_logits, seg_logits, z = outputs
    
    assert cls_logits.shape == (B, 1758), f"Expected (B, 1758), got {cls_logits.shape}"
    assert id_logits.shape == (B, 4), f"Expected (B, 4), got {id_logits.shape}"
    assert seg_logits.shape == (B, 9, 112, 112), f"Expected (B, 9, 112, 112), got {seg_logits.shape}"
    assert z.shape == (B, 128), f"Expected (B, 128), got {z.shape}"
    print("Forward pass successful. Shapes match expectation.")
    
    print("Testing Loss computation...")
    cls_target = torch.randint(0, 1758, (B,))
    id_target = torch.rand(B, 4)
    seg_target = torch.randint(0, 2, (B, 9, 112, 112)).float()
    seg_dist_map = torch.rand(B, 9, 112, 112)
    species_ids = cls_target
    phylo_dist_matrix = torch.rand(1758, 1758)
    
    targets = (cls_target, id_target, seg_target, seg_dist_map, species_ids, phylo_dist_matrix)
    
    criterion = TotalLoss()
    loss, loss_dict = criterion(outputs, targets)
    
    print(f"Total computed loss: {loss.item()}")
    print("Backward pass...")
    loss.backward()
    print("Backward pass successful. Gradients computed.")

if __name__ == '__main__':
    test()
