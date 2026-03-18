# HMPN-PGC Implementation Walkthrough

This document serves as a guide to the implemented codebase for the Hierarchical Multi-Scale Prototype Network with Phylogeny-Guided Contrastive Learning (HMPN-PGC), built to solve fine-grained species classification, trait identification, and segmentation on the Fish-Vista dataset.

## Project Structure

The entire HMPN-PGC system is compartmentalized within the `hmpn_pgc/` directory:
- `hmpn_pgc/data/`: Contains `fish_vista_dataset.py` for parsing `classification.csv`, `identification.csv`, `segmentation.csv`, and pixel masks. Also contains Weak-to-Strong Label Propagation (WSLP) logic in `label_propagation.py`.
- `hmpn_pgc/models/`: Contains the modular architecture: `backbone.py` (MaxViT), `hfp.py` (Hierarchical Feature Pyramid), `csaf.py` (Cross-Scale Attention Fusion), `pgch.py` (Phylogeny-Guided Contrastive Head), `stpm.py` (Spatial Trait Prototype Memory), and `jtd.py` (Joint Task Decoder).
- `hmpn_pgc/losses/`: Contains specialized multi-task losses like `soft_infonce.py`, `dice_boundary.py`, and the unifier `total_loss.py`.
- `hmpn_pgc/training/`: Includes `trainer.py` handling AMP mixed-precision training, warmup cosine annealing, and dynamic WSLP integration.
- `hmpn_pgc/evaluation/`: Contains all metric evaluation scripts (mAP, mIoU, F1).
- `hmpn_pgc/configs/`: Includes `hmpn_pgc_default.yaml` for setting learning rates, loss weights, and model dimensions.
- `hmpn_pgc/scripts/`: Helper scripts for FAISS kNN precomputation and k-means prototype initialization.

## Key Technical Solutions

### Memory Mitigation
To prevent massive Out-Of-Memory (OOM) errors from the `timm` MaxViT backbone during memory-intensive deformable cross-scale attention, we discarded the native `stride=2` map. The network strictly utilizes 4 feature levels, enabling efficient processing without degrading visual coherence.

### STPM Exponential Moving Average (EMA) Update
The learnable trait prototypes in the Spatial Trait Prototype Memory (STPM) utilize EMA. `hmpn_pgc/models/stpm.py` correctly calculates cosine similarity assignments of features (from validation ground truth masks) and applies alpha-ema scaling. This logic is triggered smoothly by passing `gt_masks` directly through the forward pass if validation/training criteria are met.

### Iterative Weak-to-Strong Label Propagation
The iterative WSLP uses FAISS locally to avoid huge runtime lags during the training loop. `trainer.py` automatically detects when the warmup stage completes, extracts new $F_4$ spatial embeddings, computes similarities, applies the trait threshold mapping, and directly patches the PyTorch `Dataset.labels` reference in-memory.

## How to Run

1. **Prerequisites**: See `requirements.txt` and ensure PyTorch + `timm` + `faiss-cpu` are installed. You must also extract the Fish-Vista dataset to `./data/fish-vista/`.
2. **Sanity Check**: Execute `python test_forward.py` to test the internal dimensional math through a full dummy auto-grad cycle.
3. **Training**: Execute `python hmpn_pgc/training/trainer.py --config hmpn_pgc/configs/hmpn_pgc_default.yaml`.
