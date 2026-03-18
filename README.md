# HMPN-PGC: Fish-Vista

This repository contains the implementation of the **Hierarchical Multi-Scale Prototype Network with Phylogeny-Guided Contrastive Learning** (HMPN-PGC) on the Fish-Vista dataset.

## Setup
1. Clone the repository and download the Fish-Vista dataset.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Precompute the phylogenetic distance matrix and WSLP features (if implementing end-to-end inference over the original Fish-Vista taxonomy):
   ```bash
   python hmpn_pgc/scripts/precompute_phylogeny.py
   python hmpn_pgc/scripts/precompute_features.py
   python hmpn_pgc/scripts/build_knn_graph.py
   ```

## Training
To train the model on the custom multi-task definition, run:
```bash
python hmpn_pgc/training/trainer.py
```
Check `hmpn_pgc/configs/hmpn_pgc_default.yaml` for modifying default behaviors, weights, and metrics targets.

## Evaluation
We provide scripts to evaluate on fine-grained species classification, multi-label trait identification, and pixel-level trait segmentation inside `hmpn_pgc/evaluation/`.
