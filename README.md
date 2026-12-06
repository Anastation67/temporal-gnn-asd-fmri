# Fairness-Aware Temporal GNN for ASD Classification from Multi-Site fMRI

ASD classification from resting-state fMRI using a temporal Graph Neural Network with an equalised-odds fairness constraint, evaluated on the ABIDE I+II multi-site dataset.

**Course:** ST449 Graph Data Analytics — London School of Economics

---

## Overview

Multi-site neuroimaging datasets like ABIDE introduce two key challenges: (1) subjects are typically represented as a single *static* connectivity matrix, ignoring the temporal dynamics of brain networks, and (2) scanner and acquisition-site variability is large enough to cluster subjects by scanner rather than diagnosis. This project addresses both simultaneously.

We propose a temporal GNN that processes each subject as a sequence of sliding-window connectivity graphs, and trains with an equalised-odds (EO) penalty that explicitly penalises performance disparities across acquisition sites.

---

## Dataset

**ABIDE I + II** — combined via the Preprocessed Connectomes Project (C-PAC pipeline, CC200 parcellation)

- 1,230 subjects (591 ASD, 639 TD) across 33 acquisition sites
- 200 ROI nodes per subject; resting-state fMRI time series
- 70/15/15 train/val/test split, stratified by site and diagnosis
- Data are not included: ABIDE is available through the [Preprocessed Connectomes Project](http://preprocessed-connectomes-project.org/abide/) under its data usage terms

---

## Model Architecture

Each subject is represented as a sequence of overlapping sliding-window connectivity graphs (window length 50 TRs, stride 25 TRs, mean 6 windows per subject).

**Spatial encoder:** 2-layer GCN applied independently per window — node features are full connectivity rows + learnable ROI identity embeddings, mean-pooled into a 64-dim graph embedding per window.

**Temporal encoder:** Single-layer GRU (hidden size 64) integrating the window sequence.

**Fairness objective:** Combined loss with equalised-odds penalty across acquisition sites:

```
L(θ) = L_CE(θ) + λ · ΔEO(θ)
```

where ΔEO is the worst-case TPR/FPR gap across sites, computed as a soft differentiable surrogate at training time (λ=0.5 by default).

---

## Results

| Configuration | AUC | Acc | EO gap | ECE |
|---|---|---|---|---|
| LR baseline (full 19,900 features) | **0.700** | 0.626 | — | — |
| A — GCN static | 0.600 ± 0.044 | 0.578 | 0.022 | 0.189 |
| B — GAT static | 0.626 ± 0.024 | 0.588 | 0.037 | — |
| C — Temporal (no fairness) | 0.611 ± 0.021 | 0.584 | 0.016 | 0.140 |
| **D — Temporal + EO fairness** | **0.620 ± 0.011** | **0.593** | **0.015** | **0.143** |
| E — ResidualGCN static | 0.614 ± 0.014 | 0.568 | 0.034 | — |

All GNN results averaged over 3 seeds {42, 7, 2026}.

**Key findings:**
- The fairness penalty slightly reduces the cross-site EO gap (0.016 → 0.015, within seed variation) and per-site AUC variance (0.020 → 0.017), with incidental improvements in sex and age fairness (sex EO: 0.094 → 0.061)
- Calibration improves from static to temporal (ECE: 0.189 → 0.140); the EO penalty itself does not impact calibration
- Logistic regression on the full connectivity vector outperforms all GNNs on raw AUC — graph sparsification (top-15% edges, ~85% signal discarded) and small N=1,230 both limit GNN performance; GNNs are preferable for fairness, calibration, and interpretability

---

## Preprocessing Pipeline

1. Pearson correlation matrices (200×200) per subject, diagonal zeroed
2. Fisher z-transform for distribution stabilisation
3. Within-site z-score normalisation (site harmonisation)
4. Top-15% edge thresholding (subject-wise percentile) → ~2,985 edges per graph
5. Node features: full connectivity row + learnable ROI embedding
6. Sliding-window decomposition applied independently per window

---

## Stack

**Deep Learning:** PyTorch · PyTorch Geometric · GCN · GAT · GRU

**Graph ML:** Message passing · Mean pooling · Federated-style temporal aggregation

**Fairness:** Equalised odds · Demographic parity · Expected Calibration Error (ECE)

**Analysis:** PCA · t-SNE · Gradient saliency · Bootstrap confidence intervals

**Infrastructure:** NVIDIA H100 · NumPy · Scikit-learn

---

## Repository Structure

```
├── EDA.ipynb           # Site distribution, class balance, demographic heterogeneity,
│                       # cross-site variance, group-mean connectivity matrices
├── Modelling.ipynb     # All 5 model configurations, fairness sweeps, scalability,
│                       # calibration, interpretability (t-SNE, GRU saliency, entropy)
└── report/
    └── temporal_gnn_asd_report.pdf
```

---

## Team

Group project (5 students), London School of Economics, 2025–26. Course materials and marking criteria are not included in this repository.
