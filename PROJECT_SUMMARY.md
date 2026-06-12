# MTAD-GAT Based Inter-Brain Cooperation Detection: Project Summary

**Date**: 2026-04-03
**Project Path**: `mtad-gat-pytorch-main/`

---

## 1. Project Overview

### Objective
Extend **MTAD-GAT** (Multi-variate Time-series Anomaly Detection via Graph Attention Networks) to simultaneously perform:
1. EEG-based anomaly detection on the **PD3 dataset** (3-person cooperative EEG, pair12/13/23)
2. Binary classification of **inter-brain cooperation** between two subjects using attention weights

### Dataset
- **EEG channels**: 19 channels per subject -> 38 channels for a 2-subject pair (F = 38)
- **Pair configurations**: pair12, pair13, pair23 (all combinations from a 3-person session)
- **Labels**: cooperation window (label=1) / non-cooperation window (label=0)
- **Preprocessing**: pkl files under `datasets/PD3/processed/` (`{subject}_train.pkl`, `_test.pkl`, `_test_label_vec.pkl`)
- **Sessions**: machine-1 ~ machine-11, each with persons 1~4 (44 sessions total)

---

## 2. Model Development History

### 2.1 Baseline: feat+temp GAT

**Files**: `mtad_gat.py`, `dgl_layers_full.py`

| Component | Description |
|---|---|
| ConvLayer | Time-series smoothing (kernel_size=7) |
| DGLFeatureGAT | Fully-connected GAT over feature nodes (38x38) |
| DGLTemporalGAT | Fully-connected GAT over time steps (WxW) |
| GRU | Input 3F (conv + feat_h + temp_h) -> hidden 150 |
| Forecasting_Model | h_last -> 1-step forecast |
| Reconstruction_Model | GRU-based time-series reconstruction |

**Limitations**:
- `DGLTemporalGAT`: O(W^2) complexity -> training speed bottleneck even at lb=150
- No CoopHead: cooperation detection relies indirectly on anomaly scores

**Config**: `lookback=150`, `epochs=150`, `seed=0`

**Results** (44 subjects):
| Metric | Mean |
|---|---|
| POT-F1 | 0.5199 |
| BF-F1 | **0.6112** |
| Eps-F1 | 0.0224 |

---

### 2.2 Improved Model 1: featonly_coop (No Temporal GAT + CoopHead)

**Files**: `mtad_gat_featonly_coop.py`, `train_PD3_pairwise_featonly_coop.py`

**Changes from baseline**:
- Remove `DGLTemporalGAT` -> eliminates O(W^2) bottleneck
- GRU input reduced: 3F -> **2F** (`cat([x, h_feat])`)
- Replace `Reconstruction_Model` with `TransformerReconstruction` (d_model=64)
- Add **CoopHead**: binary classifier on inter-brain attention block A_feat[0:19, 19:38]

**Architecture**:
```
x [B,W,F]
  -> DGLFeatureGAT (full graph, 38x38) -> h_feat [B,W,F], A_feat [B,F,F]
  -> cat([x, h_feat])                  -> [B,W,2F]
  -> GRULayer(2F -> 150)                -> memory [B,W,H]
  -> Forecasting_Model(h_last)         -> preds   [B,F]
  -> TransformerReconstruction(memory) -> recons  [B,W,F]
  -> CoopHead(A_feat[:,0:19,19:38])    -> coop_logits [B]
```

**Loss Function** (`training_coop.py`):
```
L_total = sqrt(MSE_forecast) + sqrt(MSE_recon) + lambda_inter * L_inter + lambda_coop * BCE(coop_logits, y)

L_inter = mean(ReLU(intra_mean - inter_mean))   for label=1 windows only
```

**Config**: `lookback=300`, `epochs=200`, `seed=2026`, `recon_d_model=64`, `lambda_inter=0.1`, `lambda_coop=1.0`
**Epoch time**: ~66s/ep (vs. ~90s/ep for baseline)

**Results** (12 subjects with evaluation summary):
| Metric | Mean |
|---|---|
| POT-F1 | 0.6178 |
| BF-F1 | **0.7273** |
| Eps-F1 | 0.0344 |

**Attention Analysis** (delta_inter = mean A_feat[inter, label=1] - mean A_feat[inter, label=0]):
| Subject | delta_inter |
|---|---|
| machine-3-4 | +0.01108 |
| machine-3-1 | +0.00937 |
| machine-3-3 | +0.00860 |
| machine-1-3 | +0.00092 |
| machine-2-4 | +0.00049 |
| machine-1-4 | +0.00010 |
| machine-2-3 | -0.00095 |
| machine-2-1 | -0.00140 |
| machine-2-2 | -0.00186 |
| machine-1-1 | -0.00279 |
| machine-3-2 | -0.00646 |
| machine-1-2 | -0.01992 |
| **Mean** | **-0.00023** |

- 6/12 subjects show positive delta_inter; mean is near zero
- **Conclusion**: The full-graph GAT allows intra-brain attention to dominate; inter-brain signal in A_feat is too weak to reliably reflect cooperation state

---

### 2.3 Improved Model 2: interonly_coop (Inter-Brain Only GAT)

**Files**: `dgl_layers_inter.py`, `mtad_gat_interonly_coop.py`, `train_PD3_pairwise_interonly_coop.py`

**Key Idea**: Restrict GAT edges to inter-brain connections only (bipartite graph).
All A_feat values outside the inter block remain zero -> cleaner CoopHead signal.

**Graph structure** (`dgl_layers_inter.py`):
```
person0 (nodes 0~18)  ->  person1 (nodes 19~37): 19x19 = 361 directed edges
person1 (nodes 19~37) ->  person0 (nodes 0~18):  19x19 = 361 directed edges
self-loop: 38 edges (optional)
```

```python
def _inter_graph(n_total, n_ch_per, self_loop=True, device=None):
    p0 = torch.arange(n_ch_per)
    p1 = torch.arange(n_ch_per, n_total)
    src_01 = p0.repeat_interleave(n_ch_per)   # p0 -> p1 (all pairs)
    dst_01 = p1.repeat(n_ch_per)
    src_10 = p1.repeat_interleave(n_ch_per)   # p1 -> p0 (all pairs)
    dst_10 = p0.repeat(n_ch_per)
    # + self-loops if enabled
    return dgl.graph((src, dst), num_nodes=n_total)
```

**Architecture**: Same as featonly_coop with `DGLInterGAT` replacing `DGLFeatureGAT`.

**Config**: `lookback=300`, `epochs=200`, `seed=2026`, `lambda_inter=0.0` (no intra edges to compare)

**Results** (7 subjects with evaluation summary, training ongoing):
| Metric | Mean |
|---|---|
| POT-F1 | 0.5629 |
| BF-F1 | **0.6545** |
| Eps-F1 | 0.0366 |

> Note: Only 7 subjects summarized so far; results may change as more subjects complete training.

---

## 3. Performance Comparison

| Model | Seed | Lookback | Subjects | POT-F1 | BF-F1 | Eps-F1 |
|---|---|---|---|---|---|---|
| feat+temp (baseline) | 0 | 150 | 44 | 0.5199 | 0.6112 | 0.0224 |
| featonly_coop | 2026 | 300 | 12 | 0.6178 | **0.7273** | 0.0344 |
| interonly_coop | 2026 | 300 | 7 | 0.5629 | 0.6545 | 0.0366 |

> **BF-F1** (Best F1) reports the oracle upper-bound F1 by exhaustive threshold search.
> **Eps-F1** is near zero for most subjects because the epsilon threshold method does not fit well.
> featonly_coop shows the best performance, likely due to longer lookback (300 vs. 150) and cleaner GRU inputs.

---

## 4. Recommended Evaluation Metrics

### 4.1 Model Performance

**Primary metrics**
- **POT-F1 + Latency**: robust thresholding with event-level adjustment; report latency for practical detection delay.
- **AUPRC**: preferred for class-imbalanced cooperation labels.
- **MCC** and **Balanced Accuracy**: stable under imbalance; suitable for binary cooperation classification.

**Secondary metrics**
- **AUROC**: complementary to AUPRC but less sensitive to imbalance.
- **BF-F1 / Epsilon-F1**: keep for compatibility with prior runs, but treat as diagnostic.
- **Precision/Recall, Macro-F1**: report per-subject and pooled.

**Reporting protocol**
- Per-subject scores + **mean/median** across subjects.
- **95% bootstrap CI** at the subject level.
- Threshold-based metrics must include the **threshold value** used.

### 4.2 Inter-Brain Network Comparison (Attention vs PLV-family)

**Primary metrics**
- **Spearman r** between inter-block attention and connectivity matrices (rank-based, robust to scale).
- **Top-k Edge Overlap** (k=10% default): precision/recall/Jaccard of strongest inter-brain edges.
- **Delta-network alignment**: Spearman r between (label1-label0) attention and (label1-label0) connectivity.

**Secondary metrics**
- **Pearson r** (scale-sensitive).
- **Edge-weight distribution distance** (KS or histogram-KL).
- **Degree-distribution correlation** for structural similarity.
- **Stability**: split-half or seed-to-seed correlation of inter-brain attention.

**Statistical testing**
- Wilcoxon signed-rank across subjects for Spearman r.
- Multiple comparisons control with **FDR (q < 0.05)** across bands/measures.

---

## 5. File Structure

### Model Definitions
| File | Description |
|---|---|
| `mtad_gat.py` | Original MTAD-GAT (feat + temporal GAT) |
| `mtad_gat_featonly_coop.py` | Feature GAT only + CoopHead |
| `mtad_gat_interonly_coop.py` | Inter-brain only GAT + CoopHead |
| `dgl_layers_full.py` | `DGLFeatureGAT`, `DGLTemporalGAT` (complete graph) |
| `dgl_layers_inter.py` | `DGLInterGAT` (inter-brain bipartite graph) |
| `modules.py` | `ConvLayer`, `GRULayer`, `Forecasting_Model` |
| `module_transformer.py` | `TransformerReconstruction` |

### Training Scripts
| File | Description |
|---|---|
| `train_PD3_pairwise.py` | Baseline feat+temp training |
| `train_PD3_pairwise_featonly_coop.py` | featonly_coop training |
| `train_PD3_pairwise_interonly_coop.py` | interonly_coop training |
| `training_coop.py` | `TrainerCoop`: shared trainer with 4-component loss |

### Analysis Tools
| File | Description |
|---|---|
| `quick_attn_compare.py` | Label-conditional A_feat comparison and heatmap visualization |
| `utils_PD.py` | Data loading and normalization utilities |
| `results_summary_all.csv` | Consolidated results CSV for all experiments |

### Output Directory Structure
```
runs_PD3/                  <- feat+temp results
runs_PD3_featonly_coop/    <- featonly_coop results
runs_PD3_interonly_coop/   <- interonly_coop results
  +---- {pair}{subject}/
      +---- {subject}/
          +---- {timestamp}/
              |---- models.pt          # Best model weights (lowest val loss)
              |---- summary.txt        # Evaluation metrics (JSON)
              +---- attn/
                  |---- A_feat_label0.npy
                  |---- A_feat_label1.npy
                  +---- dA_feat.npy
```

---

## 6. Bugs Found and Fixed

### Bug 1: `KeyError: 'train_forecast'` in `plot_losses`
- **Cause**: Only keys containing `"total"` were passed: `{k:v for k,v in trainer.losses.items() if "total" in k}`
- **Fix**: Pass the full dict: `plot_losses(trainer.losses, save_path=..., plot=False)`
- **Impact**: 8 subjects (featonly seed=0) completed training but no `summary.txt` generated; require re-evaluation

### Bug 2: State dict mismatch in `quick_attn_compare.py`
- **Cause**: Default `recon_num_layers=2` in the analysis script, but trained models used `recon_num_layers=1`
- **Fix**: Changed default to `recon_num_layers=1`
- **Error message**: `RuntimeError: Missing key(s) in state_dict: 'recon_model.decoder.layers.1.*'`

### Bug 3: Insufficient epoch time improvement after removing Temporal GAT
- **Cause**: `TransformerReconstruction` retains O(W^2) self-attention and cross-attention
- **Mitigation**: Reduced `recon_d_model` from 128 -> 64 (90s/ep -> 66s/ep)

---

## 7. Current Status and Remaining Work

### Completed
- [x] feat+temp baseline: 44 subjects trained and evaluated
- [x] featonly_coop seed=2026: 13 subjects trained, 12 evaluated
- [x] interonly_coop seed=2026: 7 subjects trained and evaluated (ongoing)
- [x] Attention analysis tool (`quick_attn_compare.py`) developed
- [x] Consolidated results CSV (`results_summary_all.csv`)
- [x] Project summary document (this file)

### Remaining
- [ ] featonly_coop seed=0: 8 subjects have trained models but no `summary.txt` -> re-evaluate
- [ ] featonly_coop seed=2026 machine-4-1: training complete, evaluation pending
- [ ] interonly_coop seed=2026: subjects machine-2-4 onward still training
- [ ] interonly_coop attention analysis: no attention npy files yet -> run `quick_attn_compare.py` variant for inter-only models
- [ ] Verify whether inter-only A_feat better captures cooperation signal than full-graph A_feat

---

## 8. Key Hyperparameters (featonly / interonly_coop)

```
lookback          = 300     # Input window size
n_features        = 38      # EEG channels (19 x 2 subjects)
n_ch_per          = 19      # Channels per subject
out_dim           = 38      # Forecast / reconstruction output dim
gru_hid_dim       = 150     # GRU hidden size
gat_heads_feat    = 2       # GAT multi-head count
recon_d_model     = 64      # Transformer d_model
recon_nhead       = 4       # Transformer attention heads
recon_num_layers  = 1       # Transformer encoder layers
dropout           = 0.25
lambda_forecast   = 1.0
lambda_recon      = 1.0
lambda_inter      = 0.1     # (0.0 recommended for interonly_coop)
lambda_coop       = 1.0
coop_pos_weight   = 3.0     # BCE positive weight for class imbalance
epochs            = 200
batch_size        = 32
lr                = 1e-4
seed              = 2026
```

---

## 9. References

- **MTAD-GAT**: Zhao et al., "Multivariate Time-Series Anomaly Detection via Graph Attention Network", ICDM 2020
- **GAT**: Velickovic et al., "Graph Attention Networks", ICLR 2018
- **GATv2**: Brody et al., "How Attentive are Graph Attention Networks?", ICLR 2022
- **POT (Peaks Over Threshold)**: Siffer et al., anomaly threshold detection method
- **BF (Best F1)**: Oracle F1 by exhaustive threshold search over test set

---

*This document reflects the project state as of 2026-04-03. Update after all experiments are complete.*
