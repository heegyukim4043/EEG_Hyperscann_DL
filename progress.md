# Progress Report

**Last updated**: 2026-06-04 (Asia/Seoul)  
**Project root**: `mtad-gat-pytorch-main`

## 1. Project Goal

The project extends MTAD-GAT for hyperscanning EEG to do both:
- Time-series event/cooperation detection (label 1 vs label 0).
- Inter-brain network interpretation via attention and synchrony measures (PLV/iCOH/wPLI/AEC/coherence).

## 2. Data and Label Context

- Dataset: PD3 hyperscanning EEG.
- Node setup: 19 channels per person, pairwise graph uses 38 nodes.
- Pairs: `12`, `13`, `23`.
- Base labels: `*_label_vec.pkl`.
- Extended labels also generated: `*_label_vec_0to6.pkl` (label1 window extended by +2s at 300 Hz).

## 3. Implemented Methodology

### 3.1 Model/Training Tracks

1. Baseline MTAD-GAT (feature + temporal GAT).
2. `featonly_coop` (temporal GAT removed, CoopHead added).
3. `interonly_coop` (inter-brain bipartite GAT only).
4. `interonly_coop3_dgcn_fb` line:
- DGCN option.
- Filter-bank option (`theta` or `delta+theta` experiments).
- Transformer decoder default.
- Robust scaling (`robust_mad`).
- Warmup schedules for `lambda_coop`, `lambda_align`, `lambda_delta`.
- Synchrony prior injection (`sync_prior`) + alignment/delta losses.
- Early stopping (`patience`, `min_delta`) and AMP support in trainer pipeline.

### 3.2 Synchrony/Interpretability Tracks

1. PLV-family analyses under `plv_analysis_nonoverlap*`.
2. Attention-vs-connectivity comparison outputs under:
- `conn_attn_compare_independent/run_260515_171314`
- `conn_attn_compare_prev_plv`
- `interonly_plv_compare.csv`
3. Spatial inverse-distance weighting implementation for inter-only GAT (`DSI24_locs` based).

## 4. Result Summary (Computed So Far)

### 4.1 Historical model-level summary

From `PROJECT_SUMMARY.md`:

| Model | Subjects | POT-F1 | BF-F1 | Eps-F1 |
|---|---:|---:|---:|---:|
| Baseline feat+temp | 44 | 0.5199 | 0.6112 | 0.0224 |
| featonly_coop | 12 | 0.6178 | 0.7273 | 0.0344 |
| interonly_coop | 7 (partial at that time) | 0.5629 | 0.6545 | 0.0366 |

### 4.2 Generalization diagnostics (44-subject run snapshot)

From `GENERALIZATION_DIAGNOSTICS.md`:

- `pos_rate_mean` vs `mean_AUPRC`: **r = 0.3219**
- Group AUPRC:
- High(>20%): mean 0.5721
- Mid(5-20%): mean 0.5807
- Low(<5%): mean 0.0712
- Best subject: `machine-3-4` (mean_AUPRC 0.9058)
- Worst subject: `machine-1-1` (mean_AUPRC 0.0345)

### 4.3 InterOnly PLV comparison highlights

From `interonly_plv_compare.csv` (n=8 in that comparison set):

- `icoh_theta` vs POT-F1: **r = +0.9524, p = 0.0000** (strong positive)
- `aec_theta` vs POT-F1: **r = -0.7619, p = 0.0040** (strong negative)
- `xcorr_gamma` vs POT-F1: **r = +0.8095, p = 0.0007**

### 4.4 Independent attention-connectivity comparison

From `conn_attn_compare_independent/run_260515_171314/conn_attn_correlation.csv`:

- Total rows: 7680.
- Mean Spearman by condition:
- `label0`: +0.0329
- `label1`: -0.0068
- `diff`: -0.0160
- Highest mean Spearman measure-band entries:
- `aec-delta`: +0.0626
- `plv-delta`: +0.0454
- `wpli-theta`: +0.0414

### 4.5 Label-window (0-6s) synchrony recompute

From `PLV_LABEL_UPDATE_LOG.md` (`plv_analysis_nonoverlap_0to6`):

- New label files created: 88 (`*_label_vec_0to6.pkl`).
- Integrated label1 means (all pairs avg, n=43):
- PLV theta: `0.5332 +/- 0.0093`
- Coherence theta: `0.5678 +/- 0.0079`

## 5. Current Training Progress

Primary active run:
- Active run: `priority_focal2_44`
- Log: `runs_PD3_interonly_coop3_warmup_robust/launch_logs/priority_focal2_44_260604_085631.out.log`
- Error/warning log: `runs_PD3_interonly_coop3_warmup_robust/launch_logs/priority_focal2_44_260604_085631.err.log`
- PID: `25752` (worker) + `3812` (helper)
- GPU status at launch: approximately `68%`, `3473/11264 MiB`
- Base config: same as `dynamic_pos_weight`, with `--focal_gamma 2.0`

### 5.1 Warmup-Robust Snapshot (completed)

- Root: `runs_PD3_interonly_coop3_warmup_robust/unified_lb300_ds2_seed2026`
- Subjects with eval files: `44/44`
- Metric valid counts are shown as `n/N` (`N=44`).

| Metric | Mean | Std | Min | Max | n/N |
|---|---:|---:|---:|---:|---:|
| mean_AUPRC | 0.4209 | 0.2967 | 0.0296 | 0.9169 | 43/44 |
| mean_MCC | 0.2939 | 0.3221 | -0.0382 | 0.8362 | 43/44 |
| pair12_AUPRC | 0.4113 | 0.3010 | 0.0293 | 0.9078 | 43/44 |
| pair13_AUPRC | 0.4169 | 0.2998 | 0.0299 | 0.9148 | 43/44 |
| pair23_AUPRC | 0.4442 | 0.2913 | 0.0848 | 0.9402 | 42/44 |

### 5.2 Dynamic `pos_weight` Run (completed)

- Root: `runs_PD3_interonly_coop3_priority_dynamicpw/unified_lb300_ds2_seed2026`
- Subjects with eval files: `44/44`
- Metric valid counts are shown as `n/N` (`N=44`).

| Metric | Mean | Std | Min | Max | n/N |
|---|---:|---:|---:|---:|---:|
| mean_AUPRC | 0.3027 | 0.2527 | 0.0386 | 0.8781 | 43/44 |
| mean_MCC | 0.1684 | 0.2545 | -0.0214 | 0.7919 | 43/44 |
| pair12_AUPRC | 0.2979 | 0.2582 | 0.0343 | 0.9282 | 43/44 |
| pair13_AUPRC | 0.2945 | 0.2529 | 0.0346 | 0.8787 | 43/44 |
| pair23_AUPRC | 0.3223 | 0.2504 | 0.0789 | 0.9274 | 42/44 |

Current comparison:
- `warmup_robust` outperforms `dynamic_pos_weight` on mean AUPRC (`0.4209` vs `0.3027`).
- `warmup_robust` outperforms `dynamic_pos_weight` on mean MCC (`0.2939` vs `0.1684`).
- `dynamic_pos_weight` completed all subjects but produced lower mean AUPRC and MCC under the current configuration.

### 5.3 Focal Loss Run (`gamma=2`)

- Status: running.
- Planned root: `runs_PD3_interonly_coop3_priority_focal2/unified_lb300_ds2_seed2026`
- Base config: same as `dynamic_pos_weight`, with `--focal_gamma 2.0`.
- Launch log: `runs_PD3_interonly_coop3_warmup_robust/launch_logs/priority_focal2_44_260604_085631.out.log`
- Launch time: 2026-06-04 08:56 KST

## 6. Other Run States

- `runs_PD3_interonly_coop3_fb_theta_only_10sub`: partial progress only (3 subjects with `coop_eval.json`).
- `runs_PD3_interonly_coop3_fb_delta_theta_10sub`: partial progress; crashed at `machine-3-1` with CUDA illegal memory access (after epoch 11 in the logged resume run).
- Queue watcher file exists: `runs_PD3_interonly_coop3_warmup_robust/launch_logs/post_warmup_queue.status` (started; waiting for warmup completion trigger).

## 7. Key Files for Verification

- `PROJECT_SUMMARY.md`
- `GENERALIZATION_DIAGNOSTICS.md`
- `PLV_LABEL_UPDATE_LOG.md`
- `SPATIAL_WEIGHT_IMPLEMENTATION_LOG.md`
- `interonly_plv_compare.csv`
- `conn_attn_compare_independent/run_260515_171314/conn_attn_correlation.csv`
- `runs_PD3_interonly_coop3_warmup_robust/launch_logs/resume_warmup_44_260525_134108.out.log`

## 8. New Priority Pipeline (2026-05-29)

Applied based on requested priority:

1. Dynamic `pos_weight` first.
2. Warmup/loss composition diagnosis from current log.
3. Focal loss (`gamma=2`) after dynamic run.
4. RevIN reserved as mid-term option if variance remains high.

### 8.1 Code Updates Completed

- `train_PD3_interonly_coop3_dgcn_fb.py`
- Fixed scheduled lambda application bug in `TrainerCoopFlexible._compute_losses()`:
- now uses `cur_lambda_*` (epoch-scheduled values) instead of fixed `lambda_*`.
- Added explicit class-imbalance controls:
- `--pos_weight_mode {dynamic,fixed}` (default `dynamic`)
- `--fixed_pos_weight` (used only in fixed mode)
- `--pos_weight_min`, `--pos_weight_max` (optional clamp)
- Training log now prints `pos_rate` and resulting `pos_weight` per pair.

### 8.2 Warmup Log Diagnosis (Current Active Subject Block)

Generated files:
- `LOSS_COMPONENT_DIAG.md`
- `loss_component_diag.csv`

From current block (`machine-6-2`, epochs 1-120):
- Latest val loss: `0.9146`
- Best val loss in block: `0.9128`
- Mean weighted contribution share:
- Forecast: `49.4%`
- Reconstruction: `31.4%`
- Coop weighted: `2.6%`
- Align weighted: `1.6%`
- Delta weighted: `2.1%`

Interpretation:
- Current val behavior is forecast/reconstruction dominated rather than coop-loss dominated.
- Next tuning priority should focus on representation/decoder efficiency before aggressive coop-weight increase.

### 8.3 Queued Computation (Auto-Start After Current Warmup Completes)

Queue script:
- `queue_priority_after_warmup.ps1`

Queue status file:
- `runs_PD3_interonly_coop3_warmup_robust/launch_logs/priority_queue.status`

Execution order:
1. `priority_dynamicpw44`
- Script: `train_PD3_interonly_coop3_dgcn_fb.py`
- 44-subject full range (`subject_range 1,11`, `sub_range 1,4`)
- `--pos_weight_mode dynamic`
- `--focal_gamma 0.0`
- Run root: `runs_PD3_interonly_coop3_priority_dynamicpw`

2. `priority_focal2_44` (starts only after step 1 finishes)
- Same base config + `--focal_gamma 2.0`
- Run root: `runs_PD3_interonly_coop3_priority_focal2`

## 9. Final Priority Experiment Results (2026-06-12)

### 9.1 Focal Loss Run (`gamma=2`, original labels)

- Root: `runs_PD3_interonly_coop3_priority_focal2/unified_lb300_ds2_seed2026`
- Status: completed.
- Subjects with eval files: `44/44`
- Metric valid counts are shown as `n/N` (`N=44`).

| Metric | Mean | Std | Min | Max | n/N |
|---|---:|---:|---:|---:|---:|
| mean_AUPRC | 0.4944 | 0.2951 | 0.0365 | 0.9064 | 43/44 |
| mean_MCC | 0.3667 | 0.3081 | -0.0392 | 0.8108 | 43/44 |
| pair12_AUPRC | 0.4854 | 0.3009 | 0.0285 | 0.9181 | 43/44 |
| pair13_AUPRC | 0.4888 | 0.3019 | 0.0423 | 0.9211 | 43/44 |
| pair23_AUPRC | 0.5204 | 0.2824 | 0.0880 | 0.9043 | 42/44 |
| pair12_f1_opt | 0.4952 | 0.2630 | 0.0000 | 0.8636 | 43/44 |
| pair13_f1_opt | 0.4881 | 0.2735 | 0.0000 | 0.8592 | 43/44 |
| pair23_f1_opt | 0.5188 | 0.2364 | 0.0329 | 0.8433 | 42/44 |

- Best subject: `machine-2-4`, `mean_AUPRC=0.9064`
- Worst subject: `machine-1-1`, `mean_AUPRC=0.0365`

### 9.2 Focal Loss Run (`gamma=2`, `0to6` extended labels)

- Root: `runs_PD3_interonly_coop3_focal2_label0to6/unified_lb300_ds2_seed2026`
- Status: completed.
- Subjects with eval files: `44/44`
- Metric valid counts are shown as `n/N` (`N=44`).
- Label update: label-1 event end was extended by `600` samples (`2 s` at `300 Hz`), changing the original `0-4 s` event window to `0-6 s`.

| Metric | Mean | Std | Min | Max | n/N |
|---|---:|---:|---:|---:|---:|
| mean_AUPRC | 0.4979 | 0.2636 | 0.0573 | 0.9363 | 43/44 |
| mean_MCC | 0.3033 | 0.2867 | -0.0087 | 0.8171 | 43/44 |
| pair12_AUPRC | 0.4943 | 0.2703 | 0.0556 | 0.9546 | 43/44 |
| pair13_AUPRC | 0.4930 | 0.2737 | 0.0589 | 0.9385 | 43/44 |
| pair23_AUPRC | 0.5170 | 0.2472 | 0.1382 | 0.9157 | 42/44 |
| pair12_f1_opt | 0.5362 | 0.2261 | 0.0076 | 0.8853 | 43/44 |
| pair13_f1_opt | 0.5346 | 0.2270 | 0.0277 | 0.8884 | 43/44 |
| pair23_f1_opt | 0.5592 | 0.1825 | 0.0629 | 0.8753 | 42/44 |

- Best subject: `machine-2-4`, `mean_AUPRC=0.9363`
- Worst subject: `machine-1-1`, `mean_AUPRC=0.0573`

### 9.3 Current Interpretation

- `focal_gamma=2` is the strongest completed configuration so far for model performance.
- The `0to6` label extension only slightly improved mean AUPRC (`0.4944` to `0.4979`) but improved F1-opt stability across pairs.
- The main remaining issue is subject-level variance, especially low-performing subjects such as `machine-1-1`.
- Code review should focus on the interaction between class imbalance handling, lambda scheduling, PLV/attention alignment losses, and the forecasting/reconstruction-dominated validation loss.
