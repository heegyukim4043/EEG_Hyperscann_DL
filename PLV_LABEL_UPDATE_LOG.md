# PLV Label-Window Update Log (0?6s)

Date: 2026-04-13
Scope: Generate new label window (0?6s for label1), recompute PLV/Coherence with new labels, and store log for verification. No existing results were overwritten.

## Summary
- New label files were created with suffix `label_vec_0to6` (2s extension at 300 Hz = 600 samples).
- PLV/Coherence results were recomputed using the new labels and stored under a new output directory.
- Integrated (all-pairs averaged) summary was generated and saved.

## New Label Generation
- Source labels: `datasets/PD3/processed/*_label_vec.pkl`
- New labels: `datasets/PD3/processed/*_label_vec_0to6.pkl`
- Logic: for each label1 segment, extend the end by 600 samples (2 seconds) without exceeding sequence length.

## PLV/Coherence Recompute
- Script: `analyze_plv_bands.py`
- Measures: `plv`, `coh`
- Windowing: `lookback=150`, `stride=150`, `fs=300` (non-overlapping)
- Permutations: `n_perm=1000`, `fdr_alpha=0.05`
- Output dir: `plv_analysis_nonoverlap_0to6`

## Commands Used
- `python analyze_plv_bands.py --processed_dir datasets/PD3/processed --all_subjects --all_pairs --stride 150 --n_perm 1000 --measures plv,coh --label_suffix label_vec_0to6 --out_dir plv_analysis_nonoverlap_0to6 --resume`

## Key Outputs
- Label files: `datasets/PD3/processed/*_label_vec_0to6.pkl` (88 files)
- Pair-level summaries:
- `plv_analysis_nonoverlap_0to6/12/_GROUP/group_summary.txt`
- `plv_analysis_nonoverlap_0to6/13/_GROUP/group_summary.txt`
- `plv_analysis_nonoverlap_0to6/23/_GROUP/group_summary.txt`
- Integrated summary:
- `plv_analysis_nonoverlap_0to6/_ALL_PAIRS/integrated_summary.txt`
- Label1 mean/std CSV (all-pairs averaged):
- `plv_analysis_nonoverlap_0to6/_ALL_PAIRS/integrated_label1_mean_std.csv`

## Integrated Label1 (All Pairs Averaged)
- n_subjects = 43
- PLV label1 mean ¡¾ std:
- delta 0.6808 ¡¾ 0.0067
- theta 0.5332 ¡¾ 0.0093
- alpha 0.4919 ¡¾ 0.0123
- beta  0.2754 ¡¾ 0.0046
- gamma 0.2380 ¡¾ 0.0030
- Coherence label1 mean ¡¾ std:
- delta 0.6696 ¡¾ 0.0058
- theta 0.5678 ¡¾ 0.0079
- alpha 0.5278 ¡¾ 0.0091
- beta  0.3036 ¡¾ 0.0051
- gamma 0.2623 ¡¾ 0.0037

## Validation Plan (Log-Based)
- Confirm label files count and naming:
- `datasets/PD3/processed/*_label_vec_0to6.pkl` should exist for all train/test subjects.
- Confirm integrated summary exists and is updated:
- `plv_analysis_nonoverlap_0to6/_ALL_PAIRS/integrated_summary.txt` timestamp should match this run.
- Confirm label1 sample counts increased vs original (spot-check a few subjects):
- Compare `*_label_vec.pkl` vs `*_label_vec_0to6.pkl` label1 counts.
- Confirm output completeness for pairs 12/13/23:
- Each pair directory should contain `_GROUP/group_summary.txt` and `group_plv_result.npy`.
