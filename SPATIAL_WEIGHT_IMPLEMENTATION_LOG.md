# Spatial Weighted GAT Implementation Log

Date: 2026-04-13
Scope: Add spatial inverse-distance edge weights (DSI24) for InterOnly GAT. Existing behavior remains unchanged unless the new flag is enabled.

## Summary
- Added spatial weight utility to build/cache inverse-distance weights from DSI24 labels.
- Enabled optional spatial weighting in `train_PD3_pairwise_interonly_coop.py`.
- DGLInterGAT now supports `edge_weight` and passes it to GATConv/GATv2Conv.

## Files Changed
- `spatial_weight.py` (new): load labels, compute inverse-distance weights using standard montage, cache to .npy.
- `dgl_layers_inter.py`: add optional `edge_weight` support; pass `edge_weight` to GAT; cache per batch/device.
- `mtad_gat_interonly_coop.py`: accept `spatial_weight` and pass to `DGLInterGAT`.
- `train_PD3_pairwise_interonly_coop.py`: add CLI flags + load/cache spatial weights; pass to model.

## New CLI Flags
- `--spatial_weight` Enable spatial inverse-distance weights.
- `--locs_mat` DSI24 labels file (default `DSI24_locs.mat`).
- `--spatial_weight_cache` Cache path (default `datasets/PD3/processed/dsi24_spatial_weight.npy`).
- `--spatial_weight_eps` Epsilon for inverse-distance (default 1e-3).
- `--spatial_weight_norm / --no-spatial_weight_norm` Normalize to [0,1] (default true).

## Example Usage
```
python train_PD3_pairwise_interonly_coop.py \
  --processed_dir datasets/PD3/processed \
  --pairs 12 \
  --subject_range 1,2 --sub_range 1,4 \
  --use_cuda --downsample 2 --lookback 300 \
  --lambda_inter 0.0 --lambda_coop 1.0 \
  --spatial_weight \
  --locs_mat DSI24_locs.mat
```

## Validation Plan (Log-Based)
- Confirm cache created:
  - `datasets/PD3/processed/dsi24_spatial_weight.npy`
- Confirm run config includes spatial flags:
  - `runs_PD3_interonly_coop/.../config.json` contains `spatial_weight: true`
- Check console log:
  - `[Spatial] weight shape=(19, 19)` appears once at startup
- Sanity check edge weights:
  - min/max printed should be within [0,1] when normalization is on
- Optional: compare A_feat stats before/after spatial weighting
  - `attn/A_feat_label*.npy` mean values
