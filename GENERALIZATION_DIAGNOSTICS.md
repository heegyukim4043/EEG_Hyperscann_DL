# Generalization Diagnostics

- Subjects analyzed: 44
- Run root: `runs_PD3_interonly_coop3_dgcn_fb\unified_lb300_ds2_seed2026`

## Correlation

- pos_rate_mean vs mean_AUPRC: **r=0.3219**
- pair12 pos_rate vs pair12 AUPRC: **r=0.3196**
- pair13 pos_rate vs pair13 AUPRC: **r=0.3481**
- pair23 pos_rate vs pair23 AUPRC: **r=0.2274**

## Group Summary

| group | n | mean_AUPRC | std_AUPRC | mean_pos_rate |
|---|---:|---:|---:|---:|
| High(>20%) | 25 | 0.5721 | 0.2062 | 0.2509 |
| Low(<5%) | 2 | 0.0712 | 0.0134 | 0.0345 |
| Mid(5-20%) | 16 | 0.5807 | 0.2695 | 0.1220 |

## Extremes

- Best: `machine-3-4` mean_AUPRC=0.9058, pos_rate_mean=0.1840, group=Mid(5-20%)
- Worst: `machine-1-1` mean_AUPRC=0.0345, pos_rate_mean=0.0556, group=Mid(5-20%)

## Bottom 10 Subjects

| subject | mean_AUPRC | pos_rate_mean | group |
|---|---:|---:|---|
| machine-1-1 | 0.0345 | 0.0556 | Mid(5-20%) |
| machine-1-4 | 0.0617 | 0.0371 | Low(<5%) |
| machine-1-3 | 0.0807 | 0.0319 | Low(<5%) |
| machine-8-1 | 0.1329 | 0.2200 | High(>20%) |
| machine-5-1 | 0.1798 | 0.0746 | Mid(5-20%) |
| machine-9-1 | 0.2097 | 0.0632 | Mid(5-20%) |
| machine-4-1 | 0.2230 | 0.2479 | High(>20%) |
| machine-3-1 | 0.2301 | 0.1483 | Mid(5-20%) |
| machine-7-1 | 0.2617 | 0.2720 | High(>20%) |
| machine-2-1 | 0.3350 | 0.2490 | High(>20%) |