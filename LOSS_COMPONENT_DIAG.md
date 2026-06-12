# Loss Component Diagnostics

- Source log: `runs_PD3_interonly_coop3_warmup_robust\launch_logs\resume_warmup_44_260525_134108.out.log`
- Subject block analyzed: `machine-6-2`
- Epoch range: 1 to 120 (n=120)
- Latest val loss: 0.9146
- Best val loss in block: 0.9128

## Mean Weighted Contribution

| Component | Mean | Share of total |
|---|---:|---:|
| Forecast | 0.6501 | 49.4% |
| Reconstruction | 0.4135 | 31.4% |
| Inter | 0.0000 | 0.0% |
| Coop (lambda*loss) | 0.0346 | 2.6% |
| Align (lambda*loss) | 0.0214 | 1.6% |
| Delta (lambda*loss) | 0.0271 | 2.1% |
| Total | 1.3150 | 100.0% |

## Decision Hint

- Reconstruction term dominates coop. Consider decoder capacity/cost and lookback sensitivity.
