# Illiquid Asset Valuation & Uncertainty Calibration Report

- **Engine Backend**: `catboost`
- **Train / Cal / Test Split**: 3600 / 1200 / 1200
- **Invariants Passed**: `True` (9 checks across 1200 rows)

## Baseline & Ablation Comparison (OOS Test)

| Model / Baseline | Clean Price MAE | Spread MAE (bps) | PICP 90% | PICP 95% | Crossing Rate |
|---|---:|---:|---:|---:|---:|
| Stale Last-Trade Carry-Forward | 2.2561 | 52.623 | — | — | — |
| Matrix Pricing (Liquid Curve Only) | 5.6676 | 133.846 | — | — | — |
| Uncalibrated Quantile GBDT | 1.1367 | 28.363 | 0.8542 | 0.9067 | 0.3767 |
| **Hybrid DCF + Mondrian Conformal (Ours)** | **1.16** | **28.718** | **0.945** | **0.975** | **0.0** |

## Subgroup Calibration (OOS Test)

| Subgroup | Count | PICP 90% | PICP 95% | MPIW 90% (Price) | Clean Price MAE |
|---|---:|---:|---:|---:|---:|
| Deeply-Illiquid | 425 | 0.9529 | 0.9859 | 12.0131 | 1.7978 |
| Illiquid | 287 | 0.9582 | 0.9826 | 8.1939 | 1.0346 |
| Liquid | 337 | 0.9139 | 0.9496 | 2.3132 | 0.6499 |
| Semi-Liquid | 151 | 0.9669 | 0.9868 | 5.9831 | 0.7416 |
| Corporate Bond | 568 | 0.9208 | 0.9577 | 2.9979 | 0.7941 |
| Structured Debt | 285 | 0.993 | 1.0 | 11.3167 | 0.9469 |
| Unlisted Debenture | 347 | 0.9452 | 0.9827 | 12.1388 | 1.9338 |

## Temporal Out-of-Time & Credit Stress Validation

- **Out-of-Time Walk-Forward**: Clean Price MAE = **1.0484**, 90% PICP = **0.9233**, 95% PICP = **0.9625**
- **Credit Stress Regime**: Clean Price MAE = **1.4943**, 90% PICP = **0.8792**, 95% PICP = **0.935**

## Throughput Benchmark

- Evaluated **25000** instruments in **1.0953s** (**22824.6 instruments/sec**, **43.81 ms / 1k bonds**).
