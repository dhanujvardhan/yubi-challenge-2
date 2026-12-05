# Illiquid Asset Valuation & Uncertainty Calibration Report

- **Engine Backend**: `catboost`
- **Train / Cal / Test Split**: 3600 / 1200 / 1200
- **Invariants Passed**: `True` (9 checks across 1200 rows)

## Baseline & Ablation Comparison (OOS Test)

| Model / Baseline | Clean Price MAE | Spread MAE (bps) | PICP 90% | PICP 95% | Crossing Rate |
|---|---:|---:|---:|---:|---:|
| Stale Last-Trade Carry-Forward | 2.2561 | 52.623 | — | — | — |
| Matrix Pricing (Liquid Curve Only) | 5.6676 | 133.846 | — | — | — |
| Uncalibrated Quantile GBDT | 1.1514 | 28.984 | 0.8333 | 0.8975 | 0.3742 |
| **Hybrid DCF + Mondrian Conformal (Ours)** | **1.16** | **28.718** | **0.9417** | **0.9767** | **0.0** |

## Subgroup Calibration (OOS Test)

| Subgroup | Count | PICP 90% | PICP 95% | MPIW 90% (Price) | Clean Price MAE |
|---|---:|---:|---:|---:|---:|
| Deeply-Illiquid | 425 | 0.9506 | 0.9882 | 11.0865 | 1.7978 |
| Illiquid | 287 | 0.9547 | 0.9826 | 6.8291 | 1.0346 |
| Liquid | 337 | 0.9139 | 0.9496 | 2.0879 | 0.6499 |
| Semi-Liquid | 151 | 0.9536 | 0.9934 | 5.0364 | 0.7416 |
| Corporate Bond | 568 | 0.9208 | 0.9613 | 2.9533 | 0.7941 |
| Structured Debt | 285 | 0.9789 | 1.0 | 7.7908 | 0.9469 |
| Unlisted Debenture | 347 | 0.9452 | 0.9827 | 12.2134 | 1.9338 |

## Temporal Out-of-Time & Credit Stress Validation

- **Out-of-Time Walk-Forward**: Clean Price MAE = **1.0484**, 90% PICP = **0.9217**, 95% PICP = **0.9592**
- **Credit Stress Regime**: Clean Price MAE = **1.4943**, 90% PICP = **0.865**, 95% PICP = **0.9417**

## Throughput Benchmark

- Evaluated **10000** instruments in **0.3557s** (**28116.4 instruments/sec**, **35.57 ms / 1k bonds**).
