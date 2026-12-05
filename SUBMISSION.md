# Submission Report — VIT X Yubi Engineering Campus Challenge (Problem 2)

**Challenge**: Illiquid Asset Valuation & Uncertainty Calibration  
**Repository**: `yubi-challenge-2/`

---

## 1. Executive Summary

We deliver a deterministic, glass-box fixed-income inference engine for illiquid corporate bonds, structured debt, and unlisted debentures. Instead of predicting unconstrained clean prices directly (which violates no-arbitrage bounds and causes quantile crossing), our architecture pairs exact DCF mathematics with conformalized heteroscedastic credit-spread modeling:

1. **Exact Fixed-Income DCF Mathematics** ([src/pricing_math.py](src/pricing_math.py)) — Calendar-aware `ACT/365` and `30/360` day-count conventions, backward coupon schedules, accrued interest, safeguarded YTM solver, Macaulay & Modified Duration, DV01, Convexity, and vectorized batch valuation.
2. **Leakage-Free Comparable Priors** ([src/features.py](src/features.py)) — Hierarchical comparable liquid spread curves fitted strictly on training comparables, exponential liquidity decay (`15d`, `30d`, `90d`), market-adjusted stale-quote blending, and missingness indicators.
3. **Hybrid ML + Joint Mondrian & Regime-Adaptive Conformal Calibration** ([src/model.py](src/model.py)):
   - **Point Valuation**: Gradient-boosted residual credit spread (`CatBoostRegressor` / `HistGradientBoostingRegressor`) over comparable curves, projected deterministically via DCF bond math.
   - **Monotonic Uncertainty Scale**: Asymmetric downside/upside semi-deviation models monotonically constrained with respect to `days_since_last_trade`, `rating_notch`, and `liquidity_decay`.
   - **Joint Mondrian + Regime-Adaptive Conformal Calibration**: Calibrates finite-sample nonconformity multipliers jointly across `(liquidity_tier, instrument_type)` plus a held-out `Credit_Stress_Illiquidity` regime multiplier, preserving exact price-yield duality and zero interval crossing.
   - **Glass-Box Attribution**: Decomposes every prediction into risk-free yield, comparable liquid curve spread, ML idiosyncratic delta, and percentage of 95% interval width attributable to liquidity staleness.
4. **Runtime Invariant Guardrails** ([src/invariants.py](src/invariants.py)) — Enforces zero `NaN`/`Inf`, strict clean/dirty price positivity (with bisection floor safeguard), `Dirty = Clean + Accrued`, undiscounted cash-flow bounds, nested 95%/90% intervals, non-negative sensitivities, and counterfactual monotonicity.

---

## 2. Baseline & Ablation Benchmark (`seed=42`, `n_test = 1,200`)

| Model / Baseline | Clean Price MAE | Spread MAE (bps) | PICP 90% | PICP 95% | Interval Crossing Rate |
|---|---:|---:|---:|---:|---:|
| Stale Last-Trade Carry-Forward | 2.2561 | 52.623 | — | — | — |
| Matrix Pricing (Comparable Curve Only) | 5.6676 | 133.846 | — | — | — |
| Uncalibrated Quantile GBDT | 1.1367 | 28.363 | 0.8542 | 0.9067 | 37.67% (`0.3767`) |
| **Hybrid DCF + Mondrian Conformal (Ours)** | **1.1600** | **28.718** | **0.9450** | **0.9750** | **0.00% (`0.0`)** |

**Key Takeaway**: Our engine cuts Clean Price MAE by **79.5%** vs. pure matrix pricing (`5.6676 -> 1.1600`) and **48.6%** vs. stale carry-forward (`2.2561 -> 1.1600`), while eliminating the **37.67%** quantile crossing and under-coverage (`85.42%` / `90.67%`) of raw uncalibrated quantile ML.

---

## 3. Subgroup & Out-of-Time Calibration Results

### Subgroup Coverage (OOS Test, `n = 1,200`, `R² = 0.98127`)
| Subgroup | Count | PICP 90% | PICP 95% | MPIW 90% (Price) | Clean Price MAE |
|---|---:|---:|---:|---:|---:|
| Liquid (`<= 14d`) | 337 | 0.9139 | 0.9496 | 2.3132 | 0.6499 |
| Semi-Liquid (`15–60d`) | 151 | 0.9669 | 0.9868 | 5.9831 | 0.7416 |
| Illiquid (`61–150d`) | 287 | 0.9582 | 0.9826 | 8.1939 | 1.0346 |
| Deeply-Illiquid (`> 150d`) | 425 | 0.9529 | 0.9859 | 12.0131 | 1.7978 |
| Corporate Bond | 568 | 0.9208 | 0.9577 | 2.9979 | 0.7941 |
| Structured Debt | 285 | 0.9930 | 1.0000 | 11.3167 | 0.9469 |
| Unlisted Debenture | 347 | 0.9452 | 0.9827 | 12.1388 | 1.9338 |

### Temporal Walk-Forward & Out-of-Regime Stress Validation
- **Temporal Out-of-Time Split** (chronological by `settlement_date`, `n_test = 1,200`):
  - Clean Price MAE = **`1.0484`** | **R² = `0.9862`** | **90% PICP = `0.9233`** | **95% PICP = `0.9625`**
- **Credit Stress Regime** (`Credit_Stress_Illiquidity`, `n = 1,200`):
  - Clean Price MAE = **`1.4943`** | **R² = `0.97611`** | **90% PICP = `0.8792`** | **95% PICP = `0.9350`** (automatic widening of 95% spread width to `545.92 bps` vs `428.44 bps` in mixed OOS).

### Uncertainty Coherency & Runtime Audit
- **Spread Width (95%) vs. `log1p(days_since_last_trade)` correlation**: `+0.4043` (`+0.5140` in OOT)
- **Spread Width (95%) vs. `rating_notch` correlation**: `+0.2204` (`+0.3040` in OOT)
- **Clean Price Width (95%) vs. `modified_duration` correlation**: `+0.1712`
- **Counterfactual Monotonicity Audit**: Passed for both `staleness` and `rating_notch` perturbations.
- **Runtime Invariants**: Passed all `9` mathematical & financial checks across `1,200` rows (`0` violations).
- **Diagnostics Plot**: See [`artifacts/calibration_diagnostics.png`](artifacts/calibration_diagnostics.png).

---

## 4. High-Throughput Inference Benchmark
- **Batch Size**: `25,000` fixed-income instruments (including vectorized DCF pricing, glass-box attribution, conformal interval projection, and invariant checks)
- **Total Runtime**: `1.0889 seconds`
- **Throughput**: `22,958.6 instruments/sec` (`43.56 ms` per `1,000` instruments)

---

## 5. Verification Commands

```bash
# Run 16 unit, invariant, adversarial, and calibration tests
.venv/Scripts/python.exe -m pytest -v tests/

# Run full pipeline, ablation baselines, OOT split, diagnostics plot, and 25k benchmark
.venv/Scripts/python.exe -m src.main --n-samples 6000 --seed 42 --output-dir artifacts --benchmark-n 25000 --save-model

# Score an external CSV/Parquet dataset using a saved model
.venv/Scripts/python.exe -m src.main --load-model artifacts/valuation_engine.pkl --predict-csv path/to/bonds.csv --output-dir artifacts
```
