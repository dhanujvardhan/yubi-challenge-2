**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration  
**Candidate Name:** Dhanuj Vardhan Goyal  
**Institution & Roll Identifier:** Vellore Institute of Technology (VIT) | 23BAI10141  
**GitHub Repository Link:** https://github.com/Dhanujvardhan/yubi-challenge-2  
**Target Commit Hash:** `79f33c5138996c065ca98c8a81d4c3cf6f423d7a` (frozen code baseline; HEAD adds this SHA)

## 1. Problem Definition
Illiquid fixed-income instruments (unlisted debentures, structured debt, thinly traded corporate bonds) lack continuous order-book price discovery. Mark-to-market engines must infer Clean Price, Yield-to-Maturity (YTM), and Credit Spread from sparse, stale, and missing microstructure signals while issuing mathematically calibrated uncertainty intervals reflecting liquidity scarcity, credit quality, and duration sensitivity.

## 2. Solution Approach with usecase
Credit analysts and automated risk desks submit bond term sheets and stale market snapshots via CLI or batch CSV/Parquet:
1. Compute deterministic day-count year fractions (`ACT/365`, `30/360`), accrued interest, and risk-free priors.
2. Lookup hierarchical comparable liquid spread curves and apply exponential staleness decay (`15d`, `30d`, `90d`).
3. Predict residual credit spread over comparable curves, estimate asymmetric uncertainty bounds, and project through DCF math into Clean/Dirty Price, YTM, Duration, and DV01.
4. Enforce runtime financial invariants and output glass-box attribution (`attr_staleness_share_pct`).

**Key Trade-Off**: Modeling in credit-spread space rather than raw Clean Price guarantees accounting identities and duration-proportional price intervals at the cost of a millisecond vectorized DCF projection pass.

## 3. User Interface Design wherever applicable
The engine exposes a deterministic CLI (`python -m src.main`) supporting end-to-end training/benchmarking (`--n-samples`, `--save-model`) and production batch scoring (`--load-model`, `--predict-csv`). Outputs include machine-readable `evaluation_report.json`, executive `evaluation_summary.md`, `scored_predictions.csv` with per-bond attribution, and a 3-panel `calibration_diagnostics.png` figure.

## 4. System Architecture & Technical Approach
- **Pricing Kernel (`pricing_math.py`)**: Vectorized NumPy DCF arrays with safeguarded Newton-Raphson YTM inversion and analytical Macaulay/Modified Duration and DV01.
- **Feature Pipeline (`features.py`)**: Leakage-free comparable curve table (`(rating, sector, tenor) -> (rating, tenor) -> (rating) -> global`), missingness flags, and stale-spread market blending.
- **Hybrid ML + Conformal Engine (`model.py`)**:
  - Point estimator: `CatBoostRegressor` (with `HistGradientBoostingRegressor` fallback) predicting residual spread $\Delta \hat{s} = s - s_{\text{comp}}$.
  - Heteroscedastic uncertainty: Two `HistGradientBoostingRegressor(loss="squared_error")` semi-deviation models predicting $E[\max(\pm r, 0) \mid x]$ over out-of-fold residuals, strictly constrained monotonically (`monotonic_cst`) in `days_since_last_trade` ($+1$), `rating_notch` ($+1$), and `liquidity_decay` ($-1$).
  - Calibration: Joint Mondrian `(liquidity_tier, instrument_type)` split conformal calibration plus a `Credit_Stress_Illiquidity` regime multiplier, preserving exact price–yield duality ($s \mapsto P_{\text{clean}}$ monotonicity) and zero interval crossing.

## 5. Invariants, Concurrency & Edge Conditions
`invariants.py` enforces 9 runtime checks on every batch: zero `NaN`/`Inf`, strict price positivity (enforced via vectorized bisection floor `>= 0.01`), `Dirty == Clean + Accrued`, undiscounted cash-flow upper bounds ($y \ge 0$), nested intervals ($95\% \supseteq 90\% \ni \text{point}$), non-negative sensitivities, and counterfactual monotonicity under staleness/downgrade shocks. `tests/` verifies 100% missing microstructure inputs, extreme `16%` rate + `B`-rating shocks, zero-coupon edge cases, and deterministic bit-identical reload parity.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on Python `3.11.15`, `CatBoost 1.2.10`, `scikit-learn 1.9.1`, `n=6,000` synthetic multi-regime universe (`60/20/20` split; Nelson-Siegel sovereign curves, `ACT/365` & `30/360`):

| Model / Baseline (OOS Test, `n=1,200`) | Clean Price MAE | Spread MAE (bps) | PICP 90% | PICP 95% | Crossing |
|---|---:|---:|---:|---:|---:|
| Stale Carry-Forward | 2.2561 | 52.62 | — | — | — |
| Matrix Curve Only | 5.6676 | 133.85 | — | — | — |
| Uncalibrated Quantile GBDT | 1.1367 | 28.36 | 0.8542 | 0.9067 | 37.67% |
| **Hybrid DCF + Conformal (Ours)** | **1.1600** | **28.72** | **0.9450** | **0.9750** | **0.00%** |

- **Subgroups**: Unlisted Debenture PICP `94.52% / 98.27%`; Deeply-Illiquid `95.29% / 98.59%`; Temporal Out-of-Time MAE `1.0484` (`92.33% / 96.25%`); Credit Stress Regime `87.92% / 93.50%`.
- **Throughput (`n=25,000`)**: `22,824.6 bonds/sec` (`1.095s` total); 1k-bond latency `p50=51.87 ms`, `p95=62.87 ms`, `p99=63.61 ms`.

## 7. Trade-Off Analysis & Scalability Limits
Using in-memory `pandas`/`NumPy` vectorized DCF favors sub-65ms 1k-bond latency over streaming memory footprint. At $10\times$ scale (`250k+` bonds/batch), Python-looped `compute_accrued_interest` and `pd.DataFrame` overhead become the primary bottleneck. Remediation: vectorize calendar day-count arithmetic in Cython/Numba or Polars/PyArrow batches and shard scoring across stateless worker processes.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Utilized**: Antigravity AI coding assistant (Gemini).
- **Detected Flaws & Technical Fixes**:
  1. *Quantile Monotonicity Violation*: AI initially configured `HistGradientBoostingRegressor(loss="quantile", monotonic_cst=...)` for uncertainty scaling. Counterfactual testing caught a non-monotonic drop (`64.78 -> 59.99` bps) when `rating_notch` worsened from `4` to `13`, because scikit-learn replaces Newton leaf bounds with empirical leaf quantiles post-split. Fixed by switching to `loss="squared_error"` semi-deviation estimation.
  2. *Stale Accrued Interest Under Stress Mutation*: AI initially trusted pre-existing `accrued_interest` columns in `features.py`, producing negative clean prices when adversarial zero-coupon tests mutated `frequency=0`. Fixed by recomputing accrued interest deterministically from contractual dates and adding a vectorized bisection positivity safeguard in `model.py`.
