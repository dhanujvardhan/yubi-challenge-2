# Illiquid Asset Valuation & Uncertainty Calibration

**VIT X Yubi Engineering Campus Challenge — Problem 2**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-16%2F16%20Passing-brightgreen.svg)](tests/)
[![Conformal Coverage](https://img.shields.io/badge/PICP%20(90%25%20%7C%2095%25)-94.5%25%20%7C%2097.5%25-teal.svg)](artifacts/evaluation_report.json)
[![Throughput](https://img.shields.io/badge/Throughput-22%2C824%20bonds%2Fsec-orange.svg)](artifacts/evaluation_report.json)

A deterministic, high-throughput inference engine for valuing **non-actively traded (illiquid) fixed-income instruments** (corporate bonds, structured debt, unlisted debentures), outputting DCF-consistent Clean Price, YTM, Credit Spread, risk sensitivities, and calibrated 90%/95% confidence intervals.

---

## One-Command Execution Routine

Builds/initializes and runs end-to-end training, conformal calibration, ablation benchmarking, invariant verification, and report generation in **~10–35 seconds** (well within the 3-minute cutoff):

```bash
# Option 1: Docker (strictly pinned, fully isolated)
docker build -t yubi-illiquid-valuation:latest . && docker run --rm -v "$(pwd)/artifacts:/app/artifacts" yubi-illiquid-valuation:latest

# Option 2: Makefile (local Python 3.11 environment)
make run
```

---

## Why Hybrid DCF + Conformal Prediction?

Pure ML models predicting Clean Price directly violate accounting identities (`Dirty != Clean + Accrued`), exceed undiscounted cash-flow bounds, and suffer from **quantile crossing** (`37.67%` crossing rate in our uncalibrated quantile baseline).

Our engine models **credit spread residuals** and projects every estimate and bound through **exact Discounted Cash Flow (DCF) mathematics**:

1. **Residual Spread Modeling**: Predicts `delta_spread` over hierarchical comparable liquid spread curves using `CatBoostRegressor` / `HistGradientBoostingRegressor`.
2. **Monotonic Heteroscedastic Uncertainty**: Estimates asymmetric downside/upside semi-deviations with strict monotonic constraints (`days_since_last_trade` $\uparrow$, `rating_notch` $\uparrow$, `liquidity_decay` $\downarrow$).
3. **Joint Mondrian & Regime-Adaptive Conformal Calibration**: Calibrates finite-sample nonconformity multipliers across `(liquidity_tier, instrument_type)` strata plus a `Credit_Stress_Illiquidity` regime multiplier—preserving exact price–yield duality and **0.00% interval crossing**.
4. **Glass-Box Attribution**: Decomposes every quote into risk-free yield, comparable curve spread, ML idiosyncratic adjustment, and % of 95% uncertainty driven by liquidity staleness.

---

## Architecture Pipeline

```mermaid
flowchart LR
    A["Raw Bond & Market Data<br/>(Missingness + Stale Quotes)"] --> B["Feature Pipeline<br/>(Comparable Curves + Liquidity Decay)"]
    B --> C["Point Spread Model<br/>(CatBoost / HistGB)"]
    B --> D["Monotonic Scale Models<br/>(Downside / Upside Semi-Dev)"]
    C --> E["Mondrian Conformal Calibrator<br/>(Liquidity x Instrument + Stress)"]
    D --> E
    E --> F["Deterministic DCF Projection<br/>(Clean/Dirty, YTM, Duration, DV01)"]
    F --> G["Runtime Invariant Guardrails<br/>(9 Non-Negotiable Checks)"]
```

---

## Verified Benchmark Results (`seed=42`, `n_test = 1,200`)

### Baseline & Ablation Comparison

| Model / Baseline | Clean Price MAE | Spread MAE (bps) | PICP 90% | PICP 95% | Interval Crossing Rate |
|---|---:|---:|---:|---:|---:|
| Stale Last-Trade Carry-Forward | 2.2561 | 52.623 | — | — | — |
| Matrix Pricing (Liquid Curve Only) | 5.6676 | 133.846 | — | — | — |
| Uncalibrated Quantile GBDT | 1.1367 | 28.363 | 0.8542 | 0.9067 | 37.67% |
| **Hybrid DCF + Mondrian Conformal (Ours)** | **1.1600** | **28.718** | **0.9450** | **0.9750** | **0.00%** |

- **79.5% lower Clean Price MAE** than comparable-curve matrix pricing (`5.6676 -> 1.1600`, $R^2 = 0.98127$).
- **48.6% lower Clean Price MAE** than stale last-trade carry-forward (`2.2561 -> 1.1600`).
- **Temporal Out-of-Time Walk-Forward**: Clean Price MAE `1.0484`, $R^2 = 0.9862$, `PICP_90 = 0.9233`, `PICP_95 = 0.9625`.
- **High-Throughput Inference (`n = 25,000`)**: `22,824.6 bonds/sec` | 1k-bond latency: `p50 = 51.87 ms`, `p95 = 62.87 ms`, `p99 = 63.61 ms`.

### Subgroup Calibration & Diagnostics

| Subgroup | Count | PICP 90% | PICP 95% | MPIW 90% (Price) | Clean Price MAE |
|---|---:|---:|---:|---:|---:|
| Liquid (`<= 14d`) | 337 | 0.9139 | 0.9496 | 2.3132 | 0.6499 |
| Semi-Liquid (`15–60d`) | 151 | 0.9669 | 0.9868 | 5.9831 | 0.7416 |
| Illiquid (`61–150d`) | 287 | 0.9582 | 0.9826 | 8.1939 | 1.0346 |
| Deeply-Illiquid (`> 150d`) | 425 | 0.9529 | 0.9859 | 12.0131 | 1.7978 |
| Corporate Bond | 568 | 0.9208 | 0.9577 | 2.9979 | 0.7941 |
| Structured Debt | 285 | 0.9930 | 1.0000 | 11.3167 | 0.9469 |
| Unlisted Debenture | 347 | 0.9452 | 0.9827 | 12.1388 | 1.9338 |

![Calibration Diagnostics](artifacts/calibration_diagnostics.png)

---

## Repository Structure

```text
yubi-challenge-2/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── requirements.txt          # Strictly pinned (==) dependency lockfile
├── src/
│   ├── __init__.py
│   ├── data_generator.py     # Multi-regime synthetic bond universe + missingness
│   ├── pricing_math.py       # Deterministic DCF, YTM, Duration, DV01, ACT/365 & 30/360
│   ├── features.py           # Comparable liquid curves & liquidity decay features
│   ├── model.py              # Hybrid ML + Monotonic Uncertainty + Mondrian Conformal
│   ├── invariants.py         # Runtime mathematical & financial invariant checks
│   └── main.py               # End-to-end CLI pipeline, ablations, & batch scoring
└── tests/
    ├── __init__.py
    ├── test_pricing_math.py  # DCF, day-count, YTM round-trip, duration monotonicity
    ├── test_invariants.py    # Non-negotiable invariants & adversarial stress tests
    └── test_calibration.py   # Global, illiquid, unlisted, & stress PICP verification
```

---

## Setup, Testing & Batch Scoring

```bash
# 1. Create Python 3.11 environment and install strictly pinned dependencies
make venv && make install

# 2. Run automated unit, invariant, adversarial, and calibration tests (16/16)
make test

# 3. Run full pipeline + 25k-bond benchmark
make run

# 4. Score an external CSV/Parquet file using a saved model
.venv/Scripts/python.exe -m src.main --load-model artifacts/valuation_engine.pkl --predict-csv path/to/bonds.csv --output-dir artifacts
```

See [SUBMISSION.md](SUBMISSION.md) for the formal technical write-up conforming to the challenge specification.
