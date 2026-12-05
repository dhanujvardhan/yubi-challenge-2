# Illiquid Asset Valuation & Uncertainty Calibration

**VIT X Yubi Engineering Campus Challenge — Problem 2**

A deterministic, high-throughput fixed-income inference engine for valuing non-actively traded (illiquid) corporate bonds, structured debt, and unlisted debentures, complete with calibrated 90% and 95% confidence bounds and runtime mathematical/financial invariant verification.

---

## Core Architecture

1. **Deterministic Bond Mathematics ([`src/pricing_math.py`](src/pricing_math.py))**
   - Exact calendar-aware day-count conventions: `ACT/365` and `30/360` (US Bond Basis).
   - Backward-stepped coupon schedule generation, accrued interest, DCF Dirty & Clean Price, safeguarded Newton-Raphson YTM solver, Macaulay Duration, Modified Duration, DV01, and Convexity.
   - Vectorized batch pricing (`price_bonds_vectorized`) capable of valuing tens of thousands of instruments per second.

2. **Market Data Simulator ([`src/data_generator.py`](src/data_generator.py))**
   - Generates multi-regime fixed-income universes (`Normal`, `Tightening_Rate_Shock`, `Credit_Stress_Illiquidity`) with Nelson-Siegel sovereign yield curves.
   - Models Corporate Bonds, Structured Debt, and Unlisted Debentures across 15 credit rating notches (`AAA` to `B`), 8 sectors, and multiple seniorities.
   - Simulates realistic stale-trade drift and structured missingness in last-traded spreads, bid-ask spreads, and dealer quote dispersion.

3. **Leakage-Free Feature Pipeline ([`src/features.py`](src/features.py))**
   - Hierarchical comparable liquid spread curves (`(rating, sector, tenor)` -> `(rating, tenor)` -> `(rating)` -> global median) fitted strictly on training liquid comparables.
   - Exponential liquidity decay (`15d`, `30d`, `90d`), market-adjusted stale trade blending, missingness indicator flags, and analytical bond-math priors.

4. **Hybrid ML + Split Conformal Prediction ([`src/model.py`](src/model.py))**
   - **Point Valuation**: Gradient-boosted residual credit spread model (`CatBoostRegressor` / `HistGradientBoostingRegressor`) over comparable liquid curves, mapped deterministically through DCF bond math into Clean Price, Dirty Price, YTM, and risk sensitivities.
   - **Monotonic Heteroscedastic Uncertainty**: Out-of-fold asymmetric downside/upside spread scale regressors constrained monotonically with respect to liquidity staleness and credit rating notch.
   - **Mondrian Liquidity-Stratified Conformal Calibration**: Finite-sample conformal multipliers calibrated per liquidity tier (`Liquid`, `Semi-Liquid`, `Illiquid`, `Deeply-Illiquid`) for 90% and 95% confidence bounds, preserving interval nesting and exact price-yield duality.

5. **Runtime Financial Invariants ([`src/invariants.py`](src/invariants.py))**
   - Enforces zero `NaN`/`Inf`, strict price positivity, `Dirty = Clean + Accrued`, no-arbitrage undiscounted cash flow upper bounds, nested `95% >= 90% >= point` intervals, non-negative sensitivities, and counterfactual monotonicity.

---

## Repository Structure

```text
yubi-challenge-2/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── pricing_math.py
│   ├── features.py
│   ├── model.py
│   ├── invariants.py
│   └── main.py
└── tests/
    ├── __init__.py
    ├── test_pricing_math.py
    ├── test_invariants.py
    └── test_calibration.py
```

---

## Quickstart

### 1. Local Setup & Verification
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m pytest -v tests/
```

### 2. End-to-End Pipeline & Benchmark
```bash
.venv/Scripts/python.exe -m src.main --n-samples 6000 --seed 42 --output-dir artifacts --save-model
```

Outputs generated under `artifacts/`:
- `evaluation_report.json` — full point accuracy, ablation baselines, temporal OOT & stress-regime metrics, PICP/MPIW calibration, invariant checks, and throughput benchmark
- `evaluation_summary.md` — formatted executive evaluation report
- `calibration_diagnostics.png` — 3-panel subgroup PICP, liquidity/rating uncertainty scaling, and clean price parity figure
- `sample_predictions.csv` — instrument-level point valuations, 90%/95% intervals, sensitivities, and glass-box attribution
- `valuation_engine.pkl` — serialized deterministic inference engine (when `--save-model` is passed)

### 3. Batch Scoring Mode
```bash
.venv/Scripts/python.exe -m src.main --load-model artifacts/valuation_engine.pkl --predict-csv path/to/bonds.csv --output-dir artifacts
```

### 4. Docker
```bash
docker build -t yubi-illiquid-valuation:latest .
docker run --rm -v "$(pwd)/artifacts:/app/artifacts" yubi-illiquid-valuation:latest
```
