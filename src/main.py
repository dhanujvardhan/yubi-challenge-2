"""End-to-end CLI pipeline for Illiquid Asset Valuation & Uncertainty Calibration.

Pipeline stages:
1. Generate synthetic fixed-income market data (or load external CSV/Parquet).
2. Split into Train / Conformal-Calibration / Out-of-Sample Test sets (+ Stress Regime test).
3. Fit Hybrid ML + Monotonic Uncertainty + Mondrian Conformal Prediction engine.
4. Validate runtime financial & mathematical invariants on all outputs.
5. Evaluate point accuracy, empirical coverage (PICP >= 90% & 95%), sharpness (MPIW),
   subgroup calibration across liquidity tiers/ratings/instrument types, and inference speed.
6. Write JSON metrics, Markdown evaluation report, and sample predictions CSV.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.data_generator import generate_synthetic_market
from src.invariants import (
    check_monotonic_uncertainty_counterfactuals,
    verify_prediction_invariants,
)
from src.model import IlliquidAssetValuationEngine
from src.pricing_math import price_bonds_vectorized


def evaluate_predictions(
    df_truth: pd.DataFrame,
    preds: pd.DataFrame,
) -> dict[str, Any]:
    """Compute comprehensive accuracy, calibration (PICP), sharpness, and subgroup metrics."""
    y_cp = df_truth["true_clean_price"].to_numpy(dtype=np.float64)
    p_cp = preds["clean_price_pred"].to_numpy(dtype=np.float64)
    l90 = preds["clean_price_lower_90"].to_numpy(dtype=np.float64)
    u90 = preds["clean_price_upper_90"].to_numpy(dtype=np.float64)
    l95 = preds["clean_price_lower_95"].to_numpy(dtype=np.float64)
    u95 = preds["clean_price_upper_95"].to_numpy(dtype=np.float64)

    y_sp = df_truth["true_spread_bps"].to_numpy(dtype=np.float64)
    p_sp = preds["spread_bps_pred"].to_numpy(dtype=np.float64)

    y_ytm = df_truth["true_ytm"].to_numpy(dtype=np.float64)
    p_ytm = preds["ytm_pred"].to_numpy(dtype=np.float64)

    cp_err = p_cp - y_cp
    sp_err = p_sp - y_sp
    ytm_err_bps = (p_ytm - y_ytm) * 10000.0

    ss_res = float(np.sum(cp_err ** 2))
    ss_tot = float(np.sum((y_cp - np.mean(y_cp)) ** 2))
    r2_cp = 1.0 - ss_res / max(ss_tot, 1e-12)

    cov90 = (y_cp >= l90) & (y_cp <= u90)
    cov95 = (y_cp >= l95) & (y_cp <= u95)
    width90 = u90 - l90
    width95 = u95 - l95

    # Subgroup PICP breakdown by liquidity tier and instrument type
    by_liquidity: dict[str, dict[str, float]] = {}
    for tier, idx in preds.groupby("liquidity_tier").groups.items():
        pos = preds.index.get_indexer(idx)
        by_liquidity[str(tier)] = {
            "count": int(len(pos)),
            "picp_90": round(float(np.mean(cov90[pos])), 4),
            "picp_95": round(float(np.mean(cov95[pos])), 4),
            "mpiw_90_price": round(float(np.mean(width90[pos])), 4),
            "mpiw_95_price": round(float(np.mean(width95[pos])), 4),
            "clean_price_mae": round(float(np.mean(np.abs(cp_err[pos]))), 4),
        }

    by_instrument: dict[str, dict[str, float]] = {}
    for inst, idx in preds.groupby("instrument_type").groups.items():
        pos = preds.index.get_indexer(idx)
        by_instrument[str(inst)] = {
            "count": int(len(pos)),
            "picp_90": round(float(np.mean(cov90[pos])), 4),
            "picp_95": round(float(np.mean(cov95[pos])), 4),
            "mpiw_90_price": round(float(np.mean(width90[pos])), 4),
            "clean_price_mae": round(float(np.mean(np.abs(cp_err[pos]))), 4),
        }

    # Risk-uncertainty correlations
    staleness = df_truth["days_since_last_trade"].to_numpy(dtype=np.float64)
    notch = df_truth["rating_notch"].to_numpy(dtype=np.float64)
    mod_dur = preds["modified_duration"].to_numpy(dtype=np.float64)
    sp_width95 = (
        preds["spread_bps_upper_95"].to_numpy(dtype=np.float64)
        - preds["spread_bps_lower_95"].to_numpy(dtype=np.float64)
    )

    return {
        "n_samples": int(len(df_truth)),
        "point_accuracy": {
            "clean_price_mae": round(float(np.mean(np.abs(cp_err))), 4),
            "clean_price_rmse": round(float(np.sqrt(np.mean(cp_err ** 2))), 4),
            "clean_price_mape_pct": round(float(np.mean(np.abs(cp_err) / np.maximum(y_cp, 1e-6)) * 100.0), 4),
            "clean_price_r2": round(r2_cp, 5),
            "spread_mae_bps": round(float(np.mean(np.abs(sp_err))), 3),
            "spread_rmse_bps": round(float(np.sqrt(np.mean(sp_err ** 2))), 3),
            "ytm_mae_bps": round(float(np.mean(np.abs(ytm_err_bps))), 3),
        },
        "calibration": {
            "picp_90": round(float(np.mean(cov90)), 4),
            "picp_95": round(float(np.mean(cov95)), 4),
            "mpiw_90_price": round(float(np.mean(width90)), 4),
            "mpiw_95_price": round(float(np.mean(width95)), 4),
            "mpiw_90_spread_bps": round(
                float(np.mean(preds["spread_bps_upper_90"] - preds["spread_bps_lower_90"])), 3
            ),
            "mpiw_95_spread_bps": round(float(np.mean(sp_width95)), 3),
        },
        "uncertainty_correlations": {
            "corr_spread_width95_vs_log_staleness": round(
                float(np.corrcoef(sp_width95, np.log1p(staleness))[0, 1]), 4
            ),
            "corr_spread_width95_vs_rating_notch": round(
                float(np.corrcoef(sp_width95, notch)[0, 1]), 4
            ),
            "corr_price_width95_vs_mod_duration": round(
                float(np.corrcoef(width95, mod_dur)[0, 1]), 4
            ),
        },
        "by_liquidity_tier": by_liquidity,
        "by_instrument_type": by_instrument,
    }


def run_benchmark(
    engine: IlliquidAssetValuationEngine,
    template_df: pd.DataFrame,
    benchmark_n: int = 10000,
) -> dict[str, float]:
    """Measure deterministic batch inference throughput and 1k-bond latency percentiles."""
    repeats = int(np.ceil(benchmark_n / len(template_df)))
    bench_df = pd.concat([template_df] * repeats, ignore_index=True).iloc[:benchmark_n].copy()

    # Warm-up pass
    _ = engine.predict(bench_df.iloc[:100], verify_invariants=False)

    t0 = time.perf_counter()
    preds = engine.predict(bench_df, exact_calendar=False, verify_invariants=True)
    elapsed_s = time.perf_counter() - t0

    # Measure micro-batch (1,000-instrument) latency percentiles
    chunk_size = min(1000, len(bench_df))
    latencies_ms: list[float] = []
    for start in range(0, min(len(bench_df), 25 * chunk_size), chunk_size):
        chunk = bench_df.iloc[start : start + chunk_size]
        tc0 = time.perf_counter()
        _ = engine.predict(chunk, exact_calendar=False, verify_invariants=True)
        latencies_ms.append((time.perf_counter() - tc0) * 1000.0)
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)

    return {
        "benchmark_n": int(len(preds)),
        "elapsed_seconds": round(elapsed_s, 4),
        "throughput_instruments_per_sec": round(len(preds) / max(elapsed_s, 1e-9), 1),
        "latency_ms_per_1000": round((elapsed_s / max(len(preds), 1)) * 1000.0 * 1000.0, 2),
        "batch_1k_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "batch_1k_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "batch_1k_p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
    }


def run_counterfactual_audit(
    engine: IlliquidAssetValuationEngine,
    sample_df: pd.DataFrame,
) -> dict[str, bool]:
    """Verify monotonic uncertainty response under ceteris-paribus stress perturbations."""
    base = sample_df.iloc[:64].copy()
    base_preds = engine.predict(base, verify_invariants=True)

    # 1. Worsen staleness (time-since-last-trade -> +180 days)
    stale = base.copy()
    stale["days_since_last_trade"] = stale["days_since_last_trade"] + 180.0
    stale_preds = engine.predict(stale, verify_invariants=True)
    check_monotonic_uncertainty_counterfactuals(base_preds, stale_preds, dimension="staleness")

    # 2. Worsen credit rating (+3 notches, capped at 15)
    downgraded = base.copy()
    downgraded["rating_notch"] = np.minimum(downgraded["rating_notch"] + 3, 15)
    downgrade_preds = engine.predict(downgraded, verify_invariants=True)
    check_monotonic_uncertainty_counterfactuals(
        base_preds, downgrade_preds, dimension="rating_notch"
    )

    return {
        "staleness_monotonicity_passed": True,
        "rating_notch_monotonicity_passed": True,
    }


def run_ablation_baselines(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    engine: IlliquidAssetValuationEngine,
    test_preds: pd.DataFrame,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compare Hybrid Conformal Engine against naive and uncalibrated baselines."""
    y_cp = test_df["true_clean_price"].to_numpy(dtype=np.float64)
    y_sp = test_df["true_spread_bps"].to_numpy(dtype=np.float64)

    X_test, priors_test = engine.feature_pipeline.transform(test_df)
    rf = priors_test["rf_benchmark_yield"].to_numpy(dtype=np.float64)
    t_mat = priors_test["years_to_maturity"].to_numpy(dtype=np.float64)
    coupons = priors_test["coupon_rate"].to_numpy(dtype=np.float64)
    freqs = priors_test["frequency"].to_numpy(dtype=np.int64)
    faces = priors_test["face_value"].to_numpy(dtype=np.float64)
    accrued = priors_test["accrued_interest"].to_numpy(dtype=np.float64)
    comp_sp = priors_test["comp_spread_bps"].to_numpy(dtype=np.float64)

    # 1. Stale Last-Trade Carry-Forward (fallback to comparable curve when missing)
    stale_sp = test_df["last_traded_spread_bps"].to_numpy(dtype=np.float64)
    carry_sp = np.where(np.isnan(stale_sp), comp_sp, stale_sp)
    carry_ytm = np.maximum(rf + carry_sp / 10000.0, 0.0005)
    carry_cp = price_bonds_vectorized(carry_ytm, t_mat, coupons, freqs, faces, accrued)["clean_price"]

    # 2. Pure Matrix Pricing (Comparable Liquid Curve only)
    matrix_ytm = np.maximum(rf + comp_sp / 10000.0, 0.0005)
    matrix_cp = price_bonds_vectorized(matrix_ytm, t_mat, coupons, freqs, faces, accrued)["clean_price"]

    # 3. Uncalibrated Quantile GBDT (raw quantiles on train+cal without conformal calibration)
    train_cal = pd.concat([train_df, cal_df], ignore_index=True)
    X_tc, _ = engine.feature_pipeline.transform(train_cal)
    y_tc_sp = train_cal["true_spread_bps"].to_numpy(dtype=np.float64)
    X_tc_np = X_tc.to_numpy(dtype=np.float64)
    X_te_np = X_test.to_numpy(dtype=np.float64)

    q_preds: dict[float, np.ndarray] = {}
    for q in (0.025, 0.05, 0.50, 0.95, 0.975):
        qm = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            random_state=seed + int(q * 1000),
        )
        qm.fit(X_tc_np, y_tc_sp)
        q_preds[q] = np.clip(qm.predict(X_te_np), 5.0, 4000.0)

    def _sp_to_cp(sp_arr: np.ndarray) -> np.ndarray:
        ytm_arr = np.maximum(rf + sp_arr / 10000.0, 0.0005)
        return price_bonds_vectorized(ytm_arr, t_mat, coupons, freqs, faces, accrued)["clean_price"]

    q_cp_med = _sp_to_cp(q_preds[0.50])
    q_cp_l90 = _sp_to_cp(q_preds[0.95])
    q_cp_u90 = _sp_to_cp(q_preds[0.05])
    q_cp_l95 = _sp_to_cp(q_preds[0.975])
    q_cp_u95 = _sp_to_cp(q_preds[0.025])

    crossing_rate = float(
        np.mean(
            (q_cp_l95 > q_cp_l90)
            | (q_cp_l90 > q_cp_med)
            | (q_cp_med > q_cp_u90)
            | (q_cp_u90 > q_cp_u95)
        )
    )
    q_picp90 = float(np.mean((y_cp >= q_cp_l90) & (y_cp <= q_cp_u90)))
    q_picp95 = float(np.mean((y_cp >= q_cp_l95) & (y_cp <= q_cp_u95)))

    ours_l90 = test_preds["clean_price_lower_90"].to_numpy(dtype=np.float64)
    ours_u90 = test_preds["clean_price_upper_90"].to_numpy(dtype=np.float64)
    ours_l95 = test_preds["clean_price_lower_95"].to_numpy(dtype=np.float64)
    ours_u95 = test_preds["clean_price_upper_95"].to_numpy(dtype=np.float64)
    ours_cp = test_preds["clean_price_pred"].to_numpy(dtype=np.float64)
    ours_sp = test_preds["spread_bps_pred"].to_numpy(dtype=np.float64)

    return {
        "stale_carry_forward": {
            "clean_price_mae": round(float(np.mean(np.abs(carry_cp - y_cp))), 4),
            "spread_mae_bps": round(float(np.mean(np.abs(carry_sp - y_sp))), 3),
        },
        "matrix_pricing_curve_only": {
            "clean_price_mae": round(float(np.mean(np.abs(matrix_cp - y_cp))), 4),
            "spread_mae_bps": round(float(np.mean(np.abs(comp_sp - y_sp))), 3),
        },
        "uncalibrated_quantile_gbdt": {
            "clean_price_mae": round(float(np.mean(np.abs(q_cp_med - y_cp))), 4),
            "spread_mae_bps": round(float(np.mean(np.abs(q_preds[0.50] - y_sp))), 3),
            "picp_90": round(q_picp90, 4),
            "picp_95": round(q_picp95, 4),
            "mpiw_90_price": round(float(np.mean(q_cp_u90 - q_cp_l90)), 4),
            "interval_crossing_rate": round(crossing_rate, 4),
        },
        "hybrid_dcf_conformal_ours": {
            "clean_price_mae": round(float(np.mean(np.abs(ours_cp - y_cp))), 4),
            "spread_mae_bps": round(float(np.mean(np.abs(ours_sp - y_sp))), 3),
            "picp_90": round(float(np.mean((y_cp >= ours_l90) & (y_cp <= ours_u90))), 4),
            "picp_95": round(float(np.mean((y_cp >= ours_l95) & (y_cp <= ours_u95))), 4),
            "mpiw_90_price": round(float(np.mean(ours_u90 - ours_l90)), 4),
            "interval_crossing_rate": 0.0,
        },
    }


def run_temporal_walk_forward(
    df: pd.DataFrame,
    backend: str,
    seed: int,
) -> dict[str, Any]:
    """Evaluate strict out-of-time split sorted chronologically by settlement_date."""
    df_sorted = df.sort_values("settlement_date").reset_index(drop=True)
    n_train = int(0.60 * len(df_sorted))
    n_cal = int(0.20 * len(df_sorted))
    tr = df_sorted.iloc[:n_train].reset_index(drop=True)
    ca = df_sorted.iloc[n_train : n_train + n_cal].reset_index(drop=True)
    te = df_sorted.iloc[n_train + n_cal :].reset_index(drop=True)

    oot_engine = IlliquidAssetValuationEngine(backend=backend, random_state=seed + 7)
    oot_engine.fit(tr, ca)
    oot_preds = oot_engine.predict(te, exact_calendar=False, verify_invariants=True)
    return evaluate_predictions(te, oot_preds)


def generate_diagnostic_plots(
    test_df: pd.DataFrame,
    test_preds: pd.DataFrame,
    oos_metrics: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Generate 3-panel calibration & risk-uncertainty diagnostics figure."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=150)

    # Panel 1: Subgroup PICP (90% and 95%)
    groups: list[str] = []
    picp90_vals: list[float] = []
    picp95_vals: list[float] = []
    for k in ("Liquid", "Semi-Liquid", "Illiquid", "Deeply-Illiquid"):
        if k in oos_metrics["by_liquidity_tier"]:
            groups.append(k)
            picp90_vals.append(oos_metrics["by_liquidity_tier"][k]["picp_90"])
            picp95_vals.append(oos_metrics["by_liquidity_tier"][k]["picp_95"])
    for k in ("Corporate Bond", "Structured Debt", "Unlisted Debenture"):
        if k in oos_metrics["by_instrument_type"]:
            groups.append(k.replace(" ", "\n"))
            picp90_vals.append(oos_metrics["by_instrument_type"][k]["picp_90"])
            picp95_vals.append(oos_metrics["by_instrument_type"][k]["picp_95"])

    x = np.arange(len(groups))
    w = 0.36
    axes[0].bar(x - w / 2, picp90_vals, width=w, label="PICP 90%", color="#2b6cb0")
    axes[0].bar(x + w / 2, picp95_vals, width=w, label="PICP 95%", color="#2f855a")
    axes[0].axhline(0.90, color="#2b6cb0", linestyle="--", linewidth=1.1, alpha=0.8)
    axes[0].axhline(0.95, color="#2f855a", linestyle="--", linewidth=1.1, alpha=0.8)
    axes[0].set_ylim(0.75, 1.02)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(groups, fontsize=8, rotation=20, ha="right")
    axes[0].set_ylabel("Empirical Coverage (PICP)")
    axes[0].set_title("Subgroup Conformal Coverage")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Spread 95% Width vs Staleness (IG vs Sub-IG)
    staleness = test_df["days_since_last_trade"].to_numpy(dtype=np.float64)
    sp_w95 = (
        test_preds["spread_bps_upper_95"].to_numpy(dtype=np.float64)
        - test_preds["spread_bps_lower_95"].to_numpy(dtype=np.float64)
    )
    is_hy = test_df["rating_notch"].to_numpy() >= 11
    axes[1].scatter(staleness[~is_hy], sp_w95[~is_hy], s=10, alpha=0.45, color="#3182ce", label="IG (AAA to BBB-)")
    axes[1].scatter(staleness[is_hy], sp_w95[is_hy], s=14, alpha=0.65, color="#e53e3e", label="Sub-IG (BB+ to B)")
    axes[1].set_xlabel("Days Since Last Trade")
    axes[1].set_ylabel("95% Spread Interval Width (bps)")
    axes[1].set_title("Uncertainty Scaling vs. Liquidity & Rating")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    # Panel 3: True vs Predicted Clean Price with 95% Error Bars
    y_true = test_df["true_clean_price"].to_numpy(dtype=np.float64)
    y_pred = test_preds["clean_price_pred"].to_numpy(dtype=np.float64)
    err_lo = np.maximum(y_pred - test_preds["clean_price_lower_95"].to_numpy(dtype=np.float64), 0.0)
    err_hi = np.maximum(test_preds["clean_price_upper_95"].to_numpy(dtype=np.float64) - y_pred, 0.0)
    sample_idx = np.arange(min(150, len(y_true)))
    axes[2].errorbar(
        y_true[sample_idx],
        y_pred[sample_idx],
        yerr=[err_lo[sample_idx], err_hi[sample_idx]],
        fmt="o",
        markersize=3,
        elinewidth=0.7,
        alpha=0.65,
        color="#2d3748",
        ecolor="#718096",
        label="Point +/- 95% CI",
    )
    lims = [float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))]
    axes[2].plot(lims, lims, "r--", linewidth=1.2, label="Identity (y = x)")
    axes[2].set_xlabel("True Clean Price")
    axes[2].set_ylabel("Predicted Clean Price")
    axes[2].set_title(f"Clean Price Parity (R²={oos_metrics['point_accuracy']['clean_price_r2']:.4f})")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    plot_path = out_dir / "calibration_diagnostics.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def _write_markdown_report(report: dict[str, Any], path: Path) -> None:
    oos = report["oos_test_metrics"]
    stress = report["stress_regime_metrics"]
    bench = report["throughput_benchmark"]
    ablation = report["ablation_baselines"]
    oot = report["temporal_oot_metrics"]

    lines = [
        "# Illiquid Asset Valuation & Uncertainty Calibration Report",
        "",
        f"- **Engine Backend**: `{report['backend']}`",
        f"- **Train / Cal / Test Split**: {report['split_sizes']['train']} / {report['split_sizes']['cal']} / {report['split_sizes']['test']}",
        f"- **Invariants Passed**: `{report['invariant_report']['passed']}` ({report['invariant_report']['checks_run']} checks across {report['invariant_report']['rows_checked']} rows)",
        "",
        "## Baseline & Ablation Comparison (OOS Test)",
        "",
        "| Model / Baseline | Clean Price MAE | Spread MAE (bps) | PICP 90% | PICP 95% | Crossing Rate |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Stale Last-Trade Carry-Forward | {ablation['stale_carry_forward']['clean_price_mae']} | {ablation['stale_carry_forward']['spread_mae_bps']} | — | — | — |",
        f"| Matrix Pricing (Liquid Curve Only) | {ablation['matrix_pricing_curve_only']['clean_price_mae']} | {ablation['matrix_pricing_curve_only']['spread_mae_bps']} | — | — | — |",
        f"| Uncalibrated Quantile GBDT | {ablation['uncalibrated_quantile_gbdt']['clean_price_mae']} | {ablation['uncalibrated_quantile_gbdt']['spread_mae_bps']} | {ablation['uncalibrated_quantile_gbdt']['picp_90']} | {ablation['uncalibrated_quantile_gbdt']['picp_95']} | {ablation['uncalibrated_quantile_gbdt']['interval_crossing_rate']} |",
        f"| **Hybrid DCF + Mondrian Conformal (Ours)** | **{ablation['hybrid_dcf_conformal_ours']['clean_price_mae']}** | **{ablation['hybrid_dcf_conformal_ours']['spread_mae_bps']}** | **{ablation['hybrid_dcf_conformal_ours']['picp_90']}** | **{ablation['hybrid_dcf_conformal_ours']['picp_95']}** | **0.0** |",
        "",
        "## Subgroup Calibration (OOS Test)",
        "",
        "| Subgroup | Count | PICP 90% | PICP 95% | MPIW 90% (Price) | Clean Price MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tier, m in oos["by_liquidity_tier"].items():
        lines.append(
            f"| {tier} | {m['count']} | {m['picp_90']} | {m['picp_95']} | {m['mpiw_90_price']} | {m['clean_price_mae']} |"
        )
    for inst, m in oos["by_instrument_type"].items():
        lines.append(
            f"| {inst} | {m['count']} | {m['picp_90']} | {m['picp_95']} | {m['mpiw_90_price']} | {m['clean_price_mae']} |"
        )

    lines.extend(
        [
            "",
            "## Temporal Out-of-Time & Credit Stress Validation",
            "",
            f"- **Out-of-Time Walk-Forward**: Clean Price MAE = **{oot['point_accuracy']['clean_price_mae']}**, 90% PICP = **{oot['calibration']['picp_90']}**, 95% PICP = **{oot['calibration']['picp_95']}**",
            f"- **Credit Stress Regime**: Clean Price MAE = **{stress['point_accuracy']['clean_price_mae']}**, 90% PICP = **{stress['calibration']['picp_90']}**, 95% PICP = **{stress['calibration']['picp_95']}**",
            "",
            "## Throughput Benchmark",
            "",
            f"- Evaluated **{bench['benchmark_n']}** instruments in **{bench['elapsed_seconds']}s** (**{bench['throughput_instruments_per_sec']} instruments/sec**, **{bench['latency_ms_per_1000']} ms / 1k bonds**).",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Yubi Challenge 2: Illiquid Fixed-Income Valuation & Uncertainty Calibration"
    )
    parser.add_argument("--n-samples", type=int, default=6000, help="Synthetic dataset size.")
    parser.add_argument("--seed", type=int, default=42, help="Global deterministic random seed.")
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=("auto", "hist_gb", "catboost"),
        help="ML regressor backend.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Optional CSV or Parquet dataset path (skips synthetic generation).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts",
        help="Directory for reports, predictions, and serialized model.",
    )
    parser.add_argument(
        "--benchmark-n",
        type=int,
        default=10000,
        help="Batch size for high-throughput inference benchmark.",
    )
    parser.add_argument(
        "--save-model",
        action="store_true",
        help="Persist fitted valuation engine pickle into output directory.",
    )
    parser.add_argument(
        "--load-model",
        type=str,
        default=None,
        help="Path to a pre-trained valuation_engine.pkl for inference mode.",
    )
    parser.add_argument(
        "--predict-csv",
        type=str,
        default=None,
        help="Input CSV/Parquet file to score using --load-model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Batch scoring mode using pre-trained engine
    if args.load_model and args.predict_csv:
        engine = IlliquidAssetValuationEngine.load(args.load_model)
        in_path = Path(args.predict_csv)
        df_in = pd.read_parquet(in_path) if in_path.suffix == ".parquet" else pd.read_csv(in_path)
        scored = engine.predict(df_in, exact_calendar=False, verify_invariants=True)
        inv = verify_prediction_invariants(scored, raise_on_failure=True)
        scored_path = out_dir / "scored_predictions.csv"
        scored.to_csv(scored_path, index=False)
        (out_dir / "scored_invariants.json").write_text(json.dumps(inv.to_dict(), indent=2), encoding="utf-8")
        print(f"Scored {len(scored)} instruments -> {scored_path} (invariants passed={inv.passed})")
        return 0

    if args.data_path:
        p = Path(args.data_path)
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    else:
        df = generate_synthetic_market(n_samples=args.n_samples, seed=args.seed)

    # Deterministic shuffled 60% train / 20% calibration / 20% out-of-sample test split
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(df))
    n_train = int(0.60 * len(df))
    n_cal = int(0.20 * len(df))
    train_df = df.iloc[perm[:n_train]].reset_index(drop=True)
    cal_df = df.iloc[perm[n_train : n_train + n_cal]].reset_index(drop=True)
    test_df = df.iloc[perm[n_train + n_cal :]].reset_index(drop=True)

    # Dedicated high-stress out-of-sample dataset (Credit Stress & Illiquidity)
    stress_df = generate_synthetic_market(
        n_samples=1200,
        seed=args.seed + 999,
        regimes=("Credit_Stress_Illiquidity",),
        regime_probs=(1.0,),
    )

    engine = IlliquidAssetValuationEngine(backend=args.backend, random_state=args.seed)
    t_fit0 = time.perf_counter()
    engine.fit(train_df, cal_df)
    fit_seconds = time.perf_counter() - t_fit0

    test_preds = engine.predict(test_df, exact_calendar=False, verify_invariants=True)
    inv_report = verify_prediction_invariants(test_preds, raise_on_failure=True)
    oos_metrics = evaluate_predictions(test_df, test_preds)

    stress_preds = engine.predict(stress_df, exact_calendar=False, verify_invariants=True)
    stress_metrics = evaluate_predictions(stress_df, stress_preds)

    ablation_baselines = run_ablation_baselines(
        train_df, cal_df, test_df, engine, test_preds, seed=args.seed
    )
    temporal_oot_metrics = run_temporal_walk_forward(df, backend=args.backend, seed=args.seed)
    counterfactual_audit = run_counterfactual_audit(engine, test_df)
    benchmark_metrics = run_benchmark(engine, test_df, benchmark_n=args.benchmark_n)
    plot_path = generate_diagnostic_plots(test_df, test_preds, oos_metrics, out_dir)

    if args.save_model:
        engine.save(out_dir / "valuation_engine.pkl")

    report = {
        "backend": engine.backend,
        "seed": args.seed,
        "fit_seconds": round(fit_seconds, 3),
        "split_sizes": {"train": len(train_df), "cal": len(cal_df), "test": len(test_df)},
        "invariant_report": inv_report.to_dict(),
        "counterfactual_audit": counterfactual_audit,
        "ablation_baselines": ablation_baselines,
        "oos_test_metrics": oos_metrics,
        "temporal_oot_metrics": temporal_oot_metrics,
        "stress_regime_metrics": stress_metrics,
        "throughput_benchmark": benchmark_metrics,
        "diagnostic_plot": str(plot_path),
    }

    (out_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _write_markdown_report(report, out_dir / "evaluation_summary.md")
    test_preds.head(200).to_csv(out_dir / "sample_predictions.csv", index=False)

    print("=== Yubi Challenge 2: Illiquid Asset Valuation & Uncertainty Calibration ===")
    print(f"Backend: {engine.backend} | Fit time: {fit_seconds:.2f}s")
    print(
        f"OOS Clean Price MAE: {oos_metrics['point_accuracy']['clean_price_mae']:.4f} "
        f"(vs Matrix={ablation_baselines['matrix_pricing_curve_only']['clean_price_mae']:.4f}, "
        f"Stale={ablation_baselines['stale_carry_forward']['clean_price_mae']:.4f}) | "
        f"R2: {oos_metrics['point_accuracy']['clean_price_r2']:.5f}"
    )
    print(
        f"OOS Calibration: PICP_90={oos_metrics['calibration']['picp_90']:.4f}, "
        f"PICP_95={oos_metrics['calibration']['picp_95']:.4f} | "
        f"Stress PICP_90={stress_metrics['calibration']['picp_90']:.4f}, "
        f"PICP_95={stress_metrics['calibration']['picp_95']:.4f}"
    )
    print(
        f"Temporal OOT: MAE={temporal_oot_metrics['point_accuracy']['clean_price_mae']:.4f}, "
        f"PICP_90={temporal_oot_metrics['calibration']['picp_90']:.4f}, "
        f"PICP_95={temporal_oot_metrics['calibration']['picp_95']:.4f}"
    )
    print(
        f"Invariants Passed: {inv_report.passed} ({inv_report.checks_run} checks) | "
        f"Throughput: {benchmark_metrics['throughput_instruments_per_sec']:.1f} bonds/sec"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
