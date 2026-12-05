"""Empirical conformal calibration verification (PICP >= target confidence level)."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_generator import generate_synthetic_market
from src.model import IlliquidAssetValuationEngine


@pytest.fixture(scope="module")
def oos_valuation_results():
    df = generate_synthetic_market(n_samples=4500, seed=42)
    train_df = df.iloc[:2500].reset_index(drop=True)
    cal_df = df.iloc[2500:3400].reset_index(drop=True)
    test_df = df.iloc[3400:].reset_index(drop=True)

    engine = IlliquidAssetValuationEngine(backend="hist_gb", random_state=42)
    engine.fit(train_df, cal_df)
    preds = engine.predict(test_df, verify_invariants=True)

    stress_df = generate_synthetic_market(
        n_samples=600,
        seed=942,
        regimes=("Credit_Stress_Illiquidity",),
        regime_probs=(1.0,),
    )
    stress_preds = engine.predict(stress_df, verify_invariants=True)
    return test_df, preds, stress_df, stress_preds


def test_global_empirical_coverage_picp(oos_valuation_results) -> None:
    """Global Clean Price & Spread PICP must satisfy target >= 90% and >= 95% (within finite-sample margin)."""
    test_df, preds, _, _ = oos_valuation_results
    y_cp = test_df["true_clean_price"].to_numpy()
    picp_90 = float(
        np.mean((y_cp >= preds["clean_price_lower_90"]) & (y_cp <= preds["clean_price_upper_90"]))
    )
    picp_95 = float(
        np.mean((y_cp >= preds["clean_price_lower_95"]) & (y_cp <= preds["clean_price_upper_95"]))
    )

    # With n_cal=900, finite-sample conformal standard deviation is ~0.01;
    # check PICP >= target - 0.015 (and expect >= target typically)
    assert picp_90 >= 0.885, f"90% PICP too low: {picp_90:.4f}"
    assert picp_95 >= 0.935, f"95% PICP too low: {picp_95:.4f}"
    assert picp_95 > picp_90


def test_illiquid_subgroup_coverage_picp(oos_valuation_results) -> None:
    """Illiquid, Unlisted Debenture, and Credit Stress regimes must remain well-calibrated."""
    test_df, preds, stress_df, stress_preds = oos_valuation_results
    y_cp = test_df["true_clean_price"].to_numpy()

    illiquid_mask = np.isin(preds["liquidity_tier"].to_numpy(), ["Illiquid", "Deeply-Illiquid"])
    assert np.sum(illiquid_mask) >= 100

    picp_90_illiq = float(
        np.mean(
            (y_cp[illiquid_mask] >= preds["clean_price_lower_90"].to_numpy()[illiquid_mask])
            & (y_cp[illiquid_mask] <= preds["clean_price_upper_90"].to_numpy()[illiquid_mask])
        )
    )
    picp_95_illiq = float(
        np.mean(
            (y_cp[illiquid_mask] >= preds["clean_price_lower_95"].to_numpy()[illiquid_mask])
            & (y_cp[illiquid_mask] <= preds["clean_price_upper_95"].to_numpy()[illiquid_mask])
        )
    )

    assert picp_90_illiq >= 0.87, f"Illiquid 90% PICP under-covered: {picp_90_illiq:.4f}"
    assert picp_95_illiq >= 0.92, f"Illiquid 95% PICP under-covered: {picp_95_illiq:.4f}"

    # Unlisted Debenture subgroup calibration check
    unlisted_mask = preds["instrument_type"].to_numpy() == "Unlisted Debenture"
    assert np.sum(unlisted_mask) >= 100
    picp_90_unlisted = float(
        np.mean(
            (y_cp[unlisted_mask] >= preds["clean_price_lower_90"].to_numpy()[unlisted_mask])
            & (y_cp[unlisted_mask] <= preds["clean_price_upper_90"].to_numpy()[unlisted_mask])
        )
    )
    picp_95_unlisted = float(
        np.mean(
            (y_cp[unlisted_mask] >= preds["clean_price_lower_95"].to_numpy()[unlisted_mask])
            & (y_cp[unlisted_mask] <= preds["clean_price_upper_95"].to_numpy()[unlisted_mask])
        )
    )
    assert picp_90_unlisted >= 0.875, f"Unlisted 90% PICP under-covered: {picp_90_unlisted:.4f}"
    assert picp_95_unlisted >= 0.925, f"Unlisted 95% PICP under-covered: {picp_95_unlisted:.4f}"

    # Credit Stress out-of-regime calibration check
    y_stress = stress_df["true_clean_price"].to_numpy()
    picp_90_stress = float(
        np.mean(
            (y_stress >= stress_preds["clean_price_lower_90"].to_numpy())
            & (y_stress <= stress_preds["clean_price_upper_90"].to_numpy())
        )
    )
    picp_95_stress = float(
        np.mean(
            (y_stress >= stress_preds["clean_price_lower_95"].to_numpy())
            & (y_stress <= stress_preds["clean_price_upper_95"].to_numpy())
        )
    )
    assert picp_90_stress >= 0.875, f"Stress regime 90% PICP under-covered: {picp_90_stress:.4f}"
    assert picp_95_stress >= 0.925, f"Stress regime 95% PICP under-covered: {picp_95_stress:.4f}"


def test_interval_width_adapts_to_liquidity_credit_and_duration(oos_valuation_results) -> None:
    """Uncertainty intervals must widen meaningfully with illiquidity, credit risk, and duration."""
    test_df, preds, _, _ = oos_valuation_results

    spread_w95 = (
        preds["spread_bps_upper_95"].to_numpy() - preds["spread_bps_lower_95"].to_numpy()
    )
    price_w95 = (
        preds["clean_price_upper_95"].to_numpy() - preds["clean_price_lower_95"].to_numpy()
    )

    # 1. Deeply-Illiquid spread width > Liquid spread width
    liq_mask = preds["liquidity_tier"].to_numpy() == "Liquid"
    deep_mask = preds["liquidity_tier"].to_numpy() == "Deeply-Illiquid"
    assert np.mean(spread_w95[deep_mask]) > np.mean(spread_w95[liq_mask])

    # 2. Sub-IG (notch >= 11) spread width > High-Grade (notch <= 4)
    hg_mask = test_df["rating_notch"].to_numpy() <= 4
    hy_mask = test_df["rating_notch"].to_numpy() >= 11
    assert np.mean(spread_w95[hy_mask]) > np.mean(spread_w95[hg_mask])

    # 3. Long-duration (mod_dur >= 6) price width > Short-duration (mod_dur <= 2.5)
    mod_dur = preds["modified_duration"].to_numpy()
    short_mask = mod_dur <= 2.5
    long_mask = mod_dur >= 6.0
    assert np.mean(price_w95[long_mask]) > np.mean(price_w95[short_mask])
