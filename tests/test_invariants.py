"""Non-negotiable invariant verification and adversarial stress tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_generator import generate_synthetic_market
from src.invariants import (
    InvariantViolationError,
    check_monotonic_uncertainty_counterfactuals,
    verify_prediction_invariants,
)
from src.model import IlliquidAssetValuationEngine


@pytest.fixture(scope="module")
def fitted_engine_and_test() -> tuple[IlliquidAssetValuationEngine, pd.DataFrame]:
    df = generate_synthetic_market(n_samples=2400, seed=123)
    train_df = df.iloc[:1400].reset_index(drop=True)
    cal_df = df.iloc[1400:1900].reset_index(drop=True)
    test_df = df.iloc[1900:].reset_index(drop=True)

    engine = IlliquidAssetValuationEngine(backend="hist_gb", random_state=123)
    engine.fit(train_df, cal_df)
    return engine, test_df


def test_runtime_invariants_on_out_of_sample_predictions(
    fitted_engine_and_test: tuple[IlliquidAssetValuationEngine, pd.DataFrame],
) -> None:
    engine, test_df = fitted_engine_and_test
    preds = engine.predict(test_df, verify_invariants=False)
    report = verify_prediction_invariants(
        preds,
        undiscounted_cash_flows=test_df["undiscounted_cash_flows"].to_numpy(),
        raise_on_failure=True,
    )
    assert report.passed
    assert report.checks_run >= 9


def test_invariant_checker_catches_corrupted_predictions(
    fitted_engine_and_test: tuple[IlliquidAssetValuationEngine, pd.DataFrame],
) -> None:
    engine, test_df = fitted_engine_and_test
    preds = engine.predict(test_df.iloc[:20].copy(), verify_invariants=False)

    # 1. Crossed 90%/95% interval must raise
    crossed = preds.copy()
    crossed.loc[0, "clean_price_lower_95"] = crossed.loc[0, "clean_price_lower_90"] + 1.0
    with pytest.raises(InvariantViolationError):
        verify_prediction_invariants(crossed, raise_on_failure=True)

    # 2. Broken dirty = clean + AI must raise
    broken_ai = preds.copy()
    broken_ai.loc[1, "dirty_price_pred"] += 0.5
    with pytest.raises(InvariantViolationError):
        verify_prediction_invariants(broken_ai, raise_on_failure=True)

    # 3. Non-positive clean price must raise
    neg_price = preds.copy()
    neg_price.loc[2, "clean_price_lower_95"] = -0.1
    with pytest.raises(InvariantViolationError):
        verify_prediction_invariants(neg_price, raise_on_failure=True)

    # 4. NaN injection must raise
    nan_df = preds.copy()
    nan_df.loc[3, "ytm_pred"] = np.nan
    with pytest.raises(InvariantViolationError):
        verify_prediction_invariants(nan_df, raise_on_failure=True)


def test_adversarial_all_missing_microstructure_signals(
    fitted_engine_and_test: tuple[IlliquidAssetValuationEngine, pd.DataFrame],
) -> None:
    """Engine must handle 100% missing stale prices, bid-ask, and dealer quotes without NaNs."""
    engine, test_df = fitted_engine_and_test
    adv = test_df.iloc[:100].copy()
    adv["last_traded_spread_bps"] = np.nan
    adv["last_traded_clean_price"] = np.nan
    adv["bid_ask_bps"] = np.nan
    adv["dealer_quote_dispersion_bps"] = np.nan
    adv["quote_count_30d"] = 0
    adv["days_since_last_trade"] = 720.0  # Extreme 2-year illiquidity shock

    preds = engine.predict(adv, verify_invariants=True)
    assert len(preds) == 100
    assert np.all(np.isfinite(preds["clean_price_pred"]))


def test_adversarial_extreme_macro_and_coupon_stress(
    fitted_engine_and_test: tuple[IlliquidAssetValuationEngine, pd.DataFrame],
) -> None:
    """Stress test under extreme rate shock, distressed B rating, and zero/high coupons."""
    engine, test_df = fitted_engine_and_test
    stress = test_df.iloc[:60].copy()
    stress["rf_benchmark_yield"] = 0.16
    stress["sovereign_10y"] = 0.17
    stress["market_vol_index"] = 65.0
    stress["hy_ig_spread_bps"] = 1200.0
    stress["rating"] = "B"
    stress["rating_notch"] = 15
    stress["regime"] = "Credit_Stress_Illiquidity"
    stress.loc[stress.index[:20], "coupon_rate"] = 0.0
    stress.loc[stress.index[:20], "frequency"] = 0

    preds = engine.predict(stress, verify_invariants=True)
    assert np.all(preds["clean_price_lower_95"] > 0.0)


def test_monotonic_uncertainty_across_staleness_and_rating(
    fitted_engine_and_test: tuple[IlliquidAssetValuationEngine, pd.DataFrame],
) -> None:
    """Ceteris-paribus worsening of staleness or credit rating must never narrow spread intervals."""
    engine, test_df = fitted_engine_and_test
    base = test_df.iloc[:50].copy()
    base["days_since_last_trade"] = 5.0
    base["rating_notch"] = 4  # AA-

    base_preds = engine.predict(base, verify_invariants=True)

    # Increase staleness 5 -> 200 days
    stale = base.copy()
    stale["days_since_last_trade"] = 200.0
    stale_preds = engine.predict(stale, verify_invariants=True)
    check_monotonic_uncertainty_counterfactuals(base_preds, stale_preds, dimension="staleness")

    # Downgrade rating notch 4 (AA-) -> 13 (BB-)
    downgraded = base.copy()
    downgraded["rating_notch"] = 13
    downgrade_preds = engine.predict(downgraded, verify_invariants=True)
    check_monotonic_uncertainty_counterfactuals(
        base_preds, downgrade_preds, dimension="rating_notch"
    )

    # Confirm actual strict widening on average (not degenerate flat intervals)
    base_w95 = (base_preds["spread_bps_upper_95"] - base_preds["spread_bps_lower_95"]).mean()
    stale_w95 = (stale_preds["spread_bps_upper_95"] - stale_preds["spread_bps_lower_95"]).mean()
    down_w95 = (
        downgrade_preds["spread_bps_upper_95"] - downgrade_preds["spread_bps_lower_95"]
    ).mean()
    assert stale_w95 > base_w95
    assert down_w95 > base_w95


def test_deterministic_reproducibility(
    fitted_engine_and_test: tuple[IlliquidAssetValuationEngine, pd.DataFrame],
) -> None:
    """Repeated inference runs on identical inputs must produce bit-identical results."""
    engine, test_df = fitted_engine_and_test
    p1 = engine.predict(test_df, verify_invariants=True)
    p2 = engine.predict(test_df, verify_invariants=True)
    pd.testing.assert_frame_equal(p1, p2)


def test_save_load_roundtrip_and_attribution_consistency(
    fitted_engine_and_test: tuple[IlliquidAssetValuationEngine, pd.DataFrame],
    tmp_path,
) -> None:
    """Persisted engine reload must match predictions identically and preserve attribution bounds."""
    engine, test_df = fitted_engine_and_test
    model_path = tmp_path / "engine.pkl"
    engine.save(model_path)
    reloaded = IlliquidAssetValuationEngine.load(model_path)

    sample = test_df.iloc[:40].copy()
    p_orig = engine.predict(sample, verify_invariants=True)
    p_load = reloaded.predict(sample, verify_invariants=True)
    pd.testing.assert_frame_equal(p_orig, p_load)

    # Attribution consistency: staleness share is strictly in [0, 100]%
    assert np.all(p_orig["attr_staleness_share_pct"] >= 0.0)
    assert np.all(p_orig["attr_staleness_share_pct"] <= 100.0 + 1e-6)
    np.testing.assert_allclose(
        p_orig["comp_spread_bps"] + p_orig["attr_ml_spread_delta_bps"],
        p_orig["spread_bps_pred"],
        atol=1e-9,
    )
