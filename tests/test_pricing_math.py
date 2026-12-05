"""Unit tests for deterministic fixed-income pricing math and risk sensitivities."""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.pricing_math import (
    DayCountConvention,
    compute_accrued_interest,
    price_bond_from_yield,
    price_bonds_vectorized,
    year_fraction,
    ytm_from_clean_price_vectorized,
    ytm_from_price,
)


def test_day_count_fractions() -> None:
    d1 = date(2026, 1, 15)
    d2 = date(2026, 7, 15)
    # ACT/365: Jan (16) + Feb (28) + Mar (31) + Apr (30) + May (31) + Jun (30) + Jul (15) = 181
    assert year_fraction(d1, d2, "ACT/365") == pytest.approx(181 / 365.0, rel=1e-12)
    # US 30/360: exactly 6 months -> 0.5
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360) == pytest.approx(0.5, rel=1e-12)

    # Month-end 30/360 edge case: Jan 31 to Mar 31 -> 60/360 = 1/6
    assert year_fraction(date(2026, 1, 31), date(2026, 3, 31), "30/360") == pytest.approx(
        60 / 360.0, rel=1e-12
    )
    assert year_fraction(d2, d1, "ACT/365") == 0.0


def test_par_bond_pricing_on_coupon_date() -> None:
    settle = date(2026, 6, 15)
    maturity = date(2031, 6, 15)
    res = price_bond_from_yield(
        ytm=0.085,
        settlement_date=settle,
        maturity_date=maturity,
        coupon_rate=0.085,
        frequency=2,
        face_value=100.0,
        day_count="30/360",
    )
    assert res.accrued_interest == pytest.approx(0.0, abs=1e-12)
    assert res.clean_price == pytest.approx(100.0, abs=1e-9)
    assert res.dirty_price == pytest.approx(100.0, abs=1e-9)


def test_accrued_interest_and_dirty_clean_identity() -> None:
    settle = date(2026, 8, 15)
    maturity = date(2030, 6, 15)
    ai_30_360 = compute_accrued_interest(settle, maturity, 0.09, frequency=2, face_value=100.0, day_count="30/360")
    # 2 months into a 6-month coupon of 4.5 -> 1.5
    assert ai_30_360 == pytest.approx(1.5, abs=1e-10)

    res = price_bond_from_yield(0.095, settle, maturity, 0.09, frequency=2, face_value=100.0, day_count="ACT/365")
    assert res.dirty_price == pytest.approx(res.clean_price + res.accrued_interest, abs=1e-12)
    assert 0.0 < res.accrued_interest < 4.5


def test_zero_coupon_bond_pricing_and_duration() -> None:
    settle = date(2026, 1, 1)
    maturity = date(2031, 1, 1)
    res = price_bond_from_yield(0.08, settle, maturity, coupon_rate=0.0, frequency=0, day_count="30/360")
    expected_df = (1.0 + 0.08 / 2.0) ** (-2.0 * 5.0)
    assert res.accrued_interest == 0.0
    assert res.clean_price == pytest.approx(100.0 * expected_df, abs=1e-9)
    assert res.macaulay_duration == pytest.approx(5.0, abs=1e-9)
    assert res.modified_duration == pytest.approx(5.0 / 1.04, abs=1e-9)


def test_ytm_round_trip_exact_and_vectorized() -> None:
    settle = date(2026, 4, 10)
    maturity = date(2032, 10, 15)
    for dc in ("ACT/365", "30/360"):
        for freq in (1, 2, 4, 0):
            coupon = 0.0 if freq == 0 else 0.0825
            for true_y in (0.045, 0.092, 0.145):
                res = price_bond_from_yield(true_y, settle, maturity, coupon, freq, 100.0, dc)
                solved_y = ytm_from_price(
                    res.clean_price, settle, maturity, coupon, freq, 100.0, dc, is_clean=True
                )
                assert solved_y == pytest.approx(true_y, abs=1e-8)

    # Vectorized round-trip
    ytms = np.array([0.05, 0.08, 0.11, 0.15])
    t_mats = np.array([1.5, 4.2, 7.8, 12.0])
    coupons = np.array([0.07, 0.085, 0.0, 0.105])
    freqs = np.array([2, 1, 0, 4])
    vec_res = price_bonds_vectorized(ytms, t_mats, coupons, freqs)
    solved_vec = ytm_from_clean_price_vectorized(
        vec_res["clean_price"], t_mats, coupons, freqs, accrued_interests=vec_res["accrued_interest"]
    )
    np.testing.assert_allclose(solved_vec, ytms, atol=1e-7)


def test_duration_monotonicity_and_dv01_finite_difference() -> None:
    settle = date(2026, 6, 15)
    ytm = 0.09
    durations = []
    for years in (2, 5, 10, 15):
        mat = date(2026 + years, 6, 15)
        res = price_bond_from_yield(ytm, settle, mat, coupon_rate=0.085, frequency=2, day_count="30/360")
        durations.append(res.modified_duration)

        # Verify DV01 matches central finite difference to 1bp shock
        p_up = price_bond_from_yield(ytm + 1e-4, settle, mat, 0.085, 2, 100.0, "30/360").dirty_price
        p_dn = price_bond_from_yield(ytm - 1e-4, settle, mat, 0.085, 2, 100.0, "30/360").dirty_price
        fd_dv01 = (p_dn - p_up) / 2.0
        assert res.dv01 == pytest.approx(fd_dv01, rel=1e-4)

    # Duration must strictly increase with maturity for fixed coupon & YTM
    assert all(d1 < d2 for d1, d2 in zip(durations, durations[1:]))

    # Lower coupon -> higher duration (zero coupon >= positive coupon)
    mat_10y = date(2036, 6, 15)
    d_zero = price_bond_from_yield(0.09, settle, mat_10y, 0.0, 0, 100.0, "30/360").macaulay_duration
    d_low_c = price_bond_from_yield(0.09, settle, mat_10y, 0.04, 2, 100.0, "30/360").macaulay_duration
    d_high_c = price_bond_from_yield(0.09, settle, mat_10y, 0.12, 2, 100.0, "30/360").macaulay_duration
    assert d_zero > d_low_c > d_high_c

    # Price strictly decreases as yield increases
    p_low_y = price_bond_from_yield(0.06, settle, mat_10y, 0.08, 2).clean_price
    p_mid_y = price_bond_from_yield(0.09, settle, mat_10y, 0.08, 2).clean_price
    p_high_y = price_bond_from_yield(0.12, settle, mat_10y, 0.08, 2).clean_price
    assert p_low_y > p_mid_y > p_high_y
