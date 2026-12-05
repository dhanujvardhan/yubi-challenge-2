"""Synthetic fixed-income market and illiquid bond universe generator.

Generates realistic multi-regime fixed-income instruments (Corporate Bonds,
Structured Debt, Unlisted Debentures) with:
- Nelson-Siegel sovereign yield curves across macro regimes
- Rating, sector, seniority, tenor, and liquidity-scarcity spread dynamics
- Realistic missingness in stale trades, bid-ask spreads, and dealer quotes
- Exact DCF ground-truth prices, YTMs, accrued interest, and durations
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.pricing_math import exact_batch_pricing_analytics, year_fraction

RATINGS = [
    "AAA",
    "AA+",
    "AA",
    "AA-",
    "A+",
    "A",
    "A-",
    "BBB+",
    "BBB",
    "BBB-",
    "BB+",
    "BB",
    "BB-",
    "B+",
    "B",
]
RATING_TO_NOTCH = {r: idx + 1 for idx, r in enumerate(RATINGS)}

SECTORS = [
    "Financials",
    "NBFC",
    "Infrastructure",
    "Energy",
    "Manufacturing",
    "RealEstate",
    "Telecom",
    "Healthcare",
]

INSTRUMENT_TYPES = ["Corporate Bond", "Structured Debt", "Unlisted Debenture"]
SENIORITIES = ["Senior Secured", "Senior Unsecured", "Subordinated"]
REGIMES = ["Normal", "Tightening_Rate_Shock", "Credit_Stress_Illiquidity"]

# Base credit spread (bps) by rating notch (1=AAA .. 15=B)
_BASE_NOTCH_SPREAD_BPS = np.array(
    [35.0, 52.0, 70.0, 92.0, 118.0, 148.0, 182.0, 225.0, 275.0, 340.0, 430.0, 535.0, 660.0, 810.0, 990.0],
    dtype=np.float64,
)

_SECTOR_SPREAD_ADJ = {
    "Financials": -8.0,
    "NBFC": 28.0,
    "Infrastructure": 18.0,
    "Energy": 12.0,
    "Manufacturing": 6.0,
    "RealEstate": 55.0,
    "Telecom": 20.0,
    "Healthcare": -4.0,
}

_INSTRUMENT_SPREAD_ADJ = {
    "Corporate Bond": 0.0,
    "Structured Debt": 48.0,
    "Unlisted Debenture": 65.0,
}

_SENIORITY_SPREAD_ADJ = {
    "Senior Secured": -15.0,
    "Senior Unsecured": 12.0,
    "Subordinated": 68.0,
}


def nelson_siegel_yield(
    tenor_years: np.ndarray,
    beta0: float,
    beta1: float,
    beta2: float,
    tau_ns: float = 2.0,
) -> np.ndarray:
    """Evaluate Nelson-Siegel sovereign zero/benchmark yield curve (in decimal)."""
    t = np.maximum(np.asarray(tenor_years, dtype=np.float64), 1e-3)
    x = t / tau_ns
    factor1 = (1.0 - np.exp(-x)) / x
    factor2 = factor1 - np.exp(-x)
    return beta0 + beta1 * factor1 + beta2 * factor2


def _regime_curve_params(regime: str) -> tuple[float, float, float, float, float, float]:
    """Return (beta0, beta1, beta2, spread_mult, vol_index, hy_ig_bps)."""
    if regime == "Normal":
        return 0.0725, -0.0110, 0.0080, 1.00, 14.5, 290.0
    if regime == "Tightening_Rate_Shock":
        return 0.0865, -0.0040, 0.0140, 1.18, 21.0, 360.0
    if regime == "Credit_Stress_Illiquidity":
        return 0.0760, -0.0160, 0.0190, 1.58, 33.5, 590.0
    raise ValueError(f"Unknown regime: {regime!r}")


def generate_synthetic_market(
    n_samples: int = 6000,
    seed: int = 42,
    regimes: tuple[str, ...] = ("Normal", "Tightening_Rate_Shock", "Credit_Stress_Illiquidity"),
    regime_probs: tuple[float, ...] = (0.55, 0.25, 0.20),
    valuation_anchor_date: date = date(2026, 6, 15),
) -> pd.DataFrame:
    """Generate a synthetic fixed-income universe with liquid & illiquid instruments.

    Includes realistic regime shifts, liquidity scarcity, stale trade prices,
    missing microstructure observations, and exact DCF ground-truth labels.
    """
    rng = np.random.default_rng(seed)

    # Assign macro regimes (time-ordered blocks + intra-regime variation)
    regime_choices = rng.choice(regimes, size=n_samples, p=regime_probs)

    # Instrument mix: ~28% liquid corporate benchmarks, ~72% semi-liquid/illiquid universe
    inst_types = rng.choice(
        INSTRUMENT_TYPES,
        size=n_samples,
        p=[0.50, 0.22, 0.28],
    )

    ratings = rng.choice(
        RATINGS,
        size=n_samples,
        p=[0.08, 0.07, 0.09, 0.08, 0.09, 0.10, 0.09, 0.09, 0.08, 0.07, 0.05, 0.04, 0.03, 0.02, 0.02],
    )
    notches = np.array([RATING_TO_NOTCH[r] for r in ratings], dtype=np.int64)
    sectors = rng.choice(SECTORS, size=n_samples)
    seniorities = rng.choice(SENIORITIES, size=n_samples, p=[0.48, 0.37, 0.15])
    day_counts = rng.choice(["ACT/365", "30/360"], size=n_samples, p=[0.65, 0.35])
    frequencies = rng.choice([1, 2, 4, 0], size=n_samples, p=[0.22, 0.56, 0.14, 0.08])
    callable_flag = rng.binomial(1, p=np.where(inst_types == "Corporate Bond", 0.15, 0.30))
    has_collateral = (seniorities == "Senior Secured").astype(np.int64)

    # Dates: settlement varies +/- 90 days around anchor to mimic multi-date book
    date_offsets = rng.integers(-90, 91, size=n_samples)
    settlement_dates = [valuation_anchor_date + timedelta(days=int(d)) for d in date_offsets]

    # Maturity between 0.6 years and 15 years
    tenor_days = rng.integers(220, 365 * 15, size=n_samples)
    maturity_dates = [s + timedelta(days=int(t)) for s, t in zip(settlement_dates, tenor_days)]

    years_to_maturity = np.array(
        [year_fraction(s, m, dc) for s, m, dc in zip(settlement_dates, maturity_dates, day_counts)],
        dtype=np.float64,
    )

    # Issue size (INR Crores equivalent): Unlisted & Structured tend to be smaller
    base_issue_log = np.where(
        inst_types == "Corporate Bond",
        rng.normal(6.3, 0.9, size=n_samples),
        np.where(
            inst_types == "Structured Debt",
            rng.normal(5.3, 0.8, size=n_samples),
            rng.normal(4.6, 0.9, size=n_samples),
        ),
    )
    issue_size_cr = np.clip(np.exp(base_issue_log), 15.0, 12000.0)

    # Liquidity scarcity: days_since_last_trade
    is_liquid = np.zeros(n_samples, dtype=bool)
    corp_mask = inst_types == "Corporate Bond"
    is_liquid[corp_mask] = rng.random(np.sum(corp_mask)) < 0.52
    is_liquid[~corp_mask] = rng.random(np.sum(~corp_mask)) < 0.10

    days_since_last_trade = np.where(
        is_liquid,
        rng.integers(0, 12, size=n_samples),
        np.where(
            inst_types == "Unlisted Debenture",
            rng.integers(35, 360, size=n_samples),
            rng.integers(14, 240, size=n_samples),
        ),
    ).astype(np.float64)

    # Macro & Risk-Free yield per instrument
    rf_yield = np.empty(n_samples, dtype=np.float64)
    sovereign_10y = np.empty(n_samples, dtype=np.float64)
    term_slope_bps = np.empty(n_samples, dtype=np.float64)
    market_vol_index = np.empty(n_samples, dtype=np.float64)
    hy_ig_spread_bps = np.empty(n_samples, dtype=np.float64)
    regime_spread_mult = np.empty(n_samples, dtype=np.float64)

    for reg in regimes:
        m = regime_choices == reg
        if not np.any(m):
            continue
        b0, b1, b2, mult, vol_idx, hy_ig = _regime_curve_params(reg)
        # Small daily macro jitter
        b0_j = b0 + rng.normal(0.0, 0.0012, size=np.sum(m))
        b1_j = b1 + rng.normal(0.0, 0.0008, size=np.sum(m))
        rf_yield[m] = nelson_siegel_yield(years_to_maturity[m], b0_j, b1_j, b2)
        y10 = nelson_siegel_yield(np.full(np.sum(m), 10.0), b0_j, b1_j, b2)
        y2 = nelson_siegel_yield(np.full(np.sum(m), 2.0), b0_j, b1_j, b2)
        sovereign_10y[m] = y10
        term_slope_bps[m] = (y10 - y2) * 10000.0
        market_vol_index[m] = np.maximum(vol_idx + rng.normal(0.0, 1.5, size=np.sum(m)), 9.0)
        hy_ig_spread_bps[m] = np.maximum(hy_ig + rng.normal(0.0, 15.0, size=np.sum(m)), 120.0)
        regime_spread_mult[m] = mult

    # Quote counts in 30d: inversely related to staleness
    lam_quotes = np.where(is_liquid, 14.0, 2.2 * np.exp(-days_since_last_trade / 55.0))
    quote_count_30d = rng.poisson(lam_quotes).astype(np.int64)

    # Structural & Credit Spread DGP (bps)
    base_rating_spread = _BASE_NOTCH_SPREAD_BPS[notches - 1]
    sector_adj = np.array([_SECTOR_SPREAD_ADJ[s] for s in sectors], dtype=np.float64)
    inst_adj = np.array([_INSTRUMENT_SPREAD_ADJ[t] for t in inst_types], dtype=np.float64)
    sen_adj = np.array([_SENIORITY_SPREAD_ADJ[s] for s in seniorities], dtype=np.float64)

    # Credit stress widens lower ratings & NBFC/RealEstate non-linearly
    stress_mask = regime_choices == "Credit_Stress_Illiquidity"
    credit_convexity = np.where(stress_mask, 1.0 + 0.05 * np.maximum(notches - 6, 0), 1.0)
    sector_stress = np.where(
        stress_mask & np.isin(sectors, ["NBFC", "RealEstate"]), 45.0, 0.0
    )

    # Liquidity premium (bps): increases with log1p(staleness) and small issue size
    liq_premium_bps = (
        11.5 * np.log1p(days_since_last_trade)
        + 16.0 * np.maximum(6.0 - np.log(issue_size_cr), 0.0)
        + np.where(quote_count_30d == 0, 18.0, 0.0)
    ) * np.where(stress_mask, 1.35, 1.0)

    # Tenor curve slope of credit spread
    tenor_credit_adj = 7.5 * np.log1p(years_to_maturity) + 0.8 * notches * np.sqrt(years_to_maturity)
    callable_adj = callable_flag * (18.0 + 1.5 * notches)

    systematic_spread_bps = (
        base_rating_spread * regime_spread_mult * credit_convexity
        + sector_adj
        + sector_stress
        + inst_adj
        + sen_adj
        + liq_premium_bps
        + tenor_credit_adj
        + callable_adj
    )
    systematic_spread_bps = np.maximum(systematic_spread_bps, 12.0)

    # Heteroscedastic idiosyncratic spread noise (bps)
    # Explicitly driven by staleness, credit rating notch, instrument complexity, and macro stress
    noise_scale_bps = (
        6.0
        + 1.35 * notches
        + 4.5 * np.log1p(days_since_last_trade)
        + 0.45 * notches * np.log1p(days_since_last_trade) * 0.25
        + np.where(inst_types == "Structured Debt", 12.0, 0.0)
        + np.where(inst_types == "Unlisted Debenture", 16.0, 0.0)
        + np.where(quote_count_30d == 0, 8.0, 0.0)
    ) * np.where(stress_mask, 1.40, 1.0)

    # Slightly right-skewed Student-t / mixture residual to mimic realistic credit widening tail
    raw_eps = rng.normal(0.0, 1.0, size=n_samples)
    skewed_eps = np.where(raw_eps > 0, raw_eps * 1.12, raw_eps * 0.88)
    true_spread_bps = np.maximum(systematic_spread_bps + noise_scale_bps * skewed_eps, 8.0)

    true_ytm = np.clip(rf_yield + true_spread_bps / 10000.0, 0.015, 0.45)
    # Re-align true_spread_bps if clipped
    true_spread_bps = (true_ytm - rf_yield) * 10000.0

    # Coupon rate set near issue-time yield (with historical vintage offset)
    coupon_rate = np.where(
        frequencies == 0,
        0.0,
        np.clip(
            rf_yield + systematic_spread_bps / 10000.0 + rng.normal(-0.004, 0.014, size=n_samples),
            0.035,
            0.22,
        ),
    )
    face_value = np.full(n_samples, 100.0, dtype=np.float64)

    # Exact schedule-based DCF pricing for ground-truth clean/dirty price & sensitivities
    analytics = exact_batch_pricing_analytics(
        ytms=true_ytm,
        settlement_dates=settlement_dates,
        maturity_dates=maturity_dates,
        coupon_rates=coupon_rate,
        frequencies=frequencies,
        day_counts=day_counts,
        face_values=face_value,
    )

    # Observable stale market microstructure signals WITH realistic missingness
    # Last traded spread has stale drift + regime shift offset
    stale_drift = (
        rng.normal(0.0, 0.65, size=n_samples) * np.sqrt(np.maximum(days_since_last_trade, 1.0))
        + np.where(stress_mask & (days_since_last_trade > 20), -45.0, 0.0)
    )
    last_traded_spread_bps = np.maximum(true_spread_bps + stale_drift, 5.0)
    last_traded_ytm = np.clip(rf_yield + last_traded_spread_bps / 10000.0, 0.015, 0.45)
    last_traded_analytics = exact_batch_pricing_analytics(
        ytms=last_traded_ytm,
        settlement_dates=settlement_dates,
        maturity_dates=maturity_dates,
        coupon_rates=coupon_rate,
        frequencies=frequencies,
        day_counts=day_counts,
        face_values=face_value,
    )
    last_traded_clean_price = last_traded_analytics["clean_price"]

    bid_ask_bps = np.maximum(
        4.0 + 1.8 * np.log1p(days_since_last_trade) + 1.4 * notches + rng.normal(0.0, 3.0, size=n_samples),
        2.0,
    )
    dealer_quote_dispersion_bps = np.maximum(
        0.55 * noise_scale_bps + rng.normal(0.0, 4.0, size=n_samples),
        1.5,
    )

    # Inject structured missingness (higher for illiquid & unlisted instruments)
    miss_trade_prob = np.clip(
        0.02 + 0.0018 * days_since_last_trade + np.where(inst_types == "Unlisted Debenture", 0.25, 0.0),
        0.02,
        0.82,
    )
    miss_trade_mask = rng.random(n_samples) < miss_trade_prob
    last_traded_spread_bps = np.where(miss_trade_mask, np.nan, last_traded_spread_bps)
    last_traded_clean_price = np.where(miss_trade_mask, np.nan, last_traded_clean_price)

    miss_bidask_mask = (quote_count_30d == 0) | (rng.random(n_samples) < 0.002 * days_since_last_trade)
    bid_ask_bps = np.where(miss_bidask_mask, np.nan, bid_ask_bps)

    miss_dealer_mask = (quote_count_30d < 2) | (rng.random(n_samples) < 0.15)
    dealer_quote_dispersion_bps = np.where(miss_dealer_mask, np.nan, dealer_quote_dispersion_bps)

    df = pd.DataFrame(
        {
            "isin": [f"INE{100000 + i:06d}A1" for i in range(n_samples)],
            "instrument_type": inst_types,
            "settlement_date": [d.isoformat() for d in settlement_dates],
            "maturity_date": [d.isoformat() for d in maturity_dates],
            "coupon_rate": np.round(coupon_rate, 6),
            "frequency": frequencies,
            "day_count": day_counts,
            "face_value": face_value,
            "rating": ratings,
            "rating_notch": notches,
            "sector": sectors,
            "seniority": seniorities,
            "has_collateral": has_collateral,
            "callable_flag": callable_flag,
            "issue_size_cr": np.round(issue_size_cr, 2),
            "is_liquid": is_liquid,
            "days_since_last_trade": days_since_last_trade,
            "quote_count_30d": quote_count_30d,
            "last_traded_spread_bps": np.round(last_traded_spread_bps, 3),
            "last_traded_clean_price": np.round(last_traded_clean_price, 4),
            "bid_ask_bps": np.round(bid_ask_bps, 3),
            "dealer_quote_dispersion_bps": np.round(dealer_quote_dispersion_bps, 3),
            "regime": regime_choices,
            "rf_benchmark_yield": np.round(rf_yield, 6),
            "sovereign_10y": np.round(sovereign_10y, 6),
            "term_slope_bps": np.round(term_slope_bps, 3),
            "market_vol_index": np.round(market_vol_index, 3),
            "hy_ig_spread_bps": np.round(hy_ig_spread_bps, 3),
            # Exact ground-truth targets & deterministic analytics
            "true_spread_bps": np.round(true_spread_bps, 4),
            "true_ytm": np.round(true_ytm, 6),
            "true_clean_price": np.round(analytics["clean_price"], 6),
            "true_dirty_price": np.round(analytics["dirty_price"], 6),
            "accrued_interest": np.round(analytics["accrued_interest"], 6),
            "true_modified_duration": np.round(analytics["modified_duration"], 6),
            "true_dv01": np.round(analytics["dv01"], 6),
            "undiscounted_cash_flows": np.round(analytics["undiscounted_cash_flows"], 6),
            "years_to_maturity": np.round(analytics["years_to_maturity"], 6),
        }
    )

    return df
