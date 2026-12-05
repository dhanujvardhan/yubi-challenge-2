"""Fixed-income feature engineering with comparable liquid spread curves.

Key capabilities:
1. Hierarchical comparable liquid spread curve construction (fit only on training
   reference data to prevent leakage).
2. Liquidity decay and staleness-adjusted market-implied priors.
3. Deterministic bond-math priors (accrued interest, risk-free implied price,
   comparable-implied clean price, analytical duration & DV01 priors).
4. Missingness-aware features and monotonic feature index tracking for
   risk-coherent uncertainty calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data_generator import RATING_TO_NOTCH
from src.pricing_math import (
    compute_accrued_interest,
    price_bonds_vectorized,
    year_fraction,
)

LIQUIDITY_TIERS = ("Liquid", "Semi-Liquid", "Illiquid", "Deeply-Illiquid")


def assign_liquidity_tier(days_since_last_trade: np.ndarray) -> np.ndarray:
    """Assign each instrument to a discrete liquidity tier for Mondrian calibration."""
    d = np.asarray(days_since_last_trade, dtype=np.float64)
    return np.where(
        d <= 14.0,
        "Liquid",
        np.where(
            d <= 60.0,
            "Semi-Liquid",
            np.where(d <= 150.0, "Illiquid", "Deeply-Illiquid"),
        ),
    )


def _tenor_bucket(years: np.ndarray) -> np.ndarray:
    y = np.asarray(years, dtype=np.float64)
    return np.where(
        y <= 2.0,
        "0-2Y",
        np.where(y <= 5.0, "2-5Y", np.where(y <= 10.0, "5-10Y", "10Y+")),
    )


@dataclass
class ComparableCurveTable:
    """Hierarchical empirical liquid spread lookup table (in bps)."""

    by_rating_sector_tenor: dict[tuple[int, str, str], float] = field(default_factory=dict)
    by_rating_tenor: dict[tuple[int, str], float] = field(default_factory=dict)
    by_rating: dict[int, float] = field(default_factory=dict)
    dispersion_by_rating: dict[int, float] = field(default_factory=dict)
    global_median_spread: float = 150.0
    global_dispersion: float = 25.0

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "ComparableCurveTable":
        """Fit comparable spread curve using observed liquid trades in training data."""
        if "true_spread_bps" not in df.columns:
            raise ValueError("Training DataFrame must include 'true_spread_bps' to fit curves.")

        # Prefer liquid observations; if scarce, fall back to all training observations
        if "is_liquid" in df.columns and df["is_liquid"].sum() >= 50:
            ref = df[df["is_liquid"]].copy()
        else:
            ref = df[df["days_since_last_trade"] <= 30].copy()
            if len(ref) < 50:
                ref = df.copy()

        ref["tenor_bucket"] = _tenor_bucket(ref["years_to_maturity"].to_numpy())

        rst = (
            ref.groupby(["rating_notch", "sector", "tenor_bucket"])["true_spread_bps"]
            .median()
            .to_dict()
        )
        rt = ref.groupby(["rating_notch", "tenor_bucket"])["true_spread_bps"].median().to_dict()
        r_med = ref.groupby("rating_notch")["true_spread_bps"].median().to_dict()
        r_std = (
            ref.groupby("rating_notch")["true_spread_bps"]
            .std()
            .fillna(20.0)
            .clip(lower=5.0)
            .to_dict()
        )
        return cls(
            by_rating_sector_tenor={
                (int(k[0]), str(k[1]), str(k[2])): float(v) for k, v in rst.items()
            },
            by_rating_tenor={(int(k[0]), str(k[1])): float(v) for k, v in rt.items()},
            by_rating={int(k): float(v) for k, v in r_med.items()},
            dispersion_by_rating={int(k): float(v) for k, v in r_std.items()},
            global_median_spread=float(ref["true_spread_bps"].median()),
            global_dispersion=float(max(ref["true_spread_bps"].std(), 10.0)),
        )

    def lookup(
        self,
        notches: np.ndarray,
        sectors: np.ndarray,
        years_to_maturity: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (comparable_spread_bps, comparable_dispersion_bps) with shrinkage."""
        buckets = _tenor_bucket(years_to_maturity)
        n = len(notches)
        comp_spread = np.empty(n, dtype=np.float64)
        comp_disp = np.empty(n, dtype=np.float64)

        for i in range(n):
            notch = int(notches[i])
            sec = str(sectors[i])
            tb = str(buckets[i])
            val = self.by_rating_sector_tenor.get((notch, sec, tb))
            if val is None:
                val = self.by_rating_tenor.get((notch, tb))
            if val is None:
                val = self.by_rating.get(notch, self.global_median_spread)
            comp_spread[i] = val
            comp_disp[i] = self.dispersion_by_rating.get(notch, self.global_dispersion)

        return comp_spread, comp_disp


class FixedIncomeFeaturePipeline:
    """Deterministic, leakage-free feature engineering pipeline."""

    INSTRUMENT_CATS = ("Corporate Bond", "Structured Debt", "Unlisted Debenture")
    SECTOR_CATS = (
        "Financials",
        "NBFC",
        "Infrastructure",
        "Energy",
        "Manufacturing",
        "RealEstate",
        "Telecom",
        "Healthcare",
    )
    SENIORITY_CATS = ("Senior Secured", "Senior Unsecured", "Subordinated")
    REGIME_CATS = ("Normal", "Tightening_Rate_Shock", "Credit_Stress_Illiquidity")
    DAYCOUNT_CATS = ("ACT/365", "30/360")

    # Feature ordering is fixed for deterministic matrix columns and monotonic constraints
    MONOTONIC_UNCERTAINTY_INCREASING = frozenset(
        {
            "log_staleness",
            "rating_notch",
            "staleness_x_rating",
            "duration_x_log_staleness",
            "is_sub_investment_grade",
            "missing_last_trade",
        }
    )
    MONOTONIC_UNCERTAINTY_DECREASING = frozenset(
        {
            "liquidity_decay_30d",
            "liquidity_decay_90d",
        }
    )

    def __init__(self) -> None:
        self.curve_table: ComparableCurveTable | None = None
        self.feature_names_: list[str] = []
        self.imputation_medians_: dict[str, float] = {}

    def fit(self, df: pd.DataFrame) -> "FixedIncomeFeaturePipeline":
        """Fit comparable spread curves and imputation statistics on training data."""
        self.curve_table = ComparableCurveTable.fit(df)
        self.imputation_medians_ = {
            "bid_ask_bps": float(df["bid_ask_bps"].median())
            if df["bid_ask_bps"].notna().any()
            else 20.0,
            "dealer_quote_dispersion_bps": float(df["dealer_quote_dispersion_bps"].median())
            if df["dealer_quote_dispersion_bps"].notna().any()
            else 25.0,
            "issue_size_cr": float(df["issue_size_cr"].median()),
        }
        # Run a transform on head to lock feature names deterministically
        X_sample, _ = self.transform(df.iloc[: min(8, len(df))])
        self.feature_names_ = list(X_sample.columns)
        return self

    def transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Transform raw instrument DataFrame into ML features + deterministic priors.

        Returns:
            X: Numeric feature matrix ready for tree/conformal models.
            priors: Auxiliary deterministic pricing priors (years_to_maturity,
                accrued_interest, comp_spread_bps, rf_benchmark_yield, etc.).
        """
        if self.curve_table is None:
            raise RuntimeError("Feature pipeline must be fitted before calling transform().")

        n = len(df)
        settles = df["settlement_date"].tolist()
        mats = df["maturity_date"].tolist()
        day_counts = df["day_count"].tolist()
        coupons = df["coupon_rate"].to_numpy(dtype=np.float64)
        freqs = df["frequency"].to_numpy(dtype=np.int64)
        faces = (
            df["face_value"].to_numpy(dtype=np.float64)
            if "face_value" in df.columns
            else np.full(n, 100.0, dtype=np.float64)
        )

        # Exact calendar-based time to maturity & accrued interest (recomputed deterministically)
        ytm_yrs = np.array(
            [year_fraction(s, m, dc) for s, m, dc in zip(settles, mats, day_counts)],
            dtype=np.float64,
        )
        accrued = np.array(
            [
                compute_accrued_interest(s, m, float(c), int(f), float(fv), dc)
                for s, m, c, f, fv, dc in zip(settles, mats, coupons, freqs, faces, day_counts)
            ],
            dtype=np.float64,
        )

        notches = (
            df["rating_notch"].to_numpy(dtype=np.int64)
            if "rating_notch" in df.columns
            else np.array([RATING_TO_NOTCH[r] for r in df["rating"]], dtype=np.int64)
        )
        sectors = df["sector"].astype(str).to_numpy()
        rf_yield = df["rf_benchmark_yield"].to_numpy(dtype=np.float64)
        staleness = np.maximum(df["days_since_last_trade"].to_numpy(dtype=np.float64), 0.0)
        quote_cnt = np.maximum(df["quote_count_30d"].to_numpy(dtype=np.float64), 0.0)
        issue_size = np.maximum(df["issue_size_cr"].to_numpy(dtype=np.float64), 1.0)

        comp_spread_bps, comp_disp_bps = self.curve_table.lookup(notches, sectors, ytm_yrs)

        # Comparable-implied yield and deterministic duration / price priors
        comp_ytm = np.clip(rf_yield + comp_spread_bps / 10000.0, 0.005, 1.0)
        comp_pricing = price_bonds_vectorized(
            ytms=comp_ytm,
            years_to_maturity=ytm_yrs,
            coupon_rates=coupons,
            frequencies=freqs,
            face_values=faces,
            accrued_interests=accrued,
        )
        rf_pricing = price_bonds_vectorized(
            ytms=np.maximum(rf_yield, 0.005),
            years_to_maturity=ytm_yrs,
            coupon_rates=coupons,
            frequencies=freqs,
            face_values=faces,
            accrued_interests=accrued,
        )

        # Liquidity decay features
        log_staleness = np.log1p(staleness)
        liq_decay_15d = np.exp(-staleness / 15.0)
        liq_decay_30d = np.exp(-staleness / 30.0)
        liq_decay_90d = np.exp(-staleness / 90.0)

        # Missingness indicators and market-adjusted stale quote features
        last_trade_spread = df["last_traded_spread_bps"].to_numpy(dtype=np.float64)
        missing_last_trade = np.isnan(last_trade_spread).astype(np.float64)
        # Blend stale last trade with comparable spread using exponential decay weight
        stale_filled = np.where(np.isnan(last_trade_spread), comp_spread_bps, last_trade_spread)
        stale_vs_comp_diff = np.where(
            np.isnan(last_trade_spread), 0.0, last_trade_spread - comp_spread_bps
        )
        decayed_anchor_spread = (
            liq_decay_30d * stale_filled + (1.0 - liq_decay_30d) * comp_spread_bps
        )

        bid_ask = df["bid_ask_bps"].to_numpy(dtype=np.float64)
        missing_bid_ask = np.isnan(bid_ask).astype(np.float64)
        bid_ask_filled = np.where(
            np.isnan(bid_ask),
            self.imputation_medians_["bid_ask_bps"] + 1.5 * log_staleness,
            bid_ask,
        )

        dealer_disp = df["dealer_quote_dispersion_bps"].to_numpy(dtype=np.float64)
        missing_dealer = np.isnan(dealer_disp).astype(np.float64)
        dealer_disp_filled = np.where(
            np.isnan(dealer_disp),
            self.imputation_medians_["dealer_quote_dispersion_bps"] + 2.0 * log_staleness,
            dealer_disp,
        )

        approx_dur = comp_pricing["modified_duration"]
        is_sub_ig = (notches >= 11).astype(np.float64)

        feat_dict: dict[str, np.ndarray] = {
            "years_to_maturity": ytm_yrs,
            "coupon_rate": coupons,
            "frequency": freqs.astype(np.float64),
            "is_zero_coupon": (freqs == 0).astype(np.float64),
            "rating_notch": notches.astype(np.float64),
            "is_sub_investment_grade": is_sub_ig,
            "has_collateral": df["has_collateral"].to_numpy(dtype=np.float64),
            "callable_flag": df["callable_flag"].to_numpy(dtype=np.float64),
            "log_issue_size": np.log(issue_size),
            "days_since_last_trade": staleness,
            "log_staleness": log_staleness,
            "liquidity_decay_15d": liq_decay_15d,
            "liquidity_decay_30d": liq_decay_30d,
            "liquidity_decay_90d": liq_decay_90d,
            "quote_count_30d": quote_cnt,
            "log_quote_count": np.log1p(quote_cnt),
            "missing_last_trade": missing_last_trade,
            "last_traded_spread_filled": stale_filled,
            "stale_vs_comp_diff": stale_vs_comp_diff,
            "decayed_anchor_spread": decayed_anchor_spread,
            "missing_bid_ask": missing_bid_ask,
            "bid_ask_bps_filled": bid_ask_filled,
            "missing_dealer_quotes": missing_dealer,
            "dealer_disp_filled": dealer_disp_filled,
            "rf_benchmark_yield": rf_yield,
            "sovereign_10y": df["sovereign_10y"].to_numpy(dtype=np.float64),
            "term_slope_bps": df["term_slope_bps"].to_numpy(dtype=np.float64),
            "market_vol_index": df["market_vol_index"].to_numpy(dtype=np.float64),
            "hy_ig_spread_bps": df["hy_ig_spread_bps"].to_numpy(dtype=np.float64),
            "comp_spread_bps": comp_spread_bps,
            "comp_disp_bps": comp_disp_bps,
            "comp_implied_clean_price": comp_pricing["clean_price"],
            "rf_implied_clean_price": rf_pricing["clean_price"],
            "approx_modified_duration": approx_dur,
            "approx_dv01": comp_pricing["dv01"],
            "coupon_minus_rf": coupons - rf_yield,
            "duration_x_rating": approx_dur * notches,
            "duration_x_log_staleness": approx_dur * log_staleness,
            "staleness_x_rating": log_staleness * notches,
        }

        # Deterministic one-hot encodings
        inst_series = df["instrument_type"].astype(str).to_numpy()
        for cat in self.INSTRUMENT_CATS:
            feat_dict[f"inst_{cat}"] = (inst_series == cat).astype(np.float64)

        for cat in self.SECTOR_CATS:
            feat_dict[f"sector_{cat}"] = (sectors == cat).astype(np.float64)

        sen_series = df["seniority"].astype(str).to_numpy()
        for cat in self.SENIORITY_CATS:
            feat_dict[f"seniority_{cat}"] = (sen_series == cat).astype(np.float64)

        reg_series = df["regime"].astype(str).to_numpy()
        for cat in self.REGIME_CATS:
            feat_dict[f"regime_{cat}"] = (reg_series == cat).astype(np.float64)

        dc_series = df["day_count"].astype(str).to_numpy()
        for cat in self.DAYCOUNT_CATS:
            feat_dict[f"daycount_{cat}"] = (dc_series == cat).astype(np.float64)

        X = pd.DataFrame(feat_dict, index=df.index)

        priors = pd.DataFrame(
            {
                "years_to_maturity": ytm_yrs,
                "accrued_interest": accrued,
                "coupon_rate": coupons,
                "frequency": freqs,
                "face_value": faces,
                "rf_benchmark_yield": rf_yield,
                "comp_spread_bps": comp_spread_bps,
                "liquidity_tier": assign_liquidity_tier(staleness),
                "undiscounted_cash_flows": comp_pricing["undiscounted_cash_flows"],
            },
            index=df.index,
        )

        return X, priors

    def monotonic_constraints_for_uncertainty(self) -> list[int]:
        """Return per-feature monotonic constraint vector (+1, -1, 0) for uncertainty models."""
        constraints: list[int] = []
        for col in self.feature_names_:
            if col in self.MONOTONIC_UNCERTAINTY_INCREASING:
                constraints.append(1)
            elif col in self.MONOTONIC_UNCERTAINTY_DECREASING:
                constraints.append(-1)
            else:
                constraints.append(0)
        return constraints
