"""Hybrid ML + Split Conformal Prediction engine for illiquid fixed-income valuation.

Architecture:
1. Residual Spread Point Predictor:
   Predicts delta_spread = true_spread_bps - comp_spread_bps using gradient-boosted
   trees (CatBoost if selected & installed, otherwise scikit-learn HistGradientBoostingRegressor).
2. Monotonic Heteroscedastic Uncertainty Models:
   Two out-of-fold residual scale models (downside & upside) trained on dedicated
   structural credit & liquidity features with strict monotonic constraints:
   uncertainty is non-decreasing in staleness (days_since_last_trade) and rating_notch,
   and non-increasing in liquidity decay.
3. Liquidity-Stratified (Mondrian) Normalized Conformal Calibration:
   Calibrates asymmetric finite-sample conformal multipliers across liquidity tiers
   for 90% and 95% target confidence levels, enforcing cumulative max tier ordering
   so illiquid tiers never narrow relative to liquid tiers.
4. Deterministic Bond Math Projection:
   Maps [spread_lo_95, spread_lo_90, spread_pred, spread_hi_90, spread_hi_95] to
   YTM and Clean Price bounds via exact DCF pricing, guaranteeing inverse price-yield
   duality, interval nesting, positivity, and duration-proportional price uncertainty.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from src.features import LIQUIDITY_TIERS, FixedIncomeFeaturePipeline
from src.invariants import verify_prediction_invariants
from src.pricing_math import exact_batch_pricing_analytics, price_bonds_vectorized

try:
    from catboost import CatBoostRegressor  # type: ignore

    _HAS_CATBOOST = True
except ImportError:
    CatBoostRegressor = None
    _HAS_CATBOOST = False


# Dedicated risk & liquidity features for uncertainty width models.
# Keeps monotonic counterfactuals strictly clean and uncontaminated by price/spread anchors.
UNCERTAINTY_FEATURE_MONOTONICITY: dict[str, int] = {
    "years_to_maturity": 0,
    "coupon_rate": 0,
    "is_zero_coupon": 0,
    "rating_notch": 1,
    "is_sub_investment_grade": 1,
    "has_collateral": 0,
    "callable_flag": 0,
    "log_issue_size": 0,
    "days_since_last_trade": 1,
    "log_staleness": 1,
    "liquidity_decay_15d": -1,
    "liquidity_decay_30d": -1,
    "liquidity_decay_90d": -1,
    "quote_count_30d": 0,
    "log_quote_count": 0,
    "missing_last_trade": 1,
    "missing_bid_ask": 0,
    "missing_dealer_quotes": 0,
    "bid_ask_bps_filled": 1,
    "dealer_disp_filled": 1,
    "market_vol_index": 0,
    "hy_ig_spread_bps": 0,
    "staleness_x_rating": 1,
    "inst_Corporate Bond": 0,
    "inst_Structured Debt": 0,
    "inst_Unlisted Debenture": 0,
    "sector_Financials": 0,
    "sector_NBFC": 0,
    "sector_Infrastructure": 0,
    "sector_Energy": 0,
    "sector_Manufacturing": 0,
    "sector_RealEstate": 0,
    "sector_Telecom": 0,
    "sector_Healthcare": 0,
    "seniority_Senior Secured": 0,
    "seniority_Senior Unsecured": 0,
    "seniority_Subordinated": 0,
    "regime_Normal": 0,
    "regime_Tightening_Rate_Shock": 0,
    "regime_Credit_Stress_Illiquidity": 0,
}


def _finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample split conformal quantile ceil((1-alpha)*(n+1))/n."""
    n = len(scores)
    if n == 0:
        return 1.0
    level = min(max(np.ceil((1.0 - alpha) * (n + 1)) / n, 0.0), 1.0)
    return float(np.quantile(scores, level, method="higher"))


@dataclass
class ConformalCalibrator:
    """Mondrian (liquidity x instrument) + regime-adaptive split conformal calibrator."""

    alphas: tuple[float, ...] = (0.10, 0.05)
    min_stratum_size: int = 20
    global_multipliers: dict[float, float] = field(default_factory=dict)
    tier_multipliers: dict[float, dict[str, float]] = field(default_factory=dict)
    joint_multipliers: dict[float, dict[tuple[str, str], float]] = field(default_factory=dict)
    stress_multipliers: dict[float, float] = field(default_factory=dict)

    def fit(
        self,
        y_true_spread: np.ndarray,
        y_pred_spread: np.ndarray,
        h_lo: np.ndarray,
        h_hi: np.ndarray,
        liquidity_tiers: np.ndarray,
        instrument_types: np.ndarray | None = None,
        is_stressed: np.ndarray | None = None,
    ) -> "ConformalCalibrator":
        """Calibrate finite-sample normalized nonconformity multipliers."""
        scores = np.maximum(
            (y_pred_spread - y_true_spread) / np.maximum(h_lo, 1e-3),
            (y_true_spread - y_pred_spread) / np.maximum(h_hi, 1e-3),
        )
        scores = np.maximum(scores, 0.05)

        inst_arr = (
            np.asarray(instrument_types, dtype=str)
            if instrument_types is not None
            else np.full(len(scores), "Corporate Bond", dtype=object)
        )
        unique_insts = sorted(set(inst_arr.tolist()))

        sorted_alphas = sorted(self.alphas, reverse=True)  # e.g., [0.10, 0.05]
        prev_global = 0.05
        for idx_a, alpha in enumerate(sorted_alphas):
            q_glob = max(_finite_sample_conformal_quantile(scores, alpha), prev_global)
            self.global_multipliers[alpha] = q_glob
            prev_global = q_glob

            # 1. Liquidity tier multipliers (with monotonic ordering across tiers)
            tier_map: dict[str, float] = {}
            running_max = 0.05
            for tier in LIQUIDITY_TIERS:
                mask = liquidity_tiers == tier
                n_tier = int(np.sum(mask))
                if n_tier >= self.min_stratum_size:
                    q_tier = _finite_sample_conformal_quantile(scores[mask], alpha)
                    weight = min(n_tier / 120.0, 1.0)
                    q_eff = weight * q_tier + (1.0 - weight) * max(q_tier, q_glob)
                else:
                    q_eff = q_glob
                running_max = max(running_max, q_eff)
                if idx_a > 0:
                    prev_alpha = sorted_alphas[idx_a - 1]
                    running_max = max(running_max, self.tier_multipliers[prev_alpha][tier])
                tier_map[tier] = float(running_max)
            self.tier_multipliers[alpha] = tier_map

            # 2. Joint (liquidity_tier, instrument_type) multipliers
            joint_map: dict[tuple[str, str], float] = {}
            for inst in unique_insts:
                inst_running = 0.05
                for tier in LIQUIDITY_TIERS:
                    mask = (liquidity_tiers == tier) & (inst_arr == inst)
                    n_sub = int(np.sum(mask))
                    base_tier = tier_map[tier]
                    if n_sub >= self.min_stratum_size:
                        q_sub = _finite_sample_conformal_quantile(scores[mask], alpha)
                        # Shrink small subgroups smoothly toward tier quantile
                        w = min(n_sub / 80.0, 1.0)
                        q_eff = w * q_sub + (1.0 - w) * max(q_sub, base_tier)
                    else:
                        q_eff = base_tier
                    inst_running = max(inst_running, q_eff)
                    if idx_a > 0:
                        prev_alpha = sorted_alphas[idx_a - 1]
                        inst_running = max(
                            inst_running, self.joint_multipliers[prev_alpha][(tier, inst)]
                        )
                    joint_map[(tier, inst)] = float(inst_running)
            self.joint_multipliers[alpha] = joint_map

            # 3. Regime-shift stress multiplier calibrated on stressed calibration rows
            if is_stressed is not None and np.sum(is_stressed) >= self.min_stratum_size:
                base_m = np.array(
                    [joint_map.get((str(t), str(i)), tier_map.get(str(t), q_glob))
                     for t, i in zip(liquidity_tiers, inst_arr)],
                    dtype=np.float64,
                )
                stress_ratios = scores[is_stressed] / np.maximum(base_m[is_stressed], 1e-6)
                q_stress = max(_finite_sample_conformal_quantile(stress_ratios, alpha), 1.0)
                if idx_a > 0:
                    prev_alpha = sorted_alphas[idx_a - 1]
                    q_stress = max(q_stress, self.stress_multipliers[prev_alpha])
                self.stress_multipliers[alpha] = float(q_stress)
            else:
                self.stress_multipliers[alpha] = 1.0

        return self

    def get_multipliers(
        self,
        liquidity_tiers: np.ndarray,
        alpha: float,
        instrument_types: np.ndarray | None = None,
        is_stressed: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return per-instrument conformal scale multiplier for target miscoverage alpha."""
        tier_map = self.tier_multipliers[alpha]
        joint_map = self.joint_multipliers.get(alpha, {})
        default_val = self.global_multipliers[alpha]

        if instrument_types is None:
            mult = np.array(
                [tier_map.get(str(t), default_val) for t in liquidity_tiers], dtype=np.float64
            )
        else:
            mult = np.array(
                [
                    joint_map.get((str(t), str(i)), tier_map.get(str(t), default_val))
                    for t, i in zip(liquidity_tiers, instrument_types)
                ],
                dtype=np.float64,
            )

        if is_stressed is not None:
            stress_factor = self.stress_multipliers.get(alpha, 1.0)
            mult = np.where(np.asarray(is_stressed, dtype=bool), mult * stress_factor, mult)
        return mult


class IlliquidAssetValuationEngine:
    """Hybrid ML + Bond Math + Split Conformal Prediction inference engine."""

    def __init__(
        self,
        backend: str = "auto",
        random_state: int = 42,
        n_oof_folds: int = 5,
        min_spread_bps: float = 5.0,
        max_spread_bps: float = 4000.0,
        min_half_width_bps: float = 6.0,
    ) -> None:
        if backend not in {"auto", "hist_gb", "catboost"}:
            raise ValueError(f"Unsupported backend: {backend!r}")
        if backend == "catboost" and not _HAS_CATBOOST:
            raise ImportError("CatBoost backend requested, but catboost is not installed.")
        self.backend = (
            "catboost" if (backend == "auto" and _HAS_CATBOOST) else ("hist_gb" if backend == "auto" else backend)
        )
        self.random_state = random_state
        self.n_oof_folds = n_oof_folds
        self.min_spread_bps = min_spread_bps
        self.max_spread_bps = max_spread_bps
        self.min_half_width_bps = min_half_width_bps

        self.feature_pipeline = FixedIncomeFeaturePipeline()
        self.point_model: Any = None
        self.downside_scale_model: HistGradientBoostingRegressor | None = None
        self.upside_scale_model: HistGradientBoostingRegressor | None = None
        self.calibrator = ConformalCalibrator(alphas=(0.10, 0.05))
        self.uncertainty_cols_: list[str] = list(UNCERTAINTY_FEATURE_MONOTONICITY.keys())
        self.is_fitted_: bool = False

    def _build_point_estimator(self, seed_offset: int = 0) -> Any:
        seed = self.random_state + seed_offset
        if self.backend == "catboost":
            return CatBoostRegressor(
                iterations=600,
                depth=6,
                learning_rate=0.05,
                loss_function="RMSE",
                random_seed=seed,
                verbose=0,
                thread_count=-1,
            )
        return HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=350,
            learning_rate=0.05,
            max_leaf_nodes=45,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=seed,
        )

    def _build_scale_estimator(self, seed_offset: int = 0) -> HistGradientBoostingRegressor:
        monotonic_cst = [UNCERTAINTY_FEATURE_MONOTONICITY[c] for c in self.uncertainty_cols_]
        # Squared-error loss preserves exact Newton leaf bounds required by monotonic_cst
        # while estimating asymmetric conditional semi-deviations E[max(+-res, 0) | x].
        return HistGradientBoostingRegressor(
            loss="squared_error",
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=25,
            min_samples_leaf=20,
            l2_regularization=1.0,
            monotonic_cst=monotonic_cst,
            random_state=self.random_state + seed_offset,
        )

    def fit(self, train_df: pd.DataFrame, cal_df: pd.DataFrame) -> "IlliquidAssetValuationEngine":
        """Train point & heteroscedastic uncertainty models on train_df, then conformalize on cal_df."""
        if "true_spread_bps" not in train_df.columns or "true_spread_bps" not in cal_df.columns:
            raise ValueError("Both train_df and cal_df must contain 'true_spread_bps'.")

        self.feature_pipeline.fit(train_df)
        X_train, priors_train = self.feature_pipeline.transform(train_df)
        y_train_spread = train_df["true_spread_bps"].to_numpy(dtype=np.float64)
        target_delta_train = y_train_spread - priors_train["comp_spread_bps"].to_numpy(dtype=np.float64)

        # Generate honest out-of-fold residuals on train_df to train uncertainty scale models
        kf = KFold(n_splits=self.n_oof_folds, shuffle=True, random_state=self.random_state)
        oof_pred_spread = np.empty(len(train_df), dtype=np.float64)
        X_np = X_train.to_numpy(dtype=np.float64)
        comp_train = priors_train["comp_spread_bps"].to_numpy(dtype=np.float64)

        for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(X_np)):
            fold_model = self._build_point_estimator(seed_offset=100 + fold_idx)
            fold_model.fit(X_np[tr_idx], target_delta_train[tr_idx])
            pred_delta = fold_model.predict(X_np[va_idx])
            oof_pred_spread[va_idx] = np.clip(
                comp_train[va_idx] + pred_delta, self.min_spread_bps, self.max_spread_bps
            )

        # Fit final point model on full training set
        self.point_model = self._build_point_estimator(seed_offset=0)
        self.point_model.fit(X_np, target_delta_train)

        # Train monotonic heteroscedastic downside & upside scale models on OOF residuals
        X_unc_train = X_train[self.uncertainty_cols_].to_numpy(dtype=np.float64)
        raw_res = y_train_spread - oof_pred_spread
        downside_target = np.maximum(-raw_res, 0.0)
        upside_target = np.maximum(raw_res, 0.0)

        self.downside_scale_model = self._build_scale_estimator(seed_offset=201)
        self.downside_scale_model.fit(X_unc_train, downside_target)

        self.upside_scale_model = self._build_scale_estimator(seed_offset=202)
        self.upside_scale_model.fit(X_unc_train, upside_target)

        # Conformal calibration on held-out calibration split
        X_cal, priors_cal = self.feature_pipeline.transform(cal_df)
        y_cal_spread = cal_df["true_spread_bps"].to_numpy(dtype=np.float64)
        pred_cal_spread, h_lo_cal, h_hi_cal = self._predict_spread_and_scales(X_cal, priors_cal)

        is_stressed_cal = (
            cal_df["regime"].astype(str).to_numpy() == "Credit_Stress_Illiquidity"
            if "regime" in cal_df.columns
            else None
        )
        self.calibrator.fit(
            y_true_spread=y_cal_spread,
            y_pred_spread=pred_cal_spread,
            h_lo=h_lo_cal,
            h_hi=h_hi_cal,
            liquidity_tiers=priors_cal["liquidity_tier"].to_numpy(),
            instrument_types=cal_df["instrument_type"].astype(str).to_numpy(),
            is_stressed=is_stressed_cal,
        )

        self.is_fitted_ = True
        return self

    def _predict_spread_and_scales(
        self, X: pd.DataFrame, priors: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.point_model is None or self.downside_scale_model is None or self.upside_scale_model is None:
            raise RuntimeError("Model must be fitted before prediction.")

        X_np = X.to_numpy(dtype=np.float64)
        comp_spread = priors["comp_spread_bps"].to_numpy(dtype=np.float64)
        pred_delta = self.point_model.predict(X_np)
        pred_spread = np.clip(comp_spread + pred_delta, self.min_spread_bps, self.max_spread_bps)

        X_unc = X[self.uncertainty_cols_].to_numpy(dtype=np.float64)
        # Smooth monotone structural floor ensures strict non-degenerate ordering in notch & staleness
        notch_arr = X["rating_notch"].to_numpy(dtype=np.float64)
        log_stale_arr = X["log_staleness"].to_numpy(dtype=np.float64)
        struct_floor = self.min_half_width_bps + 0.35 * np.maximum(notch_arr - 1.0, 0.0) + 0.60 * log_stale_arr
        h_lo = np.maximum(self.downside_scale_model.predict(X_unc), 0.0) + struct_floor
        h_hi = np.maximum(self.upside_scale_model.predict(X_unc), 0.0) + struct_floor
        return pred_spread, h_lo, h_hi

    def predict(
        self,
        df: pd.DataFrame,
        exact_calendar: bool = False,
        verify_invariants: bool = True,
    ) -> pd.DataFrame:
        """Produce deterministic point valuations, risk sensitivities, and calibrated intervals."""
        if not self.is_fitted_:
            raise RuntimeError("Engine must be fitted before calling predict().")

        X, priors = self.feature_pipeline.transform(df)
        pred_spread, h_lo, h_hi = self._predict_spread_and_scales(X, priors)

        tiers = priors["liquidity_tier"].to_numpy()
        inst_types = df["instrument_type"].astype(str).to_numpy()
        is_stressed = (
            df["regime"].astype(str).to_numpy() == "Credit_Stress_Illiquidity"
            if "regime" in df.columns
            else None
        )
        m_90 = self.calibrator.get_multipliers(
            tiers, alpha=0.10, instrument_types=inst_types, is_stressed=is_stressed
        )
        m_95 = self.calibrator.get_multipliers(
            tiers, alpha=0.05, instrument_types=inst_types, is_stressed=is_stressed
        )
        # Safety guarantee on nesting
        m_95 = np.maximum(m_95, m_90)

        rf_yield = priors["rf_benchmark_yield"].to_numpy(dtype=np.float64)

        # Spread bounds (lower spread = tighter credit = higher price!)
        # Enforce physical lower bound on yield (> 5 bps) while keeping nesting intact
        min_allowed_spread = np.maximum(-rf_yield * 10000.0 + 5.0, -50.0)
        spread_lo_90 = np.maximum(pred_spread - m_90 * h_lo, min_allowed_spread)
        spread_lo_95 = np.maximum(pred_spread - m_95 * h_lo, min_allowed_spread)
        spread_lo_95 = np.minimum(spread_lo_95, spread_lo_90)
        spread_lo_90 = np.minimum(spread_lo_90, pred_spread)

        spread_hi_90 = np.minimum(pred_spread + m_90 * h_hi, 8000.0)
        spread_hi_95 = np.minimum(pred_spread + m_95 * h_hi, 8000.0)
        spread_hi_95 = np.maximum(spread_hi_95, spread_hi_90)
        spread_hi_90 = np.maximum(spread_hi_90, pred_spread)

        ytm_pred = np.maximum(rf_yield + pred_spread / 10000.0, 0.0005)
        ytm_lo_90 = np.maximum(rf_yield + spread_lo_90 / 10000.0, 0.0005)
        ytm_hi_90 = np.maximum(rf_yield + spread_hi_90 / 10000.0, 0.0005)
        ytm_lo_95 = np.maximum(rf_yield + spread_lo_95 / 10000.0, 0.0005)
        ytm_hi_95 = np.maximum(rf_yield + spread_hi_95 / 10000.0, 0.0005)

        t_mat = priors["years_to_maturity"].to_numpy(dtype=np.float64)
        coupons = priors["coupon_rate"].to_numpy(dtype=np.float64)
        freqs = priors["frequency"].to_numpy(dtype=np.int64)
        faces = priors["face_value"].to_numpy(dtype=np.float64)
        accrued = priors["accrued_interest"].to_numpy(dtype=np.float64)

        def _price(y_vec: np.ndarray) -> dict[str, np.ndarray]:
            if exact_calendar:
                return exact_batch_pricing_analytics(
                    ytms=y_vec,
                    settlement_dates=df["settlement_date"].tolist(),
                    maturity_dates=df["maturity_date"].tolist(),
                    coupon_rates=coupons,
                    frequencies=freqs,
                    day_counts=df["day_count"].tolist(),
                    face_values=faces,
                )
            return price_bonds_vectorized(
                ytms=y_vec,
                years_to_maturity=t_mat,
                coupon_rates=coupons,
                frequencies=freqs,
                face_values=faces,
                accrued_interests=accrued,
            )

        res_point = _price(ytm_pred)

        # Positive clean price safeguard: cap upper yield bounds if extreme distress pushes Clean Price <= 0.01
        min_cp_floor = 0.01
        for bound_arr, spread_arr in ((ytm_hi_95, spread_hi_95), (ytm_hi_90, spread_hi_90)):
            cp_test = _price(bound_arr)["clean_price"]
            bad = cp_test < min_cp_floor
            if np.any(bad):
                lo_y = ytm_pred[bad].copy()
                hi_y = bound_arr[bad].copy()
                for _ in range(20):
                    mid_y = 0.5 * (lo_y + hi_y)
                    mid_cp = price_bonds_vectorized(
                        ytms=mid_y,
                        years_to_maturity=t_mat[bad],
                        coupon_rates=coupons[bad],
                        frequencies=freqs[bad],
                        face_values=faces[bad],
                        accrued_interests=accrued[bad],
                    )["clean_price"]
                    lo_y = np.where(mid_cp >= min_cp_floor, mid_y, lo_y)
                    hi_y = np.where(mid_cp < min_cp_floor, mid_y, hi_y)
                bound_arr[bad] = lo_y
                spread_arr[bad] = (lo_y - rf_yield[bad]) * 10000.0

        ytm_hi_95 = np.maximum(ytm_hi_95, ytm_hi_90)
        spread_hi_95 = np.maximum(spread_hi_95, spread_hi_90)

        # Inverse duality: higher YTM -> lower Clean Price; lower YTM -> higher Clean Price
        res_cp_lo_90 = _price(ytm_hi_90)["clean_price"]
        res_cp_hi_90 = _price(ytm_lo_90)["clean_price"]
        res_cp_lo_95 = _price(ytm_hi_95)["clean_price"]
        res_cp_hi_95 = _price(ytm_lo_95)["clean_price"]

        # Glass-box spread & uncertainty attribution (staleness vs baseline credit uncertainty)
        X_zero_stale = X[self.uncertainty_cols_].copy()
        X_zero_stale["days_since_last_trade"] = 0.0
        X_zero_stale["log_staleness"] = 0.0
        X_zero_stale["liquidity_decay_15d"] = 1.0
        X_zero_stale["liquidity_decay_30d"] = 1.0
        X_zero_stale["liquidity_decay_90d"] = 1.0
        X_zero_stale["missing_last_trade"] = 0.0
        X_zero_stale["staleness_x_rating"] = 0.0
        X_zs_np = X_zero_stale.to_numpy(dtype=np.float64)
        base_floor = self.min_half_width_bps + 0.35 * np.maximum(
            X["rating_notch"].to_numpy(dtype=np.float64) - 1.0, 0.0
        )
        h_lo_zero = np.maximum(self.downside_scale_model.predict(X_zs_np), 0.0) + base_floor
        h_hi_zero = np.maximum(self.upside_scale_model.predict(X_zs_np), 0.0) + base_floor
        m_95_base = self.calibrator.get_multipliers(
            np.full(len(df), "Liquid", dtype=object),
            alpha=0.05,
            instrument_types=inst_types,
            is_stressed=is_stressed,
        )
        base_width95 = m_95_base * (h_lo_zero + h_hi_zero)
        total_width95 = spread_hi_95 - spread_lo_95
        staleness_width95 = np.maximum(total_width95 - base_width95, 0.0)
        staleness_share_pct = 100.0 * staleness_width95 / np.maximum(total_width95, 1e-6)

        out = pd.DataFrame(
            {
                "isin": df["isin"].to_numpy() if "isin" in df.columns else np.arange(len(df)),
                "instrument_type": df["instrument_type"].to_numpy(),
                "rating": df["rating"].to_numpy(),
                "liquidity_tier": tiers,
                "clean_price_pred": res_point["clean_price"],
                "clean_price_lower_90": res_cp_lo_90,
                "clean_price_upper_90": res_cp_hi_90,
                "clean_price_lower_95": res_cp_lo_95,
                "clean_price_upper_95": res_cp_hi_95,
                "dirty_price_pred": res_point["dirty_price"],
                "accrued_interest": res_point["accrued_interest"],
                "ytm_pred": ytm_pred,
                "ytm_lower_90": ytm_lo_90,
                "ytm_upper_90": ytm_hi_90,
                "ytm_lower_95": ytm_lo_95,
                "ytm_upper_95": ytm_hi_95,
                "spread_bps_pred": pred_spread,
                "spread_bps_lower_90": spread_lo_90,
                "spread_bps_upper_90": spread_hi_90,
                "spread_bps_lower_95": spread_lo_95,
                "spread_bps_upper_95": spread_hi_95,
                "macaulay_duration": res_point["macaulay_duration"],
                "modified_duration": res_point["modified_duration"],
                "dv01": res_point["dv01"],
                "comp_spread_bps": priors["comp_spread_bps"].to_numpy(dtype=np.float64),
                "attr_rf_yield_pct": rf_yield * 100.0,
                "attr_ml_spread_delta_bps": pred_spread - priors["comp_spread_bps"].to_numpy(dtype=np.float64),
                "attr_staleness_width95_bps": staleness_width95,
                "attr_staleness_share_pct": staleness_share_pct,
            },
            index=df.index,
        )

        if verify_invariants:
            verify_prediction_invariants(
                out,
                undiscounted_cash_flows=res_point["undiscounted_cash_flows"],
                raise_on_failure=True,
            )

        return out

    def save(self, path: str | Path) -> None:
        """Persist fitted engine deterministically to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "IlliquidAssetValuationEngine":
        """Load persisted engine from disk."""
        with Path(path).open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj)!r}")
        return obj
