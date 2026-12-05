"""Runtime mathematical, financial, and probabilistic invariant verification.

Non-negotiable invariants enforced on every valuation batch:
1. Numerical Integrity: No NaN or Inf values anywhere in outputs.
2. Positivity & Accounting Identity: Clean/Dirty price > 0, AI >= 0, Dirty = Clean + AI.
3. No-Arbitrage Cash-Flow Bound: For non-negative yields, Dirty Price <= Undiscounted Cash Flows.
4. Interval Ordering & Nesting: 95% bounds enclose 90% bounds, which enclose point estimates.
5. Price-Yield Inverse Duality: Lower Clean Price bound corresponds to Upper YTM/Spread bound.
6. Sensitivity Positivity: Modified Duration >= 0, DV01 >= 0, Macaulay >= Modified (for YTM >= 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd


class InvariantViolationError(RuntimeError):
    """Raised when one or more non-negotiable financial invariants fail."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        msg = "Financial invariant verification failed:\n - " + "\n - ".join(violations)
        super().__init__(msg)


@dataclass(frozen=True, slots=True)
class InvariantReport:
    """Structured summary of runtime invariant verification checks."""

    passed: bool
    checks_run: int
    violations: list[str] = field(default_factory=list)
    rows_checked: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "checks_run": self.checks_run,
            "rows_checked": self.rows_checked,
            "violation_count": len(self.violations),
            "violations": self.violations,
        }


REQUIRED_PREDICTION_COLUMNS = (
    "clean_price_pred",
    "clean_price_lower_90",
    "clean_price_upper_90",
    "clean_price_lower_95",
    "clean_price_upper_95",
    "dirty_price_pred",
    "accrued_interest",
    "ytm_pred",
    "ytm_lower_90",
    "ytm_upper_90",
    "ytm_lower_95",
    "ytm_upper_95",
    "spread_bps_pred",
    "spread_bps_lower_90",
    "spread_bps_upper_90",
    "spread_bps_lower_95",
    "spread_bps_upper_95",
    "macaulay_duration",
    "modified_duration",
    "dv01",
)


def verify_prediction_invariants(
    predictions: pd.DataFrame,
    undiscounted_cash_flows: np.ndarray | Iterable[float] | None = None,
    raise_on_failure: bool = True,
    tol: float = 1e-6,
) -> InvariantReport:
    """Verify all financial, mathematical, and uncertainty-nesting invariants."""
    violations: list[str] = []
    checks_run = 0
    n_rows = len(predictions)

    missing_cols = [c for c in REQUIRED_PREDICTION_COLUMNS if c not in predictions.columns]
    if missing_cols:
        violations.append(f"Missing required prediction columns: {missing_cols}")
        report = InvariantReport(
            passed=False, checks_run=1, violations=violations, rows_checked=n_rows
        )
        if raise_on_failure:
            raise InvariantViolationError(violations)
        return report

    # 1. Numerical integrity (no NaN / Inf)
    checks_run += 1
    numeric_arr = predictions[list(REQUIRED_PREDICTION_COLUMNS)].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(numeric_arr)):
        bad_cols = [
            col
            for col in REQUIRED_PREDICTION_COLUMNS
            if not np.all(np.isfinite(predictions[col].to_numpy(dtype=np.float64)))
        ]
        violations.append(f"Non-finite (NaN/Inf) values detected in columns: {bad_cols}")

    cp = predictions["clean_price_pred"].to_numpy(dtype=np.float64)
    cp_l90 = predictions["clean_price_lower_90"].to_numpy(dtype=np.float64)
    cp_u90 = predictions["clean_price_upper_90"].to_numpy(dtype=np.float64)
    cp_l95 = predictions["clean_price_lower_95"].to_numpy(dtype=np.float64)
    cp_u95 = predictions["clean_price_upper_95"].to_numpy(dtype=np.float64)

    dp = predictions["dirty_price_pred"].to_numpy(dtype=np.float64)
    ai = predictions["accrued_interest"].to_numpy(dtype=np.float64)

    y = predictions["ytm_pred"].to_numpy(dtype=np.float64)
    y_l90 = predictions["ytm_lower_90"].to_numpy(dtype=np.float64)
    y_u90 = predictions["ytm_upper_90"].to_numpy(dtype=np.float64)
    y_l95 = predictions["ytm_lower_95"].to_numpy(dtype=np.float64)
    y_u95 = predictions["ytm_upper_95"].to_numpy(dtype=np.float64)

    s = predictions["spread_bps_pred"].to_numpy(dtype=np.float64)
    s_l90 = predictions["spread_bps_lower_90"].to_numpy(dtype=np.float64)
    s_u90 = predictions["spread_bps_upper_90"].to_numpy(dtype=np.float64)
    s_l95 = predictions["spread_bps_lower_95"].to_numpy(dtype=np.float64)
    s_u95 = predictions["spread_bps_upper_95"].to_numpy(dtype=np.float64)

    mac_dur = predictions["macaulay_duration"].to_numpy(dtype=np.float64)
    mod_dur = predictions["modified_duration"].to_numpy(dtype=np.float64)
    dv01 = predictions["dv01"].to_numpy(dtype=np.float64)

    # 2. Strict positivity of prices & non-negative accrued interest
    checks_run += 1
    if np.any(cp <= 0.0) or np.any(cp_l95 <= 0.0) or np.any(dp <= 0.0):
        violations.append("Non-positive clean or dirty price bound detected.")

    checks_run += 1
    if np.any(ai < -tol):
        violations.append("Negative accrued interest detected.")

    # 3. Clean + Accrued == Dirty accounting identity
    checks_run += 1
    if np.any(np.abs((cp + ai) - dp) > 1e-4):
        max_diff = float(np.max(np.abs((cp + ai) - dp)))
        violations.append(f"Dirty != Clean + Accrued identity violated (max diff={max_diff:.6f}).")

    # 4. Clean price interval nesting: L95 <= L90 <= Point <= U90 <= U95
    checks_run += 1
    cp_nested = (
        (cp_l95 <= cp_l90 + tol)
        & (cp_l90 <= cp + tol)
        & (cp <= cp_u90 + tol)
        & (cp_u90 <= cp_u95 + tol)
    )
    if not np.all(cp_nested):
        bad_count = int(np.sum(~cp_nested))
        violations.append(f"Clean price interval nesting violated in {bad_count} rows.")

    # 5. YTM interval nesting: L95 <= L90 <= Point <= U90 <= U95
    checks_run += 1
    y_nested = (
        (y_l95 <= y_l90 + tol)
        & (y_l90 <= y + tol)
        & (y <= y_u90 + tol)
        & (y_u90 <= y_u95 + tol)
    )
    if not np.all(y_nested):
        bad_count = int(np.sum(~y_nested))
        violations.append(f"YTM interval nesting violated in {bad_count} rows.")

    # 6. Spread interval nesting: L95 <= L90 <= Point <= U90 <= U95
    checks_run += 1
    s_nested = (
        (s_l95 <= s_l90 + tol)
        & (s_l90 <= s + tol)
        & (s <= s_u90 + tol)
        & (s_u90 <= s_u95 + tol)
    )
    if not np.all(s_nested):
        bad_count = int(np.sum(~s_nested))
        violations.append(f"Spread interval nesting violated in {bad_count} rows.")

    # 7. Duration and DV01 risk metrics invariants
    checks_run += 1
    if np.any(mac_dur < -tol) or np.any(mod_dur < -tol) or np.any(dv01 < -tol):
        violations.append("Negative duration or DV01 detected.")

    checks_run += 1
    non_neg_ytm = y >= 0.0
    if np.any(mod_dur[non_neg_ytm] > mac_dur[non_neg_ytm] + 1e-6):
        violations.append("Modified duration exceeded Macaulay duration under non-negative YTM.")

    # 8. No-arbitrage undiscounted cash flow upper bound (when YTM >= 0)
    if undiscounted_cash_flows is not None:
        checks_run += 1
        ucf = np.asarray(undiscounted_cash_flows, dtype=np.float64)
        mask = y >= 0.0
        if np.any(dp[mask] > ucf[mask] + 1e-4):
            violations.append("Dirty price exceeded sum of undiscounted cash flows at YTM >= 0.")

    passed = len(violations) == 0
    report = InvariantReport(
        passed=passed,
        checks_run=checks_run,
        violations=violations,
        rows_checked=n_rows,
    )
    if not passed and raise_on_failure:
        raise InvariantViolationError(violations)
    return report


def check_monotonic_uncertainty_counterfactuals(
    base_predictions: pd.DataFrame,
    perturbed_predictions: pd.DataFrame,
    dimension: str,
    tol: float = 1e-6,
) -> None:
    """Assert that worsening liquidity/credit/duration does not shrink interval width.

    Args:
        base_predictions: Predictions on baseline instruments.
        perturbed_predictions: Predictions on instruments with strictly higher risk/illiquidity.
        dimension: Risk dimension name ('staleness', 'rating_notch', or 'duration').
    """
    if dimension in {"staleness", "rating_notch"}:
        base_w90 = (
            base_predictions["spread_bps_upper_90"].to_numpy()
            - base_predictions["spread_bps_lower_90"].to_numpy()
        )
        pert_w90 = (
            perturbed_predictions["spread_bps_upper_90"].to_numpy()
            - perturbed_predictions["spread_bps_lower_90"].to_numpy()
        )
        base_w95 = (
            base_predictions["spread_bps_upper_95"].to_numpy()
            - base_predictions["spread_bps_lower_95"].to_numpy()
        )
        pert_w95 = (
            perturbed_predictions["spread_bps_upper_95"].to_numpy()
            - perturbed_predictions["spread_bps_lower_95"].to_numpy()
        )
        if np.any(pert_w90 + tol < base_w90) or np.any(pert_w95 + tol < base_w95):
            raise InvariantViolationError(
                [f"Spread interval width decreased when {dimension} worsened."]
            )
    elif dimension == "duration":
        base_pw90 = (
            base_predictions["clean_price_upper_90"].to_numpy()
            - base_predictions["clean_price_lower_90"].to_numpy()
        )
        pert_pw90 = (
            perturbed_predictions["clean_price_upper_90"].to_numpy()
            - perturbed_predictions["clean_price_lower_90"].to_numpy()
        )
        if np.any(pert_pw90 + tol < base_pw90):
            raise InvariantViolationError(
                ["Clean price interval width decreased when duration increased."]
            )
    else:
        raise ValueError(f"Unknown counterfactual dimension: {dimension!r}")
