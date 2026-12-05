"""Deterministic fixed-income bond mathematics engine.

Implements exact calendar-aware day-count conventions (ACT/365, 30/360),
coupon schedules, accrued interest, discounted cash flow (DCF) dirty/clean
pricing, Yield-to-Maturity (YTM) root-finding, Macaulay & Modified Duration,
DV01, Convexity, and high-throughput vectorized batch pricing.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from typing import Iterable, Sequence

import numpy as np


class DayCountConvention(str, Enum):
    """Supported fixed-income day-count conventions."""

    ACT_365 = "ACT/365"
    THIRTY_360 = "30/360"

    @classmethod
    def parse(cls, value: str | "DayCountConvention") -> "DayCountConvention":
        if isinstance(value, cls):
            return value
        normalized = value.strip().upper()
        if normalized in {"ACT/365", "ACT/365F", "ACTUAL/365", "ACTUAL/365F"}:
            return cls.ACT_365
        if normalized in {"30/360", "30U/360", "30/360 US", "BOND BASIS"}:
            return cls.THIRTY_360
        raise ValueError(f"Unsupported day-count convention: {value!r}")


@dataclass(frozen=True, slots=True)
class BondCashFlowResult:
    """Complete deterministic valuation and risk analytics for a single bond."""

    clean_price: float
    dirty_price: float
    accrued_interest: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    dv01: float
    convexity: float
    undiscounted_cash_flows: float
    years_to_maturity: float
    num_remaining_coupons: int


def _to_date(d: date | datetime | str) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    if isinstance(d, str):
        return date.fromisoformat(d[:10])
    raise TypeError(f"Expected date, datetime, or ISO string, got {type(d)!r}")


def _subtract_months(d: date, months: int) -> date:
    """Subtract an integer number of months while clamping to valid month-end."""
    total_months = d.year * 12 + (d.month - 1) - months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    max_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(d.day, max_day))


def year_fraction(
    start_date: date | datetime | str,
    end_date: date | datetime | str,
    day_count: str | DayCountConvention = DayCountConvention.ACT_365,
) -> float:
    """Compute exact year fraction between two dates under ACT/365 or 30/360."""
    start = _to_date(start_date)
    end = _to_date(end_date)
    if end <= start:
        return 0.0

    convention = DayCountConvention.parse(day_count)
    if convention is DayCountConvention.ACT_365:
        return (end - start).days / 365.0

    # US 30/360 (Bond Basis)
    d1 = min(start.day, 30)
    d2 = min(end.day, 30) if d1 == 30 else end.day
    days_360 = (end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)
    return days_360 / 360.0


def generate_coupon_schedule(
    settlement_date: date | datetime | str,
    maturity_date: date | datetime | str,
    frequency: int = 2,
) -> tuple[date, list[date]]:
    """Generate previous coupon date and remaining future cash-flow dates.

    Stepping backwards from maturity preserves end-of-month alignment.
    For zero-coupon instruments (frequency == 0), returns (settlement_date, [maturity_date]).
    """
    settle = _to_date(settlement_date)
    maturity = _to_date(maturity_date)
    if maturity <= settle:
        raise ValueError(
            f"Maturity date ({maturity}) must be strictly after settlement date ({settle})."
        )
    if frequency == 0:
        return settle, [maturity]
    if frequency not in (1, 2, 4, 12):
        raise ValueError(f"Unsupported coupon frequency: {frequency}. Use 0, 1, 2, 4, or 12.")

    step_months = 12 // frequency
    future_dates: list[date] = []
    idx = 0
    while True:
        cf_date = _subtract_months(maturity, idx * step_months)
        if cf_date <= settle:
            prev_coupon = cf_date
            break
        future_dates.append(cf_date)
        idx += 1

    future_dates.reverse()
    return prev_coupon, future_dates


def compute_accrued_interest(
    settlement_date: date | datetime | str,
    maturity_date: date | datetime | str,
    coupon_rate: float,
    frequency: int = 2,
    face_value: float = 100.0,
    day_count: str | DayCountConvention = DayCountConvention.ACT_365,
) -> float:
    """Compute accrued interest from previous coupon date to settlement date."""
    if frequency == 0 or coupon_rate <= 0.0:
        return 0.0

    settle = _to_date(settlement_date)
    prev_coupon, future_dates = generate_coupon_schedule(settle, maturity_date, frequency)
    if prev_coupon == settle:
        return 0.0

    next_coupon = future_dates[0]
    period_coupon = face_value * coupon_rate / frequency
    elapsed = year_fraction(prev_coupon, settle, day_count)
    period_len = year_fraction(prev_coupon, next_coupon, day_count)
    if period_len <= 0.0:
        return 0.0
    ratio = min(max(elapsed / period_len, 0.0), 1.0)
    return float(period_coupon * ratio)


def _cash_flow_arrays(
    settlement_date: date | datetime | str,
    maturity_date: date | datetime | str,
    coupon_rate: float,
    frequency: int,
    face_value: float,
    day_count: str | DayCountConvention,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Return (times_in_years, cash_flows, accrued_interest, compounding_freq)."""
    settle = _to_date(settlement_date)
    prev_coupon, future_dates = generate_coupon_schedule(settle, maturity_date, frequency)
    convention = DayCountConvention.parse(day_count)

    times = np.array(
        [year_fraction(settle, d, convention) for d in future_dates],
        dtype=np.float64,
    )
    if frequency == 0:
        cash_flows = np.array([face_value], dtype=np.float64)
        ai = 0.0
        comp_freq = 2  # Street convention semi-annual compounding for zero-coupon YTM
    else:
        period_coupon = face_value * coupon_rate / frequency
        cash_flows = np.full(len(future_dates), period_coupon, dtype=np.float64)
        cash_flows[-1] += face_value

        if prev_coupon == settle:
            ai = 0.0
        else:
            elapsed = year_fraction(prev_coupon, settle, convention)
            period_len = year_fraction(prev_coupon, future_dates[0], convention)
            ratio = min(max(elapsed / period_len, 0.0), 1.0) if period_len > 0.0 else 0.0
            ai = float(period_coupon * ratio)
        comp_freq = frequency

    return times, cash_flows, ai, comp_freq


def price_bond_from_yield(
    ytm: float,
    settlement_date: date | datetime | str,
    maturity_date: date | datetime | str,
    coupon_rate: float,
    frequency: int = 2,
    face_value: float = 100.0,
    day_count: str | DayCountConvention = DayCountConvention.ACT_365,
) -> BondCashFlowResult:
    """Price a fixed-rate or zero-coupon bond given YTM and compute full risk sensitivities."""
    times, cash_flows, ai, comp_freq = _cash_flow_arrays(
        settlement_date=settlement_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        frequency=frequency,
        face_value=face_value,
        day_count=day_count,
    )

    base = 1.0 + ytm / comp_freq
    if base <= 1e-6:
        raise ValueError(f"YTM ({ytm}) violates compounding lower bound (-{comp_freq}).")

    discount_factors = np.power(base, -comp_freq * times)
    pv = cash_flows * discount_factors
    dirty_price = float(np.sum(pv))
    clean_price = float(dirty_price - ai)

    if dirty_price <= 0.0:
        raise ValueError("Computed dirty price is non-positive.")

    macaulay_duration = float(np.sum(times * pv) / dirty_price)
    modified_duration = float(macaulay_duration / base)
    dv01 = float(dirty_price * modified_duration * 1e-4)
    convexity = float(
        np.sum(times * (times + 1.0 / comp_freq) * pv) / (dirty_price * base * base)
    )

    return BondCashFlowResult(
        clean_price=clean_price,
        dirty_price=dirty_price,
        accrued_interest=ai,
        ytm=float(ytm),
        macaulay_duration=macaulay_duration,
        modified_duration=modified_duration,
        dv01=dv01,
        convexity=convexity,
        undiscounted_cash_flows=float(np.sum(cash_flows)),
        years_to_maturity=float(times[-1]),
        num_remaining_coupons=len(cash_flows),
    )


def ytm_from_price(
    price: float,
    settlement_date: date | datetime | str,
    maturity_date: date | datetime | str,
    coupon_rate: float,
    frequency: int = 2,
    face_value: float = 100.0,
    day_count: str | DayCountConvention = DayCountConvention.ACT_365,
    is_clean: bool = True,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """Solve for Yield-to-Maturity from clean or dirty price via safeguarded Newton-Raphson."""
    if price <= 0.0:
        raise ValueError(f"Bond price must be strictly positive, got {price}.")

    times, cash_flows, ai, comp_freq = _cash_flow_arrays(
        settlement_date=settlement_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        frequency=frequency,
        face_value=face_value,
        day_count=day_count,
    )
    target_dirty = float(price + ai) if is_clean else float(price)
    if target_dirty <= 0.0:
        raise ValueError(f"Target dirty price must be positive, got {target_dirty}.")

    def _dirty_and_deriv(y: float) -> tuple[float, float]:
        base = 1.0 + y / comp_freq
        df = np.power(base, -comp_freq * times)
        pv = cash_flows * df
        p = float(np.sum(pv))
        dp = float(-np.sum(times * pv) / base)
        return p, dp

    low = -comp_freq + 1e-3
    high = 5.0  # 500% annualized yield upper bracket
    while _dirty_and_deriv(high)[0] > target_dirty and high < 50.0:
        high *= 2.0

    # Initial guess from current yield approximation
    guess = max(min(coupon_rate * face_value / target_dirty, 1.5), -0.5)
    y = guess if low < guess < high else 0.08

    for _ in range(max_iter):
        p_val, dp_val = _dirty_and_deriv(y)
        diff = p_val - target_dirty
        if abs(diff) < tol:
            return float(y)

        if diff > 0:
            low = max(low, y)
        else:
            high = min(high, y)

        if abs(dp_val) > 1e-14:
            candidate = y - diff / dp_val
            if low < candidate < high:
                y = candidate
                continue
        y = 0.5 * (low + high)

    return float(y)


def price_bonds_vectorized(
    ytms: np.ndarray | Sequence[float],
    years_to_maturity: np.ndarray | Sequence[float],
    coupon_rates: np.ndarray | Sequence[float],
    frequencies: np.ndarray | Sequence[int],
    face_values: np.ndarray | Sequence[float] | float = 100.0,
    accrued_interests: np.ndarray | Sequence[float] | None = None,
) -> dict[str, np.ndarray]:
    """High-throughput vectorized DCF pricing and duration/DV01 analytics.

    Uses periodic compounding consistent with bond frequency (and semi-annual
    street convention for zero-coupon bonds). Intended for batch inference
    across thousands of instruments simultaneously.
    """
    y = np.asarray(ytms, dtype=np.float64)
    t_mat = np.asarray(years_to_maturity, dtype=np.float64)
    c = np.asarray(coupon_rates, dtype=np.float64)
    freq = np.asarray(frequencies, dtype=np.int64)
    face = np.broadcast_to(np.asarray(face_values, dtype=np.float64), y.shape)

    n = y.shape[0]
    comp_freq = np.where(freq == 0, 2, freq).astype(np.float64)
    base = np.maximum(1.0 + y / comp_freq, 1e-6)

    # Number of remaining periods: ceil(t_mat * comp_freq), at least 1
    n_periods = np.maximum(np.ceil(t_mat * comp_freq - 1e-12).astype(np.int64), 1)
    max_periods = int(np.max(n_periods))

    # Stub time to first cash flow (fractional period in years)
    # t_k = first_period_yrs + (k / comp_freq) for k = 0 .. n_periods - 1
    step = 1.0 / comp_freq
    first_cf_yrs = t_mat - (n_periods - 1) * step

    k_idx = np.arange(max_periods, dtype=np.float64)[None, :]  # (1, K)
    mask = k_idx < n_periods[:, None]  # (N, K)

    tau = first_cf_yrs[:, None] + k_idx * step[:, None]
    tau = np.where(mask, np.maximum(tau, 0.0), 0.0)

    period_coupon = np.where(freq == 0, 0.0, face * c / np.maximum(freq, 1))
    cf = np.where(mask, period_coupon[:, None], 0.0)
    # Add principal at final period index (n_periods - 1)
    row_idx = np.arange(n)
    cf[row_idx, n_periods - 1] += face

    df = np.where(mask, np.power(base[:, None], -comp_freq[:, None] * tau), 0.0)
    pv = cf * df
    dirty_price = np.sum(pv, axis=1)

    if accrued_interests is None:
        # Elapsed fraction of current coupon period
        elapsed_yrs = np.where(freq == 0, 0.0, np.maximum(step - first_cf_yrs, 0.0))
        ai = np.where(freq == 0, 0.0, period_coupon * np.clip(elapsed_yrs / step, 0.0, 1.0))
    else:
        ai = np.asarray(accrued_interests, dtype=np.float64)

    clean_price = dirty_price - ai
    mac_dur = np.sum(tau * pv, axis=1) / np.maximum(dirty_price, 1e-12)
    mod_dur = mac_dur / base
    dv01 = dirty_price * mod_dur * 1e-4
    convexity = np.sum(tau * (tau + step[:, None]) * pv, axis=1) / (
        np.maximum(dirty_price, 1e-12) * base * base
    )

    return {
        "clean_price": clean_price,
        "dirty_price": dirty_price,
        "accrued_interest": ai,
        "macaulay_duration": mac_dur,
        "modified_duration": mod_dur,
        "dv01": dv01,
        "convexity": convexity,
        "undiscounted_cash_flows": np.sum(cf, axis=1),
    }


def ytm_from_clean_price_vectorized(
    clean_prices: np.ndarray | Sequence[float],
    years_to_maturity: np.ndarray | Sequence[float],
    coupon_rates: np.ndarray | Sequence[float],
    frequencies: np.ndarray | Sequence[int],
    face_values: np.ndarray | Sequence[float] | float = 100.0,
    accrued_interests: np.ndarray | Sequence[float] | None = None,
    max_iter: int = 30,
) -> np.ndarray:
    """Vectorized Newton-Raphson solver mapping Clean Prices back to YTM."""
    cp = np.asarray(clean_prices, dtype=np.float64)
    t_mat = np.asarray(years_to_maturity, dtype=np.float64)
    c = np.asarray(coupon_rates, dtype=np.float64)
    freq = np.asarray(frequencies, dtype=np.int64)
    face = np.broadcast_to(np.asarray(face_values, dtype=np.float64), cp.shape)

    comp_freq = np.where(freq == 0, 2, freq).astype(np.float64)
    n_periods = np.maximum(np.ceil(t_mat * comp_freq - 1e-12).astype(np.int64), 1)
    max_periods = int(np.max(n_periods))
    step = 1.0 / comp_freq
    first_cf_yrs = t_mat - (n_periods - 1) * step

    k_idx = np.arange(max_periods, dtype=np.float64)[None, :]
    mask = k_idx < n_periods[:, None]
    tau = np.where(mask, np.maximum(first_cf_yrs[:, None] + k_idx * step[:, None], 0.0), 0.0)

    period_coupon = np.where(freq == 0, 0.0, face * c / np.maximum(freq, 1))
    cf = np.where(mask, period_coupon[:, None], 0.0)
    cf[np.arange(cp.shape[0]), n_periods - 1] += face

    if accrued_interests is None:
        elapsed_yrs = np.where(freq == 0, 0.0, np.maximum(step - first_cf_yrs, 0.0))
        ai = np.where(freq == 0, 0.0, period_coupon * np.clip(elapsed_yrs / step, 0.0, 1.0))
    else:
        ai = np.asarray(accrued_interests, dtype=np.float64)

    target_dirty = np.maximum(cp + ai, 1e-6)
    y = np.clip(c * face / target_dirty, 0.01, 1.0)
    low = -comp_freq + 1e-3
    high = np.full_like(y, 10.0)

    for _ in range(max_iter):
        base = np.maximum(1.0 + y / comp_freq, 1e-6)
        df = np.where(mask, np.power(base[:, None], -comp_freq[:, None] * tau), 0.0)
        pv = cf * df
        p = np.sum(pv, axis=1)
        diff = p - target_dirty
        if np.max(np.abs(diff)) < 1e-8:
            break
        dp = -np.sum(tau * pv, axis=1) / base
        low = np.where(diff > 0, np.maximum(low, y), low)
        high = np.where(diff < 0, np.minimum(high, y), high)
        step_newton = np.where(np.abs(dp) > 1e-14, y - diff / dp, 0.5 * (low + high))
        in_bracket = (step_newton > low) & (step_newton < high)
        y = np.where(in_bracket, step_newton, 0.5 * (low + high))

    return y


def exact_batch_pricing_analytics(
    ytms: np.ndarray | Sequence[float],
    settlement_dates: Iterable[date | datetime | str],
    maturity_dates: Iterable[date | datetime | str],
    coupon_rates: np.ndarray | Sequence[float],
    frequencies: np.ndarray | Sequence[int],
    day_counts: Iterable[str | DayCountConvention],
    face_values: np.ndarray | Sequence[float] | float = 100.0,
) -> dict[str, np.ndarray]:
    """Compute exact schedule-based valuation for a batch of instruments."""
    ytm_arr = np.asarray(ytms, dtype=np.float64)
    c_arr = np.asarray(coupon_rates, dtype=np.float64)
    f_arr = np.asarray(frequencies, dtype=np.int64)
    face_arr = np.broadcast_to(np.asarray(face_values, dtype=np.float64), ytm_arr.shape)

    n = len(ytm_arr)
    out = {
        "clean_price": np.empty(n, dtype=np.float64),
        "dirty_price": np.empty(n, dtype=np.float64),
        "accrued_interest": np.empty(n, dtype=np.float64),
        "macaulay_duration": np.empty(n, dtype=np.float64),
        "modified_duration": np.empty(n, dtype=np.float64),
        "dv01": np.empty(n, dtype=np.float64),
        "convexity": np.empty(n, dtype=np.float64),
        "undiscounted_cash_flows": np.empty(n, dtype=np.float64),
        "years_to_maturity": np.empty(n, dtype=np.float64),
    }

    for i, (settle, mat, dc) in enumerate(zip(settlement_dates, maturity_dates, day_counts)):
        res = price_bond_from_yield(
            ytm=float(ytm_arr[i]),
            settlement_date=settle,
            maturity_date=mat,
            coupon_rate=float(c_arr[i]),
            frequency=int(f_arr[i]),
            face_value=float(face_arr[i]),
            day_count=dc,
        )
        out["clean_price"][i] = res.clean_price
        out["dirty_price"][i] = res.dirty_price
        out["accrued_interest"][i] = res.accrued_interest
        out["macaulay_duration"][i] = res.macaulay_duration
        out["modified_duration"][i] = res.modified_duration
        out["dv01"][i] = res.dv01
        out["convexity"][i] = res.convexity
        out["undiscounted_cash_flows"][i] = res.undiscounted_cash_flows
        out["years_to_maturity"][i] = res.years_to_maturity

    return out
