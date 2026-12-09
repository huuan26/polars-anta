"""Barra-style cross-sectional factor risk model (pure Polars + NumPy)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from .covariance import ledoit_wolf_shrinkage, nearest_spd

__all__ = ["FactorRiskModel", "estimate_factor_risk_model"]

_MARKET = "market"


@dataclass(frozen=True)
class FactorRiskModel:
    """Fitted cross-sectional factor risk model.

    All risk figures are per period, in the units of the return column.

    - ``factor_returns``: one row per date with the estimated return of every factor. An industry
      with no estimation rows on a date has a null return there.
    - ``specific_returns``: the residual ``u = r - B f`` of every estimation row.
    - ``factor_covariance``: ``(K, K)`` covariance of the factor returns, ordered as
      ``factor_names``.
    - ``exposures``: the factor exposures of each asset on the last date, which forecast the next
      period's risk.
    - ``specific_variance``: the shrunk specific variance of each asset in ``exposures`` that has at
      least two specific returns.
    """

    factor_names: list[str]
    factor_returns: pl.DataFrame
    specific_returns: pl.DataFrame
    factor_covariance: np.ndarray
    exposures: pl.DataFrame
    specific_variance: pl.DataFrame
    asset_col: str

    def asset_covariance(self) -> tuple[list[str], np.ndarray]:
        """Return the assets and their structured covariance ``B F B' + D``.

        Only assets with both last-date exposures and a specific variance are included.
        """
        joined = self.exposures.join(self.specific_variance, on=self.asset_col, how="inner").sort(
            self.asset_col
        )
        b = joined.select(self.factor_names).to_numpy().astype(np.float64)
        d = joined["specific_variance"].to_numpy().astype(np.float64)
        cov = b @ self.factor_covariance @ b.T + np.diag(d)
        return joined[self.asset_col].to_list(), 0.5 * (cov + cov.T)


def _decay_weights(n: int, half_life: float) -> np.ndarray:
    """Normalized exponential weights, the newest observation last."""
    decay = np.exp(-np.log(2.0) / half_life)
    weights = np.power(decay, np.arange(n - 1, -1, -1, dtype=np.float64))
    return weights / weights.sum()


def _newey_west_covariance(f: np.ndarray, half_life: float, lags: int) -> np.ndarray:
    """Exponentially weighted covariance with Bartlett-weighted autocovariances up to ``lags``."""
    w = _decay_weights(f.shape[0], half_life)
    centered = f - (w[:, None] * f).sum(axis=0)
    denom = 1.0 - float(np.sum(w * w))
    cov = (centered.T * w) @ centered
    for lag in range(1, lags + 1):
        # Weight each product by its later observation's weight.
        gamma = (centered[lag:].T * w[lag:]) @ centered[:-lag]
        cov += (1.0 - lag / (lags + 1.0)) * (gamma + gamma.T)
    if denom > 1e-12:
        cov /= denom
    return 0.5 * (cov + cov.T)


def estimate_factor_risk_model(
    df: pl.DataFrame | pl.LazyFrame,
    return_col: str,
    style_cols: Sequence[str] = (),
    industry_col: str | None = None,
    time_col: str = "date",
    asset_col: str = "ticker",
    weights_col: str | None = None,
    factor_half_life: float = 90.0,
    newey_west_lags: int = 2,
    shrink_factor_covariance: bool = True,
    specific_half_life: float = 42.0,
    specific_shrinkage: float = 0.1,
    eps: float = 1e-12,
) -> FactorRiskModel:
    """Estimate a Barra-style cross-sectional factor risk model.

    At each date ``t`` the asset returns are regressed on the exposures each asset had at its
    previous row (``t - 1``), so no exposure, industry or weight from ``t`` explains the return of
    ``t``:

    ``r_t = market_t + B_ind,t-1 f_ind,t + B_style,t-1 f_style,t + u_t``

    by weighted least squares with weights ``w_t-1`` (e.g. ``sqrt(market cap)`` from ``weights_col``;
    equal weights if ``None``). The market intercept and the industry dummies are collinear, so the
    industry returns are identified by the constraint ``sum_k c_k f_ind,k = 0``, where ``c_k`` is the
    total regression weight of industry ``k`` on that date. The market factor is then the weighted
    market return net of style effects. The residual satisfies ``R' X' W u = 0`` for the constrained
    design ``X R``.

    The factor covariance is an exponentially weighted (``factor_half_life``) Newey-West estimate
    with ``newey_west_lags`` Bartlett-weighted lags. With ``shrink_factor_covariance`` it is shrunk
    toward its constant-correlation target by the Ledoit-Wolf intensity estimated on the factor
    returns. Industries absent on a date contribute a zero return there to the covariance.

    The specific variance of each asset is the exponentially weighted (``specific_half_life``)
    variance of its specific returns, with Bayesian shrinkage of its volatility toward the
    weighted cross-sectional mean (Barra USE4 form, one group):
    ``v = q |s - s_bar| / (D + q |s - s_bar|)``, ``s' = v s_bar + (1 - v) s``, where ``q`` is
    ``specific_shrinkage`` and ``D`` the cross-sectional dispersion of ``s``.

    :param df: Long panel with one row per ``(time_col, asset_col)``.
    :param return_col: Asset return realized over the period ending at each row's date.
    :param style_cols: Standardized style exposures, as known at each row's date.
    :param industry_col: Industry label, as known at each row's date. ``None`` fits no industries.
    :param weights_col: Positive regression weights, as known at each row's date.
    :param factor_half_life: Half-life in periods of the factor covariance weights.
    :param newey_west_lags: Number of Newey-West autocovariance lags (``0`` for none).
    :param shrink_factor_covariance: Apply Ledoit-Wolf shrinkage to the factor covariance.
    :param specific_half_life: Half-life in periods of the specific variance weights.
    :param specific_shrinkage: Bayesian shrinkage strength ``q`` in ``[0, 1]`` (``0`` for none).
    :param eps: Smallest eigenvalue of the factor covariance after the SPD projection.
    :return: A :class:`FactorRiskModel`.
    """
    styles = list(style_cols)
    if industry_col is None and not styles:
        raise ValueError("Provide style_cols, industry_col, or both")
    for name, value in (
        ("factor_half_life", factor_half_life),
        ("specific_half_life", specific_half_life),
    ):
        if not (np.isfinite(value) and value > 0.0):
            raise ValueError(f"{name} must be a positive finite number")
    if newey_west_lags < 0:
        raise ValueError("newey_west_lags must be non-negative")
    if not 0.0 <= specific_shrinkage <= 1.0:
        raise ValueError("specific_shrinkage must lie in [0, 1]")
    reserved = {_MARKET, "_anta_w", "_anta_ind"}
    if reserved & {*styles, return_col, time_col, asset_col}:
        raise ValueError(f"Column names {sorted(reserved)} are reserved")

    frame = df.collect() if isinstance(df, pl.LazyFrame) else df
    cols = [time_col, asset_col, return_col, *styles]
    cols += [c for c in (industry_col, weights_col) if c is not None]
    frame = frame.select(list(dict.fromkeys(cols))).sort(asset_col, time_col)
    if frame.select(pl.struct([asset_col, time_col]).is_duplicated().any()).item():
        raise ValueError(f"rows must be unique per ({asset_col!r}, {time_col!r}); found duplicates")

    weight_expr = pl.col(weights_col).cast(pl.Float64) if weights_col else pl.lit(1.0)
    current = frame.with_columns(
        weight_expr.alias("_anta_w"),
        *[pl.col(s).cast(pl.Float64) for s in styles],
        *([pl.col(industry_col).cast(pl.String).alias("_anta_ind")] if industry_col else []),
    )
    lagged_cols = ["_anta_w", *styles, *(["_anta_ind"] if industry_col else [])]
    est = current.with_columns(
        pl.col(return_col).cast(pl.Float64),
        *[pl.col(c).shift(1).over(asset_col) for c in lagged_cols],
    )
    valid = (
        pl.col(return_col).is_finite()
        & pl.col("_anta_w").is_finite()
        & (pl.col("_anta_w") > 0.0)
        & pl.all_horizontal([pl.col(s).is_finite() for s in styles] or [pl.lit(True)])
    )
    if industry_col:
        valid = valid & pl.col("_anta_ind").is_not_null()
    est = est.filter(valid.fill_null(False))
    if est.height == 0:
        raise ValueError("No usable estimation rows: each asset needs a prior row with exposures")

    industries = sorted(est["_anta_ind"].unique().to_list()) if industry_col else []
    ind_names = [f"{industry_col}_{v}" for v in industries]
    factors = [_MARKET, *ind_names, *styles]
    if len(set(factors)) != len(factors):
        raise ValueError("Factor names collide; rename the style columns or industries")
    est = est.with_columns(
        pl.lit(1.0).alias(_MARKET),
        *[
            (pl.col("_anta_ind") == v).cast(pl.Float64).alias(n)
            for v, n in zip(industries, ind_names, strict=True)
        ],
    )

    # Normal equations per date as Polars group sums; one batched solve over dates.
    k = len(factors)
    pairs = [(a, b) for a in range(k) for b in range(a, k)]
    sums = (
        est.group_by(time_col)
        .agg(
            *[
                (pl.col("_anta_w") * pl.col(factors[a]) * pl.col(factors[b]))
                .sum()
                .alias(f"xx{a}_{b}")
                for a, b in pairs
            ],
            *[
                (pl.col("_anta_w") * pl.col(f) * pl.col(return_col)).sum().alias(f"xy{a}")
                for a, f in enumerate(factors)
            ],
        )
        .sort(time_col)
    )
    n_dates = sums.height
    if n_dates < 2:
        raise ValueError("At least 2 estimation dates are required for the factor covariance")
    xtwx = np.zeros((n_dates, k, k))
    for a, b in pairs:
        xtwx[:, a, b] = xtwx[:, b, a] = sums[f"xx{a}_{b}"].to_numpy()
    xtwy = np.column_stack([sums[f"xy{a}"].to_numpy() for a in range(k)])
    # Divide by each date's total weight (the market diagonal) so the pinned 1.0 of an absent
    # industry is on the same scale as the rest for pinv's rcond; the solution is unchanged.
    total = xtwx[:, 0, 0]
    xtwx = xtwx / total[:, None, None]
    xtwy = xtwy / total[:, None]

    n_ind = len(ind_names)
    ind_slice = slice(1, 1 + n_ind)
    present = np.zeros((n_dates, k), dtype=bool)
    present[:, 0] = True
    present[:, 1 + n_ind :] = True
    if n_ind:
        # An industry's total weight is its diagonal entry, since its dummy is 0/1.
        caps = np.diagonal(xtwx, axis1=1, axis2=2)[:, ind_slice]
        present[:, ind_slice] = caps > 0.0
        kkt = np.zeros((n_dates, k + 1, k + 1))
        kkt[:, :k, :k] = xtwx
        kkt[:, k, ind_slice] = caps
        kkt[:, ind_slice, k] = caps
        rhs = np.concatenate([xtwy, np.zeros((n_dates, 1))], axis=1)
    else:
        kkt, rhs = xtwx.copy(), xtwy
    # An absent industry has a zero row and column: pin its return to 0 to keep the system square.
    absent = ~present
    idx = np.nonzero(absent)
    kkt[idx[0], idx[1], idx[1]] = 1.0
    solution = np.einsum("tij,tj->ti", np.linalg.pinv(kkt), rhs)
    f = solution[:, :k]

    factor_returns = sums.select(time_col).with_columns(
        *[
            pl.Series(name, np.where(present[:, j], f[:, j], np.nan)).fill_nan(None)
            for j, name in enumerate(factors)
        ]
    )
    fitted = pl.sum_horizontal([pl.col(name) * pl.col(f"_anta_f_{name}") for name in factors])
    specific = (
        est.join(
            factor_returns.select(
                time_col, *[pl.col(n).fill_null(0.0).alias(f"_anta_f_{n}") for n in factors]
            ),
            on=time_col,
        )
        .with_columns((pl.col(return_col) - fitted).alias("specific_return"))
        .select(time_col, asset_col, "specific_return")
        .sort(time_col, asset_col)
    )

    # Factor covariance.
    f_obs = np.where(present, f, 0.0)
    cov = _newey_west_covariance(f_obs, factor_half_life, min(newey_west_lags, n_dates - 1))
    if shrink_factor_covariance and k > 1 and n_dates >= 4:
        _, delta = ledoit_wolf_shrinkage(f_obs, target="constant_correlation")
        sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        outer = np.outer(sd, sd)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.where(outer > 0.0, cov / outer, 0.0)
        r_bar = (corr.sum() - np.trace(corr)) / (k * (k - 1))
        target = r_bar * outer
        np.fill_diagonal(target, np.diag(cov))
        cov = delta * target + (1.0 - delta) * cov
    factor_covariance = nearest_spd(cov, eps=eps)

    # Exposures on the last date forecast the next period.
    last = frame[time_col].max()
    exposures = current.filter(pl.col(time_col) == last).with_columns(
        pl.lit(1.0).alias(_MARKET),
        *[
            (pl.col("_anta_ind") == v).cast(pl.Float64).alias(n)
            for v, n in zip(industries, ind_names, strict=True)
        ],
    )
    exp_valid = pl.all_horizontal([pl.col(s).is_finite() for s in styles] or [pl.lit(True)])
    if industry_col:
        # An industry not seen in estimation has no factor: such an asset cannot be modelled.
        exp_valid = exp_valid & pl.col("_anta_ind").is_in(industries)
    exposures = exposures.filter(exp_valid.fill_null(False))
    cap_weights = exposures.select(asset_col, pl.col("_anta_w").alias("_anta_cap"))
    exposures = exposures.select(asset_col, *factors).sort(asset_col)

    # Specific variance: EW variance per asset, then Bayesian shrinkage of the volatility.
    spec_var = (
        specific.group_by(asset_col)
        .agg(
            pl.col("specific_return")
            .sort_by(time_col)
            .ewm_var(half_life=specific_half_life, adjust=True, bias=False)
            .last()
            .alias("_anta_var"),
            pl.len().alias("_anta_n"),
        )
        .filter((pl.col("_anta_n") >= 2) & pl.col("_anta_var").is_finite())
        .join(exposures.select(asset_col), on=asset_col, how="inner")
        .join(cap_weights, on=asset_col, how="left")
        .with_columns(pl.col("_anta_var").clip(lower_bound=0.0).sqrt().alias("_anta_s"))
        .sort(asset_col)
    )
    s = spec_var["_anta_s"].to_numpy().astype(np.float64)
    cap = spec_var["_anta_cap"].fill_null(0.0).to_numpy().astype(np.float64)
    cap = np.where(np.isfinite(cap) & (cap > 0.0), cap, 0.0)
    if s.size and specific_shrinkage > 0.0:
        s_bar = float(np.average(s, weights=cap)) if cap.sum() > 0.0 else float(s.mean())
        gap = np.abs(s - s_bar)
        dispersion = float(np.sqrt(np.mean((s - s_bar) ** 2)))
        denom = dispersion + specific_shrinkage * gap
        v = np.divide(specific_shrinkage * gap, denom, out=np.zeros_like(s), where=denom > 0.0)
        s = v * s_bar + (1.0 - v) * s
    specific_variance = spec_var.select(asset_col).with_columns(
        pl.Series("specific_variance", s * s)
    )

    return FactorRiskModel(
        factor_names=factors,
        factor_returns=factor_returns,
        specific_returns=specific,
        factor_covariance=factor_covariance,
        exposures=exposures,
        specific_variance=specific_variance,
        asset_col=asset_col,
    )
