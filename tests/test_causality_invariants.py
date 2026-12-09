"""Prefix-invariance (zero look-ahead) audit across the public API (issue #74, part 1).

Every public name in ``polars_anta.__all__`` must be either

* tested here for causality: its output on rows at or before ``T_STAR`` must not change when
  every row after ``T_STAR`` is replaced by extreme shocks, nor when those rows are removed; or
* listed in one of the reviewed dictionaries below, with the reason it is exempt.

A public function in neither place fails ``test_every_public_name_is_audited_or_exempt``, so a
new function cannot skip the audit silently.

The panel is date-major (all tickers for date 0, then date 1, ...). With that order, an output
that depends only on earlier rows is causal in time whatever its grouping, so one check covers
per-ticker indicators (evaluated with ``.over("ticker")``) and cross-sectional operators
(evaluated with ``over="date"``) alike. Isolation between tickers, permutation equivariance and
namespace parity are separate invariants (parts 2-4 of the issue) and are not tested here.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

import numpy as np
import polars as pl
import pytest

import polars_anta as pa

N_DATES, N_TICKERS, T_STAR = 120, 4, 80
TOL = 1e-12

# Intentionally non-causal: the output at t uses data after t by design.
FORWARD_LOOKING_ALLOWLIST: dict[str, str] = {
    "forward_returns": "returns from t to t + p",
    "triple_barrier_labels": "label is decided by the price path after t",
    "trend_scanning_labels": "label is fitted on the window after t",
    "label_end_times": "maps each row to the end time of its forward-looking label",
    "sample_uniqueness": "weights overlap of forward-looking label spans",
    "information_coefficient": "evaluation: correlates the factor with realized forward returns",
    "ic_summary": "evaluation against realized forward returns",
    "ic_decay": "evaluation against forward returns at several horizons",
    "ic_matrix": "evaluation against realized forward returns",
    "quantile_analysis": "evaluation against realized forward returns",
    "long_short_returns": "evaluation against realized forward returns",
    "analyze_alpha": "evaluation against realized forward returns",
    "estimate_capacity": "evaluation: net Sharpe of the analyze_alpha book over the whole period",
    "marginal_alpha_report": "evaluation against realized forward returns",
    "falsify_factors": "evaluation against realized forward returns",
    "parameter_sweep": "in-sample comparison of whole-period backtests",
    "sweep_robustness": "in-sample comparison of whole-period backtests",
    "extract_trades": "a round trip open at t is completed by later bars",
    "stitch_futures_roll": "default back_adjust shifts earlier prices by later roll gaps",
}

# Causal except for named struct fields, which are tested as exempt and the rest audited.
FORWARD_LOOKING_FIELDS: dict[str, dict[str, str]] = {
    "ichimoku": {
        "chikou_span": "close shifted back by `displacement` (charting convention); "
        "the value at t is the close at t + displacement",
    },
}

# One number, matrix or report for the whole sample: prefix invariance is not defined.
FULL_SAMPLE_STATISTICS: dict[str, str] = {
    name: "full-sample statistic"
    for name in (
        "sharpe_ratio",
        "sortino_ratio",
        "calmar_ratio",
        "profit_factor",
        "win_rate",
        "value_at_risk",
        "conditional_var",
        "omega_ratio",
        "tail_ratio",
        "probabilistic_sharpe_ratio",
        "deflated_sharpe_ratio",
        "max_drawdown",
        "sample_covariance",
        "exponential_covariance",
        "ledoit_wolf_shrinkage",
        "marchenko_pastur_denoise",
        "nonlinear_shrinkage_qis",
        "hierarchical_risk_parity",
        "equal_risk_parity",
        "collinearity_summary",
        "validate_ohlcv",
        "compare_strategies",
        "breakeven_cost",
        "breakeven_cost_from_backtest",
        "bootstrap_test",
        "romano_wolf",
        "spa_test",
        "pbo_cscv",
        "oos_r2",
        "clark_west_test",
        "diebold_mariano_test",
        "cusum_mean_test",
        "estimate_factor_risk_model",
    )
}

# No time index: maths utilities, result containers and CV splitters.
NOT_TIME_INDEXED: dict[str, str] = {
    name: "no time index"
    for name in (
        "lowdin_matrix",
        "nearest_spd",
        "project_simplex",
        "project_box_simplex",
        "prox_l1_shifted",
        "solve_fista",
        "stationary_bootstrap_indices",
        "adjust_pvalues",
        "empirical_bayes_shrinkage",
        "AlphaDiagnosticReport",
        "CapacityReport",
        "FactorRiskModel",
        "OptimizationResult",
        "WalkForwardAllocationResult",
        "BacktestResult",
        "CPCV",
        "CPCVSplit",
        "FalsificationResult",
    )
}

# Panel column fed to each required argument name of an expression function.
ARGUMENT_COLUMNS: dict[str, object] = {
    "close": "close",
    "open": "open",
    "open_": "open",
    "high": "high",
    "low": "low",
    "volume": "volume",
    "returns": "ret",
    "returns_or_equity": "ret",
    "expr": "close",
    "x": "close",
    "y": "ret",
    "a": "close",
    "b": "ret",
    "v": "close",
    "data": "close",
    "spread": "ret",
    "asset_returns": "ret",
    "benchmark_returns": "bench",
    "asset": "close",
    "benchmark": "spot",
    "by": "sector",
    "factors": ["volume"],
    "bid_price": "bid",
    "bid_size": "bid_size",
    "ask_price": "ask",
    "ask_size": "ask_size",
    "futures_close": "close",
    "spot_close": "spot",
    "open_interest": "oi",
    "entries": "entry",
    "exits": "exit",
}


def make_panel(shocked: bool) -> pl.DataFrame:
    rng = np.random.default_rng(74)
    ret = rng.normal(0.0, 0.02, (N_DATES, N_TICKERS))
    bench = rng.normal(0.0, 0.01, (N_DATES, 1)).repeat(N_TICKERS, axis=1)
    volume = np.linspace(1e5, 2e5, N_DATES)[:, None] * (1 + 0.1 * np.arange(N_TICKERS))
    close = 100 * np.exp(ret.cumsum(axis=0))
    if shocked:
        future = slice(T_STAR, None)
        swing = np.where(np.arange(N_DATES - T_STAR) % 2 == 0, 50.0, 0.01)[:, None]
        close[future] *= swing
        volume[future] *= 1000
        ret[future] = 5.0
        bench[future] = -3.0
    flat = {
        "date": np.repeat(np.arange(N_DATES), N_TICKERS),
        "ticker": np.tile([f"T{k}" for k in range(N_TICKERS)], N_DATES),
        "sector": np.tile(["A", "A", "B", "B"], N_DATES),
        "open": close * 0.997,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": volume,
        "ret": ret,
        "bench": bench,
        "spot": close * 0.995,
        "bid": close * 0.999,
        "ask": close * 1.001,
        "bid_size": volume / 10,
        "ask_size": volume / 12,
        "oi": volume * 3,
    }
    frame = pl.DataFrame({k: np.asarray(v).ravel() for k, v in flat.items()})
    return frame.with_columns(
        (pl.col("ret") > 0.01).alias("entry"),
        (pl.col("ret") < -0.01).alias("exit"),
        pl.col("ret").sign().alias("signal"),
        pl.col("volume").log().alias("log_volume"),
    )


PANEL, SHOCKED = make_panel(False), make_panel(True)
TRUNCATED = PANEL.filter(pl.col("date") < T_STAR)


def as_matrix(values: pl.Series | pl.DataFrame, drop: set[str] = frozenset()) -> np.ndarray:
    if isinstance(values, pl.Series) and values.dtype == pl.Struct:
        values = values.struct.unnest()
    if isinstance(values, pl.DataFrame):
        values = values.select([c for c in values.columns if c not in drop])
        return values.cast(pl.Float64).to_numpy()
    return values.cast(pl.Float64).to_numpy().reshape(-1, 1)


def assert_prefix_equal(full: np.ndarray, other: np.ndarray, name: str) -> None:
    np.testing.assert_allclose(
        other,
        full,
        rtol=TOL,
        atol=TOL,
        equal_nan=True,
        err_msg=f"{name}: output at t <= T_STAR changed",
    )


def over_column(func: Callable[..., object]) -> str:
    """Which column an ``over`` argument groups by, read from its docstring."""
    doc = (func.__doc__ or "").lower()
    line = next((ln for ln in doc.splitlines() if ":param over:" in ln), None)
    if line is None:  # undocumented `over`: decide from the summary
        return "date" if "cross-sectional" in doc else "ticker"
    return "date" if any(w in line for w in ("cross", "timestamp", "date")) else "ticker"


def expression_functions() -> list[str]:
    exempt = FORWARD_LOOKING_ALLOWLIST | FULL_SAMPLE_STATISTICS | NOT_TIME_INDEXED
    names = []
    for name in pa.__all__:
        obj = getattr(pa, name)
        if name in exempt or inspect.isclass(obj):
            continue
        if "Expr" in str(inspect.signature(obj).return_annotation):
            names.append(name)
    return names


def build_expression(name: str) -> pl.Expr:
    func = getattr(pa, name)
    params = inspect.signature(func).parameters
    kwargs: dict[str, object] = {
        p.name: ARGUMENT_COLUMNS[p.name]
        for p in params.values()
        if p.default is inspect.Parameter.empty
    }
    if "over" in params:
        kwargs["over"] = over_column(func)
        return func(**kwargs)
    return func(**kwargs).over("ticker")


def check_expression(expr: pl.Expr, name: str, drop: set[str] = frozenset()) -> None:
    mask = (PANEL["date"] < T_STAR).to_numpy()
    full = as_matrix(PANEL.with_columns(expr.alias("_out"))["_out"], drop)[mask]
    assert_prefix_equal(
        full, as_matrix(SHOCKED.with_columns(expr.alias("_out"))["_out"], drop)[mask], name
    )
    assert_prefix_equal(
        full, as_matrix(TRUNCATED.with_columns(expr.alias("_out"))["_out"], drop), name
    )


@pytest.mark.parametrize("name", expression_functions())
def test_expression_output_up_to_t_star_ignores_later_rows(name: str) -> None:
    check_expression(build_expression(name), name, set(FORWARD_LOOKING_FIELDS.get(name, {})))


def prefix_rows(frame: pl.DataFrame, columns: list[str]) -> np.ndarray:
    return as_matrix(frame.filter(pl.col("date") < T_STAR).sort("date", "ticker").select(columns))


FRAME_CASES: dict[str, tuple[Callable[[pl.DataFrame], pl.DataFrame], list[str]]] = {
    "factor_turnover": (
        lambda df: pa.factor_turnover(df, "ret", time_col="date").with_columns(
            pl.lit("all").alias("ticker")
        ),
        ["rank_autocorr", "turnover"],
    ),
    "neutralize_panel": (
        lambda df: pa.neutralize_panel(
            df, ["ret"], time_col="date", risk_cols=["log_volume"], group_col="sector"
        ),
        ["ret_neut"],
    ),
    "orthogonalize_panel": (
        lambda df: pa.orthogonalize_panel(df, ["ret", "log_volume"], time_col="date"),
        ["ret_ortho", "log_volume_ortho"],
    ),
    "vectorized_backtest": (
        lambda df: (
            pa.vectorized_backtest(
                df, signal="signal", group_by="ticker", time_col="date", aggregate_portfolio=False
            ).data
        ),
        ["position", "net_return", "equity_curve", "drawdown"],
    ),
    "resample_ohlcv": (
        # 5-day bars align to the epoch; T_STAR is a multiple of 5, so no bar straddles the cut.
        lambda df: pa.resample_ohlcv(
            df.with_columns(
                (pl.datetime(1970, 1, 1) + pl.duration(days=pl.col("date"))).alias("timestamp")
            ),
            every="5d",
            group_by="ticker",
        ).with_columns(
            (pl.col("timestamp") - pl.datetime(1970, 1, 1)).dt.total_days().alias("date")
        ),
        ["open", "high", "low", "close", "volume"],
    ),
}


def with_days(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        (pl.datetime(1970, 1, 1) + pl.duration(days=pl.col("date"))).alias("timestamp")
    )


def bars(
    build: Callable[..., pl.DataFrame], threshold: float
) -> Callable[[pl.DataFrame], pl.DataFrame]:
    # label="right" stamps each bar with its last observation, so a bar that straddles the
    # cut carries a date >= T_STAR and is excluded from the comparison.
    return lambda df: build(with_days(df), threshold=threshold, group_by="ticker").with_columns(
        (pl.col("timestamp") - pl.datetime(1970, 1, 1)).dt.total_days().alias("date")
    )


# Information-driven bars: the last bar of a truncated panel is partial by construction, so
# only the shocked panel is compared.
BAR_CASES: dict[str, tuple[Callable[[pl.DataFrame], pl.DataFrame], list[str]]] = {
    "resample_volume_bars": (bars(pa.resample_volume_bars, 1e6), ["open", "close", "volume"]),
    "resample_dollar_bars": (
        bars(pa.resample_dollar_bars, 1e8),
        ["open", "close", "dollar_volume"],
    ),
    "resample_imbalance_bars": (
        bars(pa.resample_imbalance_bars, 5e5),
        ["open", "close", "imbalance"],
    ),
}


# Volume and dollar bars assign a row to bar floor(cumulative / threshold), so the row that
# crosses the threshold opens the next bar: each bar is closed by a later row but stamped with
# its own last row (issue #80). Strict, so the fix flips these to failures.
BAR_LOOK_AHEAD = pytest.mark.xfail(
    strict=True, reason="bar is closed by the following row (one-bar look-ahead in the stamp)"
)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=BAR_LOOK_AHEAD)
        if name in ("resample_volume_bars", "resample_dollar_bars")
        else name
        for name in sorted(BAR_CASES)
    ],
)
def test_completed_bars_before_t_star_ignore_later_rows(name: str) -> None:
    run, columns = BAR_CASES[name]
    full = prefix_rows(run(PANEL), columns)
    assert full.shape[0] > N_TICKERS, "threshold too large: no completed bars to compare"
    assert_prefix_equal(full, prefix_rows(run(SHOCKED), columns), name)


@pytest.mark.parametrize("name", sorted(FRAME_CASES))
def test_frame_output_up_to_t_star_ignores_later_rows(name: str) -> None:
    run, columns = FRAME_CASES[name]
    full = prefix_rows(run(PANEL), columns)
    assert_prefix_equal(full, prefix_rows(run(SHOCKED), columns), name)
    assert_prefix_equal(full, prefix_rows(run(TRUNCATED), columns), name)


def test_walkforward_weights_up_to_t_star_ignore_later_labels() -> None:
    # Mirrors benchmarks/alpha_engineering_validation.py: labels whose horizon crosses the cut
    # are unknown live, so they are blanked before re-running on the truncated panel.
    horizon = 5
    labelled = pa.forward_returns(PANEL, periods=(horizon,), group_by="ticker", prefix="fwd_")
    settings = dict(
        factor_cols=["ret", "log_volume"],
        return_col=f"fwd_{horizon}",
        time_col="date",
        lookback=15,
        horizon=horizon,
    )
    full = pa.combine_alphas_walkforward(labelled, **settings).weights_history
    live_input = labelled.filter(pl.col("date") < T_STAR).with_columns(
        pl.when(pl.col("date") >= T_STAR - horizon - 1)
        .then(None)
        .otherwise(pl.col(f"fwd_{horizon}"))
        .alias(f"fwd_{horizon}")
    )
    live = pa.combine_alphas_walkforward(live_input, **settings).weights_history
    weights = [c for c in full.columns if c.startswith("w_")]
    assert_prefix_equal(
        as_matrix(full.filter(pl.col("date") < T_STAR).select(weights)),
        as_matrix(live.select(weights)),
        "combine_alphas_walkforward",
    )


def test_every_public_name_is_audited_or_exempt() -> None:
    audited = set(expression_functions()) | set(FRAME_CASES) | set(BAR_CASES)
    audited.add("combine_alphas_walkforward")
    exempt = FORWARD_LOOKING_ALLOWLIST | FULL_SAMPLE_STATISTICS | NOT_TIME_INDEXED
    assert set(pa.__all__) - audited - set(exempt) == set()
    assert set(exempt) | set(FORWARD_LOOKING_FIELDS) <= set(pa.__all__), "stale exemption"
    assert not set(exempt) & audited


def test_one_bar_look_ahead_is_caught() -> None:
    with pytest.raises(AssertionError, match="changed"):
        check_expression(pl.col("close").shift(-1).over("ticker"), "injected look-ahead")


def test_full_sample_normalisation_is_caught() -> None:
    with pytest.raises(AssertionError, match="changed"):
        check_expression(pl.col("close") / pl.col("close").max().over("ticker"), "full-sample max")


def test_causal_expression_passes() -> None:
    check_expression(pl.col("close").rolling_mean(5).over("ticker"), "rolling mean")
