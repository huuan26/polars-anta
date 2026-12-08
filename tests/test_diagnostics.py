"""Unit, accounting identity, causal sub-universe, and capacity tests for polars_anta.diagnostics."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from polars_anta.diagnostics import (
    _target_sharpe_aum,
    analyze_alpha,
    estimate_capacity,
    marginal_alpha_report,
)


def _build_panel(seed: int = 42, n_days: int = 80, n_tickers: int = 30) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    dates: list[date] = []
    cur = date(2024, 6, 3)
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    frames: list[pl.DataFrame] = []
    for i in range(n_tickers):
        # First 10 tickers are illiquid small-caps; last 20 are liquid large-caps
        is_small = i < 10
        base_vol = 20_000.0 if is_small else 2_500_000.0
        sig = rng.standard_normal(n_days)
        # Planted signal works strongly in small-caps and moderately in large-caps
        alpha_beta = 0.008 if is_small else 0.003
        noise = rng.normal(0.0, 0.015, size=n_days)
        rets = np.zeros(n_days, dtype=np.float64)
        rets[1:] = alpha_beta * sig[:-1] + noise[1:]
        close = 50.0 * np.exp(np.cumsum(rets))
        vol = base_vol * np.exp(rng.normal(0.0, 0.2, size=n_days))
        fwd_1 = np.empty(n_days, dtype=np.float64)
        fwd_1[:-1] = close[1:] / close[:-1] - 1.0
        fwd_1[-1] = np.nan

        frames.append(
            pl.DataFrame(
                {
                    "date": dates,
                    "ticker": [f"TK{i:02d}"] * n_days,
                    "close": close,
                    "volume": vol,
                    "alpha_pos": sig,
                    "alpha_neg": -sig,
                    "fwd_ret_1": fwd_1,
                }
            )
        )
    return pl.concat(frames).sort(["date", "ticker"])


def test_analyze_alpha_breakeven_margin_accounting_identity_and_schemes() -> None:
    """At cost == breakeven_cost_bps, net return and net margin must equal 0.0 to 1e-12."""
    panel = _build_panel(seed=42)

    rep = analyze_alpha(
        panel,
        factor_col="alpha_pos",
        return_col=None,
        close_col="close",
        volume_col="volume",
        asset_col="ticker",
        time_col="date",
        horizon=1,
        signal_lag=1,
        weight_scheme="dollar_neutral",
        one_way_cost_bps=10.0,
    )
    s = rep.summary()
    assert s["ic_mean"] > 0.05
    assert s["gross_sharpe"] > s["net_sharpe"]
    assert np.isclose(s["long_leg_share"] + s["short_leg_share"], 1.0, atol=1e-12)
    assert "Alpha Diagnostic Report: alpha_pos" in rep.report()
    assert rep.period_breakdown.height >= 1
    assert set(rep.period_breakdown["period"].to_list()).issubset({"2024", "2025"})

    # Exact Breakeven Cost Identity (net_return_ann == 0.0 and net_margin_bps == 0.0 at breakeven)
    be_bps = rep.implementability["breakeven_cost_bps"]
    assert be_bps > 0.0
    rep_be = analyze_alpha(
        panel,
        factor_col="alpha_pos",
        return_col=None,
        close_col="close",
        volume_col="volume",
        asset_col="ticker",
        time_col="date",
        horizon=1,
        signal_lag=1,
        weight_scheme="dollar_neutral",
        one_way_cost_bps=be_bps,
    )
    assert np.isclose(rep_be.implementability["net_return_ann"], 0.0, atol=1e-11)
    assert np.isclose(rep_be.implementability["net_margin_bps"], 0.0, atol=1e-11)
    assert np.isclose(rep_be.implementability["net_sharpe"], 0.0, atol=1e-11)

    # Sub-universe liquidity breakdown detects stronger IC in illiquid tier (bucket 1) than tier 3
    assert rep.sub_universe.height == 3
    ic_small = float(rep.sub_universe.filter(pl.col("bucket") == 1)["ic_mean"][0])
    ic_large = float(rep.sub_universe.filter(pl.col("bucket") == 3)["ic_mean"][0])
    assert ic_small > ic_large > 0.0

    # Negative-IC factor orientation + quantile_spread & long_only weight schemes
    for scheme in ("long_only", "quantile_spread"):
        rep_neg = analyze_alpha(
            panel.lazy(),
            factor_col="alpha_neg",
            return_col="fwd_ret_1",
            weight_scheme=scheme,  # type: ignore[arg-type]
            horizon=2,
        )
        assert rep_neg.ic_stats["ic_mean"] < -0.05
        assert np.isclose(
            rep_neg.implementability["long_leg_share"]
            + rep_neg.implementability["short_leg_share"],
            1.0,
            atol=1e-12,
        )


def test_analyze_alpha_causal_adv_sub_universe_invariance_and_factor_only_mode() -> None:
    """Future volume/price shocks after t_cut must have zero effect on past ADV sub-universe."""
    panel = _build_panel(seed=101, n_days=50, n_tickers=24)
    all_dates = panel.select("date").unique().sort("date")["date"].to_list()
    t_cut = all_dates[34]

    # Mutate volume and close wildly on dates > t_cut
    corrupted = panel.with_columns(
        pl.when(pl.col("date") > t_cut)
        .then(pl.col("volume") * 1e7)
        .otherwise(pl.col("volume"))
        .alias("volume"),
        pl.when(pl.col("date") > t_cut)
        .then(pl.col("close") * 50.0)
        .otherwise(pl.col("close"))
        .alias("close"),
    )

    rep_clean = analyze_alpha(
        panel.filter(pl.col("date") <= t_cut),
        factor_col="alpha_pos",
        return_col="fwd_ret_1",
    )
    rep_corrupt_prefix = analyze_alpha(
        corrupted.filter(pl.col("date") <= t_cut),
        factor_col="alpha_pos",
        return_col="fwd_ret_1",
    )
    np.testing.assert_allclose(
        rep_clean.sub_universe["ic_mean"].to_numpy(),
        rep_corrupt_prefix.sub_universe["ic_mean"].to_numpy(),
        atol=1e-13,
    )

    # Factor-only mode (no close/volume columns, integer time_col)
    slim = panel.with_columns(pl.col("date").rank("dense").cast(pl.Int32).alias("step")).select(
        ["step", "ticker", "alpha_pos", "fwd_ret_1"]
    )
    rep_slim = analyze_alpha(
        slim,
        factor_col="alpha_pos",
        return_col="fwd_ret_1",
        time_col="step",
        asset_col="ticker",
        volume_col=None,
    )
    assert rep_slim.sub_universe.height == 0
    assert rep_slim.period_breakdown.height >= 1
    assert math.isnan(rep_slim.ic_stats["half_life"])


def test_analyze_alpha_unbalanced_spread_attribution_and_sub_universe_margins() -> None:
    """Daily equal-weight spread attribution must remain unbiased on expanding universes."""
    rng = np.random.default_rng(707)
    rows: list[dict[str, object]] = []
    for d in range(40):
        # Early bull regime has 10 stocks; later bear regime has 50 stocks
        n_stk = 10 if d < 15 else 50
        mkt_ret = 0.045 if d < 15 else -0.015
        sig = np.linspace(-1.0, 1.0, n_stk)
        ret = mkt_ret + 0.01 * sig + 0.002 * rng.standard_normal(n_stk)
        for i in range(n_stk):
            rows.append(
                {
                    "date": f"2025-{(d // 20) + 1:02d}-{(d % 20) + 1:02d}",
                    "ticker": f"U{i:02d}",
                    "close": 100.0 * (1.0 + float(ret[i])),
                    "volume": 100_000.0 * (i + 1),
                    "sig": float(sig[i]),
                    "fwd_ret": float(ret[i]),
                }
            )
    unbal = pl.DataFrame(rows)
    rep = analyze_alpha(
        unbal,
        factor_col="sig",
        return_col="fwd_ret",
        close_col="close",
        volume_col="volume",
        quantiles=5,
    )
    assert np.isclose(
        rep.implementability["long_leg_share"] + rep.implementability["short_leg_share"],
        1.0,
        atol=1e-12,
    )
    # Symmetric linear signal around daily market return must attribute ~50% long / ~50% short
    assert abs(rep.implementability["long_leg_share"] - 0.5) < 0.05
    assert "mean_turnover" in rep.sub_universe.columns
    assert "gross_margin_bps" in rep.sub_universe.columns
    assert np.all(rep.sub_universe["mean_turnover"].to_numpy() > 0.0)


def test_marginal_alpha_report_redundancy_vs_orthogonal_edge() -> None:
    """Redundant linear combination must yield spanned_r2=1 & residual_ic=0; pure alpha > 0."""
    rng = np.random.default_rng(2026)
    n_days, n_tickers = 60, 40
    rows: list[dict[str, object]] = []
    for d in range(n_days):
        # Generate cross-sectionally standardized benchmarks so linear combo stays exact after zscore
        b1 = rng.standard_normal(n_tickers)
        b1 = (b1 - b1.mean()) / b1.std(ddof=1)
        b2 = rng.standard_normal(n_tickers)
        b2 = (b2 - b2.mean()) / b2.std(ddof=1)
        pure_new = rng.standard_normal(n_tickers)
        # Orthogonalize pure_new wrt b1, b2 so it is 100% independent
        pure_new = (
            pure_new - ((pure_new @ b1) / (b1 @ b1)) * b1 - ((pure_new @ b2) / (b2 @ b2)) * b2
        )
        pure_new = (pure_new - pure_new.mean()) / pure_new.std(ddof=1)

        ret = 0.06 * b1 + 0.09 * pure_new + 0.4 * rng.standard_normal(n_tickers)
        cand_redundant = 2.5 * b1 - 0.8 * b2
        cand_novel = 0.5 * b1 + 0.866 * pure_new

        for i in range(n_tickers):
            rows.append(
                {
                    "date": f"2026-{(d // 20) + 1:02d}-{(d % 20) + 1:02d}",
                    "ticker": f"A{i:02d}",
                    "b1": float(b1[i]),
                    "b2": float(b2[i]),
                    "cand_red": float(cand_redundant[i]),
                    "cand_new": float(cand_novel[i]),
                    "fwd_ret": float(ret[i]),
                }
            )
    df = pl.DataFrame(rows)

    rep_red = marginal_alpha_report(
        df,
        candidate_col="cand_red",
        benchmark_cols=["b1", "b2"],
        return_col="fwd_ret",
        time_col="date",
        ic_method="pearson",
    )
    assert np.isclose(rep_red["spanned_r2"], 1.0, atol=1e-10)
    assert rep_red["delta_n_eff"] <= 0.05
    assert rep_red["residual_ic_mean"] == 0.0
    assert rep_red["residual_nw_t_stat"] == 0.0

    rep_new = marginal_alpha_report(
        df,
        candidate_col="cand_new",
        benchmark_cols=["b1", "b2"],
        return_col="fwd_ret",
        time_col="date",
        ic_method="pearson",
    )
    assert rep_new["spanned_r2"] < 0.35
    assert rep_new["delta_n_eff"] > 0.5
    assert rep_new["residual_ic_mean"] > 0.08
    assert rep_new["residual_nw_t_stat"] > 3.0


def test_diagnostics_validation_guards() -> None:
    df = pl.DataFrame(
        {
            "date": ["2026-01-01"] * 5,
            "ticker": ["A", "B", "C", "D", "E"],
            "f": [1, 2, 3, 4, 5],
            "r": [0.1] * 5,
        }
    )
    with pytest.raises(ValueError, match="horizon"):
        analyze_alpha(df, "f", return_col="r", horizon=0)
    with pytest.raises(ValueError, match="signal_lag"):
        analyze_alpha(df, "f", return_col="r", signal_lag=-1)
    with pytest.raises(ValueError, match="quantiles"):
        analyze_alpha(df, "f", return_col="r", quantiles=1)
    with pytest.raises(ValueError, match="one_way_cost_bps"):
        analyze_alpha(df, "f", return_col="r", one_way_cost_bps=-5.0)
    with pytest.raises(ValueError, match="weight_scheme"):
        analyze_alpha(df, "f", return_col="r", weight_scheme="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="return_col or close_col"):
        analyze_alpha(df.drop("r"), "f")
    with pytest.raises(ValueError, match="benchmark_cols"):
        marginal_alpha_report(df, "f", [], "r")
    with pytest.raises(ValueError, match="horizon"):
        marginal_alpha_report(df, "f", ["f"], "r", horizon=0)
    with pytest.raises(ValueError, match="At least 4"):
        marginal_alpha_report(df.head(2), "f", ["f"], "r")


def _reference_capacity(
    panel: pl.DataFrame, factor: str, aum: float, impact_coeff: float, cost_bps: float
) -> tuple[float, float]:
    """Brute-force per-asset loops of the lagged square-root impact book (horizon=1, lag=1)."""
    wide = panel.sort(["date", "ticker"])
    dates = wide["date"].unique().sort().to_list()
    tickers = wide["ticker"].unique().sort().to_list()
    n_t, n_a = len(dates), len(tickers)

    def mat(col: str) -> np.ndarray:
        return (
            wide.pivot(on="ticker", index="date", values=col)
            .sort("date")
            .select(tickers)
            .to_numpy()
            .astype(np.float64)
        )

    close, volume, fac = mat("close"), mat("volume"), mat(factor)
    w_raw = np.zeros((n_t, n_a))
    for t in range(n_t):
        dm = fac[t] - fac[t].mean()
        w_raw[t] = dm / np.abs(dm).sum()
    w = np.zeros((n_t, n_a))
    w[1:] = w_raw[:-1]
    turn = np.abs(np.diff(w, axis=0, prepend=0.0))
    ret = np.zeros((n_t, n_a))
    ret[1:] = close[1:] / close[:-1] - 1.0

    kernel = np.zeros((n_t, n_a))
    for a in range(n_a):
        dollar = close[:, a] * volume[:, a]
        for t in range(2, n_t):
            adv = float(np.median(dollar[max(0, t - 20) : t]))
            rets = ret[max(1, t - 20) : t, a]
            if len(rets) < 2 or adv <= 0.0:
                continue
            sigma = float(np.std(rets, ddof=1))
            kernel[t, a] = sigma * turn[t, a] ** 1.5 / math.sqrt(adv)

    gross = (w * ret).sum(axis=1)
    turn_t = turn.sum(axis=1)
    net = gross - turn_t * cost_bps * 1e-4 - impact_coeff * math.sqrt(aum) * kernel.sum(axis=1)
    net = net[np.cumsum(turn_t) > 0.0]
    return float(net.mean() * 252.0), float(net.mean() / net.std(ddof=1) * math.sqrt(252.0))


def test_estimate_capacity_matches_brute_force_reference() -> None:
    panel = _build_panel(seed=11, n_days=60, n_tickers=12)
    grid = [1e5, 3e6, 5e7]
    rep = estimate_capacity(
        panel, "alpha_pos", aum_grid=grid, impact_coeff=0.4, one_way_cost_bps=5.0
    )
    assert rep.curve["aum"].to_list() == grid
    for aum, ret_ann, sharpe in zip(
        grid,
        rep.curve["net_return_ann"].to_list(),
        rep.curve["net_sharpe"].to_list(),
        strict=True,
    ):
        ref_ret, ref_sharpe = _reference_capacity(panel, "alpha_pos", aum, 0.4, 5.0)
        assert ret_ann == pytest.approx(ref_ret, rel=1e-9, abs=1e-12)
        assert sharpe == pytest.approx(ref_sharpe, rel=1e-9, abs=1e-12)


def test_estimate_capacity_closed_form_thresholds_and_scaling() -> None:
    panel = _build_panel(seed=42)
    rep = estimate_capacity(panel, "alpha_pos", impact_coeff=0.5, target_sharpe=1.0)
    be, tgt = rep.breakeven_aum, rep.target_sharpe_aum
    assert 0.0 < tgt < be < math.inf
    assert rep.zero_aum_net_sharpe > 1.0

    # Net Sharpe decays monotonically along the default log grid.
    sharpes = rep.curve["net_sharpe"].to_numpy()
    assert rep.curve.height == 25
    assert np.all(np.diff(sharpes) < 0.0)
    assert np.all(np.diff(rep.curve["impact_bps"].to_numpy()) > 0.0)

    # Net return is exactly zero at breakeven and Sharpe exactly hits the target.
    at = estimate_capacity(panel, "alpha_pos", aum_grid=[be, tgt * 1.01, tgt], impact_coeff=0.5)
    assert at.curve["aum"].to_list() == [tgt, tgt * 1.01, be]
    assert at.curve["net_sharpe"][0] == pytest.approx(1.0, rel=1e-9)
    assert at.curve["net_sharpe"][1] < 1.0
    assert at.curve["net_return_ann"][2] == pytest.approx(0.0, abs=1e-12)

    # Drag scales as Y * sqrt(AUM / ADV): halving Y quadruples capacity, scaling volume by c scales it by c.
    half_y = estimate_capacity(panel, "alpha_pos", impact_coeff=0.25)
    assert half_y.breakeven_aum == pytest.approx(4.0 * be, rel=1e-10)
    assert half_y.target_sharpe_aum == pytest.approx(4.0 * tgt, rel=1e-10)
    deep = panel.with_columns(pl.col("volume") * 9.0)
    deep_rep = estimate_capacity(deep, "alpha_pos", impact_coeff=0.5)
    assert deep_rep.breakeven_aum == pytest.approx(9.0 * be, rel=1e-10)

    # Participation is linear in AUM, and the illiquid tier is hit hardest.
    part = rep.curve["mean_participation"] / rep.curve["aum"]
    assert part.max() == pytest.approx(part.min(), rel=1e-12)
    tiers = rep.tiers
    assert tiers.height == 25 * 3
    assert set(tiers["label"].unique().to_list()) == {"Illiquid/Small", "Tier-2", "Liquid/Large"}
    at_1m = tiers.filter(pl.col("aum") == tiers["aum"].unique().sort()[8]).sort("bucket")
    assert at_1m["max_participation"][0] > at_1m["max_participation"][2]
    assert at_1m["impact_share"].sum() == pytest.approx(1.0, rel=1e-12)
    assert rep.unpriced_turnover_share < 0.1

    s = rep.summary()
    assert s["breakeven_aum"] == be
    assert s["target_sharpe_aum"] == tgt
    assert "Capacity Report: alpha_pos" in rep.report()


def test_estimate_capacity_zero_impact_matches_analyze_alpha() -> None:
    panel = _build_panel(seed=7, n_days=50, n_tickers=15)
    for horizon, scheme in ((1, "dollar_neutral"), (3, "long_only"), (2, "quantile_spread")):
        diag = analyze_alpha(
            panel,
            "alpha_pos",
            horizon=horizon,
            weight_scheme=scheme,  # type: ignore[arg-type]
            one_way_cost_bps=7.0,
        )
        rep = estimate_capacity(
            panel,
            "alpha_pos",
            horizon=horizon,
            weight_scheme=scheme,  # type: ignore[arg-type]
            one_way_cost_bps=7.0,
            impact_coeff=0.0,
            aum_grid=[1e3, 1e9],
        )
        imp = diag.implementability
        assert rep.curve["net_sharpe"].to_list() == pytest.approx([imp["net_sharpe"]] * 2)
        assert rep.curve["net_return_ann"].to_list() == pytest.approx([imp["net_return_ann"]] * 2)
        assert rep.curve["impact_bps"].to_list() == [0.0, 0.0]
        assert rep.zero_aum_net_sharpe == pytest.approx(imp["net_sharpe"])
        expected_be = math.inf if imp["net_return_ann"] >= 0.0 else None
        assert rep.breakeven_aum == expected_be


def test_estimate_capacity_liquidity_and_volatility_edge_cases() -> None:
    panel = _build_panel(seed=3, n_days=40, n_tickers=12)

    # A never-traded asset has zero ADV, so its turnover is unpriced rather than infinite.
    halted = panel.with_columns(
        pl.when(pl.col("ticker") == "TK00").then(0.0).otherwise(pl.col("volume")).alias("volume")
    )
    rep = estimate_capacity(halted, "alpha_pos", aum_grid=[1e6, 1e8])
    assert 0.0 < rep.unpriced_turnover_share < 1.0
    assert rep.curve.select(pl.all().is_finite().all()).row(0) == (True,) * rep.curve.width

    # No usable ADV anywhere: impact never binds.
    dry = panel.with_columns(pl.lit(0.0).alias("volume"))
    dry_rep = estimate_capacity(dry, "alpha_pos", one_way_cost_bps=0.0, target_sharpe=0.5)
    assert dry_rep.unpriced_turnover_share == pytest.approx(1.0)
    assert dry_rep.tiers.height == 0
    assert dry_rep.curve["mean_participation"].to_list() == [0.0] * 25
    assert dry_rep.breakeven_aum == math.inf
    assert dry_rep.target_sharpe_aum == math.inf
    assert estimate_capacity(dry, "alpha_pos", target_sharpe=50.0).target_sharpe_aum is None

    # Flat prices have zero volatility, so impact is zero and only linear costs remain.
    flat = panel.with_columns(pl.lit(50.0).alias("close"))
    flat_rep = estimate_capacity(flat, "alpha_pos", aum_grid=[1e4, 1e10])
    assert flat_rep.curve["impact_bps"].to_list() == [0.0, 0.0]
    assert flat_rep.breakeven_aum is None
    assert flat_rep.target_sharpe_aum is None

    # A loss-making factor has no capacity at all.
    neg = estimate_capacity(panel, "alpha_neg", aum_grid=[1e6])
    assert neg.breakeven_aum is None
    assert neg.target_sharpe_aum is None
    assert "Breakeven AUM: unreachable" in neg.report()

    # Target Sharpe out of reach even at zero AUM.
    assert estimate_capacity(panel, "alpha_pos", target_sharpe=50.0).target_sharpe_aum is None

    # Null factor values and volumes are tolerated.
    holes = panel.with_columns(
        pl.when(pl.int_range(pl.len()) % 7 == 0)
        .then(None)
        .otherwise(pl.col("alpha_pos"))
        .alias("alpha_pos"),
        pl.when(pl.int_range(pl.len()) % 11 == 0)
        .then(None)
        .otherwise(pl.col("volume"))
        .alias("volume"),
    )
    holes_rep = estimate_capacity(holes, "alpha_pos", aum_grid=[0.0, 1e6])
    assert holes_rep.curve["impact_bps"][0] == 0.0
    assert holes_rep.curve["net_sharpe"].is_finite().all()

    # A single active bar gives no Sharpe and no target capacity.
    short = panel.filter(pl.col("date") <= panel["date"].unique().sort()[1])
    short_rep = estimate_capacity(short, "alpha_pos", aum_grid=[1e6])
    assert short_rep.curve["net_sharpe"].to_list() == [0.0]
    assert short_rep.target_sharpe_aum is None

    # A factor that never trades has zero net return at every AUM.
    idle = panel.with_columns(pl.lit(None, dtype=pl.Float64).alias("alpha_pos"))
    idle_rep = estimate_capacity(idle, "alpha_pos", aum_grid=[1e6])
    assert idle_rep.curve["net_return_ann"].to_list() == [0.0]
    assert idle_rep.breakeven_aum == math.inf
    assert idle_rep.target_sharpe_aum is None

    # One liquidity bucket covers the whole universe.
    one = estimate_capacity(panel, "alpha_pos", aum_grid=[1e6], liquidity_bins=1)
    assert one.tiers["label"].to_list() == ["All"]
    # Participation tiers only need ADV, so warm-up trades without volatility still count.
    assert one.tiers["turnover_share"][0] == pytest.approx(1.0)
    assert one.unpriced_turnover_share > 0.0


def test_estimate_capacity_lazy_and_namespace_parity() -> None:
    from polars.testing import assert_frame_equal

    panel = _build_panel(seed=5, n_days=40, n_tickers=10)
    kwargs: dict[str, Any] = {"aum_grid": [1e5, 1e7], "impact_coeff": 0.3}
    eager = estimate_capacity(panel, "alpha_pos", **kwargs)
    shuffled = panel.sample(fraction=1.0, shuffle=True, seed=1)
    for other in (
        estimate_capacity(panel.lazy(), "alpha_pos", **kwargs),
        estimate_capacity(shuffled, "alpha_pos", **kwargs),
        panel.anta.estimate_capacity("alpha_pos", **kwargs),
        panel.lazy().ta.estimate_capacity("alpha_pos", **kwargs),
    ):
        assert_frame_equal(eager.curve, other.curve)
        assert_frame_equal(eager.tiers, other.tiers)
        assert eager.summary() == other.summary()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"aum_grid": []}, "aum_grid"),
        ({"aum_grid": [1e6, -1.0]}, "aum_grid"),
        ({"aum_grid": [float("inf")]}, "aum_grid"),
        ({"impact_coeff": -0.5}, "impact_coeff"),
        ({"impact_coeff": float("nan")}, "impact_coeff"),
        ({"impact_coeff": float("inf")}, "impact_coeff"),
        ({"one_way_cost_bps": -1.0}, "one_way_cost_bps"),
        ({"one_way_cost_bps": float("nan")}, "one_way_cost_bps"),
        ({"target_sharpe": 0.0}, "target_sharpe"),
        ({"target_sharpe": float("inf")}, "target_sharpe"),
        ({"target_sharpe": float("nan")}, "target_sharpe"),
        ({"aum_grid": [float("nan")]}, "aum_grid"),
        ({"horizon": 0}, "horizon"),
        ({"signal_lag": -1}, "signal_lag"),
        ({"quantiles": 1}, "quantiles"),
        ({"adv_window": 0}, "adv_window"),
        ({"vol_window": 1}, "vol_window"),
        ({"liquidity_bins": 0}, "liquidity_bins"),
        ({"annualization": 0.0}, "annualization"),
        ({"annualization": float("inf")}, "annualization"),
        ({"weight_scheme": "bad"}, "weight_scheme"),
        ({"volume_col": "missing"}, "missing"),
    ],
)
def test_estimate_capacity_validation_guards(kwargs: dict[str, Any], match: str) -> None:
    panel = _build_panel(seed=1, n_days=10, n_tickers=5)
    with pytest.raises(ValueError, match=match):
        estimate_capacity(panel, "alpha_pos", **kwargs)


def test_estimate_capacity_rejects_empty_panel() -> None:
    with pytest.raises(ValueError, match="at least one row"):
        estimate_capacity(_build_panel(n_days=5, n_tickers=3).head(0), "alpha_pos")


def test_estimate_capacity_rejects_duplicate_asset_timestamps() -> None:
    panel = _build_panel(n_days=10, n_tickers=4)
    dup = pl.concat([panel, panel.head(1)])
    with pytest.raises(ValueError, match="unique"):
        estimate_capacity(dup, "alpha_pos")


def test_target_sharpe_aum_drops_spurious_roots_when_net_variance_vanishes() -> None:
    # x = 2k, so net = (2 - s) * k: Sharpe is mean(k) / std(k) = 2.1213 for s < 2 and 0 at s = 2.
    x = np.array([2.0, 4.0])
    k = np.array([1.0, 2.0])
    assert _target_sharpe_aum(x, k, 3.0, 1.0, 2.0) is None
    assert _target_sharpe_aum(x, k, 1.0, 1.0, 2.0) == pytest.approx(4.0)

    # Generic case: the reported AUM attains the target exactly and nothing larger does.
    rng = np.random.default_rng(0)
    x = rng.normal(0.002, 0.01, size=200)
    k = np.abs(rng.normal(1e-6, 2e-7, size=200))
    s_max = float(np.mean(x) / np.mean(k))
    aum = _target_sharpe_aum(x, k, 1.0, 252.0, s_max)
    assert aum is not None
    net = x - math.sqrt(aum) * k
    assert net.mean() / net.std(ddof=1) * math.sqrt(252.0) == pytest.approx(1.0, rel=1e-9)
    net_up = x - math.sqrt(aum * 1.001) * k
    assert net_up.mean() / net_up.std(ddof=1) * math.sqrt(252.0) < 1.0


def _warmup_panel() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": [date(2024, 1, d) for d in (1, 2, 3)] * 2,
            "ticker": ["A"] * 3 + ["B"] * 3,
            "close": [100.0, 101.0, 102.0, 100.0, 99.0, 98.0],
            "volume": [1e4, 2e4, 3e4, 1e4, 2e4, 3e4],
            "f": [1.0, 1.0, 1.0, -1.0, -1.0, -1.0],
        }
    )


def test_estimate_capacity_participation_needs_adv_but_not_volatility() -> None:
    # The only trade lands on the second bar, where lagged ADV is 1e6 but volatility is still warming up.
    rep = estimate_capacity(_warmup_panel(), "f", aum_grid=[1e6], liquidity_bins=1)
    assert rep.unpriced_turnover_share == pytest.approx(1.0)
    assert rep.curve["impact_bps"].to_list() == [0.0]
    assert rep.curve["mean_participation"].to_list() == pytest.approx([0.5])
    assert rep.curve["max_participation"].to_list() == pytest.approx([0.5])
    assert rep.tiers["mean_participation"].to_list() == pytest.approx([0.5])
    assert rep.tiers["turnover_share"].to_list() == pytest.approx([1.0])
    assert rep.tiers["impact_share"].to_list() == [0.0]


def test_estimate_capacity_impact_share_is_zero_without_realized_impact() -> None:
    panel = _build_panel(seed=9, n_days=40, n_tickers=9)
    off = estimate_capacity(panel, "alpha_pos", aum_grid=[1e6], impact_coeff=0.0)
    assert off.tiers["impact_share"].to_list() == [0.0, 0.0, 0.0]
    on = estimate_capacity(panel, "alpha_pos", aum_grid=[0.0, 1e6], impact_coeff=0.5)
    assert on.tiers.filter(pl.col("aum") == 0.0)["impact_share"].to_list() == [0.0, 0.0, 0.0]
    assert on.tiers.filter(pl.col("aum") == 1e6)["impact_share"].sum() == pytest.approx(1.0)


def test_target_sharpe_aum_finds_narrow_peak_near_zero_variance() -> None:
    # Net returns are almost exactly proportional to k at AUM = 1, so the Sharpe spikes there.
    k = np.array([1.0, 2.0, 3.0, 4.0, 5.0]) * 1e-3
    x = k + 1e-8 + np.array([1.0, -1.0, 2.0, -2.0, 0.0]) * 1e-11
    s_max = float(x.mean() / k.mean())

    def sharpe(aum: float) -> float:
        net = x - math.sqrt(aum) * k
        return float(net.mean() / net.std(ddof=1) * math.sqrt(252.0))

    assert sharpe(0.0) < 100.0 < sharpe(1.0)
    for target in (1.0, 100.0, 5000.0):
        aum = _target_sharpe_aum(x, k, target, 252.0, s_max)
        assert aum is not None
        assert sharpe(aum) == pytest.approx(target, rel=1e-6)
        assert sharpe(aum * (1.0 + 1e-7)) < target
    assert _target_sharpe_aum(x, k, 2e4, 252.0, s_max) is None
