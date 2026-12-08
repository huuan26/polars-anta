from __future__ import annotations

import math
from typing import Any

import polars as pl
import pytest

import polars_anta  # noqa: F401 - triggers namespace registration
from polars_anta.backtest import BacktestResult, vectorized_backtest


def test_single_asset_vectorized_backtest():
    """Test single-asset vectorized backtest with fees, slippage, and signal lag."""
    df = pl.DataFrame(
        {
            "close": [100.0, 102.0, 104.04, 103.0, 105.06],
            "signal": [1.0, 1.0, -1.0, 0.0, 1.0],
        }
    )

    res = df.anta.backtest(
        signal="signal",
        close_col="close",
        fee_rate=0.001,
        slippage_rate=0.0005,
        signal_lag=1,
        initial_capital=1000.0,
    )
    assert isinstance(res, BacktestResult)
    bt = res.data

    # Expected lagged positions: [0.0, 1.0, 1.0, -1.0, 0.0]
    assert bt["position"].to_list() == [0.0, 1.0, 1.0, -1.0, 0.0]
    # Expected turnover: |0-0|=0, |1-0|=1, |1-1|=0, |-1-1|=2, |0 - (-1)|=1
    assert bt["turnover"].to_list() == [0.0, 1.0, 0.0, 2.0, 1.0]
    # Total turnover = 4.0; total cost = 4.0 * 0.0015 = 0.006
    assert res["total_turnover"] == pytest.approx(4.0)
    assert res["total_cost"] == pytest.approx(0.006)
    assert res["initial_capital"] == 1000.0
    assert res["final_equity"] > 1000.0
    assert res["total_return"] > 0.0

    # Check __getitem__ for both summary keys and data columns
    assert res["n_bars"] == 5.0
    assert len(res["equity_curve"]) == 5

    # Summary DataFrame (wide and transposed)
    wide_df = res.summary_df(transpose=False)
    assert len(wide_df) == 1
    assert "sharpe_ratio" in wide_df.columns

    long_df = res.summary_df(transpose=True)
    assert list(long_df.columns) == ["metric", "value"]
    assert len(long_df) == len(res.summary)


def test_multi_asset_portfolio_backtest():
    """Test multi-asset backtest with and without portfolio aggregation, LazyFrame, and additive mode."""
    df = pl.DataFrame(
        {
            "timestamp": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"] * 2,
            "ticker": ["AAPL"] * 4 + ["MSFT"] * 4,
            "close": [100.0, 102.0, 104.0, 106.0, 200.0, 198.0, 196.0, 194.0],
            "weight": [0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5, -0.5],
            "pre_ret": [0.0, 0.02, 0.0196, 0.0192, 0.0, -0.01, -0.0101, -0.0102],
        }
    )

    # 1. Aggregated portfolio across tickers per timestamp (via LazyFrame and .ta namespace)
    port_res = df.lazy().ta.backtest(
        signal="weight",
        return_col="pre_ret",
        group_by="ticker",
        time_col="timestamp",
        fee_rate=0.0005,
        signal_lag=1,
        compound=False,
        aggregate_portfolio=True,
    )
    assert len(port_res.data) == 4
    assert port_res["total_return"] > 0.0
    assert port_res["win_rate"] == pytest.approx(1.0)

    # 2. Unaggregated per-asset backtest (aggregate_portfolio=False)
    asset_res = vectorized_backtest(
        df,
        signal=pl.col("weight"),
        close_col="close",
        group_by="ticker",
        time_col="timestamp",
        signal_lag=0,
        aggregate_portfolio=False,
    )
    assert len(asset_res.data) == 8

    # 3. Empty DataFrame edge case
    empty_df = df.filter(pl.col("close") < 0.0)
    empty_res = empty_df.anta.backtest(signal="weight")
    assert empty_res["n_bars"] == 0.0
    assert empty_res["total_return"] == 0.0


def test_backtest_validation_errors():
    """Test input validation errors in vectorized_backtest."""
    df = pl.DataFrame({"close": [100.0, 101.0], "signal": [1.0, 1.0]})

    with pytest.raises(ValueError, match="fee_rate and slippage_rate must be non-negative"):
        df.anta.backtest(fee_rate=-0.01)
    with pytest.raises(ValueError, match="signal_lag must be a non-negative integer"):
        df.anta.backtest(signal_lag=-1)
    with pytest.raises(ValueError, match="initial_capital must be a positive"):
        df.anta.backtest(initial_capital=0.0)
    with pytest.raises(ValueError, match="annualization must be a positive"):
        df.anta.backtest(annualization=-252.0)
    with pytest.raises(ValueError, match="weight_scheme must be one of"):
        df.anta.backtest(weight_scheme="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="both entries and exits must be provided together"):
        df.anta.backtest(entries=pl.col("close") > 100.0)


def test_crossovers_and_entry_exit_backtest():
    """Test crosses_above, crosses_below, signals_to_positions, report(), and compare_strategies()."""
    from polars_anta import compare_strategies, crosses_above, crosses_below

    df = pl.DataFrame(
        {
            "close": [100.0, 102.0, 105.0, 108.0, 104.0, 101.0, 106.0, 112.0],
            "fast": [99.0, 101.0, 106.0, 109.0, 103.0, 100.0, 107.0, 113.0],
            "slow": [100.0, 100.5, 102.0, 104.0, 105.0, 104.0, 105.0, 107.0],
            "rsi": [45.0, 28.0, 35.0, 75.0, 65.0, 25.0, 40.0, 55.0],
        }
    )

    # 1. Crossover expressions (column vs column and column vs scalar threshold)
    chk = df.select(
        [
            pl.col("fast").anta.crosses_above("slow").alias("golden_cross"),
            pl.col("fast").anta.crosses_below("slow").alias("death_cross"),
            crosses_below("rsi", 30.0).alias("rsi_oversold_cross"),
            crosses_above("rsi", 70.0).alias("rsi_overbought_cross"),
            pl.col("fast")
            .anta.crosses_above("slow")
            .anta.signals_to_positions(exits=pl.col("fast").anta.crosses_below("slow"))
            .alias("pos"),
        ]
    )
    assert chk["golden_cross"].to_list() == [False, True, False, False, False, False, True, False]
    assert chk["death_cross"].to_list() == [False, False, False, False, True, False, False, False]
    assert chk["rsi_oversold_cross"].to_list() == [
        False,
        True,
        False,
        False,
        False,
        True,
        False,
        False,
    ]
    assert chk["rsi_overbought_cross"].to_list() == [
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    assert chk["pos"].to_list() == [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]

    # 2. Entry / Exit backtest (Long/Short state machine)
    bt_trend = df.anta.backtest(
        entries=pl.col("fast").anta.crosses_above("slow"),
        exits=pl.col("fast").anta.crosses_below("slow"),
        short_entries=pl.col("fast").anta.crosses_below("slow"),
        short_exits=pl.col("fast").anta.crosses_above("slow"),
        fee_rate=0.0005,
        initial_capital=10_000.0,
    )
    bt_rsi = df.anta.backtest(
        entries=pl.col("rsi") < 30.0,
        exits=pl.col("rsi") > 70.0,
        fee_rate=0.0005,
        initial_capital=10_000.0,
    )

    rep_df = bt_trend.report()
    assert list(rep_df.columns) == ["metric", "value"]
    assert len(rep_df) >= 16
    assert "benchmark_return" in bt_trend.summary
    assert "excess_return" in bt_trend.summary
    assert "exposure" in bt_trend.summary
    assert "n_trades" in bt_trend.summary

    comp_df = compare_strategies({"Trend Crossover": bt_trend, "RSI MeanRev": bt_rsi})
    assert len(comp_df) == 2
    assert comp_df["strategy"].to_list() == ["Trend Crossover", "RSI MeanRev"]

    with pytest.raises(ValueError, match="strategies mapping must contain at least one"):
        compare_strategies({})


def test_multi_asset_weight_schemes():
    """Test dollar_neutral, long_only, and equal_weight portfolio weighting schemes."""
    df = pl.DataFrame(
        {
            "timestamp": ["2026-01-01", "2026-01-02", "2026-01-03"] * 3,
            "symbol": ["A"] * 3 + ["B"] * 3 + ["C"] * 3,
            "close": [100.0, 103.0, 106.0, 100.0, 101.0, 102.0, 100.0, 98.0, 96.0],
            "alpha": [2.0, 2.0, 2.0, 0.5, 0.5, 0.5, -1.5, -1.5, -1.5],
        }
    )

    for scheme in ("dollar_neutral", "long_only", "equal_weight"):
        res = df.anta.backtest(
            signal="alpha",
            group_by="symbol",
            time_col="timestamp",
            weight_scheme=scheme,  # type: ignore[arg-type]
            signal_lag=1,
            initial_capital=100_000.0,
        )
        assert res["final_equity"] > 100_000.0
        assert res["total_return"] > 0.0


def test_execution_realism_flat_mask_vol_target_and_buffer() -> None:
    """Test execution_price ('open', 'twap', 'vwap'), flat_mask, vol_target, and no_trade_buffer."""
    df = pl.DataFrame(
        {
            "timestamp": [f"2026-01-{i:02d}" for i in range(1, 11)],
            "open": [100.0, 101.0, 103.0, 102.0, 104.0, 106.0, 105.0, 108.0, 110.0, 112.0],
            "high": [102.0, 104.0, 105.0, 105.0, 107.0, 108.0, 109.0, 111.0, 113.0, 115.0],
            "low": [99.0, 100.0, 101.0, 100.0, 103.0, 104.0, 104.0, 107.0, 109.0, 111.0],
            "close": [101.0, 103.0, 102.0, 104.0, 106.0, 105.0, 108.0, 110.0, 112.0, 114.0],
            "signal": [1.0, 1.05, 1.08, 1.0, -1.0, -0.95, 0.0, 1.0, 1.0, 0.0],
            "is_eod": [False, False, False, True, False, False, False, False, True, False],
        }
    )

    # 1. Execution price modes ('open', 'twap', 'vwap')
    for exec_mode in ("open", "twap", "vwap"):
        res_exec = df.anta.backtest(
            signal="signal",
            execution_price=exec_mode,  # type: ignore[arg-type]
            signal_lag=1,
        )
        assert len(res_exec.data) == 10
        assert res_exec["n_bars"] == 10.0

    # 2. Intraday EOD flat_mask forces position = 0.0 on matching bars (indices 3 and 8)
    res_flat = df.anta.backtest(
        signal="signal",
        flat_mask=pl.col("is_eod"),
        signal_lag=1,
    )
    assert res_flat.data["position"][3] == pytest.approx(0.0)
    assert res_flat.data["position"][8] == pytest.approx(0.0)

    # 3. Dynamic Volatility Targeting with flat_mask
    res_vt = df.ta.backtest(
        signal="signal",
        vol_target=0.15,
        vol_lookback=3,
        max_leverage=2.0,
        flat_mask="is_eod",
        signal_lag=1,
    )
    assert res_vt.data["position"][3] == pytest.approx(0.0)
    assert res_vt.data["position"].abs().max() <= 2.0 + 1e-9

    # 4. No-trade buffer suppresses tiny changes (1.0 -> 1.05 -> 1.08 stays at 1.0 when buffer=0.1)
    res_buf = df.anta.backtest(
        signal="signal",
        no_trade_buffer=0.1,
        signal_lag=0,
    )
    assert res_buf.data["position"][0] == pytest.approx(1.0)
    assert res_buf.data["position"][1] == pytest.approx(1.0)
    assert res_buf.data["position"][2] == pytest.approx(1.0)
    # Full exit to 0.0 is always respected
    assert res_buf.data["position"][6] == pytest.approx(0.0)

    # Validation errors for new parameters
    with pytest.raises(ValueError, match="execution_price must be one of"):
        df.anta.backtest(execution_price="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="vol_target must be a positive"):
        df.anta.backtest(vol_target=0.0)
    with pytest.raises(
        ValueError, match="vol_lookback must be an integer greater than or equal to 2"
    ):
        df.anta.backtest(vol_target=0.15, vol_lookback=1)
    with pytest.raises(ValueError, match="max_leverage must be a positive"):
        df.anta.backtest(vol_target=0.15, max_leverage=0.0)
    with pytest.raises(ValueError, match="no_trade_buffer must be non-negative"):
        df.anta.backtest(no_trade_buffer=-0.1)


def test_round_trip_trades_mae_mfe_and_parameter_sweep() -> None:
    """Test BacktestResult.trades() with MAE/MFE analytics and parameter_sweep()."""
    from polars_anta import extract_trades, parameter_sweep

    # Trade 1 (LONG on bars 1, 2, 3):
    # Price at bar 0 is 100.0 -> bar 1 drops to 98.0 (-2% intra-trade dip -> MAE = -0.02)
    # -> bar 2 rallies to 105.0 (+5% intra-trade peak -> MFE = +0.05)
    # -> bar 3 closes at 103.0 (+3% final gross return)
    # Trade 2 (SHORT on bars 5, 6):
    # Price at bar 4 is 100.0 -> bar 5 drops to 95.0 (+5% short gain) -> bar 6 drops to 90.25
    df = pl.DataFrame(
        {
            "timestamp": [f"2026-01-0{i}" for i in range(1, 9)],
            "close": [100.0, 98.0, 105.0, 103.0, 100.0, 95.0, 90.25, 90.25],
            "signal": [1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0, 0.0],
        }
    )

    res = df.anta.backtest(
        signal="signal",
        close_col="close",
        time_col="timestamp",
        fee_rate=0.0005,
        signal_lag=1,
    )
    trades = res.trades()
    assert len(trades) == 2
    assert trades["trade_id"].to_list() == [1, 2]
    assert trades["side"].to_list() == ["LONG", "SHORT"]
    assert trades["holding_bars"].to_list() == [3, 2]
    assert "entry_time" in trades.columns and "exit_time" in trades.columns

    # Trade 1 MAE is -2% (from 100 -> 98) and MFE is +5% (from 100 -> 105), gross_return is +3% (100 -> 103)
    assert trades["mae"][0] == pytest.approx(-0.02, rel=1e-5)
    assert trades["mfe"][0] == pytest.approx(0.05, rel=1e-5)
    assert trades["gross_return"][0] == pytest.approx(0.03, rel=1e-5)
    assert trades["entry_price"][0] == pytest.approx(100.0)
    assert trades["exit_price"][0] == pytest.approx(103.0)

    # Summary includes round-trip trade metrics & PSR
    assert res["n_round_trips"] == 2.0
    assert res["trade_win_rate"] == pytest.approx(1.0)
    assert res["avg_holding_bars"] == pytest.approx(2.5)
    assert "psr" in res.summary

    # Direct extract_trades on flat signal (0 active trades) and without price column
    flat_bt = df.with_columns(pl.lit(0.0).alias("signal")).anta.backtest(signal="signal")
    assert len(flat_bt.trades()) == 0
    no_price_trades = extract_trades(res.data.drop("close"), price_col="close")
    assert len(no_price_trades) == 2
    assert no_price_trades["entry_price"].null_count() == 2

    # Parameter Sweep with Deflated Sharpe Ratio across multiple candidate signals
    sweep_df = df.lazy().ta.parameter_sweep(
        signals={
            "Long_Short_Base": pl.col("signal"),
            "Long_Only": pl.when(pl.col("signal") > 0).then(1.0).otherwise(0.0),
            "Inverted": -pl.col("signal"),
        },
        close_col="close",
        fee_rate=0.0005,
    )
    assert len(sweep_df) == 3
    assert "deflated_sharpe_ratio" in sweep_df.columns
    assert "sharpe_ratio" in sweep_df.columns
    # Sorted descending by sharpe_ratio
    assert sweep_df["sharpe_ratio"][0] >= sweep_df["sharpe_ratio"][-1]

    with pytest.raises(ValueError, match="signals mapping must contain at least one"):
        parameter_sweep(df, signals={})


def test_backtest_raw_multi_asset_warning_calendar_reg_and_intrabar_excursions() -> None:
    """Verify multi-asset raw warning, calendar regularization on halted bars, and intrabar MAE/MFE."""
    from polars_anta import extract_trades

    # 1. Warning on entries/exits + group_by + time_col + aggregate_portfolio=True + weight_scheme='raw'
    panel = pl.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"] * 2,
            "ticker": ["A"] * 4 + ["B"] * 4,
            "close": [100.0, 102.0, 103.0, 101.0, 50.0, 51.0, 52.0, 50.0],
            "enter": [True, False, False, False, True, False, False, False],
            "exit": [False, False, False, True, False, False, False, True],
        }
    )
    with pytest.warns(UserWarning, match="weight_scheme='raw'"):
        _ = panel.anta.backtest(
            entries="enter",
            exits="exit",
            group_by="ticker",
            time_col="date",
            aggregate_portfolio=True,
        )

    # 2. regularize_calendar=True handles missing/halted day (ticker B halted on 2026-01-03)
    sparse = pl.DataFrame(
        {
            "date": [
                "2026-01-01",
                "2026-01-02",
                "2026-01-03",
                "2026-01-04",
                "2026-01-01",
                "2026-01-02",
                "2026-01-04",
            ],
            "ticker": ["A"] * 4 + ["B"] * 3,
            "close": [100.0, 102.0, 104.0, 106.0, 100.0, 100.0, 110.0],
            "sig": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        }
    )
    cal_res = vectorized_backtest(
        sparse,
        signal="sig",
        group_by="ticker",
        time_col="date",
        aggregate_portfolio=False,
        signal_lag=1,
        regularize_calendar=True,
    )
    b_rows = cal_res.data.filter(pl.col("ticker") == "B").sort("date")
    assert b_rows.height == 4
    # On halted 2026-01-03 (index 2): holds existing 0.5 position with 0 turnover and 0 asset_return
    assert b_rows["position"][2] == pytest.approx(0.5)
    assert b_rows["turnover"][2] == pytest.approx(0.0)
    assert b_rows["asset_return"][2] == pytest.approx(0.0)
    # On resumption 2026-01-04 (index 3): realizes +10% return from 100 -> 110
    assert b_rows["asset_return"][3] == pytest.approx(0.10)

    with pytest.raises(ValueError, match="regularize_calendar=True requires"):
        sparse.anta.backtest(signal="sig", regularize_calendar=True)

    # 3. Intrabar-aware MAE/MFE via extract_trades(..., high_col='high', low_col='low')
    intra_df = pl.DataFrame(
        {
            "open": [100.0, 100.0, 102.0, 103.0],
            "high": [100.0, 108.0, 104.0, 103.0],
            "low": [100.0, 94.0, 101.0, 103.0],
            "close": [100.0, 102.0, 103.0, 103.0],
            "sig": [1.0, 1.0, 0.0, 0.0],
        }
    )
    bt_intra = intra_df.anta.backtest(signal="sig", signal_lag=1)
    trades_c2c = extract_trades(bt_intra.data)
    trades_hl = extract_trades(bt_intra.data, high_col="high", low_col="low")
    assert trades_c2c["mae"][0] == pytest.approx(0.0)
    assert trades_hl["mae"][0] == pytest.approx(-0.06)
    assert trades_hl["mfe"][0] == pytest.approx(0.08)


def _impact_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "close": [100.0, 101.0, 102.0, 103.0, 104.0],
            "signal": [1.0, 0.5, 0.5, -0.5, -0.5],
            "adv": [2e6, 4e6, 1e6, 1e6, 8e6],
            "sigma": [0.02, 0.01, 0.03, 0.04, 0.05],
        }
    )


def test_square_root_impact_matches_hand_computed_costs() -> None:
    """Impact = Y * sigma[t-1] * |dh| * sqrt(AUM * |dh| / ADV[t-1]) on top of linear costs."""
    res = vectorized_backtest(
        _impact_frame(),
        signal="signal",
        fee_rate=0.001,
        impact_coeff=0.5,
        adv_col="adv",
        vol_col="sigma",
        aum=2e6,
    )
    bt = res.data
    # positions [0, 1, 0.5, 0.5, -0.5] -> turnover [0, 1, 0.5, 0, 1]
    assert bt["turnover"].to_list() == [0.0, 1.0, 0.5, 0.0, 1.0]
    expected_impact = [
        0.0,
        0.5 * 0.02 * 1.0 * math.sqrt(2e6 * 1.0 / 2e6),
        0.5 * 0.01 * 0.5 * math.sqrt(2e6 * 0.5 / 4e6),
        0.0,
        0.5 * 0.04 * 1.0 * math.sqrt(2e6 * 1.0 / 1e6),
    ]
    assert bt["impact_cost"].to_list() == pytest.approx(expected_impact, rel=1e-12, abs=0.0)
    expected_cost = [
        i + t * 0.001 for i, t in zip(expected_impact, bt["turnover"].to_list(), strict=True)
    ]
    assert bt["cost"].to_list() == pytest.approx(expected_cost, rel=1e-12, abs=0.0)
    assert bt["net_return"].to_list() == pytest.approx(
        [g - c for g, c in zip(bt["gross_return"].to_list(), expected_cost, strict=True)],
        rel=1e-12,
        abs=0.0,
    )
    assert res["total_cost"] == pytest.approx(sum(expected_cost), rel=1e-12)
    assert "_anta_adv_lag" not in bt.columns
    assert "_anta_vol_lag" not in bt.columns

    # Shocking ADV and volatility on the trade bar itself must not move that bar's cost.
    shocked = _impact_frame().with_columns(
        pl.when(pl.int_range(pl.len()) == 1).then(1.0).otherwise(pl.col("adv")).alias("adv"),
        pl.when(pl.int_range(pl.len()) == 1).then(9.0).otherwise(pl.col("sigma")).alias("sigma"),
    )
    res_shocked = vectorized_backtest(
        shocked, signal="signal", impact_coeff=0.5, adv_col="adv", vol_col="sigma", aum=2e6
    )
    assert res_shocked.data["impact_cost"][1] == pytest.approx(expected_impact[1], rel=1e-12)
    assert res_shocked.data["impact_cost"][2] != pytest.approx(expected_impact[2])


def test_zero_impact_coeff_is_identical_to_linear_cost_backtest() -> None:
    from polars.testing import assert_frame_equal

    df = _impact_frame()
    base = vectorized_backtest(df, signal="signal", fee_rate=0.0005, slippage_rate=0.0002)
    zero = vectorized_backtest(
        df,
        signal="signal",
        fee_rate=0.0005,
        slippage_rate=0.0002,
        impact_coeff=0.0,
        adv_col="adv",
        vol_col="sigma",
        aum=1e9,
    )
    assert_frame_equal(base.data, zero.data)
    assert base.summary == zero.summary
    assert "impact_cost" not in zero.data.columns


def test_square_root_impact_guards_invalid_adv_and_volatility() -> None:
    aum = 4e6
    df = pl.DataFrame(
        {
            "close": [100.0, 101.0, 100.0, 101.0, 100.0, 101.0],
            "signal": [1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            "adv_bad": [0.0, -5.0, float("nan"), None, 1e6, 1e6],
            "adv_ok": [1e6] * 6,
            "vol_ok": [0.02] * 6,
            "vol_bad": [0.02, -0.01, float("nan"), None, 0.0, 0.02],
        }
    )
    # turnover [0, 1, 2, 2, 2, 2]
    bad_adv = vectorized_backtest(
        df, signal="signal", impact_coeff=0.5, adv_col="adv_bad", vol_col="vol_ok", aum=aum
    ).data["impact_cost"]
    assert bad_adv.to_list() == pytest.approx(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.5 * 0.02 * 2.0 * math.sqrt(aum * 2.0 / 1e6)], rel=1e-12
    )
    bad_vol = vectorized_backtest(
        df, signal="signal", impact_coeff=0.5, adv_col="adv_ok", vol_col="vol_bad", aum=aum
    ).data["impact_cost"]
    assert bad_vol.to_list() == pytest.approx(
        [0.0, 0.5 * 0.02 * 1.0 * math.sqrt(aum / 1e6), 0.0, 0.0, 0.0, 0.0], rel=1e-12
    )
    assert bad_adv.is_finite().all()
    assert bad_vol.is_finite().all()


def test_square_root_impact_panel_lags_within_asset_and_aggregates() -> None:
    panel = pl.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02", "2026-01-03"] * 2,
            "ticker": ["A"] * 3 + ["B"] * 3,
            "close": [10.0, 11.0, 12.0, 20.0, 19.0, 21.0],
            "w": [0.5, 0.25, 0.5, -0.5, -0.25, 0.5],
            "adv": [1e6, 2e6, 3e6, 4e6, 5e6, 6e6],
            "sigma": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
        }
    )
    kwargs = {
        "signal": "w",
        "group_by": "ticker",
        "time_col": "date",
        "signal_lag": 0,
        "impact_coeff": 0.5,
        "adv_col": "adv",
        "vol_col": "sigma",
        "aum": 1e6,
    }
    per_asset = vectorized_backtest(panel, aggregate_portfolio=False, **kwargs).data
    a = per_asset.filter(pl.col("ticker") == "A")
    b = per_asset.filter(pl.col("ticker") == "B")
    # First bar of each asset has no lagged ADV, so B never inherits A's last row.
    assert a["impact_cost"].to_list() == pytest.approx(
        [0.0, 0.5 * 0.01 * 0.25 * math.sqrt(0.25), 0.5 * 0.02 * 0.25 * math.sqrt(0.25 / 2.0)],
        rel=1e-12,
    )
    assert b["impact_cost"].to_list() == pytest.approx(
        [0.0, 0.5 * 0.04 * 0.25 * math.sqrt(0.25 / 4.0), 0.5 * 0.05 * 0.75 * math.sqrt(0.75 / 5.0)],
        rel=1e-12,
    )

    agg = vectorized_backtest(panel, aggregate_portfolio=True, **kwargs).data
    by_date = per_asset.group_by("date").agg(pl.col("impact_cost").sum()).sort("date")
    assert agg["impact_cost"].to_list() == pytest.approx(by_date["impact_cost"].to_list())
    assert (agg["cost"] >= agg["impact_cost"]).all()


def test_square_root_impact_carries_liquidity_through_halted_bars() -> None:
    sparse = pl.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]
            + ["2026-01-01", "2026-01-02", "2026-01-04"],
            "ticker": ["A"] * 4 + ["B"] * 3,
            "close": [100.0, 101.0, 102.0, 103.0, 50.0, 51.0, 52.0],
            "sig": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0],
            "adv": [1e6, 1e6, 1e6, 1e6, 1e6, 4e6, 9e6],
            "sigma": [0.02] * 7,
        }
    )
    res = vectorized_backtest(
        sparse,
        signal="sig",
        group_by="ticker",
        time_col="date",
        aggregate_portfolio=False,
        signal_lag=0,
        regularize_calendar=True,
        impact_coeff=0.5,
        adv_col="adv",
        vol_col="sigma",
        aum=1e6,
    )
    b_rows = res.data.filter(pl.col("ticker") == "B").sort("date")
    # B is halted on 2026-01-03, so the 2026-01-04 trade is priced off the 2026-01-02 ADV.
    assert b_rows["turnover"].to_list() == pytest.approx([0.5, 0.0, 0.0, 0.5])
    assert b_rows["impact_cost"][3] == pytest.approx(
        0.5 * 0.02 * 0.5 * math.sqrt(1e6 * 0.5 / 4e6), rel=1e-12
    )


def test_square_root_impact_sharpe_decays_with_aum_in_closed_form() -> None:
    n = 60
    df = pl.DataFrame(
        {
            "close": [100.0 * (1.0 + 0.001 * i) + (0.5 if i % 2 else -0.5) for i in range(n)],
            "signal": [-1.0 if i % 2 else 1.0 for i in range(n)],
            "adv": [5e6] * n,
            "sigma": [0.01] * n,
        }
    )
    base = vectorized_backtest(df, signal="signal", signal_lag=1, compound=False)
    sharpes = []
    for aum in (1e4, 1e5, 1e6, 1e7):
        res = vectorized_backtest(
            df,
            signal="signal",
            signal_lag=1,
            compound=False,
            impact_coeff=0.3,
            adv_col="adv",
            vol_col="sigma",
            aum=aum,
        )
        # Every bar after the first two flips the sign, so turnover is 2 and drag is constant.
        drag = 0.3 * 0.01 * 2.0 * math.sqrt(aum * 2.0 / 5e6)
        assert res.data["impact_cost"][2:].to_list() == pytest.approx([drag] * (n - 2), rel=1e-12)
        assert res["total_cost"] == pytest.approx(res.data["impact_cost"].sum(), rel=1e-12)
        mean_gap = base.data["net_return"].mean() - res.data["net_return"].mean()
        assert mean_gap == pytest.approx(res.data["impact_cost"].sum() / n, rel=1e-9)
        sharpes.append(res["sharpe_ratio"])
    assert all(x > y for x, y in zip(sharpes, sharpes[1:], strict=False))
    assert base["sharpe_ratio"] > sharpes[0]


def test_square_root_impact_lazy_and_namespace_parity() -> None:
    from polars.testing import assert_frame_equal

    df = _impact_frame()
    kwargs = {
        "signal": "signal",
        "fee_rate": 0.0005,
        "impact_coeff": 0.7,
        "adv_col": "adv",
        "vol_col": "sigma",
        "aum": 3e6,
    }
    eager = vectorized_backtest(df, **kwargs)
    lazy = vectorized_backtest(df.lazy(), **kwargs)
    ns_df = df.anta.backtest(**kwargs)
    ns_lf = df.lazy().ta.backtest(**kwargs)
    for other in (lazy, ns_df, ns_lf):
        assert_frame_equal(eager.data, other.data)
        assert eager.summary == other.summary


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"impact_coeff": -0.1}, "impact_coeff must be a finite non-negative"),
        ({"impact_coeff": float("nan")}, "impact_coeff must be a finite non-negative"),
        ({"impact_coeff": float("inf")}, "impact_coeff must be a finite non-negative"),
        ({"impact_coeff": 0.5, "vol_col": "sigma", "aum": 1e6}, "requires adv_col"),
        ({"impact_coeff": 0.5, "adv_col": "adv", "aum": 1e6}, "requires adv_col"),
        ({"impact_coeff": 0.5, "adv_col": "adv", "vol_col": "sigma"}, "requires adv_col"),
        ({"impact_coeff": 0.5, "adv_col": "adv", "vol_col": "sigma", "aum": 0.0}, "aum"),
        ({"impact_coeff": 0.5, "adv_col": "adv", "vol_col": "sigma", "aum": -1.0}, "aum"),
        ({"aum": float("nan")}, "aum"),
        ({"aum": float("inf")}, "aum"),
        ({"annualization": float("nan")}, "annualization"),
        ({"annualization": float("inf")}, "annualization"),
    ],
)
def test_square_root_impact_validation_guards(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        vectorized_backtest(_impact_frame(), signal="signal", **kwargs)


def _impact_panel() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02", "2026-01-03"] * 2,
            "ticker": ["A"] * 3 + ["B"] * 3,
            "close": [10.0, 11.0, 12.0, 20.0, 19.0, 21.0],
            "w": [0.5, 0.25, 0.5, -0.5, -0.25, 0.5],
            "adv": [1e6, 2e6, 3e6, 4e6, 5e6, 6e6],
            "sigma": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
        }
    )


def test_square_root_impact_uses_time_order_and_keeps_input_row_order() -> None:
    from polars.testing import assert_frame_equal

    kwargs: dict[str, Any] = {
        "signal": "w",
        "group_by": "ticker",
        "time_col": "date",
        "aggregate_portfolio": False,
        "impact_coeff": 0.5,
        "adv_col": "adv",
        "vol_col": "sigma",
        "aum": 1e6,
    }
    panel = _impact_panel()
    base = vectorized_backtest(panel, **kwargs).data
    for scrambled in (panel.reverse(), panel.sample(fraction=1.0, shuffle=True, seed=3)):
        res = vectorized_backtest(scrambled, **kwargs).data
        assert res.select("ticker", "date").equals(scrambled.select("ticker", "date"))
        assert_frame_equal(res.sort("ticker", "date"), base)

    single = panel.filter(pl.col("ticker") == "A")
    one_kwargs = {**kwargs, "group_by": None}
    fwd = vectorized_backtest(single, **one_kwargs).data
    rev = vectorized_backtest(single.reverse(), **one_kwargs).data
    assert_frame_equal(rev.reverse(), fwd)
    # Lagged positions [0, 0.5, 0.25], so the 0.5 trade on the second bar uses the first bar's inputs.
    assert fwd["impact_cost"][1] == pytest.approx(0.5 * 0.01 * 0.5 * math.sqrt(0.5), rel=1e-12)


def test_square_root_impact_rejects_duplicate_keys() -> None:
    panel = _impact_panel()
    dup = pl.concat([panel, panel.head(1)])
    kwargs: dict[str, Any] = {
        "signal": "w",
        "time_col": "date",
        "impact_coeff": 0.5,
        "adv_col": "adv",
        "vol_col": "sigma",
        "aum": 1e6,
    }
    for regularize in (False, True):
        with pytest.raises(ValueError, match="unique"):
            vectorized_backtest(dup, group_by="ticker", regularize_calendar=regularize, **kwargs)
    with pytest.raises(ValueError, match="unique"):
        vectorized_backtest(dup.lazy(), group_by="ticker", **kwargs)
    with pytest.raises(ValueError, match="unique"):
        vectorized_backtest(dup.filter(pl.col("ticker") == "A"), **kwargs)


def test_square_root_impact_halt_keeps_missing_liquidity_missing() -> None:
    sparse = pl.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]
            + ["2026-01-01", "2026-01-02", "2026-01-04"],
            "ticker": ["A"] * 4 + ["B"] * 3,
            "close": [100.0, 101.0, 102.0, 103.0, 50.0, 51.0, 52.0],
            "sig": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0],
            "adv": [1e6, 1e6, 1e6, 1e6, 1e6, None, 9e6],
            "sigma": [0.02] * 7,
        }
    )
    res = vectorized_backtest(
        sparse,
        signal="sig",
        group_by="ticker",
        time_col="date",
        aggregate_portfolio=False,
        signal_lag=0,
        regularize_calendar=True,
        impact_coeff=0.5,
        adv_col="adv",
        vol_col="sigma",
        aum=1e6,
    )
    b_rows = res.data.filter(pl.col("ticker") == "B").sort("date")
    # The last real bar before the halt has no ADV, so the reopening trade is unpriced.
    assert b_rows["turnover"][3] == pytest.approx(0.5)
    assert b_rows["impact_cost"][3] == 0.0


def test_regularized_halt_holds_vol_targeted_position() -> None:
    dates = [f"2026-01-{d:02d}" for d in range(1, 13)]
    halted = {"2026-01-07", "2026-01-08", "2026-01-09"}
    a_close = [100.0, 103.0, 99.0, 104.0, 98.0, 105.0, 97.0, 106.0, 96.0, 107.0, 95.0, 108.0]
    b_close = [50.0, 51.0, 49.5, 52.0, 48.0, 53.0, 47.0, 54.0, 46.0, 55.0, 45.0, 56.0]
    rows = [("A", d, c) for d, c in zip(dates, a_close, strict=True)] + [
        ("B", d, c) for d, c in zip(dates, b_close, strict=True) if d not in halted
    ]
    sparse = pl.DataFrame(rows, schema=["ticker", "date", "close"], orient="row").with_columns(
        pl.lit(0.5).alias("sig"), pl.lit(1e6).alias("adv"), pl.lit(0.02).alias("sigma")
    )
    res = vectorized_backtest(
        sparse,
        signal="sig",
        group_by="ticker",
        time_col="date",
        aggregate_portfolio=False,
        regularize_calendar=True,
        vol_target=0.1,
        vol_lookback=3,
        impact_coeff=0.5,
        adv_col="adv",
        vol_col="sigma",
        aum=1e6,
    ).data
    b_rows = res.filter(pl.col("ticker") == "B").sort("date")
    on_halt = b_rows.filter(pl.col("date").is_in(sorted(halted)))
    assert on_halt["turnover"].to_list() == [0.0, 0.0, 0.0]
    assert on_halt["impact_cost"].to_list() == [0.0, 0.0, 0.0]
    last_real = b_rows.filter(pl.col("date") == "2026-01-06")["position"][0]
    assert on_halt["position"].to_list() == pytest.approx([last_real] * 3)
    # Vol targeting is active, so the held size differs from the raw 0.5 signal.
    assert last_real != pytest.approx(0.5)


def test_reversed_input_summary_and_trades_follow_time_order() -> None:
    df = pl.DataFrame(
        {"date": ["d1", "d2", "d3"], "close": [100.0, 110.0, 121.0], "sig": [1.0, 1.0, 0.0]}
    )
    fwd = vectorized_backtest(df, signal="sig", time_col="date")
    rev = vectorized_backtest(df.reverse(), signal="sig", time_col="date")
    assert fwd["final_equity"] == pytest.approx(1.21)
    assert rev.summary == fwd.summary
    assert rev.data["date"].to_list() == ["d3", "d2", "d1"]
    fwd_trades, rev_trades = fwd.trades(), rev.trades()
    assert fwd_trades.select("entry_time", "exit_time").rows() == [("d2", "d3")]
    assert rev_trades.select("entry_time", "exit_time").rows() == [("d2", "d3")]
    # Ledger indices point at rows of .data, which keeps the input order.
    assert rev_trades.select("entry_index", "exit_index").rows() == [(1, 0)]
    assert rev.data["date"][1] == "d2"

    panel = _impact_panel()
    kwargs: dict[str, Any] = {"signal": "w", "group_by": "ticker", "time_col": "date"}
    base = vectorized_backtest(panel, aggregate_portfolio=False, **kwargs)
    flipped = vectorized_backtest(panel.reverse(), aggregate_portfolio=False, **kwargs)
    assert flipped["n_round_trips"] == base["n_round_trips"]
    assert (
        flipped.trades()
        .sort("entry_time", "exit_time")
        .select("side", "entry_time", "exit_time")
        .rows()
        == base.trades()
        .sort("entry_time", "exit_time")
        .select("side", "entry_time", "exit_time")
        .rows()
    )


@pytest.mark.parametrize("lazy", [False, True])
def test_regularized_halt_does_not_move_no_trade_buffer_state(lazy: bool) -> None:
    dates = [f"2026-01-{d:02d}" for d in range(1, 13)]
    halted = {"2026-01-08", "2026-01-09"}
    a_close = [99.7361, 101.0218, 101.234, 100.1552, 100.8822, 103.5478]
    a_close += [105.5278, 104.053, 101.4526, 100.1958, 100.2786, 95.7224]
    b_close = [49.7817, 48.5565, 47.8506, 47.3326, 47.0341, 47.4229]
    b_close += [48.4221, 48.2977, 49.6359, 48.9799, 49.3255, 50.2248]
    rows = [("A", d, c) for d, c in zip(dates, a_close, strict=True)] + [
        ("B", d, c) for d, c in zip(dates, b_close, strict=True) if d not in halted
    ]
    sparse = pl.DataFrame(rows, schema=["ticker", "date", "close"], orient="row").with_columns(
        pl.lit(0.5).alias("sig")
    )
    res = vectorized_backtest(
        sparse.lazy() if lazy else sparse,
        signal="sig",
        group_by="ticker",
        time_col="date",
        aggregate_portfolio=False,
        regularize_calendar=True,
        vol_target=0.3,
        vol_lookback=4,
        no_trade_buffer=0.05,
    ).data
    b_rows = res.filter(pl.col("ticker") == "B").sort("date")
    held = b_rows["position"][6]
    # The reopening target is within the buffer of the held position, so nothing trades.
    assert b_rows["position"][7:10].to_list() == [held] * 3
    assert b_rows["turnover"][7:10].to_list() == [0.0, 0.0, 0.0]
