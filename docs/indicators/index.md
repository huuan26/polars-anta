# API Reference & Indicator Catalog

`polars-anta` provides **241 public functions** (246 exports in `__all__`, including structured result containers `AlphaDiagnosticReport`, `OptimizationResult`, `WalkForwardAllocationResult`, `BacktestResult`, and `FalsificationResult`) organized across specialised modules for cross-sectional alpha engineering, cost-aware portfolio allocation, statistical falsification, microstructure, and signal primitives:

| Domain / Module | Functions | Key Functionality | API Reference |
| :--- | :---: | :--- | :--- |
| **0. Cross-Sectional Alpha Engineering** (`conditioning`, `diagnostics`, `covariance`, `allocation`) | 17 | `cs_gaussianize`, FWL `neutralize_panel`, batched 3D SVD `lowdin_matrix` & `orthogonalize_panel`, `collinearity_summary`, `analyze_alpha`, `marginal_alpha_report`, `ledoit_wolf_shrinkage`, `marchenko_pastur_denoise`, `solve_fista`, causal `combine_alphas_walkforward` | [Alpha Engineering API ->](alpha-engineering.md) |
| **1. Trend & Overlays** (`polars_anta.trend`) | 28 | Moving averages (`sma`, `ema`, `hma`, `kama`, `t3`, `alma`), `heikin_ashi`, `supertrend`, `ichimoku`, `adx`, `psar`, `ssl_channel`, `pivot_points` | [Trend API →](trend.md) |
| **2. Momentum Oscillators** (`polars_anta.momentum`) | 23 | `rsi`, `macd`, `ppo`, `stochastic`, `stoch_rsi`, `squeeze_momentum`, `stc`, `tsi`, `fisher_transform`, `cci`, `williams_r`, `kst` | [Momentum API →](momentum.md) |
| **3. Volatility & Channels** (`polars_anta.volatility`) | 20 | `atr`, `natr`, `bollinger_bands`, `keltner_channels`, `donchian_channels`, `chandelier_exit`, `parkinson_volatility`, `garman_klass_volatility`, `rogers_satchell_volatility`, `yang_zhang_volatility`, `ulcer_index` | [Volatility API →](volatility.md) |
| **4. Volume, Session VWAP & Flow** (`polars_anta.volume`) | 16 | `vwap`, `vwap_bands`, `session_vwap`, `obv`, `cmf`, `mfi`, `adl`, `klinger`, `force_index`, `nvi`, `pvi`, `vpci`, `vr` | [Volume API →](volume.md) |
| **5. Quantitative Statistics & FFD** (`polars_anta.stats`) | 15 | `frac_diff` (Fixed-Window Fractional Differentiation), `zscore`, `percentile_rank`, `skewness`, `kurtosis`, `rolling_cov`, `rolling_corr`, `rolling_beta`, `rolling_alpha`, closed-form OLS `linear_regression_*` (`slope`, `intercept`, `angle`, `forecast`, `r2`, `stderr`) | [Statistics API →](stats.md) |
| **6. Alpha, Microstructure & Futures** (`polars_anta.alpha`) | 71 | `cs_rank`, `cs_zscore`, `cs_winsorize`, `neutralize`, `orthogonalize`, `vpin`, `ofi`, `futures_basis`, `oi_regime`, `amihud_illiquidity`, `roll_spread`, `corwin_schultz_spread`, `kyle_lambda`, `hurst_exponent`, 33 formulaic alphas | [Alpha & Microstructure API →](alpha.md) |
| **7. AFML Labeling, Evaluation & Backtest** (`evaluation`, `backtest`) | 28 | `triple_barrier_labels`, `trend_scanning_labels`, `ic_summary` (Newey-West HAC), `ic_decay`, `value_at_risk`, `conditional_var`, `omega_ratio`, `tail_ratio`, `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`, `vectorized_backtest`, `BacktestResult.trades` (MAE/MFE), `parameter_sweep` | [Evaluation & Backtest API →](evaluation-and-backtest.md) |
| **8. Information Bars & Roll Stitching** (`polars_anta.resample`) | 6 | `resample_ohlcv`, `resample_volume_bars`, `resample_dollar_bars`, `resample_imbalance_bars`, `stitch_futures_roll`, `validate_ohlcv` | [Resampling & Bars Guide →](../guides/resampling-and-dataframe-api.md) |
| **9. Statistical Inference & Falsification** (`polars_anta.inference`) | 19 | `stationary_bootstrap_indices`, `bootstrap_test`, `adjust_pvalues`, `romano_wolf`, `spa_test`, `pbo_cscv`, `label_end_times`, `sample_uniqueness`, `CPCV`, `empirical_bayes_shrinkage`, `oos_r2`, `clark_west_test`, `diebold_mariano_test`, `cusum_mean_test`, `breakeven_cost`, `falsify_factors`, `sweep_robustness` | [Inference API →](inference.md) |

---

## Architectural Module Map

```text
polars_anta/
├── conditioning.py # Rank-Gaussianize, FWL group+risk neutralize, batched 3D Lowdin SVD & VIF
├── diagnostics.py  # Alphalens-grade analyze_alpha tearsheet (margin bps, ADV tiers), estimate_capacity & marginal_alpha_report
├── covariance.py   # Loop-free BLAS Ledoit-Wolf shrinkage, Marchenko-Pastur RMT denoiser & SPD projection
├── allocation.py   # Joint box-simplex + L1 proximal FISTA solver & causal embargo walk-forward allocator
├── trend/          # Moving averages, adaptive filters, Heikin-Ashi & structural pivots (_moving_averages, _channels, _overlays)
├── momentum/       # Velocity oscillators, Gaussian Fisher transform & squeeze detectors (_oscillators, _trend_momentum)
├── volatility.py   # Parkinson/Garman-Klass/Rogers-Satchell/Yang-Zhang variance, Wilder ATR stops & price channels
├── volume.py       # Session-anchored VWAP, VWAP bands & money flow
├── stats.py        # Rolling moments, CAPM beta/alpha, closed-form OLS & FFD (frac_diff)
├── alpha/          # Cross-sectional ops, Gram-Schmidt orthogonalize, VPIN/OFI, futures_basis & 33 formulaic alphas (_primitives, _microstructure, _wq_001_015, _wq_016_101)
├── evaluation/     # Triple-Barrier, Trend-Scanning, Rank IC/ICIR, Newey-West HAC, IC decay & PSR/DSR (_metrics, _factors, _labeling)
├── inference/      # Stationary bootstrap, Romano-Wolf, SPA, CSCV PBO, Empirical Bayes & falsify_factors (_validation, _bootstrap, _overfitting, _panel)
├── backtest/       # Execution-realistic vectorized backtester, calendar regularization, MAE/MFE ledger & parameter_sweep (_signals, _trades, _helpers, _engine)
├── resample.py     # Time bars, Volume/Dollar/Imbalance bars, continuous futures roll & validation
└── namespace/      # Dual .anta and .ta registration across pl.Expr, pl.DataFrame & pl.LazyFrame (_binders, _expr_ns, _frame_specs, _frame_ns)
```

---

## Three Interchangeable Invocation Patterns

Every indicator and quantitative primitive in `polars-anta` can be called via three equivalent interfaces:

```python
import polars as pl
import polars_anta as pa  # Registers .anta and .ta on Expr, DataFrame, and LazyFrame

# 1. Expression Namespace (.anta or .ta) — composable inside .select() / .with_columns()
df = df.with_columns(
    pl.col("close").anta.frac_diff(d=0.4, window=20).over("symbol").alias("close_ffd"),
    pl.col("close").ta.rsi(14).over("symbol").alias("rsi_14"),
)

# 2. DataFrame / LazyFrame Fluent Chaining — end-to-end research & backtesting pipelines
bt = (
    df.anta.validate_ohlcv(group_by="symbol")
    .anta.session_vwap(unnest=True, group_by="symbol")
    .anta.rsi(14, group_by="symbol")
    .anta.backtest(
        entries=pl.col("rsi_14").anta.crosses_above(30, over="symbol"),
        exits=pl.col("rsi_14").anta.crosses_below(70, over="symbol"),
        execution_price="open",
        vol_target=0.15,
        fee_rate=0.0005,
    )
)

# 3. Direct Functional Import — explicit top-level calls
decay_table = pa.ic_decay(df, factor_col="close_ffd", asset_col="symbol", group_by="timestamp")
```
