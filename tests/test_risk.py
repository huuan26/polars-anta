from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from polars_anta.covariance import exponential_covariance
from polars_anta.risk import estimate_factor_risk_model

INDUSTRIES = ["energy", "tech", "util"]


def _panel(
    n_dates: int = 40, n_assets: int = 30, noise: float = 0.0, seed: int = 0
) -> tuple[pl.DataFrame, np.ndarray]:
    """Panel whose returns follow the model exactly on lagged exposures; returns (df, true f per date)."""
    rng = np.random.default_rng(seed)
    ind = np.array(INDUSTRIES)[np.arange(n_assets) % 3]
    cap = rng.uniform(1.0, 4.0, size=(n_dates + 1, n_assets))
    mom = rng.normal(size=(n_dates + 1, n_assets))
    rows, true = [], []
    for t in range(n_dates + 1):
        f_ind = rng.normal(scale=0.01, size=3)
        if t > 0:
            c = np.array([cap[t - 1, ind == k].sum() for k in INDUSTRIES])
            f_ind -= c @ f_ind / c.sum()  # satisfy the cap-weighted constraint exactly
        f_mkt, f_mom = rng.normal(scale=0.01, size=2)
        true.append([f_mkt, *f_ind, f_mom])
        for i in range(n_assets):
            r = 0.0
            if t > 0:
                r = (
                    f_mkt
                    + f_ind[INDUSTRIES.index(ind[i])]
                    + f_mom * mom[t - 1, i]
                    + noise * rng.normal()
                )
            rows.append((t, f"A{i:02d}", ind[i], cap[t, i], mom[t, i], r))
    df = pl.DataFrame(rows, schema=["date", "ticker", "sector", "cap", "mom", "ret"], orient="row")
    return df, np.array(true[1:])


def _fit(df: pl.DataFrame, **kwargs: object):
    return estimate_factor_risk_model(
        df, "ret", style_cols=["mom"], industry_col="sector", weights_col="cap", **kwargs
    )


def test_noiseless_panel_recovers_factor_returns_on_lagged_exposures() -> None:
    df, true = _panel()
    model = _fit(df)
    assert model.factor_names == ["market", "sector_energy", "sector_tech", "sector_util", "mom"]
    assert model.factor_returns["date"].to_list() == list(
        range(1, 41)
    )  # date 0 has no prior exposures
    np.testing.assert_allclose(
        model.factor_returns.select(model.factor_names).to_numpy(), true, atol=1e-12
    )
    np.testing.assert_allclose(
        model.specific_returns["specific_return"].to_numpy(), 0.0, atol=1e-12
    )


def test_noisy_fit_satisfies_constraint_and_weighted_orthogonality() -> None:
    df, _ = _panel(noise=0.02, seed=1)
    model = _fit(df)
    lagged = (
        df.sort("ticker", "date")
        .with_columns(pl.col("cap", "mom", "sector").shift(1).over("ticker"))
        .drop_nulls()
    )
    j = lagged.join(model.specific_returns, on=["date", "ticker"]).join(
        model.factor_returns, on="date"
    )
    for (date,), g in j.group_by("date"):
        w = g["cap"].to_numpy()
        u = g["specific_return"].to_numpy()
        c = np.array([w[(g["sector"] == k).to_numpy()].sum() for k in INDUSTRIES])
        f_ind = g.select(f"sector_{k}" for k in INDUSTRIES).row(0)
        assert abs(c @ np.array(f_ind)) < 1e-12, date
        # Residual is orthogonal to the market, to each style and to every constrained industry direction.
        assert abs(w @ u) < 1e-12
        assert abs((w * g["mom"].to_numpy()) @ u) < 1e-12
        d = np.column_stack([(g["sector"] == k).to_numpy() for k in INDUSTRIES]).astype(float)
        for k in range(1, 3):
            direction = d[:, k] - d[:, 0] * c[k] / c[0]
            assert abs((w * direction) @ u) < 1e-12


def test_absent_industry_gets_null_return_and_others_unchanged() -> None:
    df, true = _panel()
    # No "util" asset has a row on date 10, so that industry is absent from date 10's regression.
    dropped = df.filter(~((pl.col("date") == 10) & (pl.col("sector") == "util")))
    model = _fit(dropped)
    row = model.factor_returns.filter(pl.col("date") == 10)
    assert row["sector_util"].item() is None
    assert np.isfinite(model.factor_covariance).all()
    # The constraint now spans only the present industries, so the other dates still recover exactly.
    other = model.factor_returns.filter(~pl.col("date").is_in([10, 11]))
    np.testing.assert_allclose(
        other.select(model.factor_names).to_numpy(),
        np.delete(true, [9, 10], axis=0),
        atol=1e-12,
    )


@pytest.mark.parametrize("scale", [1e-20, 1e14])
def test_factor_returns_do_not_depend_on_the_scale_of_the_weights(scale: float) -> None:
    # Date 10 has no "util" row, so its pinned diagonal of 1 sits beside weight-sized entries.
    df, _ = _panel(noise=0.02, seed=3)
    df = df.filter(~((pl.col("date") == 10) & (pl.col("sector") == "util")))
    base = _fit(df)
    scaled = _fit(df.with_columns(pl.col("cap") * scale))
    np.testing.assert_allclose(
        scaled.factor_returns.select(base.factor_names).fill_null(0.0).to_numpy(),
        base.factor_returns.select(base.factor_names).fill_null(0.0).to_numpy(),
        rtol=1e-9,
        atol=1e-15,
    )


def test_factor_returns_do_not_depend_on_later_rows() -> None:
    df, _ = _panel(noise=0.02, seed=2)
    full = _fit(df).factor_returns
    prefix = _fit(df.filter(pl.col("date") <= 25)).factor_returns
    np.testing.assert_allclose(
        prefix.select(pl.exclude("date")).to_numpy(),
        full.filter(pl.col("date") <= 25).select(pl.exclude("date")).to_numpy(),
        atol=1e-14,
    )


def test_factor_covariance_without_lags_or_shrinkage_is_exponential_covariance() -> None:
    df, _ = _panel(noise=0.02, seed=3)
    model = _fit(
        df, newey_west_lags=0, shrink_factor_covariance=False, factor_half_life=15.0, eps=1e-18
    )
    f = model.factor_returns.select(model.factor_names).to_numpy()
    np.testing.assert_allclose(
        model.factor_covariance, exponential_covariance(f, half_life=15.0, eps=1e-18), rtol=1e-10
    )


def test_newey_west_and_shrinkage_keep_covariance_positive_definite() -> None:
    df, _ = _panel(n_dates=12, noise=0.02, seed=4)
    for lags in (0, 3, 50):
        cov = _fit(df, newey_west_lags=lags).factor_covariance
        np.testing.assert_allclose(cov, cov.T)
        assert np.linalg.eigvalsh(cov).min() > 0.0


def test_specific_variance_without_shrinkage_is_ewm_variance() -> None:
    df, _ = _panel(noise=0.02, seed=5)
    model = _fit(df, specific_shrinkage=0.0, specific_half_life=10.0)
    expected = (
        model.specific_returns.group_by("ticker")
        .agg(pl.col("specific_return").ewm_var(half_life=10.0, adjust=True, bias=False).last())
        .sort("ticker")
    )
    np.testing.assert_allclose(
        model.specific_variance["specific_variance"].to_numpy(),
        expected["specific_return"].to_numpy(),
        rtol=1e-12,
    )
    shrunk = _fit(df, specific_shrinkage=1.0, specific_half_life=10.0).specific_variance
    raw_s = np.sqrt(expected["specific_return"].to_numpy())
    new_s = np.sqrt(shrunk["specific_variance"].to_numpy())
    # Shrinkage pulls every volatility toward a common centre, so the dispersion falls.
    assert new_s.std() < raw_s.std()


def test_asset_covariance_is_structured_and_matches_exposures() -> None:
    df, _ = _panel(noise=0.02, seed=6)
    model = _fit(df)
    assets, cov = model.asset_covariance()
    last = df.filter(pl.col("date") == 40).sort("ticker")
    assert assets == last["ticker"].to_list()
    b = model.exposures.select(model.factor_names).to_numpy()
    np.testing.assert_allclose(b[:, 0], 1.0)
    np.testing.assert_allclose(
        b[:, -1], last["mom"].to_numpy()
    )  # last date's own exposures, not lagged
    d = model.specific_variance["specific_variance"].to_numpy()
    np.testing.assert_allclose(cov, b @ model.factor_covariance @ b.T + np.diag(d), rtol=1e-12)
    assert np.linalg.eigvalsh(cov).min() > 0.0


def test_unweighted_styles_only_and_lazy_and_namespaces_agree() -> None:
    df, _ = _panel(noise=0.02, seed=7)
    eager = estimate_factor_risk_model(df, "ret", style_cols=["mom"])
    assert eager.factor_names == ["market", "mom"]
    lazy = estimate_factor_risk_model(df.lazy(), "ret", style_cols=["mom"])
    # Polars' parallel group sums are not order-fixed, so results agree to rounding, not bit for bit.
    for other in (
        lazy,
        df.anta.estimate_factor_risk_model("ret", style_cols=["mom"]),
        df.ta.estimate_factor_risk_model("ret", style_cols=["mom"]),
    ):
        assert other.factor_names == eager.factor_names
        np.testing.assert_allclose(
            other.factor_returns.to_numpy(), eager.factor_returns.to_numpy(), rtol=1e-12, atol=1e-15
        )
        np.testing.assert_allclose(other.factor_covariance, eager.factor_covariance, rtol=1e-10)


def test_invalid_rows_are_skipped() -> None:
    df, true = _panel()
    # A zero weight, a NaN style and a null industry at date 5 remove those assets from date 6.
    bad = df.with_columns(
        pl.when((pl.col("date") == 5) & (pl.col("ticker") == "A00"))
        .then(0.0)
        .otherwise(pl.col("cap"))
        .alias("cap"),
        pl.when((pl.col("date") == 5) & (pl.col("ticker") == "A01"))
        .then(float("nan"))
        .otherwise(pl.col("mom"))
        .alias("mom"),
        pl.when((pl.col("date") == 5) & (pl.col("ticker") == "A02"))
        .then(None)
        .otherwise(pl.col("sector"))
        .alias("sector"),
    )
    model = _fit(bad)
    on6 = model.specific_returns.filter(pl.col("date") == 6)["ticker"].to_list()
    assert not {"A00", "A01", "A02"} & set(on6)
    # date 6's constraint weights change, so only compare dates whose lagged rows are untouched.
    np.testing.assert_allclose(
        model.factor_returns.filter(pl.col("date") != 6).select(model.factor_names).to_numpy(),
        np.delete(true, 5, axis=0),
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"style_cols": []}, "Provide style_cols"),
        ({"factor_half_life": 0.0}, "factor_half_life"),
        ({"specific_half_life": float("inf")}, "specific_half_life"),
        ({"newey_west_lags": -1}, "newey_west_lags"),
        ({"specific_shrinkage": 1.5}, "specific_shrinkage"),
        ({"style_cols": ["market"]}, "reserved"),
    ],
)
def test_validation_errors(kwargs: dict, match: str) -> None:
    df, _ = _panel(n_dates=5)
    df = df.with_columns(pl.col("mom").alias("market"))
    with pytest.raises(ValueError, match=match):
        estimate_factor_risk_model(df, "ret", **{"style_cols": ["mom"], **kwargs})


def test_duplicate_rows_and_too_few_dates_raise() -> None:
    df, _ = _panel(n_dates=5)
    with pytest.raises(ValueError, match="unique"):
        estimate_factor_risk_model(pl.concat([df, df.head(1)]), "ret", style_cols=["mom"])
    with pytest.raises(ValueError, match="At least 2"):
        estimate_factor_risk_model(df.filter(pl.col("date") <= 1), "ret", style_cols=["mom"])
    with pytest.raises(ValueError, match="No usable"):
        estimate_factor_risk_model(df.filter(pl.col("date") == 0), "ret", style_cols=["mom"])
