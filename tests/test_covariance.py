"""Analytical Quadratic-Inverse Shrinkage (Ledoit & Wolf, 2022) tests."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import polars_anta as pa
from polars_anta.allocation import combine_alphas_walkforward
from polars_anta.covariance import (
    ledoit_wolf_shrinkage,
    nearest_spd,
    nonlinear_shrinkage_qis,
    sample_covariance,
)


def _spiked_sample(seed: int, k_cols: int, ratio: float) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    spikes = np.array([20.0, 10.0, 5.0, 3.0, 2.0])
    spectrum = np.ones(k_cols)
    spectrum[: spikes.size] = spikes
    basis, _ = np.linalg.qr(rng.normal(size=(k_cols, k_cols)))
    truth = basis @ np.diag(spectrum) @ basis.T
    t_obs = int(round(k_cols / ratio))
    chol = np.linalg.cholesky(truth + 1e-10 * np.eye(k_cols))
    x = rng.normal(size=(t_obs, k_cols)) @ chol.T
    return truth, x


@pytest.mark.parametrize("ratio", [0.2, 0.5, 0.8, 1.2])
def test_qis_strictly_beats_baselines_on_spiked_spectrum(ratio: float) -> None:
    errors: dict[str, list[float]] = {"sample": [], "lw": [], "qis": []}
    conds: dict[str, list[float]] = {"sample": [], "lw": [], "qis": []}
    for seed in range(5):
        truth, x = _spiked_sample(seed, 60, ratio)
        est_sample = sample_covariance(x)
        est_lw, _ = ledoit_wolf_shrinkage(x)
        est_qis = nonlinear_shrinkage_qis(x)
        for name, est in (("sample", est_sample), ("lw", est_lw), ("qis", est_qis)):
            errors[name].append(float(np.linalg.norm(est - truth) / np.linalg.norm(truth)))
            conds[name].append(float(np.linalg.cond(est)))
    mean_err = {k: float(np.mean(v)) for k, v in errors.items()}
    med_cond = {k: float(np.median(v)) for k, v in conds.items()}
    assert mean_err["qis"] < mean_err["sample"]
    assert mean_err["qis"] < mean_err["lw"]
    assert med_cond["qis"] < med_cond["sample"]
    assert med_cond["qis"] < med_cond["lw"]


@pytest.mark.parametrize("ratio", [0.2, 0.8, 1.0, 1.2, 2.0])
def test_qis_output_is_spd_for_all_regimes(ratio: float) -> None:
    _, x = _spiked_sample(3, 40, ratio)
    est = nonlinear_shrinkage_qis(x)
    assert est.shape == (40, 40)
    assert np.all(np.isfinite(est))
    assert np.allclose(est, est.T, atol=1e-10)
    assert float(np.min(np.linalg.eigvalsh(est))) > 0.0
    assert np.allclose(est, nearest_spd(est), atol=1e-8)


def test_qis_preserves_trace_centered_and_uncentered() -> None:
    _, x = _spiked_sample(5, 30, 0.5)
    est = nonlinear_shrinkage_qis(x)
    x_c = x - np.mean(x, axis=0, keepdims=True)
    s_unbiased_trace = float(np.trace((x_c.T @ x_c) / float(x.shape[0] - 1)))
    assert float(np.trace(est)) == pytest.approx(s_unbiased_trace, rel=1e-6)

    est_c = nonlinear_shrinkage_qis(x_c, assume_centered=True)
    s_mle_trace = float(np.trace((x_c.T @ x_c) / float(x.shape[0])))
    assert float(np.trace(est_c)) == pytest.approx(s_mle_trace, rel=1e-6)


def test_qis_accepts_polars_frame_lazy_and_exclude() -> None:
    _, x = _spiked_sample(1, 8, 0.5)
    frame = pl.DataFrame({f"a{i}": x[:, i] for i in range(8)})
    frame = frame.with_columns(pl.Series("label", ["x"] * frame.height))
    est = nonlinear_shrinkage_qis(frame, exclude=("label",))
    est_lazy = nonlinear_shrinkage_qis(frame.lazy(), exclude=("label",))
    assert est.shape == (8, 8)
    assert np.all(np.linalg.eigvalsh(est) > 0.0)
    assert np.allclose(est, est_lazy, atol=1e-12)
    assert pa.nonlinear_shrinkage_qis is nonlinear_shrinkage_qis


def test_qis_edge_cases_nonfinite_single_col_zeros_and_custom_bw() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(80, 3))
    x[0, 1] = np.nan
    est = nonlinear_shrinkage_qis(x)
    assert est.shape == (3, 3)
    assert np.all(np.isfinite(est))

    est_bw = nonlinear_shrinkage_qis(x, bandwidth=0.25)
    assert est_bw.shape == (3, 3)
    assert float(np.min(np.linalg.eigvalsh(est_bw))) > 0.0

    col = rng.normal(size=(50, 1))
    est1 = nonlinear_shrinkage_qis(col)
    assert est1.shape == (1, 1)
    assert est1[0, 0] == pytest.approx(float(np.var(col[:, 0], ddof=1)), rel=1e-6)

    zeros = np.zeros((20, 4), dtype=np.float64)
    est_zero = nonlinear_shrinkage_qis(zeros, eps=1e-6)
    assert np.allclose(est_zero, np.eye(4) * 1e-6, atol=1e-12)


def test_qis_rejects_bad_bandwidth() -> None:
    x = np.random.default_rng(0).normal(size=(30, 4))
    with pytest.raises(ValueError, match="bandwidth"):
        nonlinear_shrinkage_qis(x, bandwidth=0.0)
    with pytest.raises(ValueError, match="bandwidth"):
        nonlinear_shrinkage_qis(x, bandwidth=np.nan)


def test_qis_is_deterministic() -> None:
    _, x = _spiked_sample(2, 12, 0.6)
    first = nonlinear_shrinkage_qis(x)
    second = nonlinear_shrinkage_qis(x)
    assert np.array_equal(first, second)


def test_combine_alphas_walkforward_with_qis() -> None:
    rng = np.random.default_rng(42)
    n_dates, n_assets = 25, 30
    dates = np.repeat(np.arange(n_dates), n_assets)
    assets = np.tile([f"S{i:02d}" for i in range(n_assets)], n_dates)
    a1 = rng.normal(size=n_dates * n_assets)
    a2 = rng.normal(size=n_dates * n_assets)
    a3 = rng.normal(size=n_dates * n_assets)
    fwd = 0.015 * a1 + 0.010 * a2 + rng.normal(0.0, 0.05, size=n_dates * n_assets)
    df = pl.DataFrame(
        {"date": dates, "symbol": assets, "a1": a1, "a2": a2, "a3": a3, "fwd_ret": fwd}
    )
    res = combine_alphas_walkforward(
        df,
        factor_cols=["a1", "a2", "a3"],
        return_col="fwd_ret",
        time_col="date",
        lookback=8,
        embargo=1,
        cov_estimator="qis",
    )
    assert res.weights_history.height == n_dates - 8 - 1
    assert res.data.height == (n_dates - 8 - 1) * n_assets
    w_mat = res.weights_history.select(["w_a1", "w_a2", "w_a3"]).to_numpy()
    assert np.all(np.isfinite(w_mat))
    assert np.allclose(np.sum(w_mat, axis=1), 1.0, atol=1e-5)
