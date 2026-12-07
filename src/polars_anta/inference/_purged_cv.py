"""Sample-uniqueness weights and Combinatorial Purged Cross-Validation (CPCV)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from ..core import IntoExpr, parse_expr
from ._validation import _normalize_group_by


def _validated_frame(
    df: pl.DataFrame | pl.LazyFrame,
    cols: Sequence[str],
    nullable: Sequence[str] = (),
) -> pl.DataFrame:
    """Collect ``df`` and check that ``cols`` and ``nullable`` exist and ``cols`` has no nulls."""
    frame = df.collect() if isinstance(df, pl.LazyFrame) else df
    needed = list(dict.fromkeys(cols))
    missing = [c for c in [*needed, *nullable] if c not in frame.columns]
    if missing:
        raise ValueError(f"Columns not found in input: {missing}")
    if frame.height == 0:
        raise ValueError("Input must contain at least one row")
    if any(n > 0 for n in frame.select(needed).null_count().row(0)):
        raise ValueError(f"Columns {needed} must not contain null values")
    return frame


def _time_codes(series: Sequence[pl.Series]) -> list[np.ndarray]:
    """Encode null-free timestamp series as exact order-preserving ``int64`` codes on one scale."""
    dtypes = {s.dtype for s in series}
    names = [s.name for s in series]
    if len(dtypes) != 1:
        raise ValueError(
            f"Columns {names} must share the same dtype, got {sorted(map(str, dtypes))}"
        )
    dtype = dtypes.pop()
    if not (dtype.is_temporal() or dtype.is_numeric()):
        raise ValueError(f"Timestamp columns must be temporal or numeric, got {dtype}")
    if dtype.is_float() and any(bool(s.is_nan().any()) for s in series):
        raise ValueError(f"Columns {names} must not contain NaN values")
    raw = np.concatenate([s.to_physical().to_numpy() for s in series])
    _, codes = np.unique(raw, return_inverse=True)
    bounds = np.cumsum([0, *(s.len() for s in series)])
    flat = codes.astype(np.int64).reshape(-1)
    return [flat[bounds[i] : bounds[i + 1]] for i in range(len(series))]


def _group_codes(frame: pl.DataFrame, group_cols: Sequence[str]) -> np.ndarray:
    """Dense integer code per row identifying its ``group_cols`` combination."""
    row_col = "__row"
    while row_col in group_cols:
        row_col += "_"
    ordered = frame.select(group_cols).with_row_index(row_col).sort(group_cols, nulls_last=True)
    changed = pl.any_horizontal([pl.col(c).ne_missing(pl.col(c).shift()) for c in group_cols])
    new_group = (pl.int_range(pl.len()) == 0) | changed
    codes = np.empty(frame.height, dtype=np.int64)
    codes[ordered.get_column(row_col).to_numpy()] = (
        ordered.select(new_group.cast(pl.Int64).cum_sum() - 1).to_series().to_numpy()
    )
    return codes


def label_end_times(
    df: pl.DataFrame | pl.LazyFrame,
    offset: IntoExpr,
    time_col: str,
    group_by: str | Sequence[str] | None = None,
    end_col: str = "t1",
) -> pl.DataFrame:
    """Convert per-row bar offsets into label end timestamps for purging and uniqueness.

    The labelers report how many bars a label spans rather than when it ends. For a row at
    position $s$ within its group, the end timestamp is ``time_col`` at position $s + \\delta$:

    - :func:`polars_anta.triple_barrier_labels`: ``offset = pl.col("tb").struct.field("touch_bars")``
      (the first barrier touch, $\\delta \\in [1, \\text{horizon}]$);
    - :func:`polars_anta.trend_scanning_labels`:
      ``offset = pl.col("ts").struct.field("optimal_window") - 1`` (the regression window
      $[s, s + L^{\\ast} - 1]$).

    Rows must be sorted by ``time_col`` within each group, as the labelers assume. A null
    offset, or one that runs past the end of the group, gives a null end, which
    :func:`sample_uniqueness` treats as a bar without a label.

    :param df: Polars DataFrame or LazyFrame of bars.
    :param offset: Column name or expression holding non-negative integer bar offsets $\\delta$.
    :param time_col: Bar timestamp column, sorted within each group.
    :param group_by: Optional asset column(s); offsets never cross group boundaries.
    :param end_col: Name of the appended end-timestamp column (default ``"t1"``).
    :return: Eager DataFrame equal to the input with ``end_col`` appended (dtype of ``time_col``).
    """
    group_cols = _normalize_group_by(group_by) if group_by is not None else []
    frame = _validated_frame(df, [time_col, *group_cols])

    def _by_group(expr: pl.Expr) -> pl.Expr:
        return expr.over(group_cols) if group_cols else expr

    unsorted = frame.select(_by_group(pl.col(time_col) < pl.col(time_col).shift()).any()).item()
    if unsorted:
        raise ValueError(f"Rows must be sorted by {time_col} within each group")
    delta = parse_expr(offset).cast(pl.Int64)
    if frame.select((delta < 0).any()).item():
        raise ValueError("offset must be non-negative")

    target = pl.int_range(pl.len(), dtype=pl.Int64) + delta
    in_range = pl.when(target < pl.len()).then(target)
    end = _by_group(pl.col(time_col).gather(in_range))
    return frame.with_columns(end.alias(end_col))


def sample_uniqueness(
    df: pl.DataFrame | pl.LazyFrame,
    start_col: str = "t0",
    end_col: str = "t1",
    group_by: str | Sequence[str] | None = None,
    return_col: str | None = None,
) -> pl.DataFrame:
    """Average uniqueness of overlapping labels (López de Prado, 2018, Ch. 4).

    Each row is a label spanning the closed bar interval $[t_{i,0}, t_{i,1}]$. The concurrency
    $c_t$ counts the labels active at bar $t$, and the average uniqueness of label $i$ is

    $$
    c_t = \\sum_j \\mathbb{I}\\left(t \\in [t_{j,0}, t_{j,1}]\\right), \\qquad
    u_i = \\frac{1}{|[t_{i,0}, t_{i,1}]|} \\sum_{t = t_{i,0}}^{t_{i,1}} \\frac{1}{c_t} \\in (0, 1]
    $$

    Bars are the distinct ``start_col`` / ``end_col`` timestamps within each ``group_by`` group.
    Rows with a null ``end_col`` are bars without a label: they extend the bar grid (and supply
    $r_t$) but receive null weights. Passing one row per bar, as produced row-wise by
    :func:`polars_anta.triple_barrier_labels` or :func:`polars_anta.trend_scanning_labels` (with
    the end set to null on bars that are not events), therefore evaluates $c_t$ on every bar.
    Concurrency uses a difference array and prefix sums with no loop over bars.

    When ``return_col`` holds the bar return $r_t$ observed on each label's start bar, the
    return-attribution weight is also computed and rescaled to sum to the number of labels:

    $$
    \\tilde{w}_i = \\left|\\sum_{t = t_{i,0}}^{t_{i,1}} \\frac{r_t}{c_t}\\right|, \\qquad
    w_i = \\tilde{w}_i \\frac{n}{\\sum_j \\tilde{w}_j}
    $$

    Bars that only appear as a label end carry $r_t = 0$.

    References
    ----------
    López de Prado, M. (2018). *Advances in Financial Machine Learning*, Ch. 4. Wiley.

    :param df: Polars DataFrame or LazyFrame with one row per label (or per bar).
    :param start_col: Label start timestamp column $t_{i,0}$.
    :param end_col: Label end timestamp column $t_{i,1} \\ge t_{i,0}$ (same dtype as ``start_col``;
        null for bars without a label).
    :param group_by: Optional asset column(s); concurrency is computed within each group.
    :param return_col: Optional per-bar return column for return-attribution weights. Requires
        a unique ``start_col`` per row within each group.
    :return: Eager DataFrame equal to the input with a Float64 ``uniqueness`` column appended,
        plus ``return_weight`` when ``return_col`` is given (null on rows without a label).
    """
    group_cols = _normalize_group_by(group_by) if group_by is not None else []
    cols = [start_col, *group_cols]
    if return_col is not None:
        cols.append(return_col)
    frame = _validated_frame(df, cols, nullable=[end_col])
    n = frame.height

    end = frame.get_column(end_col)
    is_label = end.is_not_null()
    if not bool(is_label.any()):
        raise ValueError(f"{end_col} must contain at least one non-null label end")
    t_bar, t1 = _time_codes([frame.get_column(start_col), end.filter(is_label)])
    mask = is_label.to_numpy()
    t0 = t_bar[mask]
    if np.any(t1 < t0):
        raise ValueError(f"{end_col} must be greater than or equal to {start_col} on every row")
    grp = _group_codes(frame, group_cols) if group_cols else np.zeros(n, dtype=np.int64)

    # Number the distinct (group, bar) points so each group occupies a contiguous position range.
    key_g = np.concatenate([grp, grp[mask]])
    key_t = np.concatenate([t_bar, t1])
    order = np.lexsort((key_t, key_g))
    sorted_g, sorted_t = key_g[order], key_t[order]
    is_new = np.ones(key_g.size, dtype=bool)
    is_new[1:] = (sorted_g[1:] != sorted_g[:-1]) | (sorted_t[1:] != sorted_t[:-1])
    n_distinct = np.cumsum(is_new)
    pos = np.empty(key_g.size, dtype=np.int64)
    pos[order] = n_distinct - 1
    p_bar, p1 = pos[:n], pos[n:]
    p0 = p_bar[mask]
    n_bars = int(n_distinct[-1])

    delta = np.bincount(p0, minlength=n_bars + 1) - np.bincount(p1 + 1, minlength=n_bars + 1)
    concurrency = np.cumsum(delta)[:n_bars].astype(np.float64)
    covered = concurrency > 0.0
    inv_c = np.zeros(n_bars, dtype=np.float64)
    inv_c[covered] = 1.0 / concurrency[covered]
    cum_inv = np.concatenate(([0.0], np.cumsum(inv_c)))
    span = (p1 - p0 + 1).astype(np.float64)
    uniq = np.full(n, np.nan, dtype=np.float64)
    uniq[mask] = (cum_inv[p1 + 1] - cum_inv[p0]) / span
    out = frame.with_columns(pl.Series("uniqueness", uniq, nan_to_null=True))

    if return_col is not None:
        if np.unique(p_bar).size != n:
            raise ValueError("return_col requires a unique start_col per row within each group")
        ret = frame.get_column(return_col).cast(pl.Float64).to_numpy()
        if not np.all(np.isfinite(ret)):
            raise ValueError(f"{return_col} contains NaN or infinite values")
        bar_ret = np.bincount(p_bar, weights=ret, minlength=n_bars)
        cum_ret = np.concatenate(([0.0], np.cumsum(bar_ret * inv_c)))
        raw_w = np.abs(cum_ret[p1 + 1] - cum_ret[p0])
        total = float(raw_w.sum())
        weight = np.full(n, np.nan, dtype=np.float64)
        weight[mask] = raw_w / total * raw_w.size if total > 0.0 else 0.0
        out = out.with_columns(pl.Series("return_weight", weight, nan_to_null=True))
    return out


@dataclass(frozen=True)
class CPCVSplit:
    """One train/test combination yielded by :meth:`CPCV.split`.

    :ivar combination_id: Index of the combination in lexicographic order.
    :ivar test_groups: Sorted indices of the $k$ contiguous blocks used as the test set.
    :ivar train_idx: Sorted row positions kept for training after purging and embargo.
    :ivar test_idx: Sorted row positions in the test blocks.
    :ivar path_id: Backtest path index of every row in ``test_idx``.
    """

    combination_id: int
    test_groups: tuple[int, ...]
    train_idx: np.ndarray
    test_idx: np.ndarray
    path_id: np.ndarray


class CPCV:
    """Combinatorial Purged Cross-Validation (López de Prado, 2018, Ch. 7 & 12).

    Partitions the distinct timestamps into $N$ contiguous blocks and enumerates all
    $\\binom{N}{k}$ choices of $k$ test blocks. Each block appears in $\\binom{N-1}{k-1}$
    combinations, so the out-of-sample predictions recombine into

    $$
    \\varphi[N, k] = \\frac{k}{N}\\binom{N}{k} = \\binom{N-1}{k-1}
    $$

    complete backtest paths. A training label $j$ is

    - **purged** when its closed interval $[t_{j,0}, t_{j,1}]$ overlaps the closed interval
      $[t_{i,0}, t_{i,1}]$ of any test label $i$, i.e. $t_{j,1} \\ge t_{i,0}$ and $t_{j,0} \\le t_{i,1}$;
    - **embargoed** when its ``time_col`` timestamp is one of the $h$ distinct timestamps
      immediately following a test block, with $h = $ ``embargo_bars`` or
      $h = \\lceil \\text{embargo\\_pct} \\cdot T \\rceil$ for $T$ distinct timestamps.

    Rows sharing a timestamp (multi-asset panels) always fall into the same block, and purging
    compares label intervals across all assets.

    :param n_splits: Number of contiguous blocks $N \\ge 2$ (default ``6``).
    :param n_test_splits: Number of test blocks per combination $1 \\le k < N$ (default ``2``).
    :param embargo_bars: Embargo length $h \\ge 0$ in bars (default ``0``).
    :param embargo_pct: Optional embargo as a fraction of $T$ in $[0, 1)$; mutually exclusive
        with a non-zero ``embargo_bars``.
    """

    def __init__(
        self,
        n_splits: int = 6,
        n_test_splits: int = 2,
        embargo_bars: int = 0,
        embargo_pct: float | None = None,
    ) -> None:
        n_s = int(n_splits)
        k = int(n_test_splits)
        if n_s < 2:
            raise ValueError("n_splits must be an integer >= 2")
        if not 1 <= k < n_s:
            raise ValueError("n_test_splits must satisfy 1 <= n_test_splits < n_splits")
        h = int(embargo_bars)
        if h < 0:
            raise ValueError("embargo_bars must be a non-negative integer")
        if embargo_pct is not None:
            pct = float(embargo_pct)
            if not 0.0 <= pct < 1.0:
                raise ValueError("embargo_pct must lie in [0, 1)")
            if h > 0:
                raise ValueError("Specify only one of embargo_bars and embargo_pct")
            self.embargo_pct: float | None = pct
        else:
            self.embargo_pct = None
        self.n_splits = n_s
        self.n_test_splits = k
        self.embargo_bars = h

    @property
    def n_combinations(self) -> int:
        """Number of train/test combinations $\\binom{N}{k}$."""
        return math.comb(self.n_splits, self.n_test_splits)

    @property
    def n_paths(self) -> int:
        """Number of complete backtest paths $\\varphi[N, k] = \\binom{N-1}{k-1}$."""
        return math.comb(self.n_splits - 1, self.n_test_splits - 1)

    def path_matrix(self) -> np.ndarray:
        """Return the ``(n_paths, n_splits)`` matrix of combination ids forming each path.

        Entry ``[p, g]`` is the combination whose test predictions on block ``g`` belong to path
        ``p``. The ``j``-th combination (in lexicographic order) containing block ``g`` feeds
        path ``j``, so every path draws each block from exactly one combination.
        """
        paths = np.empty((self.n_paths, self.n_splits), dtype=np.int64)
        seen = np.zeros(self.n_splits, dtype=np.int64)
        combos = itertools.combinations(range(self.n_splits), self.n_test_splits)
        for comb_id, comb in enumerate(combos):
            groups = list(comb)
            paths[seen[groups], groups] = comb_id
            seen[groups] += 1
        return paths

    def split(
        self,
        df: pl.DataFrame | pl.LazyFrame,
        start_col: str = "t0",
        end_col: str = "t1",
        time_col: str | None = None,
    ) -> Iterator[CPCVSplit]:
        """Yield every purged and embargoed train/test combination.

        :param df: Polars DataFrame or LazyFrame with one row per labelled observation.
        :param start_col: Label start timestamp column $t_{i,0}$.
        :param end_col: Label end timestamp column $t_{i,1} \\ge t_{i,0}$.
        :param time_col: Timestamp column defining the bar grid and block membership
            (defaults to ``start_col``). All three columns must share the same dtype.
        :return: Iterator of :class:`CPCVSplit` in lexicographic combination order.
        """
        tcol = start_col if time_col is None else time_col
        frame = _validated_frame(df, [start_col, end_col, tcol])
        t0, t1, tt = _time_codes([frame.get_column(c) for c in (start_col, end_col, tcol)])
        if np.any(t1 < t0):
            raise ValueError(f"{end_col} must be greater than or equal to {start_col} on every row")

        grid = np.unique(tt)
        n_bars = grid.size
        n_s = self.n_splits
        if n_bars < n_s:
            raise ValueError(f"Need at least n_splits={n_s} distinct timestamps, got {n_bars}")
        sizes = np.full(n_s, n_bars // n_s, dtype=np.int64)
        sizes[: n_bars % n_s] += 1

        bar_pos = np.searchsorted(grid, tt)
        block_end = np.cumsum(sizes) - 1
        block = np.repeat(np.arange(n_s, dtype=np.int64), sizes)[bar_pos]
        if self.embargo_pct is not None:
            h = math.ceil(self.embargo_pct * n_bars)
        else:
            h = self.embargo_bars

        path_of = np.full((self.n_combinations, n_s), -1, dtype=np.int64)
        for p, row in enumerate(self.path_matrix()):
            path_of[row, np.arange(n_s)] = p

        combos = itertools.combinations(range(n_s), self.n_test_splits)
        for comb_id, comb in enumerate(combos):
            is_test = np.isin(block, comb)
            test_idx = np.flatnonzero(is_test)
            # Purge: a label overlaps some closed test interval iff, among test intervals starting
            # at or before its end, the furthest-reaching one ends at or after its start.
            order = np.argsort(t0[test_idx], kind="stable")
            test_start = t0[test_idx][order]
            test_reach = np.maximum.accumulate(t1[test_idx][order])
            last = np.searchsorted(test_start, t1, side="right") - 1
            dropped = (last >= 0) & (test_reach[np.maximum(last, 0)] >= t0)
            # Embargo: the h distinct timestamps right after each test block.
            if h > 0:
                for g in comb:
                    dropped |= (bar_pos > block_end[g]) & (bar_pos <= block_end[g] + h)
            yield CPCVSplit(
                combination_id=comb_id,
                test_groups=tuple(comb),
                train_idx=np.flatnonzero(~is_test & ~dropped),
                test_idx=test_idx,
                path_id=path_of[comb_id, block[test_idx]],
            )

    def strategy_matrix(
        self,
        splits: Sequence[CPCVSplit],
        strategies: Mapping[str, Sequence[np.ndarray | pl.Series | Sequence[float]]],
        path: int | None = None,
    ) -> pl.DataFrame:
        """Build the ``(n_rows, n_strategies)`` out-of-sample return matrix for :func:`pbo_cscv`.

        Each strategy supplies one return array per split (aligned with ``test_idx``), which
        :meth:`assemble_paths` recombines into $\\varphi$ backtest paths. The column for that
        strategy is either one path or the average across paths:

        $$
        R_{t, n} = \\frac{1}{\\varphi} \\sum_{p=1}^{\\varphi} R^{(p)}_{t, n}
        \\quad (\\text{path} = \\text{None}), \\qquad R_{t, n} = R^{(\\text{path})}_{t, n}
        $$

        Rows follow the input rows of :meth:`split`, so pass one row per timestamp (aggregate
        panels first) to obtain the $(T, N)$ time-series matrix that :func:`pbo_cscv` expects.

        :param splits: Splits yielded by :meth:`split`.
        :param strategies: Mapping of strategy name to per-split out-of-sample returns.
        :param path: Optional backtest path index in ``[0, n_paths)``; ``None`` averages paths.
        :return: Eager DataFrame with one Float64 column per strategy (``NaN`` on rows not
            covered by ``splits``).
        """
        if not strategies:
            raise ValueError("strategies must not be empty")
        if path is not None and not 0 <= int(path) < self.n_paths:
            raise ValueError(f"path must lie in [0, {self.n_paths})")
        columns: dict[str, np.ndarray] = {}
        for name, values in strategies.items():
            paths = self.assemble_paths(splits, values)
            columns[str(name)] = paths.mean(axis=1) if path is None else paths[:, int(path)]
        return pl.DataFrame(columns)

    def assemble_paths(
        self,
        splits: Sequence[CPCVSplit],
        values: Sequence[np.ndarray | pl.Series | Sequence[float]],
    ) -> np.ndarray:
        """Recombine per-split out-of-sample values into ``(n_rows, n_paths)`` backtest paths.

        :param splits: Splits yielded by :meth:`split`.
        :param values: One 1-D array per split, aligned with that split's ``test_idx``.
        :return: Float64 matrix whose column ``p`` is backtest path ``p``; rows not covered by
            the supplied splits are ``NaN``.
        """
        split_list = list(splits)
        if len(split_list) != len(values):
            raise ValueError(
                f"splits ({len(split_list)}) and values ({len(values)}) must have the same length"
            )
        if not split_list:
            raise ValueError("splits must not be empty")
        n_rows = 1 + max(int(s.test_idx.max(initial=-1)) for s in split_list)
        out = np.full((n_rows, self.n_paths), np.nan, dtype=np.float64)
        for s, v in zip(split_list, values, strict=True):
            arr = np.asarray(v, dtype=np.float64)
            if arr.shape != s.test_idx.shape:
                raise ValueError(
                    f"values for combination {s.combination_id} must have shape {s.test_idx.shape}"
                )
            out[s.test_idx, s.path_id] = arr
        return out
