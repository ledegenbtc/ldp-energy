"""Data contract, causal filters, event sampling, labels, weights, features and purged folds.

Conventions
- Rows are integer positions in the trading-day matrix. Every lag, window and horizon is
  counted in trading rows; dates are join keys and serve calendar-day reporting only.
- Per-row arrays have length n = len(df), are aligned to df.index and hold NaN where undefined.
- Every statistic applied at or after row fit_end is estimated on rows below fit_end.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from inference import diebold_mariano

REGIONS = ("N", "NE", "S", "SE")
FUNDAMENTALS = [f"{g}_{r}" for g in ("ena", "ear", "carga") for r in REGIONS] + [
    "intercambio_NE_SE", "intercambio_N_NE", "intercambio_N_SE", "intercambio_SE_S"]
PRICE_COLS = ["preco_m0", "preco_m0_etf", "preco_a1", "preco_a1_etf", "spread_etf"]
COLUMNS = PRICE_COLS + FUNDAMENTALS
PROPRIETARY = ["preco_a1", "preco_a1_etf", "spread_etf"]   # never exported, never a feature

# Two soft expectations for the matrix used in the paper (warnings only, strict mode) are the
# dates of reference rows and the rows per calendar year. Both are trading-calendar metadata
# of the proprietary price series, so they are kept out of the code: they live in a private
# sidecar file next to this module, which is not on the release whitelist. Without the file
# the two checks are skipped (load_private_checks, validate_matrix).
PRIVATE_CHECKS_FILE = "private_checks.json"
# A strict run on that matrix also applies a private check of the input price, a module next to
# this one that is not on the release whitelist either (load_private_price_check). A strict run
# stops without it; demo and lenient runs do not use it.
PRIVATE_PRICE_CHECK_FILE = "private_price_check.py"
PRIVATE_PRICE_CHECK_API = ("CHECK_NAME", "PUBLIC_FORBIDDEN", "apply", "row_groups", "selfcheck")
FLOOR_TOL = 1e-9        # relative tolerance for "the spot price equals its minimum of the year"
# Continuous against raw price: inside a calendar year the ratio should be one constant.
RATIO_TOL = 1e-6        # an exact rescaled copy (the tolerance of the design)
RATIO_LIMIT = 1e-3      # above this the two daily prices are not proportional
RATIO_SHARE = 0.05      # share of the rows of a year above the limit that stops a strict run
SPREAD_LIMIT = 0.05     # largest accepted mismatch of spread_etf, in price units
AUC_BASES = ("pooled", "stratified")


class ContractError(ValueError):
    """The input does not satisfy the data contract."""


@dataclass(frozen=True)
class Config:
    """All parameters of the frozen specification. Config.quick() returns a reduced copy that
    runs the same code paths."""
    seed: int = 20261003
    # split, in percent of rows (round half up)
    train_share: int = 70
    wf_shares: tuple = (50, 60, 70, 80, 90, 100)
    source_change: str = "2024-01-01"      # date that splits the walk-forward test blocks into
                                           # two pools (models.walk_forward)
    expected_rows: int = 1358
    # features: 16 fundamentals in level plus row lags
    n_lags: int = 5
    # modelled series: preco_a1 chained over the annual rolls (True), or
    # preco_a1_etf as stored in the matrix
    continuous_from_raw: bool = True
    # fractional differencing of the log continuous series
    fd_thresh: float = 1e-3
    d_grid: tuple = tuple(round(0.05 * i, 2) for i in range(21))
    d_fixed: float | None = None           # sensitivity: pin d (1.0 is the first difference)
    adf_alpha: float = 0.05
    # AR filter
    ar_pmax: int = 10
    ar_order: int | None = None            # None: BIC on a common sample
    clip_k: float = 3.0                    # residual clip at Q1 - k IQR and Q3 + k IQR
    # CUSUM events (threshold in training residual standard deviations, zero slack)
    tau_main: float = 1.0
    tau_grid: tuple = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    # triple barrier
    vol_span: int = 200
    vol_min_periods: int = 20
    horizon: int = 5
    sens_horizons: tuple = (3, 10)         # sensitivity runs: alternative label horizons, in rows
    pt_sl: tuple = (1.0, 1.0)
    decay_floor: float = 0.5
    # purged and embargoed cross-validation with K = 2 folds, so the fallback to fewer folds
    # does not apply
    n_splits: int = 2
    n_splits_fallback: int = 2
    embargo: int = 10
    min_events_full_k: int = 150
    min_class_per_block: int = 5
    min_train_events: int = 60
    # models; grids are ordered from the most to the least regularised combination
    rf_trees: int = 300
    rf_grid: tuple = tuple((d, leaf, mf) for d in (2, 3, 5, 8) for leaf in (20, 5)
                           for mf in ("sqrt", 0.33))
    rf_max_samples_clip: tuple = (0.2, 1.0)   # bounds of the bagging fraction (mean uniqueness)
    logit_C: tuple = (0.001, 0.01, 0.1, 1.0, 10.0)
    svm_grid: tuple = tuple((c, g) for c in (0.1, 1.0, 10.0) for g in ("scale", 0.01))
    mda_repeats: int = 20
    mda_top_fallback: int = 10
    # inference
    boot_B: int = 5000
    boot_block_sens: tuple = (5, 10, 20, 40)
    # AUC of scores that come from several refits (purged and shuffled validation folds, the
    # walk-forward). 'stratified' counts only pairs of a positive and a negative event scored
    # by the same fit, so each fold weighs by its number of such pairs; 'pooled' ranks all
    # events together and is biased below 0.5 when there is no signal, because the scores of
    # different refits are not on one scale. Both are always computed and reported. This
    # switch names the PRIMARY one: the ladder, the scenario rule (S2 and the logit_F
    # condition), the SVM tuning criterion, the figures, the table bodies and every macro with
    # Primary in its name follow it.
    cross_fit_auc: str = "stratified"
    low_n_test: int = 30
    low_n_class: int = 10
    wn_sim_n: int = 200_000                # length of the Gaussian white-noise reference
    acf_lags: int = 40
    # placebo stage: number of synthetic price paths, independent of the fundamentals by
    # construction, on which the main specification and the walk-forward are run again to count
    # how often a nominal 95 percent interval of the AUC excludes 0.5 (run.placebo_run)
    placebo_draws: int = 4
    # execution and presentation (excluded from the specification hash)
    n_jobs: int = 1
    fig_w_mm: float = 119.0
    rasterize_price_lines: bool = True

    def __post_init__(self):
        if self.cross_fit_auc not in AUC_BASES:
            raise ValueError(f"cross_fit_auc is {self.cross_fit_auc!r}, expected one of {AUC_BASES}")

    def quick(self) -> "Config":
        return replace(self, rf_trees=50, rf_grid=((2, 20, "sqrt"), (5, 5, "sqrt")), n_splits=2,
                       n_splits_fallback=2, mda_repeats=3, boot_B=200, tau_grid=(1.0, 2.0),
                       wf_shares=(50, 70, 100), logit_C=(0.01, 1.0),
                       svm_grid=((1.0, "scale"), (10.0, "scale")), wn_sim_n=20_000, placebo_draws=1)

    def row(self, n: int, share: int) -> int:
        """Row boundary at a percentage of the rows, in integer arithmetic."""
        return (n * share + 50) // 100

    def dump(self) -> dict:
        return asdict(self)

    def sha256(self) -> str:
        spec = {k: v for k, v in asdict(self).items()
                if k not in ("n_jobs", "fig_w_mm", "rasterize_price_lines")}
        return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()


# --------------------------------------------------------------------------- data contract

def check_local(path, hint: str = "Pass --input PATH or use --demo.") -> Path:
    """The file exists and is not an online-only cloud placeholder."""
    path = Path(path)
    if not path.exists():
        raise ContractError(f"input file not found: {path.name}. {hint}")
    st = os.stat(path)
    dataless = bool(getattr(st, "st_flags", 0) & 0x40000000)
    # A file with a size but no allocated blocks is also a placeholder; a file written in the
    # last minutes is exempt, because its blocks may not be reported yet.
    empty = st.st_size > 0 and getattr(st, "st_blocks", 1) == 0 and time.time() - st.st_mtime > 300
    if dataless or empty:
        raise ContractError(f"{path.name} is an online-only cloud placeholder. In Finder choose "
                            "'Make available offline' for it and run again.")
    return path


def load_matrix(path) -> pd.DataFrame:
    """Read the feature matrix: index of trading dates plus the 21 columns of the schema."""
    path = check_local(path)
    df = pd.read_excel(path, index_col=0)
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        try:
            if pd.api.types.is_numeric_dtype(idx):     # Excel serial numbers without a date format
                idx = pd.to_datetime(np.asarray(idx, dtype=float), unit="D", origin="1899-12-30")
            else:
                idx = pd.to_datetime(idx)
        except Exception as exc:
            raise ContractError(f"the first column cannot be read as dates: {exc}") from exc
    idx = pd.DatetimeIndex(idx, name="timestamp")
    df.index = idx.tz_localize(None) if idx.tz is not None else idx     # dates are calendar days
    df.columns = [str(c).strip() for c in df.columns]
    bad = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if bad:
        raise ContractError(f"non-numeric columns: {bad}; every column must hold numbers")
    df = df.astype("float64")
    if set(df.columns) == set(COLUMNS):
        df = df[COLUMNS]
    return df


def roll_rows(idx: pd.DatetimeIndex) -> np.ndarray:
    """True at the first row of each calendar year after the first: the annual contract roll.
    This is the rule of the matrix build (the first quote of a calendar year carries no return)."""
    year = idx.year.to_numpy()
    return np.r_[False, year[1:] != year[:-1]]


def ratio_check(df: pd.DataFrame) -> dict:
    """preco_a1_etf should be preco_a1 times one constant inside each calendar year, because
    the build chains the returns of the quoted price and resets only at the annual roll. Per
    year: relative deviation of every row's ratio from the median ratio of the year. A row
    above RATIO_LIMIT means that the quoted and the continuous price of that date are not
    proportional."""
    idx = df.index
    ratio = (df["preco_a1_etf"] / df["preco_a1"]).to_numpy()
    years = idx.year.to_numpy()
    by_year = []
    for yr in sorted(set(years.tolist())):
        m = years == yr
        r = ratio[m]
        med = float(np.median(r))
        dev = np.abs(r / med - 1.0)
        big = dev > RATIO_LIMIT
        by_year.append({"year": int(yr), "rows": int(m.sum()), "median_ratio": med,
                        "rel_range": float((r.max() - r.min()) / med), "max_dev": float(dev.max()),
                        "n_over_tol": int((dev > RATIO_TOL).sum()), "n_over_limit": int(big.sum()),
                        "share_over_limit": float(big.mean()),
                        "first_dates": [d.strftime("%Y-%m-%d") for d in idx[m][big][:3]]})
    return {"tol": RATIO_TOL, "limit": RATIO_LIMIT, "share_limit": RATIO_SHARE, "by_year": by_year,
            "max_dev": max(y["max_dev"] for y in by_year),
            "n_over_tol": sum(y["n_over_tol"] for y in by_year),
            "n_over_limit": sum(y["n_over_limit"] for y in by_year),
            "years_over_share": [y["year"] for y in by_year if y["share_over_limit"] > RATIO_SHARE]}


def load_private_checks(path=None) -> dict | None:
    """Reference dates by row and rows per calendar year of the paper's matrix, read from the
    private sidecar file next to this module (PRIVATE_CHECKS_FILE). Returns None when the file
    is absent, as in a public release: the two soft checks that use it are then skipped. A file
    that exists but cannot be read is an error, so that the checks are never dropped silently."""
    path = Path(path) if path is not None else Path(__file__).resolve().parent / PRIVATE_CHECKS_FILE
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {"expected_dates": {int(k): str(v) for k, v in raw["expected_dates"].items()},
                "expected_rows_by_year": {int(k): int(v) for k, v in raw["expected_rows_by_year"].items()}}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ContractError(f"{path.name} cannot be read ({type(exc).__name__}: {exc}); repair the "
                            "file or remove it to skip the two private soft checks") from exc


def load_private_price_check(path=None):
    """The private module that checks the input price of a strict run (PRIVATE_PRICE_CHECK_FILE,
    next to this module). Returns None when the file is absent, as in a public release. A file
    that exists but cannot be loaded, or that lacks part of PRIVATE_PRICE_CHECK_API, is an error,
    so that the check is never dropped silently."""
    path = Path(path) if path is not None else Path(__file__).resolve().parent / PRIVATE_PRICE_CHECK_FILE
    if not path.exists():
        return None
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location("private_price_check", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as exc:
        raise ContractError(f"{path.name} cannot be loaded ({type(exc).__name__}: {exc}); repair it") from exc
    missing = [a for a in PRIVATE_PRICE_CHECK_API if not hasattr(mod, a)]
    if missing:
        raise ContractError(f"{path.name} lacks {missing}; repair it")
    return mod


def validate_matrix(df: pd.DataFrame, strict: bool, expected_rows: int = 1358,
                    ratio_fatal: bool | None = None, private: dict | None = None) -> dict:
    """Hard checks raise ContractError with actual against expected. Soft checks (strict mode,
    specific to the matrix of the paper) return warnings. Returns a small report.

    The ratio of the continuous to the raw price is reported per calendar year (ratio_check).
    Isolated rows above the limit give a warning. More than RATIO_SHARE of the rows of a year
    stops the run when ratio_fatal is true (default: strict), because the modelled series is
    then not a rescaled copy of the quoted price that the paper describes; otherwise it is a
    warning as well.

    private is the content of the private sidecar file (load_private_checks). The soft checks
    of the reference dates and of the rows per year run only in strict mode and only when it
    is given; the report says which case applied (private_checks: applied, absent, not strict)."""
    def need(cond, msg, report=None):
        if not cond:
            err = ContractError("data contract violated: " + msg)
            err.report = report
            raise err

    warn = []
    missing = [c for c in COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in COLUMNS]
    need(not missing and not extra,
         f"columns differ from the 21 names of the schema; missing {missing}, unexpected {extra}")
    idx = df.index
    need(isinstance(idx, pd.DatetimeIndex), f"index type is {type(idx).__name__}, expected dates")
    need(idx.is_unique and idx.is_monotonic_increasing,
         f"index must be unique and increasing; duplicates {int(idx.duplicated().sum())}, "
         f"increasing {bool(idx.is_monotonic_increasing)}")
    need(bool((idx == idx.normalize()).all()), "index has a time component, expected whole days")
    need(bool((df.dtypes == "float64").all()), f"dtypes {sorted(set(map(str, df.dtypes)))}, expected float64")
    need(bool(np.isfinite(df.to_numpy()).all()),
         f"{int((~np.isfinite(df.to_numpy())).sum())} empty or non-finite cells, expected 0")
    n = len(df)
    if strict:
        need(n == expected_rows, f"{n} rows, expected {expected_rows} (use --lenient for another matrix)")
    need(n >= 300, f"{n} rows, at least 300 are needed")
    for c in ("preco_m0", "preco_a1", "preco_a1_etf"):
        need(bool((df[c] > 0).all()), f"{c} has {int((df[c] <= 0).sum())} non-positive values, expected 0")
    # Continuous series: the ratio to the raw price changes only at the annual roll.
    rc = ratio_check(df)
    if rc["n_over_limit"]:
        rows = "; ".join(
            f"{y['year']}: {y['n_over_limit']} of {y['rows']} rows ({100 * y['share_over_limit']:.1f} percent), "
            f"largest deviation {y['max_dev']:.3g}, first dates {', '.join(y['first_dates'])}"
            for y in rc["by_year"] if y["n_over_limit"])
        msg = ("preco_a1_etf is not preco_a1 times a constant inside each calendar year: the quoted and the "
               "continuous prices are not proportional on some dates. Rows whose ratio differs "
               f"from the median ratio of their year by more than {RATIO_LIMIT:g} (limit applied): {rows}")
        over = rc["years_over_share"]
        if over:
            msg += f". More than {100 * RATIO_SHARE:g} percent of the rows are affected in {over}"
        fatal = strict if ratio_fatal is None else ratio_fatal
        need(not (fatal and over),
             msg + ", so the modelled series would not be the quoted price with the rolls removed. To "
             "continue, add --continuous-from-raw (model preco_a1 chained over the annual rolls) or "
             "--lenient (model preco_a1_etf as stored)", report=rc)
        warn.append(msg)
    elif rc["n_over_tol"]:
        warn.append(f"preco_a1_etf / preco_a1 moves by up to {rc['max_dev']:.2g} around its yearly median "
                    f"(limit applied {RATIO_LIMIT:g}, an exact copy stays below {RATIO_TOL:g}; consistent "
                    "with rounded prices)")
    gap = float((df["spread_etf"] - (df["preco_a1_etf"] - df["preco_m0_etf"])).abs().max())
    need(gap < SPREAD_LIMIT, f"spread_etf differs from preco_a1_etf - preco_m0_etf by up to {gap:.3g}, "
         f"limit applied {SPREAD_LIMIT:g} (an exact difference stays below 1e-6)")
    if gap >= 1e-6:
        warn.append(f"spread_etf differs from preco_a1_etf - preco_m0_etf by up to {gap:.2g} "
                    f"(limit applied {SPREAD_LIMIT:g})")
    if strict:
        if private is not None:
            for r, d in sorted(private.get("expected_dates", {}).items()):
                got = idx[r].strftime("%Y-%m-%d") if 0 <= r < n else "missing"
                if got != d:
                    warn.append(f"row {r} is dated {got}, expected {d}")
            want = private.get("expected_rows_by_year")
            by_year = {int(k): int(v) for k, v in pd.Series(1, index=idx).groupby(idx.year).sum().items()}
            if want is not None and by_year != want:
                warn.append(f"rows per year {by_year}, expected {want}")
        if int((idx.dayofweek >= 5).sum()):
            warn.append(f"{int((idx.dayofweek >= 5).sum())} rows fall on a weekend, expected 0")
        for c in FUNDAMENTALS:
            if not c.startswith("intercambio") and not bool((df[c] > 0).all()):
                warn.append(f"{c} has {int((df[c] <= 0).sum())} non-positive values, expected 0")
    state = "not strict" if not strict else ("absent" if private is None else "applied")
    return {"rows": n, "strict": bool(strict), "warnings": warn, "ratio_check": rc, "private_checks": state}


def continuous_series(raw: np.ndarray, roll: np.ndarray) -> np.ndarray:
    """Roll-adjusted continuous series: chain the log returns of the raw price with the
    return at every roll row set to zero. The ratio to the raw price is constant between rolls."""
    raw = np.asarray(raw, dtype=float)
    ret = np.r_[0.0, np.diff(np.log(raw))]
    ret[np.asarray(roll, dtype=bool)] = 0.0
    return raw[0] * np.exp(np.cumsum(ret))


def model_price(df: pd.DataFrame, cfg: Config) -> np.ndarray:
    """The continuous A+1 series that is filtered and labelled: preco_a1_etf as stored, or,
    with cfg.continuous_from_raw, the quoted price preco_a1 chained over the annual rolls."""
    if cfg.continuous_from_raw:
        return continuous_series(df["preco_a1"].to_numpy(dtype=float), roll_rows(df.index))
    return df["preco_a1_etf"].to_numpy(dtype=float)


# --------------------------------------------------------------------------- rebuilt continuous series

def rebuild_continuous(df: pd.DataFrame) -> pd.DataFrame:
    """preco_a1_etf and spread_etf recomputed from the quoted price: the log returns of preco_a1
    chained with a zero return at every annual roll (continuous_series)."""
    out = df.copy()
    out["preco_a1_etf"] = continuous_series(out["preco_a1"].to_numpy(dtype=float), roll_rows(out.index))
    out["spread_etf"] = out["preco_a1_etf"] - out["preco_m0_etf"]
    return out


def stored_roll_returns(df: pd.DataFrame) -> list[dict]:
    """Log return of the stored continuous series preco_a1_etf at each annual roll row; the
    construction says it is zero."""
    r = np.r_[np.nan, np.diff(np.log(df["preco_a1_etf"].to_numpy(dtype=float)))]
    return [{"date": df.index[i].strftime("%Y-%m-%d"), "log_return": float(r[i])}
            for i in np.flatnonzero(roll_rows(df.index))]


def load_daily_fundamentals(path) -> pd.DataFrame:
    """The 16 public fundamentals on the full daily calendar, as published by the system
    operator (the value of day d enters the matrix row of day d + 1). Empty cells stay empty."""
    f = pd.read_excel(check_local(path, "Pass the daily fundamentals file (fundamental_data.xlsx)."))
    if "data" not in f.columns or sorted(c for c in f.columns if c != "data") != sorted(FUNDAMENTALS):
        raise ContractError(f"daily fundamentals: columns {list(f.columns)}, expected data plus the 16 fundamentals")
    idx = pd.DatetimeIndex(pd.to_datetime(f["data"]), name="date").normalize()
    out = f[FUNDAMENTALS].astype("float64")
    out.index = idx
    if not (idx.is_unique and idx.is_monotonic_increasing):
        raise ContractError("daily fundamentals: dates must be unique and increasing")
    return out


def spot_floor(df: pd.DataFrame) -> dict:
    """Rows on which the quoted spot price preco_m0 equals the minimum it takes in the calendar
    year of the row (relative tolerance FLOOR_TOL), by year, and the longest run of consecutive
    rows in that state over the whole sample.

    The regulatory floor of the spot price is reset every year, so the minimum of the year is
    its proxy: no floor value is typed into the code. Where the price never reaches the floor
    in a year, the minimum is an ordinary low and the share of that year is small and has no
    regulatory meaning (before 2021 the price was set weekly, so even an ordinary low repeats
    over the rows of its week). A run counts consecutive rows of the matrix, which are trading
    rows and not calendar days, and it may cross a turn of the year, each row being compared
    with the minimum of its own year. Ties in length go to the earliest run."""
    idx = df.index
    spot = df["preco_m0"].to_numpy(dtype=float)
    years = idx.year.to_numpy()
    at = np.zeros(len(spot), dtype=bool)
    by_year = []
    for yr in sorted(set(years.tolist())):
        m = years == yr
        lo = float(spot[m].min())
        hit = np.abs(spot[m] - lo) <= FLOOR_TOL * abs(lo)
        at[m] = hit
        by_year.append({"year": int(yr), "spot_min": lo, "floor_rows": int(hit.sum()),
                        "floor_share": float(hit.mean())})
    best = start = run = 0
    for i, flag in enumerate(at.tolist()):
        run = run + 1 if flag else 0
        if run > best:
            best, start = run, i - run + 1
    last = start + best - 1
    return {"tol": FLOOR_TOL, "by_year": by_year, "rows": int(at.sum()), "share": float(at.mean()),
            "run_rows": int(best), "run_first": idx[start], "run_last": idx[last],
            "run_start_row": int(start), "run_end_row": int(last),
            "run_days": int((idx[last] - idx[start]).days) + 1,
            "proxy": "minimum of the quoted spot price within each calendar year"}


def describe_data(df: pd.DataFrame, fit_end: int, cfg: Config, groups=None) -> dict:
    """Sample description for the data section: coverage of weekdays, calendar gaps, rolls,
    the spot price at its yearly minimum (the proxy of the regulatory floor, see spot_floor)
    and descriptive statistics of quoted prices and of the basis (descriptive only, the basis
    is never a feature).

    groups optionally maps a name to a boolean flag per row (the private check of the input
    price supplies them). Each group adds its count of rows to every year, a total n_<name> and
    a sample of the price statistics."""
    idx, n = df.index, len(df)
    day = idx.values.astype("datetime64[D]")
    one = np.timedelta64(1, "D")
    groups = {k: np.asarray(v, dtype=bool) for k, v in (groups or {}).items()}
    for k, v in groups.items():
        if len(v) != n:
            raise AssertionError(f"group {k}: one flag per row is expected")
    years = idx.year.to_numpy()
    by_year = []
    for yr in sorted(set(years.tolist())):
        m = years == yr
        lo = max(day[0], np.datetime64(f"{yr}-01-01"))
        hi = min(day[-1], np.datetime64(f"{yr}-12-31"))
        wk = int(np.busday_count(lo, hi + one))
        by_year.append({"year": int(yr), "rows": int(m.sum()), "weekdays": wk,
                        "coverage": float(m.sum() / wk) if wk else float("nan"),
                        **{k: int((m & v).sum()) for k, v in groups.items()}})
    floor = spot_floor(df)
    for row, extra in zip(by_year, floor.pop("by_year")):      # both lists run over the sorted years
        if row["year"] != extra["year"]:
            raise AssertionError("the yearly tables of the data description are not aligned")
        row.update(extra)
    weekdays = int(np.busday_count(day[0], day[-1] + one))
    gaps = np.diff(day).astype(int)
    vals, cnt = np.unique(gaps, return_counts=True)
    roll = roll_rows(idx)                              # calendar rule, independent of the prices
    series = {"forward": df["preco_a1"].to_numpy(), "spot": df["preco_m0"].to_numpy(),
              "basis": (df["preco_a1"] - df["preco_m0"]).to_numpy()}
    rows = np.arange(n)
    samples = {"all": rows >= 0, "train": rows < fit_end, "test": rows >= fit_end, **groups}
    stats = []
    for name, a in series.items():
        for sname, m in samples.items():
            v = a[m]
            if len(v) < 2:
                continue
            q = np.quantile(v, [0.25, 0.5, 0.75])
            stats.append({"series": name, "sample": sname, "n": int(len(v)), "mean": float(v.mean()),
                          "sd": float(v.std(ddof=1)), "min": float(v.min()), "p25": float(q[0]),
                          "median": float(q[1]), "p75": float(q[2]), "max": float(v.max())})
    return {
        "n": n, "start": idx[0], "end": idx[-1], "n_train": int(fit_end), "n_test": int(n - fit_end),
        "split_date": idx[fit_end], "split_last_train": idx[fit_end - 1],
        "weekdays": weekdays, "coverage": float(n / weekdays), "by_year": by_year,
        "weekend_rows": int((idx.dayofweek >= 5).sum()),
        "gaps": {"median": float(np.median(gaps)), "mean": float(gaps.mean()), "max": int(gaps.max()),
                 "share_one_day": float((gaps == 1).mean()), "share_over_3": float((gaps > 3).mean()),
                 "share_over_7": float((gaps > 7).mean()),
                 "distribution": [{"gap_days": int(v), "count": int(c), "share": float(c / len(gaps))}
                                  for v, c in zip(vals, cnt)]},
        "n_rolls": int(roll.sum()), "roll_dates": [idx[i] for i in np.flatnonzero(roll)],
        "source_change": pd.Timestamp(cfg.source_change),
        "n_after_change": int((idx >= pd.Timestamp(cfg.source_change)).sum()),
        **{f"n_{k}": int(v.sum()) for k, v in groups.items()}, "price_stats": stats, "floor": floor,
    }


# --------------------------------------------------------------------------- causal filters

def fd_weights(d: float, thresh: float) -> np.ndarray:
    """Binomial weights of (1 - L)^d, kept while |w_k| >= thresh; w[0] = 1 multiplies x[t]."""
    w = [1.0]
    for k in range(1, 100_000):
        nxt = -w[-1] * (d - k + 1) / k
        if abs(nxt) < thresh:
            break
        w.append(nxt)
    return np.array(w)


def frac_diff(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """fd[t] = sum_k w[k] x[t-k]: textbook timing, the value at row t uses prices through t.

    NaN for t < len(w) - 1. Terms are accumulated with elementwise operations, so every
    output depends only on its own window and is bit-reproducible (the future-perturbation
    self-check relies on this).
    """
    x = np.asarray(x, dtype=float)
    n, K = len(x), len(w)
    out = np.full(n, np.nan)
    if n >= K:
        acc = np.zeros(n - K + 1)
        for k in range(K):
            acc += w[k] * x[K - 1 - k:n - k]
        out[K - 1:] = acc
    return out


def select_d(x: np.ndarray, fit_end: int, cfg: Config) -> tuple[float, pd.DataFrame]:
    """Smallest d on the grid whose ADF test rejects a unit root at cfg.adf_alpha, using
    training rows only and one common sample for all candidates (the largest warm-up)."""
    from statsmodels.tsa.stattools import adfuller
    grid = (float(cfg.d_fixed),) if cfg.d_fixed is not None else tuple(float(d) for d in cfg.d_grid)
    weights = {d: fd_weights(d, cfg.fd_thresh) for d in grid}
    common = max(len(w) for w in weights.values()) - 1
    if fit_end - common < 50:
        raise ContractError(f"only {fit_end - common} training rows after the warm-up of {common}")
    rows = []
    for d in grid:
        s = frac_diff(x, weights[d])[common:fit_end]
        stat, pval, lag, nobs, crit, _ = adfuller(s, maxlag=None, regression="c", autolag="AIC")
        # weight_sum: the truncated weights do not sum to zero, so the filtered series keeps
        # this share of the (lagged) level; at a low d it is close to the level itself.
        rows.append({"d": d, "stat": float(stat), "pvalue": float(pval), "usedlag": int(lag),
                     "nobs": int(nobs), "crit5": float(crit["5%"]),
                     "corr_level": float(np.corrcoef(s, x[common:fit_end])[0, 1]) if d > 0 else 1.0,
                     "n_weights": int(len(weights[d])), "weight_sum": float(weights[d].sum()),
                     "start_row": int(common)})
    tab = pd.DataFrame(rows)
    passed = tab.loc[tab["pvalue"] < cfg.adf_alpha, "d"]
    if cfg.d_fixed is not None:
        d_star = float(cfg.d_fixed)
    else:
        d_star = float(passed.min()) if len(passed) else float(max(grid))
    tab["selected"] = tab["d"] == d_star
    return d_star, tab


def _ar_design(y: np.ndarray, lo: int, hi: int, p: int):
    X = np.ones((hi - lo, p + 1))
    for j in range(1, p + 1):
        X[:, j] = y[lo - j:hi - j]
    return X, y[lo:hi]


def fit_ar(y: np.ndarray, start: int, fit_end: int, p: int | None, pmax: int) -> dict:
    """AR(p) with a constant by OLS on rows [start + p, fit_end). The order minimises the BIC
    over p = 0..pmax on the common sample [start + pmax, fit_end), unless p is given."""
    lo = start + pmax
    m = fit_end - lo
    if m < 50:
        raise ContractError(f"only {m} rows to choose the AR order (start {start}, fit_end {fit_end})")
    rows = []
    for q in range(pmax + 1):
        X, t = _ar_design(y, lo, fit_end, q)
        beta = np.linalg.lstsq(X, t, rcond=None)[0]
        sse = float(((t - X @ beta) ** 2).sum())
        rows.append({"p": q, "bic": m * math.log(sse / m) + (q + 1) * math.log(m),
                     "aic": m * math.log(sse / m) + 2 * (q + 1), "sse": sse, "nobs": m})
    tab = pd.DataFrame(rows)
    p_star = int(p) if p is not None else int(tab.loc[tab["bic"].idxmin(), "p"])
    tab["selected"] = tab["p"] == p_star
    X, t = _ar_design(y, start + p_star, fit_end, p_star)
    coef = np.linalg.lstsq(X, t, rcond=None)[0]
    return {"p": p_star, "coef": coef, "table": tab, "nobs": int(len(t)), "pinned": p is not None}


def ar_predict(y: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """One-step forecasts with fixed coefficients: pred[t] = c + sum_j phi_j y[t-j], so
    pred[t] uses y[t-1..t-p] only."""
    n, p = len(y), len(coef) - 1
    pred = np.full(n, np.nan)
    acc = np.full(n - p, float(coef[0]))
    for j in range(1, p + 1):
        acc += coef[j] * y[p - j:n - j]
    pred[p:] = acc
    return pred


def ar_drift(x: np.ndarray, fd: np.ndarray, w: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """Forecast of the next log return made at row t with data through t:
    xhat[t+1] - x[t], with xhat[t+1] = pred[t+1] - sum_{k>=1} w[k] x[t+1-k]."""
    n, p = len(x), len(coef) - 1
    nxt = np.full(n, np.nan)                       # nxt[t] is the forecast of fd[t+1]
    if p == 0:
        nxt[:] = coef[0]
    else:
        acc = np.full(n - p + 1, float(coef[0]))
        for j in range(1, p + 1):
            acc += coef[j] * fd[p - j:n - j + 1]
        nxt[p - 1:] = acc
    v = np.r_[1.0 + w[1], w[2:]] if len(w) > 1 else np.array([1.0])
    return nxt - frac_diff(x, v)                   # frac_diff(x, v)[t] = x[t] + sum_{k>=1} w[k] x[t+1-k]


def standardise_residuals(resid: np.ndarray, start: int, fit_end: int, k: float):
    """Clip at Q1 - k IQR and Q3 + k IQR and standardise; bounds, mean and s.d. come from the
    training residuals (rows [start, fit_end)) and are applied to every row."""
    tr = resid[start:fit_end]
    q1, q3 = np.quantile(tr, [0.25, 0.75])
    lo, hi = float(q1 - k * (q3 - q1)), float(q3 + k * (q3 - q1))
    clipped = np.clip(resid, lo, hi)
    mu = float(clipped[start:fit_end].mean())
    sd = float(clipped[start:fit_end].std(ddof=1))
    z = (clipped - mu) / sd
    te = resid[fit_end:]
    info = {"clip_lo": lo, "clip_hi": hi, "mean": mu, "sd": sd, "n_train": int(len(tr)),
            "raw_mean": float(tr.mean()), "raw_sd": float(tr.std(ddof=1)),
            "clip_share_train": float(((tr < lo) | (tr > hi)).mean()),
            "clip_share_test": float(((te < lo) | (te > hi)).mean()) if len(te) else float("nan"),
            "z_sd_test": float(z[fit_end:].std(ddof=1)) if len(te) > 1 else float("nan"),
            "z_mean_test": float(z[fit_end:].mean()) if len(te) else float("nan")}
    return z, info


def ewma_vol(logret: np.ndarray, span: int, min_periods: int) -> np.ndarray:
    """One-sided EWMA standard deviation of row-to-row log returns (causal by construction)."""
    return pd.Series(logret).ewm(span=span, min_periods=min_periods).std().to_numpy()


def ar_diagnostics(e: np.ndarray, p: int) -> dict:
    """Ljung-Box tests with p degrees of freedom removed, and ARCH-LM(5). The nominal lags are
    10 and 20; a lag at or below p has no degrees of freedom left (the p-value is undefined),
    so the lags used are max(10, p + 5) and max(20, p + 10) and are reported in lb_lags."""
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    lags = [max(10, p + 5), max(20, p + 10)]
    lb = acorr_ljungbox(e, lags=lags, model_df=p, return_df=True)
    lm, lm_p = het_arch(e, nlags=5)[:2]
    return {"lb_lags": lags, "lb10_stat": float(lb["lb_stat"].iloc[0]), "lb10_p": float(lb["lb_pvalue"].iloc[0]),
            "lb20_stat": float(lb["lb_stat"].iloc[1]), "lb20_p": float(lb["lb_pvalue"].iloc[1]),
            "arch5_stat": float(lm), "arch5_p": float(lm_p), "n": int(len(e))}


def ar_fit_quality(filt: dict, lo: int, hi: int) -> dict:
    """R2 of the AR one-step forecasts with fixed coefficients on rows [lo, hi) against three
    benchmarks, and a Diebold-Mariano test against the random walk in the log price. The last
    comparison is exact because fd[t] - pred[t] equals x[t] minus the implied forecast of x[t]."""
    nan = float("nan")
    lo = max(lo, filt["k0"] + 1)                     # the no-change benchmark needs fd at row lo - 1
    out = {"n": int(max(hi - lo, 0)), "r2_mean": nan, "r2_nochange": nan, "r2_rw": nan,
           "dm_stat": nan, "dm_p": nan, "rmse_ar": nan, "rmse_rw": nan}
    if hi - lo < 3:
        return out
    e, fd, r = filt["resid"][lo:hi], filt["fd"], filt["logret"][lo:hi]

    def r2(bench):
        return float(1.0 - (e ** 2).sum() / (bench ** 2).sum())

    out.update(r2_mean=r2(fd[lo:hi] - filt["fd_mu"]), r2_nochange=r2(fd[lo:hi] - fd[lo - 1:hi - 1]),
               r2_rw=r2(r), rmse_ar=float(np.sqrt((e ** 2).mean())), rmse_rw=float(np.sqrt((r ** 2).mean())))
    out["dm_stat"], out["dm_p"] = diebold_mariano(e, r)
    return out


def filter_spec(cfg: Config) -> tuple:
    """The settings that determine the first-stage filters. Fitted filters may serve another
    specification only when these are equal (the horizon, for example, is not among them)."""
    return (cfg.continuous_from_raw, cfg.fd_thresh, tuple(cfg.d_grid), cfg.d_fixed, cfg.adf_alpha,
            cfg.ar_pmax, cfg.ar_order, cfg.clip_k, cfg.vol_span, cfg.vol_min_periods)


def fit_filters(df: pd.DataFrame, fit_end: int, cfg: Config) -> dict:
    """Estimate d, the truncated weights, the AR filter and the residual scale on rows below
    fit_end, then apply them once over the full series (later rows only see fixed parameters)."""
    x = np.log(model_price(df, cfg))
    n = len(x)
    if not 100 <= fit_end <= n:
        raise ContractError(f"fit_end {fit_end} outside [100, {n}]")
    d, adf = select_d(x, fit_end, cfg)
    w = fd_weights(d, cfg.fd_thresh)
    fd = frac_diff(x, w)
    k0 = len(w) - 1
    ar = fit_ar(fd, k0, fit_end, cfg.ar_order, cfg.ar_pmax)
    pred = ar_predict(fd, ar["coef"])
    resid = fd - pred
    start = k0 + ar["p"]
    z, rinfo = standardise_residuals(resid, start, fit_end, cfg.clip_k)
    logret = np.r_[np.nan, np.diff(x)]
    vol = ewma_vol(logret, cfg.vol_span, cfg.vol_min_periods)
    ok = np.flatnonzero(np.isfinite(vol) & (vol > 0))
    if not len(ok) or ok[0] >= fit_end:
        raise ContractError("the EWMA volatility is undefined on the training rows")
    filt = {"x": x, "n": n, "fit_end": int(fit_end), "spec": filter_spec(cfg), "d": float(d), "w": w,
            "k0": int(k0), "fd": fd,
            "ar": ar, "pred": pred, "resid": resid, "start": int(start), "z": z, "resid_info": rinfo,
            "logret": logret, "vol": vol, "ev_start": int(max(start, ok[0])), "adf": adf,
            "d_none_passed": bool(cfg.d_fixed is None and not (adf["pvalue"] < cfg.adf_alpha).any()),
            "fd_mu": float(fd[k0:fit_end].mean()), "fd_sd": float(fd[k0:fit_end].std(ddof=1)),
            "drift": ar_drift(x, fd, w, ar["coef"]),
            "series": "preco_a1 chained over the annual rolls" if cfg.continuous_from_raw else "preco_a1_etf"}
    ar["diag"] = ar_diagnostics(resid[start:fit_end], ar["p"])
    ar["ins"] = ar_fit_quality(filt, start, fit_end)
    ar["oos"] = ar_fit_quality(filt, fit_end, n)
    return filt


def filters_summary(filt: dict) -> dict:
    """JSON blocks fd, ar and resid for the results file."""
    adf, ar = filt["adf"], filt["ar"]
    sel = adf.loc[adf["selected"]].iloc[0]
    return {
        # n_weights counts lag 0; max_lag is the highest lag and the warm-up in rows.
        # weight_sum: with truncated weights the filter keeps this share of the (lagged) level.
        "fd": {"d": filt["d"], "series": filt["series"], "n_weights": int(len(filt["w"])),
               "max_lag": int(len(filt["w"]) - 1), "weight_sum": float(filt["w"].sum()),
               "common_start": int(adf["start_row"].iloc[0]),
               "adf_stat": float(sel["stat"]), "adf_p": float(sel["pvalue"]),
               "adf_crit5": float(sel["crit5"]), "corr_level": float(sel["corr_level"]),
               "none_passed": filt["d_none_passed"], "adf": adf.to_dict("records")},
        "ar": {"p": ar["p"], "coef": [float(c) for c in ar["coef"]], "pinned": ar["pinned"],
               "nobs": ar["nobs"], "start": filt["start"], "ev_start": filt["ev_start"],
               "bic": ar["table"].to_dict("records"), "diag": ar["diag"], "ins": ar["ins"],
               "oos": ar["oos"]},
        "resid": dict(filt["resid_info"]),
    }


def acf_pacf_table(filt: dict, nlags: int = 40) -> pd.DataFrame:
    """ACF and PACF on training rows for the log level, the fractional difference, the first
    difference, the AR residual and its square."""
    from statsmodels.tsa.stattools import acf, pacf
    lo, hi, st, x = filt["k0"], filt["fit_end"], filt["start"], filt["x"]
    series = {"log_level": x[lo:hi], "frac_diff": filt["fd"][lo:hi],
              "first_diff": np.diff(x[:hi])[max(lo - 1, 0):], "resid": filt["resid"][st:hi],
              "resid_sq": filt["resid"][st:hi] ** 2}
    rows = []
    for name, s in series.items():
        k = int(min(nlags, len(s) // 4))
        a = acf(s, nlags=k, fft=False)
        pa = pacf(s, nlags=k, method="ywm")
        rows += [{"series": name, "lag": j, "acf": float(a[j]), "pacf": float(pa[j]), "n": int(len(s))}
                 for j in range(1, k + 1)]
    return pd.DataFrame(rows)


def daily_frame(df: pd.DataFrame, filt: dict, cfg: Config) -> pd.DataFrame:
    """Per-row series for the figures (private: derived from the proprietary price)."""
    idx = df.index
    return pd.DataFrame({
        "raw": df["preco_a1"].to_numpy(), "continuous": model_price(df, cfg),   # the modelled series
        "spot": df["preco_m0"].to_numpy(), "fd": filt["fd"], "resid": filt["resid"], "z": filt["z"],
        "vol": filt["vol"], "segment": np.where(np.arange(len(df)) < filt["fit_end"], "train", "test"),
        "roll": roll_rows(idx).astype(int),
    }, index=pd.DatetimeIndex(idx, name="date"))


# --------------------------------------------------------------------------- events and labels

def cusum_events(z, tau: float, start: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric CUSUM with zero slack in one causal pass. Returns event rows and sides; the
    side is the sign of the triggering residual. NaN rows leave the state unchanged."""
    zl = np.asarray(z, dtype=float).tolist()
    rows, sides = [], []
    sp = sn = 0.0
    for t in range(start, len(zl)):
        v = zl[t]
        if v != v:
            continue
        sp = sp + v if sp + v > 0.0 else 0.0
        sn = sn + v if sn + v < 0.0 else 0.0
        if sn < -tau:
            sn = 0.0
            rows.append(t)
            sides.append(-1)
        elif sp > tau:
            sp = 0.0
            rows.append(t)
            sides.append(1)
    return np.array(rows, dtype=int), np.array(sides, dtype=int)


def gauss_event_rate(taus, n_sim: int, seed: int) -> dict:
    """Events per row of the same CUSUM under Gaussian white noise, by simulation."""
    z = np.random.default_rng(seed).standard_normal(n_sim)
    return {float(t): len(cusum_events(z, float(t))[0]) / n_sim for t in taus}


def triple_barrier(x, rows, sides, vol, h: int, pt_sl, fit_end: int) -> pd.DataFrame:
    """Label each event on the log continuous series x.

    Path: rho_j = side (x_j - x_t0) for j = t0+1..t0+h. Barriers at +pt vol[t0] and -sl vol[t0];
    t1 is the first touch, else t0 + h. The meta-label is y = 1(ret > 0) with ret = rho at t1.
    Truncation rule, decided by time and never by outcome: an event is labelled only if t0 + h
    is at or before the last row of its own segment (fit_end - 1 for training events, the last
    row for later events). No training label can then use a price at or after fit_end.
    """
    n = len(x)
    out = []
    for t0, s in zip(np.asarray(rows, dtype=int).tolist(), np.asarray(sides, dtype=int).tolist()):
        last = fit_end - 1 if t0 < fit_end else n - 1
        if t0 + h > last:
            continue
        v = float(vol[t0])
        if not (v > 0 and math.isfinite(v)):
            raise AssertionError(f"volatility at event row {t0} is {v}, expected finite and positive")
        rho = s * (x[t0 + 1:t0 + h + 1] - x[t0])
        up = pt_sl[0] * v if pt_sl[0] > 0 else math.inf
        dn = -pt_sl[1] * v if pt_sl[1] > 0 else -math.inf
        hit = np.flatnonzero((rho >= up) | (rho <= dn))
        j = int(hit[0]) if hit.size else h - 1
        kind = "vt" if not hit.size else ("pt" if rho[j] >= up else "sl")
        out.append((t0, t0 + j + 1, s, kind, float(rho[j]), int(rho[j] > 0), v))
    lab = pd.DataFrame(out, columns=["t0", "t1", "side", "kind", "ret", "y", "vol"])
    return lab.astype({"t0": int, "t1": int, "side": int, "y": int, "ret": float, "vol": float})


def avg_uniqueness(t0, t1, n: int) -> np.ndarray:
    """Average uniqueness: mean of 1 / c_r over the rows t0+1..t1 of each label, where c_r is
    the number of labels (among those given) that use the return at row r."""
    t0 = np.asarray(t0, dtype=int)
    t1 = np.asarray(t1, dtype=int)
    if not len(t0):
        return np.zeros(0)
    delta = np.zeros(n + 2)
    np.add.at(delta, t0 + 1, 1.0)
    np.add.at(delta, t1 + 1, -1.0)
    conc = np.cumsum(delta)
    return np.array([float(np.mean(1.0 / conc[a + 1:b + 1])) for a, b in zip(t0, t1)])


def sample_weights(ev: pd.DataFrame, dates: pd.DatetimeIndex, floor: float) -> np.ndarray:
    """Uniqueness times a linear calendar-day decay (1.0 at the last event, floor at the first),
    rescaled to mean 1. The events must belong to one segment and carry column u."""
    t0 = ev["t0"].to_numpy(dtype=int)
    days = np.asarray((dates[t0] - dates[t0[0]]).days, dtype=float)
    span = days.max() - days.min()
    decay = np.ones(len(t0)) if span <= 0 else floor + (1.0 - floor) * (days - days.min()) / span
    w = ev["u"].to_numpy(dtype=float) * decay
    return w / w.mean()


def purged_kfold(t0, t1, n_splits: int, embargo: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Contiguous validation blocks of events. From the training part remove every label that
    overlaps the span of the validation block (purge) and every event that starts within
    embargo rows after it."""
    t0 = np.asarray(t0, dtype=int)
    t1 = np.asarray(t1, dtype=int)
    idx = np.arange(len(t0))
    out = []
    for val in np.array_split(idx, n_splits):
        lo, hi = t0[val].min(), t1[val].max()
        overlap = (t0 <= hi) & (t1 >= lo)             # purge, includes the block itself
        emb = (t0 > hi) & (t0 <= hi + embargo)        # embargo after the block
        out.append((idx[~overlap & ~emb], val))
    return out


def sample_events(df: pd.DataFrame, filt: dict, tau: float, fit_end: int, cfg: Config):
    """CUSUM events, labels, uniqueness and weights for both segments. Returns the date-indexed
    event frame and a dict with trigger rows and counts."""
    n, h = len(df), cfg.horizon
    rows, sides = cusum_events(filt["z"], tau, filt["ev_start"])
    lab = triple_barrier(filt["x"], rows, sides, filt["vol"], h, cfg.pt_sl, fit_end)
    t0 = lab["t0"].to_numpy(dtype=int)
    t1 = lab["t1"].to_numpy(dtype=int)
    ev = lab.set_index(pd.DatetimeIndex(df.index[t0], name="date"))
    ev["t1_date"] = df.index[t1].to_numpy()
    ev["span_days"] = np.asarray((df.index[t1] - df.index[t0]).days, dtype=int)
    seg = np.where(t0 < fit_end, "train", "test")
    ev["segment"] = seg
    u = np.full(len(ev), np.nan)
    wgt = np.full(len(ev), np.nan)
    for name, floor in (("train", cfg.decay_floor), ("test", 1.0)):
        m = seg == name
        if m.any():
            u[m] = avg_uniqueness(t0[m], t1[m], n)    # among the events of the same segment
            wgt[m] = sample_weights(ev.loc[m].assign(u=u[m]), df.index, floor)
    ev["u"] = u
    ev["w"] = wgt
    # In-run assertions on the event table.
    if len(ev):
        if not (np.diff(t0) > 0).all():
            raise AssertionError("event rows are not strictly increasing")
        if not ((t1 > t0) & (t1 <= t0 + h)).all():
            raise AssertionError(f"label ends outside (t0, t0 + {h}]")
        if (t1[t0 < fit_end] >= fit_end).any():
            raise AssertionError("a training label uses a price at or after fit_end")
        if not np.array_equal(df.index.get_indexer(ev.index), t0):
            raise AssertionError("event dates do not map back to the event rows")
        if not ev["y"].isin([0, 1]).all() or not ((u > 0) & (u <= 1) & (wgt > 0)).all():
            raise AssertionError("labels must be 0 or 1, uniqueness in (0, 1] and weights positive")
    n_tr_trig = int((rows < fit_end).sum())
    info = {"tau": float(tau), "triggers": rows, "n_triggers_train": n_tr_trig,
            "n_triggers_after": int(len(rows) - n_tr_trig),
            "dropped_train": int(n_tr_trig - (t0 < fit_end).sum()),
            "dropped_test": int((len(rows) - n_tr_trig) - (t0 >= fit_end).sum()),
            "sign_agreement": float((np.sign(filt["logret"][t0]) == ev["side"].to_numpy()).mean())
            if len(ev) else float("nan")}
    return ev, info


def make_events(df: pd.DataFrame, filt: dict, tau: float, fit_end: int, cfg: Config) -> pd.DataFrame:
    """Date-indexed events of both segments with t0, t1, t1_date, side, kind, ret, y, u, w, segment."""
    return sample_events(df, filt, tau, fit_end, cfg)[0]


# --------------------------------------------------------------------------- features

def feature_frame(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Date-indexed daily frame: the 16 fundamentals in level and cfg.n_lags row lags each.
    Lags look backward over trading rows, so building them before the split leaks nothing."""
    cols = {}
    for v in FUNDAMENTALS:
        cols[v] = df[v]
        for k in range(1, cfg.n_lags + 1):
            cols[f"{v}_lag{k}"] = df[v].shift(k)
    return pd.DataFrame(cols, index=df.index)


def feature_label(col: str) -> str:
    """ASCII display label, for example 'ENA N, lag 3' or 'Flow N-SE, lag 5'."""
    base, _, lag = col.partition("_lag")
    kind, _, rest = base.partition("_")
    if kind == "intercambio":
        name = "Flow " + rest.replace("_", "-")
    elif kind in ("ena", "ear", "carga"):
        name = {"ena": "ENA", "ear": "EAR", "carga": "Load"}[kind] + " " + ("SE/CO" if rest == "SE" else rest)
    else:
        return col.replace("_", " ")
    return f"{name}, lag {lag or 0}"


def build_features(df: pd.DataFrame, filt: dict, ev: pd.DataFrame, cfg: Config):
    """Join features to events by event date. Block F: fundamentals and their row lags. Block P
    (price history, the information set of the AR filter): side and side times the standardised
    fractional difference at lags 0..p-1, with mean and s.d. from training rows."""
    fund = feature_frame(df, cfg)
    f_cols = list(fund.columns)
    p = filt["ar"]["p"]
    fd_std = pd.Series((filt["fd"] - filt["fd_mu"]) / filt["fd_sd"], index=df.index)
    p_cols = [f"side_x_fdstd_lag{k}" for k in range(p)]
    daily = pd.DataFrame({**{c: fund[c] for c in f_cols},
                          **{c: fd_std.shift(k) for k, c in enumerate(p_cols)}}, index=df.index)
    X = daily.loc[ev.index].copy()                    # date-keyed: raises on a missing date
    if not X.index.equals(ev.index):
        raise AssertionError("feature rows are not keyed by the event dates")
    side = ev["side"].astype(float)
    if p_cols:
        X[p_cols] = X[p_cols].mul(side, axis=0)
    X.insert(len(f_cols), "side", side)
    if len(X):
        if not np.isfinite(X.to_numpy()).all():
            raise AssertionError(f"{int((~np.isfinite(X.to_numpy())).sum())} non-finite feature cells")
        t0 = ev["t0"].to_numpy(dtype=int)
        v, k = FUNDAMENTALS[3], min(2, cfg.n_lags)
        col = f"{v}_lag{k}" if k else v
        for i in sorted({0, len(ev) // 2, len(ev) - 1}):
            got = X.loc[ev.index[i], col]
            want = df[v].iloc[t0[i] - k]
            if got != want:
                raise AssertionError(f"join check failed at {ev.index[i].date()}: {col} is {got}, "
                                     f"expected the value of row {t0[i] - k}, {want}")
    return X, {"F": f_cols, "P": ["side"] + p_cols}
