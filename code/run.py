"""Command line, logging, STATUS.json, start-of-run self-checks, synthetic demo data and
release staging for the corrected pipeline.

Run from this folder:
  python -B run.py --demo --quick     synthetic data, small parameters (the public demo)
  python -B run.py --quick            real matrix, small parameters, same code paths
  python -B run.py                    real matrix, frozen specification
  python -B run.py --selfcheck        only the start-of-run self-checks
  python -B run.py --only figures     rebuild the figures from persisted files
  python -B run.py --only release     stage the public release (code only unless asked)
  python -B run.py --stages main,tau,wf,sens   the same run without the placebo stage

Outputs go to ../results/<mode>/ with mode in {full, quick, demo}: results.json, CSV tables,
figures named by slug (fig_<key>), results_macros.tex, the table bodies in tables_tex and
config_macros.tex (design constants, always those of the default configuration). Progress and
errors are written to STATUS.json and run.log there; the last printed line is DONE ok or
FAILED at <stage>.
The placebo stage (synthetic price paths on the calendar and the fundamentals of the run) is the
one stage whose failure does not stop the run: the tables, macros and figures of the results are
still written, the placebo macros print NA and the run ends with FAILED at placebo.
A launch that fails before its first stage is recorded in STATUS.json as well (last_launch).
One run at a time per folder: a second start while a run is alive prints NOT STARTED.
The outputs of the last complete run are kept in _previous, those of a failed run in _failed.

Flags that change what is modelled or accepted:
  --continuous-from-raw   model preco_a1 chained over the annual rolls, not preco_a1_etf (no
                          effect: already the default)
  --lenient               skip the checks specific to the paper's matrix, among them the private
                          check of the input price (not part of the release); a continuous series
                          that departs from the quoted price then gives a warning, not a stop
"""
from __future__ import annotations

import argparse
import faulthandler
import hashlib
import json
import logging
import math
import os
import platform
import re
import shutil
import signal
import sys
import tempfile
import time
import traceback
import warnings
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

sys.dont_write_bytecode = True              # as -B: keep __pycache__ out of the code folder,
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"  # also in the worker processes

CODE_DIR = Path(__file__).resolve().parent
BASE = CODE_DIR.parent
RESULTS = BASE / "results"
DEFAULT_INPUT = BASE.parent / "data" / "output" / "matriz_features.xlsx"
DEFAULT_FUNDAMENTALS = BASE.parent / "data" / "processed" / "fundamental_data.xlsx"   # daily calendar
LIVE_WINDOW = 1800                          # seconds: a status untouched for longer is not live


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json_plain(path, obj) -> None:
    """Standard library only (report.write_json needs numpy and pandas)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def live_run(status) -> bool:
    """True when the status belongs to a run that is still working: state 'running', written
    on this machine by a process that is alive, and refreshed within LIVE_WINDOW (which covers
    a process number that was reused after a crash)."""
    if not status or status.get("state") != "running" or status.get("host") != platform.node():
        return False
    try:
        age = time.time() - time.mktime(time.strptime(status.get("updated", ""), "%Y-%m-%dT%H:%M:%S"))
        pid = int(status.get("pid"))
    except (TypeError, ValueError, OverflowError):
        return False
    if age > LIVE_WINDOW or os.name != "posix":         # signal 0 only probes on POSIX systems
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass                                            # the process exists (another owner)
    return pid != os.getpid()


def mode_folder(argv) -> tuple[str, str]:
    """(mode, status file name) for a command line, without parsing it."""
    argv, only = list(argv), "all"
    for i, a in enumerate(argv):
        if a.startswith("--only"):
            only = a.split("=", 1)[1] if "=" in a else (argv[i + 1] if i + 1 < len(argv) else "all")
    mode = "demo" if "--demo" in argv else ("quick" if "--quick" in argv else "full")
    if "--selfcheck" in argv:
        return "selfcheck", "STATUS.json"
    if only == "release":
        return "release", "STATUS.json"
    return mode, "STATUS_figures.json" if only == "figures" else "STATUS.json"


def startup_failed(exc, argv, root=None) -> Path | None:
    """Record a launch that failed before its first stage (wrong interpreter, missing package,
    unknown flag, folder that cannot be written), with the standard library only. Without
    this the failure would exist on the terminal alone and the status file would look as if
    nothing had been launched.

    'state' always describes the outputs on disk. When they belong to a complete run, that
    status is kept and the failed launch is added in front under 'last_launch' (the launch
    wrote nothing, so the outputs are still complete). Otherwise a failed status with stage
    'startup' is written. A status owned by a live run is left alone."""
    mode, name = mode_folder(argv)
    path = Path(root or RESULTS) / mode / name
    old = _read_json(path)
    if live_run(old):
        return None
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    launch = {"state": "failed", "stage": "startup", "when": _now(), "argv": list(argv),
              "python": sys.executable, "type": type(exc).__name__, "message": str(exc), "traceback": tb}
    if old and old.get("state") == "ok":
        status = {"last_launch": launch, **{k: v for k, v in old.items() if k != "last_launch"}}
    else:
        status = {"run_id": time.strftime("%Y%m%dT%H%M%S") + "-" + mode, "mode": mode, "state": "failed",
                  "started": launch["when"], "updated": launch["when"], "argv": list(argv),
                  "stages": [{"name": "startup", "state": "failed", "seconds": 0.0, "note": ""}],
                  "error": {"stage": "startup", "type": launch["type"], "message": launch["message"],
                            "traceback": tb}, "last_launch": launch}
    _write_json_plain(path, status)
    return path


try:
    import matplotlib

    matplotlib.use("Agg")                   # before any pyplot import; no window is ever opened

    import numpy as np
    import pandas as pd

    import inference as inf
    import models as mdl
    import pipeline as pl
    import report
except Exception as _exc:                   # wrong interpreter or a missing package
    if __name__ == "__main__":
        _where = startup_failed(_exc, sys.argv[1:])
        print(f"FAILED at startup: {type(_exc).__name__}: {_exc}. See {_where}", flush=True)
    raise

CODE_FILES = ["pipeline.py", "models.py", "inference.py", "report.py", "run.py"]
PINS = {"python": "3.12.2", "numpy": "1.26.4", "pandas": "2.3.1", "scipy": "1.15.1",
        "statsmodels": "0.14.2", "scikit-learn": "1.6.1", "matplotlib": "3.10.3",
        "openpyxl": "3.1.5", "joblib": "1.4.2"}
HEAVY = ("main", "tau", "wf", "sens", "placebo")
HOME_MARK = "/" + "Users" + "/"             # personal path marker, never allowed in the release
LOG = logging.getLogger("pipeline")


class Terminated(BaseException):
    """Raised by the signal handler so that the stage records the stop in STATUS.json."""


class Busy(RuntimeError):
    """Another run is still writing to the output folder."""


def _f3(v) -> str:
    return "NA" if v is None or v != v else f"{v:.3f}"


def _on_signal(signum, frame):
    signal.signal(signum, signal.SIG_DFL)
    if hasattr(signal, "SIGALRM"):          # hard stop if the graceful exit stalls
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(20)
    raise Terminated(f"stopped by signal {signal.Signals(signum).name} (time limit, closed terminal "
                     "or external stop)")


GENERATED = ("results.json", "results_macros.tex", "results_macros.json", "config_macros.tex", "manifest.json",
             "STATUS.json", "run.log", "STATUS_figures.json", "figures.log", "tables", "tables_tex",
             "predictions", "figures")


def rotate_previous(out: Path) -> str | None:
    """Clear the mode folder for a new run. The outputs of a complete run (STATUS.json with
    state ok) go to _previous, which therefore always holds the last complete run; anything
    else (a failed, stopped or unidentified run) goes to _failed. One generation of each is
    kept. Returns the name of the folder that received the outputs."""
    items = [out / name for name in GENERATED if (out / name).exists()]
    if not (out / "results.json").exists() or not items:
        return None
    status = _read_json(out / "STATUS.json")
    dest = out / ("_previous" if status and status.get("state") == "ok" else "_failed")
    try:
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True, exist_ok=True)
        for p in items:
            shutil.move(str(p), str(dest / p.name))
    except OSError as exc:                  # never block a run because of housekeeping
        print(f"could not move the earlier outputs to {dest.name}: {exc}", flush=True)
    return dest.name


class _Heartbeat(logging.Handler):
    """Refresh 'updated' in STATUS.json whenever the run logs (per threshold, per fold), so a
    stage that takes minutes can be told apart from a process that died."""

    def __init__(self, run):
        super().__init__(logging.INFO)
        self.run = run

    def emit(self, record):
        if time.time() - self.run.written > 5.0:
            try:
                self.run.write_status()
            except OSError:                 # a disk problem is reported at the stage boundary
                pass


class Run:
    """State of one run: output folder, log, STATUS.json and the results dictionary."""

    def __init__(self, out, mode, argv, status_name="STATUS.json", log_name="run.log", rotate=False):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        if self.out.parent == RESULTS and not (RESULTS / ".gitignore").exists():
            # Outputs are private or large (predictions, raster EPS, logs with local paths).
            (RESULTS / ".gitignore").write_text("*\n", encoding="utf-8")
        for name in {status_name, "STATUS.json"}:       # one run at a time per folder
            other = _read_json(self.out / name)
            if live_run(other):
                raise Busy(f"run {other.get('run_id')} (process {other.get('pid')}) is still writing to "
                           f"{self.out}; nothing was started. Wait for it to finish, or stop it first.")
        if rotate:
            rotate_previous(self.out)
        self.mode = mode
        self.status_path = self.out / status_name
        self.run_id = time.strftime("%Y%m%dT%H%M%S") + "-" + mode
        self.warn, self._seen, self.written = Counter(), Counter(), 0.0
        self.soft_failed = []                           # errors of stages that do not stop the run
        self.status = {
            "run_id": self.run_id, "mode": mode, "state": "running", "started": _now(),
            "updated": _now(), "pid": os.getpid(), "host": platform.node(), "argv": list(argv),
            "versions": {}, "font": None, "stages": [],
            "warnings": {}, "contract_warnings": [],
            "error": {"stage": "", "type": "", "message": "", "traceback": ""},
            "headline": {"d": None, "p": None, "n_train_events": None, "n_test_events": None,
                         "auc_train": None, "auc_test": None}}
        self.res = {"meta": {"run_id": self.run_id, "mode": mode, "argv": list(argv)}, "specs": {}}
        self._logging(log_name)
        self.write_status()

    def _logging(self, log_name):
        LOG.setLevel(logging.INFO)
        LOG.propagate = False
        for h in list(LOG.handlers):
            LOG.removeHandler(h)
        fh = logging.FileHandler(self.out / log_name, mode="w", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("%(message)s"))
        LOG.addHandler(fh)
        LOG.addHandler(sh)
        LOG.addHandler(_Heartbeat(self))
        logging.captureWarnings(True)       # warnings go to the log file, never lost on screen
        pyw = logging.getLogger("py.warnings")
        pyw.propagate = False
        for h in list(pyw.handlers):
            pyw.removeHandler(h)
        pyw.addHandler(fh)
        for cat in (UserWarning, RuntimeWarning, FutureWarning):
            warnings.simplefilter("always", cat)
        shown = warnings.showwarning

        def hook(message, category, filename, lineno, file=None, line=None):
            self.warn[category.__name__] += 1          # counts by category go to STATUS.json
            key = (category.__name__, str(message)[:160])
            self._seen[key] += 1
            if self._seen[key] <= 3:                    # log the first occurrences only
                shown(message, category, filename, lineno, file, line)

        warnings.showwarning = hook
        self._fault = open(self.out / "fault.log", "w", encoding="utf-8")
        faulthandler.enable(self._fault)

    def write_status(self):
        self.written = time.time()
        self.status["updated"] = _now()
        self.status["warnings"] = dict(self.warn + mdl.WARN_COUNTS)
        report.write_json(self.status_path, self.status)

    def contract_warning(self, msg):
        self.status["contract_warnings"].append(msg)
        LOG.warning("contract: %s", msg)

    def headline(self, **kw):
        self.status["headline"].update(kw)

    def save(self):
        report.write_results(self.out, self.res)

    @contextmanager
    def stage(self, name, fatal=True):
        """One stage of the run, recorded in STATUS.json. A failure stops the run, except in a
        stage opened with fatal=False: its error is recorded, the stage is reported as failed,
        the stages after it still run (so the outputs of the earlier stages are written), and
        the run ends in state failed (see finish). A stop by signal always ends the run."""
        entry = {"name": name, "state": "running", "seconds": None, "note": ""}
        self.status["stages"].append(entry)
        self.write_status()
        LOG.info("stage %s: start", name)
        t0 = time.time()
        try:
            yield entry
        except BaseException as exc:
            tb = traceback.format_exc()
            entry.update(state="failed", seconds=round(time.time() - t0, 2))
            error = {"stage": name, "type": type(exc).__name__, "message": str(exc), "traceback": tb,
                     "report": getattr(exc, "report", None)}  # for example the per-year ratio table
            LOG.error("stage %s FAILED after %.1f s\n%s", name, time.time() - t0, tb)
            if not fatal and isinstance(exc, Exception):
                self.soft_failed.append(error)
                self.status["error"] = error
                self.write_status()
                print(f"FAILED at {name}: the run continues with the stages that do not need it; "
                      f"see {self.status_path}", flush=True)
                return
            self.status.update(state="failed", error=error)
            self.write_status()
            print(f"FAILED at {name}: see {self.status_path}", flush=True)
            raise SystemExit(1) from None
        entry.update(state="ok", seconds=round(time.time() - t0, 2))
        LOG.info("stage %s: ok in %.1f s. %s", name, entry["seconds"], entry["note"])
        self.write_status()

    def finish(self) -> int:
        """Close the run. State ok, unless a stage that does not stop the run failed: then the
        state is failed, the error names the first such stage and the exit code is 1."""
        failed = [e["stage"] for e in self.soft_failed]
        if failed:
            self.status.update(state="failed", error=self.soft_failed[0])
        else:
            self.status["state"] = "ok"
        self.write_status()
        faulthandler.disable()
        self._fault.close()
        fault = self.out / "fault.log"
        if fault.exists() and fault.stat().st_size == 0:
            fault.unlink()
        if failed:
            print(f"FAILED at {', '.join(failed)}: the other stages are complete; see {self.status_path}",
                  flush=True)
            return 1
        print(f"DONE ok: {self.status_path}", flush=True)
        return 0


def sync_figures_status(out, entry: dict, error: dict | None) -> None:
    """Carry a figure rebuild (--only figures) into the STATUS.json of the run it belongs to,
    the file that the manuscript build reads. A failed rebuild marks the run failed, because
    its figure files are then a mix of old and new. A successful one repairs a run whose only
    failure was the figures stage; it cannot repair a failure elsewhere."""
    path = Path(out) / "STATUS.json"
    st = _read_json(path)
    if not st or live_run(st):
        return
    stages = st.setdefault("stages", [])
    new = dict(entry, rebuilt=_now())
    at = [i for i, s in enumerate(stages) if s.get("name") == "figures"]
    if at:
        stages[at[-1]] = new
    else:
        stages.append(new)
    if entry.get("state") != "ok":
        st.update(state="failed", error=dict(error or {"stage": "figures"}))
    elif (st.get("state") == "failed" and st.get("error", {}).get("stage") == "figures"
          and all(s.get("state") == "ok" for s in stages)):
        st.update(state="ok", error={"stage": "", "type": "", "message": "", "traceback": ""})
    st["updated"] = _now()
    _write_json_plain(path, st)


# --------------------------------------------------------------------------- environment

def env_stage(run: Run, cfg) -> None:
    import joblib
    import openpyxl
    import scipy
    import sklearn
    import statsmodels
    vers = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "statsmodels": statsmodels.__version__,
            "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
            "openpyxl": openpyxl.__version__, "joblib": joblib.__version__}
    for name, want in PINS.items():
        if vers.get(name) != want:
            run.contract_warning(f"{name} is {vers.get(name)}, the pinned version is {want}")
    style = report.set_style()
    LOG.info("font %s (%s)", style["font"], style["path"])
    if style["font"] != "Arial":
        run.contract_warning("Arial not found, figures use DejaVu Sans")
    if style["ttc"]:
        run.contract_warning("the figure font is a .ttc collection, check the embedded font")
    run.status.update(versions=vers, font=style["font"])
    frozen = pl.Config()                                # the macro names follow the frozen grid
    run.res["meta"].update(
        versions=vers, font=style["font"], font_file=style["file"], seed=cfg.seed, config=cfg.dump(),
        config_sha256=cfg.sha256(), config_sha_short=cfg.sha256()[:12], n_jobs=cfg.n_jobs,
        started=run.status["started"], cpu_count=os.cpu_count(),
        code_sha256={f: report.sha256_file(CODE_DIR / f) for f in CODE_FILES + [pl.PRIVATE_PRICE_CHECK_FILE]
                     if (CODE_DIR / f).exists()},
        registry={"tau_grid": list(frozen.tau_grid), "wf_folds": len(frozen.wf_shares) - 1,
                  "boot_block_sens": list(frozen.boot_block_sens)},
        primary_auc=report.primary_auc_meta(cfg.cross_fit_auc),
        conventions={
            "rows": "integer positions of trading rows; lags, windows and horizons count rows",
            "label": "y = 1 when side times the log return from t0 to t1 is positive",
            "auc_interval": "95 percent percentile interval, circular block bootstrap over trading rows",
            "d_auc": "AUC of the proposed model minus AUC of the model in the row, paired replicates",
            "auc_pooled": "validation samples and walk-forward pools hold the scores of several fits; "
                          "auc ranks all of them together, so it also compares the score levels of the "
                          "fits (a base-rate row is then not 0.5 by construction)",
            "auc_strat": "AUC over pairs of events scored by the same fit (validation fold or "
                         "walk-forward refit), sum of n1 n0 AUC over folds divided by the sum of n1 n0, "
                         "so a fold weighs by its number of pairs of a positive and a negative event; "
                         "a score that is constant inside every fold has 0.5. Its interval resamples "
                         "blocks of trading rows over the whole segment and recomputes the fold weights "
                         "from the pairs of every replicate (inference.boot_compare)",
            "auc_primary_basis": f"{cfg.cross_fit_auc} ({report.BASIS_WORDS[cfg.cross_fit_auc]}): the "
                                 "PRIMARY basis of every AUC that combines the scores of several fits "
                                 "(purged K-fold before and after selection, shuffled K-fold, walk-forward "
                                 "pools); the other basis is always reported next to it",
            "cross_fit_auc": "the configuration switch that names the primary basis. The ladder, S2 and "
                             "the logit_F condition of the scenario rule, the SVM tuning criterion, the "
                             "figures, the table bodies in tables_tex and every macro with Primary in its "
                             "name follow it. Keys and macros with strat or Strat are always the within-fold "
                             "statistic; those with neither Strat nor Primary are always the pooled one",
            "out_of_bag": "out-of-bag scores come from a different subset of trees for every event; "
                          "the rung is known to be pessimistic and has no fold structure",
            "hard_prediction": "probability at or above 0.5; score above zero for ar_rule and svm_FP; "
                               "for uninformed the majority class of the unweighted training labels "
                               "(ties to class 1), while its score is the weighted training share",
            "event_rate": "CUSUM triggers per eligible row (rows from ev_start within the segment)",
            "ess": "effective sample size, the sum of average uniqueness over the events",
            "roll": "first row of each calendar year (the rule of the matrix build)",
            "fd_weights": "n_weights counts lag 0, max_lag is the highest lag; weight_sum is the share "
                          "of the level kept by the truncated filter",
            "samples": "train is apparent, val is purged out-of-fold, test is after fit_end"})
    LOG.info("run %s, mode %s, config %s, %d worker processes", run.run_id, run.mode,
             cfg.sha256()[:12], cfg.n_jobs)


# --------------------------------------------------------------------------- synthetic demo data

def _ar1(e: np.ndarray, rho: float) -> np.ndarray:
    out = np.zeros(len(e))
    for t in range(1, len(e)):
        out[t] = rho * out[t - 1] + e[t]
    return out


# Calendar of the synthetic demo. It is invented: a sample period with round end points and a
# number of rows per calendar year that rises steadily, so that the grid is irregular and
# sparse at the start, as a thinly traded forward contract is. The counts sum to the default
# number of rows of the configuration. Nothing here is taken from the calendar of the
# proprietary series, which stays in the private sidecar file and is never needed by the demo.
DEMO_SPAN = ("2018-04-02", "2025-08-29")
DEMO_ROWS_BY_YEAR = {2018: 85, 2019: 135, 2020: 160, 2021: 175, 2022: 195, 2023: 220, 2024: 240, 2025: 148}


def _demo_dates(rng) -> pd.DatetimeIndex:
    """Irregular business-day grid for the demo: DEMO_ROWS_BY_YEAR rows in each calendar year,
    drawn at random among the weekdays of DEMO_SPAN, whose first and last day are always rows."""
    first, last = (pd.Timestamp(d) for d in DEMO_SPAN)
    picked = []
    for yr, k in DEMO_ROWS_BY_YEAR.items():
        days = pd.bdate_range(max(first, pd.Timestamp(f"{yr}-01-01")), min(last, pd.Timestamp(f"{yr}-12-31")))
        keep = {0} if days[0] == first else set()
        if days[-1] == last:
            keep.add(len(days) - 1)
        rest = [i for i in range(len(days)) if i not in keep]
        extra = rng.choice(rest, size=min(k, len(days)) - len(keep), replace=False)
        picked.append(days[np.sort(np.r_[sorted(keep), extra]).astype(int)])
    return pd.DatetimeIndex(np.concatenate([d.values for d in picked]), name="timestamp")


def _demo_fundamentals(dates: pd.DatetimeIndex, rng) -> np.ndarray:
    """Seasonal AR(1) series on the calendar grid, sampled at the trading dates."""
    cal = pd.date_range(dates[0], dates[-1], freq="D")
    pos = cal.get_indexer(dates)
    doy = cal.dayofyear.to_numpy()
    level = {"ena": (9000, 4000, 9000, 35000), "ear": (10000, 30000, 13000, 110000),
             "carga": (6500, 11500, 12500, 41000)}
    amp = {"ena": 0.55, "ear": 0.25, "carga": 0.05}
    noise = {"ena": 0.05, "ear": 0.01, "carga": 0.012}
    out = np.empty((len(dates), len(pl.FUNDAMENTALS)))
    for j, v in enumerate(pl.FUNDAMENTALS):
        kind, _, region = v.partition("_")
        phase = rng.uniform(0, 2 * math.pi)
        season = np.sin(2 * math.pi * doy / 365.25 + phase)
        if kind == "intercambio":
            path = 2500.0 * (0.8 * season + _ar1(rng.standard_normal(len(cal)) * 0.15, 0.95))
        else:
            a = _ar1(rng.standard_normal(len(cal)) * noise[kind], 0.97)
            path = level[kind][pl.REGIONS.index(region)] * np.exp(amp[kind] * season + a)
        out[:, j] = path[pos]
    return out


def _demo_prices(dates: pd.DatetimeIndex, rng) -> dict:
    """The five price columns of a synthetic matrix on the given trading dates. The forward
    price is a GARCH(1,1) random walk in logs with artificial jumps at the annual rolls and the
    spot price a clipped AR(1) in logs; both are drawn from rng alone, so they are independent
    of whatever fundamentals share the dates. Order of the draws: the innovations of the forward
    returns, the roll jumps, the innovations of the spot price."""
    n = len(dates)
    month = dates.month.to_numpy()
    roll_y = pl.roll_rows(dates)                       # annual roll: first row of a calendar year
    roll_m = np.r_[False, (month[1:] != month[:-1]) | roll_y[1:]]
    eps = rng.standard_normal(n)
    r = np.zeros(n)
    s2 = 2.25e-4
    for t in range(1, n):                              # GARCH(1,1) returns of the forward price
        s2 = 4.5e-6 + 0.08 * r[t - 1] ** 2 + 0.90 * s2
        r[t] = math.sqrt(s2) * eps[t]
    jump = np.where(roll_y, rng.normal(0.0, 0.10, n), 0.0)
    raw = 180.0 * np.exp(np.cumsum(r + jump))
    spot = np.clip(150.0 * np.exp(_ar1(rng.standard_normal(n) * 0.12, 0.97)), 60.0, 680.0)
    a1_etf = pl.continuous_series(raw, roll_y)
    m0_etf = pl.continuous_series(spot, roll_m)
    return {"preco_m0": spot, "preco_m0_etf": m0_etf, "preco_a1": raw, "preco_a1_etf": a1_etf,
            "spread_etf": a1_etf - m0_etf}


def demo_data(seed: int = 0) -> pd.DataFrame:
    """Synthetic matrix with the exact 21-column schema. The forward price is a GARCH(1,1)
    random walk in logs with artificial annual roll jumps, independent of the fundamentals, so
    any out-of-sample AUC systematically away from 0.5 would point to a leak in the code.
    Fundamentals come from ../data/public_series.csv when that file exists (public release).
    When it holds the full daily calendar, the demo keeps the weekdays with complete values and
    draws among them as many rows as the demo grid has, so the grid stays irregular."""
    rng = np.random.default_rng(seed)
    public = BASE / "data" / "public_series.csv"
    dates, fund = None, None
    if public.exists():
        f = pd.read_csv(public, index_col=0, parse_dates=True)
        if all(c in f.columns for c in pl.FUNDAMENTALS):
            f = f[pl.FUNDAMENTALS].dropna()
            f.index = pd.DatetimeIndex(f.index, name="timestamp").normalize()
            f = f[f.index.dayofweek < 5]
            size = sum(DEMO_ROWS_BY_YEAR.values())
            if len(f) > size:                           # a daily calendar: thin it to a trading grid
                f = f.iloc[np.sort(rng.choice(len(f), size=size, replace=False))]
            if len(f) >= 300:
                dates = pd.DatetimeIndex(f.index, name="timestamp")
                fund = f.to_numpy(dtype=float)
    if dates is None:
        dates = _demo_dates(rng)
        fund = _demo_fundamentals(dates, rng)
    df = pd.DataFrame(_demo_prices(dates, rng), index=dates)
    for j, v in enumerate(pl.FUNDAMENTALS):
        df[v] = fund[:, j]
    return df[pl.COLUMNS].astype("float64")


# --------------------------------------------------------------------------- placebo stage

# Seeds of the synthetic paths of the placebo stage: seed of the configuration plus this offset
# plus the number of the draw (1, 2, ...). The offset lies beyond every seed that the pipeline
# derives from the configuration (the seed itself for the demo matrix and the forests, plus the
# fold number for the permutation importance, plus 1000 for the bootstrap, plus 2000 for the
# white-noise reference), and each seed opens a generator of its own: no stream of another
# stage is consumed.
PLACEBO_SEED_OFFSET = 7000


def placebo_seeds(cfg) -> list[int]:
    return [int(cfg.seed) + PLACEBO_SEED_OFFSET + r for r in range(1, int(cfg.placebo_draws) + 1)]


def placebo_matrix(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """A copy of the matrix of the run in which the five price columns are replaced by a
    synthetic path of the demo generator (_demo_prices) on the same trading dates. The
    calendar and the 16 fundamentals are kept as they are, so in a run on real data they are
    the real ones; the price is independent of them by construction."""
    out = df.copy()
    prices = _demo_prices(df.index, np.random.default_rng(int(seed)))
    for c in pl.PRICE_COLS:
        out[c] = prices[c]
    return out[pl.COLUMNS].astype("float64")


def placebo_run(df: pd.DataFrame, cfg, on_draw=None) -> tuple[dict, list[float]]:
    """The placebo exercise: cfg.placebo_draws synthetic price paths; on each, the filters, the
    main specification (hold-out) and the walk-forward are estimated and evaluated by the
    functions of the real stages with the configuration of the run (same grids, same bootstrap).
    No threshold grid, no sensitivity run and no figure. Returns the block for results.json
    (models.placebo_summary plus the design, the seeds, one entry per draw and every record)
    and the seconds of each draw. on_draw(r, R) is called before draw r starts.

    A draw is not run in strict mode: a path with too few events is recorded with its status
    and contributes no interval. Any other failure raises and fails the stage."""
    n = len(df)
    fit_end = cfg.row(n, cfg.train_share)
    seeds = placebo_seeds(cfg)
    records, per_draw, seconds = [], [], []
    for r, seed in enumerate(seeds, 1):
        if on_draw is not None:
            on_draw(r, len(seeds))
        t0 = time.time()
        pm = placebo_matrix(df, seed)
        pl.validate_matrix(pm, strict=False)            # schema and consistency of the price columns
        filt = pl.fit_filters(pm, fit_end, cfg)
        fit = mdl.fit_spec(pm, fit_end, cfg.tau_main, cfg, filt)
        main = mdl.eval_spec(fit, n, cfg)
        wf = mdl.walk_forward(pm, cfg, {(int(fit_end), float(cfg.tau_main)): fit})
        rec = mdl.placebo_records(main, wf["pooled"], r)
        records += rec
        defined = [x for x in rec if x["defined"]]
        per_draw.append({
            "draw": r, "seed": seed, "status": main["status"], "reason": main["reason"], "d": main["d"],
            "p": main["p"], "K": main["cv"].get("K"), "n_train": main["events"]["train"]["n"],
            "n_test": main["events"]["test"]["n"], "wf_folds_ok": len(wf["pooled"]["folds"]),
            "n_wf": wf["pooled"]["n"], "n": len(defined), "excl": sum(1 for x in defined if x["excludes"])})
        seconds.append(round(time.time() - t0, 2))
        LOG.info("%d training and %d test events, d = %.2f, AR(%d), status %s; %d intervals, %d exclude 0.5; "
                 "%.1f s", per_draw[-1]["n_train"], per_draw[-1]["n_test"], main["d"], main["p"],
                 main["status"], per_draw[-1]["n"], per_draw[-1]["excl"], seconds[-1])
        del pm, filt, fit, main, wf
    out = mdl.placebo_summary(records, len(seeds))
    out.update(
        seeds=seeds, seed_rule=f"seed of the configuration + {PLACEBO_SEED_OFFSET} + number of the draw",
        design={
            "prices": "the five price columns are a synthetic path of the demo generator: GARCH(1,1) "
                      "random walk in logs with jumps at the annual rolls for the forward price, clipped "
                      "AR(1) in logs for the spot price; independent of the fundamentals by construction",
            "kept": "the trading calendar and the 16 fundamentals of the matrix of the run",
            "estimation": "per path: filters, main specification on the chronological hold-out and "
                          "expanding-window walk-forward, with the configuration of the run (same grids, "
                          "same bootstrap replicates and block length rule); no threshold grid, no "
                          "sensitivity run",
            "counted": "one interval per path, model and evaluation; a model enters when its score is "
                       "not constant (the base-rate row is left out); an interval excludes 0.5 when its "
                       "lower end is above 0.5 or its upper end is below 0.5",
            "dependence": "the intervals of one path are not independent: the three evaluations share "
                          "events and the models share the labels"},
        models=list(mdl.PLACEBO_MODELS), evaluations=dict(mdl.PLACEBO_EVALS),
        groups={g: {"words": w, "models": [m for m in mdl.PLACEBO_MODELS if mdl.placebo_group(m) == g]}
                for g, w in mdl.PLACEBO_GROUPS},
        per_draw=per_draw, records=records)
    return out, seconds


# --------------------------------------------------------------------------- self-checks

def _snapshot(df, fit_end, cfg):
    filt = pl.fit_filters(df, fit_end, cfg)
    ev, info = pl.sample_events(df, filt, cfg.tau_main, fit_end, cfg)
    X, _ = pl.build_features(df, filt, ev, cfg)
    return filt, ev, X


def _demo_ctx(ctx):
    if "demo" not in ctx:
        cfg = replace(ctx["cfg"], d_grid=(0.0, 0.25, 0.5, 0.75, 1.0), d_fixed=None)
        df = demo_data(cfg.seed)
        fit_end = cfg.row(len(df), cfg.train_share)
        ctx.update(demo=df, demo_cfg=cfg, fit_end=fit_end, snap=_snapshot(df, fit_end, cfg))
    return ctx


def _c_weights(ctx):
    assert np.array_equal(pl.fd_weights(1.0, 1e-3), [1.0, -1.0]), pl.fd_weights(1.0, 1e-3)
    assert np.array_equal(pl.fd_weights(0.0, 1e-3), [1.0]), pl.fd_weights(0.0, 1e-3)
    w = pl.fd_weights(0.5, 1e-3)
    assert np.allclose(w[:4], [1.0, -0.5, -0.125, -0.0625], rtol=0, atol=1e-15), w[:4]
    return f"{len(w)} weights at d = 0.5"


def _c_timing(ctx):
    x = np.random.default_rng(1).normal(size=60).cumsum()
    fd = pl.frac_diff(x, pl.fd_weights(1.0, 1e-3))
    assert np.isnan(fd[0]) and np.array_equal(fd[1:], x[1:] - x[:-1]), "d = 1 must give x[t] - x[t-1] at row t"
    return "value at row t uses prices through t"


def _c_cusum(ctx):
    rows, sides = pl.cusum_events([0.6, 0.6, -0.2, -1.5, 0.3, 2.0], 1.0)
    assert rows.tolist() == [1, 3, 5] and sides.tolist() == [1, -1, 1], (rows, sides)
    return "events (1, +1), (3, -1), (5, +1)"


def _c_barrier(ctx):
    x = np.array([0.0, 0.005, 0.02, 0.0, 0.0, -0.002, 0.003, -0.004, 0.0, 0.0, 0.0, 0.0])
    vol = np.full(len(x), 0.01)
    up = pl.triple_barrier(x, [0], [1], vol, 3, (1.0, 1.0), 99)
    assert up.iloc[0][["t1", "kind", "y"]].tolist() == [2, "pt", 1] and up["ret"].iloc[0] == 0.02, up
    dn = pl.triple_barrier(x, [0], [-1], vol, 3, (1.0, 1.0), 99)
    assert dn.iloc[0][["t1", "kind", "y"]].tolist() == [2, "sl", 0] and dn["ret"].iloc[0] == -0.02, dn
    vt = pl.triple_barrier(x, [4], [1], vol, 3, (1.0, 1.0), 99)
    assert vt.iloc[0][["t1", "kind", "y"]].tolist() == [7, "vt", 0] and vt["ret"].iloc[0] == -0.004, vt
    cut = pl.triple_barrier(x, [3, 4, 8, 9], [1, 1, 1, 1], vol, 3, (1.0, 1.0), 7)
    assert cut["t0"].tolist() == [3, 8], cut         # rows 4 and 9 lack a full window in their segment
    return "upper touch, mirrored lower touch, vertical exit, truncated events dropped"


def _c_uniq(ctx):
    u = pl.avg_uniqueness([0, 1], [2, 3], 10)
    assert np.allclose(u, [0.75, 0.75]), u
    assert np.array_equal(pl.avg_uniqueness([0, 5], [2, 7], 10), [1.0, 1.0])
    return "overlapping labels 0.75 each, disjoint labels 1"


def _c_folds(ctx):
    rng = np.random.default_rng(2)
    t0 = np.sort(rng.choice(400, 50, replace=False))
    t1 = t0 + rng.integers(1, 6, 50)
    seen = []
    for tr, va in pl.purged_kfold(t0, t1, 5, 10):
        lo, hi = t0[va].min(), t1[va].max()
        assert not ((t0[tr] <= hi) & (t1[tr] >= lo)).any(), "a training label overlaps the validation span"
        assert not ((t0[tr] > hi) & (t0[tr] <= hi + 10)).any(), "embargo violated"
        assert len(tr) > 0 and not set(tr) & set(va)
        seen += va.tolist()
    assert seen == list(range(50)), "validation blocks must partition the events"
    return "no overlap, embargo respected, blocks partition the events"


def _c_auc(ctx):
    from sklearn.metrics import roc_auc_score
    assert inf.auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert inf.auc([0, 1, 0, 1], [0.3, 0.3, 0.3, 0.3]) == 0.5
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.normal(size=200), 1)             # rounded, so there are ties
    assert abs(inf.auc(y, s) - roc_auc_score(y, s)) < 1e-12
    return "matches roc_auc_score, ties included"


def _c_join(ctx):
    c = _demo_ctx(ctx)
    df, cfg, filt = c["demo"].copy(), c["demo_cfg"], c["snap"][0]
    n = len(df)
    for j, v in enumerate(pl.FUNDAMENTALS):           # every feature equals its row number
        df[v] = np.arange(n, dtype=float) + 1000.0 * j
    ev, _ = pl.sample_events(df, filt, cfg.tau_main, c["fit_end"], cfg)
    X, blocks = pl.build_features(df, filt, ev, cfg)
    t0 = ev["t0"].to_numpy()
    assert len(blocks["F"]) == len(pl.FUNDAMENTALS) * (cfg.n_lags + 1)
    for j, v in enumerate(pl.FUNDAMENTALS):
        assert np.array_equal(X[v].to_numpy(), t0 + 1000.0 * j), v
        for k in range(1, cfg.n_lags + 1):
            assert np.array_equal(X[f"{v}_lag{k}"].to_numpy(), t0 - k + 1000.0 * j), (v, k)
    side = ev["side"].to_numpy(dtype=float)
    fd_std = (filt["fd"] - filt["fd_mu"]) / filt["fd_sd"]
    assert np.array_equal(X["side"].to_numpy(), side)
    for k in range(filt["ar"]["p"]):
        assert np.array_equal(X[f"side_x_fdstd_lag{k}"].to_numpy(), side * fd_std[t0 - k]), k
    # The AR forecast of the next log return plus the next residual is the realised return.
    gap = np.abs(filt["logret"][1:] - filt["drift"][:-1] - filt["resid"][1:])
    assert np.isfinite(gap).sum() > 100 and np.nanmax(gap) < 1e-9, f"forecast identity off by {np.nanmax(gap)}"
    # With AR order 0 the in-sample block starts at the first defined row of the filtered
    # series; the R2 against the no-change benchmark needs the row before it.
    flat = pl.fit_filters(c["demo"], c["fit_end"], replace(cfg, d_fixed=1.0, ar_order=0))
    ins = flat["ar"]["ins"]
    assert flat["ar"]["p"] == 0 and all(math.isfinite(ins[k]) for k in ("r2_mean", "r2_nochange", "r2_rw")), ins
    return f"{len(ev)} events, {X.shape[1]} columns keyed by event date"


def _perturb(df, cut, rng):
    """A copy of the matrix in which every value after row cut is replaced by noise."""
    later = np.arange(len(df)) > cut
    d2 = df.copy()
    for col in pl.COLUMNS:
        v = df[col].to_numpy()[later]
        noise = rng.lognormal(0.0, 0.5, len(v)) if (df[col] > 0).all() else rng.normal(0.0, 1.0, len(v))
        d2.loc[later, col] = v * noise
    return d2


def _c_future(ctx):
    """Replace every value after a cut row with noise: nothing computed at or before the cut,
    and no label that ends at or before it, may change by a single bit."""
    c = _demo_ctx(ctx)
    df, cfg, fit_end = c["demo"], c["demo_cfg"], c["fit_end"]
    fa, ea, xa = c["snap"]
    n = len(df)
    rng = np.random.default_rng(7)
    for cut in (fit_end - 1, fit_end + (n - fit_end) // 2):
        fb, eb, xb = _snapshot(_perturb(df, cut, rng), fit_end, cfg)
        for key in ("d", "k0", "start", "ev_start", "fd_mu", "fd_sd"):
            assert fa[key] == fb[key], f"cut {cut}: {key} changed from {fa[key]} to {fb[key]}"
        for key in ("clip_lo", "clip_hi", "mean", "sd"):
            assert fa["resid_info"][key] == fb["resid_info"][key], f"cut {cut}: residual {key} changed"
        assert fa["ar"]["p"] == fb["ar"]["p"] and np.array_equal(fa["ar"]["coef"], fb["ar"]["coef"]), \
            f"cut {cut}: AR coefficients changed"
        assert np.array_equal(fa["w"], fb["w"]), f"cut {cut}: weights changed"
        # The whole selection tables, not only the selected d and p: a leak that moves a
        # statistic without moving the choice must fail as well.
        assert fa["adf"].equals(fb["adf"]), f"cut {cut}: the ADF table of the d grid changed"
        assert fa["ar"]["table"].equals(fb["ar"]["table"]), f"cut {cut}: the BIC table changed"
        for key in ("fd", "resid", "z", "vol", "drift"):
            assert np.array_equal(fa[key][:cut + 1], fb[key][:cut + 1], equal_nan=True), \
                f"cut {cut}: {key} changed at or before the cut"
        a, b = ea[ea["t0"] <= cut], eb[eb["t0"] <= cut]
        assert a.index.equals(b.index) and a["side"].equals(b["side"]), f"cut {cut}: events changed"
        trn = (a["segment"] == "train").to_numpy()
        assert trn.any() and (a.loc[trn, "t1"] < fit_end).all() and (b.loc[trn, "t1"] < fit_end).all(), \
            f"cut {cut}: a training label ends at or after row {fit_end}"
        done = (a["t1"] <= cut).to_numpy()
        assert done[trn].all(), f"cut {cut}: a training label is not resolved at the cut"
        for col in ("t1", "kind", "ret", "y"):
            assert a.loc[done, col].equals(b.loc[done, col]), f"cut {cut}: label column {col} changed"
        for col in ("u", "w"):
            assert a.loc[trn, col].equals(b.loc[trn, col]), f"cut {cut}: training {col} changed"
        assert xa.loc[a.index].equals(xb.loc[b.index]), f"cut {cut}: features changed"
    return f"bit-identical through rows {fit_end - 1} and {fit_end + (n - fit_end) // 2}"


def _c_api(ctx):
    cfg = ctx["cfg"]
    rng = np.random.default_rng(4)
    X = rng.normal(size=(60, 8))
    y = rng.integers(0, 2, 60)
    y[:4] = [0, 1, 0, 1]
    w = rng.uniform(0.5, 1.5, 60)
    splits = pl.purged_kfold(np.arange(60) * 3, np.arange(60) * 3 + 2, 3, 2)
    rf = {"n_estimators": 25, "max_depth": 3, "min_samples_leaf": 2, "max_features": "sqrt",
          "max_samples": 0.6, "seed": 1}
    best, tab, oof = mdl.cv_search("rf", [rf, dict(rf, max_depth=2, max_features=0.33)], X, y, w,
                                   splits, cfg.n_jobs)             # also exercises the worker processes
    assert np.isfinite(oof).all() and len(tab) == 2 and tab["selected"].sum() == 1
    assert {"auc_oof_pooled", "auc_oof_strat"} <= set(tab.columns)
    forest = mdl.fit_model("rf", dict(rf, oob=True), X, y, w)
    assert forest.est.oob_decision_function_.shape == (60, 2)
    assert np.isfinite(mdl.oob_scores(forest.est)).all(), "25 trees leave every event out of bag at least once"
    with warnings.catch_warnings():                     # one tree: most events are never out of bag,
        warnings.simplefilter("ignore", UserWarning)    # which scikit-learn reports with a warning
        one = mdl.fit_model("rf", dict(rf, n_estimators=1, max_samples=1.0, oob=True), X, y, w)
    never = one.est.oob_decision_function_.sum(axis=1) == 0
    assert 0 < never.sum() < 60 and np.array_equal(np.isnan(mdl.oob_scores(one.est)), never), \
        "events that are never out of bag must come back as NaN, not as a score of 0"
    job = mdl._fold_job(X, y, w, *splits[0], X, rf, replace(cfg, mda_repeats=2, min_class_per_block=1), 0)
    assert job["mean"].shape == (8,) and np.isfinite(job["sd"]).all() and job["keep"].any()
    assert len(job["pre"]) == len(splits[0][1]) and len(job["member"]) == 60 and isinstance(job["warn"], list)
    _, _, rec = mdl._cv_job("logit", {"C": 1.0}, X, y, w, *splits[0])
    assert isinstance(rec, list) and all(len(r) == 2 for r in rec)
    for kind, grid, crit in (("logit", [{"C": 0.1}, {"C": 1.0}], "logloss"),
                             ("svm", [{"C": 1.0, "gamma": "scale"}, {"C": 1.0, "gamma": 0.01}], "auc_pooled"),
                             ("svm", [{"C": 1.0, "gamma": "scale"}, {"C": 1.0, "gamma": 0.01}], "auc_stratified")):
        b, _, o = mdl.cv_search(kind, grid, X, y, w, splits, 1, crit)
        assert np.isfinite(mdl.fit_predict(kind, b, X, y, w, X)).all() and np.isfinite(o).all()
    s = forest.score(X)
    met = mdl.class_metrics(y, s, s >= 0.5, w, True)
    assert all(math.isfinite(met[k]) for k in ("auc", "auc_w", "acc", "logloss", "brier")), met
    bc = inf.boot_compare(y, {"proposed": s, "other": X[:, 0]}, np.arange(60), 60, 10, 60, 1,
                          hard={"proposed": s >= 0.5, "other": X[:, 0] > 0}, bonf_m=6)
    assert bc["skipped"] < 0.5 and "d_auc_p" in bc["models"]["other"]
    inf.mcnemar(y, s >= 0.5, X[:, 0] > 0)
    assert math.isfinite(inf.hanley_mcneil_se(0.6, 30, 30)) and math.isfinite(inf.min_detectable_auc(0.04))
    assert math.isfinite(inf.nogueira_stability(rng.random((4, 12)) < 0.4))
    e = rng.normal(size=300)
    assert math.isfinite(inf.diebold_mariano(e, rng.normal(size=300))[1])
    diag = pl.ar_diagnostics(e, 2)
    assert math.isfinite(diag["arch5_p"]) and diag["lb_lags"] == [10, 20]
    diag = pl.ar_diagnostics(e, 10)                    # the largest order: lag 10 has no freedom left
    assert diag["lb_lags"] == [15, 20] and math.isfinite(diag["lb10_p"]) and math.isfinite(diag["lb20_p"])
    d, adf = pl.select_d(5.0 + 0.02 * np.cumsum(e), 300, replace(cfg, d_grid=(0.0, 1.0), d_fixed=None))
    assert d in (0.0, 1.0) and len(adf) == 2
    return "scikit-learn, statsmodels, scipy and joblib calls with weights"


def _c_rate(ctx):
    taus = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    rate = pl.gauss_event_rate(taus, 20_000, 11)
    r = [rate[t] for t in taus]
    assert 0.30 <= rate[1.0] <= 0.55, f"event rate at tau = 1 is {rate[1.0]:.3f}, expected 0.30 to 0.55"
    assert all(a > b for a, b in zip(r[:-1], r[1:])), f"event rate is not decreasing in tau: {r}"
    return "rates " + ", ".join(f"{v:.3f}" for v in r)


def _c_tiny(ctx):
    """A complete miniature run, including the degenerate branches (few events, empty pool) and
    the writers of tables and macros."""
    c = _demo_ctx(ctx)
    cfg = replace(ctx["cfg"], n_lags=1, rf_trees=15, rf_grid=((2, 5, "sqrt"),), n_splits=3,
                  n_splits_fallback=2, mda_repeats=2, boot_B=40, logit_C=(1.0,), svm_grid=((1.0, "scale"),),
                  n_jobs=1, d_grid=(0.0, 0.5, 1.0), d_fixed=None, boot_block_sens=(5, 10),
                  tau_grid=(1.0, 4.0), wf_shares=(70, 85, 100), wn_sim_n=2000, acf_lags=10, horizon=5,
                  placebo_draws=1)
    df = c["demo"].iloc[:420]
    n = len(df)
    fit_end = cfg.row(n, cfg.train_share)
    filt = pl.fit_filters(df, fit_end, cfg)
    fit = mdl.fit_spec(df, fit_end, 1.0, cfg, filt)
    main = mdl.eval_spec(fit, n, cfg)
    assert main["status"] == "ok", main["reason"]
    assert list(main["models"]) == mdl.MODELS
    for m, r in main["models"].items():
        assert 0.0 <= r["test"]["auc"] <= 1.0, (m, r["test"]["auc"])
    assert main["models"]["uninformed"]["test"]["auc"] == 0.5
    for rung in ("shuffled", "purged_pre", "purged_post"):      # both versions of a cross-fitted AUC
        assert 0.0 <= main["ladder"][rung]["auc_strat"] <= 1.0 and "strat_lo" in main["ladder"][rung], rung
    assert "auc_strat" in main["models"]["logit_F"]["val"] and "auc_strat" not in main["models"]["logit_F"]["test"]
    few = mdl.eval_spec(mdl.fit_spec(df, fit_end, 4.0, cfg, filt), n, cfg)
    assert few["status"] == "events_only" and not few["models"], few["status"]
    wf = mdl.walk_forward(df, cfg, {(fit_end, 1.0): fit})
    assert wf["folds"][0]["cached"] and wf["pooled"]["n"] == sum(f["n_test"] for f in wf["folds"])
    base = wf["pooled"]["models"]["uninformed"]["test"]         # a constant inside each refit
    assert base["auc_strat"] == 0.5 and (base["auc_strat_lo"], base["auc_strat_hi"]) == (0.5, 0.5), base
    for bad, why in ((replace(cfg, horizon=3), "another horizon"), (replace(cfg, d_fixed=1.0), "another d")):
        try:                                                    # a cached fit of another specification
            mdl.walk_forward(df, bad, {(fit_end, 1.0): fit})
        except AssertionError:
            pass
        else:
            raise AssertionError(f"a cached fit with {why} was reused")
    try:                                                        # filters of another boundary
        mdl.fit_spec(df, fit_end - 10, 1.0, cfg, filt)
    except AssertionError:
        pass
    else:
        raise AssertionError("filters estimated at another boundary were accepted")
    # One placebo draw on the miniature matrix: the fundamentals and the calendar stay, the
    # price columns are a new synthetic path, and the counts add up.
    placebo, secs = placebo_run(df, cfg)
    tot = placebo["total"]
    assert placebo["draws"] == 1 == len(secs) and placebo["seeds"] == placebo_seeds(cfg), placebo["seeds"]
    assert len(placebo["records"]) == len(mdl.PLACEBO_MODELS) * len(mdl.PLACEBO_EVALS) == 24
    assert tot["n"] == sum(1 for r in placebo["records"] if r["defined"]) == placebo["per_draw"][0]["n"]
    assert placebo["per_draw"][0]["status"] == "ok" and tot["n"] == 24, placebo["per_draw"]
    assert tot["excl"] == tot["above"] + tot["below"] == sum(1 for r in placebo["records"] if r["excludes"])
    for key in ("by_info", "by_eval", "by_model", "by_draw"):
        assert sum(v["n"] for v in placebo[key].values()) == tot["n"], key
        assert sum(v["excl"] for v in placebo[key].values()) == tot["excl"], key
    assert "uninformed" not in placebo["by_model"] and abs(tot["nominal"] - inf.ALPHA * tot["n"]) < 1e-12
    frozen = pl.Config()
    basis = cfg.cross_fit_auc
    other = next(b for b in pl.AUC_BASES if b != basis)

    def meta(b):
        return {"run_id": "selfcheck", "mode": "selfcheck", "seed": cfg.seed,
                "config": replace(cfg, cross_fit_auc=b).dump(), "config_sha_short": cfg.sha256()[:12],
                "primary_auc": report.primary_auc_meta(b),
                "registry": {"tau_grid": list(frozen.tau_grid), "wf_folds": len(frozen.wf_shares) - 1,
                             "boot_block_sens": list(frozen.boot_block_sens)}}

    res = {"meta": meta(basis),
           "data": pl.describe_data(df, fit_end, cfg), **pl.filters_summary(filt),
           "specs": {"main": main, "tau_1": main, "tau_4": few, "wf": wf}, "placebo": placebo,
           "gauss_rate": {f"{t:g}": v for t, v in pl.gauss_event_rate(cfg.tau_grid, cfg.wn_sim_n, 1).items()},
           "_frames": {"adf_by_d": filt["adf"], "ar_order": filt["ar"]["table"],
                       "acf_pacf": pl.acf_pacf_table(filt, cfg.acf_lags),
                       "series_daily": pl.daily_frame(df, filt, cfg)}}
    res["tau_table"] = report.tau_table(res)
    res["scenario"] = mdl.scenario_flag(main, wf["pooled"], basis)
    assert {res["scenario"]["basis"], res["scenario"]["alt"]["basis"]} == set(pl.AUC_BASES)
    assert res["scenario"]["basis"] == basis
    t = wf["pooled"]["models"]["proposed"]["test"]
    ladder = dict(main["ladder"], wf={"auc": t["auc"], "lo": t["auc_lo"], "hi": t["auc_hi"],
                                      "auc_strat": t["auc_strat"], "strat_lo": t["auc_strat_lo"],
                                      "strat_hi": t["auc_strat_hi"], "n": wf["pooled"]["n"]})
    res["ladder"] = report.ladder_with_primary(ladder, basis)
    for key, r in res["ladder"].items():                # every rung names its primary value
        cross = key in report.CROSS_FIT_RUNGS
        want = r["auc_strat"] if cross and basis == "stratified" else r["auc"]
        assert r["primary"] == want and r["basis"] == (basis if cross else "single fit") and r["n"] > 0, key
        assert ("secondary" in r) == cross, key
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:   # system temp, not the synced folder
        report.write_results(td, res)
        report.write_tables(td, res)
        report.write_predictions(td, res)
        k = report.write_macros(td, res)
        back = json.loads((Path(td) / "results.json").read_text(encoding="utf-8"))
        assert back["specs"]["main"]["models"]["proposed"]["test"]["n"] == main["events"]["test"]["n"]
        assert back["meta"]["primary_auc"]["basis"] == basis and back["ladder"]["wf"]["basis"] == basis
        text = (Path(td) / "results_macros.tex").read_text(encoding="utf-8")
        assert all(line.startswith("\\newcommand{\\res") for line in text.splitlines()), \
            "every macro of the results file must start with res: config_macros.tex holds the cfg names"
        placebo_csv = pd.read_csv(Path(td) / "tables" / "placebo.csv")
        assert len(placebo_csv) == 24 and int(placebo_csv["excludes_half"].sum()) == tot["excl"] \
            and set(placebo_csv["seed"]) == set(placebo["seeds"]), "placebo.csv differs from the counts"
        assert back["placebo"]["total"]["excl"] == tot["excl"] and len(back["placebo"]["records"]) == 24
        floor_csv = pd.read_csv(Path(td) / "tables" / "spot_floor.csv")
        assert floor_csv["scope"].tolist()[-1] == "sample" and floor_csv["floor_rows"].iloc[-1] == \
            floor_csv["floor_rows"].iloc[:-1].sum(), "spot_floor.csv: the sample row is not the sum of the years"
    # The registry is the same in every mode: a statistic that does not apply and a threshold
    # or fold that was not run still have their name, with the value NA.
    names = {m["macro"]: m["formatted"] for m in report.build_macros(res)}
    bare = {m["macro"]: m["formatted"] for m in report.build_macros({"meta": res["meta"]})}
    small = set(bare)
    placebo_names = ["resPlacebo" + s for s in (
        "Draws", "N", "Excl", "ExclPct", "FundN", "FundExcl", "PriceN", "PriceExcl", "PropTestAucMean",
        "PropTestAucMin", "PropTestAucMax", "Nominal")]
    tuned_names = ["resCvFpDepth", "resCvFpLeaf", "resCvFpMaxFeat", "resCvSvmC", "resCvSvmGamma"]
    need = (["resMainPropTestDAucP", "resMainNoChgTestLogLoss", "resMainUnifValAuc", "resWfFoldFiveTestAuc",
             "resWfUnifTestAucStrat", "resLadPurgedPreStrat", "resBootSensFourZeroLo", "resCfgFdThresh",
             "resPrimaryAucBasis", "resDataFloorFirst", "resDataFloorLast", "resDataFloorRows"]
            + placebo_names + tuned_names
            + [f"resLad{tag}Primary{end}" for tag in ("PurgedPre", "PurgedPost", "Shuffled", "Wf")
               for end in ("", "Lo", "Hi")]
            + [f"resWf{tag}TestPrimaryAuc{end}" for tag in report.MODEL_TAG.values() for end in ("", "Lo", "Hi")]
            + [f"resTau{tag}PropTestAuc" for tag in report.TAU_TAG.values()])
    assert not [m for m in need if m not in names or m not in small], "the macro registry lost a name"
    assert names["resMainPropTestDAucP"] == report.NA and names["resWfFoldFiveTestAuc"] == report.NA
    assert names["resWfUnifTestAucStrat"] == "0.500" and names["resFdLags"] == str(len(filt["w"]) - 1)
    # Placebo macros: NA without the stage (not run, or failed), the counts of the block with it.
    assert all(bare[m] == report.NA for m in placebo_names), "a placebo macro has a value without its stage"
    assert sorted(m for m in names if m.startswith("resPlacebo")) == sorted(placebo_names)
    assert (names["resPlaceboDraws"], names["resPlaceboN"], names["resPlaceboExcl"]) == \
        ("1", "24", str(tot["excl"])), [names[m] for m in placebo_names]
    assert int(names["resPlaceboFundN"]) + int(names["resPlaceboPriceN"]) == 24 and \
        int(names["resPlaceboFundExcl"]) + int(names["resPlaceboPriceExcl"]) == tot["excl"]
    assert names["resPlaceboFundN"] == "9" and names["resPlaceboNominal"] == "1.2"
    assert names["resPlaceboPropTestAucMean"] == names["resPlaceboPropTestAucMin"] == \
        names["resPlaceboPropTestAucMax"] != report.NA, "one draw: mean, minimum and maximum coincide"
    # Selected values of the forest and of the support vector machine on fundamentals plus price
    # history: the miniature grids have one combination each.
    assert (names["resCvFpDepth"], names["resCvFpLeaf"], names["resCvSvmC"]) == ("2", "5", "1"), \
        [names[m] for m in tuned_names]
    assert names["resCvFpMaxFeat"] == "square root of the number of regressors"
    assert names["resCvSvmGamma"] == "one over the number of inputs times their variance"
    # Primary macros follow the switch and nothing else does. Under the other basis every name
    # without Primary or Secondary keeps its value (apart from the one that prints the switch
    # itself), and a Primary name moves from one existing version to the other.
    alt = {m["macro"]: m["formatted"] for m in report.build_macros(
        dict(res, meta=meta(other), ladder=report.ladder_with_primary(ladder, other)))}
    assert set(alt) == set(names), "the macro names depend on the basis"
    moved = sorted(m for m in names if names[m] != alt[m] and "Primary" not in m and "Secondary" not in m)
    assert moved == ["resCfgCrossFitAuc"], f"macros without Primary in their name changed with the basis: {moved}"
    strat, pooled = (names, alt) if basis == "stratified" else (alt, names)
    for stem in ("resLadPurgedPre", "resLadPurgedPost", "resLadShuffled", "resLadWf"):
        for end in ("", "Lo", "Hi"):
            assert strat[stem + "Primary" + end] == names[stem + "Strat" + end], stem + end
            assert pooled[stem + "Primary" + end] == names[stem + end], stem + end
    for tag in report.MODEL_TAG.values():
        for end in ("", "Lo", "Hi"):
            assert strat[f"resWf{tag}TestPrimaryAuc{end}"] == names[f"resWf{tag}TestAucStrat{end}"], tag
            assert pooled[f"resWf{tag}TestPrimaryAuc{end}"] == names[f"resWf{tag}TestAuc{end}"], tag
    assert strat["resWfUnifTestPrimaryAuc"] == "0.500" and strat["resPrimaryAucBasis"] == "within folds"
    assert pooled["resPrimaryAucBasis"] == "pooled across folds" == strat["resSecondaryAucBasis"]
    # No macro prints a token of the software: the tiny grid selects the square-root rule.
    assert names["resCvMaxFeat"] == "square root of the number of regressors", names["resCvMaxFeat"]
    assert not [m for m, v in names.items() if re.search(r"\b(sqrt|log2|scale|None|True|False|nan)\b", v)], \
        "a macro prints a token of the software"
    ctx["tiny"] = {"df": df, "cfg": cfg, "fit_end": fit_end, "fit": fit, "wf": wf, "res": res}
    return (f"{main['events']['train']['n']} training and {main['events']['test']['n']} test events, "
            f"{k} macros, primary basis {basis}, scenario {res['scenario']['value']}")


def _c_release(ctx):
    c = _demo_ctx(ctx)
    df = c["demo"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        dest = Path(td) / "release"
        code = sorted([f"code/{f}" for f in CODE_FILES] + ["requirements.txt"])
        rep = stage_release(dest, df=df, data="matrix_rows")
        assert rep["listing"] == sorted(code + ["data/public_series.csv"]), rep["listing"]
        head = (dest / "data" / "public_series.csv").read_text().splitlines()[0]
        assert head.split(",") == ["date"] + pl.FUNDAMENTALS, head
        # A later staging without data must not leave the earlier export in the folder.
        (dest / "README.md").write_text("written by someone else\n", encoding="utf-8")
        (dest / ".DS_Store").write_bytes(b"\0")
        again = stage_release(dest)
        assert again["listing"] == sorted(code + ["README.md"]) and again["data"] == "none", again["listing"]
        assert "data/public_series.csv" in again["removed"] and not (dest / "data").exists()
        # The private files (the sidecar of the calendar checks and the module that checks the
        # input price) are never staged and never tolerated, not even under demo_output, where
        # other files are exempt from the whitelist.
        for name in RELEASE_NEVER:
            assert name not in CODE_FILES and not [
                f for f in rep["listing"] + again["listing"] if f.endswith(name)], name
            for folder in ("code", "demo_output"):
                (dest / folder).mkdir(exist_ok=True)
                planted = dest / folder / name
                planted.write_text("{}\n", encoding="utf-8")
                try:
                    stage_release(dest)
                except pl.ContractError as exc:
                    assert "private" in str(exc), str(exc)
                else:
                    raise AssertionError(f"the private file {name} was accepted under {folder}")
                planted.unlink()
        (dest / "demo_output").rmdir()
        # The loader of the private module: an absent file gives None; a file that fails or lacks
        # part of the interface is an error, never a silent skip.
        lib = Path(td) / "lib"
        lib.mkdir()
        assert pl.load_private_price_check(lib / pl.PRIVATE_PRICE_CHECK_FILE) is None
        for body in ("raise RuntimeError('broken on purpose')\n", "CHECK_NAME = 'incomplete'\n"):
            (lib / pl.PRIVATE_PRICE_CHECK_FILE).write_text(body, encoding="utf-8")
            try:
                pl.load_private_price_check(lib / pl.PRIVATE_PRICE_CHECK_FILE)
            except pl.ContractError:
                pass
            else:
                raise AssertionError("a broken private module was accepted")
        # With the private module present, the released code is also checked against its word list.
        pc = ctx.get("private_price_check")
        if pc is not None:
            text = "\n".join((CODE_DIR / f).read_text(encoding="utf-8").lower() for f in CODE_FILES)
            hits = [w for w in pc.PUBLIC_FORBIDDEN if w in text]
            assert not hits, f"the released code contains words listed by the private check: {hits}"
        (dest / "notes.txt").write_text("not on the whitelist\n", encoding="utf-8")
        leak = df.copy()
        leak["ena_N"] = 2.0 * leak["preco_a1"] + 3.0   # a renamed copy of the proprietary price
        for what, kw in (("a file outside the whitelist was accepted", {"dest": dest}),
                         ("a renamed copy of the proprietary price was exported",
                          {"dest": Path(td) / "leak", "df": leak, "data": "matrix_rows"})):
            try:
                stage_release(**kw)
            except pl.ContractError:
                pass
            else:
                raise AssertionError(what)
        # Daily calendar: every calendar day of the span, the matrix row of day d holding the
        # values of day d - 1; one empty cell on a day that feeds no row stays empty.
        small = df.copy()
        small[pl.FUNDAMENTALS] = small[pl.FUNDAMENTALS].round(2)    # keeps the demo file small
        cal = pd.date_range(small.index[0] - pd.Timedelta(days=1), small.index[-1], freq="D", name="date")
        daily = pd.DataFrame(np.nan, index=cal, columns=pl.FUNDAMENTALS)
        daily.loc[small.index - pd.Timedelta(days=1)] = small[pl.FUNDAMENTALS].to_numpy()
        daily = daily.interpolate(limit_direction="both").round(2)
        daily.loc[small.index - pd.Timedelta(days=1)] = small[pl.FUNDAMENTALS].to_numpy()
        hole = cal.difference(small.index - pd.Timedelta(days=1))[0]
        daily.loc[hole, "intercambio_SE_S"] = np.nan
        cal_dest = Path(td) / "daily"
        rep_d = stage_release(cal_dest, df=small, data="daily_calendar", daily=daily)
        lines = (cal_dest / "data" / "public_series.csv").read_text().splitlines()
        assert lines[0].split(",") == ["date"] + pl.FUNDAMENTALS and len(lines) == len(cal) + 1, lines[0]
        assert rep_d["data"] == "daily_calendar" and lines[1 + cal.get_loc(hole)].endswith(","), "empty cell lost"
        off = daily.copy()
        off.iloc[cal.get_loc(small.index[5] - pd.Timedelta(days=1)), 0] += 1.0
        for what, kw in (("a daily file that disagrees with the matrix was exported", {"daily": off}),
                         ("the spot price was exported with the daily calendar",
                          {"daily": daily, "include_spot": True})):
            try:
                stage_release(Path(td) / "daily_bad", df=small, data="daily_calendar", **kw)
            except pl.ContractError:
                pass
            else:
                raise AssertionError(what)
    return (f"{len(rep['files'])} files by whitelist, stale export removed, stray file, private files "
            f"and price copy rejected; daily calendar of {len(cal)} days exported, a disagreeing file and "
            "the spot price refused")


def _c_private(ctx):
    """The self-check of the private check of the input price. It lives in that module
    (selfcheck) and runs only where the module is present (checks_for)."""
    return ctx["private_price_check"].selfcheck(_demo_ctx(ctx))


def _c_contract(ctx):
    """The strict path of the data contract (soft checks included), its hard failures, and the
    check of the continuous against the raw price: isolated rows warn, a shifted year stops a
    strict run and names the two ways to continue."""
    c = _demo_ctx(ctx)
    df, cfg = c["demo"], c["demo_cfg"]
    n = len(df)
    rep = pl.validate_matrix(df, strict=True, expected_rows=n)
    assert rep["rows"] == n and isinstance(rep["warnings"], list)
    assert rep["ratio_check"]["n_over_tol"] == 0, "the demo series is a rescaled copy inside every year"
    # The two soft checks on the calendar read a private sidecar file. Without it they are
    # skipped; with it a wrong date, a missing row and a wrong count each give one warning.
    assert rep["private_checks"] == "absent", rep["private_checks"]
    day = "%Y-%m-%d"
    rows_by_year = {int(k): int(v) for k, v in pd.Series(1, index=df.index).groupby(df.index.year).sum().items()}
    good = {"expected_dates": {0: df.index[0].strftime(day), n - 1: df.index[-1].strftime(day)},
            "expected_rows_by_year": rows_by_year}
    same = pl.validate_matrix(df, True, n, private=good)
    assert same["private_checks"] == "applied" and same["warnings"] == rep["warnings"], same["warnings"]
    wrong = {"expected_dates": {0: "1999-01-04", n + 5: df.index[-1].strftime(day)},
             "expected_rows_by_year": {**rows_by_year, 1999: 3}}
    extra = [w for w in pl.validate_matrix(df, True, n, private=wrong)["warnings"] if w not in rep["warnings"]]
    assert len(extra) == 3 and "row 0 is dated" in extra[0] and "missing" in extra[1] \
        and "rows per year" in extra[2], extra
    loose = pl.validate_matrix(df, False, n, private=wrong)
    assert loose["private_checks"] == "not strict" and not [w for w in loose["warnings"] if "expected" in w]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        side = Path(td) / pl.PRIVATE_CHECKS_FILE
        assert pl.load_private_checks(side) is None, "an absent sidecar file must give None"
        side.write_text(json.dumps({"expected_dates": {"0": "2020-01-02"}, "expected_rows_by_year": {"2020": 7}}),
                        encoding="utf-8")
        assert pl.load_private_checks(side) == {"expected_dates": {0: "2020-01-02"},
                                                "expected_rows_by_year": {2020: 7}}
        side.write_text("{not json", encoding="utf-8")
        try:
            pl.load_private_checks(side)
        except pl.ContractError:
            pass
        else:
            raise AssertionError("a sidecar file that cannot be read was accepted")
    # Where the real sidecar exists (the author's machine), none of its content may be in the
    # code: no reference date as text, and a demo calendar that is not the private one.
    real = pl.load_private_checks()
    if real is not None:
        code = "\n".join((CODE_DIR / f).read_text(encoding="utf-8") for f in CODE_FILES)
        leaked = sorted(d for d in set(real["expected_dates"].values()) if d in code)
        assert not leaked, f"reference dates of the private sidecar file are typed in the code: {leaked}"
        same_year = [y for y, k in real["expected_rows_by_year"].items() if DEMO_ROWS_BY_YEAR.get(y) == k]
        assert not same_year, f"the demo calendar repeats the private rows per year in {same_year}"
    assert sum(DEMO_ROWS_BY_YEAR.values()) == pl.Config().expected_rows, "the demo calendar has another size"

    def rejected(bad, strict=False, rows=1358, **kw):
        try:
            pl.validate_matrix(bad, strict, rows, **kw)
        except pl.ContractError:
            return True
        return False

    nan_cell, dup, mixed = df.copy(), df.copy(), df.copy()
    nan_cell.iloc[10, 3] = np.nan
    dup.index = df.index[:5].append(df.index[4:-1])                   # one date twice
    mixed["spread_etf"] = mixed["spread_etf"] + 1.0
    cases = {"missing column": df.drop(columns="ena_N"), "empty cell": nan_cell, "duplicate date": dup,
             "spread mismatch": mixed, "decreasing dates": df.iloc[::-1]}
    missed = [k for k, bad in cases.items() if not rejected(bad)]
    assert not missed, f"violations not rejected: {missed}"
    assert rejected(df, strict=True, rows=n + 1), "row count not enforced in strict mode"

    def with_etf(rows, factor):                                       # not proportional on some rows
        bad = df.copy()
        bad.iloc[rows, bad.columns.get_loc("preco_a1_etf")] *= factor
        bad["spread_etf"] = bad["preco_a1_etf"] - bad["preco_m0_etf"]
        return bad

    year = df.index.year.to_numpy()
    y21, y22 = np.flatnonzero(year == 2021), np.flatnonzero(year == 2022)
    shifted = with_etf(np.arange(y21[len(y21) // 2], n), 1.05)        # a level shift inside 2021
    try:
        pl.validate_matrix(shifted, True, n)
    except pl.ContractError as exc:
        assert exc.report["years_over_share"] == [2021] and "--continuous-from-raw" in str(exc), str(exc)
    else:
        raise AssertionError("a shift of the continuous series inside a year passed a strict run")
    for kw in ({"strict": False}, {"strict": True, "ratio_fatal": False}):    # the two ways to continue
        soft = pl.validate_matrix(shifted, expected_rows=n, **kw)
        assert any("not proportional" in w for w in soft["warnings"]), kw
    iso = with_etf(y22[[5, 60, 150]], 1.01)                           # three isolated rows
    soft = pl.validate_matrix(iso, True, n)
    rc = soft["ratio_check"]
    assert rc["n_over_limit"] == 3 and not rc["years_over_share"], rc
    assert any("2022: 3 of" in w for w in soft["warnings"]), soft["warnings"]
    assert next(y for y in rc["by_year"] if y["year"] == 2022)["first_dates"] == \
        [d.strftime("%Y-%m-%d") for d in df.index[y22[[5, 60, 150]]]]
    # Roll rows follow the calendar, not the prices; the modelled series can be rebuilt from
    # the raw price, which ignores a continuous column that is not proportional to it.
    roll = pl.roll_rows(df.index)
    assert roll.sum() == len(set(year.tolist())) - 1 and (year[roll] != year[np.flatnonzero(roll) - 1]).all()
    assert pl.describe_data(iso, c["fit_end"], cfg)["n_rolls"] == int(roll.sum())
    stored_cfg, raw_cfg = replace(cfg, continuous_from_raw=False), replace(cfg, continuous_from_raw=True)
    assert np.array_equal(pl.model_price(df, stored_cfg), df["preco_a1_etf"].to_numpy())
    for frame in (df, shifted):
        assert np.allclose(pl.model_price(frame, raw_cfg), df["preco_a1_etf"].to_numpy(), rtol=1e-12, atol=0.0)
    assert raw_cfg.sha256() != stored_cfg.sha256(), "the choice of the modelled series must be in the config hash"
    rebuilt = pl.fit_filters(shifted, c["fit_end"], replace(raw_cfg, d_fixed=1.0, ar_order=0))   # a fast fit
    assert rebuilt["series"].startswith("preco_a1 chained"), rebuilt["series"]
    assert np.allclose(rebuilt["x"], c["snap"][0]["x"], rtol=0.0, atol=1e-12), \
        "the filters did not use the series rebuilt from the raw price"
    return (f"strict pass with {len(rep['warnings'])} soft warnings, {len(cases) + 1} violations rejected; "
            "private calendar checks skipped without the sidecar and applied with it; ratio: isolated "
            "rows warn, a shifted year stops a strict run")


def _c_hand(ctx):
    """Values worked out by hand for the inference helpers, the rules without fitting, the
    scenario rule and the macro formatter."""
    def mc(n01, n10):                                   # n01: only the reference is right
        y = np.ones(n01 + n10 + 5, dtype=int)
        ref, other = y.copy(), y.copy()
        other[:n01] = 0
        ref[n01:n01 + n10] = 0
        return inf.mcnemar(y, ref, other)

    stat, p, nd = mc(3, 9)                              # exact: 2 (1 + 12 + 66 + 220) / 4096
    assert (stat, nd) == (3.0, 12) and abs(p - 598 / 4096) < 1e-12, (stat, p, nd)
    stat, p, nd = mc(30, 20)
    assert nd == 50 and abs(stat - 1.62) < 1e-12 and abs(p - 0.2031) < 5e-4, (stat, p, nd)
    assert mc(25, 25) == (0.0, 1.0, 50), "an even split must give a statistic of 0 and p = 1"
    assert inf.nogueira_stability(np.array([[1, 0, 1, 0]] * 3)) == 1.0
    ev = pd.DataFrame({"t0": [0, 2, 4, 5, 9], "t1": [3, 4, 6, 9, 10], "y": [1, 0, 1, 0, 1]})
    assert mdl.no_change_rule(ev).tolist() == [0.5, 0.5, 0.0, 0.0, 0.0], mdl.no_change_rule(ev)
    wts = pl.sample_weights(pd.DataFrame({"t0": [0, 3, 7, 12], "u": [1.0, 0.5, 0.75, 1.0]}),
                            pd.bdate_range("2024-01-01", periods=20), 0.5)
    assert abs(wts.mean() - 1.0) < 1e-12 and abs(wts[0] / wts[3] - 0.5) < 1e-12, wts
    # Pooled against stratified AUC. Two strata with 30 and 10 positives of 40; a score that is
    # constant inside each stratum has no ranking skill, yet its pooled AUC is 0.25.
    assert inf.auc([0, 1, 0, 1], [0.1, 0.2, 0.8, 0.9]) == 0.75
    assert inf.auc([0, 1, 0, 1], [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    g = np.repeat([0, 1], 40)
    y = np.r_[np.ones(30), np.zeros(10), np.ones(10), np.zeros(30)].astype(int)
    level = np.where(g == 0, 0.3, 0.7)
    s = np.random.default_rng(5).normal(size=80)
    assert inf.auc(y, level) == 0.25 and inf.auc(y, level, g) == 0.5
    bc = inf.boot_compare(y, {"proposed": s, "same": s, "const": np.full(80, 0.4), "level": level},
                          np.arange(80), 80, 10, 50, 1, strata=g)["models"]
    assert (bc["const"]["auc_lo"], bc["const"]["auc_hi"]) == (0.5, 0.5), bc["const"]
    assert (bc["same"]["d_auc_lo"], bc["same"]["d_auc_hi"], bc["same"]["d_auc_p"]) == (0.0, 0.0, 1.0), bc["same"]
    assert (bc["level"]["auc_strat_lo"], bc["level"]["auc_strat_hi"]) == (0.5, 0.5), bc["level"]
    assert bc["level"]["auc_lo"] < bc["level"]["auc_hi"], "the pooled AUC of that score does vary"
    assert bc["same"]["d_auc_strat_lo"] == bc["same"]["d_auc_strat_hi"] == 0.0

    # The within-fold AUC weighs a fold by its number of pairs. Fold 0: 2 positives and 1
    # negative, AUC 1/2; fold 1: 1 positive and 3 negatives, AUC 1. (2 * 1/2 + 3 * 1) / 5 = 0.8;
    # the pooled AUC of the same scores is 8/12.
    yw = np.array([1, 1, 0, 1, 0, 0, 0])
    sw = np.array([0.9, 0.1, 0.5, 0.4, 0.3, 0.2, 0.05])
    gw = np.array([0, 0, 0, 1, 1, 1, 1])
    assert abs(inf.auc(yw, sw, gw) - 0.8) < 1e-12 and abs(inf.auc(yw, sw) - 8 / 12) < 1e-12

    def area(xy):
        return float(np.sum(np.diff(xy[0]) * (xy[1][1:] + xy[1][:-1]) / 2.0))

    # The ROC curve averaged over folds has the within-fold AUC as its area; the curve of the
    # pooled scores has the pooled AUC. Scores are rounded, so there are ties and vertical steps.
    assert abs(area(report._roc_within(yw.astype(float), sw, gw)) - 0.8) < 1e-12
    sr = np.round(s, 1)
    assert abs(area(report._roc_within(y.astype(float), sr, g)) - inf.auc(y, sr, g)) < 1e-12
    assert abs(area(report._roc(y.astype(float), sr)) - inf.auc(y, sr)) < 1e-12
    assert report._roc_within(np.ones(4), np.arange(4.0), np.zeros(4)) is None     # one class only

    def spec(prop, logit_f=None, d_lo=-0.1, strat=None):
        """A result block whose intervals are the same on both bases, unless strat gives another
        within-fold interval for the proposed model."""
        def both(lo, hi):
            return {"auc_lo": lo, "auc_hi": hi, "auc_strat_lo": lo, "auc_strat_hi": hi}

        models = {m: {"test": both(0.4, 0.6)} for m in mdl.SCENARIO_BENCH}
        models["proposed"] = {"test": both(*prop)}
        if logit_f:
            models["logit_F"]["test"].update(both(*logit_f))
        if strat:
            models["proposed"]["test"].update(auc_strat_lo=strat[0], auc_strat_hi=strat[1])
        models["logit_P"]["test"]["d_auc_lo"] = d_lo
        return {"models": models}

    null, up = (0.45, 0.55), (0.52, 0.60)
    cases = {"N": (spec(null), spec(null)), "PF": (spec(up, d_lo=0.01), spec(up)), "PH": (spec(up), spec(up)),
             "E": (spec(null, logit_f=up), spec(null, logit_f=up)), "M": (spec(null), spec(up))}
    for basis in pl.AUC_BASES:                          # the five outcomes under both bases
        got = {want: mdl.scenario_flag(*pair, basis)["value"] for want, pair in cases.items()}
        assert got == {k: k for k in cases}, (basis, got)
    flag = mdl.scenario_flag(spec(null), spec(null, strat=up), "stratified")
    assert (flag["value"], flag["basis"]) == ("M", "stratified"), flag
    assert (flag["alt"]["value"], flag["alt"]["basis"]) == ("N", "pooled"), flag["alt"]
    try:                                                # the basis has no default
        mdl.scenario_flag(spec(null), spec(null))
    except TypeError:
        pass
    else:
        raise AssertionError("the scenario rule accepted a call that names no basis")
    assert pl.Config().cross_fit_auc == "stratified", "the frozen primary basis is the within-fold AUC"
    lad = report.ladder_with_primary({"oob": {"auc": 0.6, "lo": 0.5, "hi": 0.7},
                                      "wf": {"auc": 0.4, "lo": 0.3, "hi": 0.5, "auc_strat": 0.5,
                                             "strat_lo": 0.45, "strat_hi": 0.55}}, "stratified")
    assert (lad["wf"]["primary"], lad["wf"]["primary_lo"], lad["wf"]["primary_hi"], lad["wf"]["secondary"],
            lad["wf"]["basis"]) == (0.5, 0.45, 0.55, 0.4, "stratified"), lad["wf"]
    assert (lad["oob"]["primary"], lad["oob"]["basis"]) == (0.6, "single fit") and "secondary" not in lad["oob"]
    assert report._fmt(-0.0004, "f3")[0] == "0.000" and report._fmt(-0.0123, "f3")[0] == r"\ensuremath{-}0.012"
    assert report._fmt(0.0004, "p")[0] == r"\ensuremath{<}0.001" and report._fmt(6.5, "f1")[0] == "6.5"
    assert report._fmt(None, "f3")[0] == report.NA and report._fmt(float("nan"), "p")[0] == report.NA
    # Plain words instead of the tokens of the software, and the month form of a date.
    assert report._fmt("sqrt", "maxfeat")[0] == "square root of the number of regressors"
    assert report._fmt(0.33, "maxfeat")[0] == "one third of the regressors"
    assert report._fmt(0.5, "maxfeat")[0] == "a share of 0.5 of the regressors"
    assert report._fmt("auto", "maxfeat")[0] == report.NA, "an unknown token must not be printed"
    assert report._fmt("scale", "gamma")[0] == "one over the number of inputs times their variance"
    assert report._fmt(0.01, "gamma")[0] == "0.01" and report._fmt("auto", "gamma")[0] == report.NA
    assert [report._fmt(v, "num")[0] for v in (0.1, 1.0, 10.0, 0.001)] == ["0.1", "1", "10", "0.001"]
    assert report._fmt("scale", "num")[0] == report.NA and report._fmt(None, "num")[0] == report.NA
    assert report._fmt("2022-06-13", "month")[0] == "June 2022" and report._fmt("2022-06-13", "date")[0] == \
        "13 June 2022"
    # The spot price at its yearly minimum. Year one: minimum 5 on three of four rows; year two:
    # minimum 3 on three of four rows; the longest run crosses the turn of the year (five rows).
    days = pd.DatetimeIndex(["2020-12-28", "2020-12-29", "2020-12-30", "2020-12-31", "2021-01-04",
                             "2021-01-05", "2021-01-06", "2021-01-07"])
    fl = pl.spot_floor(pd.DataFrame({"preco_m0": [7.0, 5.0, 5.0, 5.0, 3.0, 3.0, 9.0, 3.0 * (1 + 1e-12)]},
                                    index=days))
    assert [(r["year"], r["spot_min"], r["floor_rows"], r["floor_share"]) for r in fl["by_year"]] == \
        [(2020, 5.0, 3, 0.75), (2021, 3.0, 3, 0.75)], fl["by_year"]
    assert (fl["run_rows"], fl["run_start_row"], fl["run_end_row"], fl["rows"], fl["run_days"]) == (5, 1, 5, 6, 8)
    assert (fl["run_first"], fl["run_last"]) == (days[1], days[5]) and fl["share"] == 0.75
    return ("McNemar, stability, no-change rule, weights, pooled and within-fold AUC with its ROC curve, "
            "scenario rule under both bases, primary rungs, formatter, plain words, spot floor")


def _c_layer(ctx):
    """Future-perturbation invariance of the model layer. Scores, hard predictions, ensemble
    members and out-of-fold columns of every model for the events up to a cut inside the test
    segment, and everything about the first walk-forward block, must not change when all later
    rows are replaced by noise. A scaler, base rate, bagging fraction or fold count that saw
    test events, or a refit that reused filters of another boundary, would fail here."""
    t = ctx["tiny"]
    df, cfg, fit_end, fit, wf = t["df"], t["cfg"], t["fit_end"], t["fit"], t["wf"]
    n = len(df)
    rng = np.random.default_rng(8)

    def same(a, b, cols, what):
        assert a.index.equals(b.index), f"{what}: the events changed"
        for c in cols:
            x, z = a[c].to_numpy(dtype=float), b[c].to_numpy(dtype=float)
            if c.endswith(("logit_F", "logit_P", "svm_FP")):          # iterative solvers
                ok = np.allclose(x, z, rtol=0.0, atol=1e-12, equal_nan=True)
            else:                                                     # forests and rules: bit for bit
                ok = np.array_equal(x, z, equal_nan=True)
            assert ok, f"{what}: column {c} changed"

    cut = fit_end + (n - fit_end) // 2
    other = mdl.fit_spec(_perturb(df, cut, rng), fit_end, 1.0, cfg)
    a, b = fit["ev"], other["ev"]
    cols = [c for c in a.columns if c.startswith(("s_", "h_", "oof_", "p_oof_", "oob_", "fold"))]
    assert len(cols) > 3 * len(mdl.MODELS) and (a["t0"] > cut).any()
    same(a[a["t0"] <= cut], b[b["t0"] <= cut], cols, f"cut {cut}")
    assert fit["cv"] == other["cv"] and fit["selection"]["n_selected"] == other["selection"]["n_selected"]
    last = wf["bounds"][1] - 1                          # last row of the first walk-forward block
    wf2 = mdl.walk_forward(_perturb(df, last, rng), cfg)
    a, b = wf["_ev"], wf2["_ev"]
    cols = [c for c in a.columns if c.startswith(("s_", "h_"))]
    same(a[a["wf_fold"] == 1], b[b["wf_fold"] == 1], cols, "walk-forward block 1")
    for fa, fb in zip(wf["folds"], wf2["folds"]):       # both training sets end at or before the cut
        for key in ("d", "p", "K", "best", "n_train", "n_selected", "auc_train", "auc_val_pre", "auc_val_post"):
            assert fa[key] == fb[key] or (fa[key] != fa[key] and fb[key] != fb[key]), \
                f"walk-forward fold {fa['fold']}: {key} changed"
    return (f"scores of {len(mdl.MODELS)} models unchanged through row {cut} and in walk-forward block 1 "
            f"(rows {wf['bounds'][0]} to {last})")


def _c_status(ctx):
    """Housekeeping that a reader of STATUS.json relies on: a complete run survives in
    _previous, a failed one goes to _failed, a launch that fails before its first stage is
    recorded, a live run blocks a second start and a figure rebuild updates its run."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        out = Path(td) / "demo"
        status = out / "STATUS.json"

        def fake(state, run_id, stage=""):              # the outputs and the status of a finished run
            out.mkdir(parents=True, exist_ok=True)
            (out / "results.json").write_text(json.dumps({"meta": {"run_id": run_id}}), encoding="utf-8")
            stages = [{"name": "main", "state": "failed" if stage == "main" else "ok"},
                      {"name": "figures", "state": "ok" if state == "ok" else "failed"}]
            _write_json_plain(status, {"run_id": run_id, "state": state, "error": {"stage": stage}, "stages": stages})

        fake("ok", "A")
        assert rotate_previous(out) == "_previous" and not status.exists()
        fake("failed", "B", "main")                     # a later run stops half-way
        assert rotate_previous(out) == "_failed"
        assert _read_json(out / "_previous" / "STATUS.json")["run_id"] == "A", "the last complete run was lost"
        assert _read_json(out / "_failed" / "results.json")["meta"]["run_id"] == "B"
        fake("failed", "C", "main")                     # a launch that never starts: no earlier ok run
        path = startup_failed(RuntimeError("no module"), ["--demo", "--quick"], root=td)
        st = _read_json(path)
        assert path == status and st["state"] == "failed" and st["error"]["stage"] == "startup", st
        fake("ok", "D")                                 # the same after a complete run: its state stays
        st = _read_json(startup_failed(RuntimeError("no module"), ["--demo"], root=td))
        assert st["state"] == "ok" and st["run_id"] == "D" and st["last_launch"]["state"] == "failed", st
        assert next(iter(st)) == "last_launch" and rotate_previous(out) == "_previous"
        assert mode_folder(["--only", "figures", "--quick"]) == ("quick", "STATUS_figures.json")
        assert mode_folder(["--only=release"]) == ("release", "STATUS.json") and mode_folder([])[0] == "full"
        mine = {"state": "running", "host": platform.node(), "pid": os.getppid(), "updated": _now()}
        assert not live_run(None) and not live_run(dict(mine, state="ok")) and not live_run(dict(mine, host="x"))
        assert not live_run(dict(mine, updated="2000-01-01T00:00:00")), "a stale status must not block a start"
        if os.name == "posix":
            assert live_run(mine) and not live_run(dict(mine, pid=os.getpid()))
            _write_json_plain(status, dict(mine, run_id="E"))
            assert startup_failed(RuntimeError("x"), ["--demo"], root=td) is None, "a live status was overwritten"
        fake("failed", "F", "figures")                  # a rebuild repairs a run that failed in the figures
        entry = {"name": "figures", "state": "ok", "seconds": 1.0, "note": "9 figures"}
        sync_figures_status(out, entry, None)
        st = _read_json(status)
        assert st["state"] == "ok" and st["error"]["stage"] == "" and st["stages"][-1]["note"] == "9 figures", st
        sync_figures_status(out, dict(entry, state="failed"), {"stage": "figures", "message": "boom"})
        st = _read_json(status)
        assert st["state"] == "failed" and st["error"]["message"] == "boom", st
        fake("failed", "G", "main")                     # but not one that failed elsewhere
        sync_figures_status(out, entry, None)
        st = _read_json(status)
        assert st["state"] == "failed" and st["error"]["stage"] == "main", st
    return "rotation by state, startup failure recorded, live run detected, figure rebuild synchronised"


def _c_figures(ctx):
    """The guards of the figure stage are not vacuous: a label longer than its panel is
    reported and a two-line label is not; a series rasterised together with the axes
    background leaves no soft mask (transparency) in the PDF."""
    import matplotlib.pyplot as plt
    report.set_style()
    # Figure files are named by slug and the code holds no figure number.
    slugs = [report.fig_slug(key) for key in report.FIGURES]
    assert slugs == ["fig_prices", "fig_continuous", "fig_fundamentals", "fig_acf", "fig_residuals", "fig_events",
                     "fig_roc", "fig_selection", "fig_auc"], slugs
    assert all(fn.__name__ == report.fig_slug(key) for key, fn in report.FIGURES.items())
    assert set(report.FIG_SIZE_MM) == set(report.FIGURES) and not hasattr(report, "FIG_NUMBERS")
    x = np.linspace(0.0, 1.0, 50)

    def panel(label, with_background):
        fig, ax = plt.subplots(figsize=(60 / 25.4, 30 / 25.4))
        ax.patch.set_edgecolor("white")
        if with_background:
            ax.plot(x, np.sin(9 * x), color=report.INK, lw=0.9, zorder=report._private(ax, True))
        else:
            ax.plot(x, np.sin(9 * x), color=report.INK, lw=0.9, rasterized=True)      # the line on its own
        ax.set_ylabel(label)
        return fig

    def soft_mask(fig, path):
        fig.savefig(path, dpi=600)
        plt.close(fig)
        return b"/SMask" in Path(path).read_bytes()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        long_label = panel("A+1 forward price (BRL/MWh), a label that is longer than the panel", True)
        cut = report._off_canvas(long_label)
        assert cut and "A+1 forward price" in cut[0], f"a label longer than its panel was not reported: {cut}"
        plt.close(long_label)
        good = panel("A+1 forward price\n(BRL/MWh)", True)
        cut = report._off_canvas(good)
        assert not cut, f"a two-line label that fits was reported: {cut}"
        assert not soft_mask(good, Path(td) / "with_background.pdf"), \
            "a series rasterised with the axes background left a soft mask in the PDF"
        alone = soft_mask(panel("y", False), Path(td) / "alone.pdf")
    return (f"{len(slugs)} figure slugs and no figure number, cut label reported, two-line label accepted, "
            "no soft mask with the axes background "
            f"(a line rasterised on its own: {'soft mask' if alone else 'none'})")


def _c_tables(ctx):
    """The table bodies written for the manuscript. Every file of the miniature run has one
    number of cells in all its rows and no cell with an underscore, a percent sign, an
    ampersand or a character outside ASCII; no cell prints a token of the software; and the
    lint that the pipeline applies refuses each of these defects."""
    res = ctx["tiny"]["res"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        written = report.write_tables_tex(td, res)
        folder = Path(td) / "tables_tex"
        assert sorted(p.stem for p in folder.glob("*.tex")) == sorted(written), "files and lint report differ"
        assert set(written) == set(report.TEX_TABLES), sorted(set(report.TEX_TABLES) ^ set(written))
        for name, (_, cols) in report.TEX_TABLES.items():
            want = len(report.TEX_TABLES["benchmarks_holdout"][1]) if name.endswith("appendix") else len(cols)
            assert written[name][1] == want, f"{name}: {written[name][1]} cells per row, {want} columns described"
        text = {p.stem: p.read_text(encoding="ascii") for p in folder.glob("*.tex")}
        assert "square root of the number of regressors" in text["cv_grid"]
        assert "n/a" in text["sensitivity"] and "[" in text["ladder"] and "selected" in text["adf_by_d"]
        assert text["benchmarks_holdout"].startswith(report.MODEL_LABEL["proposed"] + " & ")
        assert report.MODEL_LABEL["svm_FP"] not in text["benchmarks_holdout"] and \
            text["benchmarks_holdout_appendix"].startswith(report.MODEL_LABEL["svm_FP"] + " & ")
        token = [n for n, t in text.items() if re.search(r"\b(sqrt|log2|scale|None|True|False|nan|NaN)\b", t)]
        assert not token, f"table bodies print a token of the software: {token}"
        index = (folder / "INDEX.md").read_text(encoding="ascii")
        assert all(f"## {n}.tex" in index for n in report.TEX_TABLES) and "Primary basis" in index
        defects = {"number of cells": "a & b \\\\\na & b & c \\\\\n", "underscore": "a_b & 1 \\\\\n",
                   "percent sign": "5\\% & 1 \\\\\n", "ampersand": "a \\& b & 1 \\\\\n",
                   "character outside ASCII": "caf\u00e9 & 1 \\\\\n", "row end": "a & b\n"}
        for i, (what, body) in enumerate(defects.items()):
            sub = Path(td) / f"defect{i}"
            sub.mkdir()
            (sub / "t.tex").write_bytes(body.encode("utf-8"))
            try:
                report.lint_tables_tex(sub)
            except ValueError:
                pass
            else:
                raise AssertionError(f"the lint accepted a table body with a wrong {what}")
    return (f"{len(written)} table bodies with {sum(r for r, _ in written.values())} rows, one number of "
            f"cells per row, plain cells; {len(defects)} defects refused by the lint")


def _c_config(ctx):
    """config_macros.tex belongs to the code and depends on the default full-mode configuration
    alone: every name is defined once, the names used by the manuscript are present, and the
    file written in this run (whatever its mode) is the text of the default configuration."""
    import inspect
    default = pl.Config()
    full = report.config_macros_text()
    names = report.lint_config_macros(full)
    assert len(names) == len(set(names)) and not [n for n in report.CFG_REQUIRED if n not in names]
    assert all(re.fullmatch(r"cfg[A-Z][A-Za-z]*", n) for n in names), names
    values = dict(re.findall(r"\\providecommand\{\\(cfg[A-Za-z]+)\}\{(.*)\}", full))
    assert values["cfgFolds"] == str(default.n_splits)
    assert values["cfgTrees"] == str(default.rf_trees) != str(default.quick().rf_trees)
    assert values["cfgWfFolds"] == str(len(default.wf_shares) - 1)
    assert values["cfgTauGrid"] == report.plain_list(default.tau_grid)
    assert values["cfgBootB"] == report.plain_number(default.boot_B) and values["cfgConf"] == "95"
    assert values["cfgNFeat"] == str(len(pl.FUNDAMENTALS) * (default.n_lags + 1))
    assert report.plain_number(5000) == "5{,}000" and report.plain_number(0.001) == "0.001"
    assert report.plain_number(1.0) == "1" and report.plain_number(200_000) == "200{,}000"
    assert report.plain_list((2, 3, 5, 8)) == "2, 3, 5 and 8" and report.plain_list((5, 20)) == "5 and 20"
    assert report.plain_list([0.33]) == "0.33" and report.plain_list((0.5, 1.0, 1.5)) == "0.5, 1 and 1.5"
    # The builder does follow a configuration, so the comparison below means something; the
    # writer, however, takes none: a run cannot hand it its quick or demo parameters.
    assert report.config_macros_text(default.quick()) != full
    assert list(inspect.signature(report.write_config_macros).parameters) == ["out_dir"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        n = report.write_config_macros(td)
        written = (Path(td) / "config_macros.tex").read_text(encoding="ascii")
        assert written == full and n == len(names), "the file written by a run differs from the default text"
        assert hashlib.sha256(written.encode("ascii")).hexdigest() == report.config_macros_sha256()
    last = full.splitlines()[-1]
    without_tau = "\n".join(x for x in full.splitlines() if "cfgTau}" not in x)
    for what, bad in (("a name defined twice", full + last + "\n"),
                      ("a missing name of the manuscript", without_tau),
                      ("a name outside cfg", full + "\\providecommand{\\resOther}{1}\n"),
                      ("a newcommand", full.replace("\\providecommand{\\cfgTau}", "\\newcommand{\\cfgTau}")),
                      ("a raw underscore", full + "\\providecommand{\\cfgOther}{a_b}\n")):
        try:
            report.lint_config_macros(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"the lint of the config macros accepted {what}")
    return (f"{len(names)} names defined once, the {len(report.CFG_REQUIRED)} names of the manuscript present, "
            "file equal to the text of the default configuration in this mode")


def _c_placebo(ctx):
    """Bookkeeping of the placebo stage on an input built by hand, and the properties of the
    synthetic matrix: the calendar and the fundamentals are kept, only the price columns change,
    the seeds are those of no other stage and no global random state is touched."""
    def block(rows, both=False):
        """A result block: model -> (auc, lo, hi), the same on both bases when both is set."""
        out = {}
        for m, (a, lo, hi) in rows.items():
            t = {"n": 50, "auc": a, "auc_lo": lo, "auc_hi": hi}
            if both:
                t.update(auc_strat=a, auc_strat_lo=lo, auc_strat_hi=hi)
            out[m] = {"test": t}
        return {"models": out}

    null = (0.5, 0.45, 0.55)
    every = {m: null for m in mdl.MODELS}
    nan = float("nan")
    # Draw 1, hold-out: the AR rule lies above 0.5; the base-rate row has an interval that
    # excludes 0.5 and must not be counted. Walk-forward: on the pooled basis the price logit
    # lies below 0.5 and the proposed model has a lower end of exactly 0.5 (it contains 0.5); on
    # the within-fold basis the fundamentals logit lies above 0.5 and the forest has an upper
    # end of exactly 0.5 (it contains 0.5).
    main1 = block({**every, "ar_rule": (0.61, 0.51, 0.72), "uninformed": (0.6, 0.55, 0.65)})
    pool1 = block({**every, "logit_P": (0.40, 0.30, 0.49), "proposed": (0.55, 0.5, 0.6)}, both=True)
    t = pool1["models"]["logit_F"]["test"]
    t.update(auc_strat=0.58, auc_strat_lo=0.501, auc_strat_hi=0.66)
    t = pool1["models"]["rf_F"]["test"]
    t.update(auc_strat=0.45, auc_strat_lo=0.4, auc_strat_hi=0.5)
    pool1["models"]["logit_P"]["test"].update(auc_strat=0.5, auc_strat_lo=0.45, auc_strat_hi=0.55)
    # Draw 2: the proposed model lies below 0.5 on the hold-out, the support vector machine has
    # no interval there, and there is no walk-forward pool at all.
    main2 = block({**every, "proposed": (0.42, 0.35, 0.49), "svm_FP": (0.5, nan, nan)})
    records = mdl.placebo_records(main1, pool1, 1) + mdl.placebo_records(main2, {"models": {}}, 2)
    s = mdl.placebo_summary(records, 2)

    def nk(c):
        return c["n"], c["excl"]

    assert len(records) == 48 and not [r for r in records if r["model"] == "uninformed"]
    assert (s["draws"], nk(s["total"]), s["total"]["above"], s["total"]["below"]) == (2, (31, 4), 2, 2), s["total"]
    assert abs(s["total"]["excl_share"] - 4 / 31) < 1e-12 and abs(s["total"]["nominal"] - 1.55) < 1e-12
    assert nk(s["by_info"]["fund"]) == (12, 2) and nk(s["by_info"]["price"]) == (19, 2), s["by_info"]
    assert [nk(s["by_eval"][e]) for e in ("holdout", "wf_within", "wf_pooled")] == [(15, 2), (8, 1), (8, 1)]
    assert nk(s["by_draw"]["1"]) == (24, 3) and nk(s["by_draw"]["2"]) == (7, 1), s["by_draw"]
    assert [nk(s["by_model"][m]) for m in ("proposed", "ar_rule", "logit_P", "logit_F", "rf_F", "svm_FP")] == \
        [(4, 1), (4, 1), (4, 1), (4, 1), (4, 0), (3, 0)], s["by_model"]
    a = s["prop_holdout_auc"]
    assert a["values"] == [0.5, 0.42] and abs(a["mean"] - 0.46) < 1e-12 and (a["min"], a["max"]) == (0.42, 0.5)
    sides = {(r["draw"], r["model"], r["evaluation"]): r["side"] for r in records if r["excludes"]}
    assert sides == {(1, "ar_rule", "holdout"): "above", (1, "logit_P", "wf_pooled"): "below",
                     (1, "logit_F", "wf_within"): "above", (2, "proposed", "holdout"): "below"}, sides
    res = {"meta": {"run_id": "selfcheck"}, "placebo": s}
    names = {m["macro"]: m["formatted"] for m in report.build_macros(res)}
    got = [names["resPlacebo" + k] for k in ("Draws", "N", "Excl", "ExclPct", "FundN", "FundExcl", "PriceN",
                                             "PriceExcl", "PropTestAucMean", "PropTestAucMin",
                                             "PropTestAucMax", "Nominal")]
    assert got == ["2", "31", "4", "12.9", "12", "2", "19", "2", "0.460", "0.420", "0.500", "1.6"], got
    body = report.tex_tables(res)["placebo"]
    assert len(body) == len(mdl.PLACEBO_MODELS) + 1 == 9 and all(len(row) == 4 for row in body)
    assert body[0] == ["Proposed", "Fundamentals", "4", "1"] and body[-1] == ["All", "All", "31", "4"], body
    assert not report.tex_tables({"meta": {}})["placebo"], "no placebo block, no table body"
    assert [mdl.placebo_group(m) for m in mdl.PLACEBO_MODELS] == \
        ["fund", "price", "fund", "price", "price", "fund", "price", "price"]

    # The synthetic matrix of a draw.
    c = _demo_ctx(ctx)
    df, cfg = c["demo"], c["demo_cfg"]
    kept = df.copy()
    seeds = placebo_seeds(replace(cfg, placebo_draws=3))
    assert seeds == [cfg.seed + PLACEBO_SEED_OFFSET + r for r in (1, 2, 3)] and min(seeds) > cfg.seed + 2000
    assert placebo_seeds(pl.Config()) != placebo_seeds(pl.Config().quick()) and \
        len(placebo_seeds(pl.Config())) == pl.Config().placebo_draws == 4 and pl.Config().quick().placebo_draws == 1
    state = np.random.get_state()[1].copy()
    pm = placebo_matrix(df, seeds[0])
    assert np.array_equal(np.random.get_state()[1], state), "the global random state was used"
    assert df.equals(kept), "the matrix of the run was modified"
    assert pm.index.equals(df.index) and list(pm.columns) == pl.COLUMNS
    assert pm[pl.FUNDAMENTALS].equals(df[pl.FUNDAMENTALS]), "the fundamentals of the run must be kept"
    assert not [col for col in pl.PRICE_COLS if np.allclose(pm[col].to_numpy(), df[col].to_numpy())]
    assert pm.equals(placebo_matrix(df, seeds[0])) and not pm.equals(placebo_matrix(df, seeds[1]))
    assert not np.allclose(pm["preco_a1"].to_numpy(), placebo_matrix(df, cfg.seed)["preco_a1"].to_numpy())
    rep = pl.validate_matrix(pm, strict=False)
    assert rep["ratio_check"]["n_over_tol"] == 0, "the synthetic series is a rescaled copy inside every year"
    return ("31 intervals and 4 exclusions counted by hand over 2 draws, ends equal to 0.5 contain it, "
            "base-rate row left out, macros and table body; synthetic matrix keeps calendar and "
            f"fundamentals, seeds {seeds[0]} onwards")


CHECKS = [("fd_weights", _c_weights), ("frac_diff_timing", _c_timing), ("cusum", _c_cusum),
          ("triple_barrier", _c_barrier), ("uniqueness", _c_uniq), ("purged_kfold", _c_folds),
          ("auc", _c_auc), ("date_keyed_join", _c_join), ("future_perturbation", _c_future),
          ("api_smoke", _c_api), ("gaussian_event_rate", _c_rate), ("tiny_end_to_end", _c_tiny),
          ("release_staging", _c_release), ("data_contract", _c_contract),
          ("hand_values", _c_hand),
          ("model_layer_invariance", _c_layer), ("status_files", _c_status), ("figure_guards", _c_figures),
          ("table_bodies", _c_tables), ("config_macros", _c_config), ("placebo_bookkeeping", _c_placebo)]


def checks_for(private) -> list:
    """CHECKS, with the self-check of the private check of the input price after data_contract
    when that module is present (pipeline.load_private_price_check)."""
    if private is None:
        return list(CHECKS)
    at = [name for name, _ in CHECKS].index("data_contract") + 1
    return CHECKS[:at] + [(private.CHECK_NAME, _c_private)] + CHECKS[at:]


class _SelfCheckTag(logging.Filter):
    """Marks every log record that is emitted while a self-check runs. The checks work on
    synthetic inputs and reach degenerate branches on purpose (too few events, an empty pool),
    so a WARNING raised inside them says nothing about the data of the run: it is written at
    level INFO behind a prefix that names the check, and it is counted apart from the warnings
    of the run. A record at ERROR keeps its level. The placebo stage uses the same filter with
    kind 'placebo': its draws are synthetic as well."""

    def __init__(self, kind="self-check"):
        super().__init__()
        self.kind, self.tag, self.warnings = kind, None, 0

    def filter(self, record):
        if self.tag is not None:
            text = record.getMessage()
            if record.levelno == logging.WARNING:
                self.warnings += 1
                record.levelno, record.levelname = logging.INFO, "INFO"
                text = "synthetic input, not a data warning: " + text
            record.msg, record.args = f"[{self.kind} {self.tag}] {text}", None
        return True


def self_check(cfg, run: Run) -> list[dict]:
    """Run every check, record all results, then fail if any did not pass.

    Whatever a check logs is tagged (see _SelfCheckTag). The warning counters are restored
    afterwards, so STATUS.json counts under 'warnings' only what the run itself raised; the
    warnings met inside the checks are reported under 'selfcheck_warnings'."""
    ctx = {"cfg": cfg, "private_price_check": pl.load_private_price_check()}
    results = []
    tagger = _SelfCheckTag()
    loggers = (LOG, logging.getLogger("py.warnings"))
    before = (Counter(run.warn), Counter(run._seen), Counter(mdl.WARN_COUNTS), Counter(mdl._WARN_SEEN))
    for lg in loggers:
        lg.addFilter(tagger)
    try:
        for i, (name, fn) in enumerate(checks_for(ctx["private_price_check"]), 1):
            t0 = time.time()
            seen = tagger.warnings
            tagger.tag = f"{i:02d} {name}"
            try:
                detail, ok, trace = fn(ctx) or "", True, ""
            except Exception as exc:
                detail, ok, trace = f"{type(exc).__name__}: {exc}", False, traceback.format_exc()
            finally:
                tagger.tag = None                       # the summary lines below are not tagged
            if not ok:
                LOG.error("self-check %02d %s FAILED\n%s", i, name, trace)
            results.append({"n": i, "name": name, "ok": ok, "seconds": round(time.time() - t0, 3),
                            "detail": detail, "warnings": tagger.warnings - seen})
            LOG.info("self-check %02d %-22s %s %6.2f s  %s", i, name, "ok  " if ok else "FAIL",
                     time.time() - t0, detail)
    finally:
        for lg in loggers:
            lg.removeFilter(tagger)
        inside = (run.warn + mdl.WARN_COUNTS) - (before[0] + before[2])
        for counter, old in zip((run.warn, run._seen, mdl.WARN_COUNTS, mdl._WARN_SEEN), before):
            counter.clear()
            counter.update(old)
    run.status["selfcheck"] = results
    run.status["selfcheck_warnings"] = {"logged": tagger.warnings, "by_category": dict(inside)}
    bad = [r for r in results if not r["ok"]]
    if bad:
        raise AssertionError("self-checks failed: " + "; ".join(f"{r['name']} ({r['detail']})" for r in bad))
    return results


# --------------------------------------------------------------------------- release staging

def export_guard(df: pd.DataFrame, cols: list) -> None:
    """No exported column may be, or closely track, a proprietary price column."""
    for c in cols:
        if c in pl.PROPRIETARY:
            raise pl.ContractError(f"{c} is proprietary and cannot be exported")
        for p in pl.PROPRIETARY:
            r = abs(float(np.corrcoef(df[c].to_numpy(), df[p].to_numpy())[0, 1]))
            if r > 0.999:
                raise pl.ContractError(f"export refused: {c} has absolute correlation {r:.6f} with {p}")


RELEASE_OTHERS = ("README.md", "LICENSE", "CITATION.cff", "data/DATA_DICTIONARY.md")   # written elsewhere
RELEASE_EXPORT = "data/public_series.csv"
# Never released, wherever they lie: the sidecar with trading-calendar metadata of the proprietary
# series and the module that checks the input price. They are not in CODE_FILES, so staging does
# not copy them; this list also refuses a copy that someone placed in the folder, even under
# demo_output.
RELEASE_NEVER = (pl.PRIVATE_CHECKS_FILE, pl.PRIVATE_PRICE_CHECK_FILE)


def _release_files(dest: Path) -> list[str]:
    return sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())


def release_problems(dest: Path, allowed) -> list[str]:
    """The whitelist is enforced on the folder, not on what one call copied: every file must
    be staged by this call, be one of RELEASE_OTHERS or lie under demo_output. A file named in
    RELEASE_NEVER is refused wherever it lies."""
    bad = []
    for rel in _release_files(dest):
        p = dest / rel
        demo = rel.startswith("demo_output/")
        if p.name in RELEASE_NEVER:
            bad.append(f"{rel}: private file, never released")
        if rel not in allowed and not demo:
            bad.append(f"{rel}: not on the release whitelist")
        if p.suffix.lower() in (".xlsx", ".ipynb", ".eps", ".pdf", ".png") and not demo:
            bad.append(f"{rel}: file type not allowed in the release")
        if p.stat().st_size > 1_000_000:
            bad.append(f"{rel}: larger than 1 MB")
        elif HOME_MARK.encode() in p.read_bytes():
            bad.append(f"{rel}: contains a personal path")
    return bad


def daily_export(df: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """The 16 fundamentals on the full daily calendar, after two checks: at every matrix row the
    matrix holds the values of the previous calendar day of the daily file (the matrix build),
    and no exported column tracks a proprietary price at the matrix rows (export_guard). The
    calendar of the export says nothing about the days with a forward price."""
    prev = df.index - pd.Timedelta(days=1)
    missing = prev.difference(daily.index)
    if len(missing):
        raise pl.ContractError(f"daily fundamentals: {len(missing)} matrix rows have no previous day in the file")
    at = daily.loc[prev, pl.FUNDAMENTALS].to_numpy(dtype=float)
    if not np.allclose(at, df[pl.FUNDAMENTALS].to_numpy(dtype=float), rtol=1e-9, atol=1e-9, equal_nan=False):
        raise pl.ContractError("daily fundamentals differ from the fundamentals of the matrix at its rows")
    export_guard(df, pl.FUNDAMENTALS)
    return daily[pl.FUNDAMENTALS]


def stage_release(dest, df=None, data=None, include_spot=False, input_path=None, daily=None,
                  fundamentals_path=None) -> dict:
    """Copy the code by whitelist and write requirements.txt. No data is exported unless
    data == 'matrix_rows': the date and the 16 fundamentals at the matrix rows (plus preco_m0
    when include_spot is set), after the correlation guard; or data == 'daily_calendar': the 16
    fundamentals on the full daily calendar of the system operator (daily_export), which does
    not reveal the trading calendar of the forward price. Without either option an export left
    by an earlier call is removed, so the folder never holds data that this call did not ask
    for. README and LICENSE are written elsewhere."""
    if data not in (None, "matrix_rows", "daily_calendar"):
        raise pl.ContractError(f"unknown --release-data option {data!r}")
    if data == "daily_calendar" and include_spot:
        raise pl.ContractError("--release-include-spot applies to matrix_rows only")
    dest = Path(dest)
    (dest / "code").mkdir(parents=True, exist_ok=True)
    removed = []
    for junk in [p for p in dest.rglob("*") if p.name in (".DS_Store", "__pycache__")]:
        if junk.is_dir():
            shutil.rmtree(junk)
        elif junk.exists():
            junk.unlink()
        removed.append(junk.relative_to(dest).as_posix())
    target = dest / RELEASE_EXPORT
    if data is None and target.exists():
        target.unlink()
        removed.append(RELEASE_EXPORT)
        if not any(target.parent.iterdir()):
            target.parent.rmdir()
    staged = []
    for name in CODE_FILES:
        shutil.copyfile(CODE_DIR / name, dest / "code" / name)
        staged.append(f"code/{name}")
    reqs = "".join(f"{k}=={v}\n" for k, v in PINS.items() if k != "python")
    (dest / "requirements.txt").write_text(f"# Python {PINS['python']}\n{reqs}", encoding="utf-8")
    staged.append("requirements.txt")
    if data is not None:
        if df is None:
            df = pl.load_matrix(input_path)
            pl.validate_matrix(df, strict=False)
        if data == "matrix_rows":
            cols = pl.FUNDAMENTALS + (["preco_m0"] if include_spot else [])
            export_guard(df, cols)
            out = df[cols].copy()
        else:
            cols = list(pl.FUNDAMENTALS)
            out = daily_export(df, daily if daily is not None else pl.load_daily_fundamentals(fundamentals_path))
        out.index.name = "date"
        target.parent.mkdir(exist_ok=True)
        out.to_csv(target, date_format="%Y-%m-%d")
        head = target.read_text(encoding="utf-8").splitlines()[0].split(",")
        if head != ["date"] + cols:
            raise pl.ContractError(f"exported header {head} differs from the whitelist")
        staged.append(RELEASE_EXPORT)
    problems = release_problems(dest, set(staged) | set(RELEASE_OTHERS))
    if problems:
        raise pl.ContractError("release staging checks failed: " + "; ".join(problems))
    return {"folder": dest.name, "files": staged, "data": data or "none", "include_spot": bool(include_spot),
            "removed": removed, "listing": _release_files(dest)}


# --------------------------------------------------------------------------- pipeline stages

def placebo_stage(run: Run, df, cfg) -> tuple[dict, list, dict]:
    """Run the placebo exercise inside a pipeline run. Every log record of a draw is written
    behind the prefix '[placebo draw r of R]', and a warning raised on a synthetic path is
    written at INFO and counted apart: the warning counters of the run are restored afterwards,
    so STATUS.json counts under 'warnings' only what the data of the run raised. Returns the
    block for results.json, the seconds per draw and the warnings met on the synthetic paths."""
    tagger = _SelfCheckTag("placebo")
    loggers = (LOG, logging.getLogger("py.warnings"))
    counters = (run.warn, run._seen, mdl.WARN_COUNTS, mdl._WARN_SEEN)
    before = tuple(Counter(c) for c in counters)

    def on_draw(r, total):
        tagger.tag = f"draw {r} of {total}"

    for lg in loggers:
        lg.addFilter(tagger)
    try:
        placebo, seconds = placebo_run(df, cfg, on_draw)
    finally:
        tagger.tag = None
        for lg in loggers:
            lg.removeFilter(tagger)
        inside = (run.warn + mdl.WARN_COUNTS) - (before[0] + before[2])
        for counter, old in zip(counters, before):
            counter.clear()
            counter.update(old)
    return placebo, seconds, {"logged": tagger.warnings, "by_category": dict(inside)}


def run_pipeline(run: Run, args, cfg, stages) -> None:
    res, out = run.res, run.out
    with run.stage("load") as st:
        strict = not (args.demo or args.lenient)
        # A strict run also applies the private check of the input price (pipeline.
        # load_private_price_check), which is not part of the public release. Without it the run
        # stops here, before any data is read; demo and lenient runs do not apply it.
        price_check = pl.load_private_price_check()
        if strict and price_check is None:
            raise pl.ContractError(
                "a strict run applies a private check of the input price that is not part of the public "
                f"release ({pl.PRIVATE_PRICE_CHECK_FILE} was not found next to the code). For another "
                "matrix, run with --lenient; for synthetic data, with --demo")
        synthetic = None
        if args.demo:                                   # exercise the real loading path
            path = out / "demo_matrix.xlsx"
            synthetic = demo_data(cfg.seed)
            synthetic.to_excel(path, engine="openpyxl")  # pinned; pandas would prefer xlsxwriter
        else:
            path = Path(args.input) if args.input else DEFAULT_INPUT
        df = pl.load_matrix(path)
        if synthetic is not None:                       # the file must give back what was written
            same = (df.index.equals(synthetic.index) and list(df.columns) == list(synthetic.columns)
                    and np.allclose(df.to_numpy(), synthetic.to_numpy(), rtol=1e-12, atol=0.0))
            if not same:
                raise pl.ContractError("the demo matrix read back from the .xlsx file differs from the "
                                       "frame that was written")
        # The soft checks of the reference dates and of the rows per year read a private sidecar
        # file (calendar metadata of the proprietary series). It is loaded if present; without
        # it, as in a public release, the two checks are skipped and the log says so.
        private = pl.load_private_checks() if strict else None
        # With the series rebuilt from the quoted price, preco_a1_etf is not modelled, so its ratio
        # to the quoted price cannot stop the run (it is still reported).
        checked = pl.validate_matrix(df, strict, cfg.expected_rows,
                                     ratio_fatal=strict and not cfg.continuous_from_raw, private=private)
        if not strict:
            LOG.info("private calendar checks: not applicable, they belong to a strict run on the matrix "
                     "of the paper (this is a demo or lenient run)")
        elif private is None:
            LOG.info("private calendar checks: SKIPPED, %s was not found next to the code; the soft checks "
                     "of the reference dates and of the rows per year did not run", pl.PRIVATE_CHECKS_FILE)
        else:
            LOG.info("private calendar checks: applied from %s (%d reference dates, rows per year of %d "
                     "years)", pl.PRIVATE_CHECKS_FILE, len(private["expected_dates"]),
                     len(private["expected_rows_by_year"]))
        for msg in checked["warnings"]:
            run.contract_warning(msg)
        # A strict run checks the quoted price of every row with the private module and rebuilds
        # the continuous series from the checked price.
        kinds, audit, extra = None, None, {}
        rolls_stored = pl.stored_roll_returns(df)
        if strict:
            df, audit, kinds, extra = price_check.apply(df, LOG)
            df = pl.rebuild_continuous(df)
            for r in rolls_stored:
                if abs(r["log_return"]) > 1e-9:
                    LOG.info("stored continuous series: log return %.4f at the roll row of %s (rebuilt as zero)",
                             r["log_return"], r["date"])
        else:
            LOG.info("private check of the input price: not applicable (demo or lenient run)")
        n = len(df)
        fit_end = cfg.row(n, cfg.train_share)
        groups = price_check.row_groups(df.index, cfg, kinds) if price_check is not None else None
        res["data"] = pl.describe_data(df, fit_end, cfg, groups)
        res["data"]["ratio_check"] = checked["ratio_check"]
        res["data"]["price_audit"] = audit
        res["data"]["stored_roll_returns"] = rolls_stored
        res["meta"].update(extra)
        res["meta"].update(input_file=path.name, input_sha256=report.sha256_file(path), strict=strict,
                           private_checks=checked["private_checks"],
                           stages=["main"] + [s for s in HEAVY[1:] if s in stages])
        run.status["private_checks"] = checked["private_checks"]
        g = res["data"]["gaps"]
        LOG.info("calendar gaps between rows: median %.0f, mean %.2f, max %d days; %.1f percent over 3 days",
                 g["median"], g["mean"], g["max"], 100 * g["share_over_3"])
        fl = res["data"]["floor"]
        LOG.info("spot price at its yearly minimum (proxy of the regulatory floor): %.1f percent of the rows; "
                 "longest run %d rows, %s to %s", 100 * fl["share"], fl["run_rows"],
                 fl["run_first"].date(), fl["run_last"].date())
        st["note"] = (f"{n} rows, {df.index[0].date()} to {df.index[-1].date()}, training rows 0 to "
                      f"{fit_end - 1}, coverage of weekdays {res['data']['coverage']:.3f}")
        run.save()

    with run.stage("filters") as st:
        filt = pl.fit_filters(df, fit_end, cfg)
        res.update(pl.filters_summary(filt))
        res["fd"]["thresh"] = cfg.fd_thresh
        res["_frames"] = {"adf_by_d": filt["adf"], "ar_order": filt["ar"]["table"],
                          "acf_pacf": pl.acf_pacf_table(filt, cfg.acf_lags),
                          "series_daily": pl.daily_frame(df, filt, cfg),
                          "fundamentals_daily": df[pl.FUNDAMENTALS].rename_axis("date")}
        if filt["d_none_passed"]:
            run.contract_warning("no d on the grid rejected a unit root; d set to the largest grid value")
        p, lags = filt["ar"]["p"], filt["ar"]["diag"]["lb_lags"]
        if cfg.ar_order is None and p >= cfg.ar_pmax:
            run.contract_warning(f"the BIC selected the largest AR order on the grid, p = {p}")
        if lags != [10, 20]:
            run.contract_warning(f"with AR({p}) the Ljung-Box tests use lags {lags[0]} and {lags[1]} "
                                 "instead of 10 and 20 (macros resArLbTenLag and resArLbTwentyLag)")
        run.headline(d=filt["d"], p=p)
        st["note"] = (f"series {filt['series']}, d = {filt['d']:.2f} with {len(filt['w'])} weights "
                      f"(sum {filt['w'].sum():.3f}), AR({p}), events from row {filt['ev_start']}")
        run.save()

    cache = {}
    with run.stage("main") as st:
        fit = mdl.fit_spec(df, fit_end, cfg.tau_main, cfg, filt, strict=True)
        cache[(int(fit_end), float(cfg.tau_main))] = fit
        main = mdl.eval_spec(fit, n, cfg, strict=True)
        res["specs"]["main"] = main
        res["resid"]["sign_agreement"] = main["events"]["sign_agreement"]
        prop = main["models"]["proposed"]
        # The validation AUC combines the scores of K fits: both versions go to the headline,
        # and the note names the primary one first.
        strat = cfg.cross_fit_auc == "stratified"
        val = prop["val_pre"]
        first, second = (val["auc_strat"], val["auc"]) if strat else (val["auc"], val["auc_strat"])
        run.headline(n_train_events=main["events"]["train"]["n"], n_test_events=main["events"]["test"]["n"],
                     auc_train=prop["train"]["auc"], auc_test=prop["test"]["auc"],
                     auc_val_pre=prop["val_pre"]["auc"], auc_val_post=prop["val_post"]["auc"],
                     auc_val_pre_strat=prop["val_pre"]["auc_strat"],
                     auc_val_post_strat=prop["val_post"]["auc_strat"],
                     primary_auc_basis=cfg.cross_fit_auc,
                     event_rate_train=main["events"]["train"]["rate"])
        rate = main["events"]["train"]["rate"]
        if cfg.tau_main == 1.0 and not 0.30 <= rate <= 0.55:
            run.contract_warning(f"training event rate at tau = 1 is {rate:.3f}, outside 0.30 to 0.55")
        st["note"] = (f"{main['events']['train']['n']} training and {main['events']['test']['n']} test "
                      f"events, K = {main['cv']['K']}, AUC train {prop['train']['auc']:.3f}, "
                      f"validation {_f3(first)} {report.BASIS_WORDS[cfg.cross_fit_auc]} (primary) and "
                      f"{_f3(second)} {report.BASIS_WORDS['pooled' if strat else 'stratified']}, "
                      f"test {prop['test']['auc']:.3f}")
        run.save()

    if "tau" in stages:
        with run.stage("tau_grid") as st:
            res["gauss_rate"] = {f"{t:g}": v for t, v in
                                 pl.gauss_event_rate(cfg.tau_grid, cfg.wn_sim_n, cfg.seed + 2000).items()}
            for tau in cfg.tau_grid:
                if float(tau) == float(cfg.tau_main):
                    res["specs"][f"tau_{tau:g}"] = main
                    continue
                spec = mdl.eval_spec(mdl.fit_spec(df, fit_end, tau, cfg, filt), n, cfg)
                res["specs"][f"tau_{tau:g}"] = spec
                LOG.info("tau %g: %d training and %d test events, status %s", tau,
                         spec["events"]["train"]["n"], spec["events"]["test"]["n"], spec["status"])
            res["tau_table"] = report.tau_table(res)
            rates = [r["rate_train"] for r in res["tau_table"]]
            if any(b >= a for a, b in zip(rates[:-1], rates[1:])):
                run.contract_warning(f"training event rate is not decreasing in tau: {rates}")
            st["note"] = "events per row by tau: " + ", ".join(f"{r:.3f}" for r in rates)
            run.save()

    if "wf" in stages:
        with run.stage("walk_forward") as st:
            wf = mdl.walk_forward(df, cfg, cache)
            res["specs"]["wf"] = wf
            t = wf["pooled"].get("models", {}).get("proposed", {}).get("test", {})
            run.headline(auc_wf=t.get("auc"), auc_wf_strat=t.get("auc_strat"), n_wf_events=wf["pooled"].get("n"))
            versions = {"stratified": (f"within folds {_f3(t.get('auc_strat'))} [{_f3(t.get('auc_strat_lo'))}, "
                                       f"{_f3(t.get('auc_strat_hi'))}]"),
                        "pooled": (f"pooled across folds {_f3(t.get('auc'))} [{_f3(t.get('auc_lo'))}, "
                                   f"{_f3(t.get('auc_hi'))}]")}
            other = next(b for b in pl.AUC_BASES if b != cfg.cross_fit_auc)
            st["note"] = (f"{len(wf['folds'])} folds, {wf['pooled'].get('n')} pooled events, AUC "
                          f"{versions[cfg.cross_fit_auc]} (primary), {versions[other]}")
            run.save()

    if "sens" in stages:
        with run.stage("sensitivity") as st:
            variants = [("sens_d1", replace(cfg, d_fixed=1.0), None)] + [
                (f"sens_h{int(h)}", replace(cfg, horizon=int(h)), filt) for h in cfg.sens_horizons]
            unknown = [key for key, _, _ in variants if key not in report.SENS_TAG]
            if unknown:                                 # a horizon without names in the macro registry
                raise ValueError(f"sensitivity specifications {unknown} have no entry in report.SENS_TAG")
            notes = []
            for key, cfg_s, filt_s in variants:         # one change each; filters do not depend on h
                spec = mdl.eval_spec(mdl.fit_spec(df, fit_end, cfg.tau_main, cfg_s, filt_s), n, cfg_s)
                res["specs"][key] = spec
                notes.append(f"{key} {_f3(spec.get('models', {}).get('proposed', {}).get('test', {}).get('auc'))}")
                LOG.info("sensitivity %s: status %s", notes[-1], spec["status"])
            st["note"] = "test AUC: " + ", ".join(notes)
            run.save()

    if "placebo" in stages:
        # Not fatal: when it fails, the tables, macros and figures of the real results are still
        # written, the placebo macros print NA and the run ends in state failed at this stage.
        with run.stage("placebo", fatal=False) as st:
            placebo, seconds, noise = placebo_stage(run, df, cfg)
            run.status["placebo_warnings"] = noise
            tot, info, a = placebo["total"], placebo["by_info"], placebo["prop_holdout_auc"]
            st["seconds_by_draw"] = seconds
            st["note"] = (f"synthetic price paths: {placebo['draws']} (seeds {placebo['seeds'][0]} to "
                          f"{placebo['seeds'][-1]}), {tot['n']} intervals of 95 percent, {tot['excl']} exclude "
                          f"0.5 ({tot['above']} above, {tot['below']} below; {tot['nominal']:.1f} expected at "
                          f"the nominal level); fundamentals only {info['fund']['excl']} of {info['fund']['n']}, "
                          f"price history involved {info['price']['excl']} of {info['price']['n']}; hold-out "
                          f"AUC of the proposed model: mean {_f3(a['mean'])}, {_f3(a['min'])} to {_f3(a['max'])}; "
                          f"seconds per path: {', '.join(f'{s:.0f}' for s in seconds)}")
            run.headline(placebo_draws=placebo["draws"], placebo_intervals=tot["n"],
                         placebo_exclude_half=tot["excl"])
            res["placebo"] = placebo                    # last: a failed stage leaves no block behind
            run.save()

    with run.stage("tables_macros") as st:
        wf = res["specs"].get("wf")
        basis = cfg.cross_fit_auc                       # the primary basis of this run
        sc = res["scenario"] = mdl.scenario_flag(main, wf["pooled"] if wf else None, basis)
        ladder = {k: dict(v) for k, v in main["ladder"].items()}
        pool = (wf or {}).get("pooled", {})
        t = pool.get("models", {}).get("proposed", {}).get("test")
        if t:
            ladder["wf"] = {"auc": t.get("auc"), "lo": t.get("auc_lo"), "hi": t.get("auc_hi"),
                            "auc_strat": t.get("auc_strat"), "strat_lo": t.get("auc_strat_lo"),
                            "strat_hi": t.get("auc_strat_hi"), "n": pool.get("n")}
        res["ladder"] = report.ladder_with_primary(ladder, basis)
        run.headline(scenario=sc["value"], scenario_basis=sc["basis"], scenario_alt=sc["alt"]["value"])
        res["meta"].update(finished=_now(), config_macros_sha256=report.config_macros_sha256())
        run.save()
        n_cfg = report.write_config_macros(out)         # design constants: default configuration only
        report.write_tables(out, res)
        report.write_predictions(out, res)
        n_res = report.write_macros(out, res)
        n_tex = len(report.write_tables_tex(out, res))  # last: its lint stops the stage, the macros exist
        st["note"] = (f"{n_res} result macros, {n_cfg} design constants, {n_tex} table bodies; primary AUC "
                      f"basis {basis}; scenario {sc['value']} on that basis ({sc['alt']['value']} on the "
                      f"{sc['alt']['basis']} one)")

    with run.stage("figures") as st:
        man = report.make_figures(out, cfg.fig_w_mm, cfg.rasterize_price_lines)
        report.write_manifest(out, run.run_id)
        run.warn["FigureWarning"] += len(man["warnings"])
        st["note"] = f"{len(man['figures'])} figures, font {man['font']}, {len(man['warnings'])} warnings"


def parse_args(argv):
    ap = argparse.ArgumentParser(description="Leakage-controlled evaluation of a financial "
                                 "machine-learning pipeline on electricity forward prices.",
                                 allow_abbrev=False)    # the output folder is read from the exact flags
    ap.add_argument("--quick", action="store_true", help="same code paths with small parameters")
    ap.add_argument("--demo", action="store_true", help="synthetic data with the same schema")
    ap.add_argument("--selfcheck", action="store_true", help="run only the self-checks and exit")
    ap.add_argument("--only", choices=("all", "figures", "release"), default="all")
    ap.add_argument("--stages", default=",".join(HEAVY),
                    help="comma list from main,tau,wf,sens,placebo (main always runs)")
    ap.add_argument("--n-jobs", type=int, default=0, help="worker processes (0: automatic)")
    ap.add_argument("--input", default=None, help="feature matrix (.xlsx) with the 21-column schema")
    ap.add_argument("--lenient", action="store_true",
                    help="skip the checks that are specific to the paper's matrix (row count, dates, the "
                         "private check of the input price); a continuous series that departs from the "
                         "quoted price gives a warning, not a stop")
    ap.add_argument("--continuous-from-raw", action="store_true",
                    help="model preco_a1 chained over the annual rolls instead of the stored preco_a1_etf "
                         "(already the default of the specification; kept for old command lines)")
    ap.add_argument("--release-data", choices=("matrix_rows", "daily_calendar"), default=None,
                    help="with --only release: also export the public fundamentals, at the matrix rows or "
                         "on the full daily calendar of the system operator")
    ap.add_argument("--fundamentals", default=None,
                    help="with --release-data daily_calendar: the daily fundamentals file "
                         "(default ../data/processed/fundamental_data.xlsx from the project root)")
    ap.add_argument("--release-include-spot", action="store_true",
                    help="with --release-data: also export preco_m0")
    args = ap.parse_args(argv)
    args.stage_list = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in args.stage_list if s not in HEAVY]
    if unknown:
        ap.error(f"unknown stages {unknown}; choose from {list(HEAVY)}")
    return args


def start(argv):
    """Parse the command line and open the run. Everything here happens before the first
    stage, so a failure is recorded by startup_failed (see main)."""
    args = parse_args(argv)
    mode, status_name = mode_folder(argv)
    if mode != ("selfcheck" if args.selfcheck else "release" if args.only == "release"
                else "demo" if args.demo else "quick" if args.quick else "full"):
        raise RuntimeError(f"the output folder {mode!r} does not match the parsed command line {argv}")
    cfg = pl.Config().quick() if args.quick else pl.Config()
    cfg = replace(cfg, n_jobs=args.n_jobs if args.n_jobs > 0 else max(1, min(8, (os.cpu_count() or 2) - 2)),
                  continuous_from_raw=bool(cfg.continuous_from_raw or args.continuous_from_raw))
    figures = args.only == "figures" and not args.selfcheck
    run = Run(RESULTS / mode, mode, argv, status_name, "figures.log" if figures else "run.log",
              rotate=args.only == "all" and not args.selfcheck)
    return args, cfg, run


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args, cfg, run = start(argv)
    except Busy as exc:
        print(f"NOT STARTED: {exc}", flush=True)
        return 3
    except SystemExit as exc:               # the argument parser: --help (code 0) or a rejected flag
        if exc.code not in (0, None):
            where = startup_failed(RuntimeError("the command line was rejected by the argument parser: "
                                                + " ".join(argv)), argv)
            print(f"FAILED at startup: see {where}", flush=True)
        raise
    except Exception as exc:
        where = startup_failed(exc, argv)
        print(f"FAILED at startup: {type(exc).__name__}: {exc}. See {where}", flush=True)
        return 1
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None), getattr(signal, "SIGALRM", None)):
        if sig is not None:                 # SIGHUP: the terminal window was closed
            signal.signal(sig, _on_signal)
    with run.stage("env"):
        env_stage(run, cfg)
    if args.selfcheck:
        with run.stage("selfcheck") as st:
            st["note"] = f"{len(self_check(cfg, run))} checks passed"
    elif args.only == "release":
        with run.stage("release") as st:
            rep = stage_release(BASE / "release", data=args.release_data,
                                include_spot=args.release_include_spot,
                                input_path=Path(args.input) if args.input else DEFAULT_INPUT,
                                fundamentals_path=Path(args.fundamentals) if args.fundamentals
                                else DEFAULT_FUNDAMENTALS)
            run.status["release"] = rep
            st["note"] = (f"{len(rep['files'])} files staged, data: {rep['data']}, removed: "
                          f"{', '.join(rep['removed']) or 'nothing'}, folder holds {len(rep['listing'])} files")
    elif args.only == "figures":
        try:
            with run.stage("figures") as st:
                man = report.make_figures(run.out, cfg.fig_w_mm, cfg.rasterize_price_lines)
                report.write_manifest(run.out, man["run_id"])
                run.warn["FigureWarning"] += len(man["warnings"])
                st["note"] = f"{len(man['figures'])} figures, font {man['font']}, {len(man['warnings'])} warnings"
        finally:                            # the status of the run follows its figures
            failed = run.status["state"] == "failed"
            sync_figures_status(run.out, run.status["stages"][-1], run.status["error"] if failed else None)
    else:
        with run.stage("selfcheck") as st:
            st["note"] = f"{len(self_check(cfg, run))} checks passed"
        run_pipeline(run, args, cfg, args.stage_list)
    return run.finish()


if __name__ == "__main__":
    sys.exit(main())
