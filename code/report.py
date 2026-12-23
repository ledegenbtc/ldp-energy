"""Outputs: results.json, CSV tables, per-event predictions, LaTeX macros, table bodies and
figures.

Numbers reach the manuscript through three kinds of generated file only: results_macros.tex
(results, names starting with res), config_macros.tex (design constants of the frozen
specification, names starting with cfg) and the table bodies in tables_tex. Figures are
rebuilt from persisted files alone (make_figures reads results.json and the CSV files).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import pipeline as pl
from inference import CONF_LEVEL, block_length

LOG = logging.getLogger("pipeline")
NA = r"\textbf{NA}"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
MODEL_TAG = {"proposed": "Prop", "uninformed": "Unif", "no_change": "NoChg", "logit_F": "LogitF",
             "logit_P": "LogitP", "ar_rule": "ArRule", "rf_F": "RfF", "rf_FP": "RfFP", "svm_FP": "Svm"}
MODEL_LABEL = {"proposed": "Proposed", "uninformed": "Base rate", "no_change": "No change",
               "logit_F": "Logit, fundamentals", "logit_P": "Logit, price history",
               "ar_rule": "AR rule", "rf_F": "Forest, fundamentals",
               "rf_FP": "Forest, fundamentals and price", "svm_FP": "SVM, fundamentals and price"}
APPENDIX = ("svm_FP",)                               # model rows reported in the appendix table
TAU_TAG = {0.5: "Half", 1.0: "One", 1.5: "OneHalf", 2.0: "Two", 2.5: "TwoHalf", 3.0: "Three"}
SENS_TAG = {"sens_d1": "SensDOne", "sens_h3": "SensHThree", "sens_h10": "SensHTen"}
POOL_TAG = {"pooled": "Wf", "pooled_pre2024": "WfPre", "pooled_2024on": "WfPost"}
LADDER = [("in_bag", "InBag", "In-bag"), ("oob", "Oob", "Out-of-bag"),
          ("shuffled", "Shuffled", "Shuffled K-fold"),
          ("purged_post", "PurgedPost", "Purged K-fold, after selection"),
          ("purged_pre", "PurgedPre", "Purged K-fold, before selection"),
          ("test", "Test", "Chronological test"), ("wf", "Wf", "Walk-forward")]
CROSS_FIT_RUNGS = ("shuffled", "purged_post", "purged_pre", "wf")   # scores of several fits
# An AUC that combines the scores of several fits exists on two bases (inference.auc). The
# configuration names the primary one (Config.cross_fit_auc). Plain words of the two bases for
# prose and for table notes, and the short form used in a figure label.
BASIS_WORDS = {"stratified": "within folds", "pooled": "pooled across folds"}
BASIS_SHORT = {"stratified": "within folds", "pooled": "pooled"}
INFO_SET = {"proposed": "Fundamentals", "uninformed": "Training base rate", "no_change": "Past labels",
            "logit_F": "Fundamentals", "logit_P": "Price history", "ar_rule": "Price history",
            "rf_F": "Fundamentals", "rf_FP": "Fundamentals and price history",
            "svm_FP": "Fundamentals and price history"}
_DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
_ORDINAL = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten",
            "Eleven", "Twelve"]
BENCH_COLS = ["n", "n_pos", "auc", "auc_lo", "auc_hi", "se_boot", "se_hm", "se_hm_ess", "auc_w", "acc",
              "precision", "recall", "f1", "logloss", "brier", "d_auc", "d_auc_lo", "d_auc_hi",
              "d_auc_p", "mcnemar_p", "n_discordant", "auc_lo_bonf", "auc_hi_bonf", "tn", "fp", "fn", "tp"]
# Only for blocks that pool the scores of several refits: AUC over pairs scored by the same fit.
STRAT_COLS = ["auc_strat", "auc_strat_lo", "auc_strat_hi", "se_boot_strat", "d_auc_strat",
              "d_auc_strat_lo", "d_auc_strat_hi", "d_auc_strat_p"]
EVENT_COLS = ["n", "long", "short", "pt", "sl", "vt", "pos", "uniq_mean", "ess", "span_days_median",
              "rate", "triggers", "rows"]


# --------------------------------------------------------------------------- JSON and CSV

def to_jsonable(o):
    """Plain JSON types: numpy scalars and timestamps converted, NaN to null, frames and keys
    that start with an underscore dropped."""
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [to_jsonable(v) for v in o.tolist()]
    if isinstance(o, (pd.DataFrame, pd.Series)):
        return None
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if o is pd.NaT:
        return None
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(o).strftime("%Y-%m-%d")
    return o


def write_json(path, obj) -> None:
    """Write to a sibling temporary file, then replace, so readers never see a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(to_jsonable(obj), indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def write_results(out_dir, res: dict) -> None:
    write_json(Path(out_dir) / "results.json", res)


def _csv(frame: pd.DataFrame, path: Path, index=False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index, date_format="%Y-%m-%d", float_format="%.10g")


def _front(frame: pd.DataFrame, first: list) -> pd.DataFrame:
    return frame[first + [c for c in frame.columns if c not in first]]


def spec_items(res: dict):
    """(name, result) for every estimated specification, walk-forward folds included."""
    for name, s in res.get("specs", {}).items():
        if name == "wf":
            for f in s.get("folds", []):
                yield f"wf_fold{f['fold']}", f
        else:
            yield name, s


def primary_keys(basis) -> dict:
    """Names, inside a block that combines the scores of several fits, of the statistics on
    the primary basis: 'stratified' reads the within-fold version, anything else the pooled."""
    s = basis == "stratified"
    return {"auc": "auc_strat" if s else "auc", "lo": "auc_strat_lo" if s else "auc_lo",
            "hi": "auc_strat_hi" if s else "auc_hi", "se": "se_boot_strat" if s else "se_boot",
            "d": "d_auc_strat" if s else "d_auc", "d_lo": "d_auc_strat_lo" if s else "d_auc_lo",
            "d_hi": "d_auc_strat_hi" if s else "d_auc_hi", "d_p": "d_auc_strat_p" if s else "d_auc_p"}


def primary_auc_meta(basis: str) -> dict:
    """Explicit statement, for results.json, of the primary basis of every AUC that combines
    the scores of several fits."""
    other = "pooled" if basis == "stratified" else "stratified"
    return {"basis": basis, "words": BASIS_WORDS[basis], "secondary": other,
            "secondary_words": BASIS_WORDS[other],
            "applies_to": ["purged K-fold before selection", "purged K-fold after selection",
                           "shuffled K-fold", "walk-forward pools", "out-of-fold AUC of the tuning grids"],
            "single_fit": "in-bag, out-of-bag, the hold-out test and a single walk-forward fold are "
                          "scored by one fit and have one version only",
            "macros": "names with Primary follow this basis; names with Strat are always the "
                      "within-fold statistic and names with neither are always the pooled one"}


def ladder_with_primary(ladder: dict, basis: str) -> dict:
    """Copy of the ladder in which every rung names its primary value and interval. For the
    rungs that combine the scores of several fits this is the statistic of the given basis,
    and 'secondary' holds the other one; the remaining rungs have one value."""
    out = {}
    for key, rung in ladder.items():
        r = dict(rung)
        cross = key in CROSS_FIT_RUNGS
        strat = cross and basis == "stratified"
        r.update(primary=r.get("auc_strat") if strat else r.get("auc"),
                 primary_lo=r.get("strat_lo") if strat else r.get("lo"),
                 primary_hi=r.get("strat_hi") if strat else r.get("hi"),
                 basis=basis if cross else "single fit")
        if cross:
            r["secondary"] = r.get("auc") if strat else r.get("auc_strat")
        out[key] = r
    return out


def bench_rows(models: dict, pooled: bool = False, basis=None) -> list[dict]:
    """One row per model with the out-of-sample metrics (differences are proposed minus model).
    pooled: the block holds the scores of several refits, so the stratified columns apply and
    the columns auc_primary to d_auc_primary_p repeat the statistics of the primary basis.
    For a block scored by one fit, auc_val_primary is the validation AUC on that basis."""
    pk = primary_keys(basis)
    rows = []
    for m, r in models.items():
        t = r.get("test", {})
        val = r.get("val") or r.get("val_pre") or {}
        row = {"model": m, "appendix": m in APPENDIX,
               **{c: t.get(c) for c in BENCH_COLS + (STRAT_COLS if pooled else [])},
               "auc_train": r.get("train", {}).get("auc"), "auc_val": val.get("auc"),
               "auc_val_strat": val.get("auc_strat")}
        if pooled:
            row.update({"auc_primary": t.get(pk["auc"]), "auc_primary_lo": t.get(pk["lo"]),
                        "auc_primary_hi": t.get(pk["hi"]), "se_boot_primary": t.get(pk["se"]),
                        "d_auc_primary": t.get(pk["d"]), "d_auc_primary_lo": t.get(pk["d_lo"]),
                        "d_auc_primary_hi": t.get(pk["d_hi"]), "d_auc_primary_p": t.get(pk["d_p"])})
        else:
            row["auc_val_primary"] = val.get(pk["auc"])
        row["primary_basis"] = basis
        rows.append(row)
    return rows


def tau_table(res: dict) -> list[dict]:
    """Sensitivity to the CUSUM threshold: one row per tau. The validation AUC combines the
    scores of the folds: both versions are kept and the columns ending in _primary repeat the
    one of the primary basis."""
    rows = []
    gauss = res.get("gauss_rate", {})
    basis = res["meta"]["config"].get("cross_fit_auc")
    pk = primary_keys(basis)
    for tau in res["meta"]["config"]["tau_grid"]:
        s = res.get("specs", {}).get(f"tau_{tau:g}")
        if s is None:
            continue
        e, mods = s["events"], s.get("models", {})
        prop = mods.get("proposed", {})
        t = prop.get("test", {})
        best = s.get("cv", {}).get("best") or {}
        row = {"tau": float(tau), "status": s["status"], "low_n": s.get("low_n"),
               "rate_gauss": gauss.get(f"{tau:g}")}
        for seg in ("train", "test"):
            for k in ("rate", "n", "pos", "uniq_mean", "ess", "long", "short", "pt", "sl", "vt"):
                row[f"{k}_{seg}"] = e[seg].get(k)
            row[f"dropped_{seg}"] = e.get(f"dropped_{seg}")
        row.update({"K": s.get("cv", {}).get("K"), "max_depth": best.get("max_depth"),
                    "min_samples_leaf": best.get("min_samples_leaf"),
                    "max_features": best.get("max_features"),
                    "auc_train": prop.get("train", {}).get("auc"),
                    "auc_val_pre": prop.get("val_pre", {}).get("auc"),
                    "auc_val_post": prop.get("val_post", {}).get("auc"),
                    "auc_val_pre_strat": prop.get("val_pre", {}).get("auc_strat"),
                    "auc_val_post_strat": prop.get("val_post", {}).get("auc_strat"), "auc_test": t.get("auc"),
                    "auc_lo": t.get("auc_lo"), "auc_hi": t.get("auc_hi"),
                    "auc_lo_bonf": t.get("auc_lo_bonf"), "auc_hi_bonf": t.get("auc_hi_bonf"),
                    "se_boot": t.get("se_boot"), "se_hm": t.get("se_hm"),
                    "auc_test_logit_F": mods.get("logit_F", {}).get("test", {}).get("auc"),
                    "auc_test_rf_F": mods.get("rf_F", {}).get("test", {}).get("auc"),
                    "auc_val_pre_primary": prop.get("val_pre", {}).get(pk["auc"]),
                    "auc_val_post_primary": prop.get("val_post", {}).get(pk["auc"]),
                    "primary_basis": basis})
        rows.append(row)
    return rows


def write_tables(out_dir, res: dict) -> None:
    """CSV tables. They keep the raw values and the tokens of the software (for example the
    grid value sqrt): they are data files, read by the figure code, and nothing in them is
    printed in the manuscript. Wherever a table holds an AUC that combines the scores of
    several fits, both versions are present and the column primary_basis (basis in the ladder)
    names the primary one, whose values are repeated in the columns with primary in the name."""
    T = Path(out_dir) / "tables"
    frames = res.get("_frames", {})
    basis = _get(res, "meta/config/cross_fit_auc")
    for name in ("adf_by_d", "ar_order", "acf_pacf"):
        if name in frames:
            _csv(frames[name], T / f"{name}.csv")
    data = res.get("data")
    if data:
        _csv(pd.DataFrame(data["by_year"]), T / "data_by_year.csv")
        _csv(pd.DataFrame(data["gaps"]["distribution"]), T / "gap_distribution.csv")
        _csv(pd.DataFrame(data["price_stats"]), T / "price_stats.csv")
        _csv(pd.DataFrame({"roll_date": pd.to_datetime(data["roll_dates"])}), T / "roll_dates.csv")
        fl = data.get("floor")
        if fl:      # spot price at its yearly minimum: one row per year, then the whole sample
            rows = [{"scope": "year", "year": r["year"], "rows": r["rows"], "spot_min": r.get("spot_min"),
                     "floor_rows": r.get("floor_rows"), "floor_share": r.get("floor_share")}
                    for r in data["by_year"]]
            rows.append({"scope": "sample", "rows": data["n"], "floor_rows": fl["rows"],
                         "floor_share": fl["share"], "run_first": pd.Timestamp(fl["run_first"]),
                         "run_last": pd.Timestamp(fl["run_last"]), "run_rows": fl["run_rows"],
                         "run_days": fl["run_days"]})
            _csv(pd.DataFrame(rows), T / "spot_floor.csv")
    cv, mda, events = [], [], []
    for name, s in spec_items(res):
        if s.get("_cv") is not None:
            cv.append(s["_cv"].assign(spec=name))
        if s.get("_mda") is not None:
            mda.append(s["_mda"].assign(spec=name))
        for seg in ("train", "test"):
            e = s.get("events", {}).get(seg)
            if e:
                events.append({"spec": name, "segment": seg, **{k: e.get(k) for k in EVENT_COLS}})
    if cv:
        grid = _front(pd.concat(cv, ignore_index=True), ["spec", "model"])
        grid = grid.assign(auc_oof_primary=grid["auc_oof_strat" if basis == "stratified" else "auc_oof_pooled"],
                           primary_basis=basis)
        _csv(grid, T / "cv_grid.csv")
    if mda:
        _csv(_front(pd.concat(mda, ignore_index=True), ["spec"]), T / "mda_by_fold.csv")
    if events:
        _csv(pd.DataFrame(events), T / "events_summary.csv")
    specs = res.get("specs", {})
    main = specs.get("main")
    block_rows = []

    def blocks(evaluation, boot):
        """Intervals at other block lengths. A block scored by one fit has one version; the
        walk-forward pool has both, and primary_lo and primary_hi repeat the primary one."""
        rows = []
        for L, by_model in (boot or {}).get("sens_models", {}).items():
            for m, v in by_model.items():
                both = "strat_lo" in v
                strat = both and basis == "stratified"
                rows.append({"evaluation": evaluation, "block": int(L), "model": m, **v,
                             "primary_lo": v.get("strat_lo" if strat else "lo"),
                             "primary_hi": v.get("strat_hi" if strat else "hi"),
                             "primary_basis": basis if both else "single fit"})
        return rows

    if main:
        _csv(pd.DataFrame(bench_rows(main["models"], basis=basis)), T / "benchmarks_holdout.csv")
        if main.get("_shift") is not None:
            _csv(main["_shift"], T / "covariate_shift.csv")
        block_rows += blocks("holdout", main.get("boot"))
    if res.get("tau_table"):
        _csv(pd.DataFrame(res["tau_table"]), T / "tau_sensitivity.csv")
    wf = specs.get("wf")
    if wf:
        folds = []
        for f in wf["folds"]:
            row = {k: v for k, v in f.items() if not k.startswith("_") and k not in ("events", "best")}
            row["n_selected"] = ";".join(str(v) for v in (f.get("n_selected") or []))
            row.update({k: v for k, v in (f.get("best") or {}).items()})
            strat = basis == "stratified"         # validation AUC of the fold: K fits
            row.update(auc_val_pre_primary=f.get("auc_val_pre_strat" if strat else "auc_val_pre"),
                       auc_val_post_primary=f.get("auc_val_post_strat" if strat else "auc_val_post"),
                       primary_basis=basis)
            folds.append(row)
        _csv(pd.DataFrame(folds), T / "walk_forward_folds.csv")
        pooled = [{"pool": p, **r} for p in POOL_TAG
                  for r in bench_rows(wf.get(p, {}).get("models", {}), pooled=True, basis=basis)]
        if pooled:
            _csv(pd.DataFrame(pooled), T / "walk_forward_pooled.csv")
        block_rows += blocks("walk_forward", wf.get("pooled", {}).get("boot"))
    if block_rows:
        _csv(pd.DataFrame(block_rows), T / "block_sensitivity.csv")
    if res.get("ladder"):
        _csv(pd.DataFrame([{"rung": k, **(res["ladder"].get(k) or {})} for k, _, _ in LADDER
                           if k in res["ladder"]]), T / "ladder.csv")
    sens = []
    for key in SENS_TAG:
        s = specs.get(key)
        if s:
            t = s.get("models", {}).get("proposed", {}).get("test", {})
            sens.append({"spec": key, "status": s["status"], "d": s["d"], "p": s["p"], "h": s["h"],
                         "fd_weight_sum": s.get("fd_weight_sum"),
                         "n_train": s["events"]["train"]["n"], "n_test": s["events"]["test"]["n"],
                         "K": s.get("cv", {}).get("K"), "block": s.get("boot", {}).get("block"),
                         "auc_test": t.get("auc"), "auc_lo": t.get("auc_lo"), "auc_hi": t.get("auc_hi"),
                         "se_boot": t.get("se_boot")})
    if sens:
        _csv(pd.DataFrame(sens), T / "sensitivity.csv")
    placebo = res.get("placebo")
    if placebo and placebo.get("records"):      # one row per draw, model and evaluation
        seeds = dict(zip(range(1, len(placebo.get("seeds", [])) + 1), placebo.get("seeds", [])))
        _csv(pd.DataFrame([{"draw": r["draw"], "seed": seeds.get(r["draw"]), "model": r["model"],
                            "info_set": INFO_SET[r["model"]], "group": r["group"],
                            "evaluation": r["evaluation"], "n_events": r["n"], "auc": r["auc"],
                            "auc_lo": r["lo"], "auc_hi": r["hi"], "interval_defined": r["defined"],
                            "excludes_half": r["excludes"], "side": r["side"]}
                           for r in placebo["records"]]), T / "placebo.csv")


def write_predictions(out_dir, res: dict) -> None:
    """Per-event and per-row files. Private: they carry labels, returns and series derived from
    the proprietary price and never enter the release."""
    P = Path(out_dir) / "predictions"
    frames = res.get("_frames", {})
    for name in ("series_daily", "fundamentals_daily"):
        if name in frames:
            _csv(frames[name], P / f"{name}.csv", index=True)
    for name, s in res.get("specs", {}).items():
        ev = s.get("_ev")
        if ev is not None and (name in ("main", "wf") or name.startswith("tau_")):
            _csv(ev, P / f"events_{name}.csv", index=True)


# --------------------------------------------------------------------------- LaTeX macros

_TEX = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def tex_escape(s: str) -> str:
    return "".join(_TEX.get(ch, ch) for ch in str(s))


def spell(x) -> str:
    """Digits as words, for macro names that may contain letters only (2018: TwoZeroOneEight)."""
    return "".join("Pt" if ch == "." else _DIGITS[int(ch)] for ch in f"{x:g}")


def _get(res, path: str):
    cur = res
    for key in path.split("/"):
        if isinstance(cur, (list, tuple)):
            try:
                cur = cur[int(key)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return None
    return cur


def plain_max_features(v) -> str:
    """Plain words for the rule that sets how many regressors are tried at each split. The
    tokens of the software (sqrt, a bare share) never reach a macro or a table cell."""
    if isinstance(v, str):
        words = {"sqrt": "square root of the number of regressors",
                 "log2": "base-two logarithm of the number of regressors"}
        if v not in words:
            raise ValueError(f"no plain words for the rule {v!r}")
        return words[v]
    x = float(v)
    if isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)):
        return f"{int(v)} regressors"
    if not 0.0 < x <= 1.0:
        raise ValueError(f"no plain words for the share {v!r}")
    if x == 1.0:
        return "all regressors"
    if abs(x - 1.0 / 3.0) < 0.005:                     # the grid value 0.33
        return "one third of the regressors"
    return f"a share of {x:g} of the regressors"


def plain_gamma(v) -> str:
    """Plain words for the kernel coefficient of the support vector machine. The token 'scale'
    of the software stands for one over the product of the number of inputs and their variance;
    a number is printed as it is. Any other token raises, so that it is never printed."""
    if isinstance(v, str):
        if v != "scale":
            raise ValueError(f"no plain words for the kernel coefficient {v!r}")
        return "one over the number of inputs times their variance"
    x = float(v)
    if isinstance(v, (bool, np.bool_)) or not math.isfinite(x) or x <= 0.0:
        raise ValueError(f"no plain words for the kernel coefficient {v!r}")
    return np.format_float_positional(x, trim="-")


def _fmt(v, kind: str):
    """(text, type, decimals, numeric value as displayed). Decimal points always; negatives and
    inequalities wrapped in \\ensuremath so the macro is safe in text and in math. Kind
    'maxfeat' prints the rule for the regressors tried at each split in plain words, kind
    'gamma' the kernel coefficient of the support vector machine in plain words, kind 'month'
    a date as month and year, and kind 'num' a positive grid value with the digits it has and no
    padding (0.1, 1, 10)."""
    typ = {"int": "int", "text": "text", "maxfeat": "text", "gamma": "text", "date": "date", "month": "date",
           "p": "pvalue"}.get(kind, "float")
    dec = 3 if kind == "p" else (int(kind[-1]) if kind[-1].isdigit() else 0)
    try:
        if v is None or isinstance(v, (dict, list, tuple)):
            return NA, typ, dec, None
        if kind == "text":
            return tex_escape(v), typ, dec, str(v)
        if kind == "maxfeat":
            words = plain_max_features(v)
            return tex_escape(words), typ, dec, words
        if kind == "gamma":
            words = plain_gamma(v)
            return tex_escape(words), typ, dec, words
        if kind == "num":
            x = float(v)
            if isinstance(v, (str, bool, np.bool_)) or not math.isfinite(x) or x < 0.0:
                return NA, typ, dec, None
            s = np.format_float_positional(x, trim="-")
            return s, typ, len(s.partition(".")[2]), x
        if kind == "date":
            d = pd.Timestamp(v)
            return f"{d.day} {MONTHS[d.month - 1]} {d.year}", typ, dec, d.strftime("%Y-%m-%d")
        if kind == "month":
            d = pd.Timestamp(v)
            return f"{MONTHS[d.month - 1]} {d.year}", typ, dec, d.strftime("%Y-%m")
        x = float(v)
        if not math.isfinite(x):
            return NA, typ, dec, None
        if kind == "int":
            return str(int(round(x))), typ, 0, int(round(x))
        if kind == "p":
            return (r"\ensuremath{<}0.001" if x < 0.001 else f"{x:.3f}"), typ, dec, x
        if kind.startswith("pct"):
            x *= 100.0
        s = f"{abs(x):.{dec}f}"
        return (r"\ensuremath{-}" if x < 0 and float(s) != 0 else "") + s, typ, dec, x
    except (TypeError, ValueError):
        return NA, typ, dec, None


MACRO_PREFIX = "res"     # every macro of results_macros.tex; config_macros.tex holds the \cfg... names


def build_macros(res: dict) -> list[dict]:
    """The macro registry: stable names (letters only, all starting with MACRO_PREFIX), each
    tied to a path in results.json.

    Every name is emitted in every run. A statistic that does not apply to a model, or a
    threshold, fold or block length that the current mode did not run, prints NA. The grid of
    names is the one of the frozen specification (meta/registry) joined with the current run.

    An AUC that combines the scores of several fits (validation folds, walk-forward refits) has
    three names. With Strat: over pairs of events scored by the same fit. With neither Strat nor
    Primary: the scores of all fits ranked together (pooled). With Primary: the one of the two
    that the configuration names as primary (meta/config/cross_fit_auc), so that a text built on
    the Primary names never has to know the switch. The first two never change their meaning.
    """
    out, seen = [], set()

    def add(name, path, kind):
        macro = MACRO_PREFIX + name
        if not re.fullmatch(r"[A-Za-z]+", macro):
            raise ValueError(f"macro name {macro!r} must contain letters only")
        if macro in seen:
            raise ValueError(f"duplicate macro name {macro}")
        seen.add(macro)
        text, typ, dec, shown = _fmt(_get(res, path), kind)
        out.append({"macro": macro, "formatted": text, "value": shown, "type": typ, "decimals": dec,
                    "path": path})

    def many(prefix, base, items):
        for name, key, kind in items:
            add(prefix + name, f"{base}/{key}", kind)

    cfg = _get(res, "meta/config") or {}
    reg = _get(res, "meta/registry") or {}
    strat_primary = cfg.get("cross_fit_auc") == "stratified"

    def pick(pooled: str, strat: str) -> str:
        """Key of the primary version of a statistic that exists on both bases."""
        return strat if strat_primary else pooled

    taus = sorted({float(t) for t in list(cfg.get("tau_grid", [])) + list(reg.get("tau_grid", []))})
    blocks = sorted({int(b) for b in list(cfg.get("boot_block_sens", [])) + list(reg.get("boot_block_sens", []))})
    n_folds = max(len(_get(res, "specs/wf/folds") or []), int(reg.get("wf_folds", 0)))
    many("", "meta", [("RunId", "run_id", "text"), ("RunMode", "mode", "text"), ("Seed", "seed", "int"),
                      ("ConfigHash", "config_sha_short", "text")])
    many("Scenario", "scenario", [("", "value", "text"), ("Basis", "basis", "text"),
                                  ("Alt", "alt/value", "text"), ("AltBasis", "alt/basis", "text")])
    # The primary basis of an AUC that combines the scores of several fits, and the other
    # basis, in plain words ("within folds", "pooled across folds").
    many("", "meta/primary_auc", [("PrimaryAucBasis", "words", "text"),
                                  ("SecondaryAucBasis", "secondary_words", "text")])
    # Configuration of THIS run, under the prefix of the results (\resCfg...): a quick or demo
    # run prints its reduced parameters here. The design constants of the frozen specification
    # are the \cfg... macros of config_macros.tex, which never depend on the mode (see
    # config_macros below); one name has one owner.
    many("Cfg", "meta/config", [
        ("TrainShare", "train_share", "int"), ("Lags", "n_lags", "int"), ("Horizon", "horizon", "int"),
        ("Embargo", "embargo", "int"), ("CvK", "n_splits", "int"), ("TauMain", "tau_main", "f1"),
        ("Trees", "rf_trees", "int"), ("MdaRepeats", "mda_repeats", "int"), ("BootB", "boot_B", "int"),
        ("ArPmax", "ar_pmax", "int"), ("VolSpan", "vol_span", "int"), ("ClipK", "clip_k", "f0"),
        ("FdThresh", "fd_thresh", "f3"), ("MinTrainEvents", "min_train_events", "int"),
        ("CrossFitAuc", "cross_fit_auc", "text")])

    # Data description.
    many("Data", "data", [
        ("N", "n", "int"), ("Start", "start", "date"), ("End", "end", "date"),
        ("Split", "split_date", "date"), ("SplitLast", "split_last_train", "date"),
        ("NTrain", "n_train", "int"), ("NTest", "n_test", "int"), ("Weekdays", "weekdays", "int"),
        ("Coverage", "coverage", "f3"), ("CoveragePct", "coverage", "pct1"),
        ("GapMedian", "gaps/median", "f1"), ("GapMax", "gaps/max", "int"),
        ("GapOneDayPct", "gaps/share_one_day", "pct1"), ("GapOverThreePct", "gaps/share_over_3", "pct1"),
        ("GapOverSevenPct", "gaps/share_over_7", "pct1"), ("NRolls", "n_rolls", "int"),
        ("NAfterChange", "n_after_change", "int"), ("SourceChange", "source_change", "date")])
    # Outcome of the private check of the input price (pipeline.load_private_price_check): the
    # number of rows in each status that it reports. Without the check (block
    # data/price_audit absent, as in demo and lenient runs) the four macros print NA.
    many("Data", "data/price_audit/by_status", [
        ("AuditReference", "reference", "int"), ("AuditOther", "other", "int"),
        ("AuditReplaced", "replaced", "int"), ("AuditDropped", "dropped", "int")])
    for i, r in enumerate(_get(res, "data/by_year") or []):
        yr = spell(int(r["year"]))
        many("Data", f"data/by_year/{i}", [("RowsY" + yr, "rows", "int"), ("WeekdaysY" + yr, "weekdays", "int"),
                                           ("CoveragePctY" + yr, "coverage", "pct1"),
                                           ("FloorPctY" + yr, "floor_share", "pct1")])
    # Spot price at the minimum of its calendar year, the proxy of the regulatory floor
    # (pipeline.spot_floor): share of the rows of each year above, and here the longest run of
    # consecutive rows in that state (first and last row dates, also as month and year, length
    # in rows and in calendar days) and the share over the whole sample.
    many("Data", "data/floor", [("FloorFirst", "run_first", "date"), ("FloorLast", "run_last", "date"),
                                ("FloorFirstMonth", "run_first", "month"),
                                ("FloorLastMonth", "run_last", "month"), ("FloorRows", "run_rows", "int"),
                                ("FloorDays", "run_days", "int"), ("FloorPct", "share", "pct1")])
    tags = {"forward": "PriceFwd", "spot": "PriceSpot", "basis": "PriceBasis"}
    for i, r in enumerate(_get(res, "data/price_stats") or []):
        if r.get("sample") == "all" and r.get("series") in tags:
            many(tags[r["series"]], f"data/price_stats/{i}",
                 [("Mean", "mean", "f1"), ("Sd", "sd", "f1"), ("Min", "min", "f1"),
                  ("Median", "median", "f1"), ("Max", "max", "f1")])

    # First-stage filters. FdLags is the highest lag of the truncated filter (its warm-up in
    # rows); FdNWeights also counts lag 0. LbTenLag and LbTwentyLag are the lags actually used
    # by the two Ljung-Box tests (10 and 20 unless the AR order is above 5).
    many("Fd", "fd", [("D", "d", "f2"), ("Lags", "max_lag", "int"), ("NWeights", "n_weights", "int"),
                      ("WeightSum", "weight_sum", "f3"), ("AdfStat", "adf_stat", "f2"),
                      ("AdfP", "adf_p", "p"), ("AdfCrit", "adf_crit5", "f2"), ("Corr", "corr_level", "f3"),
                      ("Warm", "common_start", "int")])
    many("Ar", "ar", [("P", "p", "int"), ("NObs", "nobs", "int"),
                      ("LbTenLag", "diag/lb_lags/0", "int"), ("LbTwentyLag", "diag/lb_lags/1", "int"),
                      ("LbTen", "diag/lb10_stat", "f2"), ("LbTenP", "diag/lb10_p", "p"),
                      ("LbTwenty", "diag/lb20_stat", "f2"), ("LbTwentyP", "diag/lb20_p", "p"),
                      ("Arch", "diag/arch5_stat", "f2"), ("ArchP", "diag/arch5_p", "p"),
                      ("RsqInsMean", "ins/r2_mean", "f3"), ("RsqInsRw", "ins/r2_rw", "f3"),
                      ("RsqOosMean", "oos/r2_mean", "f3"), ("RsqOosNoChg", "oos/r2_nochange", "f3"),
                      ("RsqOosRw", "oos/r2_rw", "f3"), ("DmStat", "oos/dm_stat", "f2"),
                      ("DmP", "oos/dm_p", "p"), ("NOos", "oos/n", "int")])
    many("Resid", "resid", [("ClipLo", "clip_lo", "f4"), ("ClipHi", "clip_hi", "f4"),
                            ("ClipTrainPct", "clip_share_train", "pct1"),
                            ("ClipTestPct", "clip_share_test", "pct1"), ("SdTest", "z_sd_test", "f3"),
                            ("MeanTest", "z_mean_test", "f3"), ("SignAgree", "sign_agreement", "f3")])

    # Events, by specification.
    ev_items = [("N", "n", "int"), ("Rate", "rate", "f3"), ("Ess", "ess", "f1"), ("Uniq", "uniq_mean", "f3"),
                ("Pos", "pos", "f3"), ("Long", "long", "int"), ("Short", "short", "int"),
                ("Pt", "pt", "int"), ("Sl", "sl", "int"), ("Vt", "vt", "int"),
                ("Span", "span_days_median", "f1")]      # a median of an even count can end in .5
    ev_specs = [("EvMain", "specs/main")] + [
        ("EvTau" + TAU_TAG.get(t, spell(t)), f"specs/tau_{t:g}") for t in taus]
    for prefix, base in ev_specs:
        for seg, tag in (("train", "Train"), ("test", "Test")):
            many(prefix, f"{base}/events/{seg}", [(nm + tag, key, kind) for nm, key, kind in ev_items])
            add(prefix + "Dropped" + tag, f"{base}/events/dropped_{seg}", "int")
    for t in taus:
        add("EvTau" + TAU_TAG.get(t, spell(t)) + "RateGauss", f"gauss_rate/{t:g}", "f3")

    # Cross-validation, selection, bootstrap and power for the main specification. MaxFeat
    # prints the selected rule in plain words (kind maxfeat), never the token of the software.
    many("Cv", "specs/main/cv", [
        ("K", "K", "int"), ("Embargo", "embargo", "int"), ("Depth", "best/max_depth", "int"),
        ("Leaf", "best/min_samples_leaf", "int"), ("MaxFeat", "best/max_features", "maxfeat"),
        ("LogLoss", "best_logloss", "f3"), ("MaxSamples", "max_samples", "f3"),
        ("LogitFC", "logit_F/C", "f3"), ("LogitPC", "logit_P/C", "f3"),
        # Selected values of the two benchmarks on fundamentals plus price history: the forest
        # (Fp) and the support vector machine (Svm). The split rule and the kernel coefficient
        # print plain words, never the token of the software.
        ("FpDepth", "rf_FP/max_depth", "int"), ("FpLeaf", "rf_FP/min_samples_leaf", "int"),
        ("FpMaxFeat", "rf_FP/max_features", "maxfeat"), ("SvmC", "svm_FP/C", "num"),
        ("SvmGamma", "svm_FP/gamma", "gamma")])
    many("Sel", "specs/main/selection", [
        ("NFeat", "n_features", "int"), ("Stab", "nogueira", "f3"), ("NMin", "n_selected_min", "int"),
        ("NMax", "n_selected_max", "int"), ("NMean", "n_selected_mean", "f1"), ("GeTwo", "ge2", "int"),
        ("GeThree", "ge3", "int"), ("All", "all", "int"), ("OverlapObs", "overlap_obs", "f1"),
        ("OverlapExp", "overlap_exp", "f1"), ("NegSharePct", "neg_share_mean", "pct1"),
        ("Optimism", "optimism", "f3"), ("OptimismLo", "optimism_lo", "f3"),
        ("OptimismHi", "optimism_hi", "f3"), ("OptimismP", "optimism_p", "p"),
        ("OptimismStrat", "optimism_strat", "f3"), ("OptimismStratLo", "optimism_strat_lo", "f3"),
        ("OptimismStratHi", "optimism_strat_hi", "f3"), ("OptimismStratP", "optimism_strat_p", "p"),
        ("OptimismPrimary", pick("optimism", "optimism_strat"), "f3"),
        ("OptimismPrimaryLo", pick("optimism_lo", "optimism_strat_lo"), "f3"),
        ("OptimismPrimaryHi", pick("optimism_hi", "optimism_strat_hi"), "f3"),
        ("OptimismPrimaryP", pick("optimism_p", "optimism_strat_p"), "p"),
        ("OobMissing", "oob_missing", "int")])
    many("Boot", "specs/main/boot", [("B", "B", "int"), ("Block", "block", "int"),
                                     ("SkippedPct", "skipped", "pct2")])
    for L in blocks:
        many("BootSens" + spell(L), f"specs/main/boot/sens/{L}", [("Lo", "lo", "f3"), ("Hi", "hi", "f3")])
    many("Power", "specs/main/power", [("Mde", "mde", "f3"), ("Se", "se_boot", "f3")])
    many("Shift", "specs/main/shift", [
        ("EventsAnyPct", "share_events_any", "pct1"), ("RowsAnyPct", "share_rows_any", "pct1"),
        ("KsMedian", "ks_median", "f3"), ("KsMax", "ks_max", "f3"),
        ("NFeatOutside", "n_features_outside", "int")])

    # Models: main hold-out and walk-forward pools.
    stats = [("Auc", "auc", "f3"), ("AucLo", "auc_lo", "f3"), ("AucHi", "auc_hi", "f3"),
             ("AucW", "auc_w", "f3"), ("Acc", "acc", "f3"), ("LogLoss", "logloss", "f3"),
             ("Brier", "brier", "f3"), ("DAuc", "d_auc", "f3"), ("DAucLo", "d_auc_lo", "f3"),
             ("DAucHi", "d_auc_hi", "f3"), ("DAucP", "d_auc_p", "p"), ("McnP", "mcnemar_p", "p"),
             ("N", "n", "int"), ("NPos", "n_pos", "int"), ("SeBoot", "se_boot", "f3"),
             ("SeHm", "se_hm", "f3")]
    strat = [("AucStrat", "auc_strat", "f3"), ("AucStratLo", "auc_strat_lo", "f3"),
             ("AucStratHi", "auc_strat_hi", "f3"), ("SeBootStrat", "se_boot_strat", "f3"),
             ("DAucStrat", "d_auc_strat", "f3"), ("DAucStratLo", "d_auc_strat_lo", "f3"),
             ("DAucStratHi", "d_auc_strat_hi", "f3"), ("DAucStratP", "d_auc_strat_p", "p")]
    # The same statistics on the primary basis (pooled or within folds, by the configuration).
    primary = [("PrimaryAuc", pick("auc", "auc_strat"), "f3"),
               ("PrimaryAucLo", pick("auc_lo", "auc_strat_lo"), "f3"),
               ("PrimaryAucHi", pick("auc_hi", "auc_strat_hi"), "f3"),
               ("PrimarySeBoot", pick("se_boot", "se_boot_strat"), "f3"),
               ("PrimaryDAuc", pick("d_auc", "d_auc_strat"), "f3"),
               ("PrimaryDAucLo", pick("d_auc_lo", "d_auc_strat_lo"), "f3"),
               ("PrimaryDAucHi", pick("d_auc_hi", "d_auc_strat_hi"), "f3"),
               ("PrimaryDAucP", pick("d_auc_p", "d_auc_strat_p"), "p")]
    # Statistics that cannot exist print NA: differences and McNemar for the proposed model,
    # log-loss and Brier for scores that are not probabilities (no_change, ar_rule, svm_FP),
    # validation AUC for the rows where nothing is tuned (uninformed, no_change, ar_rule).
    for m, tag in MODEL_TAG.items():
        many("Main" + tag + "Test", f"specs/main/models/{m}/test", stats)
        for key, pool in POOL_TAG.items():             # pools of several refits: all versions
            many(pool + tag + "Test", f"specs/wf/{key}/models/{m}/test", stats + strat + primary)
    val = [("Auc", "auc", "f3"), ("AucStrat", "auc_strat", "f3"), ("PrimaryAuc", pick("auc", "auc_strat"), "f3")]
    for m, tag in MODEL_TAG.items():
        add("Main" + tag + "TrainAuc", f"specs/main/models/{m}/train/auc", "f3")
        if m == "proposed":
            many("MainPropValPre", "specs/main/models/proposed/val_pre", val)
            many("MainPropValPost", "specs/main/models/proposed/val_post", val)
        else:
            many("Main" + tag + "Val", f"specs/main/models/{m}/val", val)
    for key, tag in POOL_TAG.items():
        many(tag, f"specs/wf/{key}", [("N", "n", "int"), ("Ess", "ess", "f1"), ("Block", "boot/block", "int"),
                                      ("MeanFoldAuc", "mean_fold_auc", "f3"), ("Mde", "power/mde", "f3"),
                                      ("MdeStrat", "power/mde_strat", "f3"),
                                      ("MdePrimary", pick("power/mde", "power/mde_strat"), "f3"),
                                      ("Start", "start_date", "date"), ("End", "end_date", "date")])
    add("WfNFolds", "specs/wf/n_folds", "int")
    add("MainPropMemberMin", "specs/main/members_test_min", "f3")
    add("MainPropMemberMax", "specs/main/members_test_max", "f3")
    for i in range(n_folds):                           # fold k is entry k - 1 of the list
        many("WfFold" + _ORDINAL[i], f"specs/wf/folds/{i}", [
            ("Date", "boundary_date", "date"), ("EndDate", "test_end_date", "date"), ("D", "d", "f2"),
            ("P", "p", "int"), ("WeightSum", "fd_weight_sum", "f3"), ("K", "K", "int"),
            ("NTrain", "n_train", "int"), ("NTest", "n_test", "int"),
            ("TrainAuc", "auc_train", "f3"), ("ValPreAuc", "auc_val_pre", "f3"),
            ("ValPostAuc", "auc_val_post", "f3"), ("ValPreAucStrat", "auc_val_pre_strat", "f3"),
            ("ValPostAucStrat", "auc_val_post_strat", "f3"),
            ("ValPrePrimaryAuc", pick("auc_val_pre", "auc_val_pre_strat"), "f3"),
            ("ValPostPrimaryAuc", pick("auc_val_post", "auc_val_post_strat"), "f3"),
            ("TestAuc", "auc_test", "f3")])

    # Threshold grid and sensitivity specifications.
    for t in taus:
        tag, base = "Tau" + TAU_TAG.get(t, spell(t)), f"specs/tau_{t:g}"
        many(tag, base, [
            ("PropTrainAuc", "models/proposed/train/auc", "f3"),
            ("PropValPreAuc", "models/proposed/val_pre/auc", "f3"),
            ("PropValPostAuc", "models/proposed/val_post/auc", "f3"),
            ("PropValPreAucStrat", "models/proposed/val_pre/auc_strat", "f3"),
            ("PropValPostAucStrat", "models/proposed/val_post/auc_strat", "f3"),
            ("PropValPrePrimaryAuc", "models/proposed/val_pre/" + pick("auc", "auc_strat"), "f3"),
            ("PropValPostPrimaryAuc", "models/proposed/val_post/" + pick("auc", "auc_strat"), "f3"),
            ("PropTestAuc", "models/proposed/test/auc", "f3"),
            ("PropTestAucLo", "models/proposed/test/auc_lo", "f3"),
            ("PropTestAucHi", "models/proposed/test/auc_hi", "f3"),
            ("PropTestAucBonfLo", "models/proposed/test/auc_lo_bonf", "f3"),
            ("PropTestAucBonfHi", "models/proposed/test/auc_hi_bonf", "f3"),
            ("PropTestSeHm", "models/proposed/test/se_hm", "f3"),
            ("LogitFTestAuc", "models/logit_F/test/auc", "f3"), ("RfFTestAuc", "models/rf_F/test/auc", "f3"),
            ("K", "cv/K", "int")])
    for key, tag in SENS_TAG.items():
        many(tag, f"specs/{key}", [
            ("Auc", "models/proposed/test/auc", "f3"), ("AucLo", "models/proposed/test/auc_lo", "f3"),
            ("AucHi", "models/proposed/test/auc_hi", "f3"), ("TrainAuc", "models/proposed/train/auc", "f3"),
            ("ValPreAuc", "models/proposed/val_pre/auc", "f3"),
            ("ValPostAuc", "models/proposed/val_post/auc", "f3"),
            ("ValPreAucStrat", "models/proposed/val_pre/auc_strat", "f3"),
            ("ValPostAucStrat", "models/proposed/val_post/auc_strat", "f3"),
            ("ValPrePrimaryAuc", "models/proposed/val_pre/" + pick("auc", "auc_strat"), "f3"),
            ("ValPostPrimaryAuc", "models/proposed/val_post/" + pick("auc", "auc_strat"), "f3"),
            ("NTrain", "events/train/n", "int"),
            ("NTest", "events/test/n", "int"), ("D", "d", "f2"), ("P", "p", "int"),
            ("WeightSum", "fd_weight_sum", "f3"), ("Block", "boot/block", "int"), ("K", "cv/K", "int")])
    for key, tag, _ in LADDER:
        many("Lad" + tag, f"ladder/{key}", [("", "auc", "f3"), ("Lo", "lo", "f3"), ("Hi", "hi", "f3")])
        if key in CROSS_FIT_RUNGS:                     # rungs that combine the scores of several fits
            many("Lad" + tag + "Strat", f"ladder/{key}", [("", "auc_strat", "f3"), ("Lo", "strat_lo", "f3"),
                                                          ("Hi", "strat_hi", "f3")])
            many("Lad" + tag + "Primary", f"ladder/{key}", [
                ("", pick("auc", "auc_strat"), "f3"), ("Lo", pick("lo", "strat_lo"), "f3"),
                ("Hi", pick("hi", "strat_hi"), "f3")])
    # Placebo stage: synthetic price paths independent of the fundamentals, the main
    # specification and the walk-forward run on each. Draws is the number of paths; N the number
    # of nominal 95 percent intervals of the AUC (models with a non-constant score, three
    # evaluations each), Excl the number of them that exclude 0.5 and Nominal the number expected
    # at the nominal level; Fund and Price split the counts by information set. Every name
    # prints NA when the stage did not run or failed.
    many("Placebo", "placebo", [
        ("Draws", "draws", "int"), ("N", "total/n", "int"), ("Excl", "total/excl", "int"),
        ("ExclPct", "total/excl_share", "pct1"), ("FundN", "by_info/fund/n", "int"),
        ("FundExcl", "by_info/fund/excl", "int"), ("PriceN", "by_info/price/n", "int"),
        ("PriceExcl", "by_info/price/excl", "int"), ("PropTestAucMean", "prop_holdout_auc/mean", "f3"),
        ("PropTestAucMin", "prop_holdout_auc/min", "f3"), ("PropTestAucMax", "prop_holdout_auc/max", "f3"),
        ("Nominal", "total/nominal", "f1")])
    return out


def lint_macros(macros: list[dict]) -> None:
    """Every line must be a plain newcommand that pdflatex can load: letters-only names, no raw
    underscore or percent sign, decimal points. Every name starts with MACRO_PREFIX, so the
    file cannot define a name that another macro file of the manuscript owns."""
    for m in macros:
        if not re.fullmatch(MACRO_PREFIX + r"[A-Z][A-Za-z]*", m["macro"]):
            raise ValueError(f"macro name {m['macro']!r} must be {MACRO_PREFIX!r} followed by letters")
        text = m["formatted"]
        if re.search(r"(?<!\\)[_%]", text) or "\n" in text or text.count("{") != text.count("}"):
            raise ValueError(f"macro {m['macro']} has an unsafe value {text!r}")
        if m["type"] in ("float", "pvalue") and "," in text:
            raise ValueError(f"macro {m['macro']} has a decimal comma: {text!r}")


def write_macros(out_dir, res: dict) -> int:
    out = Path(out_dir)
    macros = build_macros(res)
    lint_macros(macros)
    lines = [f"\\newcommand{{\\{m['macro']}}}{{{m['formatted']}}}" for m in macros]
    tmp = out / "results_macros.tex.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, out / "results_macros.tex")
    _csv(pd.DataFrame([{"macro": "\\" + m["macro"], "value": m["formatted"], "json_path": m["path"]}
                       for m in macros]), out / "tables" / "macros_index.csv")
    write_json(out / "results_macros.json", {
        "run_id": _get(res, "meta/run_id"),
        "macros": {m["macro"]: {"value": m["value"], "formatted": m["formatted"], "type": m["type"],
                                "decimals": m["decimals"], "source": m["path"]} for m in macros}})
    return len(macros)


# --------------------------------------------------------------------------- design constants

CFG_PREFIX = "cfg"
# Names that the manuscript already used; each stays defined with the same meaning.
CFG_REQUIRED = ("cfgTau", "cfgTauGrid", "cfgHorizon", "cfgLags", "cfgNFund", "cfgNFeat", "cfgFolds",
                "cfgEmbargo", "cfgTrees", "cfgGridSize", "cfgPermRepeats", "cfgBootB", "cfgBlock",
                "cfgTrainShare", "cfgTestShare", "cfgVolSpan", "cfgDStep", "cfgArMax", "cfgWinsorK",
                "cfgBarrierK", "cfgWfFolds", "cfgWfInit", "cfgWfStep", "cfgDecayFloor", "cfgConf")


def plain_number(v) -> str:
    """A design constant as printed in the text: decimal point and no exponent; thousands are
    separated by {,}, which prints as a comma and is safe in text and in math."""
    x = float(v)
    if x == int(x) and abs(x) < 1e15:
        return f"{int(x):,}".replace(",", "{,}")
    return np.format_float_positional(x, trim="-")


def plain_list(values) -> str:
    """A list in plain English, for example '2, 3, 5 and 8'."""
    items = [plain_number(v) for v in values]
    if not items:
        return "none"
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def config_macros(cfg=None) -> list[dict]:
    """Design constants of the frozen specification as LaTeX macros: name, printed value and
    source in the code.

    They are built from the DEFAULT full-mode configuration. No run passes its own
    configuration, so config_macros.tex is the same file in demo, quick and full mode and a
    quick run cannot write its reduced parameters into the manuscript. The parameter cfg exists
    for the self-check, which shows that the values do follow a configuration.

    The first 25 names are those the manuscript already used (CFG_REQUIRED). The next groups
    replace placeholders and typed grid values of its pipeline section and of its appendix on
    the grid. Lists are printed in plain English. Tokens of the software (sqrt, scale) are
    never printed: of those two grids only the numeric candidates have a macro."""
    cfg = pl.Config() if cfg is None else cfg
    n_fund = len(pl.FUNDAMENTALS)
    n_test = cfg.expected_rows - cfg.row(cfg.expected_rows, cfg.train_share)
    wf_steps = sorted({b - a for a, b in zip(cfg.wf_shares[:-1], cfg.wf_shares[1:])})
    d_steps = sorted({round(b - a, 10) for a, b in zip(cfg.d_grid[:-1], cfg.d_grid[1:])})

    def numeric(values):
        return sorted({v for v in values if not isinstance(v, str)})

    items = [
        ("Tau", plain_number(cfg.tau_main), "tau_main"),
        ("TauGrid", plain_list(cfg.tau_grid), "tau_grid"),
        ("Horizon", plain_number(cfg.horizon), "horizon"),
        ("Lags", plain_number(cfg.n_lags), "n_lags"),
        ("NFund", plain_number(n_fund), "number of entries of FUNDAMENTALS"),
        ("NFeat", plain_number(n_fund * (cfg.n_lags + 1)), "FUNDAMENTALS times (n_lags + 1)"),
        ("Folds", plain_number(cfg.n_splits), "n_splits"),
        ("Embargo", plain_number(cfg.embargo), "embargo"),
        ("Trees", plain_number(cfg.rf_trees), "rf_trees"),
        ("GridSize", plain_number(len(cfg.rf_grid)), "number of combinations of rf_grid"),
        ("PermRepeats", plain_number(cfg.mda_repeats), "mda_repeats"),
        ("BootB", plain_number(cfg.boot_B), "boot_B"),
        ("Block", plain_number(block_length(cfg.horizon, n_test)),
         "inference.block_length(horizon, test rows of the main split of expected_rows)"),
        ("TrainShare", plain_number(cfg.train_share), "train_share"),
        ("TestShare", plain_number(100 - cfg.train_share), "100 - train_share"),
        ("VolSpan", plain_number(cfg.vol_span), "vol_span"),
        ("DStep", plain_list(d_steps), "step of d_grid"),
        ("ArMax", plain_number(cfg.ar_pmax), "ar_pmax"),
        ("WinsorK", plain_number(cfg.clip_k), "clip_k"),
        ("BarrierK", plain_list(sorted(set(cfg.pt_sl))), "pt_sl"),
        ("WfFolds", plain_number(len(cfg.wf_shares) - 1), "number of steps of wf_shares"),
        ("WfInit", plain_number(cfg.wf_shares[0]), "first entry of wf_shares"),
        ("WfStep", plain_list(wf_steps), "step of wf_shares"),
        ("DecayFloor", plain_number(cfg.decay_floor), "decay_floor"),
        ("Conf", plain_number(round(100 * CONF_LEVEL, 6)), "inference.CONF_LEVEL, in percent"),
        # constants that were placeholders in the manuscript
        ("FdThresh", plain_number(cfg.fd_thresh), "fd_thresh"),
        ("AdfLevel", plain_number(round(100 * cfg.adf_alpha, 6)), "adf_alpha, in percent"),
        ("VolMinReturns", plain_number(cfg.vol_min_periods), "vol_min_periods"),
        ("HorizonShort", plain_number(min(cfg.sens_horizons)), "smallest entry of sens_horizons"),
        ("HorizonLong", plain_number(max(cfg.sens_horizons)), "largest entry of sens_horizons"),
        ("HorizonAlt", plain_list(sorted(cfg.sens_horizons)), "sens_horizons"),
        ("FoldsFallback", plain_number(cfg.n_splits_fallback), "n_splits_fallback"),
        ("MinEventsFullK", plain_number(cfg.min_events_full_k), "min_events_full_k"),
        ("MinClassPerBlock", plain_number(cfg.min_class_per_block), "min_class_per_block"),
        ("SelTopFallback", plain_number(cfg.mda_top_fallback), "mda_top_fallback"),
        ("MinTrainEvents", plain_number(cfg.min_train_events), "min_train_events"),
        # candidate values of the hyperparameter grids
        ("GridDepths", plain_list(sorted({g[0] for g in cfg.rf_grid})), "rf_grid, maximum depth"),
        ("GridLeaves", plain_list(sorted({g[1] for g in cfg.rf_grid})), "rf_grid, minimum leaf size"),
        ("GridFeatShare", plain_list(numeric(g[2] for g in cfg.rf_grid)),
         "rf_grid, numeric share of the regressors tried at each split"),
        ("BagMin", plain_number(cfg.rf_max_samples_clip[0]), "rf_max_samples_clip, lower bound"),
        ("BagMax", plain_number(cfg.rf_max_samples_clip[1]), "rf_max_samples_clip, upper bound"),
        ("GridLogitC", plain_list(sorted(cfg.logit_C)), "logit_C"),
        ("GridSvmC", plain_list(sorted({c for c, _ in cfg.svm_grid})), "svm_grid, cost"),
        ("GridSvmGamma", plain_list(numeric(g for _, g in cfg.svm_grid)),
         "svm_grid, numeric kernel coefficient"),
        # other design constants of the configuration
        ("BlockSens", plain_list(cfg.boot_block_sens), "boot_block_sens"),
        ("WnSimN", plain_number(cfg.wn_sim_n), "wn_sim_n"),
        ("LowNTest", plain_number(cfg.low_n_test), "low_n_test"),
        ("LowNClass", plain_number(cfg.low_n_class), "low_n_class"),
        ("TauGridSize", plain_number(len(cfg.tau_grid)), "number of entries of tau_grid"),
        ("AcfLags", plain_number(cfg.acf_lags), "acf_lags"),
    ]
    return [{"macro": CFG_PREFIX + name, "formatted": text, "source": src} for name, text, src in items]


def config_macros_text(cfg=None) -> str:
    """Content of config_macros.tex: a short comment head and one providecommand per constant."""
    head = ["%% Design constants of the frozen specification. Written by the code from the default",
            "%% full-mode configuration, so the file is the same in demo, quick and full mode.",
            "%% Do not edit by hand: change the configuration in the code and run again."]
    lines = [f"\\providecommand{{\\{m['macro']}}}{{{m['formatted']}}}" for m in config_macros(cfg)]
    return "\n".join(head + lines) + "\n"


def config_macros_sha256() -> str:
    return hashlib.sha256(config_macros_text().encode("ascii")).hexdigest()


def lint_config_macros(text: str) -> list[str]:
    """Names defined by the content of a config_macros file. Every line that is not a comment
    must be one providecommand whose name starts with cfg and holds letters only, with a value
    that pdflatex can load; no name may be defined twice and every name of CFG_REQUIRED must
    be present."""
    names = []
    for line in text.splitlines():
        if line.startswith("%"):
            continue
        m = re.fullmatch(r"\\providecommand\{\\(" + CFG_PREFIX + r"[A-Z][A-Za-z]*)\}\{(.*)\}", line)
        if not m:
            raise ValueError(f"config macro line {line!r} is not a providecommand of a cfg name")
        value = m.group(2)
        if not value or re.search(r"[_%&#$\\]", value) or value.count("{") != value.count("}"):
            raise ValueError(f"config macro {m.group(1)} has an unsafe value {value!r}")
        names.append(m.group(1))
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"config macros defined more than once: {twice}")
    missing = [n for n in CFG_REQUIRED if n not in names]
    if missing:
        raise ValueError(f"config macros used by the manuscript are missing: {missing}")
    return names


def write_config_macros(out_dir) -> int:
    """Write config_macros.tex and its index. The function takes no configuration on purpose:
    the content always comes from the default full-mode configuration (config_macros)."""
    out = Path(out_dir)
    text = config_macros_text()
    names = lint_config_macros(text)
    tmp = out / "config_macros.tex.tmp"
    tmp.write_text(text, encoding="ascii")
    os.replace(tmp, out / "config_macros.tex")
    _csv(pd.DataFrame([{"macro": "\\" + m["macro"], "value": m["formatted"], "source": m["source"]}
                       for m in config_macros()]), out / "tables" / "config_macros_index.csv")
    return len(names)


# --------------------------------------------------------------------------- table bodies

TEX_NA = "n/a"
# name -> (what a row is, columns). {primary} and {secondary} are replaced by the plain words
# of the two bases of an AUC that combines the scores of several fits.
TEX_TABLES = {
    "data_by_year": ("one calendar year of the sample", [
        "year", "rows: days with a recorded forward price", "weekdays between the first and the last date "
        "of the sample that fall in the year", "coverage: rows as a percentage of weekdays, one decimal"]),
    "events_by_tau": ("one CUSUM threshold of the grid of the run", [
        "threshold, in standard deviations of the training residual",
        "events per eligible row, training rows", "events per eligible row, test rows",
        "events per row of the same filter under Gaussian white noise",
        "labelled training events", "labelled test events",
        "effective sample size of the training events (sum of the average uniqueness), one decimal",
        "effective sample size of the test events, one decimal",
        "share of class 1 (continuation) among the training events, as a fraction",
        "share of class 1 among the test events, as a fraction"]),
    "ladder": ("one rung of the ladder of the main specification, from in-sample to out-of-sample", [
        "rung", "AUC: for the rungs that combine the scores of several fits (shuffled K-fold, purged "
        "K-fold before and after selection, walk-forward) the primary basis, {primary}; the other "
        "rungs are scored by one fit and have one value", "95 percent block-bootstrap interval of that AUC",
        "events in the evaluation", "AUC on the other basis ({secondary}) for the rungs that combine "
        "several fits, n/a for the others"]),
    "benchmarks_holdout": ("one model on the chronological hold-out, the proposed model first; the "
                           "support vector machine is in benchmarks_holdout_appendix", [
        "model", "information set", "test AUC", "95 percent block-bootstrap interval of the AUC",
        "AUC of the proposed model minus AUC of the model of the row (n/a in the row of the proposed model)",
        "95 percent interval of that difference, paired replicates", "accuracy of the hard prediction",
        "log-loss (n/a when the score is not a probability)", "Brier score (n/a when the score is not a "
        "probability)", "test events"]),
    "benchmarks_holdout_appendix": ("one model kept for the appendix (the support vector machine)", [
        "the columns of benchmarks_holdout"]),
    "walk_forward_folds": ("one fold of the expanding-window walk-forward", [
        "fold", "date of the first row of the test block", "date of the last row of the test block",
        "selected order d of the fractional difference", "selected autoregressive order",
        "labelled training events", "labelled test events", "test AUC of the proposed model in the fold",
        "test AUC of the logistic regression on the fundamentals",
        "test AUC of the logistic regression on price history"]),
    "walk_forward_pools": ("one pool of walk-forward test blocks: all folds, the folds whose test block "
                           "ends before the pool date (Config.source_change), and the remaining folds", [
        "pool", "AUC of the proposed model on the primary basis ({primary})",
        "its 95 percent block-bootstrap interval", "AUC of the logistic regression on the fundamentals, "
        "same basis", "its 95 percent block-bootstrap interval", "test events in the pool"]),
    "sensitivity": ("one specification that differs from the main one in a single element: each threshold "
                    "of the grid, d fixed at 1, the two alternative horizons, and the hold-out interval of "
                    "the main specification at other block lengths", [
        "specification", "test events", "test AUC of the proposed model",
        "95 percent block-bootstrap interval (pointwise)",
        "Bonferroni interval over the thresholds of the grid (threshold rows only, n/a elsewhere)"]),
    "adf_by_d": ("one candidate order d of the fractional difference, training rows", [
        "d", "augmented Dickey-Fuller statistic", "p-value", "lags chosen by the Akaike criterion",
        "observations used by the test", "mark: the word selected in the row of the chosen order, "
        "empty otherwise"]),
    "ar_order": ("one candidate autoregressive order, common training sample", [
        "order p", "Schwarz criterion (BIC)", "mark: the word selected in the row of the chosen order, "
        "empty otherwise"]),
    "cv_grid": ("one combination of the grid of the forest on the fundamentals, main specification, "
                "in the order of the grid (most regularised first)", [
        "maximum depth", "minimum leaf size", "regressors tried at each split, in plain words",
        "weighted log-loss, mean over the validation folds", "out-of-fold AUC on the primary basis "
        "({primary})", "rank by the log-loss (1 is the selected combination; ties go to the earlier row)"]),
    "selection_by_fold": ("one validation fold of the main specification, numbered from 1 in time order", [
        "fold", "regressors selected in the fold", "share of the regressors with a negative mean "
        "permutation importance, in percent with one decimal",
        "AUC on the validation block of the fold before the selection (one fit, one version)",
        "AUC on the same block after the selection"]),
    "covariate_shift_top": ("one of the ten regressors with the largest share of test rows outside the "
                            "range of the training rows, largest first", [
        "regressor", "share of the test rows outside the training range, in percent with one decimal",
        "share of the test events outside the range of the training events, in percent with one decimal",
        "two-sample Kolmogorov-Smirnov statistic between training and test rows"]),
    "placebo": ("one model with a non-constant score in the placebo stage (synthetic price paths that are "
                "independent of the fundamentals by construction; the main specification and the "
                "walk-forward are run on each path), the proposed model first; the base-rate row is "
                "left out and the last row, All, adds the rows above", [
        "model", "information set",
        "nominal 95 percent block-bootstrap intervals of the AUC: one per path for each of the hold-out "
        "test, the walk-forward within folds and the walk-forward pooled across folds",
        "intervals that exclude 0.5"]),
}


def _cell(v, kind: str) -> str:
    """A number formatted exactly as the macros are; an undefined value prints n/a."""
    text = _fmt(v, kind)[0]
    return TEX_NA if text == NA else text


def _interval_cell(lo, hi, kind: str = "f3") -> str:
    a, b = _cell(lo, kind), _cell(hi, kind)
    return TEX_NA if TEX_NA in (a, b) else f"[{a}, {b}]"


def _label_cell(s) -> str:
    """Plain text for a table cell: no underscore, percent sign or ampersand."""
    return str(s).replace("_", " ").replace("%", " percent").replace("&", "and").strip()


def tex_tables(res: dict) -> dict:
    """Body rows of the manuscript tables: name -> rows, each row a list of cell texts. The
    columns are described in TEX_TABLES. A table whose stage did not run has no rows."""
    basis = _get(res, "meta/config/cross_fit_auc")
    pk = primary_keys(basis)
    specs = res.get("specs", {})
    main = specs.get("main") or {}
    wf = specs.get("wf") or {}
    data = res.get("data") or {}
    tau_rows = res.get("tau_table") or []
    out = {}

    out["data_by_year"] = [
        [str(int(r["year"])), _cell(r.get("rows"), "int"), _cell(r.get("weekdays"), "int"),
         _cell(r.get("coverage"), "pct1")]
        for r in data.get("by_year", [])]

    out["events_by_tau"] = [
        [f"{float(r['tau']):g}", _cell(r.get("rate_train"), "f3"), _cell(r.get("rate_test"), "f3"),
         _cell(r.get("rate_gauss"), "f3"), _cell(r.get("n_train"), "int"), _cell(r.get("n_test"), "int"),
         _cell(r.get("ess_train"), "f1"), _cell(r.get("ess_test"), "f1"),
         _cell(r.get("pos_train"), "f3"), _cell(r.get("pos_test"), "f3")] for r in tau_rows]

    lad = res.get("ladder") or {}
    out["ladder"] = [
        [label, _cell(r.get("primary"), "f3"), _interval_cell(r.get("primary_lo"), r.get("primary_hi")),
         _cell(r.get("n"), "int"), _cell(r.get("secondary"), "f3") if key in CROSS_FIT_RUNGS else TEX_NA]
        for key, _, label in LADDER for r in [lad.get(key)] if r]

    models = main.get("models") or {}

    def bench(m):
        t = (models.get(m) or {}).get("test", {})
        return [MODEL_LABEL[m], INFO_SET[m], _cell(t.get("auc"), "f3"),
                _interval_cell(t.get("auc_lo"), t.get("auc_hi")), _cell(t.get("d_auc"), "f3"),
                _interval_cell(t.get("d_auc_lo"), t.get("d_auc_hi")), _cell(t.get("acc"), "f3"),
                _cell(t.get("logloss"), "f3"), _cell(t.get("brier"), "f3"), _cell(t.get("n"), "int")]

    present = [m for m in MODEL_TAG if m in models]              # the proposed model comes first
    out["benchmarks_holdout"] = [bench(m) for m in present if m not in APPENDIX]
    out["benchmarks_holdout_appendix"] = [bench(m) for m in present if m in APPENDIX]

    out["walk_forward_folds"] = [
        [_cell(f.get("fold"), "int"), _cell(f.get("boundary_date"), "date"),
         _cell(f.get("test_end_date"), "date"), _cell(f.get("d"), "f2"), _cell(f.get("p"), "int"),
         _cell(f.get("n_train"), "int"), _cell(f.get("n_test"), "int"), _cell(f.get("auc_test"), "f3"),
         _cell(f.get("auc_test_logit_F"), "f3"), _cell(f.get("auc_test_logit_P"), "f3")]
        for f in wf.get("folds", [])]

    change = _get(res, "meta/config/source_change")
    year = pd.Timestamp(change).year if change else None
    pools = [("pooled", "All folds"),
             ("pooled_pre2024", f"Folds that end before {year}" if year else "Folds that end before the pool date"),
             ("pooled_2024on", f"Folds that end in {year} or later" if year else "Folds that end on the pool date or later")]
    rows = []
    for key, label in pools:
        p = wf.get(key)
        if p is None:
            continue
        cells = [label]
        for m in ("proposed", "logit_F"):
            t = ((p.get("models") or {}).get(m) or {}).get("test", {})
            cells += [_cell(t.get(pk["auc"]), "f3"), _interval_cell(t.get(pk["lo"]), t.get(pk["hi"]))]
        rows.append(cells + [_cell(p.get("n"), "int")])
    out["walk_forward_pools"] = rows

    rows = [[f"Threshold {float(r['tau']):g}", _cell(r.get("n_test"), "int"), _cell(r.get("auc_test"), "f3"),
             _interval_cell(r.get("auc_lo"), r.get("auc_hi")),
             _interval_cell(r.get("auc_lo_bonf"), r.get("auc_hi_bonf"))] for r in tau_rows]
    for key in SENS_TAG:
        s = specs.get(key)
        if s:
            t = s.get("models", {}).get("proposed", {}).get("test", {})
            label = f"d fixed at {float(s['d']):g}" if key == "sens_d1" else f"Horizon of {int(s['h'])} rows"
            rows.append([label, _cell(s["events"]["test"]["n"], "int"), _cell(t.get("auc"), "f3"),
                         _interval_cell(t.get("auc_lo"), t.get("auc_hi")), TEX_NA])
    t = (models.get("proposed") or {}).get("test", {})
    for L, b in sorted(((main.get("boot") or {}).get("sens") or {}).items(), key=lambda kv: int(kv[0])):
        rows.append([f"Block length of {int(L)} rows", _cell(t.get("n"), "int"), _cell(t.get("auc"), "f3"),
                     _interval_cell(b.get("lo"), b.get("hi")), TEX_NA])
    out["sensitivity"] = rows

    out["adf_by_d"] = [
        [_cell(r.get("d"), "f2"), _cell(r.get("stat"), "f2"), _cell(r.get("pvalue"), "p"),
         _cell(r.get("usedlag"), "int"), _cell(r.get("nobs"), "int"), "selected" if r.get("selected") else ""]
        for r in _get(res, "fd/adf") or []]
    out["ar_order"] = [[_cell(r.get("p"), "int"), _cell(r.get("bic"), "f2"), "selected" if r.get("selected") else ""]
                       for r in _get(res, "ar/bic") or []]

    rows = []
    cv = main.get("_cv")
    if cv is not None:
        col = "auc_oof_strat" if basis == "stratified" else "auc_oof_pooled"
        for _, r in cv[cv["model"] == "rf_F"].iterrows():
            try:
                rule = plain_max_features(r["max_features"])
            except (TypeError, ValueError):
                rule = TEX_NA
            rows.append([_cell(r["max_depth"], "int"), _cell(r["min_samples_leaf"], "int"), rule,
                         _cell(r["logloss_mean"], "f3"), _cell(r[col], "f3"), _cell(r["rank"], "int")])
    out["cv_grid"] = rows

    sel = main.get("selection") or {}

    def at(key, f):
        values = sel.get(key) or []
        return values[f] if f < len(values) else None

    out["selection_by_fold"] = [
        [str(f + 1), _cell(at("n_selected", f), "int"), _cell(at("neg_share", f), "pct1"),
         _cell(at("val_auc_pre", f), "f3"), _cell(at("val_auc_post", f), "f3")]
        for f in range(len(sel.get("n_selected") or []))]

    rows = []
    shift = main.get("_shift")
    if shift is not None and len(shift):
        top = shift.sort_values("share_test_outside", ascending=False, kind="stable").head(10)
        rows = [[_label_cell(r["label"]), _cell(r["share_test_outside"], "pct1"),
                 _cell(r["share_test_events_outside"], "pct1"), _cell(r["ks_stat"], "f3")]
                for _, r in top.iterrows()]
    out["covariate_shift_top"] = rows

    rows = []
    placebo = res.get("placebo") or {}
    by_model = placebo.get("by_model") or {}
    if by_model and placebo.get("total"):
        rows = [[MODEL_LABEL[m], INFO_SET[m], _cell(c.get("n"), "int"), _cell(c.get("excl"), "int")]
                for m in MODEL_TAG for c in [by_model.get(m)] if c]
        rows.append(["All", "All", _cell(placebo["total"].get("n"), "int"),
                     _cell(placebo["total"].get("excl"), "int")])
    out["placebo"] = rows
    return out


def lint_tables_tex(folder) -> dict:
    """Check every table body in the folder: ASCII only, every row ends with the row end of
    LaTeX, the same number of cells in every row, and no underscore, percent sign or ampersand
    inside a cell. Returns name -> (rows, cells per row)."""
    out = {}
    for path in sorted(Path(folder).glob("*.tex")):
        try:
            lines = path.read_bytes().decode("ascii").splitlines()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path.name} holds a character outside ASCII: {exc}") from exc
        if not lines:
            raise ValueError(f"{path.name} has no row")
        widths = set()
        for i, line in enumerate(lines, 1):
            if not line.endswith(" \\\\"):
                raise ValueError(f"{path.name}, row {i}: the row does not end with the LaTeX row end")
            cells = line[:-3].split(" & ")
            widths.add(len(cells))
            for c in cells:
                if any(ch in c for ch in "_%&") or "\\\\" in c or c != c.strip():
                    raise ValueError(f"{path.name}, row {i}: cell {c!r} holds an underscore, a percent "
                                     "sign, an ampersand, a row end or outer blanks")
        if len(widths) != 1:
            raise ValueError(f"{path.name}: rows have {sorted(widths)} cells, expected one number")
        out[path.stem] = (len(lines), widths.pop())
    return out


def tex_index(res: dict, written: dict) -> str:
    """INDEX.md of the table bodies: conventions and the columns of every file."""
    basis = _get(res, "meta/config/cross_fit_auc")
    words = {"primary": BASIS_WORDS.get(basis, str(basis)),
             "secondary": BASIS_WORDS.get("pooled" if basis == "stratified" else "stratified")}
    lines = [
        "# Table bodies for the manuscript", "",
        f"Run {_get(res, 'meta/run_id')}, mode {_get(res, 'meta/mode')}.", "",
        "Each .tex file holds ONLY the body rows of a booktabs tabular: cells separated by ` & `, every "
        "row ended by ` \\\\`, no rule, no header and no environment. Captions, headers and rules stay in "
        "the manuscript.", "",
        "Numbers are formatted exactly as in results_macros.tex: decimal point; AUC, rates and shares of a "
        "class with three decimals; percentages with one decimal and without the percent sign; p-values "
        "with three decimals and `\\ensuremath{<}0.001` below 0.001; a negative number as `\\ensuremath{-}` "
        "followed by its absolute value; counts as integers; dates as day, month in words and year; "
        "intervals as `[lo, hi]`; an undefined cell prints `n/a`. Labels are English and ASCII.", "",
        f"Primary basis of an AUC that combines the scores of several fits: {basis} ({words['primary']}). "
        f"The other basis is {words['secondary']}. Differences are the proposed model minus the model of "
        "the row.", "",
        "Use in LaTeX. With the LaTeX releases from 2020 on, `\\input{file}` placed directly before a rule "
        "stops with `Misplaced \\noalign`, because LaTeX runs its file hooks after the last row. The "
        "primitive works (tested with TeX Live 2025): "
        "`\\makeatletter\\newcommand{\\tablebody}[1]{\\@@input generated/tables_tex/#1.tex }\\makeatother` "
        "and then `\\tablebody{ladder}` before the closing rule. A flattened single file, in which the "
        "rows are pasted in place of `\\input{...}`, compiles as it is.", ""]
    for name, (what, cols) in TEX_TABLES.items():
        if name in written:
            n_rows, n_cells = written[name]
            state = f"{n_rows} row{'' if n_rows == 1 else 's'} of {n_cells} cells in this run"
        else:
            state = "not written in this run (its stage did not run or has no row)"
        lines += [f"## {name}.tex", "", f"Each row is {what}; {state}.", ""]
        lines += [f"{i}. {c.format(**words)}" for i, c in enumerate(cols, 1)] + [""]
    return "\n".join(lines)


def write_tables_tex(out_dir, res: dict) -> dict:
    """Write tables_tex/<name>.tex (body rows only) and INDEX.md, then lint the folder. Returns
    name -> (rows, cells per row) of the files written."""
    folder = Path(out_dir) / "tables_tex"
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in tex_tables(res).items():
        if rows:
            text = "".join(" & ".join(row) + " \\\\\n" for row in rows)
            tmp = folder / f"{name}.tex.tmp"
            tmp.write_text(text, encoding="ascii")
            os.replace(tmp, folder / f"{name}.tex")
    written = lint_tables_tex(folder)
    (folder / "INDEX.md").write_text(tex_index(res, written), encoding="ascii")
    return written


# --------------------------------------------------------------------------- figures

# A figure is known by its key; its files are fig_<key>.pdf, fig_<key>.eps and a PNG preview.
# The code holds no figure number: the manuscript build numbers the figures by order of first
# use. (The pipeline diagram, fig_pipeline, is drawn on the LaTeX side.)
FIG_SIZE_MM = {"prices": (119, 80), "continuous": (119, 60), "fundamentals": (119, 120),
               "acf": (119, 110), "residuals": (119, 95), "events": (119, 55), "roc": (84, 84),
               "selection": (119, 150), "auc": (119, 140)}
# Figures that draw per-observation series derived from the proprietary price. Those artists
# are rasterised (a vector line would embed every data point of the series).
FIG_PRIVATE = ("prices", "continuous", "residuals")
RASTER_Z = 1.3        # artists at or below this zorder are rasterised with the axes background;
PRIVATE_Z = 1.2       # it stays below 1.5, the zorder of the axis ticks and labels (kept as vectors)
INK, DARK, MID, LIGHT = "0.0", "0.35", "0.5", "0.85"
# Lines use INK, DARK and MID. LIGHT is a fill only: its contrast against white paper is too low.
LINE_STYLES = [(INK, "-"), (DARK, "--"), (MID, "-."), (INK, ":")]
RC = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
      "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8,
      "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
      "text.usetex": False, "axes.linewidth": 0.6, "lines.linewidth": 0.9, "lines.markersize": 3.5,
      "hatch.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
      "axes.grid": False, "legend.frameon": False, "legend.framealpha": 1.0,
      "figure.constrained_layout.use": True, "savefig.bbox": "standard",
      "savefig.transparent": False, "figure.facecolor": "white", "savefig.facecolor": "white",
      "savefig.dpi": 600, "axes.unicode_minus": False, "xtick.major.width": 0.6,
      "ytick.major.width": 0.6, "legend.handlelength": 2.4, "legend.borderaxespad": 0.2}


def set_style() -> dict:
    """Journal style: Arial 8 pt, greys, no transparency. Falls back to DejaVu Sans."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    font = "Arial"
    try:
        path = font_manager.findfont(font, fallback_to_default=False)
    except Exception:
        font = "DejaVu Sans"
        path = font_manager.findfont(font)
    rc = dict(RC)
    rc["font.sans-serif"] = [font] + [f for f in RC["font.sans-serif"] if f != font]
    rc.update({"mathtext.fontset": "custom", "mathtext.rm": font, "mathtext.it": font + ":italic",
               "mathtext.bf": font + ":bold"})
    matplotlib.rcParams.update(rc)
    return {"font": font, "file": Path(path).name, "path": str(path),
            "ttc": str(path).lower().endswith(".ttc")}


class _Data:
    """Persisted outputs of a run, loaded on demand."""

    def __init__(self, out_dir):
        self.out = Path(out_dir)
        path = self.out / "results.json"
        if not path.exists():
            raise FileNotFoundError("results.json is missing: run the pipeline before the figures")
        self.res = json.loads(path.read_text(encoding="utf-8"))
        self._cache = {}

    def csv(self, rel: str, **kw) -> pd.DataFrame:
        if rel not in self._cache:
            path = self.out / rel
            if not path.exists():
                raise FileNotFoundError(f"{rel} is missing: run the pipeline before the figures")
            self._cache[rel] = pd.read_csv(path, **kw)
        return self._cache[rel]


def _new(key, w_mm, nrows=1, ncols=1, **kw):
    import matplotlib.pyplot as plt
    w0, h = FIG_SIZE_MM[key]
    w = w_mm if w0 == 119 else w0
    fig, axes = plt.subplots(nrows, ncols, figsize=(w / 25.4, h / 25.4), **kw)
    for ax in np.atleast_1d(axes).ravel():
        # An edge colour of 'none' is written as a fully transparent stroke. Use an opaque
        # colour with zero width instead, so that no transparency state reaches the PDF.
        ax.patch.set_edgecolor("white")
    return fig, axes


def _letter(ax, s, x=0.02, y=0.97, ha="left", va="top"):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha=ha, va=va)


def _private(ax, raster) -> float:
    """zorder for an artist that draws a per-observation series derived from the proprietary
    price. With raster on, the axes rasterise everything at or below RASTER_Z together with
    their opaque background, so the series is not embedded as vector points and the image has
    no alpha channel. (A line rasterised on its own has one: the PDF stores it as a soft mask,
    the EPS format cannot, and the two files would differ.)"""
    if raster:
        ax.set_rasterization_zorder(RASTER_Z)
    return PRIVATE_Z


def _headroom(ax, frac):
    """Extend the y range upward so that panel letters and legends do not cover the data."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + frac * (hi - lo))


def _years(ax, step=1):
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator(step))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def _f(v) -> float:
    return float("nan") if v is None else float(v)


def _stems(ax, g, stat, label):
    band = 1.96 / math.sqrt(float(g["n"].iloc[0]))
    ax.vlines(g["lag"], 0, g[stat], color=INK, lw=0.9)
    ax.axhline(0, color=INK, lw=0.6)
    for sign in (1, -1):
        ax.axhline(sign * band, color=DARK, lw=0.6, ls="--")
    ax.set_ylim(min(-0.25, 1.15 * float(g[stat].min())), max(0.25, 1.15 * float(g[stat].max())))
    ax.text(0.98, 0.95, label, transform=ax.transAxes, ha="right", va="top")


def _dots(ax, labels, est, lo, hi):
    """Horizontal dot plot of estimates with interval whiskers; dashed reference at 0.5."""
    est, lo, hi = (np.array([_f(v) for v in a]) for a in (est, lo, hi))
    y = np.arange(len(labels))[::-1]
    err = np.vstack([est - lo, hi - est])
    err = np.clip(np.where(np.isfinite(err), err, 0.0), 0.0, None)
    ok = np.isfinite(est)
    ax.errorbar(est[ok], y[ok], xerr=err[:, ok], fmt="o", color=INK, ms=3.5, elinewidth=0.9, capsize=2)
    ax.axvline(0.5, color=DARK, lw=0.6, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    return float(np.nanmin(np.r_[lo[ok], est[ok], 0.45])) if ok.any() else 0.45


def _roc(y, s):
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp, fp = np.cumsum(y)[last], np.cumsum(1 - y)[last]
    return np.r_[0.0, fp / max(fp[-1], 1)], np.r_[0.0, tp / max(tp[-1], 1)]


def _roc_within(y, s, g):
    """ROC curve for scores that come from several fits: the vertical average of the ROC curves
    of the folds g, each weighted by its number of pairs of a positive and a negative event.
    The area under it is the within-fold AUC, inference.auc(y, s, g). A fold with a single
    class has no curve and no weight. Returns (fpr, tpr), or None when no fold has both classes.

    The curve is evaluated on the union of the breakpoints of the fold curves, with two points
    at each of them (the lower and the upper limit, for vertical steps), so every fold curve
    is linear between neighbouring points and the average is exact."""
    curves, weights = [], []
    for k in np.unique(g):
        m = g == k
        n1 = float(y[m].sum())
        n0 = float(m.sum()) - n1
        if n1 > 0 and n0 > 0:
            curves.append(_roc(y[m], s[m]))
            weights.append(n1 * n0)
    if not curves:
        return None
    grid = np.unique(np.concatenate([f for f, _ in curves]))
    lo, hi = np.zeros(len(grid)), np.zeros(len(grid))
    for w, (f, t) in zip(np.array(weights) / np.sum(weights), curves):
        a = np.searchsorted(f, grid, side="left")           # first point at or right of the grid value
        b = np.searchsorted(f, grid, side="right") - 1      # last point at or left of it
        on = f[a] == grid                                   # the grid value is a breakpoint of this fold
        share = np.where(on, 0.0, (grid - f[b]) / np.where(on, 1.0, f[a] - f[b]))
        between = t[b] + (t[a] - t[b]) * share
        lo += w * np.where(on, t[a], between)
        hi += w * np.where(on, t[b], between)
    return np.repeat(grid, 2), np.column_stack([lo, hi]).ravel()


def _panels(*pairs) -> list[dict]:
    """Panel descriptions for the figure manifest: (letter, text) pairs; a figure with one
    panel uses an empty letter."""
    return [{"panel": letter, "description": text} for letter, text in pairs]


def fig_prices(D, w_mm, raster):
    s = D.csv("predictions/series_daily.csv", parse_dates=["date"])
    fig, (a, b) = _new("prices", w_mm, 2, 1, sharex=True)
    a.plot(s["date"], s["raw"], color=INK, lw=0.9, zorder=_private(a, raster))
    for d in s.loc[s["roll"] == 1, "date"]:
        a.axvline(d, color=DARK, lw=0.6, ls=":")
    a.set_ylabel("A+1 forward price\n(BRL/MWh)")           # two lines: the panel is short
    b.plot(s["date"], s["spot"], color=INK, lw=0.9)
    b.set_ylabel("Spot price, PLD\n(BRL/MWh)")
    _years(b)
    for ax, letter in ((a, "a"), (b, "b")):
        _headroom(ax, 0.12)
        _letter(ax, letter)
    return fig, _panels(
        ("a", "Quoted price of the year-ahead (A+1) forward contract on the rows of the matrix; dotted "
              "vertical lines at the first row of each calendar year, the contract roll"),
        ("b", "Quoted spot price (PLD) on the same rows"))


def fig_continuous(D, w_mm, raster):
    s = D.csv("predictions/series_daily.csv", parse_dates=["date"])
    fig, ax = _new("continuous", w_mm)
    z = _private(ax, raster)
    ax.plot(s["date"], s["raw"], color=DARK, ls="--", lw=0.9, label="Raw quoted price", zorder=z)
    ax.plot(s["date"], s["continuous"], color=INK, ls="-", lw=0.9, label="Continuous series", zorder=z)
    ax.axvline(pd.Timestamp(D.res["data"]["split_date"]), color=INK, lw=0.6, ls="--")
    marks = [f["boundary_date"] for f in D.res.get("specs", {}).get("wf", {}).get("folds", [])]
    if marks:
        ax.plot(pd.to_datetime(marks), [0.0] * len(marks), ls="", marker="|", ms=8, mew=0.9, color=INK,
                transform=ax.get_xaxis_transform(), clip_on=False)
    ax.set_ylabel("A+1 forward price (BRL/MWh)")
    ax.legend(loc="best")
    _years(ax)
    return fig, _panels(
        ("", "Raw quoted A+1 price (dashed) and continuous roll-adjusted series (solid); dashed vertical "
             "line at the first test row; ticks on the lower axis at the walk-forward boundaries"))


def fig_fundamentals(D, w_mm, raster):
    f = D.csv("predictions/fundamentals_daily.csv", parse_dates=["date"])
    ym = (f["date"].dt.year * 100 + f["date"].dt.month).to_numpy()
    g = f.drop(columns="date").groupby(ym).mean()          # monthly means of the matrix rows
    x = pd.to_datetime([f"{k // 100}-{k % 100:02d}-15" for k in g.index])
    fig, axes = _new("fundamentals", w_mm, 2, 2, sharex=True)
    panels = [("ena", "Natural inflow energy (GW avg)"), ("ear", "Stored energy (GW month)"),
              ("carga", "Load (GW avg)"), ("intercambio", "Interchange (GW avg)")]
    for ax, (kind, ylabel), letter in zip(axes.ravel(), panels, "abcd"):
        cols = [c for c in g.columns if c.startswith(kind + "_")]
        for c, (grey, ls) in zip(cols, LINE_STYLES):
            name = c.split("_", 1)[1]
            name = name.replace("_", "-") if kind == "intercambio" else ("SE/CO" if name == "SE" else name)
            ax.plot(x, g[c] / 1000.0, color=grey, ls=ls, lw=0.9, label=name)
        _headroom(ax, 0.38)                                 # room for the legend rows
        ax.set_ylabel(ylabel)
        if letter in "ad":                                  # a: regions (also b and c), d: flows
            ax.legend(loc="upper right", ncol=2, columnspacing=1.0, handlelength=2.2, handletextpad=0.4,
                      labelspacing=0.3)
        _letter(ax, letter)
    for ax in axes[-1]:
        _years(ax, 2)
    return fig, _panels(
        ("a", "Natural inflow energy by subsystem, monthly means of the rows of the matrix"),
        ("b", "Stored energy by subsystem, monthly means"),
        ("c", "Load by subsystem, monthly means"),
        ("d", "Interchange by pair of subsystems, monthly means"))


def fig_acf(D, w_mm, raster):
    t = D.csv("tables/acf_pacf.csv")
    fig, axes = _new("acf", w_mm, 3, 2, sharex=True)
    names = [("log_level", "Log level", "the log of the continuous series"),
             ("frac_diff", "Fractional difference", "the fractional difference of the log series"),
             ("first_diff", "First difference", "the first difference of the log series")]
    letters = iter("abcdef")
    panels = []
    for r, (key, label, what) in enumerate(names):
        g = t[t["series"] == key]
        for c, stat in enumerate(("acf", "pacf")):
            letter = next(letters)
            _stems(axes[r, c], g, stat, label)
            axes[r, c].set_ylabel("ACF" if c == 0 else "PACF")
            _letter(axes[r, c], letter, y=0.04, va="bottom")          # clear of the first stems
            panels.append((letter, f"{'Autocorrelation' if c == 0 else 'Partial autocorrelation'} of "
                                   f"{what}, training rows; dashed lines at plus and minus 1.96 over the "
                                   "square root of the number of rows"))
    for ax in axes[-1]:
        ax.set_xlabel("Lag (trading rows)")
    return fig, _panels(*panels)


def fig_residuals(D, w_mm, raster):
    from scipy.stats import norm
    s = D.csv("predictions/series_daily.csv", parse_dates=["date"])
    t = D.csv("tables/acf_pacf.csv")
    R = D.res["resid"]
    fig, axes = _new("residuals", w_mm, 2, 2)
    a, b, c, d = axes.ravel()
    ok = s["resid"].notna()
    a.plot(s.loc[ok, "date"], s.loc[ok, "resid"], color=INK, lw=0.6, zorder=_private(a, raster))
    for v in (R["clip_lo"], R["clip_hi"]):
        a.axhline(v, color=DARK, lw=0.6, ls="--")
    a.axvline(pd.Timestamp(D.res["data"]["split_date"]), color=INK, lw=0.6, ls=":")
    a.set_ylabel("AR residual")
    _headroom(a, 0.12)
    _years(a, 2)
    tr = s.loc[ok & (s["segment"] == "train"), "resid"].to_numpy()
    zq = np.sort((tr - R["raw_mean"]) / R["raw_sd"])
    q = norm.ppf((np.arange(1, len(zq) + 1) - 0.5) / len(zq))
    b.plot(q, zq, ls="", marker="o", ms=2.2, mfc="white", mec=INK, mew=0.5, zorder=_private(b, raster))
    b.plot([q[0], q[-1]], [q[0], q[-1]], color=DARK, lw=0.6, ls="--")
    b.set_xlabel("Normal quantile")
    b.set_ylabel("Residual quantile\n(training s.d.)")     # two lines: the panel is short
    for ax, key, label in ((c, "resid", "Residual"), (d, "resid_sq", "Squared residual")):
        _stems(ax, t[t["series"] == key], "acf", label)
        ax.set_xlabel("Lag (trading rows)")
        ax.set_ylabel("ACF")
    for ax, letter in zip((a, b, c, d), "abcd"):
        _letter(ax, letter)
    return fig, _panels(
        ("a", "Residual of the autoregressive filter over time; dashed lines at the winsorising bounds, "
              "dotted vertical line at the first test row"),
        ("b", "Quantiles of the training residuals, in training standard deviations, against normal "
              "quantiles; dashed 45 degree line"),
        ("c", "Autocorrelation of the training residuals"),
        ("d", "Autocorrelation of the squared training residuals"))


def fig_events(D, w_mm, raster):
    t = D.csv("tables/tau_sensitivity.csv")
    fig, (a, b) = _new("events", w_mm, 1, 2)
    x = np.arange(len(t))
    width, gap = 0.34, 0.03
    for ax, stem, ylabel in ((a, "rate", "Events per eligible row"), (b, "ess", "Effective sample size")):
        ax.bar(x - width / 2 - gap, t[f"{stem}_train"], width, color=DARK, edgecolor=INK, lw=0.6,
               label="Training")
        ax.bar(x + width / 2 + gap, t[f"{stem}_test"], width, color="white", edgecolor=INK, hatch="////",
               lw=0.6, label="Test")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{v:g}" for v in t["tau"]])
        ax.set_xlabel("Threshold (residual s.d.)")
        ax.set_ylabel(ylabel)
    if t["rate_gauss"].notna().any():
        a.plot(x, t["rate_gauss"], ls="", marker="D", ms=3.5, mfc="white", mec=INK, mew=0.8,
               label="Gaussian white noise")
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3)
    _letter(a, "a", x=0.98, ha="right")
    _letter(b, "b", x=0.98, ha="right")
    return fig, _panels(
        ("a", "Events per eligible row by threshold, training rows (filled bars) and test rows (hatched "
              "bars); diamonds: the same filter applied to Gaussian white noise"),
        ("b", "Effective sample size by threshold, training and test events"))


def fig_roc(D, w_mm, raster):
    e = D.csv("predictions/events_main.csv")
    fig, ax = _new("roc", w_mm)
    tr, te = e[e["segment"] == "train"], e[e["segment"] == "test"]
    # The validation scores come from K fits. On the stratified basis the curve is the average
    # of the fold curves, whose area is the within-fold AUC (_roc_within); on the pooled basis
    # the out-of-fold scores of all folds are ranked together.
    basis = D.res.get("meta", {}).get("config", {}).get("cross_fit_auc")
    within = basis == "stratified" and "fold" in e
    curves = [("Training, apparent", tr, "s_proposed", False),
              ("Validation, before selection", tr, "p_oof_pre", within),
              ("Validation, after selection", tr, "p_oof_post", within), ("Test", te, "s_proposed", False)]
    for (label, g, col, by_fold), (grey, ls) in zip(curves, LINE_STYLES):
        if col in g and g[col].notna().all() and g["y"].nunique() == 2:
            y, s = g["y"].to_numpy(dtype=float), g[col].to_numpy(dtype=float)
            xy = _roc_within(y, s, g["fold"].to_numpy()) if by_fold else _roc(y, s)
            if xy is not None:
                ax.plot(xy[0], xy[1], color=grey, ls=ls, lw=0.9, label=label)
    ax.plot([0, 1], [0, 1], color=MID, lw=0.6)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    how = ("average of the ROC curves of the validation folds, each weighted by its number of pairs of a "
           "positive and a negative event, so that the area under the curve is the within-fold AUC"
           if within else "ROC curve of the out-of-fold scores of all folds ranked together (pooled)")
    return fig, _panels(
        ("", "ROC curves of the proposed model: training events (apparent), validation before and after "
             f"the selection of regressors ({how}) and test events; the thin solid line is the diagonal"))


def fig_selection(D, w_mm, raster):
    from matplotlib.patches import Patch
    m = D.csv("tables/mda_by_fold.csv")
    m = m[m["spec"] == "main"]
    folds = sorted(m["fold"].unique())
    n_pan = len(folds) + 1
    fig, axes = _new("selection", w_mm, math.ceil(n_pan / 2), 2)
    axes = np.atleast_1d(axes).ravel()
    err = {"elinewidth": 0.6, "capsize": 1.5, "ecolor": INK}
    for i, f in enumerate(folds):
        ax = axes[i]
        g = m[(m["fold"] == f) & m["mda_mean"].notna()].nlargest(8, "mda_mean").iloc[::-1]
        y = np.arange(len(g))
        val, sd = g["mda_mean"].to_numpy(), g["mda_sd"].to_numpy()
        sel = g["selected"].to_numpy(dtype=bool)
        if sel.any():
            ax.barh(y[sel], val[sel], xerr=sd[sel], height=0.6, color=LIGHT, edgecolor=INK, hatch="////",
                    lw=0.6, error_kw=err)
        if (~sel).any():
            ax.barh(y[~sel], val[~sel], xerr=sd[~sel], height=0.6, color="white", edgecolor=INK, lw=0.6,
                    error_kw=err)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(g["label"])
        ax.set_xlabel("Importance (AUC)")
        _letter(ax, "abcdefghijkl"[i], x=0.98, y=0.04, ha="right", va="bottom")
    ax = axes[len(folds)]
    count = m.groupby("label")["selected"].sum().sort_index().sort_values(kind="stable")
    top = count[count > 0].tail(8)
    ax.barh(np.arange(len(top)), top.to_numpy(), height=0.6, color=DARK, edgecolor=INK, lw=0.6)
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels(top.index)
    ax.set_xticks(np.arange(0, len(folds) + 1))
    ax.set_xlabel("Folds selecting")
    _letter(ax, "abcdefghijkl"[len(folds)], x=0.98, y=0.04, ha="right", va="bottom")
    fig.legend(handles=[Patch(facecolor=LIGHT, edgecolor=INK, hatch="////", lw=0.6, label="Selected"),
                        Patch(facecolor="white", edgecolor=INK, lw=0.6, label="Not selected")],
               loc="outside upper center", ncol=2)
    for ax in axes[n_pan:]:
        ax.set_visible(False)
    letters = "abcdefghijkl"
    return fig, _panels(
        *[(letters[i], f"Validation fold {i + 1} of the main specification: the eight regressors with the "
                       "largest mean permutation importance (fall in the validation AUC), whiskers of one "
                       "standard deviation across shuffles; hatched bars are selected regressors")
          for i in range(len(folds))],
        (letters[len(folds)], "Number of folds that select each regressor, for the regressors selected most "
                              "often"))


def fig_auc(D, w_mm, raster):
    lad = D.res.get("ladder", {})
    bench = D.csv("tables/benchmarks_holdout.csv")
    tau = D.csv("tables/tau_sensitivity.csv")
    fig, (a, b, c) = _new("auc", w_mm, 3, 1, gridspec_kw={"height_ratios": [7, 9, 6]})
    # Rungs that combine the scores of several fits show the primary basis: results.json names
    # the value and the interval of every rung (ladder_with_primary). An older file without
    # those keys is read by the configured basis.
    basis = D.res.get("meta", {}).get("config", {}).get("cross_fit_auc")
    strat = basis == "stratified"
    rungs = [(k, f"{label}, {BASIS_SHORT[basis]}" if k == "wf" and basis in BASIS_SHORT else label)
             for k, _, label in LADDER if lad.get(k)]

    def value(k, i):
        r = lad[k]
        if "primary" in r:
            return r.get(("primary", "primary_lo", "primary_hi")[i])
        both = strat and r.get("auc_strat") is not None
        return r.get((("auc_strat", "strat_lo", "strat_hi") if both else ("auc", "lo", "hi"))[i])

    low = min(_dots(a, [label for _, label in rungs], *([value(k, i) for k, _ in rungs] for i in range(3))),
              _dots(b, [MODEL_LABEL.get(m, m) for m in bench["model"]], bench["auc"], bench["auc_lo"],
                    bench["auc_hi"]))
    for ax, letter in ((a, "a"), (b, "b")):                # one AUC scale for both panels
        ax.set_xlim(max(0.0, math.floor(low * 10) / 10 - 0.05), 1.02)
        ax.set_xlabel("AUC")
        _letter(ax, letter, x=0.98, y=0.04, ha="right", va="bottom")
    ok = tau["auc_test"].notna()
    est = tau.loc[ok, "auc_test"].to_numpy()
    err = np.vstack([est - tau.loc[ok, "auc_lo"].to_numpy(), tau.loc[ok, "auc_hi"].to_numpy() - est])
    err = np.clip(np.where(np.isfinite(err), err, 0.0), 0.0, None)
    c.errorbar(tau.loc[ok, "tau"], est, yerr=err, fmt="s", color=INK, ms=3.5, elinewidth=0.9, capsize=2)
    c.axhline(0.5, color=DARK, lw=0.6, ls="--")
    c.set_xticks(tau["tau"])
    c.set_xlim(float(tau["tau"].min()) - 0.25, float(tau["tau"].max()) + 0.25)
    c.set_xlabel("Threshold (residual s.d.)")
    c.set_ylabel("Test AUC")
    _letter(c, "c")
    words = BASIS_WORDS.get(basis, str(basis))
    return fig, _panels(
        ("a", "Ladder of AUC values of the main specification with 95 percent block-bootstrap intervals, "
              "from in-sample to out-of-sample. The rungs that combine the scores of several fits (shuffled "
              "K-fold, purged K-fold before and after selection, walk-forward) show the primary basis, "
              f"{words}; the other rungs are scored by one fit"),
        ("b", "Test AUC of every model on the chronological hold-out with 95 percent block-bootstrap "
              "intervals (one fit per model)"),
        ("c", "Test AUC of the proposed model by threshold with pointwise 95 percent intervals"))


# key -> builder; the builder returns the figure and its panel descriptions. The file stem of a
# figure is fig_<key>, which is also the name of its builder.
FIGURES = {"prices": fig_prices, "continuous": fig_continuous, "fundamentals": fig_fundamentals,
           "acf": fig_acf, "residuals": fig_residuals, "events": fig_events, "roc": fig_roc,
           "selection": fig_selection, "auc": fig_auc}


def fig_slug(key: str) -> str:
    """File stem of a figure: a slug that encodes no number."""
    return "fig_" + key


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _stamp(fig, text: str) -> None:
    """Mark a figure built from synthetic data. The layout keeps a strip at the top free, so
    the stamp cannot overprint an axis label (the panels get slightly smaller than in a real
    run, which makes the canvas check below stricter, never weaker)."""
    h_mm = fig.get_size_inches()[1] * 25.4
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(rect=(0, 0, 1, 1 - 2.8 / h_mm))
    fig.text(0.004, 1 - 0.4 / h_mm, text, ha="left", va="top", fontsize=6, color=DARK)


def _off_canvas(fig) -> list[str]:
    """Text or other drawn content that leaves the canvas. The files are saved at the exact
    figure size (no tight bounding box), so anything outside is cut: constrained layout makes
    room for a label across its axes but does not shorten a label that is longer than them."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()                                   # final layout at the figure dpi
    renderer = fig.canvas.get_renderer()
    w, h, tol = fig.bbox.width, fig.bbox.height, fig.dpi / 72.0     # tolerance: one point

    def outside(bb):
        return bb.x0 < -tol or bb.y0 < -tol or bb.x1 > w + tol or bb.y1 > h + tol

    texts = list(fig.texts)
    for ax in fig.axes:
        if ax.get_visible():
            texts += [ax.xaxis.label, ax.yaxis.label, ax.title, *ax.texts]
    bad = [f"text {t.get_text()!r} leaves the canvas" for t in texts
           if t.get_visible() and t.get_text().strip() and outside(t.get_window_extent(renderer))]
    tight = fig.get_tightbbox(renderer)                 # in inches: tick labels, legends, markers
    if not bad and tight is not None and outside(Bbox(tight.get_points() * fig.dpi)):
        bad.append("drawn content (tick labels, a legend or markers) leaves the canvas")
    return bad


def make_figures(out_dir, w_mm: float = 119.0, raster: bool = True) -> dict:
    """Build every figure from persisted files: fig_<key>.pdf and fig_<key>.eps at the exact
    physical size (no tight bounding box) and a PNG preview under the same stem. The names carry
    no number; figures_manifest.json lists, for every figure, its slug, its files, the
    description of each panel and its physical size. Transparency (a warning of the backend or
    an image with a soft mask in the PDF), missing glyphs and content that leaves the canvas
    are treated as errors after all figures are saved: the EPS would differ from the PDF, or
    text would be cut."""
    style = set_style()
    import matplotlib.pyplot as plt
    out = Path(out_dir)
    D = _Data(out)
    fig_dir = out / "figures"
    (fig_dir / "preview").mkdir(parents=True, exist_ok=True)
    demo = D.res.get("meta", {}).get("mode") == "demo"
    basis = D.res.get("meta", {}).get("config", {}).get("cross_fit_auc")
    manifest = {"run_id": D.res.get("meta", {}).get("run_id"), "font": style["font"],
                "cross_fit_auc": basis, "primary_auc_basis": BASIS_WORDS.get(basis),
                "numbering": "none: the manuscript build numbers the figures by order of first use",
                "warnings": [], "figures": []}
    problems = []
    capture = _Capture()
    mpl_log = logging.getLogger("matplotlib")
    mpl_log.addHandler(capture)
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    os.environ["SOURCE_DATE_EPOCH"] = "1767225600"       # fixed file dates: reproducible bytes
    try:
        for key, fn in FIGURES.items():
            name = fig_slug(key)
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                try:
                    fig, panels = fn(D, w_mm, bool(raster))
                except FileNotFoundError as exc:           # an optional stage was not run
                    plt.close("all")
                    LOG.warning("figure %s skipped: %s", name, exc)
                    manifest["figures"].append({"slug": name, "skipped": str(exc)})
                    continue
                if demo:
                    _stamp(fig, "synthetic demo data")
                problems += [f"{name}: {msg}" for msg in _off_canvas(fig)]
                fig.savefig(fig_dir / f"{name}.pdf", dpi=600)
                fig.savefig(fig_dir / f"{name}.eps", dpi=600)
                fig.savefig(fig_dir / "preview" / f"{name}.png", dpi=200)
                size = fig.get_size_inches()
                plt.close(fig)
            if b"/SMask" in (fig_dir / f"{name}.pdf").read_bytes():
                problems.append(f"{name}: the PDF holds an image with a soft mask (transparency)")
            notes = [str(r.message) for r in rec] + capture.messages
            capture.messages = []
            for msg in notes:
                if re.search(r"transparen|[Gg]lyph", msg):
                    problems.append(f"{name}: {msg}")
                else:
                    LOG.warning("figure %s: %s", name, msg)
                    manifest["warnings"].append(f"{name}: {msg}")
            private = key in FIG_PRIVATE
            manifest["figures"].append({
                "slug": name, "files": [f"{name}.pdf", f"{name}.eps", f"preview/{name}.png"],
                "panels": panels, "width_mm": round(size[0] * 25.4, 2),
                "height_mm": round(size[1] * 25.4, 2), "proprietary_series": private,
                "rasterized": bool(raster and private),
                "sha256": {ext: sha256_file(fig_dir / f"{name}.{ext}") for ext in ("pdf", "eps")}})
    finally:
        plt.close("all")
        mpl_log.removeHandler(capture)
        if epoch is None:
            os.environ.pop("SOURCE_DATE_EPOCH", None)
        else:
            os.environ["SOURCE_DATE_EPOCH"] = epoch
    write_json(fig_dir / "figures_manifest.json", manifest)
    if problems:
        raise RuntimeError("figure warnings treated as errors: " + "; ".join(problems))
    return manifest


def write_manifest(out_dir, run_id: str) -> None:
    """SHA-256 of every output of the run (status, logs and the demo input excluded)."""
    out = Path(out_dir)
    skip = ("STATUS", "manifest.json", "demo_matrix")
    files = {}
    for p in sorted(out.rglob("*")):
        if {"_previous", "_failed"} & set(p.relative_to(out).parts):    # earlier generations
            continue
        if p.is_file() and not p.name.startswith(skip) and p.suffix not in (".log", ".tmp"):
            files[p.relative_to(out).as_posix()] = sha256_file(p)
    write_json(out / "manifest.json", {"run_id": run_id, "files": files})
