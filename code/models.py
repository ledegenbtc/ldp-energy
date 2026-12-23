"""Cross-validation loop, proposed model, benchmarks on the same events, the runner for one
specification (estimate on rows below fit_end, evaluate a later block) and the walk-forward.

Scores of every model are stored as columns of the date-indexed event frame, so each score is
keyed by the event it belongs to.
"""
from __future__ import annotations

import logging
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.svm import SVC

import pipeline as pl
from inference import (ALPHA, CONF_LEVEL, auc, block_length, boot_compare, hanley_mcneil_se, mcnemar,
                       min_detectable_auc, nogueira_stability)

LOG = logging.getLogger("pipeline")
NAN = float("nan")
WARN_COUNTS: Counter = Counter()        # warning categories recorded inside the model jobs
_WARN_SEEN: Counter = Counter()

MODELS = ["proposed", "uninformed", "no_change", "logit_F", "logit_P", "ar_rule", "rf_F", "rf_FP",
          "svm_FP"]
PROB = {"proposed", "uninformed", "logit_F", "logit_P", "rf_F", "rf_FP"}   # probability outputs
ZERO_CUT = {"ar_rule", "svm_FP"}        # hard prediction: score above zero (else score >= 0.5)
SCENARIO_BENCH = ("no_change", "logit_F", "logit_P", "ar_rule", "rf_F", "rf_FP")
BENCH_FUND = ("logit_F", "rf_F")        # benchmarks that see the fundamentals only
_INTERNAL = ("seed", "n_estimators", "max_samples", "oob")
_BASE_COLS = ["t0", "t1", "t1_date", "side", "kind", "ret", "y", "vol", "span_days", "segment", "u", "w"]


# --------------------------------------------------------------------------- estimators

class Fitted:
    """A fitted scorer. Scaler parameters come from the fitting sample only."""

    def __init__(self, kind, est=None, mu=None, sd=None, const=None):
        self.kind, self.est, self.mu, self.sd, self.const = kind, est, mu, sd, const

    def score(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.const is not None:
            return np.full(len(X), self.const)
        Z = X if self.mu is None else (X - self.mu) / self.sd
        if self.kind == "svm":
            return self.est.decision_function(Z)
        return self.est.predict_proba(Z)[:, list(self.est.classes_).index(1)]


def fit_model(kind: str, params: dict, X, y, w) -> Fitted:
    """Fit a random forest ('rf'), an L2 logistic regression ('logit') or an RBF SVM ('svm')
    with sample weights. Logit and SVM inputs are standardised by hand with the mean and s.d.
    of the fitting sample (no Pipeline, no metadata routing)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    w = np.asarray(w, dtype=float)
    if len(np.unique(y)) < 2:                          # degenerate sample: constant score
        return Fitted(kind, const=float(2 * y[0] - 1) if kind == "svm" else float(y[0]))
    if kind == "rf":
        est = RandomForestClassifier(
            n_estimators=int(params["n_estimators"]), max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]), max_features=params["max_features"],
            bootstrap=True, max_samples=float(params["max_samples"]),
            oob_score=bool(params.get("oob", False)), n_jobs=1, random_state=int(params["seed"]))
        return Fitted(kind, est.fit(X, y, sample_weight=w))
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    if kind == "logit":
        est = LogisticRegression(C=float(params["C"]), solver="lbfgs", max_iter=5000)
    elif kind == "svm":
        est = SVC(kernel="rbf", C=float(params["C"]), gamma=params["gamma"], probability=False)
    else:
        raise ValueError(f"unknown model kind {kind!r}")
    return Fitted(kind, est.fit(Z, y, sample_weight=w), mu, sd)


def fit_predict(kind, params, Xtr, ytr, wtr, Xte) -> np.ndarray:
    return fit_model(kind, params, Xtr, ytr, wtr).score(Xte)


def pmap(fn, jobs, n_jobs: int) -> list:
    """Run fn(*job) for every job in worker processes; fall back to a serial loop when the
    parallel backend fails."""
    if n_jobs <= 1 or len(jobs) < 2:
        return [fn(*j) for j in jobs]
    try:
        return Parallel(n_jobs=n_jobs)(delayed(fn)(*j) for j in jobs)
    except Exception as exc:
        LOG.warning("parallel backend failed (%s: %s); running serially", type(exc).__name__, exc)
        WARN_COUNTS["ParallelFallback"] += 1
        return [fn(*j) for j in jobs]


def _recorded(rec) -> list:
    """(category, message) pairs of the warnings recorded in a job: a worker process has no log."""
    return [(r.category.__name__, str(r.message)[:160]) for r in rec]


def note_warnings(pairs, context: str) -> None:
    """Count the warnings returned by a job and log the first occurrences with their context."""
    for cat, msg in pairs:
        WARN_COUNTS[cat] += 1
        _WARN_SEEN[(cat, msg)] += 1
        if _WARN_SEEN[(cat, msg)] <= 3:
            LOG.warning("%s in %s: %s", cat, context, msg)


def _cv_job(kind, params, X, y, w, tr, va):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m = fit_model(kind, params, X[tr], y[tr], w[tr])
        s_va, s_tr = m.score(X[va]), m.score(X[tr])
    return s_va, auc(y[tr], s_tr), _recorded(rec)


def _public(params: dict) -> dict:
    return {k: v for k, v in params.items() if k not in _INTERNAL}


def _nanmean(a) -> float:
    a = np.asarray(a, dtype=float)
    return float(a[np.isfinite(a)].mean()) if np.isfinite(a).any() else NAN


def fold_ids(splits, n: int) -> np.ndarray:
    """Validation fold of every event (-1 when an event is in no validation block)."""
    fold = np.full(n, -1)
    for f, (_, va) in enumerate(splits):
        fold[va] = f
    return fold


_CRITERIA = {"logloss": "logloss_mean", "auc_pooled": "auc_oof_pooled", "auc_stratified": "auc_oof_strat"}


def cv_search(kind, grid, X, y, w, splits, n_jobs, criterion="logloss"):
    """Explicit loop over (combination, fold). Fits use the sample weights. The criterion is
    the mean weighted log-loss over folds, or the out-of-fold AUC: 'auc_pooled' ranks the
    out-of-fold scores of all folds together, 'auc_stratified' counts only pairs inside the
    same fold (the scores of different folds come from different fits). Both AUC versions
    are in the table. Ties go to the more regularised combination, which comes first in the
    grid. Returns (best params, table, out-of-fold scores of the best combination)."""
    K = len(splits)
    fold = fold_ids(splits, len(y))
    res = pmap(_cv_job, [(kind, g, X, y, w, tr, va) for g in grid for tr, va in splits], n_jobs)
    rows, oofs = [], []
    for gi, g in enumerate(grid):
        oof = np.full(len(y), NAN)
        ll, a_va, a_tr = [], [], []
        for fi, (tr, va) in enumerate(splits):
            s_va, auc_tr, rec = res[gi * K + fi]
            note_warnings(rec, f"{kind} {_public(g)}, fold {fi}")
            oof[va] = s_va
            a_va.append(auc(y[va], s_va))
            a_tr.append(auc_tr)
            if kind != "svm":
                ll.append(log_loss(y[va], s_va, sample_weight=w[va], labels=[0, 1]))
        oofs.append(oof)
        rows.append({**_public(g), "logloss_mean": float(np.mean(ll)) if ll else NAN,
                     "logloss_sd": float(np.std(ll, ddof=1)) if len(ll) > 1 else NAN,
                     "auc_train_mean": _nanmean(a_tr), "auc_val_mean": _nanmean(a_va),
                     "auc_oof_pooled": auc(y, oof), "auc_oof_strat": auc(y, oof, fold)})
    tab = pd.DataFrame(rows)
    key = (tab["logloss_mean"] if criterion == "logloss" else -tab[_CRITERIA[criterion]]).round(12)
    best = int(key.idxmin()) if key.notna().any() else 0
    tab["rank"] = key.rank(method="min")
    tab["selected"] = tab.index == best
    return dict(grid[best]), tab, oofs[best]


def choose_splits(t0, t1, y, cfg):
    """Purged and embargoed folds with the fallback rule: fewer training events than
    cfg.min_events_full_k, or a validation block with under cfg.min_class_per_block events of a
    class. Returns (splits, K used, fallback applied, usable)."""
    def blocks_ok(splits):
        return all(min(int(y[va].sum()), int(len(va) - y[va].sum())) >= cfg.min_class_per_block
                   for _, va in splits)

    K = cfg.n_splits
    splits = pl.purged_kfold(t0, t1, K, cfg.embargo)
    fallback = len(y) < cfg.min_events_full_k or not blocks_ok(splits)
    if fallback and cfg.n_splits_fallback < K:
        K = cfg.n_splits_fallback
        splits = pl.purged_kfold(t0, t1, K, cfg.embargo)
    usable = all(len(tr) >= 20 and len(np.unique(y[tr])) == 2 for tr, _ in splits)
    return splits, K, bool(fallback), usable


def _fold_job(X, y, w, tr, va, Xall, params, cfg, f) -> dict:
    """One fold of the proposed model, run as one job: forest on the purged training part,
    scores of the validation block, permutation importance in AUC on that block, selection,
    refit on the kept features and its scores. The importance runs with n_jobs=1 inside the
    job (same result for any number of jobs), so that its warnings are recorded as well."""
    k = X.shape[1]
    mean, sd = np.full(k, NAN), np.full(k, NAN)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        m = fit_model("rf", params, X[tr], y[tr], w[tr])
        pre = m.score(X[va])
        n1 = int(y[va].sum())
        if m.est is not None and min(n1, len(va) - n1) >= cfg.min_class_per_block:
            pi = permutation_importance(m.est, X[va], y[va], scoring="roc_auc", n_repeats=cfg.mda_repeats,
                                        random_state=int(cfg.seed + f), sample_weight=w[va], n_jobs=1)
            mean, sd = pi.importances_mean, pi.importances_std
            keep, flag = (mean - sd) > 0, "rule"
            if not keep.any():
                keep = np.zeros(k, dtype=bool)
                keep[np.argsort(-mean, kind="stable")[:cfg.mda_top_fallback]] = True
                flag = "top_fallback"
        else:                                          # AUC undefined or unreliable on this block
            keep, flag = np.ones(k, dtype=bool), "all_kept"
        m2 = fit_model("rf", params, X[tr][:, keep], y[tr], w[tr])
        post, member = m2.score(X[va][:, keep]), m2.score(Xall[:, keep])
    return {"pre": pre, "post": post, "member": member, "keep": keep, "flag": flag, "mean": mean,
            "sd": sd, "warn": _recorded(rec)}


def proposed_model(X, y, w, splits, Xall, params, cfg, expect_logloss=None) -> dict:
    """Per-fold permutation selection and the fold ensemble.

    For each fold: fit the forest on the purged training part with all features, score the
    validation block (out-of-fold scores before selection), compute the permutation importance
    in AUC on that block, keep the features whose mean minus one s.d. over repeats is above
    zero (top cfg.mda_top_fallback by mean if none), refit on the kept features and score the
    same block (scores after selection). The ensemble is the mean of the refitted members.
    X, y, w are the training events; Xall holds every event to be scored.
    """
    n, k = X.shape
    K = len(splits)
    oof_pre, oof_post = np.full(n, NAN), np.full(n, NAN)
    fold = fold_ids(splits, n)
    sel = np.zeros((K, k), dtype=bool)
    mda_mean, mda_sd = np.full((K, k), NAN), np.full((K, k), NAN)
    members, flags, ll = [], [], []
    jobs = [(X, y, w, tr, va, Xall, params, cfg, f) for f, (tr, va) in enumerate(splits)]
    for f, ((tr, va), r) in enumerate(zip(splits, pmap(_fold_job, jobs, cfg.n_jobs))):
        note_warnings(r["warn"], f"proposed model, fold {f}")
        oof_pre[va], oof_post[va] = r["pre"], r["post"]
        ll.append(log_loss(y[va], oof_pre[va], sample_weight=w[va], labels=[0, 1]))
        sel[f], mda_mean[f], mda_sd[f] = r["keep"], r["mean"], r["sd"]
        flags.append(r["flag"])
        members.append(r["member"])
    if expect_logloss is not None and abs(float(np.mean(ll)) - expect_logloss) > 1e-9:
        raise AssertionError(f"out-of-fold log-loss recomputed in the selection stage is "
                             f"{float(np.mean(ll)):.12f}, the tuning table has {expect_logloss:.12f}")
    return {"oof_pre": oof_pre, "oof_post": oof_post, "fold": fold, "sel": sel, "mda_mean": mda_mean,
            "mda_sd": mda_sd, "flags": flags, "members": members, "p_all": np.mean(members, axis=0)}


def selection_summary(sel, mda_mean, flags) -> dict:
    K, k = sel.shape
    cnt = sel.sum(1)
    freq = sel.sum(0)
    pairs = [(a, b) for a in range(K) for b in range(a + 1, K)]
    neg = [float(np.mean(mda_mean[f] < 0)) if np.isfinite(mda_mean[f]).all() else NAN for f in range(K)]
    return {"n_features": int(k), "n_selected": [int(c) for c in cnt], "flags": list(flags),
            "n_selected_min": int(cnt.min()), "n_selected_max": int(cnt.max()),
            "n_selected_mean": float(cnt.mean()), "nogueira": nogueira_stability(sel),
            "ge2": int((freq >= 2).sum()), "ge3": int((freq >= 3).sum()), "all": int((freq == K).sum()),
            "overlap_obs": float(np.mean([np.sum(sel[a] & sel[b]) for a, b in pairs])) if pairs else NAN,
            "overlap_exp": float(np.mean([cnt[a] * cnt[b] / k for a, b in pairs])) if pairs else NAN,
            "neg_share": neg, "neg_share_mean": _nanmean(neg)}


# --------------------------------------------------------------------------- rules without fitting

def no_change_rule(ev: pd.DataFrame) -> np.ndarray:
    """Last-resolved-label persistence, the no-change forecast of the target itself: the label
    of the event with the latest t1 at or before t0 (ties: the latest t0); 0.5 when no label
    is resolved yet. Uses only labels known at the decision time."""
    t0 = ev["t0"].to_numpy(dtype=int)
    t1 = ev["t1"].to_numpy(dtype=int)
    y = ev["y"].to_numpy(dtype=float)
    order = np.lexsort((t0, t1))
    pos = np.searchsorted(t1[order], t0, side="right") - 1
    out = np.full(len(ev), 0.5)
    ok = pos >= 0
    out[ok] = y[order[pos[ok]]]
    return out


def ar_rule(ev: pd.DataFrame, filt: dict, x=None) -> np.ndarray:
    """Pure AR reading with no fitted classifier: side times the AR forecast of the next log
    return, scaled by the volatility at the event row. Uses data through t0 only."""
    t0 = ev["t0"].to_numpy(dtype=int)
    return ev["side"].to_numpy(dtype=float) * filt["drift"][t0] / filt["vol"][t0]


def class_metrics(y, s, hard, w=None, prob=False, strata=None) -> dict:
    """Classification metrics. With strata (the fold of each event) auc_strat is added: the
    AUC over pairs inside the same fold, for scores that come from different fits."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    hard = np.asarray(hard).astype(int)
    n, n1 = len(y), int(y.sum())
    out = {"n": n, "n_pos": n1, "auc": auc(y, s), "auc_w": NAN, "acc": NAN, "precision": NAN,
           "recall": NAN, "f1": NAN, "tn": 0, "fp": 0, "fn": 0, "tp": 0, "logloss": NAN, "brier": NAN}
    if strata is not None:
        out["auc_strat"] = auc(y, s, strata)
    if n == 0:
        return out
    tp = int(((hard == 1) & (y == 1)).sum())
    fp = int(((hard == 1) & (y == 0)).sum())
    fn = int(((hard == 0) & (y == 1)).sum())
    tn = n - tp - fp - fn
    out.update(tp=tp, fp=fp, fn=fn, tn=tn, acc=(tp + tn) / n,
               precision=tp / (tp + fp) if tp + fp else NAN, recall=tp / (tp + fn) if tp + fn else NAN,
               f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else NAN)
    finite = bool(np.isfinite(s).all())
    if w is not None and 0 < n1 < n and finite:
        out["auc_w"] = float(roc_auc_score(y, s, sample_weight=np.asarray(w, dtype=float)))
    if prob and finite:
        out["logloss"] = float(log_loss(y, s, labels=[0, 1]))
        out["brier"] = float(np.mean((s - y) ** 2))
    return out


def _hard(name, s) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    return (s > 0).astype(int) if name in ZERO_CUT else (s >= 0.5).astype(int)


def oob_scores(est) -> np.ndarray:
    """Out-of-bag probability of class 1 for every training event; NaN for an event that was
    in the bootstrap sample of every tree (scikit-learn leaves a row of zeros there)."""
    proba = est.oob_decision_function_
    oob = proba[:, list(est.classes_).index(1)].astype(float)
    oob[proba.sum(axis=1) == 0] = np.nan
    return oob


# --------------------------------------------------------------------------- one specification

def _events_only(fit: dict, reason: str, strict: bool) -> dict:
    if strict:
        raise AssertionError("the main specification cannot be estimated: " + reason)
    LOG.warning("tau %s, fit_end %s: only event statistics (%s)", fit["tau"], fit["fit_end"], reason)
    fit.update(status="events_only", reason=reason)
    return fit


def fit_spec(df, fit_end, tau, cfg, filt=None, strict=False) -> dict:
    """Estimate everything on rows below fit_end (filters, events, weights, hyperparameters,
    selection, ensemble, benchmarks) and score every labelled event after it. Filters that are
    passed in must have been estimated on the same rows with the same filter settings."""
    n = len(df)
    if filt is None:
        filt = pl.fit_filters(df, fit_end, cfg)
    elif (filt["fit_end"], filt["n"], filt["spec"]) != (int(fit_end), n, pl.filter_spec(cfg)):
        raise AssertionError(
            f"the filters passed in were estimated on rows below {filt['fit_end']} of {filt['n']} with "
            f"settings {filt['spec']}; this fit needs rows below {fit_end} of {n} with {pl.filter_spec(cfg)}")
    ev, info = pl.sample_events(df, filt, tau, fit_end, cfg)
    X, blocks = pl.build_features(df, filt, ev, cfg)
    tr = (ev["segment"] == "train").to_numpy()
    y = ev["y"].to_numpy(dtype=int)
    w = ev["w"].to_numpy(dtype=float)
    fit = {"fit_end": int(fit_end), "tau": float(tau), "h": int(cfg.horizon), "n": n, "filt": filt,
           "cfg_sha": cfg.sha256(), "ev": ev, "X": X, "blocks": blocks, "info": info,
           "daily": pl.feature_frame(df, cfg), "dates": df.index, "status": "ok", "reason": "",
           "models": [], "cv": {}, "selection": {}, "ladder": {}, "train": {}, "tables": {}}
    n_tr = int(tr.sum())
    if n_tr < cfg.min_train_events or len(np.unique(y[tr])) < 2:
        return _events_only(fit, f"{n_tr} training events (minimum {cfg.min_train_events}, both classes)", strict)
    t0 = ev["t0"].to_numpy(dtype=int)
    t1 = ev["t1"].to_numpy(dtype=int)
    splits, K, fallback, usable = choose_splits(t0[tr], t1[tr], y[tr], cfg)
    if not usable:
        return _events_only(fit, "a training fold has a single class or under 20 events", strict)

    XF = X[blocks["F"]].to_numpy(dtype=float)
    XP = X[blocks["P"]].to_numpy(dtype=float)
    XFP = np.hstack([XF, XP])
    ytr, wtr = y[tr], w[tr]
    max_samples = float(np.clip(ev["u"].to_numpy(dtype=float)[tr].mean(), *cfg.rf_max_samples_clip))
    base = {"n_estimators": cfg.rf_trees, "max_samples": max_samples, "seed": cfg.seed}
    rf_grid = [dict(base, max_depth=d, min_samples_leaf=leaf, max_features=mf)
               for d, leaf, mf in cfg.rf_grid]
    logit_grid = [{"C": c} for c in cfg.logit_C]
    scores, oofs, tabs = {}, {}, {}

    # Proposed pipeline: tuning, per-fold selection, fold ensemble.
    theta, tabs["rf_F"], _ = cv_search("rf", rf_grid, XF[tr], ytr, wtr, splits, cfg.n_jobs)
    best_ll = float(tabs["rf_F"].loc[tabs["rf_F"]["selected"], "logloss_mean"].iloc[0])
    prop = proposed_model(XF[tr], ytr, wtr, splits, XF, theta, cfg, expect_logloss=best_ll)
    scores["proposed"] = prop["p_all"]
    # rf_F: the same forest once on all training events, without selection or ensemble.
    forest = fit_model("rf", dict(theta, oob=True), XF[tr], ytr, wtr)
    scores["rf_F"], oofs["rf_F"] = forest.score(XF), prop["oof_pre"]
    oob = oob_scores(forest.est)
    for name, kind, grid, Z, crit in (
            ("logit_F", "logit", logit_grid, XF, "logloss"),
            ("logit_P", "logit", logit_grid, XP, "logloss"),
            ("rf_FP", "rf", rf_grid, XFP, "logloss"),
            ("svm_FP", "svm", [{"C": c, "gamma": g} for c, g in cfg.svm_grid], XFP,
             "auc_" + cfg.cross_fit_auc)):
        best, tabs[name], oofs[name] = cv_search(kind, grid, Z[tr], ytr, wtr, splits, cfg.n_jobs, crit)
        scores[name] = fit_model(kind, best, Z[tr], ytr, wtr).score(Z)
        fit["cv"][name] = _public(best)
    scores["uninformed"] = np.full(len(ev), float(np.average(ytr, weights=wtr)))
    scores["no_change"] = no_change_rule(ev)
    scores["ar_rule"] = ar_rule(ev, filt)
    # Hard prediction of the base-rate row: the majority class of the (unweighted) training
    # labels, ties to class 1. Every other model follows _hard.
    hard = {"uninformed": np.full(len(ev), int(ytr.mean() >= 0.5))}
    # Ladder rung: ordinary shuffled K-fold with the same hyperparameters, no purge or embargo.
    kf = list(KFold(n_splits=K, shuffle=True, random_state=cfg.seed).split(XF[tr]))
    shuffled, kfold = np.full(n_tr, NAN), fold_ids(kf, n_tr)
    for f, ((_, b), (s_va, _, rec)) in enumerate(zip(kf, pmap(
            _cv_job, [("rf", theta, XF[tr], ytr, wtr, a, b) for a, b in kf], cfg.n_jobs))):
        shuffled[b] = s_va
        note_warnings(rec, f"shuffled K-fold, fold {f}")

    # Scores go back to the event frame keyed by event date (the index of the feature rows
    # they were computed from), never by position.
    def put(name, values, train_only=False):
        idx = X.index[tr] if train_only else X.index
        values = np.asarray(values)
        if len(values) != len(idx):
            raise AssertionError(f"{name}: {len(values)} values for {len(idx)} events")
        ev[name] = pd.Series(values, index=idx)

    for name in MODELS:
        s = np.asarray(scores[name], dtype=float)
        if not np.isfinite(s).all():
            raise AssertionError(f"scores of {name} are not finite for every event")
        put(f"s_{name}", s)
        put(f"h_{name}", hard.get(name, _hard(name, s)))
    for name, o in oofs.items():
        put(f"oof_{name}", o, train_only=True)
    put("p_oof_pre", prop["oof_pre"], train_only=True)
    put("p_oof_post", prop["oof_post"], train_only=True)
    put("oob_rf_F", oob, train_only=True)
    put("oof_shuffled", shuffled, train_only=True)
    for col, ids in (("fold", prop["fold"]), ("fold_shuffled", kfold)):
        put(col, ids, train_only=True)                 # validation fold of training events
        ev[col] = ev[col].fillna(-1).astype(int)       # -1 marks events after fit_end
    for f, s in enumerate(prop["members"]):
        put(f"s_member{f}", s)
    if not ev.index.equals(X.index):
        raise AssertionError("score index differs from the event index")

    fit["models"] = list(MODELS)
    fit["cv"].update(K=int(K), K_requested=int(cfg.n_splits), fallback=fallback, embargo=int(cfg.embargo),
                     best=_public(theta), best_logloss=best_ll, max_samples=max_samples)
    fit["selection"] = selection_summary(prop["sel"], prop["mda_mean"], prop["flags"])
    fit["tables"]["cv"] = pd.concat([t.assign(model=k) for k, t in tabs.items()], ignore_index=True)
    fit["tables"]["mda"] = pd.DataFrame(
        [{"fold": f, "feature": c, "label": pl.feature_label(c), "mda_mean": prop["mda_mean"][f, j],
          "mda_sd": prop["mda_sd"][f, j], "selected": bool(prop["sel"][f, j])}
         for f in range(K) for j, c in enumerate(blocks["F"])])

    # Training-side metrics (apparent and out-of-fold) and the in-sample rungs of the ladder.
    # Out-of-fold scores come from K different fits: auc ranks them together (pooled) and
    # auc_strat counts only pairs inside the same validation fold.
    etr = ev[tr]
    folds = prop["fold"]
    for name in MODELS:
        fit["train"][name] = {"train": class_metrics(ytr, etr[f"s_{name}"], etr[f"h_{name}"], wtr, name in PROB)}
        if name in oofs:
            o = etr[f"oof_{name}"].to_numpy()
            fit["train"][name]["val"] = class_metrics(ytr, o, _hard(name, o), wtr, name in PROB, folds)
    for key, c in (("val_pre", "p_oof_pre"), ("val_post", "p_oof_post")):
        o = etr[c].to_numpy()
        fit["train"]["proposed"][key] = class_metrics(ytr, o, _hard("proposed", o), wtr, True, folds)
    rungs = {"in_bag": scores["rf_F"][tr], "oob": np.where(np.isfinite(oob), oob, np.nanmean(oob)),
             "shuffled": shuffled, "purged_pre": prop["oof_pre"], "purged_post": prop["oof_post"]}
    strata = {"shuffled": kfold, "purged_pre": folds, "purged_post": folds}
    n_rows = fit_end - filt["ev_start"]
    bc = boot_compare(ytr, rungs, t0[tr] - filt["ev_start"], n_rows, block_length(cfg.horizon, n_rows),
                      cfg.boot_B, cfg.seed + 1000, ref="purged_post", strata=strata)["models"]
    for k, s in rungs.items():
        fit["ladder"][k] = {"auc": auc(ytr, s), "lo": bc[k]["auc_lo"], "hi": bc[k]["auc_hi"], "n": n_tr}
        if k in strata:
            fit["ladder"][k].update(auc_strat=auc(ytr, s, strata[k]), strat_lo=bc[k]["auc_strat_lo"],
                                    strat_hi=bc[k]["auc_strat_hi"])
    lad, pre = fit["ladder"], bc["purged_pre"]
    # Validation AUC of each fold on its own block, before and after the selection: one fit
    # scores each block, so these values exist in one version only.
    by_fold = [folds == f for f in range(K)]
    fit["selection"].update(
        n_val=[int(m.sum()) for m in by_fold],
        val_auc_pre=[auc(ytr[m], prop["oof_pre"][m]) for m in by_fold],
        val_auc_post=[auc(ytr[m], prop["oof_post"][m]) for m in by_fold])
    fit["selection"].update(
        optimism=lad["purged_post"]["auc"] - lad["purged_pre"]["auc"],
        optimism_lo=pre["d_auc_lo"], optimism_hi=pre["d_auc_hi"], optimism_p=pre["d_auc_p"],
        optimism_strat=lad["purged_post"]["auc_strat"] - lad["purged_pre"]["auc_strat"],
        optimism_strat_lo=pre["d_auc_strat_lo"], optimism_strat_hi=pre["d_auc_strat_hi"],
        optimism_strat_p=pre["d_auc_strat_p"], oob_missing=int((~np.isfinite(oob)).sum()))
    return fit


def evaluate_block(te: pd.DataFrame, models, lo: int, hi: int, h: int, n: int, cfg,
                   strict=False, boot=True, strata=None) -> dict:
    """Out-of-sample metrics for the events in te, whose t0 lies in [lo, hi): AUC intervals from
    a circular block bootstrap over the trading rows of the segment, paired comparisons with the
    proposed model (differences are proposed minus model), McNemar, Hanley-McNeil, intervals
    for other block lengths and the minimum detectable AUC.

    strata (the refit that scored each event) is given when the block pools the scores of
    several fits. Every model then also gets auc_strat with its interval and paired difference:
    the AUC over pairs of events scored by the same fit. The plain auc of such a pool also
    compares the score levels of the refits: a constant inside each fold, such as the base
    rate, has auc_strat 0.5 but in general not auc 0.5."""
    k = len(te)
    y = te["y"].to_numpy(dtype=int)
    t0 = te["t0"].to_numpy(dtype=int)
    n1 = int(y.sum())
    n0 = k - n1
    u = pl.avg_uniqueness(t0, te["t1"].to_numpy(dtype=int), n)      # among the events of the block
    ess = float(u.sum())
    out = {"n": k, "n_pos": n1, "ess": ess, "rows": int(hi - lo), "models": {}, "boot": {}, "power": {},
           "low_n": bool(k < cfg.low_n_test or min(n1, n0) < cfg.low_n_class)}
    scores, hards = {}, {}
    for m in models:
        scores[m] = te[f"s_{m}"].to_numpy(dtype=float)
        hards[m] = te[f"h_{m}"].to_numpy(dtype=int)
        r = class_metrics(y, scores[m], hards[m], u, m in PROB, strata)
        r["ess"] = ess
        r["se_hm"] = hanley_mcneil_se(r["auc"], n1, n0)
        r["se_hm_ess"] = hanley_mcneil_se(r["auc"], n1 * ess / k, n0 * ess / k) if k else NAN
        out["models"][m] = r
    ref = "proposed"
    if not (boot and ref in models and min(n1, n0) >= 2):
        return out
    L = block_length(h, hi - lo)
    args = (t0 - lo, hi - lo)
    bc = boot_compare(y, scores, *args, L, cfg.boot_B, cfg.seed + 1000, ref=ref, hard=hards,
                      bonf_m=len(cfg.tau_grid), strata=strata)
    if bc["skipped"] >= 0.01:
        msg = f"{100 * bc['skipped']:.1f} percent of bootstrap replicates had a single class (limit 1)"
        if strict:
            raise AssertionError(msg)
        LOG.warning("%s; rows %s to %s", msg, lo, hi)
    for m in models:
        r = out["models"][m]
        r.update(bc["models"][m])
        if m != ref:
            r["d_auc"] = out["models"][ref]["auc"] - r["auc"]
            r["d_acc"] = out["models"][ref]["acc"] - r["acc"]
            r["mcnemar_stat"], r["mcnemar_p"], r["n_discordant"] = mcnemar(y, hards[ref], hards[m])
            if strata is not None:
                r["d_auc_strat"] = out["models"][ref]["auc_strat"] - r["auc_strat"]
    sens, sens_models = {}, {}                          # intervals at other block lengths
    for Ls in cfg.boot_block_sens:
        b = boot_compare(y, scores, *args, int(Ls), cfg.boot_B, cfg.seed + 1000, ref=ref, strata=strata)["models"]

        def row(m):
            r = {"lo": b[m]["auc_lo"], "hi": b[m]["auc_hi"], "se": b[m]["se_boot"]}
            if strata is not None:
                r.update(strat_lo=b[m]["auc_strat_lo"], strat_hi=b[m]["auc_strat_hi"],
                         strat_se=b[m]["se_boot_strat"])
            return r

        sens[str(int(Ls))] = row(ref)
        sens_models[str(int(Ls))] = {m: row(m) for m in models}
    out["boot"] = {"B": bc["B"], "block": L, "skipped": bc["skipped"], "rows": int(hi - lo), "sens": sens,
                   "sens_models": sens_models}
    se = out["models"][ref]["se_boot"]
    out["power"] = {"se_boot": se, "mde": min_detectable_auc(se)}
    if strata is not None:
        se_s = out["models"][ref]["se_boot_strat"]
        out["power"].update(se_boot_strat=se_s, mde_strat=min_detectable_auc(se_s))
    return out


def _segment(e: pd.DataFrame, n_triggers: int, n_rows: int, n: int) -> dict:
    k = len(e)
    u = pl.avg_uniqueness(e["t0"], e["t1"], n)
    return {"n": k, "triggers": int(n_triggers), "rows": int(n_rows),
            "rate": float(n_triggers / n_rows) if n_rows > 0 else NAN,
            "long": int((e["side"] == 1).sum()), "short": int((e["side"] == -1).sum()),
            "pt": int((e["kind"] == "pt").sum()), "sl": int((e["kind"] == "sl").sum()),
            "vt": int((e["kind"] == "vt").sum()), "pos": float(e["y"].mean()) if k else NAN,
            "uniq_mean": float(u.mean()) if k else NAN, "ess": float(u.sum()),
            "span_days_median": float(e["span_days"].median()) if k else NAN,
            "span_days_max": int(e["span_days"].max()) if k else 0}


def covariate_shift(fit: dict, test_hi: int, cfg):
    """Per feature: training range, share of test rows outside it and the two-sample KS
    statistic (daily rows), plus the share of test events outside the range of the training
    events. Trees cannot extrapolate beyond the training range of fundamentals in levels."""
    daily, fit_end, ev = fit["daily"], fit["fit_end"], fit["ev"]
    A, B = daily.iloc[cfg.n_lags:fit_end], daily.iloc[fit_end:test_hi]
    XF = fit["X"][fit["blocks"]["F"]]
    is_tr = (ev["segment"] == "train").to_numpy()
    is_te = ~is_tr & (ev["t0"].to_numpy(dtype=int) < test_hi)
    Xtr, Xte = XF[is_tr], XF[is_te]
    rows = []
    for c in daily.columns:
        a, b = A[c].to_numpy(), B[c].to_numpy()
        rows.append({"feature": c, "label": pl.feature_label(c), "train_min": float(a.min()),
                     "train_max": float(a.max()),
                     "share_test_outside": float(((b < a.min()) | (b > a.max())).mean()) if len(b) else NAN,
                     "ks_stat": float(ks_2samp(a, b).statistic) if len(b) else NAN,
                     "share_test_events_outside": float(((Xte[c] < Xtr[c].min()) | (Xte[c] > Xtr[c].max())).mean())
                     if len(Xte) else NAN})
    tab = pd.DataFrame(rows)
    out_rows = ((B < A.min()) | (B > A.max())).any(axis=1)
    out_ev = ((Xte < Xtr.min()) | (Xte > Xtr.max())).any(axis=1)
    summary = {"share_rows_any": float(out_rows.mean()) if len(B) else NAN,
               "share_events_any": float(out_ev.mean()) if len(Xte) else NAN,
               "ks_median": float(tab["ks_stat"].median()), "ks_max": float(tab["ks_stat"].max()),
               "n_features_outside": int((tab["share_test_outside"] > 0).sum()),
               "n_features": int(len(tab))}
    return tab, summary


def eval_spec(fit: dict, test_hi: int, cfg, strict=False, boot=True) -> dict:
    """Evaluate a fitted specification on the events with fit_end <= t0 < test_hi. Keys that
    start with an underscore hold frames and are not written to the JSON file."""
    ev, filt, info, fit_end, n, h = fit["ev"], fit["filt"], fit["info"], fit["fit_end"], fit["n"], fit["h"]
    t0 = ev["t0"].to_numpy(dtype=int)
    is_tr = (ev["segment"] == "train").to_numpy()
    is_te = ~is_tr & (t0 < test_hi)
    if (t0[is_te] < fit_end).any():
        raise AssertionError("a test event starts before fit_end")
    tr, te = ev[is_tr], ev[is_te]
    trig = info["triggers"]
    n_trig_te = int(((trig >= fit_end) & (trig < test_hi)).sum())
    dates = fit["dates"]
    res = {"status": fit["status"], "reason": fit["reason"], "tau": fit["tau"], "h": h,
           "fit_end": fit_end, "test_lo": fit_end, "test_hi": int(test_hi),
           "split_date": dates[fit_end] if fit_end < n else None, "test_end_date": dates[test_hi - 1],
           "d": filt["d"], "p": filt["ar"]["p"], "fd_n_weights": int(len(filt["w"])),
           "fd_weight_sum": float(filt["w"].sum()),
           "events": {"train": _segment(tr, info["n_triggers_train"], fit_end - filt["ev_start"], n),
                      "test": _segment(te, n_trig_te, test_hi - fit_end, n),
                      "dropped_train": info["dropped_train"], "dropped_test": int(n_trig_te - len(te)),
                      "sign_agreement": info["sign_agreement"]},
           "cv": dict(fit["cv"]), "selection": dict(fit["selection"]),
           "ladder": {k: dict(v) for k, v in fit["ladder"].items()}, "models": {}}
    blk = evaluate_block(te, fit["models"], fit_end, test_hi, h, n, cfg, strict=strict, boot=boot)
    res.update(low_n=blk["low_n"], boot=blk["boot"], power=blk["power"])
    for m in fit["models"]:
        res["models"][m] = {**fit["train"].get(m, {}), "test": blk["models"][m]}
    if fit["status"] == "ok":
        t = blk["models"]["proposed"]
        res["ladder"]["test"] = {"auc": t["auc"], "lo": t.get("auc_lo", NAN), "hi": t.get("auc_hi", NAN),
                                 "n": blk["n"]}
        members = [auc(te["y"], te[c]) for c in ev.columns if c.startswith("s_member")]
        finite = [a for a in members if a == a]
        res.update(members_test_auc=members, members_test_min=min(finite) if finite else NAN,
                   members_test_max=max(finite) if finite else NAN)
        res["_shift"], res["shift"] = covariate_shift(fit, test_hi, cfg)
        res["_cv"], res["_mda"] = fit["tables"]["cv"], fit["tables"]["mda"]
    res["_ev"] = ev[is_tr | is_te]
    return res


def run_spec(df, fit_end, test_hi, tau, cfg, filt=None) -> dict:
    """One full specification: estimate on rows below fit_end, evaluate events up to test_hi."""
    return eval_spec(fit_spec(df, fit_end, tau, cfg, filt), test_hi, cfg)


# --------------------------------------------------------------------------- walk-forward

def walk_forward(df, cfg, cache=None) -> dict:
    """Expanding-window walk-forward. Fold k re-estimates everything on rows below its boundary
    (d, AR order and coefficients, residual scale, events, weights, hyperparameters, selection,
    ensemble) and is evaluated on the next block; tau stays at cfg.tau_main. By the truncation
    rule a label that crosses a boundary never enters the next training set. Pools: all folds,
    folds whose test block ends before cfg.source_change, and the remaining folds. A pool holds
    the scores of several refits, so every model gets both the AUC of the pooled scores (auc)
    and the AUC over pairs scored by the same refit (auc_strat), each with its interval."""
    n = len(df)
    cache = {} if cache is None else cache
    bounds = [cfg.row(n, s) for s in cfg.wf_shares]
    if bounds[-1] != n or any(b <= a for a, b in zip(bounds[:-1], bounds[1:])):
        raise ValueError(f"walk-forward boundaries {bounds} must increase and end at {n}")
    cut = pd.Timestamp(cfg.source_change)
    folds, frames = [], []
    for k, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:]), 1):
        key = (int(lo), float(cfg.tau_main))
        cached = key in cache
        if not cached:
            cache[key] = fit_spec(df, lo, cfg.tau_main, cfg)
        elif (cache[key]["fit_end"], cache[key]["n"], cache[key]["cfg_sha"]) != (int(lo), n, cfg.sha256()):
            raise AssertionError(f"the cached fit for boundary {lo} was estimated on other rows or with "
                                 "another specification; it cannot serve this walk-forward fold")
        res = eval_spec(cache[key], hi, cfg, boot=False)
        prop = res["models"].get("proposed", {})

        def a(model, sample, stat="auc"):
            return res["models"].get(model, {}).get(sample, {}).get(stat)

        folds.append({
            "fold": k, "fit_end": int(lo), "test_hi": int(hi), "boundary_date": df.index[lo],
            "test_end_date": df.index[hi - 1], "pre2024": bool(df.index[hi - 1] < cut), "cached": cached,
            "status": res["status"], "d": res["d"], "p": res["p"], "fd_weight_sum": res["fd_weight_sum"],
            "K": res["cv"].get("K"),
            "best": res["cv"].get("best"), "n_train": res["events"]["train"]["n"],
            "n_test": res["events"]["test"]["n"], "n_selected": res["selection"].get("n_selected"),
            "auc_train": a("proposed", "train"), "auc_val_pre": a("proposed", "val_pre"),
            "auc_val_post": a("proposed", "val_post"),
            "auc_val_pre_strat": a("proposed", "val_pre", "auc_strat"),
            "auc_val_post_strat": a("proposed", "val_post", "auc_strat"), "auc_test": a("proposed", "test"),
            "auc_test_logit_F": a("logit_F", "test"), "auc_test_logit_P": a("logit_P", "test"),
            "auc_test_rf_F": a("rf_F", "test"),
            "events": res["events"], "_cv": res.get("_cv"), "_mda": res.get("_mda")})
        auc_k = prop.get("test", {}).get("auc")
        LOG.info("walk-forward fold %d: rows %d to %d, status %s, test AUC %s%s", k, lo, hi - 1,
                 res["status"], "NA" if auc_k is None or auc_k != auc_k else f"{auc_k:.3f}",
                 " (cached fit)" if cached else "")
        if res["status"] == "ok":
            te = res["_ev"]
            cols = _BASE_COLS + [f"{p}_{m}" for m in MODELS for p in ("s", "h")]
            frames.append(te.loc[te["segment"] == "test", cols].assign(wf_fold=k))
    pooled = pd.concat(frames) if frames else None
    out = {"bounds": [int(b) for b in bounds], "tau": float(cfg.tau_main), "n_folds": len(folds),
           "folds": folds, "_ev": pooled}

    def pool(ks, strict):
        ks = [f["fold"] for f in folds if f["fold"] in ks and f["status"] == "ok"]
        if pooled is None or not ks:
            return {"folds": ks, "n": 0, "models": {}, "boot": {}, "power": {}}
        sub = pooled[pooled["wf_fold"].isin(ks)]
        lo = min(f["fit_end"] for f in folds if f["fold"] in ks)
        hi = max(f["test_hi"] for f in folds if f["fold"] in ks)
        blk = evaluate_block(sub, MODELS, lo, hi, cfg.horizon, n, cfg, strict=strict,
                             strata=sub["wf_fold"].to_numpy())
        used = [f for f in folds if f["fold"] in ks and f["auc_test"] is not None and f["auc_test"] == f["auc_test"]]
        nk = sum(f["n_test"] for f in used)
        return {"folds": ks, "rows": [int(lo), int(hi)], "start_date": df.index[lo],
                "end_date": df.index[hi - 1], "n": blk["n"], "n_pos": blk["n_pos"], "ess": blk["ess"],
                "low_n": blk["low_n"], "boot": blk["boot"], "power": blk["power"],
                "mean_fold_auc": sum(f["n_test"] * f["auc_test"] for f in used) / nk if nk else NAN,
                "models": {m: {"test": blk["models"][m]} for m in MODELS}}

    every = [f["fold"] for f in folds]
    pre = [f["fold"] for f in folds if f["pre2024"]]
    out["pooled"] = pool(every, True)
    out["pooled_pre2024"] = pool(pre, False)
    out["pooled_2024on"] = pool([k for k in every if k not in pre], False)
    return out


def scenario_flag(main: dict | None, pooled: dict | None, basis: str) -> dict:
    """Decision rule fixed before the run. S1 and S2 are the 95 percent block-bootstrap
    intervals of the proposed model's AUC on the hold-out and on the pooled walk-forward.
    basis is the primary basis of the run (Config.cross_fit_auc); it has no default, so that
    no caller can fall back on a basis by omission.

    N: both contain 0.5 and so do the hold-out intervals of the benchmarks in SCENARIO_BENCH.
    PF: both lie strictly above 0.5 and the paired interval of (proposed minus logit_P) on the
    hold-out lies above zero. PH: both above 0.5 otherwise. E: both contain 0.5 but logit_F
    lies strictly above 0.5 in both evaluations. M: anything else.

    The hold-out is scored by one fit. The walk-forward pools the scores of several refits, so
    its intervals exist in two versions (see inference.auc): basis 'pooled' ranks all events
    together, basis 'stratified' counts only pairs scored by the same refit. basis names the
    version used for S2 and for the walk-forward part of the logit_F condition; the outcome
    under the other version is returned under 'alt'. The booleans bench_fund_contain and
    bench_price_contain split the benchmark condition of N and are informative only.
    """
    def ci(res, m, strat=False):
        t = ((res or {}).get("models", {}).get(m, {}) or {}).get("test", {})
        lo, hi = (t.get("auc_strat_lo"), t.get("auc_strat_hi")) if strat else (t.get("auc_lo"), t.get("auc_hi"))
        ok = lo is not None and hi is not None and lo == lo and hi == hi
        return (lo, hi) if ok else None

    def contains(c):
        return c is not None and c[0] <= 0.5 <= c[1]

    def above(c):
        return c is not None and c[0] > 0.5

    def decide(strat):
        s1, s2 = ci(main, "proposed"), ci(pooled, "proposed", strat)
        out = {"value": None, "basis": "stratified" if strat else "pooled", "s1": s1, "s2": s2}
        if s1 is None or s2 is None:
            out["reason"] = "an interval of the proposed model is unavailable"
            return out
        bench = {m: contains(ci(main, m)) for m in SCENARIO_BENCH}
        d_lo = main["models"].get("logit_P", {}).get("test", {}).get("d_auc_lo")
        flags = {"s1_contains": contains(s1), "s2_contains": contains(s2), "s1_above": above(s1),
                 "s2_above": above(s2), "bench_contains": bench, "bench_all_contain": all(bench.values()),
                 "bench_fund_contain": all(v for m, v in bench.items() if m in BENCH_FUND),
                 "bench_price_contain": all(v for m, v in bench.items() if m not in BENCH_FUND),
                 "paired_logit_P_above_zero": bool(d_lo is not None and d_lo == d_lo and d_lo > 0),
                 "logit_F_above_holdout": above(ci(main, "logit_F")),
                 "logit_F_above_wf": above(ci(pooled, "logit_F", strat))}
        both_in = flags["s1_contains"] and flags["s2_contains"]
        if flags["s1_above"] and flags["s2_above"]:
            value = "PF" if flags["paired_logit_P_above_zero"] else "PH"
        elif both_in and flags["bench_all_contain"]:
            value = "N"
        elif both_in and flags["logit_F_above_holdout"] and flags["logit_F_above_wf"]:
            value = "E"
        else:
            value = "M"
        out.update(value=value, **flags)
        return out

    if basis not in pl.AUC_BASES:
        raise ValueError(f"basis is {basis!r}, expected one of {pl.AUC_BASES}")
    out = decide(basis == "stratified")
    out["alt"] = decide(basis != "stratified")
    return out


# --------------------------------------------------------------------------- placebo bookkeeping

# The placebo stage runs the main specification and the walk-forward on synthetic price paths
# that are independent of the fundamentals by construction, and counts how many nominal 95
# percent intervals of the AUC exclude 0.5. Three evaluations per model: the hold-out (one fit,
# one version of the interval) and the walk-forward pool of all folds on its two bases.
PLACEBO_EVALS = (("holdout", "hold-out test"), ("wf_within", "walk-forward, within folds"),
                 ("wf_pooled", "walk-forward, pooled across folds"))
PLACEBO_MODELS = tuple(m for m in MODELS if m != "uninformed")   # the constant row has no ranking
PLACEBO_FUND = ("proposed",) + BENCH_FUND                        # models that see the fundamentals only
PLACEBO_GROUPS = (("fund", "fundamentals only"), ("price", "price history involved"))


def placebo_group(model: str) -> str:
    """'fund' for a model whose inputs are the fundamentals alone, 'price' for every model that
    uses the price history in any form (past labels, the side of the event, the filtered series
    or the AR forecast): the same split as bench_fund_contain and bench_price_contain of the
    scenario rule."""
    return "fund" if model in PLACEBO_FUND else "price"


def placebo_records(main: dict | None, pooled: dict | None, draw: int) -> list[dict]:
    """One record per model of PLACEBO_MODELS and per evaluation of PLACEBO_EVALS for one
    synthetic draw: the AUC, its 95 percent block-bootstrap interval and whether the interval
    excludes 0.5. main is the result of the main specification (hold-out), pooled the pool of
    all walk-forward folds. A record whose interval is unavailable (no bootstrap, a model that
    was not estimated) has defined = False and enters no count."""
    keys = {"holdout": (main, "auc", "auc_lo", "auc_hi"),
            "wf_within": (pooled, "auc_strat", "auc_strat_lo", "auc_strat_hi"),
            "wf_pooled": (pooled, "auc", "auc_lo", "auc_hi")}
    out = []
    for m in PLACEBO_MODELS:
        for ev, _ in PLACEBO_EVALS:
            res, k_auc, k_lo, k_hi = keys[ev]
            t = (((res or {}).get("models") or {}).get(m) or {}).get("test") or {}
            a, lo, hi = t.get(k_auc), t.get(k_lo), t.get(k_hi)
            ok = lo is not None and hi is not None and lo == lo and hi == hi
            above, below = bool(ok and lo > 0.5), bool(ok and hi < 0.5)
            out.append({"draw": int(draw), "model": m, "group": placebo_group(m), "evaluation": ev,
                        "n": t.get("n"), "auc": a, "lo": lo if ok else None, "hi": hi if ok else None,
                        "defined": bool(ok), "excludes": above or below,
                        "side": "above" if above else ("below" if below else "")})
    return out


def placebo_summary(records: list[dict], draws: int) -> dict:
    """Counts of the placebo exercise. n is the number of intervals that exist, excl the number
    that exclude 0.5 (above: the lower end is above 0.5; below: the upper end is below 0.5; an
    end equal to 0.5 contains it). The counts are given in total, by information set
    (PLACEBO_GROUPS), by evaluation, by model and by draw. nominal is the number expected if
    every interval had its nominal coverage, inference.ALPHA times n. prop_holdout_auc
    summarises the hold-out AUC of the proposed model over the draws."""
    def count(rows) -> dict:
        rows = [r for r in rows if r["defined"]]
        n, k = len(rows), sum(1 for r in rows if r["excludes"])
        return {"n": n, "excl": k, "above": sum(1 for r in rows if r["side"] == "above"),
                "below": sum(1 for r in rows if r["side"] == "below"),
                "excl_share": k / n if n else NAN, "nominal": ALPHA * n}

    def by(key, values) -> dict:
        return {v: count([r for r in records if r[key] == v]) for v in values}

    aucs = [r["auc"] for r in records if r["model"] == "proposed" and r["evaluation"] == "holdout"
            and r["auc"] is not None and r["auc"] == r["auc"]]
    return {"draws": int(draws), "level": CONF_LEVEL, "total": count(records),
            "by_info": by("group", [g for g, _ in PLACEBO_GROUPS]),
            "by_eval": by("evaluation", [e for e, _ in PLACEBO_EVALS]),
            "by_model": by("model", PLACEBO_MODELS),
            "by_draw": {str(d): count([r for r in records if r["draw"] == d])
                        for d in sorted({r["draw"] for r in records})},
            "prop_holdout_auc": {"values": aucs, "n": len(aucs),
                                 "mean": float(np.mean(aucs)) if aucs else NAN,
                                 "min": float(min(aucs)) if aucs else NAN,
                                 "max": float(max(aucs)) if aucs else NAN}}
