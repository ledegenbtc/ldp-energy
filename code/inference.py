"""Inference helpers: AUC, circular block bootstrap over trading rows, Hanley-McNeil,
McNemar, Diebold-Mariano and the Nogueira stability index.

This module has no dependency on the rest of the pipeline.
"""
from __future__ import annotations

import math
from typing import Iterator

import numpy as np
from scipy import stats

NAN = float("nan")
CONF_LEVEL = 0.95       # level of every percentile interval
ALPHA = 0.05            # 1 - CONF_LEVEL, written out: the Bonferroni level is 1 - ALPHA / m


def auc(y, s, strata=None) -> float:
    """Area under the ROC curve (Mann-Whitney with average ranks); NaN when a class is missing.

    With strata, only pairs of a positive and a negative from the same stratum are counted:
    sum_k n1_k n0_k AUC_k / sum_k n1_k n0_k, where n1_k and n0_k are the positives and the
    negatives of stratum k and AUC_k is the plain AUC inside it (ties count one half). A
    stratum therefore weighs by its number of pairs, n1_k n0_k, not by its number of events
    and not equally; a stratum with a single class has no pair and drops out. This is the
    statistic for scores that come from different fits (validation folds, walk-forward
    refits): the plain AUC of the pooled scores also compares the score levels of the fits,
    which is not ranking skill inside a fit.
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    if not np.isfinite(s).all():
        return NAN
    if strata is not None:
        g = np.asarray(strata)
        num = den = 0.0
        for k in np.unique(g):
            m = g == k
            pairs = float(y[m].sum()) * float((1 - y[m]).sum())
            if pairs > 0:
                num, den = num + pairs * auc(y[m], s[m]), den + pairs
        return float(num / den) if den > 0 else NAN
    n1 = int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return NAN
    ranks = stats.rankdata(s)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def block_length(h: int, n_rows: int) -> int:
    """Block length in trading rows: max(2h, ceil(n_rows ** (1/3)))."""
    return int(max(2 * h, math.ceil(n_rows ** (1.0 / 3.0) - 1e-9)))


def block_samples(rows, n_rows: int, L: int, B: int, rng) -> Iterator[np.ndarray]:
    """Circular moving-block bootstrap over the trading rows of an evaluation segment.

    rows holds the row of each event relative to the segment start. A resampled block keeps
    every event whose row falls in it, so overlapping labels move together. Each replicate
    yields the indices (with multiplicity) of the events it keeps.
    """
    rows = np.asarray(rows, dtype=int)
    if len(rows) and (rows.min() < 0 or rows.max() >= n_rows or len(np.unique(rows)) != len(rows)):
        raise ValueError("event rows must be unique and lie inside the evaluation segment")
    at = np.full(n_rows, -1, dtype=int)
    at[rows] = np.arange(len(rows))
    n_blocks = -(-n_rows // L)
    offsets = np.arange(L)
    for _ in range(B):
        starts = rng.integers(0, n_rows, n_blocks)
        picked = ((starts[:, None] + offsets[None, :]) % n_rows).ravel()[:n_rows]
        idx = at[picked]
        yield idx[idx >= 0]


def _interval(a, level: float) -> tuple[float, float]:
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return NAN, NAN
    lo, hi = np.percentile(a, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def _two_sided_p(d) -> float:
    """Two-sided p-value for H0: difference = 0, by inverting the percentile interval."""
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return NAN
    m = len(d)
    return float(min(1.0, 2.0 * min((np.sum(d <= 0) + 1) / (m + 1), (np.sum(d >= 0) + 1) / (m + 1))))


def boot_compare(y, scores: dict, rows, n_rows: int, L: int, B: int, seed: int,
                 ref: str = "proposed", hard: dict | None = None, bonf_m: int | None = None,
                 strata=None) -> dict:
    """Block-bootstrap AUC intervals for every model and paired comparisons with ref.

    One set of index draws is shared by all models, so differences are paired. Differences
    are defined as ref minus model. Replicates with a single class are skipped and counted.
    strata (one array for all scores, or a dict of arrays by score name) adds the
    within-stratum AUC of every replicate (see auc): keys auc_strat_lo, auc_strat_hi and
    se_boot_strat, and against ref d_auc_strat_lo, d_auc_strat_hi and d_auc_strat_p.

    Interval of the within-stratum AUC. The blocks of trading rows are resampled over the whole
    segment, not inside a stratum, and every event keeps its stratum. With c_i the number of
    times event i is drawn, the statistic of a replicate is the sum of c_i c_j psi_ij over the
    pairs of a positive i and a negative j of the same stratum, divided by the sum of c_i c_j
    over the same pairs (psi is 1 when the positive has the higher score and 0.5 on a tie). The
    weights of the strata are thus recomputed in every replicate from the pairs it drew. A
    replicate without such a pair is skipped. The interval is the percentile interval at
    CONF_LEVEL of the replicates, and the scores stay fixed (no model is fitted again).
    """
    y = np.asarray(y).astype(int)
    m = len(y)
    rng = np.random.default_rng(seed)
    counts = np.zeros((B, m))
    for b, idx in enumerate(block_samples(rows, n_rows, L, B, rng)):
        counts[b] = np.bincount(idx, minlength=m)
    pos, neg = y == 1, y == 0
    c_pos, c_neg = counts[:, pos], counts[:, neg]
    den = c_pos.sum(1) * c_neg.sum(1)
    valid = den > 0
    n_drawn = counts.sum(1)
    reps, reps_s, acc, pairs = {}, {}, {}, {}
    for name, s in scores.items():
        s = np.asarray(s, dtype=float)
        # psi[i, j] = 1 if positive i outranks negative j, 0.5 on ties: AUC is its weighted mean.
        psi = (s[pos][:, None] > s[neg][None, :]) + 0.5 * (s[pos][:, None] == s[neg][None, :])
        a = np.full(B, NAN)
        a[valid] = ((c_pos[valid] @ psi) * c_neg[valid]).sum(1) / den[valid]
        reps[name] = a
        g = strata.get(name) if isinstance(strata, dict) else strata
        if g is not None:                              # pairs inside the same stratum only
            if id(g) not in pairs:
                ga = np.asarray(g)
                same = (ga[pos][:, None] == ga[neg][None, :]).astype(float)
                pairs[id(g)] = (same, ((c_pos @ same) * c_neg).sum(1))
            same, den_s = pairs[id(g)]
            ok = den_s > 0
            a_s = np.full(B, NAN)
            a_s[ok] = ((c_pos[ok] @ (psi * same)) * c_neg[ok]).sum(1) / den_s[ok]
            reps_s[name] = a_s
        if hard is not None and name in hard:
            ok = (np.asarray(hard[name]).astype(int) == y).astype(float)
            acc[name] = np.where(n_drawn > 0, counts @ ok / np.maximum(n_drawn, 1), NAN)
    out = {"B": int(B), "L": int(L), "n_valid": int(valid.sum()),
           "skipped": float(1.0 - valid.mean()) if B else NAN, "models": {}}
    for name, a in reps.items():
        lo, hi = _interval(a, CONF_LEVEL)
        r = {"auc_lo": lo, "auc_hi": hi,
             "se_boot": float(np.nanstd(a, ddof=1)) if valid.sum() > 1 else NAN}
        if bonf_m:
            r["auc_lo_bonf"], r["auc_hi_bonf"] = _interval(a, 1 - ALPHA / bonf_m)
        if ref in reps and name != ref:
            d = reps[ref] - a
            r["d_auc_lo"], r["d_auc_hi"] = _interval(d, CONF_LEVEL)
            r["d_auc_p"] = _two_sided_p(d)
            if ref in acc and name in acc:
                da = acc[ref] - acc[name]
                r["d_acc_lo"], r["d_acc_hi"] = _interval(da, CONF_LEVEL)
                r["d_acc_p"] = _two_sided_p(da)
        if name in reps_s:
            a_s = reps_s[name]
            r["auc_strat_lo"], r["auc_strat_hi"] = _interval(a_s, CONF_LEVEL)
            r["se_boot_strat"] = float(np.nanstd(a_s, ddof=1)) if np.isfinite(a_s).sum() > 1 else NAN
            if ref in reps_s and name != ref:
                d = reps_s[ref] - a_s
                r["d_auc_strat_lo"], r["d_auc_strat_hi"] = _interval(d, CONF_LEVEL)
                r["d_auc_strat_p"] = _two_sided_p(d)
        out["models"][name] = r
    return out


def hanley_mcneil_se(a: float, n1: float, n0: float) -> float:
    """Hanley and McNeil (1982) standard error of an AUC with n1 positives and n0 negatives."""
    if not (a == a) or n1 < 1 or n0 < 1:
        return NAN
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    var = (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)
    return float(math.sqrt(max(var, 0.0)))


def min_detectable_auc(se: float) -> float:
    """AUC detectable at 80 percent power with a two-sided 5 percent test: 0.5 + 2.80 s.e."""
    if not (se == se):
        return NAN
    return float(0.5 + (stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) * se)


def mcnemar(y, pred_ref, pred_b) -> tuple[float, float, int]:
    """McNemar test on hard predictions: exact below 25 discordant pairs, otherwise the
    continuity-corrected chi-square (the correction never exceeds the difference, so an even
    split gives a statistic of 0 and p = 1). Returns (statistic, p-value, discordant pairs)."""
    y = np.asarray(y).astype(int)
    ok_ref = np.asarray(pred_ref).astype(int) == y
    ok_b = np.asarray(pred_b).astype(int) == y
    n01 = int((ok_ref & ~ok_b).sum())
    n10 = int((~ok_ref & ok_b).sum())
    nd = n01 + n10
    if nd == 0:
        return 0.0, 1.0, 0
    if nd < 25:
        p = min(1.0, 2.0 * float(stats.binom.cdf(min(n01, n10), nd, 0.5)))
        return float(min(n01, n10)), p, nd
    stat = max(abs(n01 - n10) - 1, 0) ** 2 / nd
    return float(stat), float(stats.chi2.sf(stat, 1)), nd


def diebold_mariano(e1, e2) -> tuple[float, float]:
    """Diebold-Mariano test of equal squared-error loss at horizon 1 with the Harvey,
    Leybourne and Newbold small-sample correction. A negative statistic favours e1."""
    d = np.asarray(e1, dtype=float) ** 2 - np.asarray(e2, dtype=float) ** 2
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 3 or d.var() == 0:
        return NAN, NAN
    stat = d.mean() / math.sqrt(d.var() / T) * math.sqrt((T - 1) / T)
    return float(stat), float(2 * stats.t.sf(abs(stat), T - 1))


def nogueira_stability(sel) -> float:
    """Stability index of Nogueira, Sechidis and Brown (2018) for a runs-by-features
    selection matrix: 1 is identical selections, about 0 is selection at random."""
    Z = np.asarray(sel, dtype=float)
    if Z.ndim != 2 or Z.shape[0] < 2:
        return NAN
    M, d = Z.shape
    kbar = Z.sum(1).mean()
    if kbar <= 0 or kbar >= d:
        return NAN
    pf = Z.mean(0)
    s2 = M / (M - 1) * pf * (1 - pf)
    return float(1 - s2.mean() / ((kbar / d) * (1 - kbar / d)))
