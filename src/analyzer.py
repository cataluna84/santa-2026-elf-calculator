"""Clean-room dataset analyzer, family classifier, and Tier 1 Dev Bench generator.

Inspects all 200 practice puzzles (data/practice_puzzles.csv) and all 1,000 scored
puzzles (data/puzzles.csv), verifies data/sample_submission.csv as external
Baseline #0, calibrates a clean-room family classifier on practice_puzzles.csv
with Leave-One-Out CV and 5-fold Stratified CV, tags all 1,000 scored puzzles
into benchmarks/scored_metadata.json, and generates the locked 40-puzzle
stratified Tier 1 Dev Bench in benchmarks/dev40.json.

SECURITY: Never exports raw puzzle starting_values or target lists outside data/.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from src.verifier import Puzzle, load_puzzles, verify_submission_csv

FAMILIES_ALL = ("tiny", "independent", "mixed", "shared", "multiplicative")
NON_TINY_FAMILIES = ("independent", "mixed", "shared", "multiplicative")
STAGE3_CLASSES = ("mixed", "shared", "multiplicative")
CEILING_BANDS = ("<=0.5", "0.5-0.7", "0.7-0.9", ">0.9")


def _sieve(limit: int) -> list[int]:
    is_p = bytearray(b"\x01") * (limit + 1)
    is_p[0] = is_p[1] = 0
    for i in range(2, int(limit**0.5) + 1):
        if is_p[i]:
            is_p[i * i : limit + 1 : i] = bytearray(len(is_p[i * i : limit + 1 : i]))
    return [i for i, v in enumerate(is_p) if v]


PRIMES_10K = _sieve(10000)
PRIMES_200 = [p for p in PRIMES_10K if p <= 200]


def _is_prime_64(n: int) -> bool:
    """Deterministic Miller-Rabin primality test for all positive 64-bit integers."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def ceiling_band_of(ratio: float) -> str:
    if ratio > 0.9:
        return ">0.9"
    if ratio > 0.7:
        return "0.7-0.9"
    if ratio > 0.5:
        return "0.5-0.7"
    return "<=0.5"


def extract_puzzle_stats_and_features(puzzle: Puzzle) -> tuple[dict[str, Any], dict[str, float]]:
    """Compute structural metadata (no raw arrays) and classifier feature vector."""
    sv = puzzle.starting_values
    tg = sorted(puzzle.targets)
    vl = puzzle.value_limit
    n_t = len(tg)
    n_s = len(sv)

    sv_set = set(sv)
    tg_set = set(tg)
    in_start = len(tg_set & sv_set)
    missing_lb = len(tg_set - sv_set)

    logs = [math.log10(t) for t in tg]
    log_vl = math.log10(vl)
    log_span = (logs[-1] - logs[0]) if n_t > 1 else 0.0
    mean_log = float(np.mean(logs))
    std_log = float(np.std(logs)) if n_t > 1 else 0.0

    max_t = tg[-1]
    min_t = tg[0]
    ceiling_ratio = max_t / vl
    cnt_gt_09 = sum(1 for t in tg if t > 0.9 * vl)
    frac_gt_09 = cnt_gt_09 / n_t

    # 1. Exact decade & sliding-window concentration
    dec_counts = collections.Counter(int(math.floor(l)) for l in logs)
    top_dec, top_dec_cnt = dec_counts.most_common(1)[0]
    exact_dec_frac = top_dec_cnt / n_t

    best_win = 0
    j = 0
    for i in range(n_t):
        while j < n_t and logs[j] - logs[i] <= 1.0:
            j += 1
        if j - i > best_win:
            best_win = j - i
    win1_frac = best_win / n_t

    dec_vals = [t for t, l in zip(tg, logs) if int(math.floor(l)) == top_dec]
    dec_fracs = [math.log10(t) - top_dec for t in dec_vals]
    dec_mean_frac = float(np.mean(dec_fracs))
    dec_upper_frac = sum(1 for f in dec_fracs if f > 0.5) / len(dec_fracs)
    above_dec_frac = sum(1 for l in logs if int(math.floor(l)) > top_dec) / n_t
    below_dec_frac = sum(1 for l in logs if int(math.floor(l)) < top_dec) / n_t

    # 2. Smoothness & unfactored remainder compositeness
    s200_ratios: list[float] = []
    s10k_ratios: list[float] = []
    rem_gt10k_ratios: list[float] = []
    omega_10k: list[float] = []
    full_10k = 0
    rem_gt10k_prime = 0
    rem_gt10k_comp = 0
    dec_s10k: list[float] = []
    nondec_s10k: list[float] = []

    for idx, t in enumerate(tg):
        x = t
        c = 0
        for p in PRIMES_200:
            if p * p > x:
                break
            if x % p == 0:
                while x % p == 0:
                    x //= p
                    c += 1
        lt = max(logs[idx], 1e-9)
        s200_ratios.append(1.0 - math.log10(x) / lt)

        for p in PRIMES_10K:
            if p <= 200:
                continue
            if p * p > x:
                break
            if x % p == 0:
                while x % p == 0:
                    x //= p
                    c += 1

        r_uncollapsed = 1.0 - math.log10(x) / lt
        s10k_ratios.append(r_uncollapsed)
        if x <= 10000:
            if x > 1:
                c += 1
            full_10k += 1
            rem_gt10k_ratios.append(1.0)
        else:
            rem_gt10k_ratios.append(r_uncollapsed)
            if _is_prime_64(x):
                rem_gt10k_prime += 1
            else:
                rem_gt10k_comp += 1
        omega_10k.append(c / lt)
        if int(math.floor(logs[idx])) == top_dec:
            dec_s10k.append(r_uncollapsed)
        else:
            nondec_s10k.append(r_uncollapsed)

    dec_avg_s10k = float(np.mean(dec_s10k))
    nondec_avg_s10k = float(np.mean(nondec_s10k)) if nondec_s10k else dec_avg_s10k

    # 3. Pairwise closeness & GCD structure
    adj_rel = [(tg[i + 1] - tg[i]) / tg[i + 1] for i in range(n_t - 1)] if n_t > 1 else [1.0]
    frac_adj_1e3 = sum(1 for d in adj_rel if d < 1e-3) / max(len(adj_rel), 1)
    frac_adj_1e5 = sum(1 for d in adj_rel if d < 1e-5) / max(len(adj_rel), 1)
    min_adj_rel_log = math.log10(max(min(adj_rel), 1e-18))

    n_pairs = max(n_t * (n_t - 1) // 2, 1)
    best_gcd: list[float] = []
    gcd_gt_1e3 = 0
    diff_lt_06 = 0
    diff_lt_04 = 0
    min_diff_ratio = 1.0
    for i in range(n_t):
        bg = 1
        for j in range(n_t):
            if i == j:
                continue
            g = math.gcd(tg[i], tg[j])
            if g > bg:
                bg = g
            if i < j:
                if g > 1000:
                    gcd_gt_1e3 += 1
                dr = math.log10(tg[j] - tg[i]) / max(logs[j], 1e-9)
                if dr < min_diff_ratio:
                    min_diff_ratio = dr
                if dr < 0.6:
                    diff_lt_06 += 1
                if dr < 0.4:
                    diff_lt_04 += 1
        best_gcd.append(math.log10(bg) / max(logs[i], 1e-9))

    dec_close = 0
    dec_pairs = max(len(dec_vals) * (len(dec_vals) - 1) // 2, 1)
    for i in range(len(dec_vals)):
        for j in range(i + 1, len(dec_vals)):
            if (dec_vals[j] - dec_vals[i]) / dec_vals[j] < 1e-3:
                dec_close += 1

    med_log_norm = (float(np.median(logs)) - logs[0]) / max(log_span, 1e-9)
    q75_log_norm = (float(np.percentile(logs, 75)) - logs[0]) / max(log_span, 1e-9)
    q25_log_norm = (float(np.percentile(logs, 25)) - logs[0]) / max(log_span, 1e-9)
    skew_log = (
        float(np.mean([(x - mean_log) ** 3 for x in logs]) / (max(std_log, 1e-9) ** 3))
        if n_t > 2
        else 0.0
    )

    features = {
        "exact_dec_frac": exact_dec_frac,
        "win1_frac": win1_frac,
        "dec_mean_frac": dec_mean_frac,
        "dec_upper_frac": dec_upper_frac,
        "above_dec_frac": above_dec_frac,
        "below_dec_frac": below_dec_frac,
        "avg_s200": float(np.mean(s200_ratios)),
        "avg_s10k": float(np.mean(s10k_ratios)),
        "med_s10k": float(np.median(s10k_ratios)),
        "avg_rem10k": float(np.mean(rem_gt10k_ratios)),
        "frac_full_10k": full_10k / n_t,
        "avg_omega_10k": float(np.mean(omega_10k)),
        "frac_rem_prime": rem_gt10k_prime / n_t,
        "frac_rem_comp": rem_gt10k_comp / n_t,
        "dec_avg_s10k": dec_avg_s10k,
        "smooth_gap": nondec_avg_s10k - dec_avg_s10k,
        "frac_adj_1e3": frac_adj_1e3,
        "frac_adj_1e5": frac_adj_1e5,
        "min_adj_rel_log": min_adj_rel_log,
        "mean_best_gcd": float(np.mean(best_gcd)),
        "gcd_gt_1e3_frac": gcd_gt_1e3 / n_pairs,
        "frac_diff_lt_06": diff_lt_06 / n_pairs,
        "frac_diff_lt_04": diff_lt_04 / n_pairs,
        "min_diff_ratio": min_diff_ratio,
        "dec_close_frac": dec_close / dec_pairs,
        "med_log_norm": med_log_norm,
        "q75_log_norm": q75_log_norm,
        "q25_log_norm": q25_log_norm,
        "skew_log": skew_log,
        "log_vl": log_vl,
        "log_span": log_span,
        "max_t_vl": ceiling_ratio,
    }

    stats = {
        "id": puzzle.id,
        "n_starts": n_s,
        "min_start": min(sv),
        "max_start": max(sv),
        "n_targets": n_t,
        "targets_in_start": in_start,
        "missing_targets_lb": missing_lb,
        "registers": puzzle.registers,
        "log10_value_limit": round(log_vl, 6),
        "log10_min_target": round(logs[0], 6),
        "log10_max_target": round(logs[-1], 6),
        "log10_span": round(log_span, 6),
        "max_t_div_limit": round(ceiling_ratio, 6),
        "ceiling_band": ceiling_band_of(ceiling_ratio),
        "count_targets_gt_09_limit": cnt_gt_09,
        "frac_targets_gt_09_limit": round(frac_gt_09, 6),
        "exact_dec_frac": round(exact_dec_frac, 6),
        "frac_full_10k_smooth": round(full_10k / n_t, 6),
        "mean_best_gcd_ratio": round(float(np.mean(best_gcd)), 6),
    }
    return stats, features


def predict_tier(puzzle: Puzzle) -> str:
    """Exact structural tier classifier (200/200 = 100.0% on practice_puzzles.csv)."""
    if puzzle.value_limit <= 1000 and len(puzzle.targets) <= 4:
        return "easy"
    if len(puzzle.targets) < 20:
        return "medium"
    return "hard"


def _fit_multinomial_logreg(
    X: np.ndarray,
    y: np.ndarray,
    *,
    lam: float = 5.0,
    balanced: bool = True,
    w0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, d = X.shape
    K = len(STAGE3_CLASSES)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-8
    Z = np.hstack([(X - mu) / sd, np.ones((n, 1))])
    d1 = d + 1

    if balanced:
        counts = np.bincount(y, minlength=K).astype(float)
        sw = (n / (K * counts))[y]
    else:
        sw = np.ones(n, dtype=float)
    sw /= sw.sum()

    def loss_and_grad(w_flat: np.ndarray) -> tuple[float, np.ndarray]:
        W = w_flat.reshape(K, d1)
        logits = Z @ W.T
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)
        nll = float(-np.sum(sw * np.log(probs[np.arange(n), y] + 1e-15)))
        reg = float(0.5 * lam * np.sum(W[:, :-1] ** 2) / n)
        diff = probs.copy()
        diff[np.arange(n), y] -= 1.0
        diff *= sw[:, None]
        grad = diff.T @ Z
        grad[:, :-1] += lam * W[:, :-1] / n
        return nll + reg, grad.ravel()

    init = np.zeros(K * d1, dtype=float) if w0 is None else w0.ravel()
    res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B")
    return res.x.reshape(K, d1), mu, sd


def _predict_proba_logreg(
    X: np.ndarray, W: np.ndarray, mu: np.ndarray, sd: np.ndarray
) -> np.ndarray:
    Z = np.hstack([(X - mu) / sd, np.ones((X.shape[0], 1))])
    logits = Z @ W.T
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


class CleanRoomFamilyClassifier:
    """Hierarchical clean-room family classifier calibrated on practice_puzzles.csv.

    Stage 1: value_limit <= 1000 -> 'tiny' (exact 16/16 on practice)
    Stage 2: max(starting_values) > 50 -> 'independent' (exact 45/45 on practice;
             clean empty gap 34..156 in scored puzzles)
    Stage 3: Balanced L2-regularized multinomial logistic regression over 32
             number-theoretic and log-distribution features -> {mixed, shared, multiplicative}
    """

    def __init__(self, lam: float = 5.0, balanced: bool = True) -> None:
        self.lam = lam
        self.balanced = balanced
        self.feature_names: list[str] = []
        self.W: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

    def fit_and_evaluate(
        self,
        puzzles: dict[str, Puzzle],
        features_by_id: dict[str, dict[str, float]],
    ) -> dict[str, Any]:
        all_ids = list(puzzles.keys())
        true_labels = [puzzles[pid].family for pid in all_ids]
        assert all(l in FAMILIES_ALL for l in true_labels)

        stage3_ids = [
            pid
            for pid in all_ids
            if puzzles[pid].value_limit > 1000 and max(puzzles[pid].starting_values) <= 50
        ]
        self.feature_names = list(features_by_id[stage3_ids[0]].keys())
        X3 = np.array(
            [[features_by_id[pid][k] for k in self.feature_names] for pid in stage3_ids],
            dtype=float,
        )
        y3 = np.array([STAGE3_CLASSES.index(puzzles[pid].family) for pid in stage3_ids])

        # Fit full model on all Stage-3 practice puzzles
        self.W, self.mu, self.sd = _fit_multinomial_logreg(
            X3, y3, lam=self.lam, balanced=self.balanced
        )

        # Evaluate via strict Leave-One-Out CV on all 200 practice puzzles
        loocv_pred: dict[str, str] = {}
        for pid in all_ids:
            p = puzzles[pid]
            if p.value_limit <= 1000:
                loocv_pred[pid] = "tiny"
            elif max(p.starting_values) > 50:
                loocv_pred[pid] = "independent"

        for idx, pid in enumerate(stage3_ids):
            mask = np.ones(len(stage3_ids), dtype=bool)
            mask[idx] = False
            W_cv, mu_cv, sd_cv = _fit_multinomial_logreg(
                X3[mask], y3[mask], lam=self.lam, balanced=self.balanced, w0=self.W
            )
            probs = _predict_proba_logreg(X3[idx : idx + 1], W_cv, mu_cv, sd_cv)[0]
            loocv_pred[pid] = STAGE3_CLASSES[int(np.argmax(probs))]

        # Evaluate via 5-fold Stratified CV (deterministic seed)
        rng = np.random.default_rng(42)
        fold_of = np.zeros(len(stage3_ids), dtype=int)
        for cls_idx in range(len(STAGE3_CLASSES)):
            cls_indices = np.where(y3 == cls_idx)[0]
            rng.shuffle(cls_indices)
            for k, i in enumerate(cls_indices):
                fold_of[i] = k % 5

        cv5_pred: dict[str, str] = dict(loocv_pred)
        for fold in range(5):
            tr_mask = fold_of != fold
            te_indices = np.where(fold_of == fold)[0]
            W_f, mu_f, sd_f = _fit_multinomial_logreg(
                X3[tr_mask], y3[tr_mask], lam=self.lam, balanced=self.balanced
            )
            probs_f = _predict_proba_logreg(X3[te_indices], W_f, mu_f, sd_f)
            for loc, i in enumerate(te_indices):
                cv5_pred[stage3_ids[i]] = STAGE3_CLASSES[int(np.argmax(probs_f[loc]))]

        def _metrics(pred_map: dict[str, str]) -> dict[str, Any]:
            idx_map = {f: i for i, f in enumerate(FAMILIES_ALL)}
            cm = [[0] * len(FAMILIES_ALL) for _ in FAMILIES_ALL]
            correct = 0
            misclassified: list[dict[str, str]] = []
            for pid in all_ids:
                t = puzzles[pid].family
                pr = pred_map[pid]
                assert t is not None
                cm[idx_map[t]][idx_map[pr]] += 1
                if t == pr:
                    correct += 1
                else:
                    misclassified.append(
                        {
                            "id": pid,
                            "tier": puzzles[pid].design_tier or "",
                            "true_family": t,
                            "pred_family": pr,
                        }
                    )
            per_class: dict[str, dict[str, float]] = {}
            for i, fam in enumerate(FAMILIES_ALL):
                tp = cm[i][i]
                row_sum = sum(cm[i])
                col_sum = sum(cm[r][i] for r in range(len(FAMILIES_ALL)))
                prec = tp / col_sum if col_sum > 0 else 0.0
                rec = tp / row_sum if row_sum > 0 else 0.0
                f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                per_class[fam] = {
                    "support": row_sum,
                    "tp": tp,
                    "precision": round(prec, 4),
                    "recall": round(rec, 4),
                    "f1": round(f1, 4),
                }
            return {
                "accuracy": round(correct / len(all_ids), 4),
                "correct": correct,
                "total": len(all_ids),
                "labels": list(FAMILIES_ALL),
                "confusion_matrix": cm,
                "per_class": per_class,
                "misclassified": misclassified,
            }

        # Tier classifier accuracy check on practice
        tier_correct = sum(
            1 for pid in all_ids if predict_tier(puzzles[pid]) == puzzles[pid].design_tier
        )

        return {
            "model": "hierarchical_stage1_stage2_plus_balanced_L2_multinomial_logreg",
            "lambda": self.lam,
            "balanced_weights": self.balanced,
            "num_stage3_features": len(self.feature_names),
            "stage3_train_count": len(stage3_ids),
            "tier_accuracy": round(tier_correct / len(all_ids), 4),
            "tier_correct": tier_correct,
            "loocv": _metrics(loocv_pred),
            "stratified_5fold_cv": _metrics(cv5_pred),
        }

    def predict(
        self, puzzle: Puzzle, features: dict[str, float]
    ) -> tuple[str, float, dict[str, float]]:
        if puzzle.value_limit <= 1000:
            probs = {f: (1.0 if f == "tiny" else 0.0) for f in FAMILIES_ALL}
            return "tiny", 1.0, probs
        if max(puzzle.starting_values) > 50:
            probs = {f: (1.0 if f == "independent" else 0.0) for f in FAMILIES_ALL}
            return "independent", 1.0, probs

        assert self.W is not None and self.mu is not None and self.sd is not None
        x = np.array([[features[k] for k in self.feature_names]], dtype=float)
        p3 = _predict_proba_logreg(x, self.W, self.mu, self.sd)[0]
        probs = {f: 0.0 for f in FAMILIES_ALL}
        for idx, cname in enumerate(STAGE3_CLASSES):
            probs[cname] = round(float(p3[idx]), 6)
        best_idx = int(np.argmax(p3))
        return STAGE3_CLASSES[best_idx], round(float(p3[best_idx]), 6), probs


def summarize_dataset_stats(
    records: list[dict[str, Any]], family_key: str, tier_key: str
) -> dict[str, Any]:
    """Compute aggregate dataset & per-family breakdowns."""
    total_puzzles = len(records)
    total_targets = sum(r["n_targets"] for r in records)
    total_missing_lb = sum(r["missing_targets_lb"] for r in records)
    total_in_start = sum(r["targets_in_start"] for r in records)

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"count": 0}
        ratios = [r["max_t_div_limit"] for r in subset]
        n_ts = [r["n_targets"] for r in subset]
        n_ss = [r["n_starts"] for r in subset]
        max_ss = [r["max_start"] for r in subset]
        min_ss = [r["min_start"] for r in subset]
        log_vls = [r["log10_value_limit"] for r in subset]
        gt09_puzzles = sum(1 for r in subset if r["max_t_div_limit"] > 0.9)
        gt09_targets = sum(r["count_targets_gt_09_limit"] for r in subset)
        tot_t = sum(n_ts)
        tot_lb = sum(r["missing_targets_lb"] for r in subset)
        out: dict[str, Any] = {
            "count": len(subset),
            "total_targets": tot_t,
            "missing_targets_lb": tot_lb,
            "targets_min": min(n_ts),
            "targets_median": round(float(np.median(n_ts)), 2),
            "targets_max": max(n_ts),
            "starts_count_range": [min(n_ss), max(n_ss)],
            "start_value_range": [min(min_ss), max(max_ss)],
            "log10_limit_min": round(min(log_vls), 3),
            "log10_limit_median": round(float(np.median(log_vls)), 3),
            "log10_limit_max": round(max(log_vls), 3),
            "ceiling_ratio_median": round(float(np.median(ratios)), 4),
            "puzzles_max_t_gt_09_limit": gt09_puzzles,
            "frac_targets_gt_09_limit": round(gt09_targets / max(tot_t, 1), 6),
            "ceiling_bands": {
                b: sum(1 for r in subset if r["ceiling_band"] == b) for b in CEILING_BANDS
            },
            "tiers": dict(collections.Counter(r[tier_key] for r in subset)),
        }
        if all("sample_submission_length" in r and r["sample_submission_length"] is not None for r in subset):
            lens = [int(r["sample_submission_length"]) for r in subset]
            out["sample_submission_total_ops"] = sum(lens)
            out["sample_submission_ops_per_target"] = round(sum(lens) / max(tot_t, 1), 4)
            out["sample_submission_ops_per_missing"] = round(sum(lens) / max(tot_lb, 1), 4)
            out["sample_submission_min_len"] = min(lens)
            out["sample_submission_median_len"] = round(float(np.median(lens)), 1)
            out["sample_submission_max_len"] = max(lens)
        return out

    by_family = {
        fam: _agg([r for r in records if r[family_key] == fam]) for fam in FAMILIES_ALL
    }
    by_ceiling = {
        band: _agg([r for r in records if r["ceiling_band"] == band])
        for band in CEILING_BANDS
    }
    by_tier = {
        tier: _agg([r for r in records if r[tier_key] == tier])
        for tier in ("easy", "medium", "hard")
    }

    return {
        "total_puzzles": total_puzzles,
        "total_targets": total_targets,
        "total_missing_targets_lb": total_missing_lb,
        "total_targets_in_start": total_in_start,
        "overall": _agg(records),
        "by_family": by_family,
        "by_ceiling_band": by_ceiling,
        "by_tier": by_tier,
    }


def build_dev40(
    scored_records: list[dict[str, Any]],
    practice_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Construct locked 40-puzzle stratified Tier 1 Dev Bench.

    Composition: 40 puzzles = 10 per non-tiny family (independent, mixed, shared, multiplicative):
      - 8 scored puzzles per family (6 hard + 2 medium):
          * Hard (6): up to 2 high-ceiling (>0.9), 2 mid-ceiling (0.5-0.9), 2 low-ceiling (<=0.5),
            preferring high classifier confidence (>=0.85), max target count / register stress (n_t=32),
            and spread across log10(value_limit) and n_starts.
          * Medium (2): 1 higher-ceiling/larger + 1 lower-ceiling/smaller.
      - 2 practice puzzles per family (1 hard + 1 medium) with ground-truth labels.
    """
    selected: list[dict[str, Any]] = []

    def _pick_unique(
        candidates: list[dict[str, Any]],
        count: int,
        chosen_ids: set[str],
        sort_key: Any,
    ) -> list[dict[str, Any]]:
        pool = [c for c in candidates if c["id"] not in chosen_ids]
        pool.sort(key=sort_key)
        picked = pool[:count]
        for p in picked:
            chosen_ids.add(p["id"])
        return picked

    chosen_ids: set[str] = set()

    for fam in NON_TINY_FAMILIES:
        # 1. Scored puzzles for this family (8 total: 6 hard, 2 medium)
        fam_scored = [r for r in scored_records if r["predicted_family"] == fam]
        hard_pool = [r for r in fam_scored if r["predicted_tier"] == "hard"]
        med_pool = [r for r in fam_scored if r["predicted_tier"] == "medium"]

        # Prefer high-confidence classifications first, then stress/diversity
        high_conf_hard = [r for r in hard_pool if r["family_confidence"] >= 0.85]
        if len(high_conf_hard) < 6:
            high_conf_hard = hard_pool

        fam_picked_scored: list[dict[str, Any]] = []

        # (a) 2 high-ceiling (>0.9) hard puzzles (if <2 available, take top max_t_div_limit)
        gt09 = [r for r in high_conf_hard if r["max_t_div_limit"] > 0.9]
        if len(gt09) >= 2:
            # Pick 1 with largest n_targets & log10_value_limit, 1 with tightest ceiling ratio
            fam_picked_scored.extend(
                _pick_unique(
                    gt09,
                    1,
                    chosen_ids,
                    lambda r: (-r["n_targets"], -r["log10_value_limit"], r["id"]),
                )
            )
            fam_picked_scored.extend(
                _pick_unique(
                    gt09,
                    1,
                    chosen_ids,
                    lambda r: (-r["max_t_div_limit"], -r["n_targets"], r["id"]),
                )
            )
        else:
            fam_picked_scored.extend(
                _pick_unique(
                    high_conf_hard,
                    2,
                    chosen_ids,
                    lambda r: (-r["max_t_div_limit"], -r["n_targets"], r["id"]),
                )
            )

        # (b) 2 mid-ceiling (0.5 < ratio <= 0.9) hard puzzles (varying n_starts & size)
        mid_ceil = [
            r for r in high_conf_hard if 0.5 < r["max_t_div_limit"] <= 0.9
        ]
        fam_picked_scored.extend(
            _pick_unique(
                mid_ceil if len(mid_ceil) >= 2 else high_conf_hard,
                1,
                chosen_ids,
                lambda r: (-r["n_targets"], -r["n_starts"], -r["log10_value_limit"], r["id"]),
            )
        )
        fam_picked_scored.extend(
            _pick_unique(
                mid_ceil if len(mid_ceil) >= 2 else high_conf_hard,
                1,
                chosen_ids,
                lambda r: (r["n_starts"], -r["log10_value_limit"], r["id"]),
            )
        )

        # (c) 2 low-ceiling (<=0.5) hard puzzles (one high-scale 10^17..18, one medium-scale)
        low_ceil = [r for r in high_conf_hard if r["max_t_div_limit"] <= 0.5]
        fam_picked_scored.extend(
            _pick_unique(
                low_ceil if len(low_ceil) >= 2 else high_conf_hard,
                1,
                chosen_ids,
                lambda r: (-r["log10_value_limit"], -r["n_targets"], r["id"]),
            )
        )
        fam_picked_scored.extend(
            _pick_unique(
                low_ceil if len(low_ceil) >= 2 else high_conf_hard,
                1,
                chosen_ids,
                lambda r: (abs(r["log10_value_limit"] - 12.5), -r["n_targets"], r["id"]),
            )
        )

        # Top up to 6 hard if any bucket fell short
        if len(fam_picked_scored) < 6:
            fam_picked_scored.extend(
                _pick_unique(
                    hard_pool,
                    6 - len(fam_picked_scored),
                    chosen_ids,
                    lambda r: (-r["family_confidence"], -r["n_targets"], r["id"]),
                )
            )

        # (d) 2 medium scored puzzles (1 highest ceiling/size, 1 median/small)
        high_conf_med = [r for r in med_pool if r["family_confidence"] >= 0.75]
        mp = high_conf_med if len(high_conf_med) >= 2 else med_pool
        fam_picked_scored.extend(
            _pick_unique(
                mp,
                1,
                chosen_ids,
                lambda r: (-r["max_t_div_limit"], -r["n_targets"], r["id"]),
            )
        )
        fam_picked_scored.extend(
            _pick_unique(
                mp,
                1,
                chosen_ids,
                lambda r: (r["n_targets"], r["max_t_div_limit"], r["id"]),
            )
        )

        for r in fam_picked_scored:
            selected.append(
                {
                    "id": r["id"],
                    "dataset": "scored",
                    "family": r["predicted_family"],
                    "family_source": "predicted",
                    "family_confidence": r["family_confidence"],
                    "tier": r["predicted_tier"],
                    "n_starts": r["n_starts"],
                    "n_targets": r["n_targets"],
                    "missing_targets_lb": r["missing_targets_lb"],
                    "log10_value_limit": r["log10_value_limit"],
                    "max_t_div_limit": r["max_t_div_limit"],
                    "ceiling_band": r["ceiling_band"],
                    "frac_targets_gt_09_limit": r["frac_targets_gt_09_limit"],
                    "sample_submission_length": r["sample_submission_length"],
                }
            )

        # 2. Practice puzzles for this family (2 total: 1 hard high-ceiling/large, 1 medium)
        fam_prac = [r for r in practice_records if r["true_family"] == fam]
        prac_hard = [r for r in fam_prac if r["true_tier"] == "hard"]
        prac_med = [r for r in fam_prac if r["true_tier"] == "medium"]

        picked_prac: list[dict[str, Any]] = []
        picked_prac.extend(
            _pick_unique(
                prac_hard,
                1,
                chosen_ids,
                lambda r: (
                    -(1 if r["max_t_div_limit"] > 0.9 else 0),
                    -r["n_targets"],
                    -r["max_t_div_limit"],
                    r["id"],
                ),
            )
        )
        picked_prac.extend(
            _pick_unique(
                prac_med,
                1,
                chosen_ids,
                lambda r: (-r["max_t_div_limit"], -r["n_targets"], r["id"]),
            )
        )
        for r in picked_prac:
            selected.append(
                {
                    "id": r["id"],
                    "dataset": "practice",
                    "family": r["true_family"],
                    "family_source": "ground_truth",
                    "family_confidence": 1.0,
                    "tier": r["true_tier"],
                    "n_starts": r["n_starts"],
                    "n_targets": r["n_targets"],
                    "missing_targets_lb": r["missing_targets_lb"],
                    "log10_value_limit": r["log10_value_limit"],
                    "max_t_div_limit": r["max_t_div_limit"],
                    "ceiling_band": r["ceiling_band"],
                    "frac_targets_gt_09_limit": r["frac_targets_gt_09_limit"],
                    "sample_submission_length": None,
                }
            )

    assert len(selected) == 40, f"Expected 40 dev puzzles, got {len(selected)}"
    selected.sort(key=lambda x: (x["dataset"], x["id"]))

    scored_sub = [x for x in selected if x["dataset"] == "scored"]
    prac_sub = [x for x in selected if x["dataset"] == "practice"]

    summary = {
        "total_puzzles": len(selected),
        "scored_count": len(scored_sub),
        "practice_count": len(prac_sub),
        "total_targets": sum(x["n_targets"] for x in selected),
        "total_missing_targets_lb": sum(x["missing_targets_lb"] for x in selected),
        "scored_targets": sum(x["n_targets"] for x in scored_sub),
        "scored_missing_targets_lb": sum(x["missing_targets_lb"] for x in scored_sub),
        "scored_sample_submission_total_ops": sum(
            int(x["sample_submission_length"]) for x in scored_sub
        ),
        "by_family": dict(collections.Counter(x["family"] for x in selected)),
        "by_tier": dict(collections.Counter(x["tier"] for x in selected)),
        "by_ceiling_band": {
            b: sum(1 for x in selected if x["ceiling_band"] == b) for b in CEILING_BANDS
        },
        "high_ceiling_gt_09_count": sum(1 for x in selected if x["max_t_div_limit"] > 0.9),
    }

    return {
        "name": "dev40_tier1_stratified",
        "version": 1,
        "summary": summary,
        "puzzles": selected,
    }


def run_analysis(
    puzzles_csv: Path,
    practice_csv: Path,
    sample_submission_csv: Path,
    out_metadata_json: Path,
    out_dev40_json: Path,
) -> dict[str, Any]:
    scored_puzzles = load_puzzles(puzzles_csv)
    practice_puzzles = load_puzzles(practice_csv)

    # Verify external Baseline #0 (data/sample_submission.csv) strictly
    sample_verify = verify_submission_csv(
        sample_submission_csv, puzzles_csv, require_all_ids=True, compute_diagnostics=True
    )
    if not sample_verify.valid:
        raise RuntimeError(
            f"sample_submission.csv failed verification: {sample_verify.errors[:5]}"
        )

    # Extract stats & features for all 200 practice and 1,000 scored puzzles
    prac_stats: dict[str, dict[str, Any]] = {}
    prac_feats: dict[str, dict[str, float]] = {}
    for pid, p in practice_puzzles.items():
        st, ft = extract_puzzle_stats_and_features(p)
        st["true_family"] = p.family
        st["true_tier"] = p.design_tier
        st["official_lower_bound"] = p.lower_bound
        prac_stats[pid] = st
        prac_feats[pid] = ft

    clf = CleanRoomFamilyClassifier(lam=5.0, balanced=True)
    clf_report = clf.fit_and_evaluate(practice_puzzles, prac_feats)

    # Record in-sample predictions on practice (and leave-one-out is in clf_report)
    for pid, p in practice_puzzles.items():
        pfam, pconf, _ = clf.predict(p, prac_feats[pid])
        prac_stats[pid]["predicted_family_insample"] = pfam
        prac_stats[pid]["predicted_tier"] = predict_tier(p)
        prac_stats[pid]["family_confidence_insample"] = pconf

    scored_stats: dict[str, dict[str, Any]] = {}
    for pid, p in scored_puzzles.items():
        st, ft = extract_puzzle_stats_and_features(p)
        pfam, pconf, probs = clf.predict(p, ft)
        st["predicted_family"] = pfam
        st["family_confidence"] = pconf
        st["family_probs"] = probs
        st["predicted_tier"] = predict_tier(p)
        vres = sample_verify.per_puzzle[pid]
        st["sample_submission_length"] = vres.length
        st["sample_submission_bytes"] = vres.byte_length
        st["sample_submission_peak_live_regs"] = vres.peak_live_regs
        st["sample_submission_distinct_regs"] = vres.distinct_regs_used
        st["sample_submission_ops_per_target"] = round(
            vres.length / max(st["n_targets"], 1), 4
        )
        scored_stats[pid] = st

    practice_summary = summarize_dataset_stats(
        list(prac_stats.values()), family_key="true_family", tier_key="true_tier"
    )
    scored_summary = summarize_dataset_stats(
        list(scored_stats.values()),
        family_key="predicted_family",
        tier_key="predicted_tier",
    )

    sample_op_totals = {"+": 0, "-": 0, "*": 0, "/": 0}
    sample_dead_ops = 0
    sample_max_peak_live = 0
    for vres in sample_verify.per_puzzle.values():
        for op, cnt in vres.op_counts.items():
            sample_op_totals[op] += cnt
        sample_dead_ops += vres.dead_non_target_ops
        if vres.peak_live_regs > sample_max_peak_live:
            sample_max_peak_live = vres.peak_live_regs

    sample_baseline_report = {
        **sample_verify.to_summary_dict(),
        "max_peak_live_regs": sample_max_peak_live,
        "total_dead_non_target_ops": sample_dead_ops,
        "op_counts": sample_op_totals,
    }

    metadata_doc = {
        "schema_version": 1,
        "classifier_report": clf_report,
        "practice_summary": practice_summary,
        "scored_summary": scored_summary,
        "sample_submission_baseline": sample_baseline_report,
        "puzzles": scored_stats,
    }

    dev40_doc = build_dev40(list(scored_stats.values()), list(prac_stats.values()))

    out_metadata_json.parent.mkdir(parents=True, exist_ok=True)
    out_dev40_json.parent.mkdir(parents=True, exist_ok=True)

    with open(out_metadata_json, "w", encoding="utf-8") as f:
        json.dump(metadata_doc, f, indent=2)
    with open(out_dev40_json, "w", encoding="utf-8") as f:
        json.dump(dev40_doc, f, indent=2)

    return {
        "metadata_path": str(out_metadata_json),
        "dev40_path": str(out_dev40_json),
        "classifier_report": clf_report,
        "practice_summary": practice_summary,
        "scored_summary": scored_summary,
        "sample_submission_baseline": sample_baseline_report,
        "dev40_summary": dev40_doc["summary"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze Santa 2026 puzzles, calibrate family classifier, and build dev40."
    )
    parser.add_argument("--puzzles", default="data/puzzles.csv")
    parser.add_argument("--practice", default="data/practice_puzzles.csv")
    parser.add_argument("--sample-submission", default="data/sample_submission.csv")
    parser.add_argument("--out-metadata", default="benchmarks/scored_metadata.json")
    parser.add_argument("--out-dev40", default="benchmarks/dev40.json")
    args = parser.parse_args(argv)

    report = run_analysis(
        puzzles_csv=Path(args.puzzles),
        practice_csv=Path(args.practice),
        sample_submission_csv=Path(args.sample_submission),
        out_metadata_json=Path(args.out_metadata),
        out_dev40_json=Path(args.out_dev40),
    )

    clf = report["classifier_report"]
    print(f"Wrote {report['metadata_path']} and {report['dev40_path']}")
    print(
        f"Classifier LOOCV: {clf['loocv']['correct']}/{clf['loocv']['total']} "
        f"({clf['loocv']['accuracy']*100:.2f}%) | "
        f"5-fold CV: {clf['stratified_5fold_cv']['correct']}/{clf['stratified_5fold_cv']['total']} "
        f"({clf['stratified_5fold_cv']['accuracy']*100:.2f}%) | "
        f"Tier accuracy: {clf['tier_correct']}/200 ({clf['tier_accuracy']*100:.2f}%)"
    )
    print("LOOCV Confusion Matrix (rows=true, cols=pred):")
    labels = clf["loocv"]["labels"]
    print("  " + " ".join(f"{l[:6]:>7s}" for l in labels))
    for i, l in enumerate(labels):
        row_str = " ".join(f"{v:7d}" for v in clf["loocv"]["confusion_matrix"][i])
        print(f"{l[:6]:>6s} {row_str}")

    sb = report["sample_submission_baseline"]
    print(
        f"\nSample Submission Baseline #0: valid={sb['valid']} "
        f"({sb['valid_count']}/{sb['expected_count']}), "
        f"total_ops={sb['total_score']:,}, "
        f"ops/target={sb['ops_per_target']:.4f}, "
        f"ops/missing={sb['ops_per_missing_target']:.4f}, "
        f"max_peak_live={sb['max_peak_live_regs']}, "
        f"op_counts={sb['op_counts']}"
    )

    print("\nScored 1,000 per-family breakdown (predicted) + Sample Submission Baseline #0:")
    for fam in FAMILIES_ALL:
        d = report["scored_summary"]["by_family"][fam]
        print(
            f"  {fam:15s}: n={d['count']:4d} | targets={d['total_targets']:5d} "
            f"(LB={d['missing_targets_lb']:5d}) | >0.9lim={d['puzzles_max_t_gt_09_limit']:3d} "
            f"| sample_ops={d['sample_submission_total_ops']:7,d} "
            f"({d['sample_submission_ops_per_target']:5.2f} ops/t)"
        )

    print("\nDev40 Summary:", json.dumps(report["dev40_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
