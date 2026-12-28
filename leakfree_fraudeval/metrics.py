"""Fraud-appropriate ranking metrics, paired bootstrap intervals, and residual catches.

PR-AUC is average precision: the step-wise area under the precision-recall
curve, which does not interpolate between operating points.

Recall@FPR uses the lowest score threshold whose false-positive rate is at
most the requested rate. Ties are handled conservatively: a tied score is
included only if doing so keeps the false-positive rate within the limit.

Precision@K% looks at the top K percent of rows by score. The number of rows
is ceil(K / 100 * n), at least 1.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np


def _binary_labels(y: Sequence) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError("y must be one-dimensional")
    uniq = set(np.unique(arr).tolist())
    if not uniq.issubset({0, 1, 0.0, 1.0, False, True}):
        raise ValueError("y must contain only 0 and 1")
    return arr.astype(np.int8)


def _scores(score: Sequence, n: int) -> np.ndarray:
    arr = np.asarray(score, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != n:
        raise ValueError("scores must be one-dimensional and match y")
    if not np.isfinite(arr).all():
        raise ValueError("scores contain non-finite values")
    return arr


def pr_auc(y: Sequence, score: Sequence) -> float:
    """Average precision. Returns NaN if there are no positive labels."""
    y_arr = _binary_labels(y)
    s = _scores(score, y_arr.shape[0])
    n_pos = int(y_arr.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y_arr[order]
    s_sorted = s[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    # Evaluate at distinct score thresholds so ties share one operating point.
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), y_sorted.size - 1]
    tp_d = tp[distinct].astype(np.float64)
    fp_d = fp[distinct].astype(np.float64)
    precision = tp_d / np.maximum(tp_d + fp_d, 1.0)
    recall = tp_d / n_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def roc_auc(y: Sequence, score: Sequence) -> float:
    """ROC AUC via the Mann-Whitney statistic, with average ranks for ties."""
    y_arr = _binary_labels(y)
    s = _scores(score, y_arr.shape[0])
    n_pos = int(y_arr.sum())
    n_neg = int(y_arr.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(s.size, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < s.size:
        j = i + 1
        while j < s.size and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos = float(ranks[y_arr == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def recall_at_fpr(y: Sequence, score: Sequence, fpr: float) -> float:
    """Recall at the most inclusive threshold whose FPR is <= fpr."""
    if not (0.0 <= fpr <= 1.0):
        raise ValueError("fpr must be between 0 and 1")
    y_arr = _binary_labels(y)
    s = _scores(score, y_arr.shape[0])
    n_pos = int(y_arr.sum())
    neg = s[y_arr == 0]
    if n_pos == 0 or neg.size == 0:
        return float("nan")
    allowed = int(np.floor(fpr * neg.size + 1e-12))
    neg_sorted = np.sort(neg)[::-1]
    if allowed <= 0:
        threshold = np.nextafter(neg_sorted[0], np.inf)
    else:
        # Candidate threshold is the allowed-th highest negative score.
        # If ties would push the false-positive count above allowed, move
        # the threshold just above that tied score.
        candidate = neg_sorted[allowed - 1]
        fp_if_included = int(np.sum(neg >= candidate))
        if fp_if_included <= allowed:
            threshold = candidate
        else:
            threshold = np.nextafter(candidate, np.inf)
    caught = int(np.sum((y_arr == 1) & (s >= threshold)))
    return caught / n_pos


def precision_at_k(y: Sequence, score: Sequence, k_percent: float) -> float:
    """Precision among the top k_percent of rows ranked by score."""
    if not (0.0 < k_percent <= 100.0):
        raise ValueError("k_percent must be in (0, 100]")
    y_arr = _binary_labels(y)
    s = _scores(score, y_arr.shape[0])
    k = max(1, int(np.ceil(k_percent / 100.0 * y_arr.size - 1e-12)))
    order = np.argsort(-s, kind="mergesort")
    return float(y_arr[order[:k]].sum() / k)


def flagged_mask(
    y: Sequence,
    score: Sequence,
    *,
    mode: str = "fpr",
    fpr: float = 0.05,
    k_percent: float = 5.0,
) -> np.ndarray:
    """Boolean mask of rows flagged at a fixed operating point."""
    y_arr = _binary_labels(y)
    s = _scores(score, y_arr.shape[0])
    if mode == "topk":
        if not (0.0 < k_percent <= 100.0):
            raise ValueError("k_percent must be in (0, 100]")
        k = max(1, int(np.ceil(k_percent / 100.0 * y_arr.size - 1e-12)))
        order = np.argsort(-s, kind="mergesort")
        mask = np.zeros(y_arr.size, dtype=bool)
        mask[order[:k]] = True
        return mask
    if mode != "fpr":
        raise ValueError("mode must be 'fpr' or 'topk'")
    if not (0.0 <= fpr <= 1.0):
        raise ValueError("fpr must be between 0 and 1")
    neg = s[y_arr == 0]
    if neg.size == 0:
        return np.zeros(y_arr.size, dtype=bool)
    allowed = int(np.floor(fpr * neg.size + 1e-12))
    neg_sorted = np.sort(neg)[::-1]
    if allowed <= 0:
        threshold = np.nextafter(neg_sorted[0], np.inf)
    else:
        candidate = neg_sorted[allowed - 1]
        fp_if_included = int(np.sum(neg >= candidate))
        threshold = candidate if fp_if_included <= allowed else np.nextafter(candidate, np.inf)
    return s >= threshold


def complementary_catch(
    y: Sequence,
    score_baseline: Sequence,
    score_candidate: Sequence,
    *,
    mode: str = "fpr",
    fpr: float = 0.05,
    k_percent: float = 5.0,
) -> dict:
    """Break down frauds caught by the baseline, the candidate, both, or neither.

    The operating point is chosen separately for each model, either at a
    fixed false-positive rate or at a fixed top-K percent. Counts are over
    positive labels only.
    """
    y_arr = _binary_labels(y)
    base_flag = flagged_mask(y_arr, score_baseline, mode=mode, fpr=fpr, k_percent=k_percent)
    cand_flag = flagged_mask(y_arr, score_candidate, mode=mode, fpr=fpr, k_percent=k_percent)
    pos = y_arr == 1
    both = int(np.sum(pos & base_flag & cand_flag))
    baseline_only = int(np.sum(pos & base_flag & ~cand_flag))
    candidate_only = int(np.sum(pos & ~base_flag & cand_flag))
    neither = int(np.sum(pos & ~base_flag & ~cand_flag))
    n_pos = int(pos.sum())
    return {
        "mode": mode,
        "fpr": float(fpr) if mode == "fpr" else None,
        "k_percent": float(k_percent) if mode == "topk" else None,
        "n_pos": n_pos,
        "both": both,
        "baseline_only": baseline_only,
        "candidate_only": candidate_only,
        "neither": neither,
        "candidate_complement_share": (candidate_only / n_pos) if n_pos else float("nan"),
        "baseline_complement_share": (baseline_only / n_pos) if n_pos else float("nan"),
    }


def metric_bundle(y: Sequence, score: Sequence) -> dict:
    """Compute the standard fraud metric set for one score vector."""
    return {
        "pr_auc": pr_auc(y, score),
        "roc_auc": roc_auc(y, score),
        "recall_at_1pct_fpr": recall_at_fpr(y, score, 0.01),
        "recall_at_5pct_fpr": recall_at_fpr(y, score, 0.05),
        "precision_at_1pct": precision_at_k(y, score, 1.0),
        "precision_at_5pct": precision_at_k(y, score, 5.0),
    }


def paired_bootstrap_ci(
    y: Sequence,
    score_a: Sequence,
    score_b: Sequence,
    metric: Callable[[Sequence, Sequence], float] = pr_auc,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    block_ids: Sequence | None = None,
) -> dict:
    """Paired bootstrap confidence interval for metric(b) - metric(a).

    The same resampled rows are scored by both models. If block_ids is given,
    whole blocks (for example days) are resampled instead of individual rows.
    Resamples that contain only one class are redrawn, up to a fixed limit.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    y_arr = _binary_labels(y)
    a = _scores(score_a, y_arr.shape[0])
    b = _scores(score_b, y_arr.shape[0])
    observed = float(metric(y_arr, b) - metric(y_arr, a))

    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    attempts = 0
    max_attempts = n_boot * 20

    if block_ids is None:
        n = y_arr.size
        while len(diffs) < n_boot and attempts < max_attempts:
            attempts += 1
            idx = rng.integers(0, n, size=n)
            y_s = y_arr[idx]
            if y_s.min() == y_s.max():
                continue
            diffs.append(float(metric(y_s, b[idx]) - metric(y_s, a[idx])))
    else:
        blocks = np.asarray(block_ids)
        if blocks.shape[0] != y_arr.shape[0]:
            raise ValueError("block_ids must match y in length")
        unique_blocks = np.unique(blocks)
        members = {blk: np.flatnonzero(blocks == blk) for blk in unique_blocks}
        n_blocks = unique_blocks.size
        while len(diffs) < n_boot and attempts < max_attempts:
            attempts += 1
            chosen = rng.choice(unique_blocks, size=n_blocks, replace=True)
            idx = np.concatenate([members[blk] for blk in chosen])
            y_s = y_arr[idx]
            if y_s.size == 0 or y_s.min() == y_s.max():
                continue
            diffs.append(float(metric(y_s, b[idx]) - metric(y_s, a[idx])))

    if len(diffs) < n_boot:
        raise ValueError("could not draw enough bootstrap samples with both classes")
    arr = np.asarray(diffs, dtype=np.float64)
    low = float(np.quantile(arr, alpha / 2.0))
    high = float(np.quantile(arr, 1.0 - alpha / 2.0))
    return {
        "difference": observed,
        "ci_low": low,
        "ci_high": high,
        "alpha": float(alpha),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "block_bootstrap": block_ids is not None,
        "ci_excludes_zero": bool(low > 0 or high < 0),
    }
