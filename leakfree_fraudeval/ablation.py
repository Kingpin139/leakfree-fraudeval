"""Ablation runner for predictions on one shared temporal split.

The runner does not train models. It accepts labels, timestamps, split labels,
and prediction scores from a baseline and one or more candidates. It checks
that the split is chronological, scores every model on the same evaluation
rows, and writes a structured comparison.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from .metrics import complementary_catch, metric_bundle, paired_bootstrap_ci, pr_auc
from .splits import TemporalSplitError, check_same_split, validate_temporal_split


def _subset(values: Sequence, mask: np.ndarray) -> np.ndarray:
    return np.asarray(values)[mask]


def run_ablation(
    y: Sequence,
    times: Sequence,
    split: Sequence,
    baseline_scores: Sequence,
    candidate_scores: Mapping[str, Sequence] | Sequence,
    *,
    baseline_name: str = "baseline",
    eval_split: str = "test",
    purge_gap: float = 0.0,
    label_available_time: Sequence | None = None,
    candidate_split: Sequence | None = None,
    n_boot: int = 500,
    seed: int = 0,
    block_ids: Sequence | None = None,
    catch_mode: str = "fpr",
    catch_fpr: float = 0.05,
) -> dict:
    """Compare baseline and candidate predictions on one temporal split.

    candidate_scores may be a mapping of name to scores, or a single score
    vector, which is named "candidate".
    If candidate_split is given, it must match split exactly.
    Metrics are computed on rows labelled eval_split, which defaults to test.
    """
    if eval_split not in {"train", "val", "test"}:
        raise ValueError("eval_split must be train, val, or test")
    split_report = validate_temporal_split(
        times,
        split,
        purge_gap=purge_gap,
        label_available_time=label_available_time,
    )
    if candidate_split is not None:
        check_same_split(split, candidate_split)

    labels = np.asarray(split).astype(str)
    y_arr = np.asarray(y)
    if y_arr.shape[0] != labels.shape[0]:
        raise ValueError("y and split must have the same length")
    mask = labels == eval_split
    if not mask.any():
        raise TemporalSplitError(f"evaluation split {eval_split} is empty")

    if not isinstance(candidate_scores, Mapping):
        candidates = {"candidate": candidate_scores}
    else:
        candidates = dict(candidate_scores)
    if not candidates:
        raise ValueError("at least one candidate score vector is required")

    y_eval = _subset(y_arr, mask)
    base_eval = _subset(baseline_scores, mask)
    blocks_eval = None if block_ids is None else _subset(block_ids, mask)

    rows = []
    base_metrics = metric_bundle(y_eval, base_eval)
    rows.append({"model": baseline_name, "role": "baseline", **base_metrics})

    comparisons = []
    for name, scores in candidates.items():
        cand_eval = _subset(scores, mask)
        cand_metrics = metric_bundle(y_eval, cand_eval)
        rows.append({"model": str(name), "role": "candidate", **cand_metrics})
        ci = paired_bootstrap_ci(
            y_eval,
            base_eval,
            cand_eval,
            pr_auc,
            n_boot=n_boot,
            seed=seed,
            block_ids=blocks_eval,
        )
        catches = complementary_catch(
            y_eval,
            base_eval,
            cand_eval,
            mode=catch_mode,
            fpr=catch_fpr,
        )
        comparisons.append(
            {
                "candidate": str(name),
                "baseline": baseline_name,
                "eval_split": eval_split,
                "pr_auc_difference": ci,
                "complementary_catch": catches,
            }
        )

    return {
        "eval_split": eval_split,
        "n_eval": int(mask.sum()),
        "n_eval_pos": int(np.asarray(y_eval).astype(int).sum()),
        "split": split_report.to_dict(),
        "metrics": rows,
        "comparisons": comparisons,
    }


def ablation_to_json(result: Mapping, path: str | Path | None = None) -> str:
    """Serialize an ablation result. Optionally write it to path."""
    text = json.dumps(result, indent=2, sort_keys=True)
    if path is not None:
        Path(path).write_text(text + "\n", encoding="utf-8")
    return text


def _fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if np.isnan(value):
            return "nan"
        return f"{value:.4f}"
    return str(value)


def ablation_to_markdown(result: Mapping) -> str:
    """Render an ablation result as Markdown tables."""
    lines = [
        f"Evaluation split: {result['eval_split']} "
        f"({result['n_eval']} rows, {result['n_eval_pos']} positives)",
        "",
        "| Model | Role | PR-AUC | ROC-AUC | Recall@1% FPR | Recall@5% FPR | Precision@1% | Precision@5% |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["metrics"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model"]),
                    str(row["role"]),
                    _fmt(row["pr_auc"]),
                    _fmt(row["roc_auc"]),
                    _fmt(row["recall_at_1pct_fpr"]),
                    _fmt(row["recall_at_5pct_fpr"]),
                    _fmt(row["precision_at_1pct"]),
                    _fmt(row["precision_at_5pct"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "| Candidate vs baseline | PR-AUC difference | 95% CI | CI excludes 0 | Candidate-only catches | Baseline-only catches | Both | Neither |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for comp in result["comparisons"]:
        ci = comp["pr_auc_difference"]
        catch = comp["complementary_catch"]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{comp['candidate']} vs {comp['baseline']}",
                    _fmt(ci["difference"]),
                    f"[{_fmt(ci['ci_low'])}, {_fmt(ci['ci_high'])}]",
                    "yes" if ci["ci_excludes_zero"] else "no",
                    str(catch["candidate_only"]),
                    str(catch["baseline_only"]),
                    str(catch["both"]),
                    str(catch["neither"]),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
