"""Automated leakage audits for fraud evaluation.

These checks look for common ways future or target information enters a
feature table. They do not inspect how a feature was computed. A clean audit
is necessary, not sufficient: a feature can still leak in a way that does not
match these patterns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np


class LeakageError(AssertionError):
    """Raised when an audit finds leakage and the caller asked to fail."""


@dataclass
class AuditFinding:
    check: str
    passed: bool
    detail: str

    def to_dict(self) -> dict:
        return {"check": self.check, "passed": self.passed, "detail": self.detail}


@dataclass
class AuditReport:
    findings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(f.passed for f in self.findings)

    def add(self, check: str, passed: bool, detail: str) -> None:
        self.findings.append(AuditFinding(check, passed, detail))

    def to_dict(self) -> dict:
        return {"ok": self.ok, "findings": [f.to_dict() for f in self.findings]}

    def raise_if_failed(self) -> None:
        failed = [f for f in self.findings if not f.passed]
        if failed:
            raise LeakageError("; ".join(f"{f.check}: {f.detail}" for f in failed))


def _numeric_matrix(features) -> tuple[np.ndarray, list[str]]:
    if isinstance(features, Mapping):
        names = list(features.keys())
        cols = [np.asarray(features[name], dtype=np.float64) for name in names]
        if not cols:
            return np.zeros((0, 0)), []
        mat = np.column_stack(cols)
        return mat, [str(n) for n in names]
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise LeakageError("features must be a 1D/2D array or a mapping of columns")
    names = [f"feature_{i}" for i in range(arr.shape[1])]
    return arr, names


def check_target_leakage(
    features,
    y: Sequence,
    *,
    corr_threshold: float = 0.999,
) -> AuditReport:
    """Flag feature columns that copy the target or are nearly identical to it.

    A column fails if it equals the target on every finite row, or has absolute
    correlation at least corr_threshold. An affine copy of the target has
    absolute correlation 1, so it is caught by the correlation rule.
    """
    report = AuditReport()
    y_arr = np.asarray(y, dtype=np.float64)
    mat, names = _numeric_matrix(features)
    if mat.shape[0] != y_arr.shape[0]:
        raise LeakageError("features and y must have the same number of rows")
    if mat.shape[1] == 0:
        report.add("target_leakage", True, "no feature columns supplied")
        return report

    for j, name in enumerate(names):
        col = mat[:, j]
        mask = np.isfinite(col) & np.isfinite(y_arr)
        if mask.sum() < 2:
            report.add("target_leakage", True, f"{name}: too few finite rows to compare")
            continue
        c = col[mask]
        t = y_arr[mask]
        if np.array_equal(c, t):
            report.add("target_leakage", False, f"{name} is identical to the target")
            continue
        if np.std(t) > 0 and np.std(c) > 0:
            corr = float(np.corrcoef(c, t)[0, 1])
            if np.isfinite(corr) and abs(corr) >= corr_threshold:
                report.add(
                    "target_leakage",
                    False,
                    f"{name} is nearly identical to the target (|corr|={abs(corr):.6f})",
                )
                continue
        report.add("target_leakage", True, f"{name} is not a copy of the target")
    return report


def check_entity_target_leakage(
    entity_ids: Sequence,
    times: Sequence,
    y: Sequence,
    feature: Sequence,
    *,
    atol: float = 1e-8,
    min_match_rate: float = 0.98,
) -> AuditReport:
    """Flag a feature that reproduces an entity target rate from current or future labels.

    For each row, two leaky references are computed from the same entity:
    the mean label over rows at the same time or later, and the mean label
    over strictly later rows. If the feature matches either reference on at
    least min_match_rate of comparable rows, the check fails.

    A past-only entity rate is not flagged by this check.
    """
    report = AuditReport()
    ent = np.asarray(entity_ids)
    t = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    feat = np.asarray(feature, dtype=np.float64)
    n = y_arr.shape[0]
    if not (ent.shape[0] == t.shape[0] == feat.shape[0] == n):
        raise LeakageError("entity_ids, times, y, and feature must have the same length")

    current_or_future = np.full(n, np.nan)
    future_only = np.full(n, np.nan)
    for i in range(n):
        same = ent == ent[i]
        cur = same & (t >= t[i])
        fut = same & (t > t[i])
        if cur.any():
            current_or_future[i] = float(y_arr[cur].mean())
        if fut.any():
            future_only[i] = float(y_arr[fut].mean())

    def _match_rate(reference: np.ndarray) -> tuple[float, int]:
        mask = np.isfinite(reference) & np.isfinite(feat)
        if not mask.any():
            return 0.0, 0
        matched = np.isclose(feat[mask], reference[mask], atol=atol, rtol=0.0)
        return float(matched.mean()), int(mask.sum())

    rate_cur, n_cur = _match_rate(current_or_future)
    rate_fut, n_fut = _match_rate(future_only)
    leaked = (n_cur > 0 and rate_cur >= min_match_rate) or (
        n_fut > 0 and rate_fut >= min_match_rate
    )
    detail = (
        f"match rate vs current-or-future entity label mean={rate_cur:.4f} "
        f"({n_cur} rows); vs future-only entity label mean={rate_fut:.4f} ({n_fut} rows)"
    )
    report.add("entity_target_leakage", not leaked, detail)
    return report


def check_future_timestamps(
    prediction_time: Sequence,
    feature_time: Sequence,
    *,
    allow_equal: bool = True,
) -> AuditReport:
    """Flag rows whose feature timestamp is later than the prediction time.

    Equal timestamps are allowed by default, because a feature observed at the
    prediction time can be legitimate. Set allow_equal=False to require the
    feature timestamp to be strictly earlier.
    """
    report = AuditReport()
    pred = np.asarray(prediction_time, dtype=np.float64)
    feat = np.asarray(feature_time, dtype=np.float64)
    if pred.shape != feat.shape:
        raise LeakageError("prediction_time and feature_time must have the same shape")
    if allow_equal:
        bad = feat > pred
        rule = "feature_time > prediction_time"
    else:
        bad = feat >= pred
        rule = "feature_time >= prediction_time"
    n_bad = int(np.sum(bad))
    report.add(
        "future_timestamp",
        n_bad == 0,
        "no future feature timestamps" if n_bad == 0 else f"{n_bad} row(s) violate {rule}",
    )
    return report


def check_fit_scope(
    fit_indices: Sequence,
    evaluation_indices: Sequence,
    *,
    times: Sequence | None = None,
    fit_split_labels: Sequence | None = None,
) -> AuditReport:
    """Flag a scaler or encoder fitted on validation or test rows.

    fit_indices are the rows used to fit the transformer.
    evaluation_indices are validation and/or test rows, which must not be
    part of the fit.

    If times is given, every fit row must also be strictly earlier than
    every evaluation row. If fit_split_labels is given, every fitted row
    must be labelled train.
    """
    report = AuditReport()
    fit = np.asarray(fit_indices, dtype=np.int64)
    ev = np.asarray(evaluation_indices, dtype=np.int64)
    overlap = np.intersect1d(fit, ev)
    report.add(
        "fit_scope_overlap",
        overlap.size == 0,
        "fit rows do not include evaluation rows"
        if overlap.size == 0
        else f"{overlap.size} evaluation row(s) were used to fit the transformer",
    )

    if fit_split_labels is not None:
        labels = np.asarray(fit_split_labels).astype(str)
        if labels.shape[0] != fit.shape[0]:
            raise LeakageError("fit_split_labels must have one label per fit index")
        bad = labels != "train"
        report.add(
            "fit_scope_split",
            not np.any(bad),
            "transformer was fit on training rows only"
            if not np.any(bad)
            else f"{int(bad.sum())} fitted row(s) are not in the train split",
        )

    if times is not None:
        t = np.asarray(times, dtype=np.float64)
        if fit.size and ev.size:
            latest_fit = float(t[fit].max())
            earliest_eval = float(t[ev].min())
            ok = latest_fit < earliest_eval
            report.add(
                "fit_scope_time",
                ok,
                "all fit rows are strictly earlier than evaluation rows"
                if ok
                else (
                    f"a fitted row at time {latest_fit} is not strictly earlier "
                    f"than the first evaluation row at {earliest_eval}"
                ),
            )
    return report


def run_leakage_audit(
    *,
    features=None,
    y: Sequence | None = None,
    entity_ids: Sequence | None = None,
    times: Sequence | None = None,
    entity_feature: Sequence | None = None,
    prediction_time: Sequence | None = None,
    feature_time: Sequence | None = None,
    fit_indices: Sequence | None = None,
    evaluation_indices: Sequence | None = None,
    fit_split_labels: Sequence | None = None,
    raise_on_error: bool = True,
) -> AuditReport:
    """Run whichever leakage checks have the inputs they need."""
    report = AuditReport()
    if features is not None and y is not None:
        report.findings.extend(check_target_leakage(features, y).findings)
    if (
        entity_ids is not None
        and times is not None
        and y is not None
        and entity_feature is not None
    ):
        report.findings.extend(
            check_entity_target_leakage(entity_ids, times, y, entity_feature).findings
        )
    if prediction_time is not None and feature_time is not None:
        report.findings.extend(check_future_timestamps(prediction_time, feature_time).findings)
    if fit_indices is not None and evaluation_indices is not None:
        report.findings.extend(
            check_fit_scope(
                fit_indices,
                evaluation_indices,
                times=times,
                fit_split_labels=fit_split_labels,
            ).findings
        )
    if not report.findings:
        raise LeakageError("no leakage checks were requested")
    if raise_on_error:
        report.raise_if_failed()
    return report
