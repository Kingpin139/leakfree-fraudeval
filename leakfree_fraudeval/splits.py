"""Strict temporal split validation.

A leak-free fraud evaluation keeps whole time periods apart:

    max(train_time) < min(val_time) <= max(val_time) < min(test_time)

Rows that share a timestamp must not be split across periods, because their
order is ambiguous. An optional purge gap requires empty time between periods,
which is the usual way to respect a label delay: a training label is only
usable once the delay has passed, so validation must start after that delay.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

SPLIT_NAMES = ("train", "val", "test")


class TemporalSplitError(AssertionError):
    """Raised when a split overlaps in time, is out of order, or leaks the future."""


@dataclass
class SplitReport:
    ok: bool
    counts: dict
    bounds: dict
    gaps: dict
    purge_gap: float
    issues: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "counts": self.counts,
            "bounds": self.bounds,
            "gaps": self.gaps,
            "purge_gap": self.purge_gap,
            "issues": list(self.issues),
        }


def _as_float_array(values: Sequence, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise TemporalSplitError(f"{name} must be one-dimensional")
    if arr.size == 0:
        raise TemporalSplitError(f"{name} is empty")
    if np.issubdtype(arr.dtype, np.datetime64):
        if np.isnat(arr).any():
            raise TemporalSplitError(f"{name} contains missing timestamps")
        return arr.astype("datetime64[ns]").astype(np.int64).astype(np.float64)
    try:
        out = arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise TemporalSplitError(f"{name} must be numeric or datetime64") from exc
    if not np.isfinite(out).all():
        raise TemporalSplitError(f"{name} contains non-finite values")
    return out


def _normalize_labels(split: Sequence) -> np.ndarray:
    labels = np.asarray(split).astype(str)
    if labels.ndim != 1:
        raise TemporalSplitError("split labels must be one-dimensional")
    unknown = sorted(set(labels.tolist()) - set(SPLIT_NAMES))
    if unknown:
        raise TemporalSplitError(
            "split labels must be train, val, or test; found " + ", ".join(unknown)
        )
    return labels


def validate_temporal_split(
    times: Sequence,
    split: Sequence,
    *,
    purge_gap: float = 0.0,
    label_available_time: Sequence | None = None,
    raise_on_error: bool = True,
) -> SplitReport:
    """Validate a chronological train/val/test assignment.

    Parameters
    ----------
    times:
        Event time of each row. Numeric or numpy datetime64.
    split:
        One label per row: "train", "val", or "test".
    purge_gap:
        Minimum empty gap required between consecutive periods, in the same
        units as times. 0 still requires a strict separation, so equal
        boundary timestamps fail.
    label_available_time:
        Optional time at which each row's label becomes known. When given,
        every training label must be available strictly before validation
        starts, and every validation label strictly before test starts.
        A purge gap, if set, is also required between label availability and
        the next period.
    raise_on_error:
        If True (default), raise TemporalSplitError listing every issue.
    """
    if purge_gap < 0:
        raise TemporalSplitError("purge_gap must be >= 0")

    t = _as_float_array(times, "times")
    labels = _normalize_labels(split)
    if labels.shape[0] != t.shape[0]:
        raise TemporalSplitError("times and split must have the same length")

    issues: list[str] = []
    counts = {name: int(np.sum(labels == name)) for name in SPLIT_NAMES}
    for name in SPLIT_NAMES:
        if counts[name] == 0:
            issues.append(f"{name} split is empty")

    bounds: dict = {}
    for name in SPLIT_NAMES:
        mask = labels == name
        if mask.any():
            bounds[name] = {"min": float(t[mask].min()), "max": float(t[mask].max())}
        else:
            bounds[name] = {"min": None, "max": None}

    gaps: dict = {}

    def _check_order(earlier: str, later: str) -> None:
        if bounds[earlier]["max"] is None or bounds[later]["min"] is None:
            return
        gap = bounds[later]["min"] - bounds[earlier]["max"]
        gaps[f"{earlier}_to_{later}"] = float(gap)
        if not (bounds[earlier]["max"] < bounds[later]["min"]):
            issues.append(
                f"temporal overlap or disorder: max({earlier}_time)="
                f"{bounds[earlier]['max']} is not strictly before "
                f"min({later}_time)={bounds[later]['min']}"
            )
        elif purge_gap > 0 and gap < purge_gap:
            issues.append(
                f"purge gap violated between {earlier} and {later}: "
                f"gap={gap} is smaller than purge_gap={purge_gap}"
            )

    _check_order("train", "val")
    _check_order("val", "test")
    if bounds["train"]["max"] is not None and bounds["test"]["min"] is not None:
        if not (bounds["train"]["max"] < bounds["test"]["min"]):
            message = (
                "temporal overlap or disorder: max(train_time) is not strictly "
                "before min(test_time)"
            )
            if message not in issues:
                issues.append(message)

    if label_available_time is not None:
        avail = _as_float_array(label_available_time, "label_available_time")
        if avail.shape[0] != t.shape[0]:
            raise TemporalSplitError("label_available_time must match times in length")
        early = avail < t
        if np.any(early):
            issues.append(
                f"{int(early.sum())} label(s) become available before the event time"
            )

        def _check_label_delay(source: str, next_period: str) -> None:
            if bounds[next_period]["min"] is None:
                return
            mask = labels == source
            if not mask.any():
                return
            latest = float(avail[mask].max())
            start = bounds[next_period]["min"]
            if not (latest < start):
                issues.append(
                    f"label-delay leakage: a {source} label is available at {latest}, "
                    f"which is not strictly before {next_period} starts at {start}"
                )
            elif purge_gap > 0 and (start - latest) < purge_gap:
                issues.append(
                    f"label-delay purge gap violated for {source} labels before "
                    f"{next_period}: gap={start - latest} is smaller than purge_gap={purge_gap}"
                )

        _check_label_delay("train", "val")
        _check_label_delay("val", "test")

    report = SplitReport(
        ok=not issues,
        counts=counts,
        bounds=bounds,
        gaps=gaps,
        purge_gap=float(purge_gap),
        issues=issues,
    )
    if issues and raise_on_error:
        raise TemporalSplitError("; ".join(issues))
    return report


def assign_temporal_split(
    times: Sequence,
    *,
    val_start,
    test_start,
    purge_gap: float = 0.0,
) -> np.ndarray:
    """Assign rows to train, val, or test by time cut points.

    train is time < val_start, val is val_start <= time < test_start,
    and test is time >= test_start. The assignment is then validated,
    including the optional purge gap.
    """
    t = _as_float_array(times, "times")
    cuts = _as_float_array([val_start, test_start], "cut points")
    if not (cuts[0] < cuts[1]):
        raise TemporalSplitError("val_start must be strictly before test_start")
    labels = np.full(t.shape[0], "test", dtype=object)
    labels[t < cuts[1]] = "val"
    labels[t < cuts[0]] = "train"
    labels = labels.astype(str)
    validate_temporal_split(t, labels, purge_gap=purge_gap)
    return labels


def split_indices(split: Sequence) -> Mapping[str, np.ndarray]:
    """Return index arrays for train, val, and test."""
    labels = _normalize_labels(split)
    return {name: np.flatnonzero(labels == name) for name in SPLIT_NAMES}


def check_same_split(split_a: Sequence, split_b: Sequence) -> None:
    """Assert that two models were evaluated on the identical split assignment."""
    a = np.asarray(split_a).astype(str)
    b = np.asarray(split_b).astype(str)
    if a.shape != b.shape or not np.array_equal(a, b):
        raise TemporalSplitError("models were not evaluated on identical temporal splits")
