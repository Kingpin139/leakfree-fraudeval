"""Synthetic-data tests for the LeakFree-FraudEval harness."""

import json

import numpy as np
import pytest

from leakfree_fraudeval import (
    LeakageError,
    TemporalSplitError,
    ablation_to_json,
    ablation_to_markdown,
    assign_temporal_split,
    check_entity_target_leakage,
    check_fit_scope,
    check_future_timestamps,
    check_same_split,
    check_target_leakage,
    complementary_catch,
    paired_bootstrap_ci,
    pr_auc,
    precision_at_k,
    recall_at_fpr,
    roc_auc,
    run_ablation,
    run_leakage_audit,
    validate_temporal_split,
)


def _chronological():
    times = np.arange(12, dtype=float)
    split = np.array(["train"] * 5 + ["val"] * 3 + ["test"] * 4)
    return times, split


def test_valid_temporal_split_passes():
    times, split = _chronological()
    report = validate_temporal_split(times, split)
    assert report.ok
    assert report.counts == {"train": 5, "val": 3, "test": 4}
    assert report.bounds["train"]["max"] < report.bounds["val"]["min"]
    assert report.bounds["val"]["max"] < report.bounds["test"]["min"]


def test_overlapping_train_and_val_fails():
    times = np.array([0, 1, 2, 3, 2.5, 4, 5, 6], dtype=float)
    split = np.array(["train", "train", "train", "train", "val", "val", "test", "test"])
    with pytest.raises(TemporalSplitError, match="overlap"):
        validate_temporal_split(times, split)


def test_equal_boundary_timestamp_fails():
    times = np.array([0, 1, 2, 2, 3, 4], dtype=float)
    split = np.array(["train", "train", "train", "val", "test", "test"])
    with pytest.raises(TemporalSplitError, match="strictly before"):
        validate_temporal_split(times, split)


def test_future_rows_in_train_fail():
    times = np.array([0, 1, 5, 2, 3, 6, 7], dtype=float)
    split = np.array(["train", "train", "train", "val", "val", "test", "test"])
    with pytest.raises(TemporalSplitError):
        validate_temporal_split(times, split)


def test_reversed_periods_fail():
    times = np.array([5, 6, 2, 3, 0, 1], dtype=float)
    split = np.array(["train", "train", "val", "val", "test", "test"])
    with pytest.raises(TemporalSplitError):
        validate_temporal_split(times, split)


def test_purge_gap_enforced():
    times = np.array([0, 1, 2, 3, 4, 6, 7, 8], dtype=float)
    split = np.array(["train", "train", "train", "val", "val", "test", "test", "test"])
    ok = validate_temporal_split(times, split, purge_gap=0.5)
    assert ok.ok
    with pytest.raises(TemporalSplitError, match="purge gap"):
        validate_temporal_split(times, split, purge_gap=1.5)


def test_label_delay_leakage_fails():
    times, split = _chronological()
    available = times.copy()
    available[split == "train"] = times[split == "train"] + 10
    with pytest.raises(TemporalSplitError, match="label-delay"):
        validate_temporal_split(times, split, label_available_time=available)


def test_label_delay_respected_passes():
    times, split = _chronological()
    available = times + 0.25
    report = validate_temporal_split(times, split, label_available_time=available)
    assert report.ok


def test_assign_temporal_split():
    times = np.arange(10, dtype=float)
    labels = assign_temporal_split(times, val_start=4, test_start=7)
    assert list(labels[:4]) == ["train"] * 4
    assert list(labels[4:7]) == ["val"] * 3
    assert list(labels[7:]) == ["test"] * 3


def test_datetime_split():
    times = np.array(
        ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06"],
        dtype="datetime64[D]",
    )
    split = np.array(["train", "train", "val", "val", "test", "test"])
    assert validate_temporal_split(times, split).ok


def test_same_split_check():
    _, split = _chronological()
    check_same_split(split, split.copy())
    other = split.copy()
    other[0] = "val"
    with pytest.raises(TemporalSplitError, match="identical"):
        check_same_split(split, other)


def test_target_copy_is_flagged():
    y = np.array([0, 1, 0, 1, 0, 0, 1, 0])
    features = {"amount": np.array([3.0, 1.0, 4.0, 1.5, 2.0, 8.0, 0.2, 5.0]), "label_copy": y}
    report = check_target_leakage(features, y)
    assert not report.ok
    with pytest.raises(LeakageError, match="target"):
        report.raise_if_failed()


def test_affine_target_copy_is_flagged():
    y = np.array([0, 1, 0, 1, 0, 0, 1, 0], dtype=float)
    features = {"scaled_label": 2.0 * y + 3.0}
    assert not check_target_leakage(features, y).ok


def test_unrelated_feature_passes_target_check():
    rng = np.random.default_rng(1)
    y = np.array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0])
    features = {"noise": rng.normal(size=y.size)}
    assert check_target_leakage(features, y).ok


def test_entity_future_label_leak_is_flagged():
    entity = np.array(["a", "a", "a", "b", "b", "b"])
    times = np.array([0, 1, 2, 0, 1, 2], dtype=float)
    y = np.array([0, 1, 1, 0, 0, 1], dtype=float)
    leaky = np.empty_like(y)
    for i in range(y.size):
        same_future = (entity == entity[i]) & (times > times[i])
        leaky[i] = y[same_future].mean() if same_future.any() else np.nan
    report = check_entity_target_leakage(entity, times, y, leaky)
    assert not report.ok


def test_past_only_entity_rate_is_not_flagged():
    entity = np.array(["a", "a", "a", "a", "b", "b", "b", "b"])
    times = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=float)
    y = np.array([1, 0, 0, 1, 0, 1, 1, 0], dtype=float)
    past = np.full(y.size, np.nan)
    for i in range(y.size):
        prev = (entity == entity[i]) & (times < times[i])
        if prev.any():
            past[i] = y[prev].mean()
    assert check_entity_target_leakage(entity, times, y, past).ok


def test_future_timestamp_flagged():
    pred = np.array([5, 6, 7], dtype=float)
    feat = np.array([4, 6, 9], dtype=float)
    report = check_future_timestamps(pred, feat)
    assert not report.ok
    assert check_future_timestamps(pred, np.array([4, 6, 7], dtype=float)).ok
    assert not check_future_timestamps(pred, np.array([4, 6, 7], dtype=float), allow_equal=False).ok


def test_fit_scope_overlap_flagged():
    report = check_fit_scope([0, 1, 2, 8], [7, 8, 9])
    assert not report.ok
    clean = check_fit_scope(
        [0, 1, 2],
        [7, 8, 9],
        times=np.arange(10, dtype=float),
        fit_split_labels=["train", "train", "train"],
    )
    assert clean.ok


def test_fit_scope_non_train_label_flagged():
    report = check_fit_scope([0, 1, 4], [7, 8], fit_split_labels=["train", "train", "val"])
    assert not report.ok


def test_run_leakage_audit_combines_checks():
    y = np.array([0, 1, 0, 1, 0, 1])
    report = run_leakage_audit(
        features={"x": np.array([1.0, 2.0, 1.5, 0.2, 3.0, 2.2])},
        y=y,
        prediction_time=np.arange(6, dtype=float),
        feature_time=np.arange(6, dtype=float) - 1,
        fit_indices=[0, 1, 2],
        evaluation_indices=[4, 5],
        times=np.arange(6, dtype=float),
    )
    assert report.ok


def test_pr_auc_perfect_and_known_value():
    y = np.array([0, 0, 1, 1])
    assert pr_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    # Scores rank the positive first, then a negative, then the other positive.
    y2 = np.array([1, 0, 1, 0])
    s2 = np.array([0.9, 0.8, 0.7, 0.1])
    # AP = (1/1)*(1/2) + (2/3)*(1/2) = 0.5 + 1/3 = 0.8333...
    assert pr_auc(y2, s2) == pytest.approx(0.5 + 1.0 / 3.0)


def test_roc_auc_perfect_and_ties():
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)


def test_recall_at_fpr_and_precision_at_k():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.6, 0.7, 0.8])
    # 4 negatives, 5% FPR allows 0 false positives, so threshold is above 0.4.
    assert recall_at_fpr(y, score, 0.01) == pytest.approx(0.75)
    # 25% FPR allows 1 false positive, so the threshold is the negative scored 0.4.
    # The positive scored 0.35 stays below that threshold.
    assert recall_at_fpr(y, score, 0.25) == pytest.approx(0.75)
    # 50% FPR allows 2 false positives, which lowers the threshold to 0.3.
    assert recall_at_fpr(y, score, 0.50) == pytest.approx(1.0)
    # Top 25% is 2 rows, both positive.
    assert precision_at_k(y, score, 25) == pytest.approx(1.0)
    # Top 50% is 4 rows: three positives and one negative.
    assert precision_at_k(y, score, 50) == pytest.approx(0.75)


def test_paired_bootstrap_ci_detects_clear_gain():
    rng = np.random.default_rng(0)
    y = np.array([0] * 80 + [1] * 20)
    weak = rng.normal(size=y.size)
    strong = y + rng.normal(scale=0.15, size=y.size)
    ci = paired_bootstrap_ci(y, weak, strong, pr_auc, n_boot=200, seed=3)
    assert ci["difference"] > 0
    assert ci["ci_low"] > 0
    assert ci["ci_excludes_zero"]
    again = paired_bootstrap_ci(y, weak, strong, pr_auc, n_boot=200, seed=3)
    assert again["ci_low"] == ci["ci_low"]
    assert again["ci_high"] == ci["ci_high"]


def test_paired_bootstrap_identical_scores_include_zero():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1])
    score = np.array([0.1, 0.2, 0.15, 0.8, 0.7, 0.3, 0.6, 0.25, 0.05, 0.9])
    ci = paired_bootstrap_ci(y, score, score, pr_auc, n_boot=100, seed=1)
    assert ci["difference"] == pytest.approx(0.0)
    assert ci["ci_low"] == pytest.approx(0.0)
    assert ci["ci_high"] == pytest.approx(0.0)
    assert not ci["ci_excludes_zero"]


def test_block_bootstrap_runs():
    y = np.array([0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1])
    a = np.linspace(0, 1, y.size)
    b = a + 0.1 * y
    blocks = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    ci = paired_bootstrap_ci(y, a, b, pr_auc, n_boot=50, seed=2, block_ids=blocks)
    assert ci["block_bootstrap"]
    assert ci["n_boot"] == 50


def test_complementary_catch_breakdown():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    # Rank positives differently so each model uniquely catches some frauds.
    baseline = np.array([0.9, 0.8, 0.2, 0.1, 0.3, 0.25, 0.15, 0.05])
    candidate = np.array([0.9, 0.2, 0.85, 0.1, 0.3, 0.25, 0.15, 0.05])
    result = complementary_catch(y, baseline, candidate, mode="topk", k_percent=25)
    # Top 25% is 2 rows.
    assert result["n_pos"] == 4
    assert result["both"] == 1
    assert result["baseline_only"] == 1
    assert result["candidate_only"] == 1
    assert result["neither"] == 1
    assert result["both"] + result["baseline_only"] + result["candidate_only"] + result["neither"] == 4


def _ablation_fixture():
    times = np.arange(30, dtype=float)
    split = np.array(["train"] * 12 + ["val"] * 8 + ["test"] * 10)
    y = np.array([0, 1] * 15)
    baseline = np.linspace(0.0, 1.0, 30)
    candidate = baseline + 0.4 * y
    return times, split, y, baseline, candidate


def test_ablation_outputs_json_and_markdown(tmp_path):
    times, split, y, baseline, candidate = _ablation_fixture()
    result = run_ablation(
        y,
        times,
        split,
        baseline,
        {"candidate": candidate},
        n_boot=80,
        seed=4,
    )
    assert result["eval_split"] == "test"
    assert result["split"]["ok"]
    assert len(result["metrics"]) == 2
    assert result["comparisons"][0]["candidate"] == "candidate"
    text = ablation_to_json(result, tmp_path / "ablation.json")
    loaded = json.loads(text)
    assert loaded["n_eval"] == 10
    md = ablation_to_markdown(result)
    assert "PR-AUC" in md
    assert "candidate vs baseline" in md
    assert (tmp_path / "ablation.json").exists()


def test_ablation_rejects_leaky_split():
    times, split, y, baseline, candidate = _ablation_fixture()
    bad = split.copy()
    bad[0] = "test"
    with pytest.raises(TemporalSplitError):
        run_ablation(y, times, bad, baseline, candidate, n_boot=20)


def test_ablation_rejects_different_splits():
    times, split, y, baseline, candidate = _ablation_fixture()
    other = split.copy()
    other[-1] = "val"
    with pytest.raises(TemporalSplitError, match="identical"):
        run_ablation(
            y,
            times,
            split,
            baseline,
            candidate,
            candidate_split=other,
            n_boot=20,
        )
