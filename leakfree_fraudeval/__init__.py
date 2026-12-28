"""LeakFree-FraudEval: generic leak-free evaluation utilities for fraud models."""

from .ablation import ablation_to_json, ablation_to_markdown, run_ablation
from .leakage import (
    LeakageError,
    check_entity_target_leakage,
    check_fit_scope,
    check_future_timestamps,
    check_target_leakage,
    run_leakage_audit,
)
from .metrics import (
    complementary_catch,
    metric_bundle,
    paired_bootstrap_ci,
    pr_auc,
    precision_at_k,
    recall_at_fpr,
    roc_auc,
)
from .splits import (
    TemporalSplitError,
    assign_temporal_split,
    check_same_split,
    split_indices,
    validate_temporal_split,
)

__version__ = "0.1.0"

__all__ = [
    "LeakageError",
    "TemporalSplitError",
    "ablation_to_json",
    "ablation_to_markdown",
    "assign_temporal_split",
    "check_entity_target_leakage",
    "check_fit_scope",
    "check_future_timestamps",
    "check_same_split",
    "check_target_leakage",
    "complementary_catch",
    "metric_bundle",
    "paired_bootstrap_ci",
    "pr_auc",
    "precision_at_k",
    "recall_at_fpr",
    "roc_auc",
    "run_ablation",
    "run_leakage_audit",
    "split_indices",
    "validate_temporal_split",
]
