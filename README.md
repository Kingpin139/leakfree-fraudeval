# LeakFree-FraudEval

Generic evaluation utilities for checking whether a fraud or anti-money-laundering model was scored without temporal leakage.

This package is an evaluation harness. It does not train models, build features, or ship weights. It accepts timestamps, split labels, and prediction scores, then checks the split, audits common leakage patterns, and compares models on the same future period.

Source repository: [github.com/Kingpin139/leakfree-fraudeval](https://github.com/Kingpin139/leakfree-fraudeval)

## Related public resources

- Public methodology notebook (Kaggle, v2): [RB-GNN+: Leak-Free Fraud Ablations & Residuals](https://www.kaggle.com/code/tanvirmahtab139/rb-gnn-leak-free-fraud-ablations-residuals)
- RB-GNN+ model card (Hugging Face): [Kingpin139/rb-gnn-plus-fraud-detection](https://huggingface.co/Kingpin139/rb-gnn-plus-fraud-detection)
- RB-GNN+ product / API gateway (GitHub): [Kingpin139/rb-gnn-plus-product](https://github.com/Kingpin139/rb-gnn-plus-product)
- Kaggle profile: [tanvirmahtab139](https://www.kaggle.com/tanvirmahtab139)

## Evaluation protocol

1. **Chronological split.** Training, validation, and test periods must be strictly ordered:

   `max(train_time) < min(val_time)` and `max(val_time) < min(test_time)`.

   Rows that share a timestamp cannot sit on both sides of a boundary.

2. **Optional label-delay purge.** A purge gap requires empty time between periods. If label-availability times are supplied, every training label must be known before validation starts, and every validation label must be known before test starts.

3. **Leakage audit.** The audit flags:
   - a feature column that copies the target, or is an affine copy of it;
   - an entity feature that matches that entity's current or future label rate;
   - a feature timestamp later than the prediction time;
   - a scaler or encoder fitted on validation or test rows, or on rows that are not earlier than the evaluation period.

   A clean audit is necessary, not sufficient. It only detects the patterns above.

4. **Metrics on the future period.** PR-AUC (average precision), ROC-AUC, recall at 1% and 5% false-positive rate, and precision in the top 1% and top 5% of scores.

5. **Paired comparison.** A paired bootstrap, optionally by time block, estimates the PR-AUC difference between a candidate and a baseline and a percentile confidence interval.

6. **Residual catches.** At a shared operating rule, frauds are counted as caught by both models, only the baseline, only the candidate, or neither. A candidate can catch frauds the baseline misses without having a higher overall score.

7. **Same split for every model.** The ablation runner rejects a comparison if the two split assignments differ, or if the split is not chronological.

## Install

```bash
python -m pip install -e ".[test]"
```

The only runtime dependency is NumPy.

## Run tests

```bash
python -m pytest -q
```

The tests use synthetic data only.

## Example

```python
import numpy as np
from leakfree_fraudeval import run_ablation, ablation_to_markdown

times = np.arange(30)
split = np.array(["train"] * 12 + ["val"] * 8 + ["test"] * 10)
y = np.array([0, 1] * 15)
baseline = np.linspace(0, 1, 30)
candidate = baseline + 0.4 * y

result = run_ablation(y, times, split, baseline, {"candidate": candidate})
print(ablation_to_markdown(result))
```

## What this package does not contain

- No private feature or graph construction.
- No model weights or checkpoints.
- No training scripts or tuning recipes.
- No copies of competition datasets. Use each public dataset under its own license.

## License

MIT. See `LICENSE`.
