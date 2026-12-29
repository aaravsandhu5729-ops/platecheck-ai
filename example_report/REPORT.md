# PlateCheck AI: benchmark report

**Synthetic measurements only.** This is not a validated assay decision system.

Train: 264 plates from 22 batches.
Holdout: 96 plates from 8 different batches.

| Method | Balanced accuracy | Recall | Specificity | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| Predefined rules | 89.9% | 81.8% | 98.1% | 1 | 8 |
| Logistic regression | 84.1% | 68.2% | 100.0% | 0 | 14 |

Both approaches receive the same control-only features; model scaling is trained on training batches only.
A synthetic fault label comes from the numerical simulator, not a human expert or real laboratory.

- Inspect metrics.json for the batch split, confusion counts, and fitted parameters.
- Inspect holdout_predictions.csv for case-level errors and fault categories.
- Interpret the rule comparison as a falsification exercise, not a performance guarantee.
