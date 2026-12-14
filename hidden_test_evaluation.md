# Hidden Test Evaluation (Stage 2)

Predictions were made with the Stage 1 checkpoint in `model_checkpoint/` (gte-small encoder + logistic regression, C=100, balanced class weights). No retraining.

| | Public test (400) | Hidden test (600) |
|---|---|---|
| Accuracy | 88.75% | 87.0% |
| Negative recall | 83.0% | 76.0% |
| Positive recall | 94.5% | 98.0% |
| Confusion matrix (TN, FP, FN, TP) | 166, 34, 11, 189 | 228, 72, 6, 294 |

Details and discussion are in `stage2_notebook.ipynb`.
