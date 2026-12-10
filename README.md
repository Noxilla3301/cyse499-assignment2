# CYSE 499 Assignment 2: Movie Review Sentiment Classifier

Predicts whether a movie review is **negative (0)** or **positive (1)**.

**Model:** a frozen pretrained sentence encoder (`all-MiniLM-L6-v2` or `gte-small`, chosen by cross-validation on the training set only) turns each review into a 384-dimensional vector. Long reviews are split into 200-word chunks, and the chunk vectors are averaged. A **class-balanced logistic regression** (`class_weight="balanced"`) is trained on top. The regularization strength `C` is chosen with stratified 5-fold cross-validation on `train.csv` only. The public test set is used once, for the final evaluation.

## Repository contents
| Path | What it is |
|---|---|
| `stage1_notebook.ipynb` | Full pipeline + write-up (S1–S6) |
| `model_checkpoint/` | Everything needed to reload the trained model: `encoder/` (pretrained encoder files), `classifier.joblib` (trained logistic regression), `config.json` (settings) |
| `public_test_predictions.csv` | Predictions on the public test set (`id,predicted_label`) |
| `data/` | `train.csv`, `public_test.csv` (unchanged course files) |
| `requirements.txt` | Python packages |

## How to run
1. Install Python 3.9+ and the packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Open `stage1_notebook.ipynb` (VS Code or Jupyter) and select **Run All**. The CPU is enough; the first run downloads the ~90 MB encoder.
3. The notebook trains the classifier, saves `model_checkpoint/`, reloads it, and writes `public_test_predictions.csv`.

## Predicting with the saved model (no retraining)
The last part of the notebook shows how. In short:
```python
enc, clf, cfg = load_checkpoint("model_checkpoint")   # loads encoder + classifier + config
labels, prob_pos = predict(df["text"], enc, clf, cfg)
```
Stage 2 uses exactly these functions on `hidden_test.csv` with the Stage 1 checkpoint, without retraining.
