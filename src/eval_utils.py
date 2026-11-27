import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute overall and macro-averaged classification metrics."""
    per_class_f1 = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_negative": float(per_class_f1[0]),
        "f1_neutral": float(per_class_f1[1]),
        "f1_positive": float(per_class_f1[2]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def run_evaluation(
    model_name: str,
    predict_fn,
    test_df: pd.DataFrame,
    output_dir: str,
    train_time_sec: float | None = None,
) -> dict:
    """
    predict_fn(batch_texts) -> np.ndarray of shape (batch_size, 3) containing raw logits or probabilities.
    """
    out_path = Path(output_dir) / model_name
    out_path.mkdir(parents=True, exist_ok=True)

    texts = test_df["text"].tolist()
    y_true = test_df["label"].to_numpy()

    batch_size = 64
    all_probs = []
    t0 = time.perf_counter()

    for i in range(0, len(texts), batch_size):
        logits = predict_fn(texts[i : i + batch_size])
        tensor_logits = torch.as_tensor(logits, dtype=torch.float32)
        probs = torch.softmax(tensor_logits, dim=-1).cpu().numpy()
        all_probs.append(probs)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    eval_elapsed_sec = time.perf_counter() - t0

    probs_arr = np.vstack(all_probs)
    y_pred = np.argmax(probs_arr, axis=-1)

    metrics = evaluate_predictions(y_true, y_pred)
    metrics["model_name"] = model_name
    metrics["test_eval_time_sec"] = float(eval_elapsed_sec)
    if train_time_sec is not None:
        metrics["train_time_sec"] = float(train_time_sec)

    # Save per-tweet predictions for Member C's error analysis
    pred_df = pd.DataFrame({
        "id": test_df.index if "id" not in test_df.columns else test_df["id"],
        "text": texts,
        "true_label": y_true,
        "pred_label": y_pred,
        "prob_neg": probs_arr[:, 0],
        "prob_neu": probs_arr[:, 1],
        "prob_pos": probs_arr[:, 2],
    })
    pred_df.to_csv(out_path / "test_predictions.csv", index=False)

    with open(out_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics