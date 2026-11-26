# experiments\pipeline\training.py
import json
import numpy as np
import optuna
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

from .models import build_model, training_data
from .tuning import load_best_params

from typing import Dict

METRIC_COLUMNS = [
    "Modelo", "Semilla", "TN", "FP", "FN", "TP", "Accuracy", "F1-score",
    "Sensibilidad", "Especificidad", "Precisión", "ROC-AUC", "Params",
]


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def classification_metrics(y_true, y_pred, y_score) -> Dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    roc_auc = roc_auc_score(y_true, y_score) if np.unique(y_true).size == 2 else np.nan

    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1-score": f1_score(y_true, y_pred, zero_division=0),
        "Sensibilidad": _ratio(tp, tp + fn),
        "Especificidad": _ratio(tn, tn + fp),
        "Precisión": _ratio(tp, tp + fp),
        "ROC-AUC": roc_auc,
    }


def train_final_model(dataset: str, model_name: str, splits: Dict, seed: int):
    """Devuelve el detector entrenado y la fila de métricas en test."""
    params = load_best_params(dataset, model_name)
    detector = build_model(optuna.trial.FixedTrial(params), model_name, random_state=seed)

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = (splits[s] for s in ("train", "val", "test"))

    X_train_val = np.concatenate([np.asarray(X_train), np.asarray(X_val)], axis=0)
    y_train_val = np.concatenate([np.asarray(y_train).ravel(), np.asarray(y_val).ravel()], axis=0)

    print(f"  Entrenando {model_name} con: {params}")
    detector.fit(training_data(model_name, X_train_val, y_train_val))

    X_test = np.asarray(X_test)
    y_test = np.asarray(y_test).ravel()
    metrics = classification_metrics(y_test, detector.predict(X_test), detector.decision_function(X_test))

    print(f"  F1 test: {metrics['F1-score']:.6f} | ROC-AUC: {metrics['ROC-AUC']:.6f}")

    row = {
        "Modelo": model_name,
        "Semilla": seed,
        **metrics,
        "Params": json.dumps(params, ensure_ascii=False, sort_keys=True),
    }
    return detector, row