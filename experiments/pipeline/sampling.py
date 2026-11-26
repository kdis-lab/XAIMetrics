# experiments\pipeline\sampling.py
"""Selección del background (explicadores) y del batch de observaciones a explicar."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from typing import Any, Mapping, Dict, List

# (y_true, y_pred) de cada grupo, en el orden en que se consume el RNG.
CONFUSION_GROUPS = {"TP": (1, 1), "FN": (1, 0), "FP": (0, 1), "TN": (0, 0)}


def select_background(X: pd.DataFrame, y: pd.Series, n: int, random_state: int):
    if n <= 0:
        raise ValueError("n debe ser mayor que cero.")

    y = y.reindex(X.index)
    if y.isna().any():
        raise ValueError("Los índices de X e y no coinciden.")

    if n >= len(X):
        X_background = X.sort_index()
        return X_background, y.loc[X_background.index]

    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=random_state)
    positions, _ = next(splitter.split(X, y))

    X_background = X.iloc[positions].sort_index()
    return X_background, y.loc[X_background.index]


def select_confusion_positions(model, X: pd.DataFrame, y: pd.Series, n_per_group: int, random_state: int) -> Dict[str, List[int]]:
    y_true = np.asarray(y).ravel()
    y_pred = np.asarray(model.predict(X)).ravel()
    rng = np.random.default_rng(random_state)

    selected = {}
    for group, (true_label, pred_label) in CONFUSION_GROUPS.items():
        candidates = np.flatnonzero((y_true == true_label) & (y_pred == pred_label))

        if len(candidates) == 0:
            selected[group] = []
            continue

        picked = rng.choice(candidates, size=min(n_per_group, len(candidates)), replace=False)
        selected[group] = sorted(int(p) for p in picked)

    return selected


def select_batch(models: Mapping[str, Any], X: pd.DataFrame, y: pd.Series, n_per_group: int, random_state: int):
    """Unión de las observaciones seleccionadas para cada modelo."""
    positions: set[int] = set()
    summary: dict[str, dict[str, list]] = {}

    for name, model in models.items():
        groups = select_confusion_positions(model, X, y, n_per_group, random_state)
        summary[name] = {group: X.index[pos].tolist() for group, pos in groups.items()}

        for pos in groups.values():
            positions.update(pos)

    ordered = sorted(positions)
    return X.iloc[ordered], y.iloc[ordered], summary # pyright: ignore