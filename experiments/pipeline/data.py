# experiments\pipeline\data.py
from pathlib import Path
import pandas as pd

from .settings import DATASETS_DIR

from typing import Tuple

TARGET_COLUMN = "target"

def split_paths(dataset: str, split: str, datasets_dir: Path = DATASETS_DIR) -> Tuple[Path, Path]:
    folder = Path(datasets_dir) / dataset
    return folder / f"X_{split}.csv", folder / f"y_{split}.csv"


def load_split(dataset: str, split: str, datasets_dir: Path = DATASETS_DIR) -> Tuple[pd.DataFrame, pd.Series]:
    X_path, y_path = split_paths(dataset, split, datasets_dir)

    X = pd.read_csv(X_path, index_col=0)
    y_df = pd.read_csv(y_path, index_col=0)

    if y_df.shape[1] != 1:
        raise ValueError(f"{y_path} debe tener exactamente una columna.")

    y = y_df.iloc[:, 0].rename(TARGET_COLUMN)

    if not X.index.equals(y.index):
        raise ValueError(f"Los índices de {X_path.name} y {y_path.name} no coinciden.")

    return X, y


def save_split(
    X: pd.DataFrame,
    y: pd.Series,
    dataset: str,
    split: str,
    datasets_dir: Path = DATASETS_DIR
) -> tuple[Path, Path]:
    X_path, y_path = split_paths(dataset, split, datasets_dir)

    X_path.parent.mkdir(parents=True, exist_ok=True)
    X.to_csv(X_path, index=True, lineterminator="\n")
    y.rename(TARGET_COLUMN).to_csv(y_path, index=True, header=True, lineterminator="\n")

    return X_path, y_path