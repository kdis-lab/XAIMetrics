# experiments\pipeline\models.py
import sys
from pathlib import Path
import cloudpickle
import numpy as np
import torch
import torch.nn as nn

from pyod.models.auto_encoder import AutoEncoder
from pyod.models.cblof import CBLOF
from pyod.models.ecod import ECOD
from pyod.models.hbos import HBOS
from pyod.models.iforest import IForest
from pyod.models.mcd import MCD
from pyod.models.vae import VAE

from .settings import MODELS_DIR

from typing import Any

CONTAMINATION_GRID = [0.001, 0.005, 0.01, 0.02, 0.05, 0.075, 0.10, 0.15, 0.20]

# Modelos que se entrenan solo con observaciones normales (y == 0).
NORMAL_ONLY_MODELS = {"autoencoder", "vae"}

AE_ARCHITECTURES = {
    "pequena": [32, 16],
    "media": [64, 32],
    "grande": [128, 64, 32],
}

VAE_ARCHITECTURES = {
    "pequena": {"encoder": [32, 16], "decoder": [16, 32]},
    "media": {"encoder": [64, 32], "decoder": [32, 64]},
    "grande": {"encoder": [128, 64, 32], "decoder": [32, 64, 128]},
}


def build_model(trial: Any, model_name: str, random_state: int):
    name = model_name.lower()
    contamination = trial.suggest_categorical("contamination", CONTAMINATION_GRID)

    if name == "iforest":
        return IForest(
            n_estimators=trial.suggest_int("n_estimators", 100, 500, step=50),
            max_samples=trial.suggest_categorical("max_samples", ["auto", 0.5, 0.75, 1.0]),
            contamination=contamination,
            max_features=trial.suggest_categorical("max_features", [0.5, 0.75, 1.0]),
            bootstrap=trial.suggest_categorical("bootstrap", [False, True]),
            n_jobs=-1,
            random_state=random_state,
        )

    if name == "cblof":
        return CBLOF(
            n_clusters=trial.suggest_int("n_clusters", 3, 15),
            contamination=contamination,
            alpha=trial.suggest_float("alpha", 0.6, 0.95),
            beta=trial.suggest_int("beta", 2, 10),
            use_weights=trial.suggest_categorical("use_weights", [False, True]),
            n_jobs=-1,
            random_state=random_state,
        )

    if name == "ecod":
        return ECOD(contamination=contamination, n_jobs=1)

    if name == "hbos":
        return HBOS(
            n_bins=trial.suggest_categorical("n_bins", ["auto", 5, 10, 20, 30, 50]),
            alpha=trial.suggest_float("alpha", 0.01, 0.5, log=True),
            tol=trial.suggest_float("tol", 0.1, 0.9),
            contamination=contamination,
        )

    if name == "mcd":
        return MCD(
            contamination=contamination,
            assume_centered=trial.suggest_categorical("assume_centered", [False, True]),
            support_fraction=trial.suggest_categorical("support_fraction", [None, 0.6, 0.75, 0.9, 1.0]),
            random_state=random_state,
        )

    if name == "autoencoder":
        architecture = trial.suggest_categorical("arquitectura", list(AE_ARCHITECTURES))
        return AutoEncoder(
            contamination=contamination,
            lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            epoch_num=trial.suggest_categorical("epoch_num", [10, 20, 30, 50]),
            batch_size=trial.suggest_categorical("batch_size", [32, 64, 128]),
            hidden_neuron_list=AE_ARCHITECTURES[architecture],
            batch_norm=trial.suggest_categorical("batch_norm", [False, True]),
            dropout_rate=trial.suggest_float("dropout_rate", 0.0, 0.5, step=0.1),
            verbose=0,
            random_state=random_state,
        )

    if name == "vae":
        architecture = trial.suggest_categorical("arquitectura", list(VAE_ARCHITECTURES))
        layers = VAE_ARCHITECTURES[architecture]
        return VAE(
            contamination=contamination,
            lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            epoch_num=trial.suggest_categorical("epoch_num", [10, 20, 30, 50]),
            batch_size=trial.suggest_categorical("batch_size", [32, 64, 128]),
            encoder_neuron_list=layers["encoder"],
            decoder_neuron_list=layers["decoder"],
            latent_dim=trial.suggest_categorical("latent_dim", [2, 4, 8, 16]),
            batch_norm=trial.suggest_categorical("batch_norm", [False, True]),
            dropout_rate=trial.suggest_float("dropout_rate", 0.0, 0.5, step=0.1),
            verbose=0,
            random_state=random_state,
        )

    raise ValueError(f"Modelo no reconocido: {model_name}")


def training_data(model_name: str, X, y) -> np.ndarray:
    X = np.asarray(X)
    y = np.asarray(y).ravel()
    return X[y == 0] if model_name.lower() in NORMAL_ONLY_MODELS else X


class PyODModelWrapper(nn.Module):
    def __init__(self, detector):
        super().__init__()
        self.model = detector

    def forward(self, inputs):
        probs = self.predict_proba(inputs)
        device = inputs.device if isinstance(inputs, torch.Tensor) else None
        return torch.as_tensor(probs, dtype=torch.float32, device=device)

    def _to_numpy(self, inputs):
        if isinstance(inputs, torch.Tensor):
            return inputs.detach().cpu().numpy().astype(np.float32)
        if hasattr(inputs, "to_numpy"):
            return inputs.to_numpy().astype(np.float32)
        return np.asarray(inputs, dtype=np.float32)

    def predict(self, inputs):
        return self.model.predict(self._to_numpy(inputs))

    def predict_proba(self, inputs):
        return self.model.predict_proba(self._to_numpy(inputs))

    def decision_function(self, inputs):
        return self.model.decision_function(self._to_numpy(inputs))


def model_path(dataset: str, model_name: str, seed: int, models_dir: Path = MODELS_DIR) -> Path:
    return Path(models_dir) / dataset / model_name / f"{dataset}_{model_name}_seed_{seed}.pkl"


def save_model(detector, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    this_module = sys.modules[__name__]

    cloudpickle.register_pickle_by_value(this_module)
    try:
        with path.open("wb") as f:
            cloudpickle.dump(PyODModelWrapper(detector), f)
    finally:
        cloudpickle.unregister_pickle_by_value(this_module)

    return path


def _silence_ecod_parallel_logs(model):
    for candidate in (model, getattr(model, "model", None)):
        if candidate is not None and type(candidate).__name__ == "ECOD" and hasattr(candidate, "n_jobs"):
            candidate.n_jobs = 1
    return model


def load_model(path: str | Path):
    with open(path, "rb") as f:
        return _silence_ecod_parallel_logs(cloudpickle.load(f))