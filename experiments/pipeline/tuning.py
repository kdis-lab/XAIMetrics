# experiments\pipeline\tuning.py
import json
from pathlib import Path
import numpy as np
import optuna
from sklearn.metrics import f1_score

from .models import build_model, training_data
from .settings import BEST_PARAMS_DIR, OPTUNA_DB

from typing import Dict


def best_params_path(dataset: str, model_name: str) -> Path:
    return BEST_PARAMS_DIR / f"{dataset}_{model_name.lower()}.json"


def load_best_params(dataset: str, model_name: str) -> Dict:
    path = best_params_path(dataset, model_name)
    if not path.exists():
        raise FileNotFoundError(f"No hay parámetros guardados para {model_name} en {dataset}: {path}")
    return json.loads(path.read_text(encoding="utf-8"))["params"]


def _save_best_params(study: optuna.Study, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"best_f1_validation": study.best_value, "params": study.best_params}
    path.write_text(json.dumps(payload, indent=4, ensure_ascii=False), encoding="utf-8")
    print(f"  Mejores parámetros guardados en: {path}")


def _create_study(name: str, seed: int, fresh: bool, storage_path: Path) -> optuna.Study:
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{storage_path.resolve().as_posix()}"

    if fresh:
        try:
            optuna.delete_study(study_name=name, storage=storage)
            print(f"  Estudio anterior eliminado: {name}")
        except KeyError:
            pass

    return optuna.create_study(
        study_name=name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=seed),
    )


def tune_model(
    dataset: str,
    model_name: str,
    X_train,
    y_train,
    X_val,
    y_val,
    n_trials: int,
    seed: int,
    fresh: bool = False,
    storage_path: Path = OPTUNA_DB,
) -> optuna.Study:
    X_fit = training_data(model_name, X_train, y_train)
    X_val = np.asarray(X_val)
    y_val = np.asarray(y_val).ravel()

    def objective(trial: optuna.Trial) -> float:
        try:
            detector = build_model(trial, model_name, random_state=seed)
            detector.fit(X_fit)
            return f1_score(y_val, detector.predict(X_val), zero_division=0) # pyright: ignore[reportReturnType]
        except (RuntimeWarning, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
            print(f"  Trial {trial.number} podado: {error}")
            trial.set_user_attr("error", str(error))
            raise optuna.TrialPruned() from error

    output_path = best_params_path(dataset, model_name)

    def save_if_best(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.state == optuna.trial.TrialState.COMPLETE and trial.number == study.best_trial.number:
            _save_best_params(study, output_path)

    study = _create_study(f"{dataset}_{model_name.lower()}", seed, fresh, storage_path)
    study.optimize(objective, n_trials=n_trials, callbacks=[save_if_best], gc_after_trial=True)
    return study