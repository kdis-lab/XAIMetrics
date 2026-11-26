# experiments\pipeline\xai.py
"""Generación de atribuciones y evaluación de métricas con xai_metrics."""
from pathlib import Path

import xai_metrics.explainers as explainers_pkg
from xai_metrics.base import ExplainerContext, build_explainers_from_config
from xai_metrics.config import ConfigController
from xai_metrics.explainers import autodiscover_explainers
from xai_metrics.runner import run_evaluation, run_explanation

from .data import load_split, split_paths
from .models import load_model
from .settings import ATTRIBUTIONS_DIR, DATASETS_DIR, MODELS_DIR


from typing import Any, Dict


def load_experiment_config(config_path: Path, device: str | None = None) -> Dict[str, Any]:
    """Carga el YAML y fija las rutas de ``context`` a las carpetas de experiments/."""
    config = dict(ConfigController(config=config_path).config)
    context = dict(config.get("context") or {})

    context.update(
        datasets_dir=str(DATASETS_DIR),
        models_dir=str(MODELS_DIR),
        attributions_dir=str(ATTRIBUTIONS_DIR),
    )
    if device is not None:
        context["device"] = device

    config["context"] = context
    return config


def generate_attributions(config: Dict[str, Any], explainer: str, output_dir: Path = ATTRIBUTIONS_DIR) -> Dict:
    return run_explanation(
        config=config,
        selected_explainers=[explainer],
        attribution_output_dir=output_dir,
        model_loader=load_model,
    )


def build_explain_funcs(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Un explain_func por dataset y explicador, construido sobre su X_background."""
    autodiscover_explainers(explainers_pkg)
    explainers_cfg = config.get("explainers", [])
    datasets_dir = Path(config["context"]["datasets_dir"])

    explain_funcs = {}
    for dataset_dir in sorted(p for p in datasets_dir.iterdir() if p.is_dir()):
        dataset = dataset_dir.name

        if not split_paths(dataset, "background", datasets_dir)[0].exists():
            print(f"  [aviso] {dataset} no tiene X_background.csv; se omite.")
            continue

        X_background, y_background = load_split(dataset, "background", datasets_dir)
        context = ExplainerContext(X_background=X_background, y_background=y_background)
        explainers = build_explainers_from_config(explainers_cfg, context)

        explain_funcs[dataset] = {e.NAME: e.as_explain_func() for e in explainers}

    return explain_funcs


def evaluate_attributions(
    config: Dict[str, Any],
    explain_funcs: Dict[str, Dict[str, Any]],
    output_dir: Path,
) -> Dict:
    return run_evaluation(
        config=config,
        model_loader=load_model,
        explain_funcs=explain_funcs,
        report_output_dir=output_dir
    )