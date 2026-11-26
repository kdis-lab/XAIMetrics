# experiments\experiment.py
import argparse
import pandas as pd

from pipeline import settings
from pipeline.data import load_split, save_split
from pipeline.models import load_model, model_path, save_model
from pipeline.reproducibility import set_seed
from pipeline.sampling import select_background, select_batch

EXPLAINERS = {"lime": "LIME", "shap": "SHAP", "breakdown": "BreakDown", "maple": "MAPLE"}


def run_optuna(dataset, seed, overwrite):
    from pipeline.tuning import best_params_path, tune_model

    X_train, y_train = load_split(dataset, "train")
    X_val, y_val = load_split(dataset, "val")

    for model_name in settings.MODELS:
        print(f"\n----- {model_name} -----")
        study = tune_model(dataset, model_name, X_train, y_train, X_val, y_val,
                           n_trials=settings.N_TRIALS, seed=seed, fresh=overwrite)
        print(f"Mejor F1 validación: {study.best_value:.6f} | {study.best_params}")


def run_train(dataset, seed, overwrite):
    from pipeline.training import METRIC_COLUMNS, train_final_model

    outputs = {m: model_path(dataset, m, seed) for m in settings.MODELS}
    metrics_path = settings.TRAINING_DIR / f"{dataset}_model_metrics.csv"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    splits = {split: load_split(dataset, split) for split in ("train", "val", "test")}
    rows = []

    for model_name in settings.MODELS:
        print(f"\n----- {model_name} -----")
        detector, row = train_final_model(dataset, model_name, splits, seed)
        print(f"Modelo guardado en: {save_model(detector, outputs[model_name])}")

        rows.append(row)
        pd.DataFrame(rows, columns=METRIC_COLUMNS).to_csv(metrics_path, index=False)

    print(pd.DataFrame(rows, columns=METRIC_COLUMNS).to_string(index=False))


def run_background(dataset, seed, overwrite):
    X_train, y_train = load_split(dataset, "train")
    X_bg, y_bg = select_background(X_train, y_train, settings.BACKGROUND_SIZE, seed)
    X_path, _ = save_split(X_bg, y_bg, dataset, "background")

    print(f"{len(X_bg)} observaciones {y_bg.value_counts().to_dict()} -> {X_path.parent}")


def run_batch(dataset, seed, overwrite):
    model_files = sorted((settings.MODELS_DIR / dataset).glob("*/*.pkl"))
    models = {path.stem: load_model(path) for path in model_files}

    X_test, y_test = load_split(dataset, "test")
    X_batch, y_batch, summary = select_batch(models, X_test, y_test, settings.BATCH_PER_GROUP, seed)

    for name, groups in summary.items():
        print(name, {group: len(obs) for group, obs in groups.items()})

    X_path, _ = save_split(X_batch, y_batch, dataset, "batch")
    print(f"{len(X_batch)} observaciones -> {X_path.parent}")


def run_explainer(explainer):
    from pipeline.xai import generate_attributions, load_experiment_config

    config = load_experiment_config(settings.CONFIG_PATH)
    result = generate_attributions(config, explainer, settings.ATTRIBUTIONS_DIR)
    print(result["attribution_paths"])


def run_eval():
    from pipeline.xai import build_explain_funcs, evaluate_attributions, load_experiment_config

    config = load_experiment_config(settings.CONFIG_PATH)
    explain_funcs = build_explain_funcs(config)
    results = evaluate_attributions(config, explain_funcs, settings.REPORTS_DIR)
    print(results["report_paths"])


DATASET_STAGES = {
    "optuna": run_optuna,
    "train": run_train,
    "background": run_background,
    "batch": run_batch,
}


def main():
    parser = argparse.ArgumentParser(description="Experimento XAI para mantenimiento predictivo")
    parser.add_argument("-e", "--experiment", required=True,
                        choices=[*DATASET_STAGES, *EXPLAINERS, "eval"])
    parser.add_argument("-d", "--dataset", choices=settings.DATASETS,
                        help="Si no se indica, se usan todos")
    parser.add_argument("--seed", type=int, default=settings.DEFAULT_SEED)
    parser.add_argument("--overwrite", action="store_true",
                        help="Permite sobrescribir ficheros existentes")
    args = parser.parse_args()

    if args.experiment in EXPLAINERS:
        set_seed(args.seed)
        run_explainer(EXPLAINERS[args.experiment])

    elif args.experiment == "eval":
        set_seed(args.seed)
        run_eval()

    else:
        datasets = [args.dataset] if args.dataset else settings.DATASETS
        for dataset in datasets:
            print(f"\n===== {args.experiment} | {dataset} =====")
            set_seed(args.seed)
            DATASET_STAGES[args.experiment](dataset, args.seed, args.overwrite)


if __name__ == "__main__":
    main()