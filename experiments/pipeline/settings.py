# experiments\pipeline\settings.py
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1]

CONFIG_PATH = EXPERIMENTS_DIR / "config.yaml"
DATASETS_DIR = EXPERIMENTS_DIR / "datasets"
MODELS_DIR = EXPERIMENTS_DIR / "models"
BEST_PARAMS_DIR = EXPERIMENTS_DIR / "models_best_params"
ATTRIBUTIONS_DIR = EXPERIMENTS_DIR / "attributions"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
REPORTS_DIR = RESULTS_DIR / "reports"
TRAINING_DIR = RESULTS_DIR / "training"
OPTUNA_DB = RESULTS_DIR / "optuna" / "studies.db"

DATASETS = ("AHU21", "ARAMIS20", "MetroPT3")
MODELS = ("IForest", "ECOD", "HBOS", "MCD", "AutoEncoder", "VAE")
EXPLAINERS = ("LIME", "SHAP", "BreakDown", "MAPLE")

DEFAULT_SEED = 0
N_TRIALS = 30
BACKGROUND_SIZE = 2000
BATCH_PER_GROUP = 10