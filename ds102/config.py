"""Project-wide paths and hyperparameters (single source of truth)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # thư mục gốc của đồ án
DATA_DIR = Path(os.environ.get("DS102_DATA", ROOT / "data"))
CACHE_DIR = Path(os.environ.get("DS102_CACHE", ROOT / "cache"))  # cached level-1 OOF predictions (not tracked)
ARTIFACTS_DIR = ROOT / "artifacts"
TRANSFORMER_DIR = ARTIFACTS_DIR / "transformers"  # bert_oof_<tag>.npy / bert_test_<tag>.npy

SEED = 42
N_FOLDS = 5
N_CLASSES = 4

# Level-1 linear text models used in the final stack.
LEVEL1_MODELS = ["wc_lr", "wc_svm", "ch16_svm", "vi_svm", "vi_nblr"]

# Level-2 LightGBM: sqrt-balanced class weights, 600 rounds, averaged over 5 seeds.
# `num_threads` is set explicitly inside fit_level2() to avoid OpenMP oversubscription under joblib.Parallel.
LGB_PARAMS = dict(
    objective="multiclass", num_class=N_CLASSES, learning_rate=0.03, num_leaves=15, min_child_samples=20,
    feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    deterministic=True, force_col_wise=True, verbose=-1,
)
LGB_ROUNDS = 600
LGB_SEEDS = 5
CLASS_WEIGHT_POWER = 0.5

# Level-2 blend: share of a logistic regression (standardised inputs, sqrt-balanced) in the probabilities.
LOGREG_SHARE = 0.2
LOGREG_C = 0.05

# Decision rule: label 1 is under-predicted, so its probability is scaled before the argmax.
CLASS1_WEIGHT = 2.0

# Fine-tuned transformers used in the final stack and extra fine-tuning seeds averaged with seed 42.
STACK_TRANSFORMERS = ["phobert", "phobert_ctx", "visobert", "visobert_ctx", "phobert_desc"]
TRANSFORMER_SEEDS = {tag: [1] for tag in STACK_TRANSFORMERS}
