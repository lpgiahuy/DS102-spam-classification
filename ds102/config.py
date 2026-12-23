"""Project-wide paths and hyperparameters (single source of truth)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # thư mục gốc của đồ án
DATA_DIR = Path(os.environ.get("DS102_DATA", ROOT / "data"))
CACHE_DIR = Path(os.environ.get("DS102_CACHE", ROOT / "cache"))                   # cached level-1 out-of-fold predictions (not tracked)
ARTIFACTS_DIR = ROOT / "artifacts"
FOLDS_FILE = ARTIFACTS_DIR / "folds.npy"     # fold id per train+dev row, shared with the Kaggle notebook
TRANSFORMER_DIR = ARTIFACTS_DIR / "transformers"  # bert_oof_<tag>.npy / bert_test_<tag>.npy
PIPELINE_FILE = ROOT / "deploy" / "ds102_pipeline.joblib"

SEED = 42
N_FOLDS = 5
N_CLASSES = 4
LABELS = {0: "No-spam", 1: "Fake review", 2: "Review on brand only", 3: "Non-review"}

# Level-1 text models used in the submitted stack (see EXPERIMENTS.md, decision D5).
LEVEL1_MODELS = ["wc_lr", "wc_svm", "ch16_svm", "vi_svm", "vi_nblr"]

# Level-2 LightGBM (decision D3): sqrt-balanced class weights, 600 rounds, averaged over 5 seeds.
LGB_PARAMS = dict(
    objective="multiclass", num_class=N_CLASSES, learning_rate=0.03, num_leaves=15, min_child_samples=20,
    feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
)
LGB_ROUNDS = 600
LGB_SEEDS = 5
CLASS_WEIGHT_POWER = 0.5

# Level-2 blend (exp15, D17): share of a logistic regression (standardised inputs, sqrt-balanced) in the probabilities.
LOGREG_SHARE = 0.2
LOGREG_C = 0.05

# Decision rule (exp14, D16): label 1 is under-predicted, so its probability is scaled before the argmax.
CLASS1_WEIGHT = 2.0

# How each fine-tuned transformer expects its input (must match the Kaggle notebook).
# context=True: the model reads (comment, product name) pairs (notebook CONTEXT = True), or (comment, description)
# pairs when context_field="description" (notebook CONTEXT_FIELD = "description").
TRANSFORMERS = {
    "visobert": dict(hf_name="uitnlp/visobert", segment=False, max_len=256, context=False),
    "visobert_ctx": dict(hf_name="uitnlp/visobert", segment=False, max_len=256, context=True),
    "phobert": dict(hf_name="vinai/phobert-base-v2", segment=True, max_len=256, context=False),
    "phobert_ctx": dict(hf_name="vinai/phobert-base-v2", segment=True, max_len=256, context=True),
    "phobert_desc": dict(hf_name="vinai/phobert-base-v2", segment=True, max_len=256, context=True,
                         context_field="description"),
    "phobert_ctx_st": dict(hf_name="vinai/phobert-base-v2", segment=True, max_len=256, context=True),
    "phobertl": dict(hf_name="vinai/phobert-large", segment=True, max_len=256, context=False),
    "phobertl_ctx": dict(hf_name="vinai/phobert-large", segment=True, max_len=256, context=True),
}

# Transformers used in the submitted stack (exp12 D14, exp15 D17, exp18 D22). PhoBERT-large is available but left out.
STACK_TRANSFORMERS = ["phobert", "phobert_ctx", "visobert", "visobert_ctx", "phobert_desc"]
# Extra fine-tuning seeds averaged into a transformer's probabilities: notebook SEED = s writes
# bert_oof_<tag>_s<s>.npy / bert_test_<tag>_s<s>.npy next to the seed-42 files (exp19).
TRANSFORMER_SEEDS = {tag: [1] for tag in STACK_TRANSFORMERS}   # seeds 42 and 1 for every model (exp19 D23)
