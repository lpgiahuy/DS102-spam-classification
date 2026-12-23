"""Data loading, text normalisation, cross-validation splits and the evaluation metric."""
import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from .config import DATA_DIR, N_FOLDS, SEED

TEXT_COLUMNS = ["comment", "product_name", "description", "category", "categories"]


def _find(name):
    hits = sorted(DATA_DIR.glob(f"*{name}"))
    if not hits:
        raise FileNotFoundError(f"{name} not found in {DATA_DIR} (copy the data there or set DS102_DATA)")
    return hits[0]


def load_splits():
    """Return the (train, dev, test) DataFrames with text columns as clean strings."""
    splits = [pd.read_csv(_find(f"ds102_{s}.csv")) for s in ("train", "dev", "test")]
    for df in splits:
        for col in TEXT_COLUMNS:
            df[col] = df[col].fillna("").astype(str)
    return tuple(splits)


def load_pool():
    """Train and dev merged (the final models are trained on both), plus the test set."""
    train, dev, test = load_splits()
    return pd.concat([train, dev], ignore_index=True), test


def normalize_text(text):
    """NFC, lowercase, mask URLs and numbers, shorten character runs longer than 3, squeeze spaces."""
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\d+", " NUM ", text)
    text = re.sub(r"(.)\1{3,}", r"\1\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def comment_counts(*frames):
    """How often each normalised comment occurs across the given frames (duplicate-review signal)."""
    return pd.concat([df.comment for df in frames]).map(normalize_text).value_counts()


def f1_macro(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


def stratified_folds(y, n_folds=N_FOLDS, seed=SEED):
    """List of (train_idx, valid_idx); identical to the split saved in artifacts/folds.npy."""
    splitter = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y))
