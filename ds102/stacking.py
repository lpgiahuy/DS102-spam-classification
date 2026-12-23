"""Level-2 model: LightGBM (optionally blended with logistic regression) over level-1 scores, transformer
probabilities and hand-crafted features."""
import re

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (CLASS1_WEIGHT, CLASS_WEIGHT_POWER, LGB_PARAMS, LGB_ROUNDS, LGB_SEEDS, LOGREG_C, N_CLASSES,
                     TRANSFORMER_DIR, TRANSFORMER_SEEDS)
from .data import stratified_folds


def class_weights(y, power=CLASS_WEIGHT_POWER):
    """Per-row weight (n_max / n_class) ** power; power=0.5 is the 'sqrt-balanced' choice (D3)."""
    counts = np.bincount(y)
    return ((counts.max() / counts) ** power)[y]


class Level2:
    """LightGBM seed ensemble, optionally blended with a logistic regression: p = (1 - s) * p_lgb + s * p_logreg."""

    def __init__(self, lgb_models, logreg=None, logreg_share=0.0):
        self.lgb_models, self.logreg, self.logreg_share = lgb_models, logreg, logreg_share

    def predict(self, X):
        probs = np.mean([m.predict(X) for m in self.lgb_models], axis=0)
        if self.logreg is not None:
            probs = (1 - self.logreg_share) * probs + self.logreg_share * self.logreg.predict_proba(X)
        return probs


def fit_level2(X, y, n_seeds=LGB_SEEDS, logreg_share=0.0):
    """Fit the level-2 model; logreg_share > 0 adds the logistic-regression blend (exp15, D17)."""
    weights = class_weights(y)
    lgb_models = [lgb.train({**LGB_PARAMS, "seed": s}, lgb.Dataset(X, y, weight=weights), LGB_ROUNDS)
                  for s in range(n_seeds)]
    logreg = None
    if logreg_share > 0:
        balance = dict(enumerate((np.bincount(y).max() / np.bincount(y)) ** CLASS_WEIGHT_POWER))
        logreg = make_pipeline(StandardScaler(), LogisticRegression(C=LOGREG_C, max_iter=3000, class_weight=balance))
        logreg.fit(X, y)
    return Level2(lgb_models, logreg, logreg_share)


def predict_level2(model, X):
    """Level-2 class probabilities; also accepts a plain list of LightGBM models (pipelines exported before v8)."""
    if isinstance(model, list):
        return np.mean([m.predict(X) for m in model], axis=0)
    return model.predict(X)


def decide(probs, class1_weight=CLASS1_WEIGHT):
    """Labels from level-2 probabilities, with the label-1 probability scaled by `class1_weight` (D16)."""
    scaled = probs.copy()
    scaled[:, 1] *= class1_weight
    return scaled.argmax(1)


def cross_val_level2(X, y, n_seeds=LGB_SEEDS, logreg_share=0.0):
    """Out-of-fold level-2 probabilities with the shared 5-fold split."""
    oof = np.zeros((len(y), N_CLASSES))
    for fit_idx, val_idx in stratified_folds(y):
        model = fit_level2(X[fit_idx], y[fit_idx], n_seeds, logreg_share)
        oof[val_idx] = predict_level2(model, X[val_idx])
    return oof


def transformer_tags(directory=TRANSFORMER_DIR):
    """Tags of the transformers whose probabilities are available, in a fixed (sorted) order.

    Extra-seed runs (`<tag>_s<seed>`) are left out: they are averaged into their tag (config.TRANSFORMER_SEEDS).
    """
    tags = (p.name[len("bert_oof_"):-len(".npy")] for p in directory.glob("bert_oof_*.npy"))
    return sorted(t for t in tags if not re.search(r"_s\d+$", t))


def load_transformer_probs(tag, directory=TRANSFORMER_DIR, seeds=None):
    """(OOF probabilities on train+dev, probabilities on test) produced by the Kaggle notebook.

    The runs with the extra fine-tuning seeds (default: config.TRANSFORMER_SEEDS[tag]) are averaged with the
    seed-42 run; every run uses the shared folds, so the average is still out-of-fold.
    """
    seeds = TRANSFORMER_SEEDS.get(tag, []) if seeds is None else seeds
    names = [tag] + [f"{tag}_s{s}" for s in seeds]
    oof = np.mean([np.load(directory / f"bert_oof_{name}.npy") for name in names], axis=0)
    test = np.mean([np.load(directory / f"bert_test_{name}.npy") for name in names], axis=0)
    return oof, test


def level1_blocks(pool_views, y, test_views, names, cache_tag="pool", log=print):
    """Level-1 OOF scores on train+dev and full-fit scores on test, one 4-column block per model."""
    from .data import f1_macro
    from .level1 import out_of_fold

    train_blocks, test_blocks = [], []
    for name in names:
        oof, (test_scores,) = out_of_fold(name, pool_views, y, [test_views], cache_tag)
        log(f"level-1 {name:<12} CV F1-macro {f1_macro(y, oof.argmax(1)):.4f}")
        train_blocks.append(oof)
        test_blocks.append(test_scores)
    return train_blocks, test_blocks


def transformer_blocks(tags, y, n_test, log=print, seeds=None):
    """Transformer OOF / test probabilities as 4-column blocks, with shape checks.

    `seeds` maps a tag to its extra fine-tuning seeds (default config.TRANSFORMER_SEEDS).
    """
    from .data import f1_macro

    seeds = TRANSFORMER_SEEDS if seeds is None else seeds
    train_blocks, test_blocks = [], []
    for tag in tags:
        oof, test_probs = load_transformer_probs(tag, seeds=seeds.get(tag, []))
        if oof.shape != (len(y), N_CLASSES) or test_probs.shape != (n_test, N_CLASSES):
            raise ValueError(f"{tag}: unexpected shapes {oof.shape}, {test_probs.shape}")
        runs = f" (seeds {[42] + list(seeds[tag])})" if seeds.get(tag) else ""
        log(f"transformer {tag:<12} CV F1-macro {f1_macro(y, oof.argmax(1)):.4f}{runs}")
        train_blocks.append(oof)
        test_blocks.append(test_probs)
    return train_blocks, test_blocks
