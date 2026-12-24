"""Level-2 stacking model and shared feature-block assembly helpers."""
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (CLASS1_WEIGHT, CLASS_WEIGHT_POWER, LEVEL1_MODELS, LGB_PARAMS, LGB_ROUNDS, LGB_SEEDS,
                     LOGREG_C, N_CLASSES, N_FOLDS, STACK_TRANSFORMERS, TRANSFORMER_DIR, TRANSFORMER_SEEDS)
from .data import f1_macro, normalize_text, stratified_folds
from .features import DUP_COL_IDX, fold_dup, keyword_features, level2_meta_matrix, similarity_features, target_encoding
from .level1 import out_of_fold, text_views
from .neighbors import neighbor_blocks


def class_weights(y, power=CLASS_WEIGHT_POWER):
    """Per-row weight (n_max / n_class) ** power; power=0.5 is the 'sqrt-balanced' choice."""
    counts = np.bincount(y, minlength=N_CLASSES)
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


def fit_level2(X, y, n_seeds=LGB_SEEDS, logreg_share=0.0, num_threads=1):
    """Fit the level-2 model; logreg_share > 0 adds the logistic-regression blend."""
    weights = class_weights(y)
    params = {**LGB_PARAMS, "num_threads": num_threads}
    lgb_models = [lgb.train({**params, "seed": s}, lgb.Dataset(X, y, weight=weights), LGB_ROUNDS)
                  for s in range(n_seeds)]
    logreg = None
    if logreg_share > 0:
        counts = np.bincount(y, minlength=N_CLASSES)
        balance = dict(enumerate((counts.max() / counts) ** CLASS_WEIGHT_POWER))
        logreg = make_pipeline(StandardScaler(), LogisticRegression(C=LOGREG_C, max_iter=3000, class_weight=balance))
        logreg.fit(X, y)
    return Level2(lgb_models, logreg, logreg_share)


def predict_level2(model, X):
    """Level-2 class probabilities."""
    return model.predict(X)


def decide(probs, class1_weight=CLASS1_WEIGHT):
    """Labels from level-2 probabilities, with the label-1 probability scaled by `class1_weight`."""
    scaled = probs.copy()
    scaled[:, 1] *= class1_weight
    return scaled.argmax(1)


def write_submission(ids, probs, out_path, class1_weight=CLASS1_WEIGHT):
    """Convert level-2 probabilities to labels and write the competition CSV."""
    labels = decide(probs, class1_weight)
    sub = pd.DataFrame({"ID": ids, "spam_label": labels})
    sub.to_csv(out_path, index=False)
    return sub


def _fit_predict_fold(X, y, fi, vi, n_seeds, logreg_share, norm_texts, dup_col, return_parts):
    X_fi, X_vi = X[fi], X[vi]
    if dup_col is not None and norm_texts is not None:
        X_fi, X_vi = X_fi.copy(), X_vi.copy()
        X_fi[:, dup_col], X_vi[:, dup_col] = fold_dup(norm_texts, fi, vi)
    model = fit_level2(X_fi, y[fi], n_seeds=n_seeds, logreg_share=logreg_share, num_threads=1)
    if return_parts:
        p_lgb = np.mean([g.predict(X_vi) for g in model.lgb_models], axis=0)
        p_lr = model.logreg.predict_proba(X_vi) if model.logreg is not None else np.zeros_like(p_lgb)
        return p_lgb, p_lr
    return predict_level2(model, X_vi)


def cross_val_level2(X, y, n_seeds=LGB_SEEDS, logreg_share=0.0, norm_texts=None, dup_col=None,
                     n_jobs=None, return_parts=False):
    """Out-of-fold level-2 probabilities on the single shared 5-fold split (seed=42).

    When `dup_col` and `norm_texts` are provided, the duplicate-count column is recomputed inside each
    training fold to prevent cross-fold leakage.
    """
    folds = stratified_folds(y)
    jobs = min(n_jobs if n_jobs is not None else min(8, os.cpu_count() or 1), N_FOLDS)
    if jobs == 1:
        results = [
            _fit_predict_fold(X, y, fi, vi, n_seeds, logreg_share, norm_texts, dup_col, return_parts)
            for fi, vi in folds
        ]
    else:
        results = Parallel(jobs)(
            delayed(_fit_predict_fold)(X, y, fi, vi, n_seeds, logreg_share, norm_texts, dup_col, return_parts)
            for fi, vi in folds
        )

    if return_parts:
        oof_lgb = np.zeros((len(y), N_CLASSES))
        oof_lr = np.zeros((len(y), N_CLASSES))
        for (_, vi), (p_lgb, p_lr) in zip(folds, results):
            oof_lgb[vi], oof_lr[vi] = p_lgb, p_lr
        return oof_lgb, oof_lr

    oof = np.zeros((len(y), N_CLASSES))
    for (_, vi), p in zip(folds, results):
        oof[vi] = p
    return oof


def load_transformer_probs(tag, directory=TRANSFORMER_DIR, seeds=None):
    """(OOF probabilities on train+dev, probabilities on test) averaged across fine-tuning seeds."""
    seeds = TRANSFORMER_SEEDS.get(tag, []) if seeds is None else seeds
    names = [tag] + [f"{tag}_s{s}" for s in seeds]
    oof = np.mean([np.load(directory / f"bert_oof_{name}.npy") for name in names], axis=0)
    test = np.mean([np.load(directory / f"bert_test_{name}.npy") for name in names], axis=0)
    return oof, test


def level1_blocks(pool_views, y, test_views, names, cache_tag="pool", use_cache=True, log=print):
    """Level-1 OOF scores on train+dev and full-fit scores on test, one 4-column block per model."""
    train_blocks, test_blocks = [], []
    for name in names:
        oof, (test_scores,) = out_of_fold(name, pool_views, y, [test_views], cache_tag, use_cache=use_cache)
        log(f"level-1 {name:<12} CV F1-macro {f1_macro(y, oof.argmax(1)):.4f}")
        train_blocks.append(oof)
        test_blocks.append(test_scores)
    return train_blocks, test_blocks


def transformer_blocks(tags, y, n_test, log=print, seeds=None):
    """Transformer OOF / test probabilities as 4-column blocks, with shape checks."""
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


def compute_feature_blocks(pool, test, y, use_transformers=True, include_product=True,
                           cache_tag="pool", use_cache=True, n_jobs=None, log=print):
    """Build ordered dicts of level-2 feature blocks for train+dev and test, plus normalised pool comments."""
    norm_pool = pool.comment.map(normalize_text)
    counts = norm_pool.value_counts()
    cats = sorted(pool.category.unique())

    pv, tv = text_views(pool), text_views(test)
    if use_cache:
        jobs = min(n_jobs if n_jobs is not None else min(8, os.cpu_count() or 1), len(LEVEL1_MODELS))
        Parallel(jobs)(delayed(out_of_fold)(m, pv, y, [tv], cache_tag, True) for m in LEVEL1_MODELS)
    tr, te = level1_blocks(pv, y, tv, LEVEL1_MODELS, cache_tag=cache_tag, use_cache=use_cache, log=log)

    blocks_tr = {"tfidf": np.hstack(tr)}
    blocks_te = {"tfidf": np.hstack(te)}
    if use_transformers:
        btr, bte = transformer_blocks(STACK_TRANSFORMERS, y, len(test), log=log)
        for tag, a, b in zip(STACK_TRANSFORMERS, btr, bte):
            blocks_tr[tag] = a
            blocks_te[tag] = b

    ktr, kte = neighbor_blocks(pv.text.tolist(), y, tv.text.tolist())
    blocks_tr["knn"] = ktr
    blocks_te["knn"] = kte
    blocks_tr["meta"] = level2_meta_matrix(pool, counts, cats, exclude_self=True)
    blocks_te["meta"] = level2_meta_matrix(test, counts, cats, exclude_self=False)

    if include_product:
        sim_tr, sim_te = similarity_features(pool, test)
        enc_tr, (enc_te,) = target_encoding(pool, y, [test], columns=("product_name",))
        blocks_tr["prod"] = np.hstack([sim_tr, keyword_features(pool), enc_tr])
        blocks_te["prod"] = np.hstack([sim_te, keyword_features(test), enc_te])

    return blocks_tr, blocks_te, norm_pool


def stack_blocks(blocks, drop=()):
    """Concatenate feature blocks (excluding `drop`) and return `(matrix, dup_col_idx)`."""
    selected = []
    offset = 0
    dup_col = None
    for name, arr in blocks.items():
        if name in drop:
            continue
        if name == "meta":
            dup_col = offset + DUP_COL_IDX
        selected.append(arr)
        offset += arr.shape[1]
    return np.hstack(selected), dup_col
