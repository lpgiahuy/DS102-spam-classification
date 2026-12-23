"""Level-1 text classifiers: each one = (text view, vectorizers, classifier).

Their out-of-fold scores (probabilities, or SVM decision values) become level-2 features.
"""
import pickle

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from .config import CACHE_DIR, N_CLASSES, SEED
from .data import normalize_text, stratified_folds


class NBLR:
    """NB-SVM (Wang & Manning, 2012), one-vs-rest with logistic regression on NB-scaled binary features."""

    def __init__(self, C=4):
        self.C = C

    def fit(self, X, y):
        X = (X > 0).astype(np.float32)
        self.r, self.m = [], []
        for c in range(N_CLASSES):
            pos = np.asarray(X[y == c].sum(0) + 1).ravel()
            neg = np.asarray(X[y != c].sum(0) + 1).ravel()
            ratio = np.log((pos / pos.sum()) / (neg / neg.sum()))
            clf = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")
            self.r.append(ratio)
            self.m.append(clf.fit(X.multiply(ratio).tocsr(), (y == c).astype(int)))
        return self

    def predict_proba(self, X):
        X = (X > 0).astype(np.float32)
        p = np.column_stack([m.predict_proba(X.multiply(r).tocsr())[:, 1] for m, r in zip(self.m, self.r)])
        return p / p.sum(1, keepdims=True)


def _word_char_tfidf():
    return [
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000),
    ]


def _char_tfidf():
    return [TfidfVectorizer(analyzer="char", ngram_range=(1, 6), min_df=3, sublinear_tf=True, max_features=500_000)]


def _token_tfidf():
    return [TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True, token_pattern=r"\S+", max_features=300_000)]


def _token_binary():
    return [CountVectorizer(ngram_range=(1, 3), min_df=2, token_pattern=r"\S+", binary=True, max_features=300_000)]


def _svm(C):
    return LinearSVC(C=C, class_weight="balanced", random_state=SEED)


# name -> (text view, vectorizer factory, classifier factory)
MODELS = {
    "wc_lr": ("text", _word_char_tfidf, lambda: LogisticRegression(C=10, max_iter=3000, class_weight="balanced")),
    "wc_svm": ("text", _word_char_tfidf, lambda: _svm(0.5)),
    "ch16_svm": ("text", _char_tfidf, lambda: _svm(0.3)),
    "vi_svm": ("tokens", _token_tfidf, lambda: _svm(0.5)),
    "vi_nblr": ("tokens", _token_binary, lambda: NBLR(C=4)),
    "ctx_svm": ("context", _word_char_tfidf, lambda: _svm(0.5)),  # tried in exp4, not used (D4)
}


def text_views(df):
    """The three inputs the level-1 models read: normalised text, pyvi word tokens, text + product name."""
    from pyvi import ViTokenizer

    text = df.comment.map(normalize_text)
    return pd.DataFrame({
        "text": text.values,
        "tokens": text.map(ViTokenizer.tokenize).values,
        "context": (text + " ||| " + df.product_name.map(normalize_text)).values,
    })


def score(model, X):
    """Class scores: probabilities when available, otherwise SVM decision values."""
    return model.predict_proba(X) if hasattr(model, "predict_proba") else model.decision_function(X)


def vectorize(vectorizers, fit_texts, *apply_texts):
    X_fit = sp.hstack([v.fit_transform(fit_texts) for v in vectorizers]).tocsr()
    return X_fit, [sp.hstack([v.transform(t) for v in vectorizers]).tocsr() for t in apply_texts]


def fit_model(name, views, y):
    """Fit one level-1 model on all rows; returns (vectorizers, classifier) for deployment."""
    column, make_vectorizers, make_classifier = MODELS[name]
    vectorizers = make_vectorizers()
    X, _ = vectorize(vectorizers, views[column])
    return vectorizers, make_classifier().fit(X, y)


def out_of_fold(name, views, y, apply_views, cache_tag):
    """5-fold OOF scores on `views` and full-fit scores on each frame in `apply_views`.

    Results are cached in cache/<cache_tag>_<name>.pkl because each model takes up to a minute.
    """
    cache_file = CACHE_DIR / f"{cache_tag}_{name}.pkl"
    if cache_file.exists():
        with open(cache_file, "rb") as fh:
            return pickle.load(fh)

    column, make_vectorizers, make_classifier = MODELS[name]
    texts = views[column].reset_index(drop=True)
    oof = np.zeros((len(y), N_CLASSES))
    for fit_idx, val_idx in stratified_folds(y):
        X_fit, (X_val,) = vectorize(make_vectorizers(), texts.iloc[fit_idx], texts.iloc[val_idx])
        oof[val_idx] = score(make_classifier().fit(X_fit, y[fit_idx]), X_val)

    X_all, X_apply = vectorize(make_vectorizers(), texts, *[v[column] for v in apply_views])
    model = make_classifier().fit(X_all, y)
    result = (oof, [score(model, X) for X in X_apply])

    CACHE_DIR.mkdir(exist_ok=True)
    with open(cache_file, "wb") as fh:
        pickle.dump(result, fh)
    return result
