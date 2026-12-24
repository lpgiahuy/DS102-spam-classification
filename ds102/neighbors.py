"""Nearest-neighbour label features (k-NN, instance-based learning).

Fake reviews are often near-copies of a few templates, so the labels of the most similar labelled comments are a
useful level-1 signal. Similarity is the cosine between char_wb 2-5 TF-IDF vectors of the normalised comment.

For each query comment the 13 features are:
  * similarity-weighted label rates of the 5 nearest comments (4 columns),
  * the same over the 20 nearest comments (4 columns),
  * the highest similarity to a comment of each label among the 20 nearest (4 columns),
  * the highest similarity overall (1 column; 1.0 means an exact duplicate exists).
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import N_CLASSES
from .data import stratified_folds

K_SMALL, K_LARGE = 5, 20
N_FEATURES = 3 * N_CLASSES + 1


def _vectorizer():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)


def neighbor_features(queries, references, y_ref, chunk=2000):
    """Features of each row of `queries` against the labelled rows of `references` (both L2-normalised)."""
    out = []
    for start in range(0, queries.shape[0], chunk):
        sims = (queries[start:start + chunk] @ references.T).toarray()
        k_max = min(K_LARGE, sims.shape[1])
        if sims.shape[1] > k_max:
            part = np.argpartition(-sims, k_max - 1, axis=1)[:, :k_max]
            part_sims = np.take_along_axis(sims, part, 1)
            order = np.argsort(-part_sims, axis=1)
            top = np.take_along_axis(part, order, 1)
        else:
            top = np.argsort(-sims, axis=1)[:, :k_max]
        top_sims = np.take_along_axis(sims, top, 1)
        top_labels = y_ref[top]
        weights = top_sims + 1e-6
        blocks = []
        for k in (min(K_SMALL, k_max), k_max):
            w, lab = weights[:, :k], top_labels[:, :k]
            blocks.append(np.stack([(w * (lab == c)).sum(1) for c in range(N_CLASSES)], 1) / w.sum(1, keepdims=True))
        blocks.append(np.stack([np.where(top_labels == c, top_sims, 0).max(1) for c in range(N_CLASSES)], 1))
        blocks.append(top_sims[:, :1])
        out.append(np.hstack(blocks))
    return np.vstack(out)


class NeighborFeatures:
    """Fitted reference set for deployment: transform() gives the 13 features for new comments."""

    def fit(self, texts, y):
        self.vectorizer = _vectorizer().fit(texts)
        self.references = self.vectorizer.transform(texts)
        self.y = np.asarray(y)
        return self

    def transform(self, texts):
        return neighbor_features(self.vectorizer.transform(texts), self.references, self.y)


def neighbor_blocks(texts, y, test_texts):
    """Out-of-fold features on train+dev (shared 5-fold split) and full-reference features on test.

    The vectorizer is fitted once on all train+dev texts; it uses no labels, so this does not leak.
    """
    fitted = NeighborFeatures().fit(texts, y)
    oof = np.zeros((len(y), N_FEATURES))
    for fit_idx, val_idx in stratified_folds(y):
        oof[val_idx] = neighbor_features(fitted.references[val_idx], fitted.references[fit_idx], fitted.y[fit_idx])
    return oof, fitted.transform(test_texts)
