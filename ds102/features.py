"""Hand-crafted features for the level-2 model.

* meta_features        - product statistics, comment shape, overlap with the product description
* padding_features     - long runs of repeated characters used as filler
* keyword_features     - brand/delivery vs product keyword counts (word-boundary regex)
* similarity_features  - TF-IDF char cosine similarity between comment and product name/description
* target_encoding      - smoothed per-product label rates (used on `product_name` with shared 5-fold CV)
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import N_CLASSES, N_FOLDS
from .data import normalize_text, stratified_folds

EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27bf]")
RUN4 = re.compile(r"(.)\1{3,}")
DUP_COL_IDX = 19  # 0-based index of "dup" in meta_features / level2_meta_matrix

BRAND = ["shop", "tiki", "lazada", "shopee", "giao hàng", "đóng gói", "nhân viên", "shipper", "phục vụ", "dịch vụ",
         "cửa hàng", "ship", "vận chuyển", "tư vấn", "nhiệt tình", "uy tín", "thương hiệu", "hãng"]
PROD = ["dùng", "mùi", "chất lượng", "tốt", "sản phẩm", "mặc", "da", "vải", "size", "màu", "pin", "máy"]
BRAND_PATTERNS = [re.compile(rf"(?<!\w){re.escape(w)}(?!\w)") for w in BRAND]
PROD_PATTERNS = [re.compile(rf"(?<!\w){re.escape(w)}(?!\w)") for w in PROD]


def _overlap(comment, other):
    """Share of comment tokens that also appear in `other`."""
    words = set(comment.split())
    return len(words & set(other.split())) / max(1, len(words))


def _share(text, predicate):
    return sum(predicate(ch) for ch in text) / max(1, len(text))


def meta_features(df, comment_counts, categories, exclude_self=False):
    """21 features + one indicator per category (33 in total); counts and categories come from training data.

    `dup` counts OTHER identical normalised comments in the reference set: set `exclude_self=True` when `df`
    is the same DataFrame used to build `comment_counts`, and `exclude_self=False` for unseen frames (test).
    """
    raw = df.comment
    norm = raw.map(normalize_text)
    description = df.description.map(normalize_text)
    product = df.product_name.map(normalize_text)
    tokens = norm.str.split()

    dup = norm.map(comment_counts).fillna(0)
    if exclude_self:
        dup = (dup - 1).clip(lower=0)

    f = pd.DataFrame(index=df.index)
    f["rating"] = df.rating
    f["log_sold"] = np.log1p(df.num_sold)
    f["log_rev"] = np.log1p(df.num_review)
    f["rev_ratio"] = (df.num_review + 1) / (df.num_sold + 1)
    f["sold0"] = (df.num_sold == 0).astype(int)
    f["len"] = raw.str.len()
    f["ntok"] = tokens.map(len)
    f["uniq_tok"] = tokens.map(lambda t: len(set(t)) / max(1, len(t)))
    f["uniq_char"] = norm.map(lambda s: len(set(s)) / max(1, len(s)))
    f["n_emoji"] = raw.map(lambda s: len(EMOJI.findall(s)))
    f["emoji_ratio"] = f.n_emoji / f.len.clip(lower=1)
    f["upper_ratio"] = raw.map(lambda s: _share(s, str.isupper))
    f["digit_ratio"] = raw.map(lambda s: _share(s, str.isdigit))
    f["punct_ratio"] = raw.map(lambda s: _share(s, lambda ch: not ch.isalnum() and not ch.isspace()))
    f["n_lines"] = raw.str.count("\n") + raw.str.count("\t")
    f["has_url"] = norm.str.contains(r"\bURL\b", regex=True).astype(int)
    f["ov_desc"] = [_overlap(c, d) for c, d in zip(norm, description)]
    f["ov_name"] = [_overlap(c, p) for c, p in zip(norm, product)]
    f["in_desc"] = [int(len(c) > 15 and c[:40] in d) for c, d in zip(norm, description)]  # copied description
    f["dup"] = dup.astype(int)
    f["desc_len"] = df.description.str.len()
    for category in categories:
        f["cat_" + category] = (df.category == category).astype(int)
    return f


def fold_dup(norm_texts, fit_idx, val_idx):
    """Number of other identical normalized comments inside the training fold (no cross-fold leak)."""
    counts = norm_texts.iloc[fit_idx].value_counts()
    dup_fit = (norm_texts.iloc[fit_idx].map(counts).fillna(0) - 1).clip(lower=0).to_numpy(dtype=float)
    dup_val = norm_texts.iloc[val_idx].map(counts).fillna(0).to_numpy(dtype=float)
    return dup_fit, dup_val


def _longest_run(text):
    runs = [len(m.group(0)) for m in re.finditer(r"(.)\1*", text.lower())]
    return max(runs) if runs else 0


def padding_features(df):
    """5 features that flag filler strings appended to reach a minimum review length."""
    raw = df.comment
    lower = raw.str.lower()
    longest = raw.map(_longest_run)
    f = pd.DataFrame(index=df.index)
    f["max_run"] = longest
    f["max_run_ratio"] = longest / raw.str.len().clip(lower=1)
    f["n_runs4"] = lower.map(lambda s: len(RUN4.findall(s)))
    f["repeat_word_ratio"] = lower.str.split().map(lambda t: 1 - len(set(t)) / max(1, len(t)))
    f["nonalpha_tail"] = lower.map(lambda s: int(bool(re.search(r"([^\W\d_])\1{5,}\W*$", s))))
    return f


def level2_meta_matrix(df, comment_counts, categories, exclude_self=False):
    """All basic hand-crafted columns fed to the level-2 model (33 meta + 5 padding = 38)."""
    return np.hstack([
        meta_features(df, comment_counts, categories, exclude_self=exclude_self).values,
        padding_features(df).values,
    ])


def keyword_features(df):
    """Brand/delivery vs product keyword counts using word-boundary regex (6 columns)."""
    norm = df.comment.map(normalize_text)
    b = np.column_stack([norm.map(lambda s, pat=pat: len(pat.findall(s))) for pat in BRAND_PATTERNS])
    p = np.column_stack([norm.map(lambda s, pat=pat: len(pat.findall(s))) for pat in PROD_PATTERNS])
    return np.c_[b.sum(1), p.sum(1), (b.sum(1) + 1) / (p.sum(1) + 1), (b > 0).sum(1), (p > 0).sum(1), norm.str.len() == 0]


def similarity_features(pool, test):
    """Cosine TF-IDF (char_wb 2-4) between comment and description / product_name; vectorizer fits on pool only."""
    out_pool, out_test = [], []
    pool_c = pool.comment.map(normalize_text)
    test_c = test.comment.map(normalize_text)
    for col in ("description", "product_name"):
        pool_other = pool[col].map(normalize_text)
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True).fit(
            pd.concat([pool_c, pool_other])
        )
        cos = lambda u, v: np.asarray(vec.transform(u).multiply(vec.transform(v)).sum(1)).ravel()
        out_pool.append(cos(pool_c, pool_other))
        out_test.append(cos(test_c, test[col].map(normalize_text)))
    return np.column_stack(out_pool), np.column_stack(out_test)


def _label_rates(keys_fit, y, keys_apply, alpha=5.0):
    """Per-key class rates shrunk towards the prior, plus log(count). Shape (n_apply, 5)."""
    prior = np.bincount(y, minlength=N_CLASSES) / len(y)
    counts = pd.crosstab(keys_fit.values, y).reindex(columns=range(N_CLASSES), fill_value=0)
    totals = counts.sum(axis=1)
    rates = pd.DataFrame((counts.values + alpha * prior) / (totals.values[:, None] + alpha), index=counts.index)
    out = rates.reindex(keys_apply.values).values
    out = np.where(np.isnan(out), prior, out)
    seen = totals.reindex(keys_apply.values).fillna(0).values
    return np.column_stack([out, np.log1p(seen)])


def target_encoding(df_fit, y, apply_frames, columns=("product_name", "categories"), n_folds=N_FOLDS):
    """Out-of-fold encoding for `df_fit` using the shared stratified folds, full-fit for `apply_frames`."""
    folds = stratified_folds(y, n_folds=n_folds)
    oof_blocks, apply_blocks = [], [[] for _ in apply_frames]
    for col in columns:
        oof = np.zeros((len(df_fit), N_CLASSES + 1))
        for fit_idx, val_idx in folds:
            oof[val_idx] = _label_rates(df_fit[col].iloc[fit_idx], y[fit_idx], df_fit[col].iloc[val_idx])
        oof_blocks.append(oof)
        for j, frame in enumerate(apply_frames):
            apply_blocks[j].append(_label_rates(df_fit[col], y, frame[col]))
    return np.hstack(oof_blocks), [np.hstack(b) for b in apply_blocks]
