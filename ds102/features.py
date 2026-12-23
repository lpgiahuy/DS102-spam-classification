"""Hand-crafted features for the level-2 model.

* meta_features     - product statistics, comment shape, overlap with the product description (exp2)
* padding_features  - long runs of repeated characters such as "Xxxxxxxx" used as filler (exp6, D7)
* target_encoding   - smoothed per-product label rates; evaluated in exp6 and NOT used (D7)
"""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .config import N_CLASSES, SEED
from .data import normalize_text

EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def _overlap(comment, other):
    """Share of comment tokens that also appear in `other`."""
    words = set(comment.split())
    return len(words & set(other.split())) / max(1, len(words))


def _share(text, predicate):
    return sum(predicate(ch) for ch in text) / max(1, len(text))


def meta_features(df, comment_counts, categories):
    """21 features + one indicator per category (33 in total); counts and categories come from training data."""
    raw = df.comment
    norm = raw.map(normalize_text)
    description = df.description.map(normalize_text)
    product = df.product_name.map(normalize_text)
    tokens = norm.str.split()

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
    f["has_url"] = norm.str.contains("url").astype(int)
    f["ov_desc"] = [_overlap(c, d) for c, d in zip(norm, description)]
    f["ov_name"] = [_overlap(c, p) for c, p in zip(norm, product)]
    f["in_desc"] = [int(len(c) > 15 and c[:40] in d) for c, d in zip(norm, description)]  # copied description
    f["dup"] = norm.map(comment_counts).fillna(1)
    f["desc_len"] = df.description.str.len()
    for category in categories:
        f["cat_" + category] = (df.category == category).astype(int)
    return f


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
    f["n_runs4"] = lower.str.count(r"(.)\1{3,}")
    f["repeat_word_ratio"] = lower.str.split().map(lambda t: 1 - len(set(t)) / max(1, len(t)))
    f["nonalpha_tail"] = raw.map(lambda s: int(bool(re.search(r"([a-zA-Z])\1{5,}\W*$", s))))
    return f


def level2_meta_matrix(df, comment_counts, categories):
    """All hand-crafted columns fed to the level-2 model (33 meta + 5 padding = 38)."""
    return np.hstack([meta_features(df, comment_counts, categories).values, padding_features(df).values])


# --------------------------------------------------------------------------- target encoding (exp6 only)
def _label_rates(keys_fit, y, keys_apply, alpha=5.0):
    """Per-key class rates shrunk towards the prior, plus log(count). Shape (n_apply, 5)."""
    prior = np.bincount(y, minlength=N_CLASSES) / len(y)
    counts = pd.crosstab(keys_fit.values, y).reindex(columns=range(N_CLASSES), fill_value=0)
    totals = counts.sum(1)
    rates = pd.DataFrame((counts.values + alpha * prior) / (totals.values[:, None] + alpha), index=counts.index)
    out = rates.reindex(keys_apply.values).values
    out = np.where(np.isnan(out), prior, out)
    seen = totals.reindex(keys_apply.values).fillna(0).values
    return np.column_stack([out, np.log1p(seen)])


def target_encoding(df_fit, y, apply_frames, columns=("product_name", "categories"), n_folds=5):
    """Out-of-fold encoding for `df_fit`, full-fit encoding for each frame in `apply_frames`."""
    oof_blocks, apply_blocks = [], [[] for _ in apply_frames]
    for col in columns:
        oof = np.zeros((len(df_fit), N_CLASSES + 1))
        splitter = StratifiedKFold(n_folds, shuffle=True, random_state=SEED + 7)
        for fit_idx, val_idx in splitter.split(df_fit, y):
            oof[val_idx] = _label_rates(df_fit[col].iloc[fit_idx], y[fit_idx], df_fit[col].iloc[val_idx])
        oof_blocks.append(oof)
        for j, frame in enumerate(apply_frames):
            apply_blocks[j].append(_label_rates(df_fit[col], y, frame[col]))
    return np.hstack(oof_blocks), [np.hstack(b) for b in apply_blocks]
