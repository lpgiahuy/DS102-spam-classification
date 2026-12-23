"""Phân tích cắt bỏ cho báo cáo: bỏ từng khối đặc trưng của pipeline cuối rồi đo lại F1-macro CV tầng 2.

Dùng cùng 3 cách chia fold và cùng cấu hình với train.py; chỉ dùng train+dev, không đọc nhãn hay thống kê từ test.
Chạy: python ablation.py
"""
import sys
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

import train as T
from ds102.config import CLASS1_WEIGHT, LEVEL1_MODELS, STACK_TRANSFORMERS
from ds102.data import load_pool, normalize_text, stratified_folds
from ds102.features import level2_meta_matrix, target_encoding
from ds102.level1 import text_views
from ds102.neighbors import neighbor_blocks
from ds102.stacking import decide, fit_level2, level1_blocks, transformer_blocks


def fold_probs(X, y, fi, vi):
    m = fit_level2(X[fi], y[fi], 3, 0.2)
    return np.mean([g.predict(X[vi]) for g in m.lgb_models], axis=0), m.logreg.predict_proba(X[vi])


def cv(X, y):
    """Xác suất OOF của LightGBM và LogReg cho từng cách chia fold."""
    jobs = [(s, fi, vi) for s in T.CV_SEEDS for fi, vi in stratified_folds(y, seed=s)]
    out = {s: np.zeros((2, len(y), 4)) for s in T.CV_SEEDS}
    for (s, _, vi), (a, b) in zip(jobs, Parallel(T.JOBS)(delayed(fold_probs)(X, y, fi, vi) for _, fi, vi in jobs)):
        out[s][0][vi], out[s][1][vi] = a, b
    return out


def report(name, probs, y, base=None, share=0.2, w1=CLASS1_WEIGHT):
    per = [f1_score(y, decide((1 - share) * p[0] + share * p[1], w1), average=None) for p in probs.values()]
    f1 = np.array([p.mean() for p in per])
    diff = "" if base is None else f"  so với đầy đủ {f1.mean() - base.mean():+.4f}, giảm ở {(f1 < base).sum()}/3"
    T.log(f"{name:<34}{f1.mean():.4f} {np.round(f1, 4)}  từng nhãn {np.mean(per, 0).round(3)}{diff}")
    return f1


def main():
    pool, test = load_pool()
    y = pool.spam_label.values
    counts, cats = pool.comment.map(normalize_text).value_counts(), sorted(pool.category.unique())
    pv, tv = text_views(pool), text_views(test)
    Parallel(5)(delayed(T.out_of_fold)(m, pv, y, [tv], "pool") for m in LEVEL1_MODELS)
    tr, _ = level1_blocks(pv, y, tv, LEVEL1_MODELS, log=T.log)
    btr, _ = transformer_blocks(STACK_TRANSFORMERS, y, len(test), log=T.log)
    ktr, _ = neighbor_blocks(pv.text.tolist(), y, tv.text.tolist()[:10])
    sim, _ = T.similarity_features(pool, test)
    enc, _ = target_encoding(pool, y, [test], columns=("product_name",))
    B = {"tfidf": np.hstack(tr), "knn": ktr, "meta": level2_meta_matrix(pool, counts, cats),
         "prod": np.hstack([sim, T.keyword_features(pool), enc])}
    B.update(dict(zip(STACK_TRANSFORMERS, btr)))
    order = ["tfidf", *STACK_TRANSFORMERS, "knn", "meta", "prod"]
    T.log("soft voting 5 transformer:", round(f1_score(y, np.mean(btr, 0).argmax(1), average="macro"), 4))

    mat = lambda drop=(): np.hstack([B[k] for k in order if k not in drop])
    full = cv(mat(), y)
    base = report("đầy đủ", full, y)
    report("không trộn LogReg", full, y, base, share=0.0)
    report("không nhân xác suất nhãn 1", full, y, base, w1=1.0)
    for name, drop in {
        "bỏ 5 transformer": STACK_TRANSFORMERS,
        "bỏ TF-IDF": ["tfidf"],
        "bỏ k-NN": ["knn"],
        "bỏ 38 đặc trưng thủ công": ["meta"],
        "bỏ 13 đặc trưng sản phẩm": ["prod"],
        "bỏ 2 ViSoBERT": ["visobert", "visobert_ctx"],
        "bỏ 3 PhoBERT": ["phobert", "phobert_ctx", "phobert_desc"],
        "chỉ giữ phobert_desc": [t for t in STACK_TRANSFORMERS if t != "phobert_desc"],
    }.items():
        report(name, cv(mat(drop), y), y, base)


if __name__ == "__main__":
    main()
