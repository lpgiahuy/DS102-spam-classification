"""Phân tích cắt bỏ cho báo cáo: bỏ từng khối đặc trưng của pipeline cuối rồi đo lại F1-macro CV tầng 2.

Dùng cùng một cách chia 5-fold (seed=42) và cùng cấu hình với train.py (5 seed LightGBM,
đếm `dup` trong từng fold); chỉ dùng train+dev, không đọc nhãn hay thống kê từ test.
Chạy: python ablation.py
"""
import sys
import time
import warnings

import numpy as np
from sklearn.metrics import f1_score

from ds102.config import CLASS1_WEIGHT, LGB_SEEDS, LOGREG_SHARE, STACK_TRANSFORMERS
from ds102.data import f1_macro, load_pool, stratified_folds
from ds102.stacking import compute_feature_blocks, cross_val_level2, decide, stack_blocks

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:4.0f}s]", *a, flush=True)


def report(name, oof_parts, y, folds, base=None, share=LOGREG_SHARE, w1=CLASS1_WEIGHT):
    p_lgb, p_lr = oof_parts
    pred = decide((1 - share) * p_lgb + share * p_lr, w1)
    per = f1_score(y, pred, average=None)
    overall = float(per.mean())
    fold_f1 = np.array([f1_macro(y[vi], pred[vi]) for _, vi in folds])
    if base is None:
        diff = ""
    else:
        base_overall, base_fold = base
        diff = f"  so với đầy đủ {overall - base_overall:+.4f}, giảm ở {(fold_f1 < base_fold).sum()}/5 fold"
    log(f"{name:<34}{overall:.4f} {np.round(fold_f1, 4)}  từng nhãn {per.round(3)}{diff}")
    return overall, fold_f1


def main():
    pool, test = load_pool()
    y = pool.spam_label.values
    folds = stratified_folds(y)

    blocks_tr, _, norm_pool = compute_feature_blocks(
        pool, test, y, use_transformers=True, include_product=True, cache_tag="pool", log=log
    )
    btr = [blocks_tr[t] for t in STACK_TRANSFORMERS]
    log("soft voting 5 transformer:", round(f1_macro(y, np.mean(btr, 0).argmax(1)), 4))

    def eval_cfg(drop=()):
        X, dup_col = stack_blocks(blocks_tr, drop=drop)
        return cross_val_level2(X, y, n_seeds=LGB_SEEDS, logreg_share=LOGREG_SHARE,
                                norm_texts=norm_pool, dup_col=dup_col, return_parts=True)

    full = eval_cfg()
    base = report("đầy đủ", full, y, folds)
    report("không trộn LogReg", full, y, folds, base, share=0.0)
    report("không nhân xác suất nhãn 1", full, y, folds, base, w1=1.0)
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
        report(name, eval_cfg(drop), y, folds, base)


if __name__ == "__main__":
    main()
