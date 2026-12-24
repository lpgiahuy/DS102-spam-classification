"""
DS102 - Hướng B: ML cổ điển (SVM, Logistic Regression, k-NN, LightGBM) trên TF-IDF + embedding CỐ ĐỊNH.

  * Embedding lấy từ mô hình pre-train công khai (transformer), KHÔNG fine-tune.
  * Tập test không tham gia bước học hay chọn cấu hình nào: scaler, SVM, LR, TF-IDF, k-NN, LightGBM chỉ fit trên train+dev;
    cấu hình được chọn bằng CV trên train+dev. Test chỉ được biến đổi từng dòng rồi dự đoán.

Cài đặt: pip install pyvi lightgbm sentence-transformers
Chạy:    python baselines/train_embed.py      (biến môi trường: DS102_DATA, DS102_CACHE, DS102_OUT, DS102_EMB, DS102_SMOKE)
"""
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ds102.config import CLASS1_WEIGHT, LGB_SEEDS, LOGREG_SHARE, SEED  # noqa: E402
from ds102.data import f1_macro, load_pool, stratified_folds  # noqa: E402
from ds102.embeddings import embedding_views  # noqa: E402
from ds102.stacking import (compute_feature_blocks, cross_val_level2, decide, fit_level2,  # noqa: E402
                            predict_level2, stack_blocks)

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(os.environ.get("DS102_OUT", ROOT / "submission_embed.csv"))
EMB = os.environ.get("DS102_EMB", "intfloat/multilingual-e5-base").split(",")
SMOKE = int(os.environ.get("DS102_SMOKE", 0))  # >0: chỉ lấy tối đa N dòng để thử code, kết quả không có ý nghĩa
JOBS = min(8, os.cpu_count() or 1)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def fit_score(kind, C, X, y, fi, A):
    """Chuẩn hoá + SVM-RBF hoặc LR, fit trên X[fi], trả điểm cho A."""
    s = StandardScaler().fit(X[fi])
    F, A = s.transform(X[fi]), s.transform(A)
    if kind == "svm":
        n = np.bincount(y[fi], minlength=4)
        w = {c: (n.max() / max(1, n[c])) ** 0.5 for c in range(4)}
        return SVC(C=C, gamma="scale", class_weight=w, cache_size=700).fit(F, y[fi]).decision_function(A)
    d = X.shape[1] ** 0.5
    return LogisticRegression(C=C, max_iter=300, class_weight="balanced").fit(F / d, y[fi]).predict_proba(A / d)


def embedding_blocks(pool, test, y, model):
    """Khối tầng 1 của một mô hình embedding: điểm out-of-fold cho train+dev, điểm full-fit cho test."""
    (c, n, p), (ct, nt, pt) = embedding_views(pool, model, "pool"), embedding_views(test, model, "test")
    log(f"{model}: embedding xong {c.shape}")
    cp, cpt = np.hstack([c, c * n, c * p]), np.hstack([ct, ct * nt, ct * pt])
    specs = [("svm", 3, c, ct), ("svm", 3, cp, cpt), ("lr", 10, cp, cpt)]
    folds, every = stratified_folds(y), np.arange(len(y))
    tasks = [(k, C, X, y, fi, X[vi]) for k, C, X, _ in specs for fi, vi in folds] + \
            [(k, C, X, y, every, Xt) for k, C, X, Xt in specs]
    res = Parallel(JOBS)(delayed(fit_score)(*t) for t in tasks)
    train_blocks, test_blocks = [], []
    for i, (k, C, X, _) in enumerate(specs):
        oof = np.zeros((len(y), 4))
        for (_, vi), s in zip(folds, res[5 * i:5 * i + 5]):
            oof[vi] = s
        log(f"  {k} C={C} ({X.shape[1]} chiều): CV F1-macro {f1_macro(y, oof.argmax(1)):.4f}")
        train_blocks.append(oof)
        test_blocks.append(res[5 * len(specs) + i])
    train_blocks.append(np.c_[(c * n).sum(1), (c * p).sum(1)])
    test_blocks.append(np.c_[(ct * nt).sum(1), (ct * pt).sum(1)])
    return np.hstack(train_blocks), np.hstack(test_blocks)


def main():
    pool, test = load_pool()
    if SMOKE:
        pool = pd.concat(
            [g.sample(min(max(1, SMOKE // 4), len(g)), random_state=SEED) for _, g in pool.groupby("spam_label")],
            ignore_index=True,
        )
        test = test.head(min(50, len(test)))
    y = pool.spam_label.values
    log("train+dev:", pool.shape, "| test:", test.shape, "| embedding:", EMB)

    blocks_tr, blocks_te, norm_pool = compute_feature_blocks(
        pool, test, y, use_transformers=False, include_product=True,
        cache_tag="pool", use_cache=(SMOKE == 0), log=log,
    )
    X0, dup_col = stack_blocks(blocks_tr)
    T, _ = stack_blocks(blocks_te)

    # ---- embedding cố định
    B = {m: embedding_blocks(pool, test, y, m) for m in EMB}
    configs = {"không embedding": []} | {m: [m] for m in EMB}
    if len(EMB) > 1:
        configs["tất cả embedding"] = EMB

    # ---- chọn cấu hình bằng 5-fold CV khớp tầng 1 (seed=42)
    best = None
    folds = stratified_folds(y)
    for name, ms in configs.items():
        X = np.hstack([X0] + [B[m][0] for m in ms])
        oof = cross_val_level2(X, y, n_seeds=LGB_SEEDS, logreg_share=LOGREG_SHARE,
                               norm_texts=norm_pool, dup_col=dup_col)
        pred = decide(oof, CLASS1_WEIGHT)
        score = f1_macro(y, pred)
        fold_f1 = np.array([f1_macro(y[vi], pred[vi]) for _, vi in folds])
        log(f"CV {name:32s} {score:.4f}  {np.round(fold_f1, 4)}  ({X.shape[1]} đặc trưng)")
        if best is None or score > best[0]:
            best = (score, name, ms, X, oof)
    score, name, ms, X, oof = best
    pred = decide(oof, CLASS1_WEIGHT)
    print(f"\nChọn: {name} | F1-macro CV (5-fold, seed=42) {score:.4f}")
    print(classification_report(y, pred, digits=4))
    print(confusion_matrix(y, pred))

    model = fit_level2(X, y, n_seeds=LGB_SEEDS, logreg_share=LOGREG_SHARE, num_threads=1)
    P = predict_level2(model, np.hstack([T] + [B[m][1] for m in ms]))
    pd.DataFrame({"ID": test.id, "spam_label": decide(P, CLASS1_WEIGHT)}).to_csv(OUT, index=False)
    log("đã ghi", OUT.name)


if __name__ == "__main__":
    main()
