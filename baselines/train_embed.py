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

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from ds102.config import CACHE_DIR, CLASS1_WEIGHT, LEVEL1_MODELS, LOGREG_SHARE, SEED  # noqa: E402
from ds102.data import f1_macro, load_pool, normalize_text, stratified_folds  # noqa: E402
from ds102.embeddings import embedding_views  # noqa: E402
from ds102.features import level2_meta_matrix, target_encoding  # noqa: E402
from ds102.level1 import text_views  # noqa: E402
from ds102.neighbors import neighbor_blocks  # noqa: E402
from ds102.stacking import decide, fit_level2, level1_blocks, predict_level2  # noqa: E402
from train_classical import keyword_features, similarity_features  # noqa: E402

warnings.filterwarnings("ignore")
OUT = Path(os.environ.get("DS102_OUT", Path(__file__).resolve().parents[1] / "submission_embed.csv"))
EMB = os.environ.get("DS102_EMB", "intfloat/multilingual-e5-base").split(",")
SMOKE = int(os.environ.get("DS102_SMOKE", 0))      # >0: chỉ lấy N dòng để thử code, kết quả không có ý nghĩa
CV_SEEDS = (42, 7, 123)
JOBS = min(8, os.cpu_count() or 1)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def fit_score(kind, C, X, y, fi, A):
    """Chuẩn hoá + SVM-RBF hoặc LR, fit trên X[fi], trả điểm cho A."""
    s = StandardScaler().fit(X[fi])
    F, A = s.transform(X[fi]), s.transform(A)
    if kind == "svm":
        n = np.bincount(y, minlength=4)
        w = {c: (n.max() / n[c]) ** 0.5 for c in range(4)}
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


def level2_fold(X, y, fi, vi):
    return predict_level2(fit_level2(X[fi], y[fi], 3, LOGREG_SHARE), X[vi])


def cv_scores(X, y):
    """F1-macro CV của tầng 2 trên 3 cách chia fold; trả thêm OOF của cách chia đầu."""
    jobs = [(s, fi, vi) for s in CV_SEEDS for fi, vi in stratified_folds(y, seed=s)]
    res = Parallel(JOBS)(delayed(level2_fold)(X, y, fi, vi) for _, fi, vi in jobs)
    oof = {s: np.zeros((len(y), 4)) for s in CV_SEEDS}
    for (s, _, vi), P in zip(jobs, res):
        oof[s][vi] = P
    return [f1_macro(y, decide(oof[s], CLASS1_WEIGHT)) for s in CV_SEEDS], oof[CV_SEEDS[0]]


def main():
    pool, test = load_pool()
    if SMOKE:
        pool = pool.groupby("spam_label", group_keys=False).sample(SMOKE // 4, random_state=SEED).reset_index(drop=True)
        test = test.head(50)
    y = pool.spam_label.values
    log("train+dev:", pool.shape, "| test:", test.shape, "| embedding:", EMB)

    # ---- đặc trưng nền (ML cổ điển, giống train_classical.py)
    counts = pool.comment.map(normalize_text).value_counts()          # chỉ đếm trên train+dev
    cats = sorted(pool.category.unique())
    pv, tv = text_views(pool), text_views(test)
    tr, te = level1_blocks(pv, y, tv, LEVEL1_MODELS, log=log)
    knn_tr, knn_te = neighbor_blocks(pv.text.tolist(), y, tv.text.tolist())
    sim_tr, sim_te = similarity_features(pool, test)
    enc_tr, (enc_te,) = target_encoding(pool, y, [test], columns=("product_name",))
    X0 = np.hstack(tr + [knn_tr, level2_meta_matrix(pool, counts, cats), sim_tr, keyword_features(pool), enc_tr])
    T = np.hstack(te + [knn_te, level2_meta_matrix(test, counts, cats), sim_te, keyword_features(test), enc_te])

    # ---- embedding cố định
    B = {m: embedding_blocks(pool, test, y, m) for m in EMB}
    configs = {"không embedding": []} | {m: [m] for m in EMB}
    if len(EMB) > 1:
        configs["tất cả embedding"] = EMB

    # ---- chọn cấu hình bằng CV trên train+dev
    best = None
    for name, ms in configs.items():
        X = np.hstack([X0] + [B[m][0] for m in ms])
        f1s, oof = cv_scores(X, y)
        log(f"CV {name:32s} {np.mean(f1s):.4f}  {np.round(f1s, 4)}  ({X.shape[1]} đặc trưng)")
        if best is None or np.mean(f1s) > best[0]:
            best = (np.mean(f1s), name, ms, X, oof)
    score, name, ms, X, oof = best
    pred = decide(oof, CLASS1_WEIGHT)
    print(f"\nChọn: {name} | F1-macro CV trung bình {score:.4f}")
    print(classification_report(y, pred, digits=4))
    print(confusion_matrix(y, pred))

    P = predict_level2(fit_level2(X, y, logreg_share=LOGREG_SHARE), np.hstack([T] + [B[m][1] for m in ms]))
    pd.DataFrame({"ID": test.id, "spam_label": decide(P, CLASS1_WEIGHT)}).to_csv(OUT, index=False)
    log("đã ghi", OUT)


if __name__ == "__main__":
    main()
