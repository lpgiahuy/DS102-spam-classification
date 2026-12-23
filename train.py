"""
DS102 - Phân loại review spam tiếng Việt (0 no-spam, 1 fake review, 2 review on brand only, 3 non-review).
Pipeline cuối cùng: stacking 2 tầng.

  Tầng 1 (điểm out-of-fold, 5-fold):
    - Logistic Regression, LinearSVC, NB-SVM trên TF-IDF;  tỉ lệ nhãn của các láng giềng gần nhất (k-NN)
    - xác suất của 5 transformer đã fine-tune (PhoBERT, ViSoBERT), mỗi mô hình trung bình 2 seed
    - đặc trưng thủ công: độ dài, emoji, rating, số bán, độ giống với tên/mô tả sản phẩm, từ khoá shop/sản phẩm...
  Tầng 2: LightGBM (5 seed) trộn 20% Logistic Regression; xác suất nhãn 1 nhân 2 trước khi lấy argmax.

Tập test chỉ dùng để dự đoán: mọi thống kê, vectorizer và mô hình chỉ học từ train+dev.
Chạy: python train.py   ->  submission.csv
"""
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "baselines")]
from ds102.config import CLASS1_WEIGHT, LEVEL1_MODELS, LOGREG_SHARE, STACK_TRANSFORMERS  # noqa: E402
from ds102.data import f1_macro, load_pool, normalize_text, stratified_folds  # noqa: E402
from ds102.features import level2_meta_matrix, target_encoding  # noqa: E402
from ds102.level1 import out_of_fold, text_views  # noqa: E402
from ds102.neighbors import neighbor_blocks  # noqa: E402
from ds102.stacking import decide, fit_level2, level1_blocks, predict_level2, transformer_blocks  # noqa: E402
from train_classical import keyword_features, similarity_features  # noqa: E402

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(os.environ.get("DS102_OUT", ROOT / "submission.csv"))
CV_SEEDS = (42, 7, 123)                       # 3 cách chia fold cho tầng 2
JOBS = min(8, os.cpu_count() or 1)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:4.0f}s]", *a, flush=True)


def level2_fold(X, y, fi, vi):
    return predict_level2(fit_level2(X[fi], y[fi], 3, LOGREG_SHARE), X[vi])


def cross_validate(X, y):
    """Nhãn dự đoán out-of-fold của tầng 2, một mảng cho mỗi cách chia fold."""
    jobs = [(s, fi, vi) for s in CV_SEEDS for fi, vi in stratified_folds(y, seed=s)]
    oof = {s: np.zeros((len(y), 4)) for s in CV_SEEDS}
    for (s, _, vi), P in zip(jobs, Parallel(JOBS)(delayed(level2_fold)(X, y, fi, vi) for _, fi, vi in jobs)):
        oof[s][vi] = P
    return [decide(oof[s], CLASS1_WEIGHT) for s in CV_SEEDS]


def main():
    pool, test = load_pool()                  # pool = train + dev
    y = pool.spam_label.values
    log("train+dev:", pool.shape, "| test:", test.shape)
    counts = pool.comment.map(normalize_text).value_counts()      # đếm bình luận trùng: CHỈ trên train+dev
    cats = sorted(pool.category.unique())

    # ---- tầng 1
    pv, tv = text_views(pool), text_views(test)
    Parallel(min(JOBS, 5))(delayed(out_of_fold)(m, pv, y, [tv], "pool") for m in LEVEL1_MODELS)   # ghi cache
    tr, te = level1_blocks(pv, y, tv, LEVEL1_MODELS, log=log)
    btr, bte = transformer_blocks(STACK_TRANSFORMERS, y, len(test), log=log)
    ktr, kte = neighbor_blocks(pv.text.tolist(), y, tv.text.tolist())
    sim_tr, sim_te = similarity_features(pool, test)
    enc_tr, (enc_te,) = target_encoding(pool, y, [test], columns=("product_name",))
    X = np.hstack(tr + btr + [ktr, level2_meta_matrix(pool, counts, cats), sim_tr, keyword_features(pool), enc_tr])
    T = np.hstack(te + bte + [kte, level2_meta_matrix(test, counts, cats), sim_te, keyword_features(test), enc_te])
    log("ma trận tầng 2:", X.shape)

    # ---- đánh giá tầng 2 bằng CV
    preds = cross_validate(X, y)
    f1s = [f1_macro(y, p) for p in preds]
    log(f"F1-macro CV: {np.mean(f1s):.4f}  (3 cách chia fold: {np.round(f1s, 4)})")
    print(classification_report(y, preds[0], digits=4))
    print(confusion_matrix(y, preds[0]))

    # ---- huấn luyện trên toàn bộ train+dev, dự đoán test
    labels = decide(predict_level2(fit_level2(X, y, logreg_share=LOGREG_SHARE), T), CLASS1_WEIGHT)
    pd.DataFrame({"ID": test.id, "spam_label": labels}).to_csv(OUT, index=False)
    log("đã ghi", OUT.name, "| số dòng mỗi nhãn:", np.bincount(labels, minlength=4))


if __name__ == "__main__":
    main()
