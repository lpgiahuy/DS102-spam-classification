"""
DS102 - Phân loại review spam tiếng Việt (0 no-spam, 1 fake review, 2 review on brand only, 3 non-review).
Pipeline cuối cùng: stacking 2 tầng.

  Tầng 1 (điểm out-of-fold, 5-fold chung seed=42):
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
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from ds102.config import CLASS1_WEIGHT, LGB_SEEDS, LOGREG_SHARE  # noqa: E402
from ds102.data import f1_macro, load_pool, stratified_folds  # noqa: E402
from ds102.stacking import (compute_feature_blocks, cross_val_level2, decide, fit_level2,  # noqa: E402
                            predict_level2, stack_blocks)

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(os.environ.get("DS102_OUT", ROOT / "submission.csv"))
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:4.0f}s]", *a, flush=True)


def main():
    pool, test = load_pool()  # pool = train + dev
    y = pool.spam_label.values
    log("train+dev:", pool.shape, "| test:", test.shape)

    blocks_tr, blocks_te, norm_pool = compute_feature_blocks(
        pool, test, y, use_transformers=True, include_product=True, cache_tag="pool", log=log
    )
    X, dup_col = stack_blocks(blocks_tr)
    T, _ = stack_blocks(blocks_te)
    log("ma trận tầng 2:", X.shape)

    # ---- đánh giá tầng 2 bằng 5-fold CV khớp hoàn toàn cách chia tầng 1 (seed=42)
    oof = cross_val_level2(X, y, n_seeds=LGB_SEEDS, logreg_share=LOGREG_SHARE,
                           norm_texts=norm_pool, dup_col=dup_col)
    pred = decide(oof, CLASS1_WEIGHT)
    folds = stratified_folds(y)
    fold_f1 = np.array([f1_macro(y[vi], pred[vi]) for _, vi in folds])
    log(f"F1-macro CV (5-fold, seed=42): {f1_macro(y, pred):.4f}  (từng fold: {np.round(fold_f1, 4)})")
    print(classification_report(y, pred, digits=4))
    print(confusion_matrix(y, pred))

    # ---- huấn luyện trên toàn bộ train+dev, dự đoán test
    model = fit_level2(X, y, n_seeds=LGB_SEEDS, logreg_share=LOGREG_SHARE, num_threads=1)
    labels = decide(predict_level2(model, T), CLASS1_WEIGHT)
    pd.DataFrame({"ID": test.id, "spam_label": labels}).to_csv(OUT, index=False)
    log("đã ghi", OUT.name, "| số dòng mỗi nhãn:", np.bincount(labels, minlength=4))


if __name__ == "__main__":
    main()
