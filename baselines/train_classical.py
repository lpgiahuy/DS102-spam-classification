"""
DS102 - Phân loại review spam (0 no-spam, 1 fake review, 2 review on brand only, 3 non-review). Độ đo: F1-macro.

Ràng buộc đã tuân thủ:
  * KHÔNG dùng deep learning (không PhoBERT/ViSoBERT/transformer).
  * KHÔNG khảo sát tập test để tạo đặc trưng: mọi thống kê (TF-IDF, đếm trùng lặp, k-NN, mô hình) chỉ học từ train+dev.
    Tập test chỉ được đưa vào mô hình đã huấn luyện xong để dự đoán.

Cài đặt:  pip install numpy pandas scipy scikit-learn lightgbm pyvi
Chạy:
  python baselines/train_classical.py                         -> submission_classical.csv (84 đặc trưng)
  python baselines/train_classical.py --no-product-features   -> submission_classical_ml1.csv (71 đặc trưng)
"""
import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ds102.config import CLASS1_WEIGHT, LGB_SEEDS, LOGREG_SHARE  # noqa: E402
from ds102.data import f1_macro, load_pool, stratified_folds  # noqa: E402
from ds102.stacking import (compute_feature_blocks, cross_val_level2, decide, fit_level2,  # noqa: E402
                            predict_level2, stack_blocks)

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="DS102 classical ML stacking baseline.")
    parser.add_argument("--no-product-features", action="store_true",
                        help="Bỏ 13 đặc trưng liên hệ với sản phẩm để tái lập mốc ML cổ điển đầu tiên (71 đặc trưng).")
    parser.add_argument("--out", type=str, default=None, help="Đường dẫn file CSV đầu ra.")
    args = parser.parse_args()

    default_name = "submission_classical_ml1.csv" if args.no_product_features else "submission_classical.csv"
    out_path = Path(args.out or os.environ.get("DS102_OUT", ROOT / default_name))

    pool, test = load_pool()  # pool = train + dev (có nhãn)
    y = pool.spam_label.values
    print("train+dev:", pool.shape, "| test:", test.shape)

    blocks_tr, blocks_te, norm_pool = compute_feature_blocks(
        pool, test, y, use_transformers=False, include_product=not args.no_product_features, cache_tag="pool"
    )
    print(f"k-NN label rates CV F1-macro {f1_macro(y, blocks_tr['knn'][:, :4].argmax(1)):.4f}")

    X_train, dup_col = stack_blocks(blocks_tr)
    X_test, _ = stack_blocks(blocks_te)

    oof = cross_val_level2(X_train, y, n_seeds=LGB_SEEDS, logreg_share=LOGREG_SHARE,
                           norm_texts=norm_pool, dup_col=dup_col)
    pred = decide(oof, CLASS1_WEIGHT)
    folds = stratified_folds(y)
    fold_f1 = np.array([f1_macro(y[vi], pred[vi]) for _, vi in folds])
    print(f"\nLevel-2 5-fold CV (seed=42): F1-macro = {f1_macro(y, pred):.4f}  ({X_train.shape[1]} đặc trưng)"
          f"  từng fold: {np.round(fold_f1, 4)}")
    print(classification_report(y, pred, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y, pred))

    probs = predict_level2(fit_level2(X_train, y, n_seeds=LGB_SEEDS, logreg_share=LOGREG_SHARE, num_threads=1), X_test)
    sub = pd.DataFrame({"ID": test.id, "spam_label": decide(probs, CLASS1_WEIGHT)})
    sub.to_csv(out_path, index=False)
    print("\nĐã ghi", out_path.name, sub.spam_label.value_counts(normalize=True).sort_index().round(3).to_dict())


if __name__ == "__main__":
    main()
