"""
DS102 - Phân loại review spam (0 no-spam, 1 fake review, 2 review on brand only, 3 non-review). Độ đo: F1-macro.

Ràng buộc đã tuân thủ:
  * KHÔNG dùng deep learning (không PhoBERT/ViSoBERT/transformer).
  * KHÔNG khảo sát tập test để tạo đặc trưng: mọi thống kê (TF-IDF, đếm trùng lặp, k-NN, mô hình) chỉ học từ train+dev.
    Tập test chỉ được đưa vào mô hình đã huấn luyện xong để dự đoán.

Mô hình = stacking 2 tầng (Bài 08), toàn ML cổ điển:
  Tầng 1: Logistic Regression / LinearSVC / NB-SVM trên TF-IDF (từ, ký tự, token pyvi) + đặc trưng láng giềng k-NN (Bài 06)
          -> điểm out-of-fold bằng 5-fold cross validation (Bài 02).
  Đặc trưng thủ công: rating, num_sold, num_review, độ dài, độ trùng với mô tả sản phẩm, emoji, chuỗi lặp...
  Tầng 2: Gradient Boosting (LightGBM) + Logistic Regression, trọng số lớp, nhân xác suất nhãn 1 trước argmax.

Cài đặt:  pip install numpy pandas scipy scikit-learn lightgbm pyvi
Chạy:     python baselines/train_classical.py            ->  submission_classical.csv (cột ID, spam_label)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

from ds102.config import CLASS1_WEIGHT, LEVEL1_MODELS, LOGREG_SHARE  # noqa: E402
from ds102.data import f1_macro, load_pool, normalize_text  # noqa: E402
from ds102.features import level2_meta_matrix, target_encoding  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from ds102.level1 import text_views  # noqa: E402
from ds102.neighbors import neighbor_blocks  # noqa: E402
from ds102.stacking import cross_val_level2, decide, fit_level2, level1_blocks, predict_level2  # noqa: E402

warnings.filterwarnings("ignore")
import os
OUT = Path(os.environ.get("DS102_OUT", Path(__file__).resolve().parents[1] / "submission_classical.csv"))


BRAND = ["shop", "tiki", "lazada", "shopee", "giao hàng", "đóng gói", "nhân viên", "shipper", "phục vụ", "dịch vụ",
         "cửa hàng", "ship", "vận chuyển", "tư vấn", "nhiệt tình", "uy tín", "thương hiệu", "hãng"]
PROD = ["dùng", "mùi", "chất lượng", "tốt", "sản phẩm", "mặc", "da", "vải", "size", "màu", "pin", "máy"]


def keyword_features(df):
    """Đếm từ khoá về shop/giao hàng so với từ khoá về sản phẩm (nhãn 2 = chỉ nói về shop/thương hiệu)."""
    norm = df.comment.map(normalize_text)
    b = np.column_stack([norm.str.count(w) for w in BRAND])
    p = np.column_stack([norm.str.count(w) for w in PROD])
    return np.c_[b.sum(1), p.sum(1), (b.sum(1) + 1) / (p.sum(1) + 1), (b > 0).sum(1), (p > 0).sum(1), norm.str.len() == 0]


def similarity_features(pool, test):
    """Cosine TF-IDF (char 2-4) giữa bình luận và mô tả / tên sản phẩm; vectorizer chỉ fit trên train+dev."""
    out_pool, out_test = [], []
    for col in ("description", "product_name"):
        a, b = pool.comment.map(normalize_text), pool[col].map(normalize_text)
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True).fit(pd.concat([a, b]))
        cos = lambda u, v: np.asarray(vec.transform(u).multiply(vec.transform(v)).sum(1)).ravel()
        out_pool.append(cos(a, b))
        out_test.append(cos(test.comment.map(normalize_text), test[col].map(normalize_text)))
    return np.column_stack(out_pool), np.column_stack(out_test)


def main():
    pool, test = load_pool()                      # pool = train + dev (có nhãn)
    y = pool.spam_label.values
    print("train+dev:", pool.shape, "| test:", test.shape)

    # Đếm bình luận trùng lặp CHỈ trên train+dev (không nhìn tập test)
    counts = pool.comment.map(normalize_text).value_counts()
    categories = sorted(pool.category.unique())

    pool_views, test_views = text_views(pool), text_views(test)
    train_blocks, test_blocks = level1_blocks(pool_views, y, test_views, LEVEL1_MODELS)

    knn_train, knn_test = neighbor_blocks(pool_views.text.tolist(), y, test_views.text.tolist())
    print(f"k-NN label rates CV F1-macro {f1_macro(y, knn_train[:, :4].argmax(1)):.4f}")
    train_blocks.append(knn_train)
    test_blocks.append(knn_test)

    # Đặc trưng bổ sung (thí nghiệm 1, tăng ~+0.006 CV ổn định trên 3 cách chia fold):
    #   cosine TF-IDF với mô tả / tên sản phẩm, từ khoá shop vs sản phẩm, mã hoá nhãn theo sản phẩm (out-of-fold).
    #   Vectorizer và tỉ lệ nhãn chỉ học trên train+dev.
    sim_tr, sim_te = similarity_features(pool, test)
    te_tr, (te_te,) = target_encoding(pool, y, [test], columns=("product_name",))

    X_train = np.hstack(train_blocks + [level2_meta_matrix(pool, counts, categories), sim_tr, keyword_features(pool), te_tr])
    X_test = np.hstack(test_blocks + [level2_meta_matrix(test, counts, categories), sim_te, keyword_features(test), te_te])

    oof = cross_val_level2(X_train, y, logreg_share=LOGREG_SHARE)
    pred = decide(oof, CLASS1_WEIGHT)
    print(f"\nLevel-2 5-fold CV (train+dev): F1-macro = {f1_macro(y, pred):.4f}  ({X_train.shape[1]} đặc trưng)")
    print(classification_report(y, pred, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y, pred))

    probs = predict_level2(fit_level2(X_train, y, logreg_share=LOGREG_SHARE), X_test)
    sub = pd.DataFrame({"ID": test.id, "spam_label": decide(probs, CLASS1_WEIGHT)})
    sub.to_csv(OUT, index=False)
    print("\nĐã ghi", OUT, sub.spam_label.value_counts(normalize=True).sort_index().round(3).to_dict())


if __name__ == "__main__":
    main()
