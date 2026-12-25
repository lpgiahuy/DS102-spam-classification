"""Reproduce report tables, error-analysis counts, and PDF figures directly from data/ and artifacts/.

Run after `python train.py` (reuses cached level-1 predictions in `cache/`):
    python report/make_report_artifacts.py
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ds102.config import CLASS1_WEIGHT, LGB_SEEDS, LOGREG_SHARE, STACK_TRANSFORMERS, TRANSFORMER_DIR  # noqa: E402
from ds102.data import f1_macro, load_pool, normalize_text, stratified_folds  # noqa: E402
from ds102.features import keyword_features  # noqa: E402
from ds102.stacking import compute_feature_blocks, cross_val_level2, decide, stack_blocks  # noqa: E402

FIG_DIR = ROOT / "report" / "figures"
LABEL_NAMES = [
    "0: Không rác",
    "1: Đánh giá giả",
    "2: Chỉ đánh giá thương hiệu",
    "3: Không phải đánh giá",
]


def vn_int(n):
    return f"{int(n):,}".replace(",", ".")


def vn_float(x, decimals=3):
    return f"{x:.{decimals}f}".replace(".", ",")


def plot_label_distribution(y, out_path):
    counts = np.bincount(y, minlength=4)
    total = len(y)
    fig, ax = plt.subplots(figsize=(7.2, 2.15))
    ys = np.arange(4)[::-1]
    bars = ax.barh(ys, counts, color="#4C78A8", height=0.62)
    ax.set_yticks(ys)
    ax.set_yticklabels(LABEL_NAMES, fontsize=10)
    ax.set_xlim(0, counts.max() * 1.28)
    ax.set_xticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.tick_params(axis="y", length=0, pad=6)
    for bar, c in zip(bars, counts):
        ax.text(c + counts.max() * 0.015, bar.get_y() + bar.get_height() / 2,
                f"{vn_int(c)} ({vn_float(100 * c / total, 1)}%)",
                va="center", ha="left", fontsize=9.8, color="#111111")
    fig.tight_layout(pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_and_confusion(y, pred, out_path):
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2, 3], zero_division=0)
    metrics = np.column_stack([prec, rec, f1])
    cm = confusion_matrix(y, pred, labels=[0, 1, 2, 3])
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.25), gridspec_kw={"width_ratios": [1.0, 1.32]})

    ax1.imshow(metrics, cmap="Blues", vmin=0.55, vmax=0.98, aspect="auto")
    ax1.set_title("(a) Kết quả từng lớp", fontsize=10.5, pad=8)
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(["Precision", "Recall", "F1"], fontsize=9.5)
    ax1.set_yticks([0, 1, 2, 3])
    ax1.set_yticklabels(["0", "1", "2", "3"], fontsize=9.5)
    ax1.set_ylabel("Nhãn", fontsize=9.8)
    for r in range(4):
        for c in range(3):
            val = metrics[r, c]
            color = "white" if val >= 0.85 else "#111111"
            ax1.text(c, r, vn_float(val, 3), ha="center", va="center", fontsize=9.5, color=color)

    ax2.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    ax2.set_title("(b) Ma trận nhầm lẫn", fontsize=10.5, pad=8)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(["0", "1", "2", "3"], fontsize=9.5)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_yticklabels(["0", "1", "2", "3"], fontsize=9.5)
    ax2.set_xlabel("Nhãn dự đoán", fontsize=9.8)
    ax2.set_ylabel("Nhãn thật", fontsize=9.8)
    for r in range(4):
        for c in range(4):
            pct = cm_pct[r, c]
            color = "white" if pct >= 0.50 else "#111111"
            ax2.text(c, r, f"{vn_int(cm[r, c])}\n{vn_float(100 * pct, 1)}%",
                     ha="center", va="center", fontsize=8.8, color=color, linespacing=1.18)

    fig.tight_layout(w_pad=1.8, pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def signal_flags(pool):
    """Per-row boolean EDA signals: copied description, repeated comment, brand-heavy, letter run."""
    norm = pool.comment.map(normalize_text)
    desc = pool.description.map(normalize_text)
    in_desc = np.array([len(c) > 15 and c[:40] in d for c, d in zip(norm, desc)])
    is_dup = norm.duplicated(keep=False).to_numpy()
    kw = keyword_features(pool)
    rep6 = pool.comment.str.lower().map(lambda s: bool(re.search(r"([^\W\d_])\1{5,}", s))).to_numpy()
    return in_desc, is_dup, kw[:, 0] > kw[:, 1], rep6


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pool, test = load_pool()
    y = pool.spam_label.values
    norm = pool.comment.map(normalize_text)
    desc_norm = pool.description.map(normalize_text)
    vc = norm.value_counts()

    print("=== BẢNG 1 (XÁC MINH VÍ DỤ) ===")
    examples = [
        (0, "Sản phẩm dùng tốt, bấm lâu"),
        (1, "Chất lượng sản phẩm tuyệt vời, giao hàng nhanh, đóng gói rất cẩn thận"),
        (2, "Giao hàng sai điểm trả đã đặt"),
        (3, "Jsjfbejdbjwndbejxnekcnejbvkdjdbchdhjsjdiejdie chí ítueisbdbd"),
    ]
    for lbl, text in examples:
        hits = pool[(pool.comment == text) & (pool.spam_label == lbl)]
        print(f"  nhãn {lbl}: {'OK' if len(hits) > 0 else 'KHÔNG KHỚP'} ({len(hits)} dòng)")

    print("\n=== BẢNG 2 (EDA TRÊN TRAIN+DEV) ===")
    in_desc, is_dup, more_brand, rep6 = signal_flags(pool)
    kw = keyword_features(pool)
    rows = {
        "Độ dài trung vị (ký tự)": [vn_int(np.median(pool.comment.str.len()[y == c])) for c in range(4)],
        "Chép mô tả (40 ký tự đầu)": [vn_float(100 * in_desc[y == c].mean(), 2) + "%" for c in range(4)],
        "Bị lặp lại": [vn_float(100 * is_dup[y == c].mean(), 2) + "%" for c in range(4)],
        "Số đã bán (trung vị)": [vn_int(np.median(pool.num_sold[y == c])) for c in range(4)],
        "Nói về cửa hàng nhiều hơn": [vn_float(100 * more_brand[y == c].mean(), 1) + "%" for c in range(4)],
        "Chữ cái lặp liền từ 6 lần": [vn_float(100 * rep6[y == c].mean(), 1) + "%" for c in range(4)],
    }
    for k, vals in rows.items():
        print(f"  {k:<28} | " + " | ".join(f"{v:>8}" for v in vals))

    print("\n=== BẢNG C1 (TRANSFORMER THEO SEED) ===")
    for tag in STACK_TRANSFORMERS:
        p42 = np.load(TRANSFORMER_DIR / f"bert_oof_{tag}.npy")
        p1 = np.load(TRANSFORMER_DIR / f"bert_oof_{tag}_s1.npy")
        pavg = 0.5 * (p42 + p1)
        print(f"  {tag:<14} | seed 42: {f1_macro(y, p42.argmax(1)):.4f}"
              f" | seed 1: {f1_macro(y, p1.argmax(1)):.4f}"
              f" | avg: {f1_macro(y, pavg.argmax(1)):.4f}")

    print("\n=== PHÂN TÍCH LỖI ===")
    cl_mask = norm.str.contains("chất lượng sản phẩm tuyệt vời", regex=False)
    print(f"  'chất lượng sản phẩm tuyệt vời': {int(cl_mask.sum())} bình luận, "
          f"theo nhãn = {np.bincount(y[cl_mask], minlength=4).tolist()}")

    # Delivery-only short comment check (mentions delivery/shipping/packing, no product keywords)
    short_deliv = (kw[:, 0] > 0) & (kw[:, 1] == 0) & (pool.comment.str.len() < 40)
    print(f"  bình luận ngắn (<40 ký tự) chỉ có từ khoá shop/giao hàng: {int(short_deliv.sum())} dòng, "
          f"theo nhãn = {np.bincount(y[short_deliv], minlength=4).tolist()}")

    print("\n=== VẼ HÌNH PDF ===")
    f_dist = FIG_DIR / "label_distribution.pdf"
    plot_label_distribution(y, f_dist)
    print("  đã ghi", f_dist.relative_to(ROOT))

    blocks_tr, _, norm_pool = compute_feature_blocks(
        pool, test, y, use_transformers=True, include_product=True, cache_tag="pool", log=lambda *a: None
    )
    X, dup_col = stack_blocks(blocks_tr)
    oof = cross_val_level2(X, y, n_seeds=LGB_SEEDS, logreg_share=LOGREG_SHARE,
                           norm_texts=norm_pool, dup_col=dup_col)
    pred = decide(oof, CLASS1_WEIGHT)
    folds = stratified_folds(y)
    fold_f1 = np.array([f1_macro(y[vi], pred[vi]) for _, vi in folds])
    print(f"  F1-macro CV (5-fold, seed=42): {f1_macro(y, pred):.4f}  (từng fold: {np.round(fold_f1, 4)})")
    print(f"  F1 từng lớp: {np.round(f1_score(y, pred, average=None), 4)}")
    print(classification_report(y, pred, digits=4))
    print(confusion_matrix(y, pred))

    f_cm = FIG_DIR / "per_class_and_confusion.pdf"
    plot_per_class_and_confusion(y, pred, f_cm)
    print("  đã ghi", f_cm.relative_to(ROOT))


if __name__ == "__main__":
    main()
