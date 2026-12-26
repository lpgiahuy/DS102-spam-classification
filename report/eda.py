"""EDA for the slides and the report: prints dataset statistics and writes figures to report/figures/eda/.

    DS102_DATA=<folder with the csv files> python report/eda.py
"""
import sys

# must come before pyplot: sets the Agg backend and puts ROOT on sys.path
from make_report_artifacts import FIG_DIR, LABEL_NAMES, signal_flags, vn_float, vn_int
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ds102.data import load_splits, normalize_text

OUT = FIG_DIR / "eda"
BLUE, INK = "#2a78d6", "#111111"
SHORT = ["0: Không rác", "1: Đánh giá giả", "2: Chỉ thương hiệu", "3: Không phải đánh giá"]


def pct(x, d=1):
    return vn_float(x, d) + "%"


def bars(ax, values, texts, title, labels=SHORT):
    ys = np.arange(len(values))[::-1]
    ax.barh(ys, values, color=BLUE, height=0.62)
    for y, v, t in zip(ys, values, texts):
        ax.text(v + max(values) * 0.02, y, t, va="center", color=INK)
    ax.set_yticks(ys, labels)
    ax.set_xlim(0, max(values) * 1.35)
    ax.set_xticks([])
    ax.set_title(title, loc="left")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(length=0)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    plt.rcParams["font.size"] = 11
    OUT.mkdir(parents=True, exist_ok=True)
    train, dev, test = load_splits()
    pool = pd.concat([train, dev], ignore_index=True)
    y = pool.spam_label.to_numpy()
    length = pool.comment.str.len()
    norm = pool.comment.map(normalize_text)
    test_norm = test.comment.map(normalize_text)

    print("=== TỔNG QUAN ===")
    for name, df in (("train", train), ("dev", dev), ("test", test)):
        empty = (df[["comment", "product_name", "description"]] == "").sum().to_dict()
        line = f"{name}: {len(df)} dòng, {df.product_name.nunique()} sản phẩm, rỗng={empty}"
        if "spam_label" in df:
            line += f", % nhãn={np.round(df.spam_label.value_counts(normalize=True).sort_index() * 100, 2).tolist()}"
        print(line)
    print(f"test có bình luận (chuẩn hoá) trùng train+dev: {pct(100 * test_norm.isin(set(norm)).mean(), 2)}")
    print(f"test có sản phẩm đã gặp trong train+dev: {pct(100 * test.product_name.isin(set(pool.product_name)).mean(), 2)}")
    conflict = pool.assign(n=norm).groupby("n").spam_label.agg(["size", "nunique"])
    rep = conflict[conflict["size"] > 1]
    print(f"bình luận lặp: {len(rep)} câu khác nhau, {int((rep['nunique'] > 1).sum())} câu mang >1 nhãn")

    counts = np.bincount(y, minlength=4)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    bars(ax, counts, [f"{vn_int(c)} ({pct(100 * c / len(y))})" for c in counts],
         f"Phân bố nhãn (train + dev, {vn_int(len(y))} mẫu)", LABEL_NAMES)
    save(fig, "labels.png")

    in_desc, is_dup, kw, rep6 = signal_flags(pool)
    more_brand = kw[:, 0] > kw[:, 1]
    signals = [
        ("Độ dài trung vị (ký tự)", length, "median"),
        ("Chép mô tả sản phẩm", in_desc, "rate"),
        ("Bình luận bị lặp lại", is_dup, "rate"),
        ("Số đã bán (trung vị)", pool.num_sold, "median"),
        ("Nói về cửa hàng nhiều hơn", more_brand, "rate"),
        ("Chữ cái lặp liền từ 6 lần", rep6, "rate"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 6))
    for ax, (title, col, kind) in zip(axes.flat, signals):
        col = np.asarray(col)
        if kind == "median":
            v = [np.median(col[y == c]) for c in range(4)]
            bars(ax, v, [vn_int(x) for x in v], title)
        else:
            v = [100 * col[y == c].mean() for c in range(4)]
            bars(ax, v, [pct(x) for x in v], title)
        print(f"{title}: {np.round(v, 2).tolist()}")
    save(fig, "signals.png")

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.boxplot([length[y == c].clip(lower=1) for c in range(4)][::-1], orientation="horizontal",
               tick_labels=SHORT[::-1], showfliers=False, whis=(5, 95), medianprops={"color": BLUE, "linewidth": 2.5})
    ax.set_xscale("log")
    ax.set_xlabel("Số ký tự (thang log); hộp: tứ phân vị, râu: phân vị 5–95")
    ax.set_title("Độ dài bình luận theo nhãn", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "length.png")

    table = pd.crosstab(pool.spam_label, pool.rating, normalize="index").reindex(columns=range(1, 6), fill_value=0) * 100
    print("=== % SỐ SAO THEO NHÃN ===\n", table.round(1).to_string())
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.imshow(table, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for r in range(4):
        for c in range(5):
            v = table.iat[r, c]
            ax.text(c, r, pct(v), ha="center", va="center", color="white" if v >= 50 else INK)
    ax.set_xticks(range(5), [f"{s} sao" for s in range(1, 6)])
    ax.set_yticks(range(4), SHORT)
    ax.tick_params(length=0)
    ax.set_title("Số sao theo nhãn (% trong mỗi nhãn)", loc="left")
    save(fig, "rating.png")

    by_cat = pool.assign(spam=y != 0).groupby("category").spam.agg(["mean", "size"]).sort_values("mean", ascending=False)
    print("=== % SPAM (nhãn 1-3) THEO DANH MỤC ===\n", by_cat.to_string())
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(by_cat) + 1))
    bars(ax, (100 * by_cat["mean"]).tolist(),
         [f"{pct(100 * m)} (n={vn_int(n)})" for m, n in zip(by_cat["mean"], by_cat["size"])],
         "Tỉ lệ spam (nhãn 1–3) theo danh mục", by_cat.index.tolist())
    save(fig, "category.png")
    assert counts.sum() == len(train) + len(dev) and np.allclose(table.sum(axis=1), 100)
    print("Hình:", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
