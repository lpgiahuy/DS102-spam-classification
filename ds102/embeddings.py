"""Embedding CỐ ĐỊNH (không fine-tune) từ mô hình pre-train công khai, dùng làm đặc trưng cho ML cổ điển.

Mỗi văn bản được ánh xạ độc lập bằng một hàm cố định, nên áp dụng cho tập test không học gì từ tập test.
Phần học (LogisticRegression, k-NN, LightGBM) chỉ fit trên train+dev.
"""
import hashlib
import numpy as np

from .config import CACHE_DIR

# tên mô hình -> (tiền tố cho văn bản, độ dài tối đa)
MODELS = {
    "intfloat/multilingual-e5-base": ("query: ", 160),
    "BAAI/bge-m3": ("", 160),
}


def embed(texts, model_name, max_len=None, batch_size=64, tag=""):
    """Trả về ma trận (n, d) đã chuẩn hoá L2. Kết quả được cache theo hash nội dung."""
    prefix, default_len = MODELS.get(model_name, ("", 160))
    max_len = max_len or default_len
    texts = [prefix + (t if isinstance(t, str) and t.strip() else "(trống)") for t in texts]
    key = hashlib.md5(("\n".join(texts) + model_name + str(max_len)).encode("utf-8")).hexdigest()[:12]
    f = CACHE_DIR / f"emb_{model_name.split('/')[-1]}_{tag}_{key}.npy"
    if f.exists():
        return np.load(f)

    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    model.max_seq_length = max_len
    if device == "cuda":
        model.half()
    out = model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                       show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, out)
    return out


def product_context(df, desc_chars=400):
    return (df.product_name.fillna("") + ". " + df.description.fillna("").str[:desc_chars]).tolist()


def embedding_views(df, model_name, tag):
    """(emb bình luận, emb tên sản phẩm, emb ngữ cảnh sản phẩm). Sản phẩm trùng chỉ tính 1 lần."""
    c = embed(df.comment.fillna("").tolist(), model_name, tag=tag + "_c")
    ctx = product_context(df)
    uniq, inv = np.unique(ctx, return_inverse=True)
    p = embed(list(uniq), model_name, max_len=256, tag=tag + "_p")[inv]
    names = df.product_name.fillna("").tolist()
    un, inv2 = np.unique(names, return_inverse=True)
    n = embed(list(un), model_name, max_len=64, tag=tag + "_n")[inv2]
    return c, n, p
