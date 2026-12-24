"""Unit tests covering core invariants for the DS102 spam classification pipeline.

Run with:
    python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ds102 import config, data, level1  # noqa: E402
from ds102.features import (DUP_COL_IDX, _label_rates, fold_dup, keyword_features,  # noqa: E402
                            meta_features, padding_features, target_encoding)
from ds102.neighbors import K_LARGE, K_SMALL, neighbor_features  # noqa: E402
from ds102.stacking import (compute_feature_blocks, cross_val_level2, decide, fit_level2,  # noqa: E402
                            stack_blocks, write_submission)


def _make_df(comments, product_names=None, categories=None):
    n = len(comments)
    return pd.DataFrame({
        "rating": [5] * n,
        "comment": comments,
        "categories": categories or ["A"] * n,
        "category": categories or ["A"] * n,
        "product_name": product_names or [f"SP {i % 3}" for i in range(n)],
        "description": ["mô tả sản phẩm tốt bền đẹp"] * n,
        "num_sold": [100] * n,
        "num_review": [10] * n,
    })


class TestPipelineInvariants(unittest.TestCase):
    def test_has_url(self):
        df = _make_df([
            "Xem tại https://shopee.vn/item",
            "Truy cập http://example.com/abc nhé",
            "Link www.tiki.vn rất hay",
            "Sản phẩm dùng tốt lắm",
        ])
        counts = df.comment.map(data.normalize_text).value_counts()
        meta = meta_features(df, counts, ["A"], exclude_self=True)
        self.assertEqual(meta["has_url"].tolist(), [1, 1, 1, 0])

    def test_dup_and_fold_dup(self):
        train_df = _make_df(["cau lap", "cau lap", "cau duy nhat", "chi o val"])
        test_df = _make_df(["cau moi", "cau duy nhat", "cau lap"])
        norm_train = train_df.comment.map(data.normalize_text)
        counts = norm_train.value_counts()

        meta_tr = meta_features(train_df, counts, ["A"], exclude_self=True)
        meta_te = meta_features(test_df, counts, ["A"], exclude_self=False)
        self.assertEqual(meta_tr.columns[DUP_COL_IDX], "dup")
        self.assertEqual(meta_tr["dup"].tolist(), [1, 1, 0, 0])
        self.assertEqual(meta_te["dup"].tolist(), [0, 1, 2])

        dup_fit, dup_val = fold_dup(norm_train, np.array([0, 2]), np.array([1, 3]))
        self.assertEqual(dup_fit.tolist(), [0.0, 0.0])
        self.assertEqual(dup_val.tolist(), [1.0, 0.0])

    def test_keyword_features_word_boundaries(self):
        df = _make_df([
            "Shopee và Lazada giao hàng bằng shipper",
            "Sản phẩm tốt dùng rất êm da đẹp",
            "dai dang dan",
        ])
        kw = keyword_features(df)
        # Row 0: shopee, lazada, giao hàng, shipper (4 brand, 0 prod; no double-count of shop/ship or 'da' in lazada)
        self.assertEqual(kw[0, 0], 4)
        self.assertEqual(kw[0, 1], 0)
        self.assertEqual(kw[0, 3], 4)
        self.assertEqual(kw[0, 4], 0)
        # Row 1: sản phẩm, tốt, dùng, da (0 brand, 4 prod)
        self.assertEqual(kw[1, 0], 0)
        self.assertEqual(kw[1, 1], 4)
        # Row 2: no false substring match for 'da'
        self.assertEqual(kw[2, 1], 0)

    def test_nonalpha_tail_unicode_and_case(self):
        df = _make_df(["Aaaaaa", "ôôôôôô", "đẹp quáaaaaaa!!!", "aaaaa"])
        pad = padding_features(df)
        self.assertEqual(pad["nonalpha_tail"].tolist(), [1, 1, 1, 0])

    def test_target_encoding_shared_folds(self):
        comments = [f"binh luan so {i}" for i in range(20)]
        products = [f"sp_{i % 4}" for i in range(20)]
        y = np.array([i % 4 for i in range(20)])
        df = _make_df(comments, product_names=products)
        oof, _ = target_encoding(df, y, [df.head(5)], columns=("product_name",), n_folds=5)

        expected = np.zeros_like(oof)
        for fit_idx, val_idx in data.stratified_folds(y, n_folds=5):
            expected[val_idx] = _label_rates(df["product_name"].iloc[fit_idx], y[fit_idx], df["product_name"].iloc[val_idx])
        np.testing.assert_allclose(oof, expected, rtol=1e-12, atol=1e-12)

    def test_neighbor_features_argpartition_matches_argsort(self):
        rng = np.random.default_rng(0)
        texts = [f"sản phẩm thứ {i} dùng rất tốt giao hàng nhanh {i % 7}" for i in range(35)]
        y_ref = rng.integers(0, 4, size=len(texts))
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True).fit(texts)
        M = vec.transform(texts)

        for n_ref in (30, 3):  # > K_LARGE and < K_SMALL
            refs, q = M[:n_ref], M[30:]
            got = neighbor_features(q, refs, y_ref[:n_ref], chunk=3)

            sims = (q @ refs.T).toarray()
            k_max = min(K_LARGE, sims.shape[1])
            top = np.argsort(-sims, axis=1)[:, :k_max]
            top_sims = np.take_along_axis(sims, top, 1)
            top_labels = y_ref[:n_ref][top]
            weights = top_sims + 1e-6
            blocks = []
            for k in (min(K_SMALL, k_max), k_max):
                w, lab = weights[:, :k], top_labels[:, :k]
                blocks.append(np.stack([(w * (lab == c)).sum(1) for c in range(4)], 1) / w.sum(1, keepdims=True))
            blocks.append(np.stack([np.where(top_labels == c, top_sims, 0).max(1) for c in range(4)], 1))
            blocks.append(top_sims[:, :1])
            expected = np.hstack(blocks)
            np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)

    def test_level1_cache_isolation_and_disable(self):
        comments = [f"review {i} tot dep giao nhanh" for i in range(24)]
        df = _make_df(comments)
        views = pd.DataFrame({"text": df.comment.values, "tokens": df.comment.values})
        y = np.array([i % 4 for i in range(24)])

        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "sub1" / "sub2"
            with mock.patch.object(config, "CACHE_DIR", nested):
                level1.out_of_fold("wc_lr", views, y, [views.head(4)], "pool", use_cache=False)
                self.assertFalse(nested.exists())

                level1.out_of_fold("wc_lr", views, y, [views.head(4)], "pool", use_cache=True)
                level1.out_of_fold("wc_lr", views.head(20), y[:20], [views.head(3)], "pool", use_cache=True)
                files = sorted(p.name for p in nested.glob("*.pkl"))
                self.assertEqual(files, ["pool_20_3_wc_lr.pkl", "pool_24_4_wc_lr.pkl"])

    def test_find_exact_filename(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "other_ds102_train.csv").write_text("bad", encoding="utf-8")
            exact = tmp_path / "ds102_train.csv"
            exact.write_text("good", encoding="utf-8")
            with mock.patch.object(data, "DATA_DIR", tmp_path):
                self.assertEqual(data._find("ds102_train.csv"), exact)

    def test_stack_blocks_and_dup_col_offset(self):
        blocks = {
            "tfidf": np.zeros((4, 20)),
            "knn": np.zeros((4, 13)),
            "meta": np.zeros((4, 38)),
            "prod": np.zeros((4, 13)),
        }
        X_full, dup_full = stack_blocks(blocks)
        self.assertEqual(X_full.shape, (4, 84))
        self.assertEqual(dup_full, 20 + 13 + DUP_COL_IDX)

        X_no_tfidf, dup_no_tfidf = stack_blocks(blocks, drop=("tfidf",))
        self.assertEqual(X_no_tfidf.shape, (4, 64))
        self.assertEqual(dup_no_tfidf, 13 + DUP_COL_IDX)

        X_no_meta, dup_no_meta = stack_blocks(blocks, drop=("meta",))
        self.assertEqual(X_no_meta.shape, (4, 46))
        self.assertIsNone(dup_no_meta)

    def test_cross_val_level2_runs_and_recomputes_fold_dup(self):
        rng = np.random.default_rng(7)
        y = np.array([i % 4 for i in range(20)])
        comments = [f"binh luan lap {i % 5}" for i in range(20)]  # duplicates span folds
        norm_texts = pd.Series([data.normalize_text(c) for c in comments])
        counts = norm_texts.value_counts()

        X = rng.normal(size=(20, 4 + DUP_COL_IDX + 1))
        dup_col = 4 + DUP_COL_IDX
        X[:, dup_col] = (norm_texts.map(counts).fillna(0) - 1).clip(lower=0).to_numpy(dtype=float)

        seen_folds = []
        orig_fit = __import__("ds102.stacking", fromlist=["fit_level2"]).fit_level2
        folds = data.stratified_folds(y)

        def spy_fit(X_fi, y_fi, **kwargs):
            seen_folds.append(X_fi[:, dup_col].copy())
            return orig_fit(X_fi, y_fi, **kwargs)

        import ds102.stacking as stacking_mod
        with mock.patch.object(stacking_mod, "LGB_ROUNDS", 5), mock.patch.object(stacking_mod, "fit_level2", side_effect=spy_fit):
            oof = cross_val_level2(X, y, n_seeds=1, logreg_share=0.2,
                                   norm_texts=norm_texts, dup_col=dup_col, n_jobs=1)
            p_lgb, p_lr = cross_val_level2(X, y, n_seeds=1, logreg_share=0.2,
                                           norm_texts=norm_texts, dup_col=dup_col, n_jobs=1, return_parts=True)

        self.assertEqual(oof.shape, (20, 4))
        self.assertFalse(np.isnan(oof).any())
        np.testing.assert_allclose(oof.sum(axis=1), np.ones(20), atol=1e-6)
        np.testing.assert_allclose(oof, 0.8 * p_lgb + 0.2 * p_lr, atol=1e-12)

        # Verify each fold used ONLY within-fold dup counts (not global counts).
        for (fi, vi), observed_dup in zip(folds, seen_folds[:len(folds)]):
            expected_fit_dup, _ = fold_dup(norm_texts, fi, vi)
            np.testing.assert_array_equal(observed_dup, expected_fit_dup)

    def test_write_submission_end_to_end(self):
        probs = np.array([
            [0.80, 0.05, 0.10, 0.05],
            [0.45, 0.30, 0.15, 0.10],  # label 1 becomes 0.60 > 0.45 after weight 2
            [0.10, 0.05, 0.80, 0.05],
            [0.05, 0.05, 0.10, 0.80],
        ])
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "sub.csv"
            write_submission([10, 11, 12, 13], probs, out_path, class1_weight=2.0)
            loaded = pd.read_csv(out_path)
        self.assertEqual(list(loaded.columns), ["ID", "spam_label"])
        self.assertEqual(loaded["ID"].tolist(), [10, 11, 12, 13])
        self.assertEqual(loaded["spam_label"].tolist(), [0, 1, 2, 3])
        self.assertFalse(loaded.isna().any().any())
        self.assertTrue(np.issubdtype(loaded["spam_label"].dtype, np.integer))


if __name__ == "__main__":
    unittest.main()
