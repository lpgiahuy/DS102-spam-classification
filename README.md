# DS102 – Phân loại review spam tiếng Việt

**Nhóm:** Nguyễn Huy Hoàng (24520555), Nguyễn Phi Hoàng (24520559), Lê Phạm Gia Huy (24520668) · **Lớp:** DS102.R11.CNVN

Đầu vào là một review trên sàn thương mại điện tử, đầu ra là một trong 4 nhãn:
0 no-spam, 1 fake review, 2 review on brand only, 3 non-review. Độ đo: **F1-macro**.

**Kết quả bản cuối: F1-macro CV 5-fold out-of-fold dùng chung (`seed=42`) `0.8066`; Kaggle public leaderboard `0.81325`.**

**Báo cáo:** [`bao_cao_pdf/BaoCao_DS102.pdf`](bao_cao_pdf/BaoCao_DS102.pdf)

## 1. Chạy lại

Dữ liệu cuộc thi không có trong repo này. Cần Python 3.12+ (đã kiểm chứng trên Python 3.13.17). Đặt `ds102_train.csv`, `ds102_dev.csv`, `ds102_test.csv` vào `data/`, rồi:

```bash
pip install -r requirements.txt
python train.py
```

Kết quả là `submission.csv` (cột `ID,spam_label`). Không cần GPU; mất khoảng 5 phút trên CPU 8 nhân.
Lần đầu chạy sẽ tạo thư mục `cache/` (tên file có kèm kích thước dữ liệu để tránh đụng độ khi chạy `DS102_SMOKE`); xoá thư mục này nếu muốn tính lại tầng 1 từ đầu.

Tái lập các mốc, bảng cắt bỏ, kiểm thử và hình báo cáo:

```bash
python -m unittest discover -s tests -v
python ablation.py
python baselines/train_classical.py --no-product-features
python baselines/train_classical.py
python report/make_report_artifacts.py
```

Cùng pipeline này có ở dạng notebook gọn import trực tiếp từ `ds102/`: `notebooks/final_stacking.ipynb` (và `notebooks/baseline_embedding.ipynb` cho nhánh embedding cố định).

LightGBM được cấu hình `deterministic=True`, `force_col_wise=True`, `num_threads=1` trong vòng `Parallel` nên chạy lại cho kết quả ổn định (`logs/train.log`: CV `0.8066`, khớp hoàn toàn với `ablation.py` và `report/make_report_artifacts.py`). File đã nộp Kaggle của bản này là `submissions/submission_final_v2.csv`, được tạo ở một môi trường khác (CV `0.8065`) nên số dòng mỗi nhãn lệch nhẹ so với `logs/train.log` (`[2901 46 331 696]` so với `[2895 47 332 700]`); `deterministic=True` chỉ bảo đảm kết quả lặp lại trên cùng môi trường. Bản trước đợt sửa lỗi là `submissions/submission_final.csv` (public `0.80558`).

## 2. Phương pháp

Stacking hai tầng:

| Tầng | Thành phần |
|---|---|
| 1 | Logistic Regression, LinearSVC, NB-SVM trên TF-IDF từ, ký tự và token `pyvi` |
| 1 | Tỉ lệ nhãn của các láng giềng gần nhất (k-NN) |
| 1 | Xác suất của 5 transformer **đã fine-tune**: PhoBERT và ViSoBERT, đọc bình luận, có hoặc không kèm tên / mô tả sản phẩm; mỗi mô hình lấy trung bình 2 seed (10 checkpoint/cấu hình khi suy luận test) |
| 1 | Đặc trưng thủ công: độ dài, emoji, URL, rating, số bán, số bản sao khác (`dup`), chuỗi ký tự Unicode lặp cuối câu, độ giống với tên/mô tả sản phẩm, từ khoá shop/sản phẩm (ranh giới từ), tỉ lệ nhãn theo sản phẩm (OOF) |
| 2 | LightGBM (5 seed, `bagging_freq=1`, `deterministic=True`) trộn 20% Logistic Regression, trọng số lớp căn bậc hai |
| Quyết định | Nhân xác suất nhãn 1 với 2 rồi lấy argmax, vì nhãn 1 chỉ chiếm 1,4% |

Mọi mô hình tầng 1, `target_encoding`, `dup` (đếm riêng trong từng fold huấn luyện) và tầng 2 đều dùng **cùng một cách chia 5-fold phân tầng (`seed=42`)**. Cách này bảo đảm mỗi dòng không thấy nhãn của chính nó ở tầng 1; tuy nhiên vẫn còn rò rỉ gián tiếp qua đặc trưng tầng 1 do không dùng nested CV (tốn kém cho 50 checkpoint transformer).

## 3. Kết quả

| Bản | F1-macro CV (5-fold, `seed=42`) | Public* |
|---|---|---|
| ML cổ điển (`baselines/train_classical.py --no-product-features`, 71 đặc trưng) | 0.7641 | 0.77647 |
| + 13 đặc trưng liên hệ với sản phẩm (`baselines/train_classical.py`, 84 đặc trưng) | 0.7677 | 0.77556 |
| + embedding cố định `multilingual-e5-base` và `bge-m3`, không fine-tune (`baselines/train_embed.py`) | 0.7871** | 0.78160 |
| **+ PhoBERT/ViSoBERT fine-tune, bỏ embedding cố định (`train.py`, 104 đặc trưng)** | **0.8066** | **0.81325** |

\* Dòng cuối là điểm Kaggle của code hiện tại (`submission_final_v2.csv`, nộp 25/12/2026; bản trước khi sửa đạt `0.80558`). Ba dòng đầu giữ nguyên điểm của bản đã nộp trước khi đồng bộ cách chia CV và sửa lỗi đặc trưng (`has_url`, `dup`, `keyword_features`, `nonalpha_tail`).  
\** Kết quả lưu tại `logs/baseline_embedding.log` theo giao thức 5-fold dùng chung (`seed=42`): riêng `e5-base` đạt `0.7832`; cả `bge-m3` (được chọn) lẫn `e5-base + bge-m3` đều đạt `0.7871`.

F1 từng nhãn của bản cuối (`logs/train.log`): `0.9482 / 0.6814 / 0.6825 / 0.9144` (từng fold: `[0.8039, 0.8089, 0.8210, 0.8103, 0.7885]`).

**Hạn chế.** Nhầm lẫn lớn nhất là giữa nhãn 0 và 2 (`411` mẫu lớp 0 đoán thành 2, `327` mẫu ngược lại). Trong 134 bình luận chứa cụm `"chất lượng sản phẩm tuyệt vời"`, 77 mang nhãn 0, 48 mang nhãn 1 và 9 mang nhãn 3; với 215 bình luận ngắn (<40 ký tự) chỉ có từ khoá shop/giao hàng, phân bố là `[125, 0, 82, 8]`. Bài báo của bộ dữ liệu (Dinh và cộng sự, 2022, arXiv:2207.14636) cũng ghi nhận độ đồng thuận giữa người gán nhãn chỉ ở mức kappa trung bình 0.68 cho tác vụ 4 nhãn.

## 4. Cách dùng tập test

Tập test chỉ dùng để dự đoán. TF-IDF, k-NN, số bản sao khác (`dup`), tỉ lệ nhãn theo sản phẩm và mọi mô hình chỉ học từ train+dev.

- Một phiên bản trước đó của nhóm có đếm bình luận trùng trên cả tập test. Bản này đã bỏ phần đó.
- Notebook fine-tune có tuỳ chọn `SELF_TRAIN` (tự gán nhãn cho dòng test rồi học thêm). Nhóm từng thử, nhưng **không dùng** trong bản cuối: cả 5 mô hình đều chạy với `SELF_TRAIN = False`.

## 5. Fine-tune lại các transformer (không bắt buộc)

Dự đoán của các transformer đã có sẵn trong `artifacts/transformers/`, nên `train.py` chạy được ngay.
Muốn huấn luyện lại thì mở `notebooks/finetune_transformer.ipynb` trên Kaggle (GPU T4, Internet On), thêm dữ liệu và `artifacts/folds.npy`, rồi chạy từng dòng dưới đây, mỗi dòng với `SEED = 42` và `SEED = 1` (10 lần chạy):

| Tag | `MODEL` | `CONTEXT` | `CONTEXT_FIELD` |
|---|---|---|---|
| `visobert` | `uitnlp/visobert` | False | – |
| `visobert_ctx` | `uitnlp/visobert` | True | `product_name` |
| `phobert` | `vinai/phobert-base-v2` | False | – |
| `phobert_ctx` | `vinai/phobert-base-v2` | True | `product_name` |
| `phobert_desc` | `vinai/phobert-base-v2` | True | `description` |

Với PhoBERT, bỏ dấu `#` ở dòng cấu hình `phobert` (có `SEGMENT = True`, `LR = 2e-5`) và thêm secret `HF_TOKEN` trên Kaggle. Giữ `MODE = "cv"`, `EPOCHS = 4`, `SELF_TRAIN = False`. Chép các file `bert_oof_*.npy` và `bert_test_*.npy` vào `artifacts/transformers/`.

## 6. Cấu trúc thư mục

```text
train.py                     pipeline cuối cùng
ablation.py                  đo đóng góp từng thành phần (kết quả ở logs/ablation.log)
ds102/                       đọc dữ liệu, đặc trưng, mô hình tầng 1, k-NN, stacking dùng chung
baselines/                   hai bản so sánh: ML cổ điển, embedding cố định
notebooks/                   final_stacking, baseline_embedding (import từ ds102), finetune_transformer
tests/                       unit test kiểm tra các bất biến đặc trưng, cache, fold, schema nộp
artifacts/                   cách chia fold và dự đoán của transformer
submissions/                 file đã nộp Kaggle: ml1, ml2, final (trước đợt sửa lỗi) và final_v2 (code hiện tại)
bao_cao_pdf/                 báo cáo PDF
report/                      mã nguồn LaTeX, BibTeX, script sinh bảng/hình (make_report_artifacts.py) và figures/
logs/                        kết quả chạy (train, ablation, baseline_ml1, baseline_ml, baseline_embedding, report_artifacts)
```
