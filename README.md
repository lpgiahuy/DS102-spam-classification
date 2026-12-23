# DS102 – Phân loại review spam tiếng Việt

**Nhóm:** Nguyễn Huy Hoàng (24520555), Nguyễn Phi Hoàng (24520559), Lê Phạm Gia Huy (24520668) · **Lớp:** DS102.R11.CNVN

Đầu vào là một review trên sàn thương mại điện tử, đầu ra là một trong 4 nhãn:
0 no-spam, 1 fake review, 2 review on brand only, 3 non-review. Độ đo: **F1-macro**.

**Kết quả bản cuối: public leaderboard 0.80558, F1-macro CV khoảng 0.808.**

**Báo cáo:** [`bao_cao_pdf/BaoCao_DS102.pdf`](bao_cao_pdf/BaoCao_DS102.pdf)

## 1. Chạy lại

Dữ liệu cuộc thi không có trong repo này. Cần Python 3.12. Đặt `ds102_train.csv`, `ds102_dev.csv`, `ds102_test.csv` vào `data/`, rồi:

```
pip install -r requirements.txt
python train.py
```

Kết quả là `submission.csv` (cột `ID,spam_label`). Không cần GPU; mất khoảng 7 phút trên CPU 8 nhân.
Lần đầu chạy sẽ tạo thư mục `cache/`; xoá thư mục này nếu muốn tính lại tầng 1 từ đầu.

Cùng pipeline này có ở dạng notebook giải thích từng bước: `notebooks/final_stacking.ipynb`. Chạy trên Kaggle thì thêm 3 file dữ liệu
và các file trong `artifacts/transformers/` bằng Add Input.

Chạy lại có thể lệch nhẹ do tính toán đa luồng. Lần kiểm tra từ đầu của chúng em (`logs/train.log`) cho CV 0.8082
và khác file đã nộp ở 11 trên 3.974 dòng. File đã nộp là `submissions/submission_final.csv`.

## 2. Phương pháp

Stacking hai tầng:

| Tầng | Thành phần |
|---|---|
| 1 | Logistic Regression, LinearSVC, NB-SVM trên TF-IDF từ, ký tự và token `pyvi` |
| 1 | Tỉ lệ nhãn của các láng giềng gần nhất (k-NN) |
| 1 | Xác suất của 5 transformer **đã fine-tune**: PhoBERT và ViSoBERT, đọc bình luận, có hoặc không kèm tên / mô tả sản phẩm; mỗi mô hình lấy trung bình 2 seed |
| 1 | Đặc trưng thủ công: độ dài, emoji, rating, số bán, độ giống với tên/mô tả sản phẩm, từ khoá về shop và sản phẩm, tỉ lệ nhãn theo sản phẩm |
| 2 | LightGBM (5 seed) trộn 20% Logistic Regression, trọng số lớp căn bậc hai |
| Quyết định | Nhân xác suất nhãn 1 với 2 rồi lấy argmax, vì nhãn 1 chỉ chiếm 1,4% |

Điểm của các mô hình tầng 1 trên train+dev đều là **out-of-fold** (5-fold): điểm của mỗi dòng đến từ mô hình chưa học dòng đó.

## 3. Kết quả

| Bản | F1-macro CV | Public |
|---|---|---|
| ML cổ điển (SVM, LR, NB-SVM, k-NN, LightGBM) | 0.766 | 0.77647 |
| + cosine với sản phẩm, từ khoá, tỉ lệ nhãn theo sản phẩm (`baselines/train_classical.py`) | 0.772 | 0.77556 |
| + embedding cố định `multilingual-e5-base` và `bge-m3`, không fine-tune (`baselines/train_embed.py`) | 0.789 | 0.78160 |
| **+ PhoBERT/ViSoBERT fine-tune, bỏ embedding cố định (`train.py`)** | **0.808** | **0.80558** |

Dòng đầu là phiên bản trước của `train_classical.py`, chưa có 13 đặc trưng của dòng thứ hai.
CV là trung bình của 3 cách chia fold ở tầng 2. Cấu hình được chọn theo chính CV này, nên CV có thể hơi lạc quan.

F1 từng nhãn của bản cuối (một cách chia fold, `logs/train.log`): 0.949 / 0.671 / 0.683 / 0.914.

**Hạn chế.** Nhầm lẫn lớn nhất là giữa nhãn 0 và 2. Các câu ngắn chỉ nói về giao hàng được gán cả hai nhãn trong
dữ liệu (70% nhãn 0, 30% nhãn 2 trên 325 câu). Bài báo của bộ dữ liệu (Van Dinh và cộng sự, 2022, arXiv:2207.14636)
cũng ghi nhận độ đồng thuận giữa người gán nhãn chỉ ở mức kappa trung bình 0.68 cho tác vụ 4 nhãn.

## 4. Cách dùng tập test

Tập test chỉ dùng để dự đoán. TF-IDF, k-NN, đếm bình luận trùng, tỉ lệ nhãn và mọi mô hình chỉ học từ train+dev.

- Một phiên bản trước đó của nhóm có đếm bình luận trùng trên cả tập test. Bản nộp này đã bỏ phần đó.
- Notebook fine-tune có tuỳ chọn `SELF_TRAIN` (tự gán nhãn cho dòng test rồi học thêm). Nhóm từng thử, nhưng
  **không dùng** trong bản cuối: cả 5 mô hình đều chạy với `SELF_TRAIN = False`.

## 5. Fine-tune lại các transformer (không bắt buộc)

Dự đoán của các transformer đã có sẵn trong `artifacts/transformers/`, nên `train.py` chạy được ngay.
Muốn huấn luyện lại thì mở `notebooks/finetune_transformer.ipynb` trên Kaggle (GPU T4, Internet On), thêm dữ liệu và
`artifacts/folds.npy`, rồi chạy từng dòng dưới đây, mỗi dòng với `SEED = 42` và `SEED = 1` (10 lần chạy):

| Tag | `MODEL` | `CONTEXT` | `CONTEXT_FIELD` |
|---|---|---|---|
| `visobert` | `uitnlp/visobert` | False | – |
| `visobert_ctx` | `uitnlp/visobert` | True | `product_name` |
| `phobert` | `vinai/phobert-base-v2` | False | – |
| `phobert_ctx` | `vinai/phobert-base-v2` | True | `product_name` |
| `phobert_desc` | `vinai/phobert-base-v2` | True | `description` |

Với PhoBERT, bỏ dấu `#` ở dòng cấu hình `phobert` (có `SEGMENT = True`, `LR = 2e-5`) và thêm secret `HF_TOKEN` trên Kaggle.
Giữ `MODE = "cv"`, `EPOCHS = 4`, `SELF_TRAIN = False`. Chép các file `bert_oof_*.npy` và `bert_test_*.npy` vào
`artifacts/transformers/`.

## 6. Cấu trúc thư mục

```
train.py            pipeline cuối cùng
ds102/              đọc dữ liệu, đặc trưng, mô hình tầng 1, k-NN, tầng 2
baselines/          hai bản so sánh: ML cổ điển, embedding cố định
notebooks/          final_stacking (bản cuối, có giải thích), finetune_transformer, baseline_embedding
artifacts/          cách chia fold và dự đoán của transformer
submissions/        file đã nộp: ml1, ml2 và bản cuối
ablation.py         đo đóng góp từng thành phần (kết quả ở logs/ablation.log)
bao_cao_pdf/        báo cáo PDF
report/             mã nguồn LaTeX của báo cáo; cần thêm sn-jnl.cls và sn-mathphys-num.bst từ template Springer Nature
logs/               kết quả chạy
```

`logs/baseline_embedding_e5.log` là bản chạy chỉ với `e5-base` (CV 0.786). Bản có thêm `bge-m3` chạy trên Kaggle.
