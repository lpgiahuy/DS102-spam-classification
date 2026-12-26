# EDA cho slide thuyết trình (5 phút)

Số liệu và hình sinh bằng `DS102_DATA=<thư mục csv> python report/eda.py`. Phần EDA nên chiếm 2 slide, khoảng 1,5 phút.

## Slide 1 – Bộ dữ liệu

Hình: `figures/eda/labels.png`

- Train 14.306, dev 1.590, test 3.974 dòng. Ba cột văn bản (bình luận, tên, mô tả sản phẩm) không có ô rỗng.
- Lệch lớp mạnh: nhãn 0 chiếm 73,6%, nhãn 1 chỉ 1,4% (228 mẫu), nhưng F1-macro tính 4 lớp ngang nhau.
- Tỉ lệ nhãn của train và dev gần nhau (73,5 / 1,5 / 7,7 / 17,3% so với 74,4 / 1,1 / 7,5 / 17,0%), nên gộp lại để kiểm định chéo.
- 99,4% dòng test thuộc sản phẩm đã có trong train/dev; chỉ 1,4% bình luận test trùng với bình luận đã có nhãn.

## Slide 2 – Dấu hiệu phân biệt nhãn

Hình: `figures/eda/signals.png`

- Đánh giá giả: dài hơn (trung vị 223 ký tự so với 92), hay chép mô tả (10,5%), hay bị lặp (7,0%).
- Chỉ thương hiệu: 62,3% nói về cửa hàng nhiều hơn sản phẩm.
- Không phải đánh giá: 16,4% có chữ cái lặp từ 6 lần liền.
- Đánh giá giả và không phải đánh giá tập trung ở sản phẩm bán chạy (trung vị khoảng 22.000 lượt bán so với 2.700).

## Hình dự phòng cho phần hỏi đáp

- `figures/eda/length.png`: phân bố độ dài. Các nhãn chồng lấn nhiều, chỉ độ dài thì không đủ.
- `figures/eda/rating.png`: hơn 90% mọi nhãn là 5 sao, số sao gần như không phân biệt được.
- `figures/eda/category.png`: tỉ lệ spam từ 14,8% (Điện Tử) đến 34,5% (Thời Trang).
- Nhãn không nhất quán: trong 80 câu bị lặp, 6 câu mang hơn một nhãn.
