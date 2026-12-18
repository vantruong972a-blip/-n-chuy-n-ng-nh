# Nguồn dữ liệu thật

| File | Nguồn gốc | Số bản ghi gốc | Ghi chú |
|---|---|---|---|
| `bonbanh_used_cars.json` | tin rao xe cũ trên bonbanh.com (~2022) | 28.957 | giá VND; không có tỉnh/thành, không có ngày đăng |
| `chotot_used_cars.csv`   | tin rao xe cũ trên xe.chotot.com (~2022) | 21.927 | giá VND; có tỉnh/thành (suy ra từ URL tin) |
| `bonbanh_2023_cars.csv`  | tin rao xe trên bonbanh.com (2023) | 30.652 | giá VND; gồm 4.006 tin xe đời 2023 |
| `bonbanh_2023_sellers.csv` | thông tin người bán bonbanh.com (2023) | 30.652 | dùng để trích tỉnh/thành theo mã tin cho `bonbanh_2023_cars.csv` |
| `bonbanh_2025_apr.csv` | tin rao xe trên bonbanh.com (đợt 04/2025) | 12.191 | lọc lấy 603 tin xe đời 2024–2025 (có tỉnh/thành, URL) |
| `bonbanh_2024_2025_cars.csv` | tin rao xe trên bonbanh.com (27 cột) | 27.899 | lọc lấy 4.511 tin xe đời 2024–2025 (có phiên bản, tỉnh/thành) |
| `bonbanh_2025_dec.csv` | tin rao xe trên bonbanh.com (cuối 2025) | 13.453 | lọc lấy 1.381 tin xe đời 2024–2025 (có URL, giá VND) |

- Hai file đầu (~2022) được thu thập (crawl) bởi dự án mã nguồn mở
  <https://github.com/Hyprnx/used-cars-prices-prediction> (commit `d0ee2b5afae0b4bf008e59f46299309f5154cb9a`,
  giấy phép GPL-3.0).
- Hai file 2023 thuộc bộ dữ liệu mở Kaggle <https://www.kaggle.com/datasets/nguynthanhlun/vietnamese-car-price>
  (giấy phép Apache 2.0), bản sao nguyên gốc tại GitHub `mquaan/Car_price_analysis`
  (commit `6431c44b5235d7222fc98506f8bd11fd916b21e0`).
- Ba file 2024–2025 thu thập từ tin rao bonbanh.com tại các commit cố định:
  - `thuonguyenvan/Predicting-used-car-prices-in-Vietnam` (`50dd93cdd0038bfc8fcd32a10642e916e5d423d5`)
  - `nguyenanfms/bonbanh-car-price-analysis` (`e36ed6f52ad1635c4b5e906ebce6aecd65b639c8`)
  - `Duong5326/MachineLearning` (`ffb9015d81ab8f1913f9e9a9e1ff3b7c4efd405e`)
  *(Chỉ trích các tin xe đời 2024–2025 từ 3 file này để tránh lệch mặt bằng giá theo thời điểm với dữ liệu 2022–2023 của các đời xe cũ hơn.)*
- Tất cả file gốc **được giữ nguyên, không sửa** trong thư mục này. Mọi bước làm sạch nằm trong
  `src/preprocess.py` và ghi ra `Data/processed/`.

Tải lại / kiểm tra toàn vẹn: `python scripts/download_data.py` (so SHA-256 với `CHECKSUMS.sha256`).

## Hạn chế cần biết
- Đây là **giá niêm yết** (người bán rao), thường cao hơn giá chốt; dữ liệu thu thập giai đoạn 2022–2025 (xe đời đến 2025).
- Dữ liệu do bên thứ ba crawl từ các website thương mại: hãy kiểm tra điều khoản sử dụng của bonbanh/chotot
  và giấy phép GPL-3.0 / Apache 2.0 của các nguồn gốc trước khi dùng cho mục đích ngoài học tập/nghiên cứu.
- Không có cột ngày đăng, mã lực (horsepower); `variant` chỉ suy ra được cho bonbanh (2022–2025); `province` có cho chotot, `bonbanh_2023`, `bonbanh_2025_apr` và `bonbanh_2024_2025_cars`.
- Không thể phát hiện cùng một xe đăng trên cả hai website (không có số khung/biển số); tin trùng mã tin giữa các đợt bonbanh được khử trong `src/preprocess.py`.
- Các nguồn khác trong repo gốc không dùng: `sanxehot` (không có hãng/số chỗ, năm là chuỗi, nhiều giá trùng
  lặp bất thường), `xetot` (chỉ 390 tin).
