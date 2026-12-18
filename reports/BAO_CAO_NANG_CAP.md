# Báo cáo nâng cấp dự án (sinh tự động từ file kết quả)

## 1. Dữ liệu

- Bản ghi thô: **88,031** (bonbanh 28,957, bonbanh_2023 30,652, bonbanh_2024_2025 6,495, chotot 21,927).
- Sau làm sạch (có nhãn giá): **79,475** (bonbanh 24,423, bonbanh_2023 28,862, bonbanh_2024_2025 5,614, chotot 20,576); tập chưa nhãn: 281; số nhóm tin rao (group_id): 29,790.
- Trước nâng cấp: dữ liệu MÔ PHỎNG 205 dòng (đã chuyển sang `Data/demo/`, không dùng để huấn luyện).

| Bước làm sạch | Loại | Còn lại |
|---|---:|---:|
| loai_tin_trung_lap | 8,163 | 79,868 |
| gia_thieu_hoac_khong_duong | 1 | 79,867 |
| nam_san_xuat_khong_hop_le | 53 | 79,814 |
| thieu_hang_hoac_dong_xe | 0 | 79,814 |
| xe_khach_>16_cho | 39 | 79,775 |
| hang_dong_xe_khong_khop | 19 | 79,756 |
| gia_ngoai_khoang_10tr_100ty | 149 | 79,607 |
| gia_lech_>15_lan_trung_vi_dong_xe | 132 | 79,475 |

Sửa mức trường (giữ dòng, đặt về thiếu): mileage_km_zero_or_missing_to_nan=22,129, mileage_km_over_1M_to_nan=248, mileage_km_over_100k_per_year_to_nan=129, engine_capacity_implausible_to_nan=5, seats_lt2_to_nan=57

Lý do loại dòng: duplicate_listing=8,163, price_out_of_vnd_range=149, price_ratio_vs_model_median=132, year_invalid=53, out_of_scope_bus=39, brand_model_mismatch=19, price_missing_or_nonpositive=1

Giá (VND) sau làm sạch: trung vị 539 triệu; p1 54 triệu; p99 8.89 tỷ; max 68.0 tỷ.

## 2. Kết quả mô hình (tập test giữ riêng, chia theo nhóm)

| Mô hình | Cấu hình dùng | Val RMSE baseline (tr) | Val RMSE tuned (tr) | Val RMSLE | Test MAE (tr) | Test RMSE (tr) | Test RMSLE | Test R² | MAPE % | medAPE % | trong ±20% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Linear Regression | tuned | 963.6 | 894.2 | 0.2176 | 131.5 | 489.8 | 0.2085 | 0.927 | 13.4 | 7.2 | 85% |
| Random Forest | tuned | 648.0 | 646.0 | 0.1874 | 96.1 | 439.5 | 0.1870 | 0.942 | 11.0 | 5.2 | 89% |
| XGBoost ⭐ | tuned | 650.8 | 617.6 | 0.1764 | 91.4 | 381.8 | 0.1773 | 0.956 | 10.5 | 5.4 | 91% |
| (tham chiếu: trung vị giá) | - | - | - | - | 646.1 | 1,867.3 | 0.9531 | -0.055 | 93.2 | 47.9 | 25% |


Tất cả tỷ lệ chia đã chạy:

| Tỷ lệ | Mô hình | Cấu hình | Val RMSE (tr) | Test MAE (tr) | Test RMSE (tr) | R² | medAPE % | Chọn |
|---|---|---|---:|---:|---:|---:|---:|:-:|
| 80/20 | linear_regression | tuned | 894.2 | 131.5 | 489.8 | 0.927 | 7.2 |  |
| 80/20 | random_forest | tuned | 646.0 | 96.1 | 439.5 | 0.942 | 5.2 |  |
| 80/20 | xgboost | tuned | 617.6 | 91.4 | 381.8 | 0.956 | 5.4 | ✔ |

Mô hình phục vụ API: **xgboost** (phiên bản `20261218-051250-d57f95d`, dữ liệu `57f95dd4783c`).

### So sánh trước/sau (CHỈ mang tính tham khảo)

Kết quả cũ trên dữ liệu mô phỏng (USD, test 41 dòng) KHÔNG so sánh trực tiếp được với kết quả mới (VND, dữ liệu thật). Chỉ R² là không phụ thuộc đơn vị, nhưng vẫn là hai bài toán khác nhau.

| Mô hình | R² cũ (mô phỏng, 80/20) | R² mới (thật, 80/20) |
|---|---:|---:|
| linear_regression | 0.907 | 0.927 |
| random_forest | 0.907 | 0.942 |
| xgboost | 0.924 | 0.956 |

### Đối chứng biến mục tiêu (validation, tham số mặc định)

| Mô hình | Mục tiêu | MAE (tr) | RMSE (tr) | R² | medAPE % |
|---|---|---:|---:|---:|---:|
| linear_regression | log1p(price) | 174.4 | 963.6 | 0.757 | 8.1 |
| linear_regression | price (VND) | 260.5 | 866.4 | 0.804 | 19.5 |
| random_forest | log1p(price) | 110.4 | 648.0 | 0.890 | 5.4 |
| random_forest | price (VND) | 110.2 | 634.5 | 0.895 | 5.5 |
| xgboost | log1p(price) | 135.4 | 650.8 | 0.889 | 7.8 |
| xgboost | price (VND) | 134.2 | 613.2 | 0.902 | 10.2 |

## 3. Permutation importance (xgboost, test)

Xáo trộn một cột (hoặc cả nhóm cột tương quan, dòng [nhóm]) rồi đo RMSE tăng thêm. Các cột tương quan (hãng/dòng/phiên bản) chia sẻ vai trò nên xem cả dòng nhóm; đây là mức phụ thuộc của mô hình, không phải quan hệ nhân quả.

| Đặc trưng | RMSE tăng khi xáo (triệu VND) |
|---|---:|
| [nhóm] thông số máy (engine_capacity+transmission+fuel_type+drivetrain+seats) | 1,510.5 |
| engine_capacity | 1,234.3 |
| [nhóm] mức sử dụng (year+mileage_km) | 1,187.4 |
| year | 1,138.8 |
| [nhóm] định danh xe (brand+model+variant+body_type) | 797.8 |
| [nhóm] thị trường (origin+province) | 681.6 |
| transmission | 654.2 |
| brand | 650.0 |
| origin | 640.3 |
| drivetrain | 394.3 |
| mileage_km | 282.2 |
| model | 161.7 |

## 4. Hiệu năng theo nhóm (mô hình tốt nhất, test)

| Nhóm theo | Giá trị | n | MAE (tr) | RMSE (tr) | R² | medAPE % |
|---|---|---:|---:|---:|---:|---:|
| age_band | 0-2 năm | 1696 | 109.0 | 358.8 | 0.961 | 4.5 |
| age_band | 3-5 | 3420 | 153.4 | 672.6 | 0.954 | 4.2 |
| age_band | 6-10 | 5815 | 82.8 | 259.6 | 0.949 | 4.8 |
| age_band | 11-20 | 4090 | 57.0 | 188.7 | 0.909 | 7.0 |
| age_band | >20 | 795 | 26.9 | 62.5 | 0.646 | 15.0 |
| price_band | <300tr | 3591 | 25.0 | 52.0 | 0.531 | 8.5 |
| price_band | 300-600tr | 5567 | 29.0 | 47.0 | 0.699 | 4.3 |
| price_band | 0.6-1 tỷ | 3360 | 52.1 | 93.1 | 0.292 | 4.3 |
| price_band | 1-2 tỷ | 1904 | 125.6 | 219.8 | 0.409 | 5.4 |
| price_band | >2 tỷ | 1394 | 559.3 | 1,245.6 | 0.918 | 6.9 |
| mileage_known | có km | 11204 | 80.8 | 250.9 | 0.963 | 5.4 |
| mileage_known | không có km | 4612 | 117.2 | 589.1 | 0.951 | 5.3 |
| source | bonbanh | 4586 | 86.1 | 351.5 | 0.972 | 5.0 |
| source | bonbanh_2023 | 5896 | 103.1 | 484.3 | 0.947 | 4.8 |
| source | bonbanh_2024_2025 | 1072 | 104.1 | 336.3 | 0.961 | 4.9 |
| source | chotot | 4262 | 77.6 | 234.9 | 0.858 | 7.2 |

## 5. 10 ca sai tuyệt đối lớn nhất (test)

| Nguồn | Hãng | Dòng | Năm | Km | Giá thực (tr) | Dự đoán (tr) |
|---|---|---|---:|---:|---:|---:|
| bonbanh_2023 | lamborghini | huracan | 2022 | - | 33,000.0 | 16,507.0 |
| bonbanh_2023 | rolls-royce | ghost | 2022 | - | 38,999.0 | 24,816.8 |
| bonbanh_2023 | rolls-royce | cullinan | 2022 | - | 45,000.0 | 33,949.6 |
| bonbanh | rolls-royce | cullinan | 2021 | - | 41,500.0 | 31,961.2 |
| bonbanh_2023 | rolls-royce | ghost | 2022 | - | 38,888.0 | 29,622.0 |
| bonbanh | rolls-royce | cullinan | 2021 | - | 40,500.0 | 31,961.2 |
| bonbanh_2023 | rolls-royce | cullinan | 2021 | 1,500 | 22,500.0 | 30,270.3 |
| bonbanh | rolls-royce | ghost | 2016 | - | 25,500.0 | 18,202.9 |
| bonbanh_2024_2025 | land rover | range rover | 2025 | - | 20,499.0 | 13,400.7 |
| bonbanh_2023 | porsche | 911 | 2020 | 1,000 | 15,500.0 | 8,866.8 |

## 6. Hạn chế

- Giá là **giá niêm yết** (người bán rao) của xe đời đến năm 2025 (thu thập 2022–2026), không phải giá giao dịch; không phản ánh giá hiện tại.
- Không có ngày đăng, mã lực; `variant` chỉ có ở bonbanh (2022–2025), `province` có ở chotot, `bonbanh_2023` và `bonbanh_2024_2025` (giá trị thiếu được mô hình xử lý như một nhóm).
- bonbanh ghi km = 0 cho 22,129 tin, được coi là 'chưa khai báo' (thiếu), không phải xe chạy 0 km.
- Tên dòng xe không hoàn toàn thống nhất giữa 2 nguồn (vd chotot chỉ giữ từ đầu: `cx` so với `cx5`).
- Không phát hiện được cùng một xe đăng trên cả hai website; tin đăng lặp trong cùng website (kể cả qua các đợt bonbanh 2022, 2023 và `bonbanh_2024_2025`) được gom nhóm khi chia dữ liệu.
- Xe hiếm/siêu sang có rất ít mẫu nên sai số lớn (vd Rolls-Royce, Maybach); ba mô hình có thể lệch nhau hàng chục tỷ VND cho các xe này. R² trong từng phân khúc giá thấp một phần vì phương sai giá trong mỗi dải hẹp, hãy đọc cùng medAPE.
- Một số giá nghi sai vẫn còn vì không đủ bằng chứng để loại theo quy tắc (vd Audi Q7 2012 giá 9,5 tỷ trên chotot, chỉ lệch ~10 lần trung vị dòng xe < ngưỡng 15 lần); chúng làm tăng sai số test.
- Mô hình tốt nhất đổi giữa các tỷ lệ chia (chọn theo validation); chênh lệch RF/XGBoost ở 80/20 rất nhỏ (xem bảng), không nên coi một mô hình là vượt trội chắc chắn.
- Dữ liệu do bên thứ ba crawl; kiểm tra điều khoản sử dụng và giấy phép GPL-3.0 / Apache 2.0 của các nguồn gốc khi dùng ngoài mục đích học tập.
