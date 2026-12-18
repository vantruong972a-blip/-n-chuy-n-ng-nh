# Vai trò đo được của từng thuật toán (tập validation, mô hình fit trên train)

Sai số tương đối: RMSLE (log-giá, nhỏ hơn là tốt hơn) và sai số phần trăm trung vị (medAPE). 'Thắng' = thấp nhất trong phân khúc.

| Mô hình | Vai trò | Thắng RMSLE | Thắng medAPE | RMSLE toàn bộ | medAPE toàn bộ (%) |
|---|---|---|---|---|---|
| Linear Regression | Quy luật khấu hao | 0/13 | 0/13 | 0.2176 | 7.62 |
| Random Forest | Đối chứng ổn định | 0/13 | 8/13 | 0.1874 | 5.62 |
| XGBoost | Định giá chính | 13/13 | 5/13 | 0.1764 | 5.6 |

Mô hình mặc định: **XGBoost**. Khuyến nghị theo giá dự đoán (chỉ đổi khi tốt hơn >= 3%):

| Giá dự đoán | n | Khuyến nghị | RMSLE từng mô hình |
|---|---|---|---|
| dưới 300 triệu | 3326 | XGBoost | Linear Regression 0.2902, Random Forest 0.266, XGBoost 0.2579 |
| 300 triệu – 500 triệu | 3698 | XGBoost | Linear Regression 0.1868, Random Forest 0.1651, XGBoost 0.1529 |
| 500 triệu – 800 triệu | 4281 | XGBoost | Linear Regression 0.1466, Random Forest 0.1408, XGBoost 0.1311 |
| 800 triệu – 1.2 tỷ | 1921 | XGBoost | Linear Regression 0.1725, Random Forest 0.1497, XGBoost 0.136 |
| 1.2 tỷ – 2 tỷ | 1191 | XGBoost | Linear Regression 0.2128, Random Forest 0.1669, XGBoost 0.1543 |
| trên 2 tỷ | 1488 | XGBoost | Linear Regression 0.3078, Random Forest 0.2029, XGBoost 0.1834 |
