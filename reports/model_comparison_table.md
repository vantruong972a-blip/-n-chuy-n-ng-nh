| Mô hình | Cấu hình dùng | Val RMSE baseline (tr) | Val RMSE tuned (tr) | Val RMSLE | Test MAE (tr) | Test RMSE (tr) | Test RMSLE | Test R² | MAPE % | medAPE % | trong ±20% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Linear Regression | tuned | 963.6 | 894.2 | 0.2176 | 131.5 | 489.8 | 0.2085 | 0.927 | 13.4 | 7.2 | 85% |
| Random Forest | tuned | 648.0 | 646.0 | 0.1874 | 96.1 | 439.5 | 0.1870 | 0.942 | 11.0 | 5.2 | 89% |
| XGBoost ⭐ | tuned | 650.8 | 617.6 | 0.1764 | 91.4 | 381.8 | 0.1773 | 0.956 | 10.5 | 5.4 | 91% |
| (tham chiếu: trung vị giá) | - | - | - | - | 646.1 | 1,867.3 | 0.9531 | -0.055 | 93.2 | 47.9 | 25% |
