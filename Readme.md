# Air Pollutant Concentration Prediction

Dự đoán nồng độ các chất ô nhiễm không khí (**CO, NO₂, SO₂, PM2.5, PM10**) trong **1, 2, 3 giờ tiếp theo** tại **Thành phố Thủ Đức** (TP. Hồ Chí Minh) bằng các mô hình máy học, dựa trên dữ liệu khí tượng và nồng độ chất ô nhiễm tại thời điểm hiện tại cùng 3 giờ trước đó.

> Đồ án nhóm 09 – Trường Đại học Công nghệ Thông tin, ĐHQG TP.HCM.
> Tác giả: Phạm Thị Hồng Hạnh (23520442@gm.uit.edu.vn)

---

## 1. Bài toán

| | Mô tả |
|---|---|
| **Input** | Thời điểm hiện tại; thông tin khí tượng (nhiệt độ, mã thời tiết, …) và nồng độ CO, NO₂, SO₂, PM2.5, PM10 tại thời điểm hiện tại và 1, 2, 3 giờ trước |
| **Output** | 15 giá trị: nồng độ 5 chất ô nhiễm tại t+1h, t+2h, t+3h (µg/m³) |

Sau khi xử lý và tạo đặc trưng, bộ dữ liệu có **47 đặc trưng đầu vào** và **15 biến mục tiêu**.

## 2. Dữ liệu

- **Khu vực:** Thủ Đức (lat `10.8486`, lon `106.7721`)
- **Thời gian:** 01/01/2021 – 30/11/2025, theo giờ, tổng cộng **43.080 mẫu**, 12 thuộc tính
- **Nguồn:**
  - [Open-Meteo](https://open-meteo.com/): nhiệt độ, độ ẩm, áp suất, lượng mưa, độ che phủ mây, mã thời tiết (WMO 4677)
  - [OpenWeatherMap Air Pollution API](https://openweathermap.org/api/air-pollution): nồng độ CO, NO₂, SO₂, PM2.5, PM10
- **Chia tập dữ liệu (theo thời gian, tránh rò rỉ):**
  - Train: 01/01/2021 – 31/12/2024 (35.064 dòng)
  - Test: 01/01/2025 – 30/11/2025 (8.016 dòng)

## 3. Cấu trúc thư mục

```
.
├── crawl_data.ipynb     # Thu thập dữ liệu thời tiết + chất lượng không khí, merge thành FinalData.csv
├── EDA.ipynb            # Phân tích dữ liệu khám phá (chỉ trên tập train)
├── main.ipynb           # Tiền xử lý, feature engineering, huấn luyện, đánh giá
├── Data/                # WeatherData.csv, ChemicalData.csv, FinalData.csv (sinh ra sau khi crawl)
├── Model/               # Các mô hình đã huấn luyện (.pkl)
└── README.md
```

## 4. Quy trình thực hiện

### 4.1. Thu thập dữ liệu (`crawl_data.ipynb`)
1. Gọi Open-Meteo API (có cache + retry) để lấy dữ liệu thời tiết, chuyển múi giờ về `Asia/Bangkok`.
2. Gọi OpenWeatherMap Air Pollution API (chia thành 2 khoảng 2021–2023 và 2024–2025) để lấy nồng độ chất ô nhiễm, chuyển về giờ Việt Nam.
3. Merge theo `time` và lưu thành `Data/FinalData.csv`.

### 4.2. Phân tích dữ liệu (`EDA.ipynb`)
- Giá trị khuyết ở các cột chất ô nhiễm (~1,4%), xuất hiện đồng thời ở cả 5 cột.
- Các biến ô nhiễm lệch phải mạnh, có nhiễu giá trị lớn và giá trị âm (lỗi cảm biến).
- Các chất ô nhiễm tương quan thuận mạnh với nhau (thường ≥ 0,7, ngoại trừ NO₂); `temperature_2m` và `relative_humidity_2m` tương quan nghịch (-0,79).
- Có tính chu kỳ rõ theo **giờ trong ngày** và **tháng trong năm**.

### 4.3. Tiền xử lý & Feature engineering (`main.ipynb`)
| Bước | Phương pháp |
|---|---|
| Điền khuyết | Nội suy **cubic spline** (fit trên train, áp dụng cho cả train và test) |
| Giá trị âm | Đưa về 0 |
| Outlier | **Bộ lọc Hampel** (window = 5, k = 3.5, không center) |
| `weather_code` | Gom nhóm: `0` (mã 0–3), `1` (mã 51–55), `2` (mã 61–65) |
| Dữ liệu lệch phải | `np.log1p` |
| Đặc trưng thời gian | `hour`, `month` (kèm sin/cos), `year` |
| Đặc trưng thống kê | Trung bình mỗi chất theo cặp **giờ–tháng** (tính trên train) |
| Đặc trưng chuỗi | `lag` và `diff` tại 1, 2, 3 giờ trước |
| Loại bỏ | `relative_humidity_2m`, `cloud_cover`, `rain`, `surface_pressure` |
| Tạo nhãn | Shift 1, 2, 3 dòng → 15 cột `*_target_{1,2,3}h` (tạo trước bước log1p) |

### 4.4. Mô hình
Tối ưu siêu tham số bằng **Optuna** (30 trials, tối ưu RMSE trung bình của 15 target) với **TimeSeriesSplit** (3 folds, test size = 720).

1. `MultiOutputRegressor` + **Decision Tree Regressor**
2. `MultiOutputRegressor` + **XGBoost Regressor**
3. `RegressorChain` + **XGBoost Regressor** (5 chain, mỗi chain cho một chất, dự đoán tuần tự 1h → 2h → 3h)

## 5. Kết quả

**Kết quả huấn luyện**

| Mô hình | Thời gian huấn luyện (s) | Kích thước (MB) | RMSE trung bình |
|---|---:|---:|---:|
| MultiOutput (XGB) | 53.16 | 55.78 | 42.53 |
| MultiOutput (DT) | 13.35 | 0.43 | 103.17 |
| Chain (XGB) | 45.16 | 37.07 | 69.40 |

**Đánh giá trên tập test (µg/m³)**

| Mô hình | RMSE | MAE | R² |
|---|---:|---:|---:|
| MultiOutput (XGB) | 68.43 | 42.48 | 0.8325 |
| MultiOutput (DT) | 86.46 | 49.41 | 0.7576 |
| Chain (XGB) | 68.07 | 40.97 | 0.8257 |

**Kết luận:** hai mô hình dùng XGBoost cho độ chính xác tương đương nhau và vượt trội Decision Tree. **ChainRegressor (XGBoost)** được chọn là phương án tối ưu khi cân nhắc đồng thời độ chính xác, thời gian huấn luyện và kích thước mô hình.

## 6. Hạn chế & hướng phát triển

**Hạn chế**
- Mô hình dự đoán kém tại các điểm đỉnh (peak) của nồng độ ô nhiễm.
- Sai số tăng dần theo khung giờ dự đoán (1h → 3h).
- **Data distribution shift:** nồng độ năm 2025 thấp hơn rõ rệt so với tập train (có thể do tuyến Metro số 1 đi vào vận hành, xe điện phổ biến…), khiến mô hình thường dự đoán cao hơn thực tế.

**Hướng phát triển**
- Thêm độ bất định (uncertainty) vào kết quả dự đoán.
- Thay đổi hàm mất mát / cách xử lý dữ liệu để học tốt hơn các điểm peak; đặt trọng số theo mốc thời gian dự đoán.
- Bổ sung đặc trưng mới như lưu lượng phương tiện giao thông theo giờ.
- Mở rộng ra các quận/huyện khác, toàn TP.HCM và cả nước; xây dựng ứng dụng di động theo dõi và dự báo chất lượng không khí.

## 7. Cài đặt & chạy

**Yêu cầu:** Python 3.9+

```bash
pip install pandas numpy scipy scikit-learn xgboost optuna joblib \
            matplotlib seaborn openmeteo-requests requests-cache retry-requests
```

**Thứ tự chạy:**

1. `crawl_data.ipynb` – cần API key của OpenWeatherMap (gán vào biến `api_key`; **không commit key lên repo**). Có thể bỏ qua nếu đã có `Data/FinalData.csv`.
2. `EDA.ipynb` – (tuỳ chọn) xem phân tích dữ liệu.
3. `main.ipynb` – tiền xử lý, tối ưu siêu tham số, huấn luyện và đánh giá. Mô hình được lưu vào `Model/`.

> Lưu ý: bước tối ưu siêu tham số bằng Optuna khá lâu (MultiOutput XGB ≈ 1 giờ 45 phút, Chain XGB ≈ 40 phút trong thử nghiệm của nhóm).

## 8. Tài liệu tham khảo

- Báo Lao Động, "Hà Nội thuộc top 5 thành phố ô nhiễm nhất thế giới, bụi mịn phủ trắng bầu trời", 01/12/2025.
- Báo Nhân Dân, "Thành phố Hồ Chí Minh trong tốp 4 thành phố ô nhiễm không khí nhất thế giới", 14/01/2025.
- NOAA, [WMO 4677 Weather Codes](https://www.nodc.noaa.gov/archive/arc0021/0002199/1.1/data/0-data/HTML/WMO-CODE/WMO4677.HTM).
- GeeksforGeeks, [Cubic Spline Interpolation](https://www.geeksforgeeks.org/machinelearning/cubic-spline-interpolation/).
- Báo Tuổi Trẻ, "Nhìn lại 1 năm vận hành metro số 1", 22/12/2025.
- VnExpress, "VinFast VF 3 dẫn đầu cuộc đua bán chạy nhất năm 2025", 15/12/2025.