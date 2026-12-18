# -*- coding: utf-8 -*-
"""ML_Lab01.py

Tuần 1: Regression & Logistic Regression
"""

# ==========================================================
# VÍ DỤ 1: Logistic Regression trên dữ liệu hoa Iris
# ==========================================================
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, mean_squared_error, r2_score
import pandas as pd

# Tải dữ liệu hoa Iris trong thư viện sklearn
iris = load_iris()
X = iris['data']  # Các đặc trưng (features)
y = iris['target']  # Các nhãn (target)

# Chọn ra hai loại hoa (0 và 1) để thực hiện phân loại nhị phân
X = X[y != 2]  # Loại bỏ lớp 2
y = y[y != 2]  # Chỉ giữ lại lớp 0 và 1

# Chia dữ liệu (80% huấn luyện và 20% kiểm tra)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Tạo mô hình Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# Dự đoán trên tập kiểm tra
y_pred = model.predict(X_test)

# Đánh giá mô hình
accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)
class_report = classification_report(y_test, y_pred)

print("=== VÍ DỤ 1: LOGISTIC REGRESSION (IRIS) ===")
print(f"Độ chính xác (Accuracy): {accuracy}")
print("Ma trận nhầm lẫn (Confusion Matrix):")
print(conf_matrix)
print("Báo cáo phân loại (Classification Report):")
print(class_report)


# ==========================================================
# VÍ DỤ 2: Linear Regression trên dữ liệu giả lập
# ==========================================================
print("\n=== VÍ DỤ 2: LINEAR REGRESSION ===")
np.random.seed(0)
X_ex = 2 * np.random.rand(100, 1)
y_ex = 4 + 3 * X_ex + np.random.randn(100, 1)
X_train_ex, X_test_ex, y_train_ex, y_test_ex = train_test_split(X_ex, y_ex, test_size=0.2, random_state=42)

model_ex = LinearRegression()
model_ex.fit(X_train_ex, y_train_ex)
y_pred_ex = model_ex.predict(X_test_ex)
mse_ex = mean_squared_error(y_test_ex, y_pred_ex)

print(f"Hệ số chặn (Intercept): {model_ex.intercept_}")
print(f"Hệ số hồi quy (Coefficients): {model_ex.coef_}")
print("Mean Squared Error:", mse_ex)


# ==========================================================
# BÀI 1: Hồi quy tuyến tính đơn giản dự đoán giá nhà
# ==========================================================
print("\n=== BÀI 1: DỰ ĐOÁN GIÁ NHÀ THEO DIỆN TÍCH ===")
dien_tich = np.array([40, 50, 60, 70, 80, 90, 100, 110])
gia_ban = np.array([1200, 1500, 1800, 2100, 2400, 2700, 3000, 3300])

X_b1 = dien_tich.reshape(-1, 1)
y_b1 = gia_ban

model_b1 = LinearRegression()
model_b1.fit(X_b1, y_b1)

gia_du_doan = model_b1.predict([[85]])
print("Giá dự đoán nhà 85m2:", gia_du_doan[0], "triệu VND")
print("Hệ số chặn:", model_b1.intercept_)
print("Hệ số hồi quy:", model_b1.coef_[0])

plt.figure(figsize=(8, 5))
plt.scatter(X_b1, y_b1, color="blue", label="Dữ liệu thực tế")
plt.plot(X_b1, model_b1.predict(X_b1), color="red", label="Đường hồi quy")
plt.xlabel("Diện tích (m2)")
plt.ylabel("Giá bán (triệu VND)")
plt.title("Hồi quy tuyến tính dự đoán giá nhà")
plt.legend()
plt.show()


# ==========================================================
# BÀI 2: Hồi quy tuyến tính với 100 dữ liệu có nhiễu
# ==========================================================
print("\n=== BÀI 2: HỒI QUY VỚI 100 DỮ LIỆU CÓ NHIỄU ===")
np.random.seed(42)

X_b2 = np.random.uniform(30, 200, 100).reshape(-1, 1)
noise = np.random.normal(0, 300, 100)
y_b2 = 30 * X_b2.flatten() + noise

X_train_b2, X_test_b2, y_train_b2, y_test_b2 = train_test_split(
    X_b2, y_b2, test_size=0.2, random_state=42
)

model_b2 = LinearRegression()
model_b2.fit(X_train_b2, y_train_b2)

y_pred_b2 = model_b2.predict(X_test_b2)
print("MSE:", mean_squared_error(y_test_b2, y_pred_b2))
print("R2:", r2_score(y_test_b2, y_pred_b2))

plt.figure(figsize=(8, 5))
plt.scatter(X_b2, y_b2, color="blue", label="Dữ liệu có nhiễu")
X_line = np.linspace(30, 200, 100).reshape(-1, 1)
plt.plot(X_line, model_b2.predict(X_line), color="red", label="Hồi quy")
plt.xlabel("Diện tích (m2)")
plt.ylabel("Giá bán (triệu VND)")
plt.title("Hồi quy với 100 dữ liệu có nhiễu")
plt.legend()
plt.show()


# ==========================================================
# BÀI 3: Hồi quy tuyến tính đa biến dự đoán giá nhà
# ==========================================================
print("\n=== BÀI 3: HỒI QUY ĐA BIẾN DỰ ĐOÁN GIÁ NHÀ ===")
np.random.seed(42)

n = 200
data = pd.DataFrame({
    "DienTich": np.random.randint(40, 200, n),
    "PhongNgu": np.random.randint(1, 6, n),
    "SoTang": np.random.randint(1, 5, n),
    "TuoiNha": np.random.randint(0, 30, n)
})

data["GiaBan"] = (
    data["DienTich"] * 30 +
    data["PhongNgu"] * 100 +
    data["SoTang"] * 150 -
    data["TuoiNha"] * 20 +
    np.random.normal(0, 200, n)
)

X_b3 = data[["DienTich", "PhongNgu", "SoTang", "TuoiNha"]]
y_b3 = data["GiaBan"]

X_train_b3, X_test_b3, y_train_b3, y_test_b3 = train_test_split(
    X_b3, y_b3, test_size=0.2, random_state=42
)

model_b3 = LinearRegression()
model_b3.fit(X_train_b3, y_train_b3)

y_pred_b3 = model_b3.predict(X_test_b3)
print("MSE:", mean_squared_error(y_test_b3, y_pred_b3))
print("R2:", r2_score(y_test_b3, y_pred_b3))

nha_moi = pd.DataFrame({
    "DienTich": [100],
    "PhongNgu": [3],
    "SoTang": [2],
    "TuoiNha": [5]
})

print("Giá nhà dự đoán:", model_b3.predict(nha_moi)[0], "triệu VND")
print(data.head())
