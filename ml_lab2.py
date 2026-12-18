# -*- coding: utf-8 -*-
"""ML_Lab2.py

Tuần 2: Phân lớp KNN & SVM
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, fetch_california_housing, load_iris, load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import seaborn as sns

# ==========================================================
# BÀI 1: Thực nghiệm thuật toán KNN
# ==========================================================
print("=== BÀI 1: THỰC NGHIỆM THUẬT TOÁN KNN ===")

# 1. Khởi tạo dữ liệu mẫu giả định
X, y = make_classification(n_samples=300, n_features=5, n_informative=3, n_clusters_per_class=2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 2. Chuẩn hóa dữ liệu đầu vào
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Thực nghiệm với các giá trị K và khoảng cách khác nhau
k_values = [1, 3, 5, 7, 9, 11, 15]
metrics = ['euclidean', 'manhattan', 'minkowski']
results = {metric: [] for metric in metrics}

for metric in metrics:
    for k in k_values:
        # Sử dụng p=3 cho Minkowski
        p_val = 3 if metric == 'minkowski' else 2
        knn = KNeighborsClassifier(n_neighbors=k, metric=metric, p=p_val)
        knn.fit(X_train_scaled, y_train)
        y_pred = knn.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        results[metric].append(acc)
        print(f"Metric={metric:10s} | K={k:2d} | Accuracy={acc:.4f}")

# Vẽ biểu đồ so sánh
plt.figure(figsize=(10, 6))
for metric in metrics:
    plt.plot(k_values, results[metric], marker='o', label=f'Khoảng cách {metric.capitalize()}')

plt.title('So sánh độ chính xác KNN với các giá trị K và khoảng cách khác nhau')
plt.xlabel('Giá trị K')
plt.ylabel('Độ chính xác (Accuracy)')
plt.grid(True)
plt.legend()
plt.show()


# ==========================================================
# BÀI 2: Thuật toán KNN với tập dữ liệu giá nhà (California Housing)
# ==========================================================
print("\n=== BÀI 2: KNN REGRESSOR VỚI TẬP DỮ LIỆU GIÁ NHÀ ===")

# 1. Tải tập dữ liệu California Housing (thay thế Boston Housing đã bị loại bỏ khỏi sklearn mới)
housing = fetch_california_housing(as_frame=True)
X_house = housing.data
y_house = housing.target

# 2. Phân chia dữ liệu thành tập huấn luyện và kiểm tra
X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(X_house, y_house, test_size=0.2, random_state=42)

# 3. Chuẩn hóa dữ liệu
scaler_h = StandardScaler()
X_train_h_scaled = scaler_h.fit_transform(X_train_h)
X_test_h_scaled = scaler_h.transform(X_test_h)

# 4 & 5. Áp dụng KNN Regressor với các giá trị k khác nhau và đánh giá
k_list = [3, 5, 7, 9, 11]
for k in k_list:
    knn_reg = KNeighborsRegressor(n_neighbors=k)
    knn_reg.fit(X_train_h_scaled, y_train_h)
    y_pred_h = knn_reg.predict(X_test_h_scaled)

    mse = mean_squared_error(y_test_h, y_pred_h)
    r2 = r2_score(y_test_h, y_pred_h)
    print(f"KNN Regressor với k = {k}: MSE = {mse:.4f}, R² Score = {r2:.4f}")


# ==========================================================
# BÀI 3: Phân lớp hoa Iris bằng SVM với nhiều tỉ lệ chia dữ liệu
# ==========================================================
print("\n=== BÀI 3: SVM PHÂN LỚP HOA IRIS ===")

iris = load_iris()
X_iris, y_iris = iris.data, iris.target

split_ratios = [0.1, 0.2, 0.3, 0.4]

for test_size in split_ratios:
    X_tr, X_te, y_tr, y_te = train_test_split(X_iris, y_iris, test_size=test_size, random_state=42)

    scl = StandardScaler()
    X_tr_s = scl.fit_transform(X_tr)
    X_te_s = scl.transform(X_te)

    svm_clf = SVC(kernel='rbf', C=1.0)
    svm_clf.fit(X_tr_s, y_tr)
    y_pred_iris = svm_clf.predict(X_te_s)

    acc = accuracy_score(y_te, y_pred_iris)
    print(f"Tỉ lệ kiểm thử: {test_size * 100:.0f}% | Số mẫu Test: {len(y_te)} | Accuracy = {acc:.4f}")


# ==========================================================
# BÀI 4: Áp dụng SVR (SVM hồi quy) cho tập dữ liệu giá nhà
# ==========================================================
print("\n=== BÀI 4: SVR VỚI KERNEL LINEAR VÀ RBF ===")

kernels = ['linear', 'rbf']

for kernel in kernels:
    svr = SVR(kernel=kernel)
    # Huấn luyện mô hình (sử dụng 5000 mẫu để tăng tốc độ tính toán cho kernel RBF)
    svr.fit(X_train_h_scaled[:5000], y_train_h[:5000])
    y_pred_svr = svr.predict(X_test_h_scaled)

    mse_svr = mean_squared_error(y_test_h, y_pred_svr)
    r2_svr = r2_score(y_test_h, y_pred_svr)
    print(f"SVR Kernel '{kernel}': MSE = {mse_svr:.4f}, R² Score = {r2_svr:.4f}")


# ==========================================================
# BÀI 5 (BTVN 1): Thực nghiệm các kernel khác nhau của SVM (Phân loại)
# ==========================================================
print("\n=== BÀI 5 (BTVN 1): THỰC NGHIỆM CÁC KERNEL CỦA SVC ===")

kernels_to_test = ['linear', 'poly', 'rbf', 'sigmoid']

X_tr, X_te, y_tr, y_te = train_test_split(X_iris, y_iris, test_size=0.3, random_state=42)

scl = StandardScaler()
X_tr_s = scl.fit_transform(X_tr)
X_te_s = scl.transform(X_te)

for kernel in kernels_to_test:
    svc_model = SVC(kernel=kernel, C=1.0, random_state=42)
    svc_model.fit(X_tr_s, y_tr)
    y_pred_svc = svc_model.predict(X_te_s)

    acc = accuracy_score(y_te, y_pred_svc)
    print(f"SVC Kernel '{kernel}': Accuracy = {acc:.4f}")


# ==========================================================
# BÀI 6 (BTVN 2): Tìm siêu tham số tối ưu cho SVM bằng GridSearchCV
# ==========================================================
print("\n=== BÀI 6 (BTVN 2): GRIDSEARCHCV CHO SVM ===")

param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.01, 0.1, 1]
}

svc_rbf = SVC(kernel='rbf', random_state=42)
grid_search = GridSearchCV(estimator=svc_rbf, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_tr_s, y_tr)

print(f"Tham số tốt nhất tìm được: {grid_search.best_params_}")
print(f"Độ chính xác Cross-validation tốt nhất: {grid_search.best_score_:.4f}")

best_svc = grid_search.best_estimator_
y_grid_pred = best_svc.predict(X_te_s)
print(f"Độ chính xác thực tế trên tập kiểm thử: {accuracy_score(y_te, y_grid_pred):.4f}")


# ==========================================================
# BÀI 7 (BTVN 3): Phân loại chữ số viết tay (Digits) bằng KNN và SVM
# ==========================================================
print("\n=== BÀI 7 (BTVN 3): PHÂN LOẠI CHỮ SỐ DIGITS BẰNG KNN VÀ SVM ===")

digits = load_digits()
X_dig, y_dig = digits.data, digits.target

X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X_dig, y_dig, test_size=0.3, random_state=42)

scaler_d = StandardScaler()
X_train_d_scaled = scaler_d.fit_transform(X_train_d)
X_test_d_scaled = scaler_d.transform(X_test_d)

models = {
    'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
    'SVM (kernel=poly)': SVC(kernel='poly', degree=3, random_state=42),
    'SVM (kernel=rbf)': SVC(kernel='rbf', random_state=42)
}

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for idx, (name, clf) in enumerate(models.items()):
    clf.fit(X_train_d_scaled, y_train_d)
    y_pred_d = clf.predict(X_test_d_scaled)
    acc_d = accuracy_score(y_test_d, y_pred_d)

    print(f"{name} - Accuracy: {acc_d:.4f}")

    cm = confusion_matrix(y_test_d, y_pred_d)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=digits.target_names)
    disp.plot(ax=axes[idx], cmap='Blues', colorbar=False)
    axes[idx].set_title(f"{name}\nAcc: {acc_d:.4f}")

plt.tight_layout()
plt.show()
