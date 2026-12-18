# -*- coding: utf-8 -*-
"""ML_Lab05.py

Tuần 5: Giảm chiều dữ liệu (PCA & LDA) - Bài tập ở lớp & Bài tập về nhà
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mode
from sklearn.datasets import load_wine, load_iris, load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ==========================================================
# BÀI 1: Sử dụng PCA để xác định số lượng thành phần chính cần thiết trên tập Wine
# ==========================================================
print("=== BÀI 1: PCA TRÊN TẬP WINE ===")

# 1. Tải tập dữ liệu Wine
wine = load_wine()
X = wine.data
y = wine.target
feature_names = wine.feature_names

# 2. Chuẩn hóa dữ liệu (Standardization)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Thực hiện PCA với tất cả thành phần để phân tích
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# Tính toán tỷ lệ phương sai giải thích
explained_variance_ratio = pca.explained_variance_ratio_
cumulative_variance_ratio = np.cumsum(explained_variance_ratio)

print("Tỉ lệ phương sai giải thích từng thành phần:")
for i, val in enumerate(explained_variance_ratio):
    print(f"  PC{i+1}: {val:.4f}")

print("\nTích lũy phương sai qua từng thành phần:")
for i, val in enumerate(cumulative_variance_ratio):
    print(f"  PC1-PC{i+1}: {val:.4f}")

# Xác định số lượng thành phần tối thiểu để đạt >= 95% phương sai
n_components_95 = np.argmax(cumulative_variance_ratio >= 0.95) + 1
print(f"\n=> Số lượng thành phần chính cần thiết để giữ ít nhất 95% phương sai là: {n_components_95}")

# 4. Vẽ Scree Plot và biểu đồ tích lũy phương sai
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.bar(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio, alpha=0.6, align='center', label='Individual explained variance', color='g')
plt.step(range(1, len(cumulative_variance_ratio) + 1), cumulative_variance_ratio, where='mid', label='Cumulative explained variance', color='red')
plt.axhline(y=0.95, color='blue', linestyle='--', label='95% Threshold')
plt.axvline(x=n_components_95, color='orange', linestyle='--', label=f'{n_components_95} Components')
plt.ylabel('Explained variance ratio')
plt.xlabel('Principal component index')
plt.title('Scree Plot & Cumulative Variance')
plt.legend(loc='best')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(range(1, len(cumulative_variance_ratio) + 1), cumulative_variance_ratio, marker='o', linestyle='-', color='b')
plt.axhline(y=0.95, color='r', linestyle='--')
plt.axvline(x=n_components_95, color='orange', linestyle='--')
plt.title('Cumulative Explained Variance')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance Ratio')
plt.grid(True)

plt.tight_layout()
plt.show()


# ==========================================================
# BÀI 2: Giảm chiều dữ liệu với PCA trên tập Iris
# ==========================================================
print("\n=== BÀI 2: PCA 2D VÀ 3D TRÊN TẬP IRIS ===")

iris = load_iris()
X_iris = iris.data
y_iris = iris.target
target_names = iris.target_names

X_iris_scaled = StandardScaler().fit_transform(X_iris)

# 1. Thực hiện PCA 2D và 3D
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_iris_scaled)

pca_3d = PCA(n_components=3)
X_pca_3d = pca_3d.fit_transform(X_iris_scaled)

var_2d = sum(pca_2d.explained_variance_ratio_)
var_3d = sum(pca_3d.explained_variance_ratio_)

print(f"Tổng tỉ lệ phương sai giữ lại với PCA 2D: {var_2d:.4f} ({pca_2d.explained_variance_ratio_})")
print(f"Tổng tỉ lệ phương sai giữ lại với PCA 3D: {var_3d:.4f} ({pca_3d.explained_variance_ratio_})")

# 2. Trực quan hóa dữ liệu trong không gian 2D và 3D
colors = ['navy', 'turquoise', 'darkorange']

plt.figure(figsize=(8, 6))
for color, i, target_name in zip(colors, [0, 1, 2], target_names):
    plt.scatter(X_pca_2d[y_iris == i, 0], X_pca_2d[y_iris == i, 1], color=color, alpha=.8, lw=2,
                label=target_name)
plt.legend(loc='best', shadow=False, scatterpoints=1)
plt.title('PCA of IRIS dataset (2D)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.grid(True)
plt.show()

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
for color, i, target_name in zip(colors, [0, 1, 2], target_names):
    ax.scatter(X_pca_3d[y_iris == i, 0], X_pca_3d[y_iris == i, 1], X_pca_3d[y_iris == i, 2], color=color, label=target_name, alpha=.8, s=50)

ax.set_title("PCA of IRIS dataset (3D)")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_zlabel("PC3")
ax.legend(loc='best')
plt.show()


# ==========================================================
# BÀI 3: Xác định số thành phần chính cần thiết với thuật toán LDA trên tập Wine
# ==========================================================
print("\n=== BÀI 3: LDA TRÊN TẬP WINE ===")

# Số lớp (classes) của Wine là 3, vì vậy số thành phần LDA tối đa là 3 - 1 = 2.
lda = LDA(n_components=2)
X_lda = lda.fit_transform(X_scaled, y)

lda_variance_ratio = lda.explained_variance_ratio_
print("Tỷ lệ phương sai giải thích bởi các thành phần LDA:")
for i, val in enumerate(lda_variance_ratio):
    print(f"  LD{i+1}: {val:.4f}")

print(f"\nTổng tỷ lệ phương sai giữ lại của LDA 2D: {sum(lda_variance_ratio):.4f}")

plt.figure(figsize=(8, 6))
for color, i, target_name in zip(colors, [0, 1, 2], wine.target_names):
    plt.scatter(X_lda[y == i, 0], X_lda[y == i, 1], alpha=.8, color=color,
                label=target_name, edgecolors='k')
plt.legend(loc='best', shadow=False, scatterpoints=1)
plt.title('LDA of Wine dataset (2D)')
plt.xlabel('LD1')
plt.ylabel('LD2')
plt.grid(True)
plt.show()


# ==========================================================
# IV. BÀI TẬP VỀ NHÀ
# Bài 1. Kết hợp PCA và K-means để phân cụm dữ liệu Digits
# ==========================================================
print("\n=== BTVN BÀI 1: KẾT HỢP PCA VÀ K-MEANS TRÊN TẬP DIGITS ===")

# 1. Tải tập dữ liệu Digits từ sklearn.datasets
digits = load_digits()
X_dig = digits.data
y_dig = digits.target

# Chuẩn hóa dữ liệu trước khi giảm chiều bằng PCA
X_dig_scaled = StandardScaler().fit_transform(X_dig)

# 2. Sử dụng PCA để giảm chiều dữ liệu xuống còn 2
pca_dig = PCA(n_components=2, random_state=42)
X_dig_pca = pca_dig.fit_transform(X_dig_scaled)
print(f"Tổng tỉ lệ phương sai giữ lại của PCA 2D trên Digits: {sum(pca_dig.explained_variance_ratio_):.4f}")

# 3. Sử dụng K-means để phân cụm dữ liệu sau khi giảm chiều (10 cụm tương ứng 10 chữ số 0-9)
kmeans_dig = KMeans(n_clusters=10, random_state=42, n_init=10)
clusters = kmeans_dig.fit_predict(X_dig_pca)

# Trực quan hóa các cụm sau khi giảm chiều
plt.figure(figsize=(10, 7))
scatter = plt.scatter(X_dig_pca[:, 0], X_dig_pca[:, 1], c=clusters, cmap='tab10', s=25, alpha=0.8)
centers = kmeans_dig.cluster_centers_
plt.scatter(centers[:, 0], centers[:, 1], c='black', s=200, marker='X', label='Tâm cụm')
plt.title("Phân cụm K-Means (K=10) trên dữ liệu Digits đã giảm chiều bằng PCA (2D)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar(scatter, label='Cụm K-Means')
plt.legend()
plt.grid(True)
plt.show()

# 4. So sánh kết quả phân cụm với nhãn thực tế và hiển thị độ chính xác
# Ánh xạ mỗi cụm về nhãn phổ biến nhất trong cụm đó để tính accuracy
labels_mapped = np.zeros_like(clusters)
for i in range(10):
    mask = (clusters == i)
    if np.any(mask):
        labels_mapped[mask] = mode(y_dig[mask], keepdims=True).mode[0]

acc_kmeans_pca = accuracy_score(y_dig, labels_mapped)
print(f"Độ chính xác phân cụm K-Means sau khi giảm chiều PCA (2D) so với nhãn thực tế: {acc_kmeans_pca * 100:.2f}%")


# ==========================================================
# Bài 2. Thuật toán LDA để cải thiện phân loại đa lớp với Logistic Regression
# ==========================================================
print("\n=== BTVN BÀI 2: LDA + LOGISTIC REGRESSION TRÊN TẬP DIGITS ===")

# 1. Tải tập dữ liệu Digits (đã tải ở trên: X_dig, y_dig)
X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
    X_dig, y_dig, test_size=0.3, random_state=42
)

# Chuẩn hóa dữ liệu
scaler_d = StandardScaler()
X_train_d_scaled = scaler_d.fit_transform(X_train_d)
X_test_d_scaled = scaler_d.transform(X_test_d)

# Mô hình Logistic Regression trên dữ liệu gốc (trước khi giảm chiều)
lr_orig = LogisticRegression(max_iter=1000, random_state=42)
lr_orig.fit(X_train_d_scaled, y_train_d)
y_pred_orig = lr_orig.predict(X_test_d_scaled)
acc_orig = accuracy_score(y_test_d, y_pred_orig)

# 2. Áp dụng LDA để giảm chiều dữ liệu xuống còn 9 thành phần
lda_dig = LDA(n_components=9)
X_train_d_lda = lda_dig.fit_transform(X_train_d_scaled, y_train_d)
X_test_d_lda = lda_dig.transform(X_test_d_scaled)

# 3. Huấn luyện Logistic Regression trên dữ liệu đã giảm chiều và kiểm tra độ chính xác
lr_lda = LogisticRegression(max_iter=1000, random_state=42)
lr_lda.fit(X_train_d_lda, y_train_d)
y_pred_lda = lr_lda.predict(X_test_d_lda)
acc_lda = accuracy_score(y_test_d, y_pred_lda)

# 4. So sánh độ chính xác trước và sau khi giảm chiều bằng LDA
print(f"Độ chính xác Logistic Regression trên dữ liệu gốc (64 chiều):       {acc_orig * 100:.2f}%")
print(f"Độ chính xác Logistic Regression sau khi giảm chiều LDA (9 chiều): {acc_lda * 100:.2f}%")
