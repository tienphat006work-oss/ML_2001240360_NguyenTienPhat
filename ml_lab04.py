# -*- coding: utf-8 -*-
"""ML_Lab04.py

Tuần 4: Phân cụm (Clustering - Hierarchical & K-Means)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Thiết lập random seed cố định
np.random.seed(42)

# ==========================================================
# BÀI 1: Phân cụm phân cấp với dữ liệu khách hàng
# ==========================================================
print("=== BÀI 1: PHÂN CỤM KHÁCH HÀNG (HIERARCHICAL) ===")

# 1. Tạo dữ liệu mẫu khách hàng: Tuổi, Thu nhập hàng năm ($k), Điểm tín dụng (1-100)
customers_data = pd.DataFrame({
    'Age': np.random.randint(18, 70, size=50),
    'Annual_Income': np.random.randint(15, 137, size=50),
    'Spending_Score': np.random.randint(1, 100, size=50)
})

# 2. Thực hiện phân cụm phân cấp (sử dụng ward linkage)
Z1 = linkage(customers_data, method='ward')

# 3. Vẽ Dendrogram
plt.figure(figsize=(10, 5))
dendrogram(Z1)
plt.title("Dendrogram - Phân cụm khách hàng (Bài 1)")
plt.xlabel("Mẫu khách hàng")
plt.ylabel("Khoảng cách")
plt.show()

# 4. Chọn số cụm (ví dụ chọn 3 cụm dựa trên dendrogram)
customers_data['Cluster'] = fcluster(Z1, 3, criterion='maxclust')
print("5 dòng dữ liệu khách hàng đầu tiên sau khi phân cụm:")
print(customers_data.head())

# Trực quan hóa kết quả phân cụm lên không gian 2D (Thu nhập vs Điểm chi tiêu)
plt.figure(figsize=(8, 5))
plt.scatter(customers_data['Annual_Income'], customers_data['Spending_Score'], c=customers_data['Cluster'], cmap='rainbow', s=50)
plt.title("Kết quả phân cụm khách hàng")
plt.xlabel("Annual Income ($k)")
plt.ylabel("Spending Score")
plt.colorbar(label='Cụm')
plt.show()


# ==========================================================
# BÀI 2: Phân cụm phân cấp sinh viên dựa trên điểm số
# ==========================================================
print("\n=== BÀI 2: PHÂN CỤM SINH VIÊN THEO ĐIỂM SỐ ===")

# 1. Tạo dữ liệu điểm số của 20 sinh viên cho 4 môn Toán, Vật lý, Hóa học, Sinh học
np.random.seed(42)
students_scores = pd.DataFrame({
    'Math': np.random.uniform(3.0, 10.0, size=20).round(1),
    'Physics': np.random.uniform(3.0, 10.0, size=20).round(1),
    'Chemistry': np.random.uniform(3.0, 10.0, size=20).round(1),
    'Biology': np.random.uniform(3.0, 10.0, size=20).round(1)
}, index=[f'SV_{i+1}' for i in range(20)])

# 2. Thực hiện phân cụm phân cấp (sử dụng average linkage để đo độ tương đồng điểm số)
Z2 = linkage(students_scores, method='average')

# Vẽ dendrogram để xác định số lượng nhóm sinh viên
plt.figure(figsize=(10, 5))
dendrogram(Z2, labels=students_scores.index, leaf_rotation=90)
plt.title("Dendrogram - Phân nhóm sinh viên dựa trên điểm số (Bài 2)")
plt.xlabel("Sinh viên")
plt.ylabel("Khoảng cách")
plt.tight_layout()
plt.show()

# 3. Gán sinh viên vào các nhóm (chọn 4 nhóm tương ứng với các năng lực học tập khác nhau)
students_scores['Group'] = fcluster(Z2, 4, criterion='maxclust')
print("Bảng điểm sinh viên và nhóm tương ứng:")
print(students_scores)


# ==========================================================
# BÀI 3: Phân cụm phân cấp các thành phố theo chỉ số kinh tế - xã hội
# ==========================================================
print("\n=== BÀI 3: PHÂN CỤM THÀNH PHỐ ===")

# 1. Tạo dữ liệu 10 thành phố: GDP_per_capita ($), Life_expectancy (years), Unemployment_rate (%), Education_index (0-1)
cities = ['TP.HCM', 'Hà Nội', 'Đà Nẵng', 'Hải Phòng', 'Cần Thơ', 'Nha Trang', 'Huế', 'Vũng Tàu', 'Biên Hòa', 'Buôn Ma Thuột']
city_data = pd.DataFrame({
    'GDP_per_capita': [9000, 8500, 7000, 6800, 5500, 6000, 4800, 11000, 8000, 4200],
    'Life_expectancy': [76.5, 76.2, 75.8, 75.5, 74.8, 75.0, 74.2, 77.0, 75.9, 73.5],
    'Unemployment_rate': [2.5, 2.7, 3.2, 3.0, 3.5, 3.1, 4.0, 2.1, 2.8, 4.5],
    'Education_index': [0.85, 0.84, 0.80, 0.79, 0.74, 0.76, 0.73, 0.81, 0.78, 0.68]
}, index=cities)

# Chuẩn hóa dữ liệu vì các thuộc tính có đơn vị đo và tầm giá trị rất khác biệt
scaler = StandardScaler()
city_data_scaled = pd.DataFrame(scaler.fit_transform(city_data), index=cities, columns=city_data.columns)

# 2. Vẽ Dendrogram
Z3 = linkage(city_data_scaled, method='ward')
plt.figure(figsize=(10, 5))
dendrogram(Z3, labels=city_data.index)
plt.title("Dendrogram - Phân nhóm thành phố (Bài 3)")
plt.xlabel("Thành phố")
plt.ylabel("Khoảng cách")
plt.show()

# 3. Phân cụm và hiển thị các thành phố cùng cụm (Chọn 3 cụm)
city_data['Cluster'] = fcluster(Z3, 3, criterion='maxclust')
print("Danh sách các thành phố theo từng cụm:")
for cluster_id in range(1, 4):
    group = city_data[city_data['Cluster'] == cluster_id].index.tolist()
    print(f"Cụm {cluster_id}: {group}")


# ==========================================================
# BÀI 4: Phân cụm khách hàng dựa trên độ tuổi và chi tiêu (K-Means)
# ==========================================================
print("\n=== BÀI 4: K-MEANS - KHÁCH HÀNG THEO TUỔI VÀ CHI TIÊU ===")

# 1. Tạo dữ liệu mẫu
np.random.seed(42)
X_customers = np.random.randint(18, 70, size=(100, 2))  # Cột 0: Tuổi, Cột 1: Mức chi tiêu ($)
X_customers = pd.DataFrame(X_customers, columns=['Age', 'Spending'])

# 2. Sử dụng phương pháp Elbow để tìm số cụm K tối ưu
sse_cust = []
k_range = range(1, 11)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_customers)
    sse_cust.append(km.inertia_)

# Vẽ đồ thị Elbow
plt.figure(figsize=(8, 4))
plt.plot(k_range, sse_cust, marker='o', color='purple')
plt.xlabel("Số cụm K")
plt.ylabel("SSE (Inertia)")
plt.title("Phương pháp Elbow để chọn K (Bài 4)")
plt.show()

# 3. Thực hiện K-Means với K=4 (Điểm khuỷu tay rõ rệt)
kmeans_cust = KMeans(n_clusters=4, random_state=42, n_init=10)
X_customers['Cluster'] = kmeans_cust.fit_predict(X_customers)

# Trực quan hóa kết quả phân cụm
plt.figure(figsize=(8, 5))
plt.scatter(X_customers['Age'], X_customers['Spending'], c=X_customers['Cluster'], cmap='plasma', s=50, alpha=0.8)
centers_cust = kmeans_cust.cluster_centers_
plt.scatter(centers_cust[:, 0], centers_cust[:, 1], c='red', s=200, marker='X', label='Tâm cụm')
plt.title("Kết quả phân cụm khách hàng bằng K-Means (K=4)")
plt.xlabel("Độ tuổi (Age)")
plt.ylabel("Chi tiêu (Spending)")
plt.legend()
plt.show()


# ==========================================================
# BÀI 5: Phân cụm sản phẩm dựa trên phản hồi của khách hàng (K-Means)
# ==========================================================
print("\n=== BÀI 5: K-MEANS - PHÂN CỤM SẢN PHẨM ===")

# 1. Tạo dữ liệu mẫu 4 thuộc tính phản hồi: Chất lượng (Quality), Giá cả (Price), Mẫu mã (Design), Độ bền (Durability)
# Đánh giá theo thang điểm 1-5
products = pd.DataFrame({
    'Quality':    [4.8, 4.5, 2.1, 2.5, 3.0, 4.6, 1.8, 3.5, 4.7, 2.0],
    'Price':      [4.5, 4.8, 1.5, 2.0, 3.2, 1.2, 4.5, 3.0, 1.5, 4.8],
    'Design':     [4.6, 4.3, 2.5, 2.8, 3.1, 4.0, 2.0, 3.4, 4.5, 1.9],
    'Durability': [4.9, 4.4, 2.0, 2.2, 3.0, 4.5, 1.5, 3.2, 4.6, 1.7]
}, index=[f'Sản phẩm {i+1}' for i in range(10)])

# 2. Áp dụng K-Means (Chọn K=3 cụm)
km_prod = KMeans(n_clusters=3, random_state=42, n_init=10)
products['Cluster'] = km_prod.fit_predict(products)

print("Dữ liệu đánh giá sản phẩm và kết quả phân cụm:")
print(products)

# Đưa ra phân tích và đề xuất cải tiến cho từng cụm
print("\n=== NHẬN XÉT VÀ ĐỀ XUẤT CẢI TIẾN CHO TỪNG CỤM SẢN PHẨM ===")
for cluster_id in range(3):
    sub_df = products[products['Cluster'] == cluster_id]
    avg_qual = sub_df['Quality'].mean()
    avg_price = sub_df['Price'].mean()
    avg_dur = sub_df['Durability'].mean()

    print(f"\n-- Nhóm cụm {cluster_id} bao gồm: {sub_df.index.tolist()}")
    print(f"   Điểm trung bình -> Chất lượng: {avg_qual:.2f}, Giá cả: {avg_price:.2f}, Độ bền: {avg_dur:.2f}")

    if avg_qual >= 4.0 and avg_price >= 4.0:
        print("   * Nhận xét: Nhóm sản phẩm cao cấp, chất lượng và độ bền cực tốt nhưng giá cao.")
        print("   * Đề xuất: Tập trung quảng bá định vị thương hiệu, duy trì chất lượng ổn định và cung cấp dịch vụ chăm sóc khách hàng VIP.")
    elif avg_price > avg_qual:
        print("   * Nhận xét: Nhóm sản phẩm giá khá cao hoặc trung bình nhưng chất lượng và độ bền kém (Giá cao, chất lượng kém).")
        print("   * Đề xuất: Cần tối ưu lại quy trình sản xuất, nâng cấp vật liệu để cải thiện độ bền và chất lượng sản phẩm, hoặc phải điều chỉnh giảm giá bán tương xứng.")
    else:
        print("   * Nhận xét: Nhóm sản phẩm giá rẻ/bình dân nhưng chất lượng và thiết kế ở mức tương đối tốt (Giá trị kinh tế cao).")
        print("   * Đề xuất: Tiếp tục đẩy mạnh số lượng bán ra (mass market), tối ưu chuỗi cung ứng để giữ mức giá cạnh tranh này.")
