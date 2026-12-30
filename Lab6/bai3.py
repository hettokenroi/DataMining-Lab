import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Đọc dữ liệu
df = pd.read_csv("Mall_Customers.csv")

# Hiển thị thông tin dữ liệu
print("Dữ liệu ban đầu:")
print(df.head())

# Lấy 3 cột cần thiết
data = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

# Trực quan hóa để quan sát phân bố cụm
plt.figure(figsize=(8,6))
plt.scatter(
    data['Age'],
    data['Annual Income (k$)'],
    c=data['Spending Score (1-100)'],
    cmap='viridis',
    s=50
)
plt.xlabel('Age')
plt.ylabel('Annual Income (k$)')
plt.title('Age vs Income colored by Spending Score')
plt.colorbar(label='Spending Score')
plt.grid(True)
plt.show()

# Chia dữ liệu 80% train, 20% test
X_train, X_test = train_test_split(data, test_size=0.2, random_state=42)

print(f"\nSố record (tổng): {len(data)}")
print(f"Train set: {len(X_train)}")
print(f"Test set : {len(X_test)}")


from sklearn.preprocessing import StandardScaler

#b.
# Kiểm tra dữ liệu thiếu
print("\nKiểm tra dữ liệu thiếu trong tập train:")
print(X_train.isnull().sum())

print("\nKiểm tra dữ liệu thiếu trong tập test:")
print(X_test.isnull().sum())

# Nếu có NaN, xử lý – ở đây ta giữ nguyên vì Mall_Customers không có NaN.
# Nếu có: X_train = X_train.dropna(), X_test = X_test.dropna()

# Ghi nhận số record trước chuẩn hóa
print(f"\nSố record trước xử lý (Train): {X_train.shape[0]}")
print(f"Số record trước xử lý (Test) : {X_test.shape[0]}")

# Chuẩn hóa dữ liệu
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Chuyển lại về DataFrame để dễ xem (không bắt buộc)
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X_test.columns)

print("\nTiền xử lý hoàn tất. Dữ liệu đã được chuẩn hóa (StandardScaler).")
print(f"Số record sau xử lý (Train): {X_train_scaled_df.shape[0]}")
print(f"Số record sau xử lý (Test) : {X_test_scaled_df.shape[0]}")
print("\n5 dòng đầu sau chuẩn hóa (train):")
print(X_train_scaled_df.head())

#C
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Elbow method: tính inertia với K từ 1 đến 10
inertias = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_train_scaled)
    inertias.append(kmeans.inertia_)

# Vẽ đồ thị Elbow
plt.figure(figsize=(8,5))
plt.plot(K_range, inertias, marker='o', linestyle='--')
plt.title("Elbow Method for Optimal K")
plt.xlabel("Số cụm (K)")
plt.ylabel("Inertia")
plt.grid(True)
plt.xticks(K_range)
plt.show()


#d
# Áp dụng KMeans với số cụm tối ưu (ví dụ: 5)
k = 5
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(X_train_scaled)

# Dự đoán nhãn cụm cho tập train
cluster_labels = kmeans.labels_

# Gắn nhãn cụm vào dữ liệu train (dạng DataFrame để trực quan)
X_train_clustered = pd.DataFrame(X_train_scaled, columns=X_train.columns)
X_train_clustered['Cluster'] = cluster_labels

# Trực quan hóa 2 chiều (Annual Income vs Spending Score)
plt.figure(figsize=(8,6))
plt.scatter(
    X_train_scaled[:, 1],  # Annual Income (scaled)
    X_train_scaled[:, 2],  # Spending Score (scaled)
    c=cluster_labels,
    cmap='rainbow',
    s=50
)
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.title(f"KMeans Clustering (k={k}) trên tập Train")
plt.grid(True)
plt.show()


#e
# Dự đoán nhãn cụm cho tập Test
test_labels = kmeans.predict(X_test_scaled)

# Tạo DataFrame để dễ trực quan
X_test_clustered = pd.DataFrame(X_test_scaled, columns=X_test.columns)
X_test_clustered['Cluster'] = test_labels

# Trực quan hóa kết quả gom cụm test
plt.figure(figsize=(8,6))
plt.scatter(
    X_test_scaled[:, 1],   # Annual Income (scaled)
    X_test_scaled[:, 2],   # Spending Score (scaled)
    c=test_labels,
    cmap='Set2',
    s=50
)
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.title(f"Gom cụm tập Test bằng KMeans (k={k})")
plt.grid(True)
plt.show()

#f
# Lấy các tâm cụm đã học được
centers_scaled = kmeans.cluster_centers_

# Đưa các center về scale ban đầu
centers_original = scaler.inverse_transform(centers_scaled)

# Chuyển sang DataFrame để hiển thị đẹp
centers_df = pd.DataFrame(
    centers_original,
    columns=['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
)

print("\nTâm các cụm (cluster centers) sau khi inverse transform:")
print(centers_df.round(2))


#g
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold

# Lỗi của K-Means: trung bình bình phương khoảng cách từ mỗi điểm tới tâm gần nhất (càng nhỏ càng tốt)
def tinh_loi(model, du_lieu):
    return -model.score(du_lieu) / len(du_lieu)

# Hold-out: dùng tập train/test 80-20 đã chia ở trên
print("\nHold-out (80% train, 20% test):")
print(f"Train: lỗi = {tinh_loi(kmeans, X_train_scaled):.3f}, silhouette = {silhouette_score(X_train_scaled, kmeans.labels_):.3f}")
print(f"Test : lỗi = {tinh_loi(kmeans, X_test_scaled):.3f}, silhouette = {silhouette_score(X_test_scaled, test_labels):.3f}")

# Cross-validation (K-Fold)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_errors = []
cv_scores = []

print("\nCross-validation (5 fold):")
for fold, (train_idx, val_idx) in enumerate(kf.split(data), start=1):
    # Chuẩn hóa riêng trong từng fold để tập kiểm tra không ảnh hưởng tới tập huấn luyện
    fold_scaler = StandardScaler()
    X_fold_train = fold_scaler.fit_transform(data.iloc[train_idx])
    X_fold_val = fold_scaler.transform(data.iloc[val_idx])

    model = KMeans(n_clusters=k, random_state=42)
    model.fit(X_fold_train)

    cv_errors.append(tinh_loi(model, X_fold_val))
    cv_scores.append(silhouette_score(X_fold_val, model.predict(X_fold_val)))
    print(f"Fold {fold}: lỗi = {cv_errors[-1]:.3f}, silhouette = {cv_scores[-1]:.3f}")

print(f"Trung bình: lỗi = {np.mean(cv_errors):.3f}, silhouette = {np.mean(cv_scores):.3f}")
