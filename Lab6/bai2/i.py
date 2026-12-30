import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

# === i. Mô phỏng K-Means rồi so sánh với scikit-learn ===
# Dữ liệu và tiền xử lý giống câu f
df = pd.read_csv('housing.csv')
X = df[['latitude', 'longitude']]
X_train, X_test = train_test_split(X, test_size=0.3, random_state=0)
data = normalize(X_train)
k = 5


def mo_phong(data, centers):
    vong = 0
    while True:
        vong += 1
        # Bước 2: Gán mỗi điểm vào tâm gần nhất (khoảng cách Euclidean)
        khoang_cach = np.linalg.norm(data[:, None, :] - centers[None, :, :], axis=2)
        labels = khoang_cach.argmin(axis=1)

        # Bước 3: Tính lại tâm bằng trung bình các điểm trong cụm
        tam_moi = np.array([data[labels == c].mean(axis=0) for c in range(k)])

        # Bước 4: Dừng khi tâm không đổi nữa
        if np.allclose(tam_moi, centers, rtol=0, atol=1e-12):
            inertia = (khoang_cach.min(axis=1) ** 2).sum()
            return centers, labels, inertia, vong
        centers = tam_moi


# Bước 1: Chọn ngẫu nhiên 5 điểm làm tâm ban đầu
# Kết quả phụ thuộc tâm ban đầu nên chạy 10 lần, giữ lần có inertia nhỏ nhất (giống n_init=10)
rng = np.random.default_rng(42)
tot_nhat = None
for lan in range(1, 11):
    tam_ban_dau = data[rng.choice(len(data), size=k, replace=False)]
    ket_qua = mo_phong(data, tam_ban_dau)
    print(f"Lần {lan:2d}: {ket_qua[3]:3d} vòng lặp, inertia = {ket_qua[2]:.5f}")
    if tot_nhat is None or ket_qua[2] < tot_nhat[2]:
        tot_nhat = ket_qua
centers, labels, inertia, _ = tot_nhat

# Kết quả của scikit-learn ở câu f
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
kmeans.fit(data)

# Số thứ tự cụm của hai bên khác nhau nên sắp xếp lại theo latitude rồi mới so sánh
tt_mp = centers[:, 0].argsort()
tt_sk = kmeans.cluster_centers_[:, 0].argsort()
print("\nTâm do mô phỏng tính:")
print(centers[tt_mp])
print("\nTâm do scikit-learn tính:")
print(kmeans.cluster_centers_[tt_sk])

labels_mp = tt_mp.argsort()[labels]
labels_sk = tt_sk.argsort()[kmeans.labels_]
print(f"\nInertia: mô phỏng = {inertia:.5f}, scikit-learn = {kmeans.inertia_:.5f}")
print(f"Chênh lệch tâm lớn nhất: {np.abs(centers[tt_mp] - kmeans.cluster_centers_[tt_sk]).max():.5f}")
print(f"Số điểm được gán cùng cụm: {(labels_mp == labels_sk).sum()}/{len(data)}")

# Vẽ hai kết quả cạnh nhau
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(X_train['longitude'], X_train['latitude'], c=labels_mp, cmap='viridis', s=10)
axes[0].set_title('Mô phỏng')
axes[1].scatter(X_train['longitude'], X_train['latitude'], c=labels_sk, cmap='viridis', s=10)
axes[1].set_title('scikit-learn')
for ax in axes:
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
plt.show()
