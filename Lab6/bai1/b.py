import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Tập dữ liệu điểm 2D
X = np.array([
    [4, 21], [5, 19], [10, 24], [4, 17], [3, 16],
    [11, 25], [14, 24], [6, 22], [10, 21], [12, 21]
])

# Phương pháp Elbow: tính inertia với K từ 1 đến 10
inertias = []
K_range = range(1, len(X) + 1)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X)
    inertias.append(kmeans.inertia_)
    print(f"K = {k}: inertia = {kmeans.inertia_:.2f}")

# Vẽ đồ thị Elbow
plt.figure(figsize=(7, 5))
plt.plot(K_range, inertias, marker='o')
plt.title("Elbow method")
plt.xlabel("Số cụm (K)")
plt.ylabel("Inertia")
plt.xticks(K_range)
plt.grid(True)
plt.show()

# Từ K = 2 trở đi inertia giảm chậm lại nên chọn K = 2
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
labels = kmeans.fit_predict(X)

# Vẽ biểu đồ phân cụm
plt.figure(figsize=(7, 5))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis')
plt.title("KMeans clustering with K = 2")
plt.xlabel("X")
plt.ylabel("Y")
plt.show()
