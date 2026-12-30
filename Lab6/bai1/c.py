import numpy as np
from sklearn.cluster import KMeans

# Dữ liệu điểm
X = np.array([
    [4, 21], [5, 19], [10, 24], [4, 17], [3, 16],
    [11, 25], [14, 24], [6, 22], [10, 21], [12, 21]
])

# Khởi tạo mô hình KMeans với K = 2
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X)

# In center points của từng cụm
print("Centers found by scikit-learn:")
print(kmeans.cluster_centers_)
