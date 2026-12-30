import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

# === f. K-means trong scikit-learn ===
# 1. Đọc dữ liệu, chỉ lấy vị trí của căn nhà để gom cụm
df = pd.read_csv('housing.csv')
X = df[['latitude', 'longitude']]

# 2. Chia train-test 70% - 30%
X_train, X_test = train_test_split(X, test_size=0.3, random_state=0)
print(f"Train: {len(X_train)} dòng, Test: {len(X_test)} dòng")

# 3. Tiền xử lý: đưa mỗi dòng về vector có độ dài bằng 1
X_train_norm = normalize(X_train)
X_test_norm = normalize(X_test)

print("\nTrước tiền xử lý:")
print(X_train.head())
print("\nSau tiền xử lý:")
print(pd.DataFrame(X_train_norm, columns=X.columns, index=X_train.index).head())

# 4. Huấn luyện K-Means với số cụm = 5, trên dữ liệu trước và sau tiền xử lý
kmeans_goc = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans_goc.fit(X_train)
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
kmeans.fit(X_train_norm)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(X_train['longitude'], X_train['latitude'], c=kmeans_goc.labels_, cmap='viridis', s=10)
axes[0].set_title('Trước tiền xử lý')
axes[1].scatter(X_train['longitude'], X_train['latitude'], c=kmeans.labels_, cmap='viridis', s=10)
axes[1].set_title('Sau tiền xử lý')
for ax in axes:
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
plt.show()

# 5. Hiển thị kết quả huấn luyện bằng matplotlib
plt.figure(figsize=(8, 6))
plt.scatter(X_train['longitude'], X_train['latitude'], c=kmeans.labels_, cmap='viridis', s=10)
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('KMeans clustering on Train Set (Matplotlib)')
plt.colorbar(label='Cluster')
plt.show()

# 6. Hiển thị kết quả huấn luyện bằng seaborn
plt.figure(figsize=(8, 6))
sns.scatterplot(data=X_train, x='longitude', y='latitude', hue=kmeans.labels_, palette='viridis', s=10)
plt.title('KMeans clustering on Train Set (Seaborn)')
plt.legend(title='Cluster')
plt.show()

# === g. Kiểm thử ===
y_pred = kmeans.predict(X_test_norm)

plt.figure(figsize=(8, 6))
plt.scatter(X_test['longitude'], X_test['latitude'], c=y_pred, cmap='viridis', s=10)
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('KMeans clustering on Test Set (Matplotlib)')
plt.colorbar(label='Cluster')
plt.show()

plt.figure(figsize=(8, 6))
sns.scatterplot(data=X_test, x='longitude', y='latitude', hue=y_pred, palette='viridis', s=10)
plt.title('KMeans clustering on Test Set (Seaborn)')
plt.legend(title='Cluster')
plt.show()

# So sánh tỷ lệ dòng của từng cụm giữa train và test
ty_le = pd.DataFrame({
    'train (%)': pd.Series(kmeans.labels_).value_counts(normalize=True) * 100,
    'test (%)': pd.Series(y_pred).value_counts(normalize=True) * 100,
}).sort_index().round(1)
print("\nTỷ lệ dòng trong từng cụm:")
print(ty_le)

# === h. Giá trị trung tâm mà K-Means tính được ===
print("\nCenters (latitude, longitude sau tiền xử lý):")
print(kmeans.cluster_centers_)
