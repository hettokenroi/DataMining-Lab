import math
from collections import Counter
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

# Dữ liệu gốc
data = [
    ['Sunny', 'Hot', 'High', False, 'No'],
    ['Sunny', 'Hot', 'High', True, 'No'],
    ['Overcast', 'Hot', 'High', False, 'Yes'],
    ['Rainy', 'Mild', 'High', False, 'Yes'],
    ['Rainy', 'Cool', 'Normal', False, 'Yes'],
    ['Rainy', 'Cool', 'Normal', True, 'No'],
    ['Overcast', 'Cool', 'Normal', True, 'Yes'],
    ['Sunny', 'Mild', 'High', False, 'No'],
    ['Sunny', 'Cool', 'Normal', False, 'Yes'],
    ['Rainy', 'Mild', 'Normal', False, 'Yes'],
    ['Sunny', 'Mild', 'Normal', True, 'Yes'],
    ['Overcast', 'Mild', 'High', True, 'Yes'],
    ['Overcast', 'Hot', 'Normal', False, 'Yes'],
    ['Rainy', 'Mild', 'High', True, 'No'],
]

# Tạo DataFrame
df = pd.DataFrame(data, columns=["Outlook", "Temperature", "Humidity", "Windy", "Play"])

# Encode dữ liệu theo đúng bảng mã của phần chạy tay
# (LabelEncoder đánh số theo ABC nên Sunny = 2, Cool = 0, không khớp với phần chạy tay)
bang_ma = {
    "Outlook": {'Sunny': 0, 'Overcast': 1, 'Rainy': 2},
    "Temperature": {'Hot': 0, 'Mild': 1, 'Cool': 2},
    "Humidity": {'High': 0, 'Normal': 1},
    "Windy": {False: 0, True: 1},
}
X = pd.DataFrame({col: df[col].map(ma) for col, ma in bang_ma.items()})
y = df["Play"]

# Điểm mới: Sunny, Cool, Normal, False
diem_moi = {"Outlook": 'Sunny', "Temperature": 'Cool', "Humidity": 'Normal', "Windy": False}
new_sample = pd.DataFrame([{col: bang_ma[col][v] for col, v in diem_moi.items()}])
print("Điểm mới:", diem_moi, "→", new_sample.iloc[0].tolist())

# Tính khoảng cách Euclidean tới từng mẫu như phần chạy tay
khoang_cach = [(math.dist(X.iloc[i], new_sample.iloc[0]), i + 1, y[i]) for i in range(len(X))]
khoang_cach.sort()
print("\nKhoảng cách từ gần tới xa:")
for d, mau, nhan in khoang_cach:
    print(f"  Mẫu {mau:2d}: {d:.2f}  {nhan}")

k = 3
gan_nhat = khoang_cach[:k]
print(f"\nChạy tay, {k} mẫu gần nhất:", [f"Mẫu {m} ({n})" for _, m, n in gan_nhat])
print("Dự đoán:", Counter(n for _, _, n in gan_nhat).most_common(1)[0][0])

# Huấn luyện KNN bằng thư viện
model = KNeighborsClassifier(n_neighbors=k)
model.fit(X, y)
_, vi_tri = model.kneighbors(new_sample)
print(f"\nThư viện, {k} mẫu gần nhất:", [f"Mẫu {i + 1} ({y[i]})" for i in vi_tri[0]])
print("Dự đoán:", model.predict(new_sample)[0])
