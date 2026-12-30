import pandas as pd

# Đặt tên cột thủ công vì file không có header
column_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']

# Đọc file CSV
df = pd.read_csv('iris.csv', header=None, names=column_names)

# 21. In 5 dòng đầu tiên
print("- 5 dòng đầu:")
print(df.head())

# 22. In 5 dòng cuối
print("\n- 5 dòng cuối:")
print(df.tail())

# 23. Thông tin dữ liệu
print("\n- Thông tin DataFrame:")
print(df.info())

# 24. Dòng có index 0 và 1
print("\n- Dòng có index 0 và 1:")
print(df.iloc[[0, 1]])

# 25. Dòng từ index 1 đến 4
print("\n- Dòng từ index 1 đến 4:")
print(df.iloc[1:5])

# 26. Giá trị tại dòng 1, cột 3 (petal_length)
print("\n- Giá trị tại dòng 1, cột 3:")
print(df.iloc[1, 2])  # index dòng 1, cột 2 (đếm từ 0)

# 27. Dòng 2 và 3, 4 cột đầu
print("\n- Dòng 2 và 3, 4 cột đầu:")
print(df.iloc[2:4, 0:4])
