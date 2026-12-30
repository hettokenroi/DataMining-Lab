import pandas as pd

# a. Đọc housing.csv vào DataFrame df
df = pd.read_csv("housing.csv")

# b. Hiển thị toàn bộ DataFrame df (chỉ hiển thị vài dòng đầu nếu df quá lớn)
print("Hiển thị dữ liệu df:")
print(df.head())

# c. Hiển thị tên các cột
print("\n Hiển thị tên các columns trong df:")
print(df.columns.tolist())

# d. Hiển thị số lượng bản ghi
print(f"\n Hiển thị số records dữ liệu trong df: {df.shape[0]}")
