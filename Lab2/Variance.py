import pandas as pd

# 1. Đọc tập dữ liệu
df = pd.read_csv('Teachinggrating_dataset.csv')

# 2. Hiển thị 5 dòng đầu
print("==> 5 dòng đầu:")
print(df.head())

# 3. Hiển thị thông tin toàn bộ dữ liệu
print("\n==> Thông tin dữ liệu:")
print(df.info())

# 4. Hiển thị thống kê mô tả cơ bản cho dữ liệu số
print("\n==> Thống kê mô tả:")
print(df.describe())

# 5. Tính trung bình, trung vị, nhỏ nhất, lớn nhất của cột ‘students’
print("\n==> Thống kê cột 'students':")
print("Trung bình:", df['students'].mean())
print("Trung vị:", df['students'].median())
print("Giá trị nhỏ nhất:", df['students'].min())
print("Giá trị lớn nhất:", df['students'].max())

# 6. Tính trung bình cột ‘beauty’ theo giới tính, phương sai và độ lệch chuẩn
print("\n==> Trung bình 'beauty' theo giới tính:")
print(df.groupby('gender')['beauty'].mean())

print("\n==> Phương sai và độ lệch chuẩn 'beauty' theo giới tính:")
print(df.groupby('gender')['beauty'].agg(['var', 'std']))

# 7. Tính tỉ lệ của cột ‘gender’ theo từng giới tính
print("\n==> Tỉ lệ giới tính:")
print((df['gender'].value_counts(normalize=True) * 100).rename("proportion"))

# 8. Trung bình theo 'tenure' và phương sai, độ lệch chuẩn cho các cột số
print("\n==> Trung bình theo 'tenure':")
print(df.groupby('tenure').mean(numeric_only=True))

print("\n==> Phương sai và độ lệch chuẩn theo 'tenure':")
cols = ['beauty', 'students', 'eval']
print(df.groupby('tenure')[cols].agg(['var', 'std']))
