import pandas as pd

# 17. Tạo DataFrame từ List of Lists
data = [
    ['An', 20, 'Hà Nội'],
    ['Bình', 25, 'Đà Nẵng'],
    ['Chi', 30, 'Tp HCM'],
    ['Dũng', 35, 'Đà Nẵng'],
    ['Bảo', 28, 'Nha Trang']
]
df = pd.DataFrame(data, columns=['Tên', 'Tuổi', 'Thành Phố'])
print("DataFrame được tạo từ List of Lists:")
print(df)

# 18. Truy cập và thao tác dữ liệu

print("\n- Cột 'Tên':")
print(df['Tên'])

print("\n- Hàng thứ 2:")
print(df.iloc[2])

print("\n- Sắp xếp theo Tuổi tăng dần:")
print(df.sort_values(by='Tuổi'))

print("\n- Người có tuổi từ 25 đến 35 (dùng .query()):")
print(df.query('25 <= Tuổi <= 35'))

print("\n- Người có tên bắt đầu bằng 'B':")
print(df[df['Tên'].str.startswith('B')])

print("\n- Người có tuổi > 25 và sống tại Đà Nẵng:")
print(df[(df['Tuổi'] > 25) & (df['Thành Phố'] == 'Đà Nẵng')])
