# YÊU CẦU 2: DataFrame
# ===============================
import pandas as pd
# 5. Tạo DataFrame
data = {
    'Tên': ['An', 'Hà', 'Trung', 'Dũng'],
    'Tuổi': [20, 25, 30, 35],
    'Thành Phố': ['Hà Nội', 'Tp HCM', 'Nha Trang', 'Huế']
}
df = pd.DataFrame(data)

# 6. In dữ liệu
print("\nDataFrame ban đầu:")
print(df)

# 7. In cột tên
print("\nCột Tên:")
print(df['Tên'])

# 8. Truy cập hàng thứ 2

print("\n hang thu 2: ")
print(df.iloc[2])

# 9. Thêm cột Nghề nghiệp
df['Nghề nghiệp'] = ['Kỹ sư', 'Bác sĩ', 'Giáo viên', 'Kinh doanh']
print("\nSau khi thêm cột Nghề nghiệp:")
print(df['Nghề nghiệp'])

# 10. Xóa cột Nghề nghiệp
df = df.drop(columns='Nghề nghiệp')
print("\nSau khi xóa cột Nghề nghiệp:")
print(df)

# 11. Sắp xếp theo tuổi
df_sorted = df.sort_values(by='Tuổi')
print("\nDataFrame sắp xếp theo Tuổi:")
print(df_sorted)

# 12. Lọc những người có tuổi trên 25
df_tren_25 = df[df['Tuổi'] > 25]
print("\nNgười có tuổi trên 25:")
print(df_tren_25)

# 13. In người ở Nha Trang
df_nha_trang = df[df['Thành Phố'] == 'Nha Trang']
print("\nNgười ở Nha Trang:")
print(df_nha_trang)