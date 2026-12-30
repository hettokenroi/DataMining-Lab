import pandas as pd

# Đọc dữ liệu và xử lý giá trị thiếu được ký hiệu là '?'
df = pd.read_csv('labor.csv', na_values='?')

# Xóa khoảng trắng thừa trong tên cột để tránh lỗi KeyError
df.columns = df.columns.str.strip()

# Hiển thị tên các cột (giúp kiểm tra khi cần)
print("Tên các cột trong DataFrame:")
print(df.columns.tolist())

# B1. Kiểm tra giá trị thiếu
print("\nSố lượng giá trị thiếu mỗi cột:")
print(df.isnull().sum())

# B2. Xóa các hàng có giá trị thiếu
df_drop_rows = df.dropna()
df_drop_rows.to_csv('laborD1.csv', index=False)
print("\nĐã lưu file laborD1.csv sau khi xóa các hàng có giá trị thiếu.")

# B3. Xóa các cột có giá trị thiếu không quan trọng
# Cột nào cũng có ô thiếu (trừ 'class'), nên chỉ xóa cột thiếu trên 50% số dòng
ti_le_thieu = df.isnull().mean()
missing_cols = df.columns[ti_le_thieu > 0.5]
print("\nCác cột thiếu trên 50% nên bị xóa:")
print((ti_le_thieu[missing_cols] * 100).round(1))
df_drop_cols = df.drop(columns=missing_cols)
df_drop_cols.to_csv('laborD2.csv', index=False)
print(f"Đã lưu file laborD2.csv, còn {df_drop_cols.shape[1]} cột.")

# B4. Điền toàn bộ giá trị thiếu bằng 0
df_fill_zero = df.fillna(0)
print("Đã điền toàn bộ giá trị thiếu bằng 0.")

# B5. Điền giá trị thiếu từng cột cụ thể
df_filled = df.copy()

# 6. Điền giá trị thiếu trong 'wage-increase-second-year' bằng trung bình
df_filled['wage-increase-second-year'] = df_filled['wage-increase-second-year'].astype(float)
mean_wage = df_filled['wage-increase-second-year'].mean()
df_filled['wage-increase-second-year'] = df_filled['wage-increase-second-year'].fillna(mean_wage)

# 7. Điền giá trị thiếu trong 'contribution-to-health-plan' bằng mode
mode_contribution = df_filled['contribution-to-health-plan'].mode()[0]
df_filled['contribution-to-health-plan'] = df_filled['contribution-to-health-plan'].fillna(mode_contribution)

# 8. Điền giá trị thiếu trong 'working-hours' bằng trung vị
df_filled['working-hours'] = df_filled['working-hours'].astype(float)
median_hours = df_filled['working-hours'].median()
df_filled['working-hours'] = df_filled['working-hours'].fillna(median_hours)

# Kiểm tra kết quả cuối cùng
print("\nSau xử lý, số lượng giá trị thiếu mỗi cột là:")
print(df_filled.isnull().sum())
