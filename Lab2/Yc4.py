import pandas as pd
import numpy as np

# Đọc dữ liệu, ép kiểu dữ liệu thành số nếu có thể
df = pd.read_csv("Full_Mark_2020.csv", low_memory=False)

# Chuyển cột điểm về kiểu số (float), nếu không hợp lệ sẽ chuyển thành NaN
cols_diem = ['Vatli', 'Hoahoc', 'Sinhhoc', 'LichSu', 'Diali', 'GDCD', 'Toan']
for col in cols_diem:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Tính điểm tổ hợp
df['KHTN'] = df[['Vatli', 'Hoahoc', 'Sinhhoc']].mean(axis=1)
df['KHXH'] = df[['LichSu', 'Diali', 'GDCD']].mean(axis=1)

# Số lượng học sinh
print(f"Tổng số học sinh dự thi: {df.shape[0]}")

# Môn Toán
toan_scores = df['Toan'].dropna()

# Thống kê
print(f"Số bài thi môn Toán: {toan_scores.count()}")

# Phổ điểm
bins = np.round(np.arange(0, 10.1, 0.2), 1)
phodiem = toan_scores.value_counts(bins=bins).sort_index()
print("\nPhổ điểm môn Toán:")
print(phodiem)

# Các thông số thống kê
print(f"\nĐiểm trung bình: {toan_scores.mean():.2f}")
print(f"Điểm trung vị: {toan_scores.median()}")
print(f"Mode (giá trị thường gặp nhất): {toan_scores.mode().iloc[0]}")
print(f"Độ lệch chuẩn: {toan_scores.std():.2f}")
