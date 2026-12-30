import pandas as pd

# ===============================
# YÊU CẦU 1: Series
# ===============================

# 1. Khởi tạo Series tuoi
tuoi = pd.Series([20, 25, 30, 35], name="Tuổi")
print("Series tuoi:")
print(tuoi)

# 2. Lấy giá trị tại chỉ mục 2
print("\nGiá trị tại chỉ mục 2:")
print(tuoi[2])

# 3. Thống kê mô tả của Series
print("\nThống kê mô tả:")
print(tuoi.describe())

# 4. Cộng 5 vào mỗi phần tử trong Series
print("\nSeries sau khi cộng 5:")
print(tuoi + 5)


