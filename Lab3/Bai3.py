import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori

# Bước 1: Đọc dữ liệu từ file CSV
df_raw = pd.read_csv('RestaurantDataset.csv', header=None)
df_raw.columns = ['KhuVuc', 'LoaiNhaHang', 'DanhGia']

# Bước 2: Mỗi dòng được chuyển thành một giao dịch gồm 3 mục
transactions = df_raw.apply(lambda row: [
    f"KhuVuc={row['KhuVuc']}",
    f"Loai={row['LoaiNhaHang']}",
    f"DanhGia={row['DanhGia']}"
], axis=1).tolist()

# Bước 3: Mã hóa giao dịch bằng TransactionEncoder
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df_encoded = pd.DataFrame(te_ary, columns=te.columns_)

# Bước 4: Áp dụng thuật toán Apriori để tìm tập phổ biến
frequent_itemsets = apriori(df_encoded, min_support=0.01, use_colnames=True)

# Bước 5: Hiển thị một số tập mục phổ biến có support cao
print("Top 10 tập mục phổ biến:")
print(frequent_itemsets.sort_values(by='support', ascending=False).head(10))
