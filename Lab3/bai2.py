# Bước 1: Đọc dữ liệu từ file CSV
import pandas as pd

# Đọc file mba.csv, không có tiêu đề cột (header=None)
data_df = pd.read_csv('mba.csv', header=None)

# Hiển thị 5 dòng cuối để kiểm tra dữ liệu
data_df.tail()

# Khởi tạo danh sách rỗng để chứa các giao dịch
data_list = []
# Loại bỏ các giá trị nan trong mỗi giao dịch
for x in data_df.values.tolist():
    data_list.append([item for item in x if str(item) != 'nan'])

# Hiển thị giao dịch thứ 2 để kiểm tra
print("Giao dịch thứ 2:", data_list[1])


# Bước 2: Mã hóa dữ liệu giao dịch thành ma trận nhị phân
from mlxtend.preprocessing import TransactionEncoder

# Khởi tạo đối tượng TransactionEncoder
te = TransactionEncoder()

# Fit và transform dữ liệu thành mảng nhị phân
te_ary = te.fit(data_list).transform(data_list)

# Chuyển mảng nhị phân thành DataFrame
df = pd.DataFrame(te_ary, columns=te.columns_)

# Hiển thị 5 dòng đầu tiên của dữ liệu đã mã hóa
print("Dữ liệu sau khi mã hóa (5 dòng đầu):")
print(df.head())


# Bước 3: Áp dụng thuật toán Apriori để tìm các tập mục phổ biến
from mlxtend.frequent_patterns import apriori

# min_support = 0.01 => itemset phải xuất hiện trong ít nhất 1% giao dịch
frequent_itemsets = apriori(df, min_support=0.01, use_colnames=True)

# Hiển thị các tập mục phổ biến
print("Các tập mục phổ biến:")
print(frequent_itemsets)


# Bước 4: Thêm cột 'length' để biểu thị số lượng mục trong mỗi tập
# Sử dụng lambda để tính độ dài từng tập item
frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(lambda x: len(x))

# Hiển thị các tập phổ biến có độ dài lớn nhất
print("5 tập mục phổ biến cuối cùng:")
print(frequent_itemsets.tail())


# Bước 5: Lọc ra các tập mục có độ dài = 3 và support ≥ 0.015 (1.5%)
yc4 = frequent_itemsets[
    (frequent_itemsets['length'] == 3) &
    (frequent_itemsets['support'] >= 0.015)
]

print("Các tập item có đúng 3 phần tử và support ≥ 1.5%:")
print(yc4)


# Bước 6: Tạo luật kết hợp từ các tập mục phổ biến
from mlxtend.frequent_patterns import association_rules

# Tạo luật với độ tin cậy (confidence) ≥ 50%
rules = association_rules(frequent_itemsets, metric='confidence', min_threshold=0.5)

# Hiển thị tất cả các luật kết hợp thỏa mãn
print("Các luật kết hợp với confidence ≥ 50%:")
print(rules)
