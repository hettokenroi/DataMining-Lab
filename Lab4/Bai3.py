import pandas as pd
from efficient_apriori import apriori


#  Yêu cầu 1: Đọc dữ liệu & tạo transactions

df = pd.read_csv('groceries.csv')  # Dòng đầu là tên cột, cột đầu là số lượng món

transactions = [
    tuple(x for x in df.iloc[i, 1:].tolist() if str(x) != 'nan')
    for i in range(df.shape[0])
]

# Kiểm tra vài giao dịch đầu
for i in range(5):
    print(f"Giao dịch {i+1}:", transactions[i])

# ----------------------------
#  Yêu cầu 2: Tìm tập phổ biến và luật kết hợp
# ----------------------------

# Thiết lập ngưỡng
min_support = 0.01
min_confidence = 0.1

# Chạy Apriori
itemsets, rules = apriori(transactions, min_support=min_support, min_confidence=min_confidence)

# In tập phổ biến
print("\n Các tập phổ biến (min_support = 0.01):")
for k, v in itemsets.items():
    print(f"\n {k}-itemsets:")
    for item, support in v.items():
        print(f"  {item}: {support} lần, support = {support / len(transactions):.4f}")

# In luật kết hợp
print(f"\n Số tập phổ biến: {sum(len(v) for v in itemsets.values())}, số luật: {len(rules)}")
print("\n Các luật kết hợp (min_confidence = 0.1):")
for rule in sorted(rules, key=lambda r: (r.lift, r.confidence), reverse=True):
    print(f"  {rule}")
