import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth

# Dataset đầu vào
dataset = [
    ['Milk', 'Onion', 'Nutmeg', 'Kidney Beans', 'Eggs', 'Yogurt'],
    ['Dill', 'Onion', 'Nutmeg', 'Kidney Beans', 'Eggs', 'Yogurt'],
    ['Milk', 'Apple', 'Kidney Beans', 'Eggs'],
    ['Milk', 'Unicorn', 'Corn', 'Kidney Beans', 'Yogurt'],
    ['Corn', 'Onion', 'Onion', 'Kidney Beans', 'Ice cream', 'Eggs']
]

# Bước 1: Encode giao dịch thành one-hot
te = TransactionEncoder()
te_ary = te.fit(dataset).transform(dataset)
df = pd.DataFrame(te_ary, columns=te.columns_)

# Bước 2: Dùng FP-Growth để tìm các itemset phổ biến (min_support = 0.6)
frequent_itemsets = fpgrowth(df, min_support=0.6, use_colnames=True)

# Bước 3: Sắp xếp và hiển thị
frequent_itemsets = frequent_itemsets.sort_values(by='support', ascending=False).reset_index(drop=True)

# In kết quả
pd.set_option('display.max_colwidth', None)  # Để không cắt dòng itemsets
print(frequent_itemsets)
