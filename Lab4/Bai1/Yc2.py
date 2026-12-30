import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth

# Dataset
dataset = [
    ['Milk', 'Onion', 'Nutmeg', 'Kidney Beans', 'Eggs', 'Yogurt'],
    ['Dill', 'Onion', 'Nutmeg', 'Kidney Beans', 'Eggs', 'Yogurt'],
    ['Milk', 'Apple', 'Kidney Beans', 'Eggs'],
    ['Milk', 'Unicorn', 'Corn', 'Kidney Beans', 'Yogurt'],
    ['Corn', 'Onion', 'Onion', 'Kidney Beans', 'Ice cream', 'Eggs']
]
# Bước 1: Mã hóa với TransactionEncoder
te = TransactionEncoder()
te_array = te.fit_transform(dataset)
df = pd.DataFrame(te_array, columns=te.columns_)

# Bước 2: FP-Growth với min_support = 0.6 (60%)
frequent_itemsets = fpgrowth(df, min_support=0.6, use_colnames=True)
frequent_itemsets.reset_index(drop=True, inplace=True)

# Bước 3: Tạo ánh xạ giữa tên item và chỉ số
item_to_index = {item: idx for idx, item in enumerate(df.columns)}

# Bước 4: Chuyển itemsets từ tên → tuple các chỉ số
frequent_itemsets['itemsets'] = frequent_itemsets['itemsets'].apply(
    lambda items: tuple(sorted(item_to_index[item] for item in items))
)

# Bước 5: Hiển thị kết quả
print(frequent_itemsets)
