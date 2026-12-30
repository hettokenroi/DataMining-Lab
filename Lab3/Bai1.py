import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Dữ liệu giao dịch
transactions = [
    ["Nước ngọt", "Bánh snack", "Sữa"],
    ["Nước ngọt", "Bánh snack", "Cà phê"],
    ["Nước ngọt", "Bánh snack", "Trà"],
    ["Nước ngọt", "Bánh snack", "Sữa", "Trà"],
    ["Nước ngọt", "Bánh snack", "Cà phê", "Trà"]
]

# Bước 1: Mã hóa dữ liệu thành dạng One-hot
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_ary, columns=te.columns_)

# Bước 2: Khai thác tập phổ biến
frequent_itemsets = apriori(df, min_support=0.6, use_colnames=True)

# Bước 3: In kết quả
print("=== Tập phổ biến (Frequent Itemsets) ===")
print(frequent_itemsets)

# Bước 4 (Tùy chọn): Sinh luật kết hợp
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.7)
print("\n=== Luật kết hợp (Association Rules) ===")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])
