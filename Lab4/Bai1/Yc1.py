
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder

# Dataset
dataset = [
    ['Milk', 'Onion', 'Nutmeg', 'Kidney Beans', 'Eggs', 'Yogurt'],
    ['Dill', 'Onion', 'Nutmeg', 'Kidney Beans', 'Eggs', 'Yogurt'],
    ['Milk', 'Apple', 'Kidney Beans', 'Eggs'],
    ['Milk', 'Unicorn', 'Corn', 'Kidney Beans', 'Yogurt'],
    ['Corn', 'Onion', 'Onion', 'Kidney Beans', 'Ice cream', 'Eggs']
]
# Dùng TransactionEncoder để one-hot encode
te = TransactionEncoder()
te_array = te.fit_transform(dataset)

# Tạo DataFrame từ mảng kết quả
df = pd.DataFrame(te_array, columns=te.columns_)
print(df)