import pandas as pd

# Đọc dữ liệu
df = pd.read_csv("bank-data.csv")

# 1. Xoá cột 'id'
df.drop(columns=['id'], inplace=True)

# 2. Rời rạc hoá 'age'
def categorize_age(age):
    if age <= 30:
        return 'Young'
    elif age <= 50:
        return 'Middle'
    else:
        return 'Senior'

df['age'] = df['age'].apply(categorize_age)

# 3. Rời rạc hoá 'income' theo quantiles (phân vị)
income_bins = pd.qcut(df['income'], q=3, labels=['Low', 'Medium', 'High'])
df['income'] = income_bins

# Xem trước kết quả
print(df.head())
