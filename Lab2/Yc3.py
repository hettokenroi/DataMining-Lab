import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# Đọc dữ liệu
df = pd.read_csv("loan.csv")
print("Kích thước dữ liệu:", df.shape)

# Bước 1. Kiểm tra giá trị thiếu
print("\nSố lượng giá trị thiếu mỗi cột:")
print(df.isnull().sum())

# Bước 2. Xoá cột 'Loan_ID' vì chỉ là mã định danh
df.drop(columns=['Loan_ID'], inplace=True)

# Bước 3. Điền giá trị thiếu
# Cột dạng chữ: điền bằng giá trị xuất hiện nhiều nhất
for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
    df[col] = df[col].fillna(df[col].mode()[0])

# Số tiền vay: điền bằng trung bình
df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].mean())

# Thời hạn vay và lịch sử tín dụng chỉ có vài giá trị cố định,
# lấy trung bình sẽ ra số không có thật nên gán nhãn 'Unknown'
for col in ['Loan_Amount_Term', 'Credit_History']:
    df[col] = df[col].apply(lambda x: 'Unknown' if pd.isnull(x) else str(int(x)))

# Bước 4. Rời rạc hoá các cột số thành 3 nhóm theo phân vị
nhom = ['Low', 'Medium', 'High']
df['ApplicantIncome'] = pd.qcut(df['ApplicantIncome'], q=3, labels=nhom).astype(str)
df['LoanAmount'] = pd.qcut(df['LoanAmount'], q=3, labels=nhom).astype(str)

# Gần một nửa khoản vay không có người vay phụ (thu nhập = 0) nên để riêng nhóm 'Zero'
co_vay_phu = df['CoapplicantIncome'] > 0
thu_nhap_phu = pd.qcut(df.loc[co_vay_phu, 'CoapplicantIncome'], q=3, labels=nhom).astype(str)
df['CoapplicantIncome'] = thu_nhap_phu.reindex(df.index).fillna('Zero')

print("\nSau tiền xử lý:")
print(df.head())
print("\nSố giá trị thiếu còn lại:", df.isnull().sum().sum())
df.to_csv('loan_tienxuly.csv', index=False)
print("Đã lưu file loan_tienxuly.csv")

# Bước 5. Chuyển mỗi dòng thành một giao dịch dạng 'cột=giá trị'
transactions = [
    [f"{col}={row[col]}" for col in df.columns]
    for _, row in df.iterrows()
]
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df_encoded = pd.DataFrame(te_ary, columns=te.columns_)

# Bước 6. Khai thác luật kết hợp
frequent_itemsets = apriori(df_encoded, min_support=0.3, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.8)

# Chỉ giữ các luật có vế phải là kết quả duyệt vay
rules_loan = rules[rules['consequents'].apply(
    lambda x: x in (frozenset(['Loan_Status=Y']), frozenset(['Loan_Status=N'])))]
rules_loan = rules_loan.sort_values(by='lift', ascending=False)

print(f"\nSố tập phổ biến (min_support = 0.3): {len(frequent_itemsets)}")
print("5 luật kết hợp dẫn tới Loan_Status (min_confidence = 0.8):")
for _, r in rules_loan.head(5).iterrows():
    print(f"  {sorted(r['antecedents'])} => {list(r['consequents'])[0]}"
          f"  support={r['support']:.3f}  confidence={r['confidence']:.3f}  lift={r['lift']:.3f}")
