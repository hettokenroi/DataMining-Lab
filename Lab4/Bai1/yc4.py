import pandas as pd
import timeit
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth

# Dataset đầu vào
dataset = [
    ['Milk', 'Onion', 'Nutmeg', 'Kidney Beans', 'Eggs', 'Yogurt'],
    ['Dill', 'Onion', 'Nutmeg', 'Kidney Beans', 'Eggs', 'Yogurt'],
    ['Milk', 'Apple', 'Kidney Beans', 'Eggs'],
    ['Milk', 'Unicorn', 'Corn', 'Kidney Beans', 'Yogurt'],
    ['Corn', 'Onion', 'Onion', 'Kidney Beans', 'Ice cream', 'Eggs']
]


# Bước 1: Hàm encode giao dịch thành one-hot
def encode(transactions):
    te = TransactionEncoder()
    te_ary = te.fit(transactions).transform(transactions)
    return pd.DataFrame(te_ary, columns=te.columns_)


# Bước 2: Hàm đo thời gian, chạy nhiều lần rồi lấy lần nhanh nhất (mili giây)
def do_thoi_gian(thuat_toan, df, min_support, so_lan):
    lan_chay = timeit.repeat(
        lambda: thuat_toan(df, min_support=min_support, use_colnames=True),
        number=1, repeat=so_lan)
    return min(lan_chay) * 1000


# Bước 3: So sánh trên dataset nhỏ của bài 1
df_nho = encode(dataset)
print("Dataset bài 1 (5 giao dịch, min_support = 0.6):")
print(f"  Apriori  : {do_thoi_gian(apriori, df_nho, 0.6, 50):.2f} ms")
print(f"  FP-Growth: {do_thoi_gian(fpgrowth, df_nho, 0.6, 50):.2f} ms")

# Bước 4: So sánh trên dataset lớn hơn (groceries.csv), giảm dần min_support
df = pd.read_csv('../groceries.csv')
transactions = [
    [x for x in row[1:] if pd.notnull(x)]   # Bỏ cột đầu vì là số lượng món
    for row in df.values.tolist()
]
df_lon = encode(transactions)

print(f"\nDataset groceries ({len(df_lon)} giao dịch):")
for min_support in [0.05, 0.02, 0.01]:
    t_apriori = do_thoi_gian(apriori, df_lon, min_support, 1)
    t_fpgrowth = do_thoi_gian(fpgrowth, df_lon, min_support, 1)
    print(f"  min_support = {min_support}: Apriori {t_apriori:.0f} ms | FP-Growth {t_fpgrowth:.0f} ms")

# Bước 5: Số lần phải quét dữ liệu
# Apriori quét 1 lần cho mỗi độ dài tập ứng viên, FP-Growth luôn quét 2 lần (đếm item + dựng cây)
tap_pho_bien = apriori(df_lon, min_support=0.01)
dai_nhat = tap_pho_bien['itemsets'].apply(len).max()
print(f"\nmin_support = 0.01: tập dài nhất có {dai_nhat} item "
      f"→ Apriori quét tối thiểu {dai_nhat} lần, FP-Growth quét 2 lần")
