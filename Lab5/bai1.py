import math
from collections import Counter
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# === 1. Tạo dữ liệu huấn luyện và dữ liệu kiểm tra ===
cols = ['Outlook', 'Temperature', 'Humidity', 'Windy', 'Play']
thuoc_tinh = cols[:-1]
train = pd.DataFrame([
    ['Sunny', 'Hot', 'High', False, 'No'],
    ['Sunny', 'Hot', 'High', True, 'No'],
    ['Overcast', 'Hot', 'High', False, 'Yes'],
    ['Rainy', 'Mild', 'High', False, 'Yes'],
    ['Rainy', 'Cool', 'Normal', False, 'Yes'],
    ['Rainy', 'Cool', 'Normal', True, 'No'],
    ['Overcast', 'Cool', 'Normal', True, 'Yes'],
    ['Sunny', 'Mild', 'High', False, 'No'],
    ['Sunny', 'Cool', 'Normal', False, 'Yes'],
    ['Rainy', 'Mild', 'Normal', False, 'Yes'],
    ['Sunny', 'Mild', 'Normal', True, 'Yes'],
    ['Overcast', 'Mild', 'High', True, 'Yes'],
    ['Overcast', 'Hot', 'Normal', False, 'Yes'],
    ['Rainy', 'Mild', 'High', True, 'No'],
], columns=cols)
test = pd.DataFrame([
    ['Sunny', 'Cool', 'Normal', True, 'No'],
    ['Rainy', 'Hot', 'High', False, 'Yes'],
    ['Overcast', 'Mild', 'High', True, 'No'],
    ['Sunny', 'Mild', 'Normal', False, 'Yes'],
    ['Rainy', 'Cool', 'Normal', True, 'Yes'],
    ['Overcast', 'Mild', 'High', True, 'Yes'],
    ['Sunny', 'Mild', 'Normal', False, 'Yes'],
    ['Sunny', 'Hot', 'Normal', True, 'No'],
    ['Rainy', 'Cool', 'High', True, 'No'],
    ['Sunny', 'Cool', 'Normal', True, 'Yes'],
], columns=cols)


# === 2. Tự cài đặt ID3 để kiểm tra phần chạy tay ===
def entropy(nhan):
    n = len(nhan)
    return -sum(c / n * math.log2(c / n) for c in Counter(nhan).values())


def gain(df, cot):
    con_lai = sum(len(nhom) / len(df) * entropy(nhom['Play']) for _, nhom in df.groupby(cot))
    return entropy(df['Play']) - con_lai


# Cây là dictionary {thuộc tính: {giá trị: cây con}}, lá là nhãn Yes/No
def id3(df, cot_con_lai):
    if df['Play'].nunique() == 1:
        return df['Play'].iloc[0]
    if not cot_con_lai:
        return df['Play'].mode()[0]
    tot_nhat = max(cot_con_lai, key=lambda c: gain(df, c))
    con_lai = [c for c in cot_con_lai if c != tot_nhat]
    return {tot_nhat: {gia_tri: id3(nhom, con_lai) for gia_tri, nhom in df.groupby(tot_nhat)}}


def in_luat(cay, dieu_kien=()):
    if isinstance(cay, str):
        print("  If", " and ".join(dieu_kien), "→ Play =", cay)
        return
    for cot, nhanh in cay.items():
        for gia_tri, cay_con in nhanh.items():
            in_luat(cay_con, dieu_kien + (f"{cot} = {gia_tri}",))


def du_doan(cay, dong):
    while not isinstance(cay, str):
        cot = next(iter(cay))
        cay = cay[cot][dong[cot]]
    return cay


# In confusion matrix và các thông số đánh giá, lớp dương là 'Yes'
def danh_gia(ten, y_that, y_doan):
    print(f"\n=== {ten} ===")
    print("Confusion Matrix (hàng: thực tế No/Yes, cột: dự đoán No/Yes)")
    print(confusion_matrix(y_that, y_doan, labels=['No', 'Yes']))
    print(classification_report(y_that, y_doan, zero_division=0))
    print(f"Accuracy: {accuracy_score(y_that, y_doan):.2f}")


print(f"Entropy(S) = {entropy(train['Play']):.3f}")
print("\nGain từng thuộc tính ở gốc:")
for cot in thuoc_tinh:
    print(f"  {cot}: {gain(train, cot):.3f}")

print("\nGain ở nhánh Outlook = Sunny:")
for cot in thuoc_tinh[1:]:
    print(f"  {cot}: {gain(train[train['Outlook'] == 'Sunny'], cot):.3f}")
print("\nGain ở nhánh Outlook = Rainy:")
for cot in thuoc_tinh[1:]:
    print(f"  {cot}: {gain(train[train['Outlook'] == 'Rainy'], cot):.3f}")

cay = id3(train, thuoc_tinh)
print("\nLuật rút ra từ cây ID3:")
in_luat(cay)

# === 3. Dùng thư viện: mã hóa bằng LabelEncoder rồi huấn luyện Decision Tree ===
X = train[thuoc_tinh].copy()
X_test = test[thuoc_tinh].copy()
for col in thuoc_tinh:
    le = LabelEncoder().fit(train[col])
    X[col] = le.transform(train[col])
    X_test[col] = le.transform(test[col])   # Dùng lại bộ mã hóa của tập huấn luyện
y = train['Play']

model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X, y)
print("\nCây của thư viện (sklearn):")
print(export_text(model, feature_names=thuoc_tinh))
print("Đúng trên tập huấn luyện:",
      f"ID3 {sum(du_doan(cay, d) == d['Play'] for _, d in train.iterrows())}/14,",
      f"sklearn {(model.predict(X) == y).sum()}/14")

# === 4. Chạy bộ dữ liệu kiểm tra ===
danh_gia("Tập kiểm tra - ID3 chạy tay", test['Play'], [du_doan(cay, d) for _, d in test.iterrows()])
danh_gia("Tập kiểm tra - thư viện sklearn", test['Play'], model.predict(X_test))

# === 5. Hold-out: 2/3 train, 1/3 test ===
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=1/3, stratify=y, random_state=42)
model_ho = DecisionTreeClassifier(criterion='entropy', random_state=42).fit(X_tr, y_tr)
danh_gia("Hold-out (2/3 train, 1/3 test)", y_te, model_ho.predict(X_te))

# === 6. Cross-validation với k = 10 ===
# Lớp 'No' chỉ có 5 mẫu nên không chia đều vào 10 fold được (StratifiedKFold báo lỗi), phải dùng KFold.
# Mỗi fold chỉ có 1-2 mẫu, nên gộp dự đoán của cả 10 fold lại rồi mới tính các chỉ số.
k = 10
cv = KFold(n_splits=k, shuffle=True, random_state=42)
y_cv = cross_val_predict(DecisionTreeClassifier(criterion='entropy', random_state=42), X, y, cv=cv)
danh_gia(f"{k}-Fold Cross-Validation", y, y_cv)
