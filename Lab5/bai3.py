import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 3.1 Đọc dữ liệu mushroom
df = pd.read_csv("mushrooms.csv")
print("5 dòng đầu tiên của dữ liệu mushroom:")
print(df.head())

# 3.2 Tiền xử lý: dấu '?' trong tập này là giá trị thiếu
print("\nKiểm tra số lượng '?' trong từng cột:")
missing_values = (df == '?').sum()
print(missing_values[missing_values > 0])

# Thay '?' bằng giá trị phổ biến nhất của cột
for col in df.columns:
    if (df[col] == '?').any():
        most_common = df[col].mode()[0]
        df[col] = df[col].replace('?', most_common)
        print(f"Thay '?' trong cột {col} bằng giá trị phổ biến: '{most_common}'")
print("\n5 dòng đầu sau khi tiền xử lý:")
print(df.head())

# Mã hóa nhãn
le_dict = {}
for col in df.columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

X = df.drop('class', axis=1)
y = df['class']   # 0 = e (ăn được), 1 = p (độc)

# 3.3 Xây dựng mô hình phân lớp bằng ID3 (criterion='entropy')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\n=== Kết quả phân lớp ===")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=['Edible', 'Poisonous']))
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2%}")

# Vẽ cây quyết định
print(f"\nCây có {model.tree_.node_count} nút, sâu {model.get_depth()} tầng")
plt.figure(figsize=(15, 10))
plot_tree(model, feature_names=list(X.columns), class_names=['Edible', 'Poisonous'],
          filled=True, rounded=True, impurity=True, fontsize=9)
plt.title("Cây quyết định trên dữ liệu mushroom (ID3)")
plt.tight_layout()
plt.savefig("mushroom_tree.png", dpi=150)
plt.show()

# 3.4 Đánh giá bằng Hold-out (70% train, 30% test, giữ tỷ lệ lớp)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
model_ho = DecisionTreeClassifier(criterion='entropy', random_state=42)
model_ho.fit(X_train, y_train)
y_pred = model_ho.predict(X_test)
print("\nĐánh giá bằng Hold-Out:")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

# 3.4 Đánh giá bằng 10-Fold Cross-Validation
model_cv = DecisionTreeClassifier(criterion='entropy', random_state=42)
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
scores = cross_val_score(model_cv, X, y, cv=cv, scoring='accuracy')

print("\nĐánh giá bằng 10-Fold Cross-Validation:")
print("Độ chính xác từng fold:", scores)
print(f"Accuracy trung bình: {scores.mean():.4f}")
print(f"Độ lệch chuẩn: {scores.std():.4f}")
