import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# === Bước 1: Đọc và xử lý dữ liệu ===
df = pd.read_csv("bank-data.csv")

# Xoá cột định danh (ID - cột đầu tiên)
df = df.drop(df.columns[0], axis=1)
df_goc = df.copy()  # Giữ bản chưa mã hóa để lưu file

# Mã hóa các cột dạng chữ (Label Encoding)
le = LabelEncoder()
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

# === Bước 2: Chia tập Train/Test (90% - 10%) giữ tỷ lệ lớp ===

X = df.drop("pep", axis=1)
y = df["pep"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, stratify=y, random_state=42
)

# Lưu thành 2 tập tin như đề yêu cầu, giữ nguyên giá trị gốc chưa mã hóa
df_goc.loc[X_train.index].to_csv("TrainData.csv", index=False)
df_goc.loc[X_test.index].to_csv("TestData.csv", index=False)
print("TrainData.csv:", len(X_train), "dòng |", df_goc.loc[X_train.index, "pep"].value_counts().to_dict())
print("TestData.csv :", len(X_test), "dòng |", df_goc.loc[X_test.index, "pep"].value_counts().to_dict())

# === Bước 3: Huấn luyện mô hình (Decision Tree) ===
model = DecisionTreeClassifier(criterion="entropy", random_state=42)
model.fit(X_train, y_train)

# === Bước 4: Dự đoán trên tập test ===
y_pred = model.predict(X_test)

# === Bước 5: Đánh giá mô hình ===
print(" Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Tách ma trận thành các phần tử
tn, fp, fn, tp = cm.ravel()

# Tính các chỉ số
accuracy = accuracy_score(y_test, y_pred)
precision = tp / (tp + fp) if (tp + fp) else 0
recall = tp / (tp + fn) if (tp + fn) else 0
fpr = fp / (fp + tn) if (fp + tn) else 0
tpr = recall

print("\n Classification Report:")
print(classification_report(y_test, y_pred, target_names=["NO", "YES"]))

print(f"\n Accuracy: {accuracy:.2f}")
print(f" Precision: {precision:.2f}")
print(f" Recall (TP rate): {tpr:.2f}")
print(f" False Positive Rate (FP rate): {fpr:.2f}")
