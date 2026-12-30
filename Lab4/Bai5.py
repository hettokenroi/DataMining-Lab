import math                            # Dùng để làm tròn lên số lần xuất hiện tối thiểu
import pandas as pd                    # Thư viện pandas để xử lý dữ liệu bảng
from prefixspan import PrefixSpan      # Thư viện để áp dụng thuật toán PrefixSpan

# Bước 1: Đọc dữ liệu từ file CSV
df = pd.read_csv('groceries.csv')  # Dòng đầu là tên cột nên không dùng header=None

# Bước 2: Tạo danh sách transactions
transactions = [
    [item for item in row[1:] if pd.notnull(item)]  # Bỏ cột đầu (số lượng món) và các giá trị NaN
    for row in df.values.tolist()               # Duyệt qua từng dòng trong DataFrame
]
# Kiểm tra số lượng giao dịch
print(f"Số lượng giao dịch: {len(transactions)}")  # In ra tổng số giao dịch có trong tập dữ liệu

# Bước 3: Thiết lập ngưỡng hỗ trợ tối thiểu (min_support)
min_support = 0.4                                # Tỷ lệ hỗ trợ tối thiểu là 40%
min_count = math.ceil(len(transactions) * min_support) # Số lần xuất hiện tối thiểu để một mẫu được coi là phổ biến

# Bước 4: Áp dụng thuật toán PrefixSpan
ps = PrefixSpan(transactions)           # Khởi tạo đối tượng PrefixSpan với tập dữ liệu
results = ps.frequent(min_count)        # Tìm tất cả các mẫu tuần tự phổ biến thỏa mãn ngưỡng hỗ trợ

# Bước 5: Hiển thị kết quả
print(f"\nCác mẫu tuần tự phổ biến (min_support = {min_support*100:.0f}%):")  # In tiêu đề kết quả
for sup, pattern in results[:20]:       # Duyệt qua và in 20 mẫu đầu tiên
    print(f"  Support: {sup} | Pattern: {pattern}")  # In mẫu và số lần xuất hiện (support)

if not results:
    print("  Không có mẫu nào đạt ngưỡng")

# Bước 6: Kiểm tra vì sao không có mẫu nào
sup, pattern = ps.topk(1)[0]            # Lấy mẫu phổ biến nhất trong toàn bộ dữ liệu
print(f"\nMẫu phổ biến nhất: {pattern}, xuất hiện {sup}/{len(transactions)} giao dịch ({sup / len(transactions):.1%})")

# Bước 7: Hạ ngưỡng xuống 5% để xem thuật toán tìm được gì
min_support = 0.05
min_count = math.ceil(len(transactions) * min_support)
results = sorted(ps.frequent(min_count), key=lambda x: -x[0])   # Sắp xếp theo support giảm dần

print(f"\nVới min_support = {min_support*100:.0f}% có {len(results)} mẫu, trong đó mẫu từ 2 item trở lên:")
for sup, pattern in results:
    if len(pattern) >= 2:
        print(f"  Support: {sup} ({sup / len(transactions):.1%}) | Pattern: {pattern}")
