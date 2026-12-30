import math
from collections import defaultdict
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth

# Dataset đầu vào
dataset = [
    ['Milk', 'Onion', 'Nutmeg', 'Kidney Beans', 'Eggs', 'Yogurt'],
    ['Dill', 'Onion', 'Nutmeg', 'Kidney Beans', 'Eggs', 'Yogurt'],
    ['Milk', 'Apple', 'Kidney Beans', 'Eggs'],
    ['Milk', 'Unicorn', 'Corn', 'Kidney Beans', 'Yogurt'],
    ['Corn', 'Onion', 'Onion', 'Kidney Beans', 'Ice cream', 'Eggs']
]
min_support = 0.6
min_count = math.ceil(min_support * len(dataset))  # 60% của 5 → 3


# Một nút trong cây FP
class Node:
    def __init__(self, item, parent):
        self.item = item
        self.count = 0
        self.parent = parent
        self.children = {}


# Đếm số lần xuất hiện, giữ lại item phổ biến và xếp giảm dần
def dem_item(giao_dich):
    dem = defaultdict(int)
    for items, so_lan in giao_dich:
        for item in set(items):
            dem[item] += so_lan
    pho_bien = {i: c for i, c in dem.items() if c >= min_count}
    thu_tu = sorted(pho_bien, key=lambda i: (-pho_bien[i], i))
    return dem, pho_bien, thu_tu


# Dựng cây FP từ các giao dịch đã sắp xếp
def dung_cay(giao_dich, thu_tu):
    goc = Node(None, None)
    bang_nut = defaultdict(list)  # Header table: item → các nút của item đó
    for items, so_lan in giao_dich:
        nut = goc
        for item in [i for i in thu_tu if i in items]:
            if item not in nut.children:
                nut.children[item] = Node(item, nut)
                bang_nut[item].append(nut.children[item])
            nut = nut.children[item]
            nut.count += so_lan
    return goc, bang_nut


# In cây FP, thụt vào theo từng tầng
def in_cay(nut, tang=0):
    for con in nut.children.values():
        print("    " * tang + f"  {con.item}: {con.count}")
        in_cay(con, tang + 1)


# Khai thác đệ quy từ item ít phổ biến nhất lên
def khai_thac(giao_dich, hau_to, ket_qua, in_buoc=False):
    _, pho_bien, thu_tu = dem_item(giao_dich)
    _, bang_nut = dung_cay(giao_dich, thu_tu)
    for item in reversed(thu_tu):
        tap_moi = hau_to | {item}
        ket_qua[frozenset(tap_moi)] = pho_bien[item]

        # Conditional pattern base: đường đi từ gốc tới từng nút của item
        mau_dieu_kien = []
        for nut in bang_nut[item]:
            duong_di = []
            cha = nut.parent
            while cha.item is not None:
                duong_di.insert(0, cha.item)
                cha = cha.parent
            if duong_di:
                mau_dieu_kien.append((duong_di, nut.count))

        if in_buoc:
            dem_dk, pho_bien_dk, _ = dem_item(mau_dieu_kien)
            print(f"\n- Xét {item} (đếm = {pho_bien[item]})")
            print("  Conditional pattern base:", mau_dieu_kien)
            print("  Đếm lại:", dict(sorted(dem_dk.items())))
            print(f"  Giữ lại (>= {min_count}):", dict(sorted(pho_bien_dk.items())))
        khai_thac(mau_dieu_kien, tap_moi, ket_qua)


# Bước 1: Đếm từng item, loại item dưới ngưỡng
giao_dich = [(items, 1) for items in dataset]
dem, pho_bien, thu_tu = dem_item(giao_dich)
print(f"=== Bước 1: Đếm item (min_count = {min_count}) ===")
for item in sorted(dem, key=lambda i: (-dem[i], i)):
    print(f"  {item}: {dem[item]}{'' if dem[item] >= min_count else '  (loại)'}")

# Bước 2: Sắp xếp lại từng giao dịch theo thứ tự phổ biến
print("\n=== Bước 2: Sắp xếp giao dịch ===")
for i, items in enumerate(dataset, start=1):
    print(f"  T{i}:", [x for x in thu_tu if x in items])

# Bước 3: Dựng cây FP
print("\n=== Bước 3: Cây FP ===")
goc, _ = dung_cay(giao_dich, thu_tu)
in_cay(goc)

# Bước 4: Khai thác từng item
print("\n=== Bước 4: Khai thác từ dưới lên ===", end="")
ket_qua = {}
khai_thac(giao_dich, frozenset(), ket_qua, in_buoc=True)

print(f"\n\n=== Kết quả tự cài đặt: {len(ket_qua)} tập phổ biến ===")
for tap, so_lan in sorted(ket_qua.items(), key=lambda x: (len(x[0]), -x[1], sorted(x[0]))):
    print(f"  {sorted(tap)}: support = {so_lan / len(dataset)}")

# Bước 5: So sánh với kết quả của library
te = TransactionEncoder()
df = pd.DataFrame(te.fit(dataset).transform(dataset), columns=te.columns_)
thu_vien = fpgrowth(df, min_support=min_support, use_colnames=True)
kq_thu_vien = {tap: round(sup * len(dataset)) for tap, sup in zip(thu_vien['itemsets'], thu_vien['support'])}
print("\nGiống kết quả của mlxtend:", ket_qua == kq_thu_vien)
