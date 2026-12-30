import math
from collections import defaultdict
import pandas as pd
from gsppy.gsp import GSP


# SPADE: lưu dữ liệu theo chiều dọc, mỗi mẫu có một id-list dạng {số thứ tự giao dịch: [các vị trí kết thúc]}
def spade(transactions, min_count):
    # Bước 1: Tạo id-list cho từng item
    id_list = defaultdict(lambda: defaultdict(list))
    for sid, items in enumerate(transactions):
        for vi_tri, item in enumerate(items):
            id_list[item][sid].append(vi_tri)
    pho_bien = {item: ds for item, ds in id_list.items() if len(ds) >= min_count}

    ket_qua = {(item,): len(ds) for item, ds in pho_bien.items()}

    # Bước 2: Nối id-list để tạo mẫu dài hơn: item mới phải đứng sau mẫu cũ trong cùng giao dịch
    def mo_rong(mau, ds_mau):
        for item, ds_item in pho_bien.items():
            ds_moi = {}
            for sid in ds_mau.keys() & ds_item.keys():
                vi_tri = [v for v in ds_item[sid] if v > min(ds_mau[sid])]
                if vi_tri:
                    ds_moi[sid] = vi_tri
            if len(ds_moi) >= min_count:
                ket_qua[mau + (item,)] = len(ds_moi)
                mo_rong(mau + (item,), ds_moi)

    for item, ds in pho_bien.items():
        mo_rong((item,), ds)
    return ket_qua


# In các mẫu theo độ dài rồi tới support giảm dần
def in_mau(ket_qua, so_giao_dich):
    if not ket_qua:
        print("  Không có mẫu nào đạt ngưỡng")
    for mau, count in sorted(ket_qua.items(), key=lambda x: (len(x[0]), -x[1], x[0])):
        print(f"  {mau}: {count} ({count / so_giao_dich:.0%})")


# Chạy GSP của thư viện gsppy, gộp kết quả các độ dài vào một dictionary
def chay_gsp(transactions, min_support):
    return {mau: count for muc in GSP(transactions).search(min_support=min_support) for mau, count in muc.items()}


# gsppy chạy nhiều tiến trình nên trên Windows phải để trong __main__
if __name__ == '__main__':
    min_support = 0.3

    # Đọc dữ liệu (ép kiểu để giữ định dạng gốc)
    df = pd.read_csv('online-retail.csv', dtype={'Invoice': str, 'StockCode': str})

    # Loại bỏ hàng thiếu Invoice hoặc StockCode
    df = df.dropna(subset=['Invoice', 'StockCode'])

    # Gom nhóm theo Invoice, sort=False để giữ thứ tự xuất hiện trong file
    grouped = df.groupby('Invoice', sort=False)['StockCode'].apply(list)

    # In 10 Invoice đầu tiên
    print("transactions = [")
    for invoice, items in grouped.head(10).items():
        print(f"  {items},  # Invoice {invoice}")
    print("]")

    # ----------------------------
    #  Phần 1: Toàn bộ dữ liệu
    # ----------------------------
    tat_ca = grouped.tolist()
    min_count = math.ceil(min_support * len(tat_ca))
    print(f"\nToàn bộ dữ liệu: {len(tat_ca)} Invoice, min_support = 30% → cần ít nhất {min_count} Invoice")

    # GSP và SPADE đều bắt đầu từ mẫu 1 phần tử, nên kiểm tra mã phổ biến nhất trước
    dem_ma = df.drop_duplicates(['Invoice', 'StockCode'])['StockCode'].value_counts()
    print(f"Mã phổ biến nhất: {dem_ma.index[0]}, có trong {dem_ma.iloc[0]} Invoice ({dem_ma.iloc[0] / len(tat_ca):.1%})")
    print(f"Số mã đạt ngưỡng: {(dem_ma >= min_count).sum()} → GSP dừng ngay ở bước 1, không có mẫu nào")

    print("SPADE:")
    in_mau(spade(tat_ca, min_count), len(tat_ca))

    # ----------------------------
    #  Phần 2: 10 Invoice đầu tiên
    # ----------------------------
    transactions = grouped.head(10).tolist()
    for min_support in [0.3, 0.2]:      # 20% để xem thêm mẫu dài hơn 1 phần tử
        min_count = math.ceil(min_support * len(transactions))
        print(f"\n10 Invoice đầu tiên, min_support = {min_support:.0%} → cần ít nhất {min_count} Invoice")

        print("GSP (các mã phải nằm liền nhau, đúng thứ tự):")
        in_mau(chay_gsp(transactions, min_support), len(transactions))

        print("SPADE (các mã đúng thứ tự, không cần liền nhau):")
        in_mau(spade(transactions, min_count), len(transactions))
