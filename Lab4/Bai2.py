from pprint import pprint
import math

from gsppy.gsp import GSP

transactions = [
    ['Bread', 'Milk'],
    ['Bread', 'Diaper', 'Beer', 'Eggs'],
    ['Milk', 'Diaper', 'Beer', 'Coke'],
    ['Bread', 'Milk', 'Diaper', 'Beer'],
    ['Bread', 'Milk', 'Diaper', 'Coke']
]
min_support = 0.3
min_count = math.ceil(min_support * len(transactions))  # 30% of 5 → 2


# GSP có tính thứ tự: mẫu phải nằm liền nhau và đúng thứ tự trong giao dịch
def chua_mau(giao_dich, mau):
    k = len(mau)
    return any(tuple(giao_dich[i:i + k]) == mau for i in range(len(giao_dich) - k + 1))


def gsp(transactions, min_count):
    result = []

    # Tập 1 phần tử
    candidates = [(item,) for item in sorted({i for t in transactions for i in t})]

    k = 1
    while candidates:
        # Đếm số giao dịch chứa từng mẫu
        counts = {c: sum(chua_mau(t, c) for t in transactions) for c in candidates}
        print(f"\nBước {k}: đếm mẫu {k} phần tử (min_count = {min_count})")
        for mau, count in counts.items():
            if count > 0:
                print(f"  {mau}: {count}{'' if count >= min_count else '  (loại)'}")

        # Lọc theo min_count
        freq_items = {mau: count for mau, count in counts.items() if count >= min_count}
        if not freq_items:
            break
        result.append(freq_items)

        # Ghép 2 mẫu khi đuôi của mẫu này trùng đầu của mẫu kia
        candidates = [a + (b[-1],) for a in freq_items for b in freq_items if a[1:] == b[:-1]]
        k += 1
    return result


# gsppy chạy nhiều tiến trình nên trên Windows phải để trong __main__
if __name__ == '__main__':
    result = gsp(transactions, min_count)

    # In kết quả
    print("\nKết quả tự cài đặt:")
    pprint(result, width=190)

    # So sánh với kết quả của library
    kq_thu_vien = GSP(transactions).search(min_support=min_support)
    print("\nKết quả của thư viện gsppy:")
    pprint(kq_thu_vien, width=190)
    print("\nGiống nhau:", result == kq_thu_vien)
