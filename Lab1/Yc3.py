import pandas as pd

# Yêu cầu 3: Series với key/value

# 14. Tạo một dictionary
my_dict = {
    'a': 100,
    'b': 200,
    'c': 300,
    'd': 400
}

# 15. Tạo Series từ dictionary
s = pd.Series(my_dict)
print("Series tạo từ dictionary:")
print(s)

# 16. Truy cập giá trị bằng chỉ mục
print("\nTruy cập chỉ mục 'b':")
print(s['b'])

# Truy cập bằng .loc
print("\nTruy cập bằng .loc['c']:")
print(s.loc['c'])

# Truy cập bằng .iloc
print("\nTruy cập bằng .iloc[3]:")
print(s.iloc[3])
