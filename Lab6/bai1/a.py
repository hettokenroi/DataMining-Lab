import numpy as np
import matplotlib.pyplot as plt

# Tọa độ các điểm
x = np.array([4, 5, 10, 4, 3, 11, 14, 6, 10, 12])
y = np.array([21, 19, 24, 17, 16, 25, 24, 22, 21, 21])

# Màu tương ứng
color = np.array(["red", "blue", "blue", "yellow", "pink", "black", "orange",
                  "purple", "cyan", "magenta"])

# Vẽ điểm
plt.scatter(x, y, c=color)
plt.show()
