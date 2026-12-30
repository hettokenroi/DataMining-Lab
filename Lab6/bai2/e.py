import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Đọc dữ liệu
df = pd.read_csv('housing.csv')

# Biểu đồ matplotlib, màu theo giá trị median_house_value
plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    df['longitude'], df['latitude'],
    c=df['median_house_value'],
    cmap='viridis', alpha=0.8
)
plt.colorbar(scatter, label='median_house_value')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('California Housing Prices by Location')
plt.show()

# Biểu đồ seaborn, màu theo giá trị median_house_value
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df,
    x='longitude',
    y='latitude',
    hue='median_house_value',
    palette='magma',
    alpha=0.6,
    legend=True
)
plt.title("California Housing Prices by Location - Seaborn")
plt.show()
