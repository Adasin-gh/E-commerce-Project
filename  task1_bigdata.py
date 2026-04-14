import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("ecommerce_dataset.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())

print("\nProduct Category Count:")
print(df['product_category'].value_counts())

print("\nAverage Purchase by Gender:")
print(df.groupby('gender')['purchase_amount'].mean())

print("\nAverage Purchase by Category:")
print(df.groupby('product_category')['purchase_amount'].mean())

# Graph
df['product_category'].value_counts().plot(kind='bar')
plt.title("Product Category Distribution")
plt.show()