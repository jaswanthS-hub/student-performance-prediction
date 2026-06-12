import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load Dataset
df = pd.read_csv("student_data.csv")

# Basic Information
print(df.head())
print(df.tail())
print(df.info())
print(df.describe())

# Missing Values
print(df.isnull().sum())

# Duplicate Rows
print(df.duplicated().sum())

# Correlation
numeric_df = df.select_dtypes(include=['int64','float64'])

corr = numeric_df.corr()

print(corr["G3"].sort_values())

# Heatmap
plt.figure(figsize=(12,8))
sns.heatmap(corr, annot=True)
plt.show()

# Histogram
df["age"].hist()
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.title("Age Distribution")
plt.show()

# Boxplot
sns.boxplot(x=df["absences"])
plt.show()