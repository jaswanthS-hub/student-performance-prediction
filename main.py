import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv("student_data.csv")
print(df.info())

print(df.tail())
print(df.isnull().sum())
print(df.describe())
print(df["age"].quantile(0.25))
print(df["age"].quantile(0.50))
print(df["age"].quantile(0.75))
print(df["G3"].describe())
print(df["absences"].describe())
numeric_df = df.select_dtypes(include=['int64','float64'])
corr=numeric_df.corr()
print(corr["G3"].sort_values(ascending=False))

print(df.duplicated().sum())

plt.figure(figsize=(10,8))
sns.heatmap(corr,annot=True)
plt.show()

plt.savefig("results/correlation_heatmap.png")

df["age"].hist()
plt.show()

sns.boxplot(y=df["absences"])
plt.show()
df["absences"].hist()
plt.xlabel("Number of Absences")
plt.ylabel("Number of Students")
plt.show()
print(df.dtypes)