import pandas as pd
from sklearn.preprocessing import LabelEncoder

df=pd.read_csv("student_data.csv")
categorical_col= df.select_dtypes(include=['object','int']).columns

print("before encoding")
print(df.tail())
print(df["G1"].unique())
#Encoding


le=LabelEncoder()
df["age_encoded"]=le.fit_transform(df["age"])
print(df.loc[:, ["age", "age_encoded"]].tail())
for col in categorical_col:
    df[col]=le.fit_transform(df[col])
# Save processed dataset
df.to_csv("processed_student_data.csv", index=False)

print("after encoding")
print(df.tail())
print(df["G1"].unique())

new_df = pd.read_csv("processed_student_data.csv")

print(new_df.head())
print(df.dtypes)