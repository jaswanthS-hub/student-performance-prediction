import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

df=pd.read_csv("processed_student_data.csv")
print(df.shape)

a=df.drop(["G3","G2"],axis=1)
b = df["G3"]


print(a.shape)
print(b.shape)

#train
a_train,a_test,b_train,b_test = train_test_split(a,b,test_size=0.2,random_state=49)

#linear regression{

lr =LinearRegression()
lr =lr.fit(a_train,b_train)
print(lr)

#prediction
b_pred=lr.predict(a_test)
print(b_pred[:5])

#evaluate

mae_lr =mean_absolute_error(b_pred,b_test)
r2_lr=r2_score(b_pred,b_test)

print(mae_lr)
print(r2_lr)

#}

#decisiontreeresgression

dt=DecisionTreeRegressor(random_state=49)
dt=dt.fit(a_train,b_train)

#prediction
b_pred=dt.predict(a_test)

#evalutate
mae_dt =mean_absolute_error(b_pred,b_test)
r2_dt=r2_score(b_pred,b_test)

print(mae_dt)
print(r2_dt)

#randomforestregression

rf=RandomForestRegressor(random_state=49)
rf=rf.fit(a_train,b_train)

#prediction
b_pred=rf.predict(a_test)

#evalutate
mae_rf =mean_absolute_error(b_pred,b_test)
r2_rf=r2_score(b_pred,b_test)

print(mae_rf)
print(r2_rf)

#visualization of best (linear regression)

importance = pd.Series(lr.coef_, index=a.columns)
importance_abs = importance.abs()
importance=importance.sort_values(ascending=False)
print("Linear regression coefficients by target:")
print(importance)
print("\nAbsolute coefficient magnitudes:")
print(importance_abs)

importance_abs.plot(kind="bar")
plt.title("values")
plt.show()

#actual v predicted
plt.scatter(b_pred,b_test)
plt.xlabel("Actual G3")
plt.ylabel("Predicted G3")
plt.title("actual v predicted")
plt.legend()
plt.show()

models = ["With G2", "Without G2", "Without G1&G2"]
r2 = [0.876, 0.679, -2.791]

plt.figure(figsize=(8,5))
plt.bar(models, r2)
plt.ylabel("R² Score")
plt.title("Impact of Removing Previous Grades")
plt.show()
