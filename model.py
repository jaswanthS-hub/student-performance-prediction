import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import joblib

df=pd.read_csv("processed_student_data.csv")

print(df.shape)

#drop(column_name, axis= 0 or 1) where 0 refers rows and 1 refers column
x=df.drop("G3",axis=1)
y=df["G3"]

print("after dropping G3")
print(x.shape)
print(y.shape)

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

print(x_train.shape)
print(x_test.shape)
print(y_train.shape)
print(y_test.shape)

# training using linear regression

model = LinearRegression()
model.fit(x_train, y_train)
print(model)

# prediction 
y_pred = model.predict(x_test)
print(y_pred[:10])

'''[ 4.30248076  8.85144457  0.95664472  5.51663776  5.9665874   9.39359394
 15.5417208   4.79565834  4.43163301  9.66808323]
MAE= 1.1262309559063286
R2= 0.8486419330541051'''

#evaluate

mae = mean_absolute_error(y_test,y_pred)
r2 = r2_score(y_test,y_pred)

print("MAE_LR=",mae)
print("R2_LR=",r2)



#decision tree regressor

dt = DecisionTreeRegressor(random_state=42)
dt.fit(x_train, y_train)
y_pred =dt.predict(x_test)

mae_dtr=mean_absolute_error(y_test,y_pred)
r2_dtr=r2_score(y_test,y_pred)

print("MAE_DTR",mae_dtr)
print("R2_DTR:",r2_dtr)

#RANDOM FOREST REGRESSOR

rf=RandomForestRegressor(random_state=42)
rf.fit(x_train,y_train)

y_pred=rf.predict(x_test)

mae_rf=mean_absolute_error(y_test,y_pred)
r2_rf=r2_score(y_test,y_pred)

print("MAE_RF:",mae_rf)
print("R2_RF:",r2_rf)  

#best is random forest

#Its best models visualization report 

importance = pd.Series(rf.feature_importances_,index=x.columns)
importance = importance.sort_values(ascending=False)

print(importance.head(10))

'''importance.plot(kind='bar')
plt.title("Feature Importance")
plt.show()
plt.savefig("results/rf_feature_importance.png")'''
#actual v predicted

plt.scatter(y_test,y_pred)
plt.xlabel("Actual G3")
plt.ylabel("Predicted G3")
plt.title("actual v predicted")
plt.show()

#Joblib to save best model
joblib.dump(rf,"student_performance_model.pkl")

#joblib to store model so can use it without training again 
#model = joblib.load("student_model.joblib") is used to reload from disk 
