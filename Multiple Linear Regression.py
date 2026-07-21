import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.datasets import fetch_california_housing

california_housing=fetch_california_housing()
x=pd.DataFrame(california_housing.data,columns=california_housing.feature_names)
y=pd.Series(california_housing.target)
X=x[['MedInc','AveRoom']]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(x_train,y_train)
print("intercept:", model.intercept_)
print("coefficients:", model.coef_)
y_pred=model.predict(x_test)
fig=plt.figure(figsize=(10,7))
ax=fig.add_subplot(111,projection='3d')
ax.scatter(x_test['Medinc'],x_test['AveRoom'],y_test,color='blue',label='Actual Data')
x1_range=np.linspace(x_test['Medinc'].min(),x_test['medinc'].max(),100)
x2_range=np.linspace(x_test['AveRoom'].min(),x_test['Averoom'].max(),100)
x1,x2=np.meshgrid(x1_range,x2_range)
z=model.predict(np.c_[x1.ravel(),x2.ravel()]).reshape(x1.shape)
ax.plot_surface(x1,x2,z,color='red',alpha=0.5,rstride=100,cstride=100)
ax.set_xlabel('Median Income')
ax.set_ylabel('Average Income')
ax.set_zlabel('House Price')
ax.set_title('Multiple Linear Regression Best Fit Line (3D)')
plt.show()