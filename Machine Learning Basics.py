from sklearn.metrics import mean_absolute_error
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

data=pd.read_excel(r"C:\Users\sjohnson\Downloads\patient_studies.xlsx",sheet_name="Studies")

valid_columns=['Modality','Site','Insurance','Priority']
y=data['Patient Resp ($)']

X=pd.get_dummies(data[valid_columns],columns=valid_columns)
train_X,val_X,train_y,val_y=train_test_split(X,y,test_size=0.2,random_state=0)
model=RandomForestRegressor(random_state=0)
model.fit(train_X,train_y)
MAE=mean_absolute_error(val_y,model.predict(val_X))
print(MAE)