from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
# binomial Logistic Regression
x,y=load_breast_cancer(return_X_y=True)
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=23)
clf=LogisticRegression(max_iter=1000,random_state=0)
clf.fit(x_train,y_train)
acc=accuracy_score(y_test,clf.predict(x_test))*100
print(f"Logistic Regression model Accuracy:{acc:.2f}%")
