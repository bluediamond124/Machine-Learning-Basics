# import libraries
from scipy.stats import scoreatpercentile
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
# loading the dataset
data=load_iris()
x=data.data
y=data.target
# splitting dataset
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.3,random_state=99)
# define the model
clf=DecisionTreeClassifier(random_state=1)
# train the model
clf.fit(x_train,y_train)
# Make predictions
y_pred=clf.predict(x_test)
accuracy=accuracy_score(y_test,y_pred)
print(f'Accuracy:{accuracy}')
# Hyperparameterization
from sklearn.model_selection import GridSearchCV
param_grid={
    'max_depth':range(1,10,1),
    'min_samples_leaf':range(1,20,2),
    'min_samples_split':range(2,20,2),
    'criterion':['entropy','gini']
}
tree=DecisionTreeClassifier(random_state=1)
grid_search=GridSearchCV(estimator=tree,param_grid=param_grid,cv=5,verbose=True)
grid_search.fit(x_train,y_train)
print("best accuracy:",grid_search.best_score_)
print(grid_search.best_estimator_)
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

tree_clf=grid_search.best_estimator_
plt.figure(figsize=(18,15))
plot_tree(tree_clf,filled=True,feature_names=data.feature_names,class_names=data.target_names)
plt.show()