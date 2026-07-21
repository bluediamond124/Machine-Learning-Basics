import numpy as np
def sigmoid(z):
    return 1/(1+np.exp(-z))
def log_loss(y_true,y_pred,eps=1e-15):
    y_pred=np.clip(y_pred,eps,1-eps)
    m=y_true.shape[0]
    return -np.mean(y_true*np.log(y_pred)+(1-y_true)*np.log(1-y_pred))
x=np.array([.2,.4,.6])
y=np.array([0,1,1])
theta=.5
z=x*theta
y_pred=sigmoid(z)
print("Predicted Probabilites:",y_pred)
print("Log Loss Value:",log_loss(y,y_pred))