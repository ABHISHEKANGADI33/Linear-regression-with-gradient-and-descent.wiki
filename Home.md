import numpy as np\
import pandas as pd\
import matplotlib.pyplot as plt


Preprocessing Input data\
data = pd.read_csv('Book1.csv')\
X = data.iloc[:, 0]\
Y = data.iloc[:, 1]\
plt.scatter(X, Y)\
plt.show()\
m = 0\
c = 0

L = 0.0001  # The learning Rate\
epochs = 1000  # The number of iterations to perform gradient descent

n = float(len(X)) # Number of elements in X

Performing Gradient Descent \
for i in range(epochs): \
    Y_pred = m*X + c # The current predicted value of Y \
    D_m = (-2/n) * sum(X * (Y - Y_pred)) # Derivative wrt m \
    D_c = (-2/n) * sum(Y - Y_pred)  # Derivative wrt c \
    m = m - L * D_m  # Update m \
    c = c - L * D_c  # Update c \
    
    
print (m, c)\
Making predictions\
Y_pred = m*X + c\

plt.scatter(X, Y) \
plt.plot([min(X), max(X)], [min(Y_pred), max(Y_pred)], color='black')# regression line \
plt.title('linear regression with gradiant and descent',color='green')\
plt.show()
![download](https://github.com/ABHISHEKANGADI33/Linear-regression-with-gradient-and-descent/assets/105427401/fad80c1b-e746-40e7-9843-dea80a813b5a)
0.6892241472335411 2.3849706327585567
![download](https://github.com/ABHISHEKANGADI33/Linear-regression-with-gradient-and-descent/assets/105427401/fd93b3c6-aea4-4e52-af5b-ebdd524dc584)
