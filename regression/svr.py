# Importing the libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Importing the dataset 
dataset = pd.read_csv('Position_Salaries.csv')
X = dataset.iloc[:, 1:-1].values
y = dataset.iloc[:, -1].values

# Printing the original X and y 
print(X)
print(y)
y = y.reshape(-1,1)


# Feature Scaling of X and y
from sklearn.preprocessing import StandardScaler
sc_x = StandardScaler()
sc_y = StandardScaler()
X = sc_x.fit_transform(X)
y = sc_y.fit_transform(y)

# Printing the X and y after features Scaling
print(X)
print(y)
# Training the model svr
from sklearn.svm import SVR
regressor = SVR(kernel = 'rbf', C = 100, epsilon = 0.1)
regressor.fit(X, y.ravel())

# Predicting the value of salary if experinced year is 6.5 years
sc_y.inverse_transform(regressor.predict(sc_x.transform([[6.5]])).reshape (-1,1))

# Visualising the svr results
plt.scatter(sc_x.inverse_transform(X), sc_y.inverse_transform(y), color = 'red')
plt.plot(sc_x.inverse_transform(X), sc_y.inverse_transform(regressor.predict(X).reshape(-1,1)), color = 'orange')
plt.title('Position vs Salaries')
plt.xlabel('Position')
plt.ylabel('Salaries')
plt.show()