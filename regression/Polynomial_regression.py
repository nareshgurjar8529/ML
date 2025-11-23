# Importing the liraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# importing the Dataset
dataset = pd.read_csv('Position_Salaries.csv')
X = dataset.iloc[:, 1:-1].values
y = dataset.iloc[:, -1].values

#Training the model on Linear regression
from sklearn.linear_model import LinearRegression
le_reg1 = LinearRegression()
le_reg1.fit(X, y)

# Training the whole model on Polynomial Regression
from sklearn.preprocessing import PolynomialFeatures
poly_reg = PolynomialFeatures(degree = 4)
X_poly = poly_reg.fit_transform(X)
le_reg2 = LinearRegression()
le_reg2.fit(X_poly, y)

# Visualising the Linear model
plt.scatter(X, y, color = 'red')
plt.plot(X, le_reg1.predict(X), color = 'orange')
plt.title('Linear Model')
plt.xlabel('Position')
plt.ylabel('Salaries')
plt.show()

# Visualising the polynomial Model
plt.scatter(X, y, color = 'red')
plt.plot(X, le_reg2.predict(X_poly), color = 'orange')
plt.title('Polynomial Model')
plt.xlabel('Position')
plt.ylabel('Salaries')
plt.show()


le_reg1.predict([[6.5]])
le_reg2.predict(poly_reg.transform([[6.5]]))
