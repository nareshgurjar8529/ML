

# Importing the libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#importing the dataset
dataset = pd.read_csv('Data.csv.csv')
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, -1].values

#Train test split of the data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 1)
print(X_train)
print(X_test)
print(y_train)
print(y_test)

#Trainig the model
from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr.fit(X_train, y_train)

#Visulising the training model
plt.scatter(X_train, y_train, color = 'red')
plt.plot(X_train, lr.predict(X_train), color = 'orange')
plt.title('Experince vs Salary of trained model')
plt.xlabel('Experince in years')
plt.ylabel('Salary in $')
plt.show()

#Visualising the predicted model
plt.scatter(X_test, y_test, color = 'red')
plt.plot(X_train, lr.predict(X_train), color = 'orange')
plt.title('Experince vs Salary of the test model')
plt.xlabel('Experince in years')
plt.ylabel('Salary in $')
plt.show()
