
"""
Importing Dependencies
"""

import numpy as np
import pandas as pd
from pathlib import Path
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

"""Data Collection and Data Processing

"""

# Loading a dataset to pandas dataframe
data_path = Path(__file__).resolve().parent / 'Copy of sonar data.csv'
sonar_data = pd.read_csv(data_path, header=None)

#First five rows
sonar_data.head()

# Number of rows and columsns
sonar_data.shape

# Describe - Statistical measures of the dataa
sonar_data.describe()

sonar_data.value_counts(60)

sonar_data.groupby(60).mean()

# Separating data and labels
X = sonar_data.drop(columns=60)
Y = sonar_data[60]

print(X)

print(Y)

"""Training and Test data"""

x_train , x_test , y_train , y_test = train_test_split(X , Y , test_size=0.1 , stratify=Y , random_state=1)

print(X.shape , x_train.shape , x_train.shape)

print(Y.shape , y_train.shape , y_test.shape)

"""Model Training --> Logistic Regression model"""

model = LogisticRegression()

print(x_train)

print(y_train)

#training the Logistic Regression model with training data
model.fit(x_train , y_train)

# Save the trained model for the Streamlit frontend
model_path = Path(__file__).resolve().parent / 'rock_vs_mine_model.pkl'
with open(model_path, 'wb') as model_file:
    pickle.dump(model, model_file)
print(f'Model saved to {model_path}')

# Accuracy on training data
x_train_prediction = model.predict(x_train)
training_data_acccuracy = accuracy_score(x_train_prediction,y_train)

print('Accuracy on training data',training_data_acccuracy)

# Accuracy on test data
x_test_prediction = model.predict(x_test)
test_data_acccuracy = accuracy_score(x_test_prediction,y_test)

print('Accuracy on test data',test_data_acccuracy)

"""Making a Predictive System"""

# Changing the input_data  to a numpy array
input_data=(0.0094, 0.0333, 0.0306, 0.0376, 0.1296, 0.1795, 0.1909, 0.1692, 0.187, 0.1725,
    0.2228, 0.3106, 0.4144, 0.5157, 0.5369, 0.5107, 0.6441, 0.7326, 0.8164, 0.8856,
    0.9891, 1, 0.875, 0.8631, 0.9074, 0.8674, 0.775, 0.66, 0.5615, 0.4016,
    0.2331, 0.1164, 0.1095, 0.0431, 0.0619, 0.1956, 0.212, 0.3242, 0.4102, 0.2939,
    0.1911, 0.1702, 0.101, 0.1512, 0.1427, 0.1097, 0.1173, 0.0972, 0.0703, 0.0281,
    0.0216, 0.0153, 0.0112, 0.0241, 0.0164, 0.0055, 0.0078, 0.0055, 0.0091, 0.0067)

input_data_as_numpy_array= np.array(input_data)

# Reshape the np array as we are predicting for one instance
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

prediction = model.predict(input_data_reshaped)

if(prediction[0]=='R'):
  print('Rock')
else:
  print('Mine')

