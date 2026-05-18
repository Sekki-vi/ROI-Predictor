import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import copy, math
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
np.set_printoptions(precision=2) #reduce display precision on numpy arrays

df = pd.read_csv('/Users/kenyonjones/Documents/Things that were on my desktop/PyCharm/Data Science/Renovation ROI Predictor/Arizona_Housing_Data.csv')

df["location"] = ((df["Price per Sqft"] - 100) // 100 + 1).astype(int)

"""# Testing Correlation of Features with Price"""

filtered_df = df
filtered_df = filtered_df.drop(columns=['lot_acres'])
filtered_df = filtered_df.drop(columns=['latitude', 'longitude', 'zipcode'])
filtered_df['age'] = 2019 - filtered_df['year_built']
filtered_df = filtered_df.drop(columns=['year_built', 'Price per Sqft', 'kitchen_features', 'floor_covering', 'garage'])
filtered_df = filtered_df[filtered_df['fireplaces'] != 8]
filtered_df = filtered_df[filtered_df['fireplaces'] < 15]
filtered_df = filtered_df[filtered_df['sold_price'] < 4000000]
filtered_df = filtered_df[filtered_df['sqrt_ft'] < 12800]
filtered_df = filtered_df[filtered_df['taxes'] > 0]
filtered_df = filtered_df[filtered_df['bathrooms'] < 10]
filtered_df = filtered_df[filtered_df['sold_price'] != 425000]

corr = filtered_df.corr(numeric_only=True)
corrdf = df.corr(numeric_only=True)

plt.figure(figsize=(12,10))

sns.heatmap(corrdf, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Feature correlation Matrix')
plt.show()

plt.figure(figsize=(12,10))

sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Feature correlation Matrix')
plt.show()

sns.scatterplot(x=filtered_df['location'], y=df['sold_price'])

filtered_df.info()

"""# Parsing the Data"""

X = filtered_df[['location', 'taxes', 'sqrt_ft', 'fireplaces' ,'bathrooms', 'age']]
X2 = filtered_df[['location', 'fireplaces', 'bathrooms', 'bedrooms', 'age']]

y = filtered_df['sold_price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, shuffle=True)

X_train2, X_test2, y_train2, y_test2 = train_test_split(X2, y, test_size=0.2, random_state=0, shuffle=True)

scaler = StandardScaler()
scaler2 = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train_scaled2 = scaler2.fit_transform(X_train2)
X_test_scaled2 = scaler2.transform(X_test2)

y_train = y_train.to_numpy()

y_test = y_test.to_numpy()

y_train2 = y_train2.to_numpy()

y_test2 = y_test2.to_numpy()

"""# Linear Regression for Price Prediction"""

b_init = 0
w_init = np.zeros(X.shape[1])

def compute_cost(X, y, w, b):

  m = X.shape[0]
  cost = 0.0

  for i in range(m):
    f_wb_i = np.dot(X[i], w) + b
    cost = cost + (f_wb_i - y[i]) ** 2
  cost = cost / (2 * m)
  return cost

cost = compute_cost(X_train_scaled, y_train, w_init, b_init)
cost

def compute_gradient(X, y, w, b):

  m , n = X.shape
  dj_dw = np.zeros((n,))
  dj_db = 0

  for i in range(m):
    err = (np.dot(X[i], w) + b) - y[i]
    for j in range(n):
      dj_dw[j] = dj_dw[j] + err * X[i, j]
    dj_db = dj_db + err
  dj_dw = dj_dw / m
  dj_db = dj_db / m

  return dj_db, dj_dw

tmp_dj_db, tmp_dj_dw = compute_gradient(X_train_scaled, y_train, w_init, b_init)

def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, eta, epochs):

  J_history = []
  w = copy.deepcopy(w_in)
  b = b_in

  for i in range(epochs):
    dj_db, dj_dw = gradient_function(X, y, w, b)

    w = w - eta * dj_dw
    b = b - eta * dj_db

    if i < 100000:
      J_history.append(cost_function(X, y, w, b))

    if i%math.ceil(epochs / 10) == 0:
      print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}")

  return w, b, J_history

initial_w = np.zeros_like(w_init)
initial_b = 0

epochs = 1000
eta = 0.01

w_final, b_final, J_hist = gradient_descent(X_train_scaled, y_train, initial_w, initial_b,
                                            compute_cost, compute_gradient, eta, epochs)

print(f"b, w, found by gradient descent: {b_final:0.2f}, {w_final}")
m, _ = X_train.shape

fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=(12, 4))
ax1.plot(J_hist)
ax2.plot(100 + np.arange(len(J_hist[100:])), J_hist[100:])
ax1.set_title("Cost vs. Iteration"); ax2.set_title("Cost vs. Iteration (tail)")
ax1.set_ylabel("Cost")             ; ax2.set_ylabel("Cost")
ax1.set_xlabel("Iteration step")   ; ax2.set_xlabel("Iteration Step")
plt.show()

predictions = []
percentages = []
m = X_test.shape[0]

for i in range(m):
  pred = np.dot(X_test_scaled[i], w_final) + b_final
  actual = y_test[i]

  error = abs(pred - actual)
  percent_error = (error / actual) * 100

  predictions.append(pred)
  percentages.append(percent_error)

  print(f"Sample {i}: {X_test_scaled[i]}")
  print(f"Prediction: {pred:.2f}")
  print(f"Actual: {actual:.2f}")
  print(f"Percent Error: {percent_error:.2f}%")
  print("---------------------")

print(f"Average Error: {np.mean(percentages)}%")

predictions = np.array(predictions)
actuals = y_test

mae = np.mean(np.abs(predictions - actuals))
rmse = np.sqrt(np.mean((predictions - actuals) ** 2))

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

def predict_house_value():
  location = float(input("Location (1-12): "))
  taxes = float(input("Taxes: "))
  sqrt_ft = float(input("Square Feet: "))
  fireplaces = float(input("Fireplaces: "))
  bathrooms = float(input("Bathrooms: "))
  age = float(input("Age: "))

  x_new = np.array([[location, taxes, sqrt_ft, fireplaces, bathrooms, age]])

  x_new_scaled = scaler.transform(x_new)

  prediction = np.dot(x_new_scaled[0], w_final) + b_final

  print(f"Predicted House Value: ${prediction:,.2f}")

predict_house_value()

"""# ROI Predictor"""

b_init = 0
w_init = np.zeros(X2.shape[1])

initial_w = np.zeros_like(w_init)
initial_b = 0

epochs = 1000
eta = 0.01

w_final, b_final, J_hist = gradient_descent(X_train_scaled2, y_train2, initial_w, initial_b,
                                            compute_cost, compute_gradient, eta, epochs)

print(f"b, w, found by gradient descent: {b_final:0.2f}, {w_final}")
m, _ = X_train.shape

features = X_train2.columns

raw_weights = w_final / scaler2.scale_

raw_bias = b_final - np.sum((w_final * scaler2.mean_))

for feature, weight in zip(features, raw_weights):
  print(f"{feature}: ${weight:,.2f} per 1 unit")

print(f"Intercept: ${raw_bias:,.2f}")

def roi_calculator(raw_weights):
  print("Renovation ROI Predictior: ")

  bedrooms_added = float(input("Bedrooms added: "))
  bathrooms_added = float(input("Bathrooms added: "))
  fireplaces_added = float(input("Fireplaces added: "))

  renovation_cost = float(input("Total renovation cost: $"))
  holding_cost = float(input("Holding cost: $"))
  months = float(input("Time held in months: "))

  value_added = (
      bedrooms_added * raw_weights[features.get_loc('bedrooms')] +
      bathrooms_added * raw_weights[features.get_loc('bathrooms')] +
      fireplaces_added * raw_weights[features.get_loc('fireplaces')]
  )

  total_expenses = renovation_cost + holding_cost
  profit = value_added - total_expenses
  roi = (profit / total_expenses) * 100

  annualized_roi = ((1 + roi / 100) ** (12 / months) - 1) * 100

  print(f"\nEstimated value added: ${value_added:,.2f}")
  print(f"Total expenses: ${total_expenses:,.2f}")
  print(f"Estimated profit: ${profit:,.2f}")
  print(f"ROI: {roi:.2f}%")
  print(f"Annualized ROI: {annualized_roi:,.2f}%")

roi_calculator(raw_weights)

