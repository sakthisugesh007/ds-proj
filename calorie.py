# ----------------------------------------------
# Calorie Burn Prediction using Linear Regression
# Single File ML Code
# ----------------------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ----------------------------------------------
# STEP 1: Load dataset
# ----------------------------------------------
# Sample dataset creation (remove this when using your own CSV)
data = {
    "Age": [25, 32, 40, 28, 50, 22, 35, 45],
    "Weight": [70, 80, 68, 75, 85, 60, 78, 90],
    "Duration": [30, 45, 20, 60, 50, 25, 40, 55],
    "HeartRate": [100, 110, 95, 130, 120, 105, 115, 140],
    "BodyTemp": [98.0, 99.1, 98.5, 100.2, 99.5, 97.8, 98.9, 101.0],
    "Calories": [250, 340, 180, 420, 390, 200, 310, 450]
}

df = pd.DataFrame(data)

# If you have your own dataset, use:
# df = pd.read_csv("calories.csv")

# ----------------------------------------------
# STEP 2: Split features and target
# ----------------------------------------------
X = df[["Age", "Weight", "Duration", "HeartRate", "BodyTemp"]]
y = df["Calories"]

# ----------------------------------------------
# STEP 3: Train-test split
# ----------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------------
# STEP 4: Train the model
# ----------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ----------------------------------------------
# STEP 5: Predict on test data
# ----------------------------------------------
predictions = model.predict(X_test)

# ----------------------------------------------
# STEP 6: Evaluate
# ----------------------------------------------
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("Mean Squared Error:", mse)
print("R² Score:", r2)

# ----------------------------------------------
# STEP 7: Predict new value
# ----------------------------------------------
sample = [[30, 72, 40, 120, 98.7]]  # Age, Weight, Duration, HR, Temp
result = model.predict(sample)
print("Predicted Calories Burned:", result[0])
