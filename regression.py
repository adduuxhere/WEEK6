
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

# Load dataset
df = pd.read_csv("dataset/cleaned_student_data.csv")

# Select features and target
X = df.drop("G3", axis=1)
X = pd.get_dummies(X, drop_first=True)
y = df["G3"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("REGRESSION MODEL RESULTS")
print("------------------------")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/student_regression_model.pkl")
joblib.dump(X.columns.tolist(), "models/regression_features.pkl")

# Actual vs predicted graph
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")
plt.title("Actual vs Predicted Student Grades")
plt.savefig("visualizations/regression_results.png")
plt.show()

print("\nMODEL TRAINED AND SAVED SUCCESSFULLY!")
