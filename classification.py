
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import joblib
import os

# Load dataset
df = pd.read_csv("dataset/cleaned_student_data.csv")

# Create Pass/Fail target
df["result"] = (df["G3"] >= 10).astype(int)

# Remove original final grade from features
X = df.drop(["G3", "result"], axis=1)
X = pd.get_dummies(X, drop_first=True)
y = df["result"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("CLASSIFICATION RESULTS")
print("----------------------")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model and features
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/student_classification_model.pkl")
joblib.dump(X.columns.tolist(), "models/classification_features.pkl")

print("\nCLASSIFICATION MODEL SAVED SUCCESSFULLY!")
