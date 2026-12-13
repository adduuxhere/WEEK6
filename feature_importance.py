import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("dataset/cleaned_student_data.csv")

X = df.drop("G3", axis=1)
X = pd.get_dummies(X, drop_first=True)
y = df["G3"]

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("TOP 10 IMPORTANT FEATURES")
print(importance.head(10).round(4))

plt.figure(figsize=(10, 6))
top_features = importance.head(10)

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Top 10 Features Affecting Student Grade")
plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig("visualizations/feature_importance.png")
plt.show()

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")