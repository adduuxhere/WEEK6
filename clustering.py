
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("dataset/cleaned_student_data.csv")

# Select clustering features
X = df[["studytime", "absences", "G3"]].copy()

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply K-Means
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

# Cluster summary
print("K-MEANS CLUSTER RESULTS")
print("-----------------------")

print("\nNumber of students in each cluster:")
print(df["Cluster"].value_counts().sort_index())

print("\nCluster Average Analysis:")
print(df.groupby("Cluster")[
    ["studytime", "absences", "G3"]
].mean().round(2))

# Save clustered dataset
df.to_csv("dataset/student_clusters.csv", index=False)

# Visualization
plt.figure(figsize=(8, 6))

plt.scatter(
    df["studytime"],
    df["G3"],
    c=df["Cluster"],
    cmap="viridis",
    s=50
)

plt.xlabel("Study Time")
plt.ylabel("Final Grade (G3)")
plt.title("Student Performance - K-Means Clustering")
plt.colorbar(label="Cluster")
plt.tight_layout()

plt.savefig("visualizations/student_clusters.png")
plt.show()

print("\nK-MEANS CLUSTERING COMPLETED!")
print("Clustered dataset saved successfully!")
