
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create visualization folder
os.makedirs("visualizations", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_student_data.csv")

sns.set_theme(style="whitegrid")

# 1. Final Grade Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["G3"], bins=10, kde=True)
plt.title("Distribution of Final Student Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")
plt.savefig("visualizations/grade_distribution.png")
plt.show()

# 2. Study Time vs Final Grade
plt.figure(figsize=(8, 5))
sns.boxplot(x="studytime", y="G3", data=df)
plt.title("Study Time vs Final Grade")
plt.xlabel("Weekly Study Time")
plt.ylabel("Final Grade")
plt.savefig("visualizations/studytime_vs_grade.png")
plt.show()

# 3. Gender Distribution
plt.figure(figsize=(7, 5))
sns.countplot(x="sex", data=df)
plt.title("Student Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Number of Students")
plt.savefig("visualizations/gender_distribution.png")
plt.show()

# 4. Age Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["age"], bins=8, kde=True)
plt.title("Student Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Students")
plt.savefig("visualizations/age_distribution.png")
plt.show()

# 5. Correlation Heatmap
plt.figure(figsize=(12, 8))
numeric_df = df.select_dtypes(include="number")
sns.heatmap(numeric_df.corr(), cmap="coolwarm", annot=True, fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("visualizations/correlation_heatmap.png")
plt.show()

# Important statistics
print("\nEDA RESULTS")

print("\nAverage Final Grade:")
print(df["G3"].mean())

print("\nAverage Grade by Study Time:")
print(df.groupby("studytime")["G3"].mean())

print("\nAverage Grade by Gender:")
print(df.groupby("sex")["G3"].mean())

print("\nAge-wise Average Grade:")
print(df.groupby("age")["G3"].mean())

print("\nEDA COMPLETED SUCCESSFULLY!")
