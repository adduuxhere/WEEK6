
import pandas as pd

# Load original dataset
df = pd.read_csv("dataset/student-mat.csv", sep=";")

print("ORIGINAL DATASET SHAPE:")
print(df.shape)

# Check duplicate records
print("\nDUPLICATE RECORDS:")
print(df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum().sum())

# Check data types
print("\nDATA TYPES:")
print(df.dtypes)

# Check final grades
print("\nFINAL GRADE SUMMARY:")
print(df["G3"].describe())

# Save cleaned dataset
df.to_csv("dataset/cleaned_student_data.csv", index=False)

print("\nCLEANING COMPLETED SUCCESSFULLY!")
print("Cleaned dataset shape:", df.shape)
print("Cleaned file saved successfully!")
