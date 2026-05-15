import pandas as pd

# Load dataset
df = pd.read_csv("salary_data.csv")

# Fill numeric missing values
df["Age"] = df["Age"].fillna(df["Age"].mean())

df["Years of Experience"] = df["Years of Experience"].fillna(
    df["Years of Experience"].mean()
)

df["Salary"] = df["Salary"].fillna(df["Salary"].mean())

# Fill text missing values
df["Gender"] = df["Gender"].fillna(
    df["Gender"].mode()[0]
)

df["Education Level"] = df["Education Level"].fillna(
    df["Education Level"].mode()[0]
)

df["Job Title"] = df["Job Title"].fillna(
    df["Job Title"].mode()[0]
)

# Check missing values again
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("cleaned_salary_data.csv", index=False)

print("\nDataset cleaned successfully!")