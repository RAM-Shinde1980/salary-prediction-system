import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load cleaned dataset
df = pd.read_csv("cleaned_salary_data.csv")

# Convert Gender column into numbers
df["Gender"] = df["Gender"].map({
    "Male": 0,
    "Female": 1
})

# Convert Education Level into numbers
df["Education Level"] = df["Education Level"].map({
    "Bachelor's": 0,
    "Master's": 1,
    "PhD": 2
})
df = df.drop(columns=["Job Title"])
# Show dataset
print(df.head())

# Input features
X = df[[
    "Age",
    "Gender",
    "Education Level",
    "Years of Experience"
]]

# Output target
y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# Train model
model = LinearRegression()

model.fit(X_train, y_train)

joblib.dump(model, "salary_model.pkl")

# Predict on test set
y_pred = model.predict(X_test)

#Analyze results

mae = mean_absolute_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("\nMean Absolute Error:")
print(mae)

print("\nR2 Score:")
print(r2)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Absolute Error: {mae:.2f}")
print(f"R^2 Score: {r2:.2f}")



print("\n--- Salary Prediction System ---")

# User input
age = float(input("Enter Age: "))

gender = input("Enter Gender (Male/Female): ")

education = input(
    "Enter Education (Bachelor's/Master's/PhD): "
)

experience = float(
    input("Enter Years of Experience: ")
)

# Convert gender into number
if gender == "Male":
    gender = 0
else:
    gender = 1

# Convert education into number
if education == "Bachelor's":
    education = 0

elif education == "Master's":
    education = 1

else:
    education = 2

# Create input data
user_data = [[
    age,
    gender,
    education,
    experience
]]

# Predict salary
predicted_salary = model.predict(user_data)

print("\nPredicted Salary:")
print(round(predicted_salary[0], 2))


