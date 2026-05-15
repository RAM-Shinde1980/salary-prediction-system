import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
# Replace filename if needed

df = pd.read_csv("cleaned_salary_data.csv")

# Encode Gender

df["Gender"] = df["Gender"].map({
    "Male": 0,
    "Female": 1
})

# Encode Education Level

df["Education Level"] = df["Education Level"].map({
    "Bachelor's": 0,
    "Master's": 1,
    "PhD": 2
})

# Remove Job Title

df = df.drop(columns=["Job Title"])

# Features
X = df[[
    "Age",
    "Gender",
    "Education Level",
    "Years of Experience"
]]

# Target
y = df["Salary"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# ---------------- STREAMLIT UI ----------------

st.title("Salary Prediction System")

st.write("Enter employee details to predict salary")

# User Inputs
age = st.number_input("Enter Age", min_value=18, max_value=100)

gender = st.selectbox(
    "Select Gender",
    ["Male", "Female"]
)

education = st.selectbox(
    "Select Education Level",
    ["Bachelor's", "Master's", "PhD"]
)

experience = st.number_input(
    "Enter Years of Experience",
    min_value=0.0,
    max_value=50.0
)

# Convert inputs
if gender == "Male":
    gender = 0
else:
    gender = 1

if education == "Bachelor's":
    education = 0
elif education == "Master's":
    education = 1
else:
    education = 2

# Prediction button
if st.button("Predict Salary"):

    user_data = [[
        age,
        gender,
        education,
        experience
    ]]

    prediction = model.predict(user_data)

    st.success(
        f"Predicted Salary: ₹{round(prediction[0], 2)}"
    )
