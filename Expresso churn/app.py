import streamlit as st

st.title("📱 Expresso Churn Prediction")

st.write("Hello! This is your first Streamlit app.")
import streamlit as st
import pandas as pd
import joblib

# Load the saved model and encoders
model = joblib.load("model.pkl")
encoders = joblib.load("encoders.pkl")

st.title("📱 Expresso Churn Prediction")
st.write("Enter customer information below to predict churn:")
age = st.number_input("Age", min_value=0, max_value=120, value=30)
gender = st.selectbox("Gender", options=["Male", "Female"])
monthly_spend = st.number_input("Monthly Spend", min_value=0.0, max_value=1000.0, value=50.0)
if st.button("Predict Churn"):
    input_df = pd.DataFrame({
        "Age": [age],
        "Gender": [gender],
        "MonthlySpend": [monthly_spend]
    })

    # Encode categorical features
    for col, encoder in encoders.items():
        input_df[col] = encoder.transform(input_df[col])

    pred = model.predict(input_df)[0]

    if pred == 1:
        st.error("⚠️ This customer is likely to churn.")
    else:
        st.success("✅ This customer is likely to stay.")
