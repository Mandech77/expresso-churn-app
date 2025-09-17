import streamlit as st
import pandas as pd
import joblib

# ---- Load model and encoders ----
model = joblib.load(r"C:\Users\Administrator\Desktop\Expresso churn\model.pkl")
encoders = joblib.load(r"C:\Users\Administrator\Desktop\Expresso churn\encoders.pkl")

# ---- App title ----
st.title("📱 Expresso Churn Prediction")
st.write("Enter client details to predict churn probability:")

# ---- Input fields ----
# Replace these with the actual features used by your model
tenure = st.number_input("Tenure (months)", min_value=0)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0)
total_charges = st.number_input("Total Charges", min_value=0.0)

# Example categorical features
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])

# ---- Prepare input DataFrame ----
input_dict = {
    "Tenure": [tenure],
    "MonthlyCharges": [monthly_charges],
    "TotalCharges": [total_charges],
    "Contract": [contract],
    "PaymentMethod": [payment_method]
}

input_df = pd.DataFrame(input_dict)

# ---- Apply encoders if your model requires them ----
# Example: uncomment and adjust
# for col, encoder in encoders.items():
#     input_df[col] = encoder.transform(input_df[col])

# ---- Prediction ----
if st.button("Predict Churn"):
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)[0][1]  # probability of churn

    st.write(f"**Churn probability:** {prediction_proba:.2%}")
    if prediction[0] == 1:
        st.warning("⚠️ This client is likely to churn!")
    else:
        st.success("✅ This client is NOT likely to churn!")
