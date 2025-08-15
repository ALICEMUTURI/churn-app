import streamlit as st
import pandas as pd
import pickle
import os

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊")

# load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_pickle.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

st.title("Customer Churn Prediction App")
st.caption("Telco churn model trained on 7 features to match this form")

# inputs
gender = st.selectbox("Gender", ["Male", "Female"])
senior_citizen = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
total_charges = st.number_input("Total Charges", min_value=0.0, value=1000.0)

if st.button("Predict"):
    # same mappings as training
    gender_map = {"Female": 0, "Male": 1}
    yesno_map = {"No": 0, "Yes": 1}

    input_df = pd.DataFrame({
        "gender": [gender_map[gender]],
        "SeniorCitizen": [senior_citizen],
        "Partner": [yesno_map[partner]],
        "Dependents": [yesno_map[dependents]],
        "tenure": [tenure],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]
    })

    pred = model.predict(input_df)[0]
    st.success(f"Prediction: {'Churn' if pred == 1 else 'No Churn'}")
