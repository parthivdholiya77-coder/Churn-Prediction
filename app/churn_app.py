import streamlit as st
import pandas as pd 
import numpy as np
import pickle
import os
from utils import feature_engineering


st.set_page_config(page_title="Churn Rate Prediction", page_icon=":bar_chart:", layout="centered")

st.title("📡 Customer Churn Predictor")
st.markdown("Fill in the customer details below to predict whether they are likely to churn.")


MODEL_PATH = 'pipe.pkl'

def load_model():
    return pickle.load(open(MODEL_PATH, 'rb'))

try:
    pipeline = load_model()
    model_loaded = True
except FileNotFoundError:
    st.error("Model file not found. Please ensure the model is in the correct path.")
    model_loaded = False

with st.form("churn_form"):
    st.subheader("Customer Demographics")
    col1, col2 ,col3= st.columns(3)
    with col1:
        gender = st.selectbox("Gender", ['Male', 'Female'])
    with col2:
        senior_citizen = st.selectbox("Senior Citizen", ['Yes', 'No'])  
    with col3:        
        partner = st.selectbox("Partner", ['Yes', 'No'])
    
    col4, col5 = st.columns(2)
    with col4:
        dependents = col4.selectbox("Dependents", ["No", "Yes"])
    with col5:
        tenure = col5.number_input("Tenure (months)", min_value=0, max_value=72, value=12)
    
    st.divider()
    st.subheader("Services Subscribed")
    col6, col7, col8 = st.columns(3)
    with col6:
        phone_service   = col6.selectbox("Phone Service", ["No", "Yes"])
        multiple_lines  = col7.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    with col7:
        internet_service = col7.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security  = col8.selectbox("Online Security", ["No", "Yes", "No internet service"])
    with col8:
        online_backup    = col6.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection= col7.selectbox("Device Protection", ["No", "Yes", "No internet service"])

    col9, col10 = st.columns(2)
    with col9:
        tech_support     = col9.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv     = col10.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    with col10:
        streaming_movies = col9.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    st.divider()
    st.subheader("💳 Account & Billing")
    col11, col12 = st.columns(2)
    with col11:
        contract = col11.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = col12.selectbox("Paperless Billing", ["No", "Yes"])
    with col12:
        payment_method = col12.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )

    col13, col14, col15 = st.columns(3)
    with col13:
        monthly_charges = col13.number_input("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=65.0)
    with col14:
        total_charges = col14.number_input("Total Charges ($)", min_value=0.0, value=float(monthly_charges * tenure))
    with col15:
        threshold = col15.slider("Decision Threshold", 0.10, 0.90, 0.55, 0.05,
                                  help="Lower = more sensitive to churn")

    submitted = st.form_submit_button("🔍 Predict Churn", use_container_width=True)

if submitted and model_loaded:
    input_data = pd.DataFrame([{
        "gender":            gender,
        "SeniorCitizen":     senior_citizen,
        "Partner":           partner,
        "Dependents":        dependents,
        "tenure":            tenure,
        "PhoneService":      phone_service,
        "MultipleLines":     multiple_lines,
        "InternetService":   internet_service,
        "OnlineSecurity":    online_security,
        "OnlineBackup":      online_backup,
        "DeviceProtection":  device_protection,
        "TechSupport":       tech_support,
        "StreamingTV":       streaming_tv,
        "StreamingMovies":   streaming_movies,
        "Contract":          contract,
        "PaperlessBilling":  paperless_billing,
        "PaymentMethod":     payment_method,
        "MonthlyCharges":    monthly_charges,
        "TotalCharges":      total_charges,
    }])

try:
        prob = pipeline.predict_proba(input_data)[:, 1][0]
        prediction = int(prob > threshold)

        st.divider()
        st.subheader("🎯 Prediction Result")

        col_r1, col_r2 = st.columns(2)
        col_r1.metric("Churn Probability", f"{prob:.1%}")
        col_r2.metric("Decision Threshold", f"{threshold:.0%}")

        if prediction == 1:
            st.error("🚨 **High Churn Risk** — This customer is likely to churn.")
        else:
            st.success("✅ **Low Churn Risk** — This customer is likely to stay.")

        # Probability bar
        st.progress(float(prob), text=f"Churn probability: {prob:.1%}")

except Exception as e:
        st.error(f"Prediction error: {e}")




