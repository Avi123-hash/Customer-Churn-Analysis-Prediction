import joblib
import pandas as pd
import numpy as np
import streamlit as st

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📈", layout="wide")
st.title("📈 Telco Churn Predictor")
st.write("Enter customer details below to predict churn risk.")

def add_features(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    # Tenure Buckets (new vs established customers)
    d["Tenure_group"] = pd.cut(
        d["tenure"], bins=[-1, 12, 36, 72], labels=["0-1yr", "1-3yrs", "3+yrs"]
    ).astype(str)

    addon_cols = [
        "PhoneService", "MultipleLines", "InternetService",
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    d["active_addons"] = (d[addon_cols] == "Yes").sum(axis=1)

    # Average spend per month relative to tenure
    d["avg_monthly_from_total"] = np.where(
        d["tenure"] > 0,
        d["TotalCharges"] / d["tenure"].clip(lower=1),
        0.0
    )
    return d

@st.cache_resource
def load_model():
    return joblib.load("Churn_model.pkl")

model = load_model()

with st.form("churn_prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Customer Profile")
        gender = st.selectbox("Gender", ["Female", "Male"])
        seniorcitizen_label = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)
        st.subheader("3. Contract & Billing")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperlessbilling = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)"
                    ]
                )
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=150.0, value=70.0)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=840.0)
        """<style></style>"""
    with col2:
        st.subheader("2. Subscribed Services")
        
        phoneservice = st.selectbox("Phone Service", ["Yes", "No"])
        multiplelines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    
    submitted = st.form_submit_button("Predict Churn", use_container_width=True)

if submitted:

    input_row = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": seniorcitizen_label,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phoneservice,
        "MultipleLines": multiplelines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperlessbilling,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }])

    X_input = add_features(input_row)
    prob = float(model.predict_proba(X_input)[0][1])


    st.divider()
    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.metric("Churn Probability", f"{prob:.1%}")
    with res_col2:
        if prob >= 0.5:
            st.error("🚨 **High Risk**: High probability of customer churn.")
        else:
            st.success("✅ **Low Risk**: High probability of customer retention.")
