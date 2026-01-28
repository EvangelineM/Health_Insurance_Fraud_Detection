import streamlit as st
import pandas as pd
import joblib
import os
from datetime import date
import shap
import matplotlib.pyplot as plt

# -----------------------------
# 🎯 Load trained model
# -----------------------------
MODEL_PATH = "./model/model.pkl"
PROVIDER_AVG_PATH = "./model/providers.csv"

model = joblib.load(MODEL_PATH)

# Load provider average claim data
if os.path.exists(PROVIDER_AVG_PATH):
    provider_avg_df = pd.read_csv(PROVIDER_AVG_PATH)
    # ensure numeric
    provider_avg_df["AvgClaimAmt"] = pd.to_numeric(provider_avg_df["AvgClaimAmt"], errors="coerce")
    avg_map = provider_avg_df.set_index("Provider")["AvgClaimAmt"].to_dict()
    global_avg = provider_avg_df["AvgClaimAmt"].mean()
else:
    avg_map = {}
    global_avg = 3000  # fallback value

# -----------------------------
# 🧭 Streamlit UI Setup
# -----------------------------
st.set_page_config(page_title="Health Insurance Fraud Detector", page_icon="🩺", layout="centered")

st.title("🩺 Health Insurance Fraud Detection System")
st.write("An AI-based system to identify **fraudulent health insurance claims** using provider and beneficiary patterns.")
st.markdown("---")

# =====================================================
# 🧍 SINGLE CLAIM PREDICTION + XAI
# =====================================================
with st.form("single_form"):
    st.subheader("Enter Claim Details")

    col1, col2 = st.columns(2)
    with col1:
        provider_id = st.text_input("Provider ID", "P10001")
        claim_amount = st.number_input("Claim Amount Reimbursed ($)", min_value=0.0, value=3000.0)
        claim_duration = st.number_input("Claim Duration (days)", min_value=0, value=5)
    with col2:
        claim_date = st.date_input("Claim Date", value=date.today())
        age = st.number_input("Patient Age", min_value=0, max_value=120, value=65)

    submitted = st.form_submit_button("🔮 Predict Fraud Risk")

if submitted:
    # Extract date-based features
    claim_month = claim_date.month
    claim_weekday = claim_date.weekday()

    # Compute claim ratio automatically
    if provider_id in avg_map and avg_map[provider_id] not in [None, 0]:
        claim_ratio = claim_amount / avg_map[provider_id]
    else:
        claim_ratio = claim_amount / global_avg

    # Prepare input data
    input_data = pd.DataFrame([{
        "InscClaimAmtReimbursed": claim_amount,
        "ClaimDuration": claim_duration,
        "ClaimAmountToAvgRatio": claim_ratio,
        "ClaimMonth": claim_month,
        "ClaimWeekday": claim_weekday,
        "Age": age
    }])

    # Predict
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[:, 1][0]

    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ This claim is likely **FRAUDULENT** (Confidence: {probability*100:.2f}%)")
    else:
        st.success(f"✅ This claim is likely **LEGITIMATE** (Confidence: {(1-probability)*100:.2f}%)")

    progress_value = probability if prediction == 1 else 1 - probability
    progress_value = max(0.0, min(1.0, float(progress_value)))
    st.progress(progress_value)
