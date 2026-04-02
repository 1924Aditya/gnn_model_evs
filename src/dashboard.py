import streamlit as st
import requests

st.title("💳 Fraud Detection Dashboard")

st.subheader("Enter Transaction Details")

txn = {
    "transaction_id": st.text_input("Transaction ID", "TXN_UI_1"),
    "user_id": st.text_input("User ID", "michelle89"),
    "merchant_id": st.text_input("Merchant ID"),
    "device_id": st.text_input("Device ID"),

    "amount": st.number_input("Amount", value=5000),
    "session_duration": st.number_input("Session Duration", value=120),
    "authentication_attempts": st.number_input("Auth Attempts", value=1),
    "transaction_velocity": st.number_input("Transaction Velocity", value=2),
    "failed_transaction_count": st.number_input("Failed Transactions", value=0),
    "otp_request_frequency": st.number_input("OTP Frequency", value=1),
    "unusual_device_flag": st.selectbox("Unusual Device", [0, 1]),
    "unusual_ip_flag": st.selectbox("Unusual IP", [0, 1]),
    "unusual_location_flag": st.selectbox("Unusual Location", [0, 1]),
    "unusual_transaction_amount_flag": st.selectbox("Unusual Amount", [0, 1])
}

if st.button("Check Fraud"):

    response = requests.post(
        "http://127.0.0.1:8000/transaction",
        json=txn
    )

    result = response.json()

    st.subheader("Result")

    score = result["fraud_score"]
    decision = result["decision"]

    st.write(f"Fraud Score: {score:.3f}")

    if decision == "BLOCK":
        st.error(f"Decision: {decision}")
    elif decision == "MONITOR":
        st.warning(f"Decision: {decision}")
    else:
        st.success(f"Decision: {decision}")

    st.subheader("Reasons")
    for r in result["reasons"]:
        st.write(f"- {r}")