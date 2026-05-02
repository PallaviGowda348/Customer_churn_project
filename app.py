import streamlit as st
import numpy as np
import pickle

# Load model
model = pickle.load(open("model/model.pkl", "rb"))

st.title("📊 Customer Churn Prediction")

# Inputs
age = st.number_input("Age", 18, 80)
balance = st.number_input("Balance", 0, 100000)
tenure = st.number_input("Tenure (years)", 0, 20)
products = st.number_input("Number of Products", 1, 5)
card = st.selectbox("Has Credit Card", ["Yes", "No"])
active = st.selectbox("Active Member", ["Yes", "No"])

# Encode
card_enc = 1 if card == "Yes" else 0
active_enc = 1 if active == "Yes" else 0

# Predict
if st.button("Predict"):
    data = np.array([[age, balance, tenure, products, card_enc, active_enc]])
    result = model.predict(data)

    if result[0] == 1:
        st.error("⚠ Customer will leave (Churn)")
    else:
        st.success("✅ Customer will stay")