import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("classification_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Insurance Agency Performance Prediction")

st.write("This app predicts agency performance based on financial indicators.")

# User inputs
written_premium = st.number_input("Written Premium Amount")
earned_premium = st.number_input("Earned Premium Amount")
incurred_losses = st.number_input("Incurred Losses Amount")
loss_ratio = st.number_input("Loss Ratio")
growth_rate = st.number_input("3-Year Growth Rate")

# Prediction button
if st.button("Predict Performance"):

    input_data = np.array([[
      written_premium,
      earned_premium,
      incurred_losses,
      loss_ratio,
      growth_rate
      ]])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    st.success(f"Predicted Agency Class: {prediction[0]}")