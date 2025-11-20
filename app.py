.import streamlit as st
import cv2
import numpy as np
import joblib
import tensorflow as tf
import pandas as pd

# Load models
fire_smoke_model = tf.keras.models.load_model('models/fire_smoke_model.h5')
gas_model, gas_scaler = joblib.load('models/gas_leak_model.pkl')
water_model = joblib.load('models/water_leak_model.pkl')

st.title("AI-Powered Proactive Hazard Detection System")

# Fire & Smoke Detection
st.header("Fire & Smoke Detection")
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png"])
if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img_resized = cv2.resize(img, (64, 64))
    img_array = np.expand_dims(img_resized, axis=0) / 255.0
    prediction = fire_smoke_model.predict(img_array)
    st.image(img, caption='Uploaded Image', use_column_width=True)
    st.write("Fire Detected" if prediction[0][0] > 0.5 else "No Fire Detected")

# Gas Leak Prediction
st.header("Gas Leak Prediction")
oil_price = st.number_input("Enter Oil Price", format="%.2f")
gas_price = st.number_input("Enter Gas Price", format="%.2f")
oil_production = st.number_input("Enter Oil Production Level", format="%.2f")

if st.button("Predict Gas Leak Risk"):
    features = np.array([[oil_price, gas_price, oil_production]])
    features_scaled = gas_scaler.transform(features)
    prediction = gas_model.predict(features_scaled)
    st.write("High Gas Leak Risk" if prediction[0] else "Low Gas Leak Risk")

# Water Leak Detection
st.header("Water Leak Detection")
pressure = st.number_input("Enter Pressure (bar)", format="%.2f")
flow_rate = st.number_input("Enter Flow Rate (L/s)", format="%.2f")
temperature = st.number_input("Enter Temperature (°C)", format="%.2f")

if st.button("Predict Water Leak"):
    features = np.array([[pressure, flow_rate, temperature]])
    prediction = water_model.predict(features)
    st.write("Water Leak Detected" if prediction[0] else "No Leak Detected")
