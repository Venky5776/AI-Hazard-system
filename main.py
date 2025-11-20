import streamlit as st
import cv2
import numpy as np
import joblib
import tensorflow as tf
import pandas as pd
import threading
import pygame

# Load models
fire_smoke_model = tf.keras.models.load_model('models/fire_smoke_model.h5')
gas_model, gas_scaler = joblib.load('models/gas_leak_model.pkl')
water_model = joblib.load('models/water_leak_model.pkl')

# Initialize pygame mixer for alarm sound
pygame.mixer.init()
alarm_sound = 'alarm.wav'  # Ensure you have an alarm sound file in the same directory

def play_alarm():
    pygame.mixer.music.load(alarm_sound)
    pygame.mixer.music.play()

def stop_alarm():
    pygame.mixer.music.stop()

def fire_smoke_detection():
    cap = cv2.VideoCapture(0)
    stframe = st.empty()
    alarm_triggered = False

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to capture video")
            break

        img_resized = cv2.resize(frame, (64, 64))
        img_array = np.expand_dims(img_resized, axis=0) / 255.0
        prediction = fire_smoke_model.predict(img_array)

        if prediction[0][0] > 0.5:
            label = "Fire Detected"
            color = (0, 0, 255)
            if not alarm_triggered:
                threading.Thread(target=play_alarm).start()
                alarm_triggered = True
        else:
            label = "No Fire Detected"
            color = (0, 255, 0)
            if alarm_triggered:
                stop_alarm()
                alarm_triggered = False

        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        stframe.image(frame, channels="BGR")

    cap.release()
    cv2.destroyAllWindows()

st.title("AI-Powered Proactive Hazard Detection System")

# Overview
st.header("System Overview")
st.markdown("""
The AI-Powered Proactive Hazard Detection System is designed to proactively identify potential hazards, including fire, gas leaks, and water leaks. The system integrates machine learning models to analyze various inputs and provide timely alerts to prevent accidents and ensure safety.
""")

# Existing Features
st.header("Existing Features")
st.markdown("""
1. **Fire & Smoke Detection**: Upload an image to detect the presence of fire or smoke using a Convolutional Neural Network (CNN) model.
2. **Gas Leak Prediction**: Input parameters such as oil price, gas price, and oil production levels to predict the risk of gas leaks using a Random Forest model.
3. **Water Leak Detection**: Enter parameters like pressure, flow rate, and temperature to detect potential water leaks using a Random Forest model.
""")

# Proposed Enhancement
st.header("Proposed Enhancement")
st.markdown("""
**Real-Time Fire & Smoke Detection**: Utilize OpenCV to capture live video feeds, process each frame using the CNN model, and trigger an alert (e.g., sound an alarm) when fire or smoke is detected.
""")

# Fire & Smoke Detection from Image
st.header("Fire & Smoke Detection from Image")
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png"])
if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img_resized = cv2.resize(img, (64, 64))
    img_array = np.expand_dims(img_resized, axis=0) / 255.0
    prediction = fire_smoke_model.predict(img_array)
    st.image(img, caption='Uploaded Image', use_column_width=True)
    st.write("Fire Detected" if prediction[0][0] > 0.5 else "No Fire Detected")

# Real-Time Fire & Smoke Detection
st.header("Real-Time Fire & Smoke Detection")
if st.button("Start Detection"):
    fire_smoke_detection()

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
