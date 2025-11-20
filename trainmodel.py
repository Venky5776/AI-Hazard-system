import os
import cv2
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Load Fire & Smoke Dataset
def load_fire_smoke_data(folder):
    images, labels = [], []
    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (64, 64))
            images.append(img)
            labels.append(1 if 'fire' in img_name.lower() else 0)
    return np.array(images) / 255.0, np.array(labels)

fire_images, fire_labels = load_fire_smoke_data('datasets/fire_smoke/')
x_train, x_test, y_train, y_test = train_test_split(fire_images, fire_labels, test_size=0.2, random_state=42)

# CNN Model for Fire & Smoke Detection
fire_smoke_model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64, 64, 3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])
fire_smoke_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
fire_smoke_model.fit(x_train, y_train, epochs=10, validation_data=(x_test, y_test))
fire_smoke_model.save('models/fire_smoke_model.h5')

# Load Gas Leak Dataset
gas_df = pd.read_csv('datasets/gasleak/Oil and Gas 1932-2014.csv').dropna()
X_gas = gas_df[['oil_price_nom', 'gas_price_nom', 'oil_prod32_14']].values
y_gas = (gas_df['oil_prod32_14'] > gas_df['oil_prod32_14'].mean()).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X_gas, y_gas, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

gas_model = RandomForestClassifier(n_estimators=100)
gas_model.fit(X_train_scaled, y_train)
joblib.dump((gas_model, scaler), 'models/gas_leak_model.pkl')

# Load Water Leak Dataset
water_df = pd.read_csv('datasets/waterleak/water_leak_detection_1000_rows.csv')
X_water = water_df[['Pressure (bar)', 'Flow Rate (L/s)', 'Temperature (°C)']].values
y_water = water_df['Leak Status'].values

X_train, X_test, y_train, y_test = train_test_split(X_water, y_water, test_size=0.2, random_state=42)
water_model = RandomForestClassifier(n_estimators=100)
water_model.fit(X_train, y_train)
joblib.dump(water_model, 'models/water_leak_model.pkl')
