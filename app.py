# app.py (Streamlit Web App with New Features)
import streamlit as st
import joblib
import numpy as np

# Load the trained model
model = joblib.load('anxiety_model.joblib')

st.title("Late-Night Anxiety Detector (Advanced)")

st.write("Enter your detailed behavioral metrics between 11 PM and 3 AM")

# Inputs
session_variance = st.number_input("Session Duration Variance (minutes)", min_value=0.0, step=0.1)
battery_drain = st.number_input("Battery Drain Rate (% per hour)", min_value=0.0, step=0.1)
camera_opens = st.number_input("Camera App Launch Count", min_value=0)
ignored_notifications = st.number_input("Number of Ignored Notifications", min_value=0)
volume_changes = st.number_input("Media Volume Adjustments", min_value=0)

def categorize_anxiety(score):
    if score < 3:
        return "Low Anxiety"
    elif 3 <= score < 6:
        return "Medium Anxiety"
    else:
        return "High Anxiety"

if st.button("Predict Anxiety"):
    new_data = np.array([[session_variance, battery_drain, camera_opens, ignored_notifications, volume_changes]])
    predicted_score = model.predict(new_data)[0]
    category = categorize_anxiety(predicted_score)

    st.write(f"### Predicted Anxiety Score: {predicted_score:.2f}")
    st.write(f"### Anxiety Level: {category}")
