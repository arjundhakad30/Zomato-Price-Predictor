"""
app.py - Streamlit app for Zomato price prediction
Run: streamlit run app.py
"""
import streamlit as st
import pickle
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ART = ROOT/"artifacts"
MODEL_PATH = ART/"model.pkl"
SCALER_PATH = ART/"scaler.pkl"

st.set_page_config(page_title="Zomato Price Predictor", layout="centered")

st.title("Zomato — Approx. Cost for Two Prediction")
st.write("Simple demo: enter restaurant features and get a predicted approximate cost for two people.")

# load model
try:
    with open(MODEL_PATH,"rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH,"rb") as f:
        scaler = pickle.load(f)
except Exception as e:
    st.error("Model artifacts not found. Train the model first by running: python src/train.py")
    st.stop()

votes = st.number_input("Total votes (integer)", min_value=0, max_value=10000, value=50, step=1)
reviews = st.number_input("Total reviews (integer)", min_value=0, max_value=10000, value=30, step=1)
rating = st.slider("Rating (1.0 - 5.0)", min_value=1.0, max_value=5.0, value=4.0, step=0.1)
online = st.selectbox("Has online order?", ["No","Yes"])
table = st.selectbox("Has table booking?", ["No","Yes"])

features = np.array([[votes, reviews, rating, 1 if online=="Yes" else 0, 1 if table=="Yes" else 0]])
scaled = scaler.transform(features)
pred = model.predict(scaled)[0]
st.metric("Predicted approx cost for two (INR)", f"₹ {pred:.0f}")
st.caption("This is a demo model trained on synthetic data. Replace data/zomato_sample.csv with real cleaned Zomato data and retrain.")
