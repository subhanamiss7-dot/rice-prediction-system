import streamlit as st
import joblib
import numpy as np

st.set_page_config(page_title="Rice Prediction System", page_icon="🌾")

st.title("🌾 Rice Prediction System")
st.write("Binary Classification: Basmati vs Non-Basmati")

model = joblib.load("rice_model.pkl")

area = st.number_input("Area", 7000, 15000)
perimeter = st.number_input("Perimeter", 350, 520)
major = st.number_input("Major Axis Length", 100, 155)
minor = st.number_input("Minor Axis Length", 70, 110)
ecc = st.slider("Eccentricity", 0.6, 0.95)
roundness = st.slider("Roundness", 0.45, 0.9)

if st.button("Predict"):
    sample = np.array([[area, perimeter, major, minor, ecc, roundness]])
    prediction = model.predict(sample)

    if prediction[0] == 1:
        st.success("✅ This is **Basmati Rice**")
    else:
        st.warning("❌ This is **Non-Basmati Rice**")
