import re
import pickle
from pathlib import Path

import numpy as np
import streamlit as st

st.set_page_config(page_title="Rock vs Mine Predictor", page_icon="🪨", layout="centered")
st.title("Rock vs Mine Predictor")
st.write("Paste the 60 sonar readings in the same order used to train the model.")

model_path = Path(__file__).resolve().parent / "rock_vs_mine_model.pkl"
if not model_path.is_file():
    st.error("The trained model file is missing. Run rock_vs_mine_prediction.py first.")
    st.stop()

with model_path.open("rb") as model_file:
    model = pickle.load(model_file)

with st.form("prediction_form"):
    raw_readings = st.text_area(
        "Sonar readings",
        height=150,
        placeholder="Paste values separated by commas, spaces, or new lines",
        help="Enter exactly 60 numeric values between 0 and 1.",
    )
    submitted = st.form_submit_button("Predict", use_container_width=True)

if submitted:
    try:
        tokens = [token for token in re.split(r"[\s,]+", raw_readings.strip()) if token]
        values = np.asarray([float(token) for token in tokens], dtype=float)

        if values.size != 60:
            st.error(f"Expected 60 readings, but received {values.size}.")
        elif not np.isfinite(values).all():
            st.error("All readings must be finite numbers.")
        elif (values < 0).any() or (values > 1).any():
            st.error("Each reading must be between 0 and 1.")
        else:
            row = values.reshape(1, 60)
            prediction = model.predict(row)[0]
            label = {"R": "Rock", "M": "Mine"}.get(str(prediction).upper(), str(prediction))

            if label == "Rock":
                st.success("Prediction: Rock")
            elif label == "Mine":
                st.warning("Prediction: Mine")
            else:
                st.info(f"Prediction: {label}")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(row)[0]
                class_index = list(model.classes_).index(prediction)
                st.caption(f"Model probability for this result: {probabilities[class_index] * 100:.1f}%")
    except ValueError:
        st.error("Please enter numeric readings separated by commas, spaces, or new lines.")