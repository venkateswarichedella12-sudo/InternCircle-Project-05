import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Features in training order
FEATURES = ["Pclass", "Sex", "Age", "Fare"]

# Load model once
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


# Application title
st.title("🚢 Titanic Survival Prediction")

st.write(
    "Enter passenger details below "
    "to predict the survival probability."
)

st.divider()

# User inputs
st.subheader("Passenger Information")

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

sex = st.radio(
    "Gender",
    ["Female", "Male"],
    horizontal=True
)

age = st.slider(
    "Passenger Age",
    1, 80, 30
)

fare = st.slider(
    "Ticket Fare",
    0, 500, 30
)

st.divider()

# Prediction button
if st.button("Predict Survival", use_container_width=True):

    try:

        if not os.path.exists("model.joblib"):
            st.error("Model file is missing. Please upload model.joblib.")
            st.stop()

        model = load_model()

        # Encode gender
        gender = 1 if sex == "Female" else 0

        # Create input DataFrame
        input_data = pd.DataFrame(
            [[pclass, gender, age, fare]],
            columns=FEATURES
        )

        # Predict
        prediction = model.predict(input_data)[0]

        # Calculate probability
        probabilities = model.predict_proba(input_data)[0]

        class_index = list(model.classes_).index(1)

        survival_probability = probabilities[class_index]

        # Display results
        st.subheader("Prediction Result")

        st.metric(
            "Estimated Survival Probability",
            f"{survival_probability:.2%}"
        )

        if prediction == 1:
            st.success("Prediction: Passenger may have survived!")
        else:
            st.error("Prediction: Passenger may not have survived.")

        st.progress(float(survival_probability))

    except FileNotFoundError:
        st.error("Model file not found.")

    except Exception as e:
        st.error(f"Prediction error: {e}")


# Project information
st.divider()

st.subheader("About This Project")

st.write("""
This application uses a Decision Tree Classifier
trained on the Titanic passenger dataset.

It predicts survival using passenger class,
gender, age and ticket fare.

This is an educational machine learning project,
not a historically definitive prediction.
""")

st.caption("InternCircle | Data Science & AI | Project 05")
