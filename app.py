
import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

# Application configuration
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

# Load the trained model and configuration
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "diabetes_model.pkl")

    with open(BASE_DIR / "model_config.json") as file:
        config = json.load(file)

    return model, config

model, config = load_model()

# Application heading
st.title("Diabetes Prediction System")

st.write(
    "A machine learning application developed using "
    "the DiaBD Bangladesh Diabetes Dataset."
)

st.caption(f"Selected model: {config['model_name']}")

st.divider()

# Collect user information
with st.form("prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("Personal Information")

        age = st.number_input(
            "Age (years)", 18, 120, 40
        )

        gender = st.selectbox(
            "Gender", ["Female", "Male"]
        )

        height = st.number_input(
            "Height (meters)",
            1.0, 2.5, 1.65, step=0.01
        )

        weight = st.number_input(
            "Weight (kg)",
            20.0, 300.0, 65.0
        )

    with col2:

        st.subheader("Clinical Measurements")

        pulse_rate = st.number_input(
            "Pulse Rate (bpm)", 20, 250, 75
        )

        systolic_bp = st.number_input(
            "Systolic BP (mmHg)", 50, 300, 120
        )

        diastolic_bp = st.number_input(
            "Diastolic BP (mmHg)", 20, 200, 80
        )

        glucose = st.number_input(
            "Blood Glucose (mmol/L)",
            0.1, 60.0, 6.0, step=0.1
        )

    with col3:

        st.subheader("Medical History")

        family_diabetes = st.selectbox(
            "Family History of Diabetes", ["No", "Yes"]
        )

        hypertensive = st.selectbox(
            "Hypertension", ["No", "Yes"]
        )

        family_hypertension = st.selectbox(
            "Family History of Hypertension", ["No", "Yes"]
        )

        cardiovascular_disease = st.selectbox(
            "Cardiovascular Disease", ["No", "Yes"]
        )

        stroke = st.selectbox(
            "History of Stroke", ["No", "Yes"]
        )

    submitted = st.form_submit_button(
        "Predict Diabetes Status",
        use_container_width=True
    )

# Process input and generate prediction
if submitted:

    if systolic_bp <= diastolic_bp:

        st.error(
            "Systolic blood pressure must be greater "
            "than diastolic blood pressure."
        )

    else:

        # Encode categorical inputs
        binary = {"No": 0, "Yes": 1}
        gender_map = {"Female": 0, "Male": 1}

        # Apply the same feature engineering
        # used during model development
        bmi = weight / height ** 2

        pulse_pressure = systolic_bp - diastolic_bp

        mean_arterial_pressure = (
            diastolic_bp + pulse_pressure / 3
        )

        # Create a single-row input DataFrame
        input_data = pd.DataFrame([{
            "age": age,
            "gender": gender_map[gender],
            "pulse_rate": pulse_rate,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "glucose": glucose,
            "height": height,
            "weight": weight,
            "bmi": bmi,
            "family_diabetes": binary[family_diabetes],
            "hypertensive": binary[hypertensive],
            "family_hypertension": binary[family_hypertension],
            "cardiovascular_disease": binary[cardiovascular_disease],
            "stroke": binary[stroke],
            "pulse_pressure": pulse_pressure,
            "mean_arterial_pressure": mean_arterial_pressure
        }])

        # Maintain the original feature order
        input_data = input_data[config["feature_names"]]

        # Generate prediction
        probability = model.predict_proba(input_data)[0, 1]

        threshold = config["threshold"]

        prediction = int(probability >= threshold)

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.warning("Predicted Class: Diabetic")
        else:
            st.success("Predicted Class: Non-diabetic")

        # Display prediction and calculated measurements
        result_col1, result_col2, result_col3 = st.columns(3)

        result_col1.metric(
            "Model-estimated Probability",
            f"{probability:.2%}"
        )

        result_col2.metric(
            "Calculated BMI",
            f"{bmi:.2f} kg/m²"
        )

        result_col3.metric(
            "Pulse Pressure",
            f"{pulse_pressure:.1f} mmHg"
        )

        st.progress(float(probability))

        st.caption(
            f"Model classification threshold: {threshold:.2f}"
        )

        with st.expander("View Processed Input Data"):
            st.dataframe(input_data)

st.divider()

st.info(
    "Educational demonstration only. This application does "
    "not provide a medical diagnosis or a clinically validated "
    "estimate of future diabetes risk. Consult a qualified "
    "healthcare professional for medical assessment."
)
