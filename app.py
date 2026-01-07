import streamlit as st
import joblib
import pandas as pd
import numpy as np

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Obesity Status Classification",
    page_icon="🧠",
    layout="wide"
)

# ===============================
# LOAD MODELS
# ===============================
@st.cache_resource
def load_models():
    return {
        "Logistic Regression": joblib.load("logistic_model.pkl"),
        "SVM": joblib.load("svm_model.pkl"),
        "Decision Tree": joblib.load("tree_model.pkl"),
        "KNN": joblib.load("knn_model.pkl"),
        "Random Forest": joblib.load("rForest.pkl")
    }

@st.cache_resource
def load_tools():
    preprocessor = joblib.load("preprocessor.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
    return preprocessor, label_encoder

models = load_models()
preprocessor, label_encoder = load_tools()

# ===============================
# FEATURE SETUP
# ===============================
categorical_cols = [
    "Gender",
    "family_history_with_overweight",
    "CAEC",
    "CALC"
]

numeric_cols = [
    "Age",
    "Height",
    "Weight",
    "FCVC",
    "NCP",
    "CH2O",
    "FAF",
    "TUE"
]

def preprocess_input(data):
    df = pd.DataFrame([data])
    df = df[categorical_cols + numeric_cols]
    return preprocessor.transform(df)

# ===============================
# UI HEADER
# ===============================
st.markdown("""
<style>
.main {
    background-color: #0f172a;
}
h1, h2, h3 {
    color: #38bdf8;
}
.stButton>button {
    background-color: #ef4444;
    color: white;
    border-radius: 8px;
    height: 3em;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

st.title("🧠 Obesity Status Classification System")
st.markdown(
    "A machine learning–powered web application for predicting obesity levels "
    "using multiple supervised learning models."
)

st.divider()

# ===============================
# SIDEBAR — MODEL SELECTION
# ===============================
st.sidebar.header("⚙️ Model Configuration")
model_choice = st.sidebar.selectbox(
    "Select Prediction Model",
    list(models.keys())
)

st.sidebar.markdown(
    f"**Active Model:** `{model_choice}`"
)

# ===============================
# INPUT FORM
# ===============================
st.subheader("📋 Patient & Lifestyle Information")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    age = st.number_input("Age", min_value=1, max_value=120, value=25)
    height = st.number_input("Height (meters)", min_value=1.0, max_value=2.5, value=1.70)
    weight = st.number_input("Weight (kg)", min_value=20.0, max_value=300.0, value=70.0)
    family_history = st.selectbox(
        "Family History of Overweight", ["yes", "no"]
    )
    fcvc = st.slider(
        "Vegetable Consumption (1–3)", 1.0, 3.0, 2.0
    )

with col2:
    ncp = st.slider("Meals per Day", 1.0, 4.0, 3.0)
    caec = st.selectbox(
        "Snacking Between Meals", ["no", "Sometimes", "Frequently", "Always"]
    )
    ch2o = st.slider("Daily Water Intake (1–3)", 1.0, 3.0, 2.0)
    faf = st.slider("Physical Activity Frequency (0–3)", 0.0, 3.0, 1.0)
    tue = st.slider("Technology Use Time (0–3)", 0.0, 3.0, 1.0)
    calc = st.selectbox(
        "Alcohol Consumption", ["no", "Sometimes", "Frequently", "Always"]
    )

# ===============================
# PREDICTION
# ===============================
st.divider()

if st.button("🔍 Predict Obesity Status"):
    try:
        input_data = {
            "Gender": gender,
            "Age": age,
            "Height": height,
            "Weight": weight,
            "family_history_with_overweight": family_history,
            "FCVC": fcvc,
            "NCP": ncp,
            "CAEC": caec,
            "CH2O": ch2o,
            "FAF": faf,
            "TUE": tue,
            "CALC": calc
        }

        X = preprocess_input(input_data)
        model = models[model_choice]
        prediction = model.predict(X)[0]
        label = label_encoder.inverse_transform([prediction])[0].replace("_", " ")

        st.success("### ✅ Prediction Result")
        st.metric(
            label="Predicted Obesity Category",
            value=label
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ===============================
# FOOTER
# ===============================
st.divider()
st.caption(
    "Developed by Trymore Mhlanga | Applied Statistics & Data Science Portfolio"
)
