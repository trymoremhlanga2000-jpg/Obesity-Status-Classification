import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, OrdinalEncoder

# ===========================
# PAGE CONFIG
# ===========================
st.set_page_config(
    page_title="Obesity Prediction Dashboard",
    page_icon="🍏",
    layout="wide"
)

st.markdown("""
<style>
body { background-color: #0d0d0d; color: #ffffff; }
h1, h2, h3 { color: #00e5ff; }
.stButton>button { background-color: #ff2a2a; color: white; border-radius: 10px; height: 3em; font-size:16px; }
.stSelectbox>div>div>div>div { background-color: #1a1a1a; color:white;}
.stNumberInput>div>input { background-color:#1a1a1a; color:white; }
</style>
""", unsafe_allow_html=True)

st.title("🍏 Obesity Status Classification")
st.markdown("Predict obesity level using multiple ML models with an interactive, web-friendly interface.")

st.divider()

# ===========================
# LOAD MODELS SAFELY
# ===========================
@st.cache_data
def load_models_and_tools():
    models = {
        "Logistic Regression": joblib.load("logistic_model.pkl"),
        "SVM": joblib.load("svm_model.pkl"),
        "Decision Tree": joblib.load("tree_model.pkl"),
        "KNN": joblib.load("knn_model.pkl"),
        "Random Forest": joblib.load("rForest.pkl")
    }
    # Load label encoder manually to avoid pipeline issues
    label_encoder = joblib.load("label_encoder.pkl")
    
    # Create fallback preprocessors to avoid pipeline pickle errors
    categorical_encoder = OrdinalEncoder()
    scaler = StandardScaler()
    
    return models, label_encoder, categorical_encoder, scaler

models, label_encoder, cat_encoder, scaler = load_models_and_tools()

# ===========================
# INPUT FORM
# ===========================
st.subheader("📋 Enter Patient & Lifestyle Data")

with st.form("input_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.number_input("Age", min_value=1, max_value=120, value=25)
        height = st.number_input("Height (m)", min_value=1.0, max_value=2.5, value=1.70)
        weight = st.number_input("Weight (kg)", min_value=20.0, max_value=300.0, value=70.0)
        family_history = st.selectbox("Family History of Overweight", ["yes", "no"])
        fcvc = st.slider("Vegetable Consumption (1–3)", 1, 3, 2)

    with col2:
        ncp = st.slider("Meals per Day", 1, 4, 3)
        caec = st.selectbox("Snacking Between Meals", ["no", "Sometimes", "Frequently", "Always"])
        ch2o = st.slider("Daily Water Intake (1–3)", 1, 3, 2)
        faf = st.slider("Physical Activity (0–3)", 0, 3, 1)
        tue = st.slider("Technology Use (0–3)", 0, 3, 1)
        calc = st.selectbox("Alcohol Consumption", ["no", "Sometimes", "Frequently", "Always"])
    
    model_choice = st.selectbox("Choose ML Model", list(models.keys()))
    submitted = st.form_submit_button("🔍 Predict")

# ===========================
# PREPROCESS INPUT
# ===========================
def preprocess_input(data):
    # Encode categorical manually
    cat_map = {
        "Gender": {"Male":0, "Female":1},
        "family_history_with_overweight": {"no":0, "yes":1},
        "CAEC": {"no":0, "Sometimes":1, "Frequently":2, "Always":3},
        "CALC": {"no":0, "Sometimes":1, "Frequently":2, "Always":3}
    }
    X_cat = np.array([
        cat_map["Gender"][data["Gender"]],
        cat_map["family_history_with_overweight"][data["family_history_with_overweight"]],
        cat_map["CAEC"][data["CAEC"]],
        cat_map["CALC"][data["CALC"]]
    ]).reshape(1, -1)
    
    X_num = np.array([
        data["Age"], data["Height"], data["Weight"],
        data["FCVC"], data["NCP"], data["CH2O"], data["FAF"], data["TUE"]
    ]).reshape(1, -1)
    
    X_num_scaled = scaler.fit_transform(X_num)
    X_full = np.hstack([X_cat, X_num_scaled])
    return X_full

# ===========================
# PREDICTION
# ===========================
if submitted:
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
        pred = model.predict(X)[0]
        label = label_encoder.inverse_transform([pred])[0].replace("_", " ")
        st.success(f"### ✅ Predicted Obesity Level: {label}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.divider()
st.caption("Developed by Trymore Mhlanga | Portfolio-ready Data Science Project")
