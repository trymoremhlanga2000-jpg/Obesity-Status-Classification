# 🧬 Obesity Level Prediction System — Machine Learning GUI App

A desktop-based machine learning application that predicts an individual's obesity level using demographic, behavioral, and lifestyle data. The system integrates multiple supervised learning models and provides an intuitive Tkinter graphical user interface for real-time prediction and model comparison.

---

## 📌 Project Overview

The **Obesity Level Prediction System** is designed to estimate a person’s weight category based on physiological attributes, dietary habits, physical activity, and lifestyle behaviors. This project demonstrates the full machine learning lifecycle—from preprocessing and model training to deployment within a user-friendly desktop application.

Unlike single-model systems, this application allows users to select and compare multiple machine learning algorithms, making it suitable for educational, analytical, and portfolio demonstration purposes.

---

## 🎯 Key Objectives

- Predict obesity levels accurately using structured health data
- Compare performance across multiple machine learning models
- Provide an intuitive and professional desktop GUI
- Demonstrate applied machine learning deployment in Python

---

## 🧠 Machine Learning Models Used

The system supports the following trained classifiers:

- **Logistic Regression**
- **Support Vector Machine (SVM)**
- **Decision Tree Classifier**
- **K-Nearest Neighbors (KNN)**
- **Random Forest Classifier**

Each model is pre-trained and loaded dynamically, allowing users to switch models without restarting the application.

---

## 🗂️ Input Features

### 🔤 Categorical Features
- Gender  
- Family history with overweight  
- Snacking frequency (CAEC)  
- Alcohol consumption (CALC)  

### 🔢 Numerical Features
- Age  
- Height (meters)  
- Weight (kg)  
- Vegetable consumption frequency (FCVC)  
- Number of meals per day (NCP)  
- Daily water intake (CH2O)  
- Physical activity frequency (FAF)  
- Technology usage time (TUE)  

All inputs are processed using a **saved preprocessing pipeline** to ensure consistency with training data.

---

## ⚙️ Data Preprocessing

- Categorical encoding via a fitted encoder
- Feature scaling and transformation using a serialized preprocessing pipeline
- Target labels decoded using a stored label encoder

This ensures **reproducibility and inference reliability**.

---

## 🖥️ Graphical User Interface (GUI)

The application uses **Tkinter** to provide a modern, dark-themed desktop interface with:

- Structured input forms
- Model selection dropdown
- One-click prediction
- Clear, visually highlighted prediction results
- Error handling and validation alerts

---

## 📊 Prediction Output

- Displays the **predicted obesity level** (e.g., Normal Weight, Overweight, Obesity Type I, etc.)
- Results are decoded into human-readable labels
- Output updates dynamically based on selected model

---

## 🛠️ Tech Stack

| Category | Tools |
|------|------|
| Programming Language | Python |
| GUI Framework | Tkinter |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Data Handling | Pandas |
| Deployment Type | Desktop Application |

---

## 📁 Project Structure

```text
obesity-prediction-gui/
│
├── app.py                     # Main Tkinter application
├── logistic_model.pkl          # Logistic Regression model
├── svm_model.pkl               # Support Vector Machine model
├── tree_model.pkl              # Decision Tree model
├── knn_model.pkl               # KNN model
├── rForest.pkl                 # Random Forest model
├── preprocessor.pkl            # Feature preprocessing pipeline
├── label_encoder.pkl           # Target label encoder
├── requirements.txt            # Dependencies
└── README.md                   # Project documentation


BY TRYMORE MHLANGA