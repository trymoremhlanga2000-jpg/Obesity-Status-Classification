import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import pandas as pd

# Load models and tools
logistic_model = joblib.load('logistic_model.pkl')
svm_model = joblib.load('svm_model.pkl')
tree_model = joblib.load('tree_model.pkl')
knn_model = joblib.load('knn_model.pkl')
rForest = joblib.load('rForest.pkl')
preprocessor = joblib.load('preprocessor.pkl')
label_encoder = joblib.load('label_encoder.pkl')

categorical_cols = ['Gender', 'family_history_with_overweight', 'CAEC', 'CALC']
numeric_cols = ['Age', 'Height', 'Weight', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']

def preprocess_input(input_data):
    df = pd.DataFrame([input_data])
    df = df[categorical_cols + numeric_cols]
    return preprocessor.transform(df)

def predict():
    try:
        input_data = {
            'Gender': gender.get(),
            'Age': float(age.get()),
            'Height': float(height.get()),
            'Weight': float(weight.get()),
            'family_history_with_overweight': family_history.get(),
            'FCVC': float(fcvc.get()),
            'NCP': float(ncp.get()),
            'CAEC': caec.get(),
            'CH2O': float(ch2o.get()),
            'FAF': float(faf.get()),
            'TUE': float(tue.get()),
            'CALC': calc.get()
        }

        model = {
            'Logistic Regression': logistic_model,
            'SVM': svm_model,
            'Decision Tree': tree_model,
            'KNN': knn_model,
            'Random Forest': rForest
        }[model_choice.get()]

        X_input = preprocess_input(input_data)
        pred = model.predict(X_input)[0]
        pred_label = label_encoder.inverse_transform([pred])[0].replace('_', ' ')
        result_title.config(text="Predicted Weight Level:")
        result_label.config(text=f"🔥 {pred_label} 🔥")

    except Exception as e:
        messagebox.showerror("Prediction Error", str(e))


# GUI Setup
root = tk.Tk()
root.title("Obesity Prediction")
root.geometry("1000x900")
root.configure(bg="#0d0d0d")

font_big = ("Courier New", 14)
font_label = ("Courier New", 13, "bold")
input_bg = "#1a1a1a"
fg_red = "#ff2a2a"
fg_cyan = "#00e5ff"

# Style
style = ttk.Style()
style.theme_use("clam")
style.configure("TCombobox",
    fieldbackground="#333",
    background="#333",
    foreground="white",
    font=font_big,
    arrowcolor=fg_cyan,
    arrowsize=15
)
style.configure("TButton",
    background=fg_red,
    foreground="white",
    font=font_big
)

center_frame = tk.Frame(root, bg=input_bg, padx=40, pady=40)
center_frame.place(relx=0.5, rely=0.5, anchor="center")

def create_input(label, widget, row):
    tk.Label(center_frame, text=label, font=font_label, fg=fg_cyan, bg=input_bg).grid(row=row, column=0, sticky="e", pady=5, padx=(0, 10))
    widget.grid(row=row, column=1, sticky="w", pady=5)
    widget.config(width=30)

# Inputs
gender = ttk.Combobox(center_frame, values=["Male", "Female"], font=font_big)
age = tk.Entry(center_frame, font=font_big, bg="#333", fg="white", insertbackground="white")
height = tk.Entry(center_frame, font=font_big, bg="#333", fg="white", insertbackground="white")
weight = tk.Entry(center_frame, font=font_big, bg="#333", fg="white", insertbackground="white")
family_history = ttk.Combobox(center_frame, values=["yes", "no"], font=font_big)
fcvc = tk.Entry(center_frame, font=font_big, bg="#333", fg="white", insertbackground="white")
ncp = tk.Entry(center_frame, font=font_big, bg="#333", fg="white", insertbackground="white")
caec = ttk.Combobox(center_frame, values=["no", "Sometimes", "Frequently", "Always"], font=font_big)
ch2o = tk.Entry(center_frame, font=font_big, bg="#333", fg="white", insertbackground="white")
faf = tk.Entry(center_frame, font=font_big, bg="#333", fg="white", insertbackground="white")
tue = tk.Entry(center_frame, font=font_big, bg="#333", fg="white", insertbackground="white")
calc = ttk.Combobox(center_frame, values=["no", "Sometimes", "Frequently", "Always"], font=font_big)
model_choice = ttk.Combobox(center_frame, values=["Logistic Regression", "SVM", "Decision Tree", "KNN", "Random Forest"], font=font_big)
model_choice.current(0)

fields = [
    ("Gender", gender), ("Age", age), ("Height (m)", height), ("Weight (kg)", weight),
    ("Family History of Overweight", family_history), ("Vegetable Consumption (1-3)", fcvc),
    ("Meals per Day", ncp), ("Snacking", caec), ("Water Intake (1-3)", ch2o),
    ("Physical Activity (0-3)", faf), ("Technology Use (0-3)", tue),
    ("Alcohol Consumption", calc), ("Choose Model", model_choice)
]

for i, (label, widget) in enumerate(fields):
    create_input(label, widget, i)

# Predict Button
predict_button = tk.Button(
    center_frame, text="Predict", command=predict,
    bg=fg_red, fg='white', font=("Courier New", 14, "bold"),
    relief='flat', bd=0, width=20
)
predict_button.grid(row=len(fields), column=0, columnspan=2, pady=25)

# Prediction Result
result_title = tk.Label(center_frame, text="", font=("Courier New", 16, "bold"), fg=fg_cyan, bg=input_bg)
result_title.grid(row=len(fields)+1, column=0, columnspan=2, pady=(10, 5))

result_label = tk.Label(center_frame, text="", font=("Courier New", 26, "bold"), fg=fg_red, bg=input_bg, wraplength=700, justify="center")
result_label.grid(row=len(fields)+2, column=0, columnspan=2, pady=(0, 20))

root.mainloop()
