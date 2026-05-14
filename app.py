import sys
import os
import joblib
sys.path.append(os.path.abspath("src"))
import streamlit as st
import pandas as pd
import numpy as np
st.set_page_config(page_title="Diabetes Prediction App", page_icon="🩺")


@st.cache_resource 
def load_model():
    model_path = r"D:\ALL WORK FLOW\Machine_Learning\Some_Regression_Models\Logistic_Regression\LogisticRegressionProjects\DiabetesProject\Diabetes_Prediction_Project\models\LogisticReggModel.pkl"
    return joblib.load(model_path)

model = load_model()


st.title("🩺 Diabetes Prediction System")
st.markdown("Enter the patient's details below to check the risk of diabetes.")


col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0)
    glucose = st.number_input("Glucose Level", min_value=0, max_value=300, value=100)
    blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
    skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)

with col2:
    insulin = st.number_input("Insulin Level", min_value=0, max_value=900, value=80)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
    age = st.number_input("Age", min_value=1, max_value=120, value=30)


if st.button("Predict Results"):
    input_data = pd.DataFrame({
        'Pregnancies': [pregnancies],
        'Glucose': [glucose],
        'BloodPressure': [blood_pressure],
        'SkinThickness': [skin_thickness],
        'Insulin': [insulin],
        'BMI': [bmi],
        'DiabetesPedigreeFunction': [dpf],
        'Age': [age]
    })

   
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)

    st.divider()

    
    if prediction[0] == 1:
        st.error(f"⚠️ **High Risk:** The model predicts the patient may have diabetes.")
        st.warning(f"Confidence Level: {prediction_proba[0][1]*100:.2f}%")
    else:
        st.success(f"✅ **Low Risk:** The model predicts the patient is likely healthy.")
        st.info(f"Confidence Level: {prediction_proba[0][0]*100:.2f}%")