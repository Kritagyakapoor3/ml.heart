import streamlit as st
import pandas as pd
import joblib

model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

st.title("Heart Disease Prediction Akarsh")
st.markdown("Provide the following details to predict heart disease:")

age =st.slider("Age",18,100,40)
sex = st.selectbox("Sex",["Male","Female"])
chest_pain = st.selectbox("Chest Pain",["Typical Angina","Atypical Angina","Non-Anginal Pain","Asymptomatic"])  
resting_bp = st.slider("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.slider("Cholesterol (mg/dl)", 100, 600, 200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl",["Yes","No"])   
resting_ecg = st.selectbox("Resting ECG",["Normal","ST-T Wave Abnormality","Left Ventricular Hypertrophy"]) 
max_heart_rate = st.slider("Max Heart Rate Achieved", 60, 220, 150) 
exercise_angina = st.selectbox("Exercise Induced Angina",["Yes","No"])  
oldpeak = st.slider("Oldpeak (ST depression induced by exercise)", 0.0, 6.0, 1.0)   
st_slope = st.selectbox("Slope of the peak exercise ST segment",["Upsloping","Flat","Downsloping"])

if st.button("predict"):
    raw_input ={
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'MaxHR': max_heart_rate,
        'Oldpeak': oldpeak,
        'Sex_' +sex:1,
        'ChestPainType_' + chest_pain:1,
        'FastingBS_' + fasting_bs:1,
        'RestingECG_' + resting_ecg:1,
        'ExerciseAngina_' + exercise_angina:1,
        'ST_Slope_' + st_slope:1
    }
    
    input_df = pd.DataFrame([raw_input])
    
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
            
    input_df = input_df[expected_columns]
    
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]
    
    if prediction == 1:
        st.error("The model predicts that you may have heart disease. Please consult a healthcare professional for further evaluation.")    
    else:
        st.success("The model predicts that you are unlikely to have heart disease. However, please consult a healthcare professional for a comprehensive assessment.")