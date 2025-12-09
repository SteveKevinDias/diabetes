import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from pymongo.mongo_client import MongoClient
from pymongo.server_api import ServerApi
import pickle

client = MongoClient(st.secrets["MONGO_URI"], server_api=ServerApi('1'))

db = client['diabetes']
collection = db['diabetes_data']

def load_model():
    with open('ridge_reg.pkl', 'rb') as file:
        model,scaler,le = pickle.load(file)
    return model, scaler, le

def preprocess_input_data(data,scaler,le):
    # Map 'Male'/'Female' to 1/0
    sex_map = {"Male": 1, "Female": 0}
    data["sex"] = data["sex"].map(sex_map)

    # Scale the data
    data_scaled = scaler.transform(data)
    return data_scaled


def predict_data(data):
    model,scaler,le = load_model()
    processed_data = preprocess_input_data(data,scaler,le)
    prediction = model.predict(processed_data)
    return prediction

def main():
    st.title("Diabetes Prediction App")
    st.write("Enter the following details to predict diabetes:")

    age = st.number_input("Age", min_value=1, max_value=120)
    sex = st.selectbox("Sex", ["Male", "Female"])
    bmi = st.number_input("BMI", min_value=0.0, max_value=100.0)
    bp = st.number_input("Blood Pressure", min_value=0, max_value=200)
    s1 = st.number_input("Serum Insulin Level", min_value=0.0, max_value=1000.0)
    s2 = st.number_input("Serum Glucose Level", min_value=0.0, max_value=500.0)
    s3 = st.number_input("Serum Cholesterol Level", min_value=0.0, max_value=1000.0)
    s4 = st.number_input("Serum Triglycerides Level", min_value=0.0, max_value=1000.0)
    s5 = st.number_input("Serum HDL Level", min_value=0.0, max_value=200.0)
    s6 = st.number_input("Serum LDL Level", min_value=0.0, max_value=300.0)

    if st.button("Predict Diabetes"):
        user_data = pd.DataFrame({
            'age': [age],
            'sex': [sex],   
            'bmi': [bmi],
            'bp': [bp],
            's1': [s1],
            's2': [s2],
            's3': [s3],
            's4': [s4],
            's5': [s5],
            's6': [s6]
        })

        prediction = predict_data(user_data)
        user_data['prediction'] = prediction[0]
        collection.insert_one(user_data.to_dict(orient='records')[0])
        if prediction == 0:
            st.success("The model predicts that you do NOT have diabetes.")
        else:
            st.error("The model predicts that you HAVE diabetes.")

if __name__ == "__main__":
    main()