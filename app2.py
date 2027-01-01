import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder

#Load the trained model
model=tf.keras.models.load_model('regression_model.h5')


with open('ohe_geography.pkl','rb') as file:
    geo_encoder=pickle.load(file)

with open('label_encoder_gender.pkl','rb') as file:
    gender_encoder=pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler=pickle.load(file)


#Streamlit app

st.title("Customer Salary Prediction")

#User Input

geography=st.selectbox('Geography', geo_encoder.categories_[0])
gender=st.selectbox("Gender", gender_encoder.classes_)
age=st.slider("Age", 18, 92)
balance=st.number_input("Balance")
credit_score=st.number_input("Credit Score")
tenure=st.slider("Tenure", 0, 10)
num_of_products=st.slider("Number Of Products",1 , 4)
has_cr_card=st.selectbox("Has Credit Card",[0,1])
is_active_member=st.selectbox("Is Active Member",[0,1])
exited=st.slider("Exited",0,1)


input_data=pd.DataFrame(
    {
    "CreditScore":[credit_score],
    "Gender":[gender_encoder.transform([gender])[0]],
    "Age":[age],
    "Tenure":[tenure],
    "Balance":[balance],
    "NumOfProducts":[num_of_products],
    "HasCrCard":[has_cr_card],
    "IsActiveMember":[is_active_member],
    "Exited":[exited]
    ,
      

})

# One hot encoding Geography feature
geo_input = pd.DataFrame({'Geography': [geography]})
geo_encoded = geo_encoder.transform(geo_input)
df_geo_encoded = pd.DataFrame(
    geo_encoded,
    columns=geo_encoder.get_feature_names_out(['Geography']))


#Combine one hot encoded columns with input data

input_data=pd.concat([input_data.reset_index(drop=True),df_geo_encoded],axis=1)


#Scale the input data

input_data_scaled=scaler.transform(input_data)

#Predict Estimated Salary

prediction=model.predict(input_data_scaled)
predicted_salary=prediction[0][0]

st.write(f'Predicted Estimated Salary: ${predicted_salary:.2f}')
