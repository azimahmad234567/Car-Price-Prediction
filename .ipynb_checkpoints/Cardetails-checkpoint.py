#!/usr/bin/env python
# coding: utf-8

# In[74]:


#20/07/2026

import pandas as pd 
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
df=pd.read_csv("Cardetails.csv")
df.head(8)


# In[75]:


df.info()


# In[76]:


df.shape


# In[77]:


df["seller_type"].unique()


# In[78]:


df.drop(columns=['torque'], inplace=True)


# In[79]:


df.head(8)


# In[80]:


df.isnull().sum()


# In[81]:


df.dropna(inplace=True)


# In[82]:


df.isnull().sum()


# In[83]:


df.duplicated().sum()


# In[84]:


df.shape


# In[85]:


df.drop_duplicates(inplace=True)


# In[86]:


df.shape


# In[87]:


df.sample(10)


# In[88]:


for col in df.columns:
    print('Unique values of ' + col)
    print(df[col].unique())
    print("================")


# In[89]:


def splitCarName(carName):
    carname=carName.split(' ')[0]
    return car_name.strip()


# In[90]:


def get_brand_name(car_name):
    car_name = car_name.split(' ')[0]
    return car_name


# In[91]:


def clean_data(value):
    value= str(value).split(' ')[0]
    value = value.strip()
    if value == '':
        value = 0
    return float(value)


# In[92]:


df.head()


# In[93]:


df['name']=df['name'].apply(get_brand_name)


# In[94]:


df['mileage']=df['mileage'].apply(clean_data)


# In[95]:


df['max_power']=df['max_power'].apply(clean_data)


# In[96]:


df['engine']=df['engine'].apply(clean_data)


# In[97]:


df.head(8)


# In[98]:


from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
df['name']=le.fit_transform(df['name'])
st.dataframe(df.head(10))


# In[99]:


df['fuel']=le.fit_transform(df['fuel'])
st.dataframe(df.head(10))


# In[100]:


df['owner']=le.fit_transform(df['owner'])
st.dataframe(df.head(10))


# In[101]:


df['seller_type']=le.fit_transform(df['seller_type'])
st.dataframe(df.head(10))


# In[102]:


df['transmission']=le.fit_transform(df['transmission'])
st.dataframe(df.head(10))



# In[104]:


import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Features and Target
X = df.drop('selling_price', axis=1)
y = df['selling_price']

# # Convert categorical variables into dummy variables
# X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("R2 Score :", r2_score(y_test, y_pred))

print(y_pred)
with open('car_model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model successfully saved as car_model.pkl!")


# In[105]:


import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

st.title("🚗 Car Price Prediction App")
st.write("Enter the details of the car to predict its selling price:")

@st.cache_resource
def load_model():
    with open('car_model.pkl', 'rb') as file:
        return pickle.load(file)

model = load_model()

st.subheader("Car Specifications")

col1, col2 = st.columns(2)

with col1:
    name = st.number_input("Name Code", min_value=0, value=20, help="Numerical code for car model")
    year = st.number_input("Manufacture Year", min_value=1990, max_value=2026, value=2014)
    km_driven = st.number_input("Kilometers Driven", min_value=0, value=50000, step=1000)
    fuel = st.selectbox("Fuel Type Code", options=[1, 2, 3, 4], help="1: Diesel, 2: Petrol, etc.")
    seller_type = st.selectbox("Seller Type Code", options=[1, 2, 3])
    transmission = st.selectbox("Transmission Code", options=[1, 2])

with col2:
    owner = st.selectbox("Owner Code", options=[0, 1, 2, 3, 4])
    mileage = st.number_input("Mileage (kmpl)", min_value=0.0, value=18.5, step=0.1)
    engine = st.number_input("Engine (CC)", min_value=0.0, value=1200.0, step=10.0)
    max_power = st.number_input("Max Power (bhp)", min_value=0.0, value=75.0, step=1.0)
    seats = st.number_input("Seats", min_value=2.0, max_value=10.0, value=5.0, step=1.0)

# Predict Button & Logic
st.markdown("---")

if st.button("🔮 Predict Selling Price", use_container_width=True):

    input_data = pd.DataFrame([[
        name, year, km_driven, fuel, seller_type, transmission, 
        owner, mileage, engine, max_power, seats
    ]], columns=[
        'name', 'year', 'km_driven', 'fuel', 'seller_type', 
        'transmission', 'owner', 'mileage', 'engine', 'max_power', 'seats'
    ])

    prediction = model.predict(input_data)[0]

    if prediction < 0:
        st.warning("Prediction calculated as negative based on parameters. Please double-check inputs.")
    else:
        st.success(f"### Estimated Selling Price: ₹ {prediction:,.2f}")


# In[ ]: