import numpy as np
import streamlit as st
import pandas as pd

st.write(''' # Predicción de la temperatura  ''')
st.image("temperatura.jpg", caption="Predicción de la temperatura en una ciudad mexicana.")

st.header('Datos de entrada')

def user_input_features():
  # Diccionario de ciudades codificadas
  ciudades = {
      "Acapulco": 0,
      "Aguascalientes": 1,
      "Acuña":2,
      "Mexico":3
  }

  # Entrada
  Mes = st.number_input('Mes (1-12):', min_value=1, max_value=12, value=1, step=1)
  Año = st.number_input('Año:', min_value=1800, max_value=2025, value=2000, step=1)
  ciudad_nombre = st.selectbox("Ciudad:", list(ciudades.keys()))
  Ciudad = ciudades[ciudad_nombre]

  user_input_data = {
      'Month': Mes,
      'Year': Año,
      'City': Ciudad
  }

  features = pd.DataFrame(user_input_data, index=[0])
  return features

df = user_input_features()
prediccion = 0

# Cargar datos
datos = pd.read_csv('MexicoTemp.csv', encoding='latin-1')
X = datos.drop(columns='AverageTemperature')
y = datos['AverageTemperature']

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=0)
LR = LinearRegression()
LR.fit(X_train, y_train)

b1 = LR.coef_
b0 = LR.intercept_

# Fórmula adaptada
prediccion = b0 + b1[0]*df['City'] + b1[1]*df['Month'] + b1[2]*df['Year']

st.subheader('Cálculo de la temperatura')
st.write('La temperatura estimada es ', prediccion)
