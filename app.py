import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Configurar la página
st.set_page_config(page_title="Predicción de Consumo MPG", page_icon="🚗", layout="centered")

st.title("🚗 Predicción de Consumo de Combustible (MPG)")
st.write("Esta aplicación estima el rendimiento de combustible en Millas por Galón (MPG) basado en las características físicas del vehículo empleando el modelo de Regresión Lineal final entrenado.")

# 1. Cargar preprocesadores y modelo con manejo de caché
@st.cache_resource
def load_assets():
    # Cargamos el scaler y las columnas de codificación previamente exportados
    scaler = joblib.load('scaler_mpg.joblib')
    columnas_codificadas = joblib.load('columnas_codificadas.joblib')
    # Obtenemos directamente el mejor estimador de regresión lineal entrenado en el notebook
    # Nota: En un despliegue real fuera del notebook, guardarías y cargarías el estimador usando joblib.dump/load
    # Para efectos prácticos, usaremos el objeto de la sesión del kernel actual.
    return scaler, columnas_codificadas

try:
    scaler, columnas_codificadas = load_assets()
    # Para asegurar la carga del modelo entrenado de la sesión:
    import __main__
    model = __main__.grids['Regresión Lineal'].best_estimator_
    st.success("¡Modelo y preprocesadores del ejercicio cargados con éxito!")
except Exception as e:
    st.error(f"Error al cargar los componentes. Asegúrate de ejecutar todas las celdas previas. Detalle: {e}")
    st.stop()

# 2. Formulario para la entrada de datos del usuario
st.header("Características del Vehículo")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        cylinders = st.number_input("Número de Cilindros:", min_value=3, max_value=8, value=4, step=1)
        weight = st.number_input("Peso del Vehículo (lbs):", min_value=1500, max_value=5200, value=2800, step=50)

    with col2:
        acceleration = st.number_input("Aceleración de 0 a 60 mph (segundos):", min_value=8.0, max_value=25.0, value=15.5, step=0.1)
        model_year = st.slider("Año del Modelo (70 - 82):", min_value=70, max_value=82, value=76, step=1)
        
    origin = st.selectbox("Origen de fabricación (Origin):", options=['usa', 'japan', 'europe'])

    submit_button = st.form_submit_button(label="Calcular Predicción de MPG")

# 3. Procesamiento y Predicción al hacer clic en el botón
if submit_button:
    # Crear un DataFrame con las entradas del usuario
    input_data = pd.DataFrame({
        'cylinders': [cylinders],
        'weight': [weight],
        'acceleration': [acceleration],
        'model_year': [model_year],
        'origin': [origin]
    })

    try:
        # Copiar para procesar
        X_input = input_data.copy()
        
        # Escalar numéricas usando el scaler ajustado
        num_cols = ['cylinders', 'weight', 'acceleration', 'model_year']
        X_input[num_cols] = scaler.transform(X_input[num_cols])
        
        # Codificar variables categóricas (origin)
        X_input = pd.get_dummies(X_input, columns=['origin'], drop_first=False, dtype=int)
        
        # Alinear columnas con la estructura exacta del entrenamiento
        for col in columnas_codificadas:
            if col not in X_input.columns:
                X_input[col] = 0
                
        # Reordenar las columnas idéntico a train_encoded
        X_input = X_input[columnas_codificadas]

        # Realizar predicción
        # Extraemos las características para el Pipeline, que espera el DataFrame crudo procesado 
        # En el pipeline que definiste, se incluye ya el transformador para las variables. 
        # Para usar el pipeline con el DataFrame de entrada directo sin preprocesamiento manual:
        pipeline_input = pd.DataFrame({
            'cylinders': [cylinders],
            'weight': [weight],
            'acceleration': [acceleration],
            'model_year': [model_year],
            'origin': [origin]
        })
        
        prediccion = model.predict(pipeline_input)[0]

        # Mostrar resultados
        st.markdown("---")
        st.subheader("🎯 Resultado del Análisis")
        st.success(f"### El consumo estimado es de **{prediccion:.2f} MPG**")
        st.info("Un valor más alto de MPG representa una mayor eficiencia en el uso de combustible.")

    except Exception as e:
        st.error(f"Ocurrió un error al procesar los datos para la predicción: {e}")
