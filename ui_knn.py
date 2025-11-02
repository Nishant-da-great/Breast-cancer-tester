import joblib
import streamlit as st
import numpy as np

#-----------------------------------------#
def predict_bc(input_data):
    model = joblib.load('neigh_model.joblib')
    encoder = joblib.load('label_encoder.joblib')
    scaler = joblib.load('scaler.joblib')

    input_scaled = scaler.transform(input_data)
    predicted_class = model.predict(input_scaled)
    predicted_label = encoder.inverse_transform(predicted_class)
    return predicted_label[0]

# Streamlit part
st.title("Breast Cancer Detection (Simplified Model)")
st.subheader("Provide the following tumor cell measurements:")

# importaant features
feature_names = [
    'radius_worst',
    'perimeter_worst',
    'area_worst',
    'concavity_worst',
    'concave points_worst'
]

# Create number input fields
inputs = [st.number_input(f"Enter {feature}", value=0.0) for feature in feature_names]
data = np.array(inputs).reshape(1, -1)

# Prediction button
if st.button("Predict Breast Cancer"):
    result = predict_bc(data)
    label_map = {
        'M': "Malignant: Cancerous tumor — requires immediate medical attention.",
        'B': " Benign: Non-cancerous tumor — usually less dangerous."
    }
    st.success(label_map[result])
