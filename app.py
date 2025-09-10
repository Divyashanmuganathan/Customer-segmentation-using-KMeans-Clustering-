import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.cluster import KMeans  # ✅ Import KMeans

# ✅ Load pre-trained model
model = joblib.load(r"C:/Users/Yashvanth/OneDrive/Desktop/kMeans clustering/kmeans_model.pkl")

# ✅ Prediction function
def predict_segment(income, score):
    features = np.array([[income, score]])
    segment = model.predict(features)[0]   # use the loaded model
    segment_labels = {
        0: 'Cluster 0',
        1: 'Cluster 1',
        2: 'Cluster 2',
        3: 'Cluster 3',
        4: 'Cluster 4'
    }
    return segment_labels.get(segment, f'Unknown Cluster {segment}')

# ✅ Streamlit App UI
st.title("Customer Segmentation Predictor")
st.write("Enter the Annual Income and Spending Score to predict the customer segment.")

# ✅ Input sliders
income = st.slider("Annual Income (k$)", 0, 200, 50)
score = st.slider("Spending Score (1-100)", 0, 100, 50)

# ✅ Predict button
if st.button("Predict Segment"):
    result = predict_segment(income, score)
    st.success(f"Predicted Customer Segment: {result}")

