import os
import pandas as pd
import streamlit as st
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

BASE = os.path.dirname(os.path.abspath(__file__))
FEATURES = ["Study Hours", "Previous Exam Score"]


@st.cache_resource
def load_model():
    # 1) model.pkl load karo; agar version mismatch ya koi error ho to
    # 2) CSV se dobara train kar lo (isliye app me error nahi aata)
    try:
        return joblib.load(os.path.join(BASE, "model.pkl"))
    except Exception:
        df = pd.read_csv(os.path.join(BASE, "student_exam_data.csv"))
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=5)),
        ])
        model.fit(df[FEATURES], df["Pass/Fail"])
        return model


model = load_model()

st.title("Student Exam Pass/Fail Predictor")
st.write("KNN model se predict karo ke student pass hoga ya fail.")

hours = st.number_input("Study Hours", min_value=0.0, max_value=24.0, value=5.0, step=0.5)
score = st.number_input("Previous Exam Score", min_value=0.0, max_value=100.0, value=60.0, step=1.0)

if st.button("Predict"):
    X = pd.DataFrame([[hours, score]], columns=FEATURES)
    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0][1])
    if pred == 1:
        st.success(f"Pass ✅  (probability: {proba:.0%})")
    else:
        st.error(f"Fail ❌  (pass probability: {proba:.0%})")
