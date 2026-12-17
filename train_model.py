import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("student_exam_data.csv")
X = df[["Study Hours", "Previous Exam Score"]]
y = df["Pass/Fail"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scaler + KNN ek hi Pipeline me -> alag scaler.pkl ka error nahi aayega
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5)),
])
model.fit(X_tr, y_tr)
print("Accuracy:", round(accuracy_score(y_te, model.predict(X_te)), 3))
joblib.dump(model, "model.pkl")
print("model.pkl saved")
