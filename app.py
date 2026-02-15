
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

st.title("Breast Cancer Classification App")

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model_option = st.selectbox(
    "Select Model",
    ["Logistic Regression", "Decision Tree", "KNN", "Naive Bayes", "Random Forest", "XGBoost"]
)

def get_model(name):
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=5000)
    elif name == "Decision Tree":
        return DecisionTreeClassifier()
    elif name == "KNN":
        return KNeighborsClassifier()
    elif name == "Naive Bayes":
        return GaussianNB()
    elif name == "Random Forest":
        return RandomForestClassifier()
    else:
        return XGBClassifier(eval_metric='logloss')

model = get_model(model_option)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))

st.subheader("Confusion Matrix")
st.write(confusion_matrix(y_test, y_pred))
