
# ML Assignment 2 - Classification Models

## 1. Problem Statement

The objective of this project is to implement and compare multiple machine learning 
classification models to predict whether a tumor is malignant or benign using 
a structured medical dataset. The goal is to evaluate different algorithms 
based on standard performance metrics and deploy the best-performing model 
using an interactive Streamlit web application.

---

## 2. Dataset Description

- Dataset Name: Breast Cancer Wisconsin Dataset
- Source: sklearn.datasets (originally from UCI Machine Learning Repository)
- Number of Instances: 569
- Number of Features: 30 numerical features
- Target Variable: 
    - 0 → Malignant
    - 1 → Benign

---

## 3. Machine Learning Models Implemented

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Naive Bayes (GaussianNB)
5. Random Forest (Ensemble)
6. XGBoost (Ensemble)

---

## 4. Evaluation Metrics Used

- Accuracy
- AUC Score
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

---

## 5. Model Comparison Table

| ML Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|----------|----------|-----|-----------|--------|----------|-----|
| Logistic Regression | (Fill from output) | (Fill) | (Fill) | (Fill) | (Fill) | (Fill) |
| Decision Tree | (Fill) | (Fill) | (Fill) | (Fill) | (Fill) | (Fill) |
| KNN | (Fill) | (Fill) | (Fill) | (Fill) | (Fill) | (Fill) |
| Naive Bayes | (Fill) | (Fill) | (Fill) | (Fill) | (Fill) | (Fill) |
| Random Forest | (Fill) | (Fill) | (Fill) | (Fill) | (Fill) | (Fill) |
| XGBoost | (Fill) | (Fill) | (Fill) | (Fill) | (Fill) | (Fill) |

---

## 6. Observations on Model Performance

| Model | Observation |
|--------|------------|
| Logistic Regression | Performs well due to linear separability in the dataset. |
| Decision Tree | May show slight overfitting depending on depth. |
| KNN | Performance sensitive to choice of k and feature scaling. |
| Naive Bayes | Fast training but assumes feature independence. |
| Random Forest | Strong generalization and reduced overfitting compared to Decision Tree. |
| XGBoost | Typically provides the best overall performance due to boosting technique. |

---

## 7. Streamlit Application Features

- Model selection dropdown
- Display of classification report
- Confusion matrix visualization
- Interactive frontend

---

## 8. Deployment

The application is deployed using Streamlit Community Cloud.
