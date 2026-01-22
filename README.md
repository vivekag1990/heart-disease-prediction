# heart-disease-prediction
Heart Disease Prediction Model - ML Program

## Kaggle Dataset
[https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)


## Problem Statement
Cardiovascular diseases are among the leading causes of death worldwide. Early detection of heart disease plays a crucial role in reducing mortality by enabling timely medical intervention. However, manual diagnosis based on clinical parameters can be time-consuming and prone to human error.

The objective of this project is to build a machine learning–based classification system that predicts whether a patient is likely to have heart disease based on various medical attributes such as age, blood pressure, cholesterol level, and heart rate. Multiple classification models are implemented and evaluated to identify the most effective model for heart disease prediction.

## Dataset Description 
The dataset used in this project is the Heart Disease Dataset obtained from Kaggle, which is based on the UCI Heart Disease repository.

Dataset Link:
[https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)

Dataset Characteristics:

Total Instances: ~1000 records

Number of Features: 13 clinical attributes

Target Variable:

0 → No heart disease

1 → Presence of heart disease

| Feature Name | Description                   |
| ------------ | ----------------------------- |
| age          | Age of the patient            |
| sex          | Gender (1 = male, 0 = female) |
| cp           | Chest pain type               |
| trestbps     | Resting blood pressure        |
| chol         | Serum cholesterol             |
| fbs          | Fasting blood sugar           |
| restecg      | Resting ECG results           |
| thalach      | Maximum heart rate achieved   |
| exang        | Exercise-induced angina       |
| oldpeak      | ST depression                 |
| slope        | Slope of ST segment           |
| ca           | Number of major vessels       |
| thal         | Thalassemia                   |
| target       | Heart disease indicator       |


### Models Used and Evaluation Metrics 

The following six classification models were implemented on the same dataset:

Logistic Regression

Decision Tree Classifier

K-Nearest Neighbors (KNN)

Naive Bayes (Gaussian)

Random Forest (Ensemble Model)

XGBoost (Ensemble Model)

### Evaluation Metrics Used

For each model, the following metrics were calculated:

Accuracy

AUC Score

Precision

Recall

F1 Score

Matthews Correlation Coefficient (MCC)

Weighted metrics were used where applicable to handle class imbalance

| ML Model            | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
| ------------------- | -------- | --- | --------- | ------ | -------- | --- |
| Logistic Regression |    0.810 |0.930| 0.822     | 0.810   | 0.807   | 0.631 |
| Decision Tree       |          |     |           |        |          |     |
| K-Nearest Neighbors |          |     |           |        |          |     |
| Naive Bayes         |          |     |           |        |          |     |
| Random Forest       |          |     |           |        |          |     |
| XGBoost             |          |     |           |        |          |     |


### Observations on Model Performance

| ML Model            | Observation                                                                                                    |
| ------------------- | -------------------------------------------------------------------------------------------------------------- |
| Logistic Regression | Performs well as a baseline model due to linear separability of features and provides good interpretability.   |
| Decision Tree       | Captures non-linear relationships but tends to overfit the training data.                                      |
| K-Nearest Neighbors | Sensitive to feature scaling and performs moderately depending on the choice of k value.                       |
| Naive Bayes         | Works efficiently but assumes feature independence, which may not always hold true for medical data.           |
| Random Forest       | Improves performance by reducing overfitting through ensemble learning and shows strong generalization.        |
| XGBoost             | Achieves the best overall performance due to gradient boosting and effective handling of feature interactions. |
