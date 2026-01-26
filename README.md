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

### Dataset Characteristics:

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


## Machine Learning Models Used

The following six classification models were implemented on the same dataset:

1. Logistic Regression

2. Decision Tree Classifier

3. K-Nearest Neighbors (KNN)

4. Naive Bayes (Gaussian)

5. Random Forest (Ensemble Model)

6. XGBoost (Ensemble Model)

### Data Preprocessing

Dataset was split into 80% training and 20% testing sets.
Feature scaling (StandardScaler) was applied for distance-based models such as Logistic Regression, KNN and Naive Bayes.
Feature scaling (OneHotEncoder) was applied to all the models for categorical features.


### Evaluation Metrics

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
| Decision Tree       | 0.873    | 0.933 | 0.874    | 0.873   | 0.873   | 0.747 |
| K-Nearest Neighbors | 0.863    | 0.963 | 0.864    | 0.863   | 0.863   | 0.727 |
| Naive Bayes         |  0.829   | 0.904 | 0.831   | 0.829  | 0.829   | 0.660 |
| Random Forest       |   0.966  | 0.993 | 0.966    | 0.966   | 0.966   | 0.932 |
| XGBoost             |  0.976   | 0.987 | 0.976    | 0.976   | 0.976   | 0.951 |


### Observations on Model Performance

| ML Model            | Observation                                                                                                    |
| ------------------- | -------------------------------------------------------------------------------------------------------------- |
| Logistic Regression | Achieved 81% accuracy with high AUC (0.93), indicating good class separability. However, lower MCC suggests limited ability to capture non-linear patterns.   |
| Decision Tree       | Performed well with 87.3% accuracy by capturing non-linear relationships, but is more prone to overfitting compared to ensemble models.   |
| K-Nearest Neighbors | Achieved high AUC (0.963) and good accuracy, but performance is sensitive to feature scaling and choice of k value.   |
| Naive Bayes         | Delivered moderate performance due to the assumption of feature independence, which may not hold for correlated medical features.  |
| Random Forest       | Initially Achieved perfect scores across all metrics, indicating potential overfitting or data leakage. After hyperparameter tuning with controlled tree depth and minimum sample constraints, the model performed well with 96.6% accuracy and 99.3% AUC. |
| XGBoost             | Achieved the highest AUC (0.987) and good accuracy, indicating strong generalization and effective handling of feature interactions. |


## Streamlit Web Application

The project includes an interactive Streamlit web application deployed on Streamlit Community Cloud.

### App Features

CSV dataset upload option for training & testing with Training and Testing mode.

Model selection dropdown

Model Training with model parameters tuning

Display of evaluation metrics and download option for predicted probabilities.

Confusion matrix and classification report visualization


## Deployment

The application is deployed using Streamlit Community Cloud

The assignment was executed on BITS Virtual Lab, and a screenshot has been included in the submission PDF as proof.


