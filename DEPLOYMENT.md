# Streamlit Cloud Deployment Guide

## Overview
This heart disease prediction app is now ready for Streamlit Cloud deployment with separate training and testing modes.

## Requirements
- **Python Version**: 3.10+ (Streamlit Cloud compatible)
- **Dependencies**: All specified in `pyproject.toml` and `requirements.txt`

## Data Files Created
- `data/split/train.csv` - Training dataset with target column (820 records)
- `data/split/test.csv` - Test dataset WITHOUT target column (205 records) 
- `data/split/test_with_target.csv` - Test dataset with target for local testing (205 records)

## For Streamlit Cloud Deployment

### Training Mode (Local Development)
1. Use **Training Mode** in the Dataset tab
2. Upload training data WITH target column or use default `heart.csv`
3. Train models in Model Training tab
4. Evaluate performance in Model Evaluation tab

### Testing Mode (Streamlit Cloud)
1. Switch to **Testing Mode** in the Dataset tab
2. Upload test data WITHOUT target column (use `data/split/test.csv`)
3. Go to **Test Model** tab to make predictions
4. Download prediction results with confidence scores

## Test Data Format
The test data should contain ONLY these columns (no target column):
```
age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal
```

## Deployment Steps
1. Push code to GitHub repository
2. Connect to Streamlit Cloud
3. The app will automatically:
   - Allow users to upload test data without target column
   - Use pre-trained models (if you save them) or require training
   - Generate predictions on test data
   - Provide downloadable results

## Key Features for Cloud Deployment
- **Mode Selection**: Clear distinction between training and testing modes
- **Test Data Validation**: Ensures test data has correct format (no target column)
- **Prediction Download**: Results can be downloaded as CSV
- **Feature Validation**: Checks uploaded test data against expected features
