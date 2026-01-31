import streamlit as st
import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

from models import (
    LogisticRegressionModel,
    DecisionTreeModel,
    KNNModel,
    NaiveBayesModel,
    RandomForestModel,
    XGBoostModel
)


# -------------------------------
# Streamlit Page Config
# -------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    layout="wide"
)

st.title("Heart Disease Prediction")

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["Dataset", "Model Training", "Model Evaluation", "Test Model"])

with tab1:
    st.header("Dataset")
    
    # Load training data with target column
    st.subheader("Load Training Dataset")
    
    use_default = st.checkbox("Use default dataset (heart.csv)", value=True,
                             help="Use the built-in heart disease dataset")
    
    @st.cache_data
    def load_default_data():
        return pd.read_csv("data/heart.csv")
    
    if use_default:
        df = load_default_data()
        st.success("Using default dataset: heart.csv")
    else:
        uploaded_file = st.file_uploader(
            "Upload your training dataset (CSV, with target column)", 
            type=["csv"],
            help="Upload a CSV file with features and a target column for model training"
        )
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.success(f"Successfully uploaded {uploaded_file.name}")
        else:
            st.warning("Please upload a CSV file or use the default dataset")
            st.stop()
    
    # Display dataset info and preview
    st.subheader("Dataset Information")
    col1, col2 = st.columns(2)
    col1.metric("Number of Samples", len(df))
    col2.metric("Number of Features", len(df.columns) - 1)  # Excluding target
    
    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    
    # Show basic statistics
    if st.checkbox("Show dataset statistics"):
        st.subheader("Dataset Statistics")
        st.write(df.describe())
    
    # Store data in session state for other tabs
    st.session_state['data'] = df

# -------------------------------
# Sidebar – Model Selection
# -------------------------------
st.sidebar.header("Model Configuration")

model_name = st.sidebar.selectbox(
    "Select Classification Model",
    (
        "Logistic Regression",
        "Decision Tree",
        "K-Nearest Neighbors",
        "Naive Bayes",
        "Random Forest",
        "XGBoost"
    ),
    help="Select the machine learning model to use for prediction"
)

# Add model description
def get_model_description(model_name):
    descriptions = {
        "Logistic Regression": "A linear model for binary classification",
        "Decision Tree": "A tree-based model that makes decisions based on feature thresholds",
        "K-Nearest Neighbors": "Classifies based on the k nearest data points",
        "Naive Bayes": "A probabilistic classifier based on Bayes' theorem",
        "Random Forest": "An ensemble of decision trees for improved accuracy",
        "XGBoost": "A gradient boosting framework that's highly effective"
    }
    return descriptions.get(model_name, "No description available")

st.sidebar.markdown("### Model Info")
st.sidebar.info(get_model_description(model_name))

# Initialize session state for model tracking
if 'model_trained' not in st.session_state:
    st.session_state['model_trained'] = False
    st.session_state['model'] = None
    st.session_state['y_test'] = None
    st.session_state['y_pred'] = None
    st.session_state['y_prob'] = None
    st.session_state['metrics'] = None
    st.session_state['feature_names'] = None
    st.session_state['scaler'] = None

# -------------------------------
# Load Default Dataset
# -------------------------------
@st.cache_data
def load_default_data():
    return pd.read_csv("data/heart.csv")

def feature_engineering(df):
    return df

with tab2:
    st.header("Model Training")
    
    # Check if we have data
    if 'data' not in st.session_state:
        st.warning("Please load a dataset in the 'Dataset' tab first.")
        st.stop()
    
    df = st.session_state['data']
    
    # Data Preparation
    st.subheader("Data Preparation")
    
    # Let user select target column
    target_col = st.selectbox(
        "Select target column",
        df.columns,
        index=len(df.columns) - 1 if 'target' in df.columns else 0,
        help="Select the column to use as the target variable"
    )
    
    # Get features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Feature Engineering
    feature_engineering(X)
    
    # Train-test split
    test_size = st.slider(
        "Test set size",
        min_value=0.1,
        max_value=0.5,
        value=0.2,
        step=0.05,
        help="Proportion of data to use for testing"
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y if len(y.unique()) <= 10 else None,
        random_state=42
    )
    
    # Feature scaling
    scale_features = st.checkbox(
        "Scale features",
        value=True,
        help="Scale features using Pipeline"
    )
    
    # Display dataset split info
    st.subheader("Dataset Split")
    col1, col2 = st.columns(2)
    col1.metric("Training Samples", len(X_train))
    col2.metric("Test Samples", len(X_test))

    # Model Training Section
    st.subheader("Model Training")
    
    # Add hyperparameter tuning options
    if model_name == "Logistic Regression":
        col1, col2 = st.columns(2)
        with col1:
            max_iter = st.slider("Maximum iterations", 1000, 10000, 5000, 500,
                               help="Increase if you see convergence warnings")
        with col2:
            C = st.slider("Inverse of regularization (C)", 0.001, 10.0, 1.0, 0.01,
                         help="Smaller values specify stronger regularization")
        
        model = LogisticRegressionModel(
            max_iter=max_iter,
            C=C,
            random_state=42,
            scale_features=scale_features
        )
    elif model_name == "Decision Tree":
        max_depth = st.slider("Maximum depth", 1, 20, 5, 1)
        model = DecisionTreeModel(max_depth=max_depth, random_state=42)
    elif model_name == "K-Nearest Neighbors":
        n_neighbors = st.slider("Number of neighbors (k)", 1, 20, 5, 1)
        model = KNNModel(n_neighbors=n_neighbors, scale_features=scale_features)
    elif model_name == "Naive Bayes":
        model = NaiveBayesModel(scale_features=scale_features)
    elif model_name == "Random Forest":
        n_estimators = st.slider("Number of trees", 10, 200, 100, 10)
        max_depth = st.slider("Maximum depth", 1, 30, 10, 1)
        model = RandomForestModel(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )
    elif model_name == "XGBoost":
        n_estimators = st.slider("Number of trees", 10, 200, 100, 10)
        max_depth = st.slider("Maximum depth", 1, 10, 3, 1)
        learning_rate = st.slider("Learning rate", 0.01, 0.5, 0.1, 0.01)
        model = XGBoostModel(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=42
        )
    
    # Train the model
    if st.button("Train Model"):
        with st.spinner(f"Training {model_name}..."):
            start_time = time.time()
            model.train(X_train, y_train)
            training_time = time.time() - start_time
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            f1 = f1_score(y_test, y_pred, average='weighted')
            auc = roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) == 2 else None
            mcc = matthews_corrcoef(y_test, y_pred)
            
            # Store in session state for the evaluation tab
            st.session_state['model_trained'] = True
            st.session_state['model'] = model
            st.session_state['X_test'] = X_test
            st.session_state['y_test'] = y_test
            st.session_state['y_pred'] = y_pred
            st.session_state['y_prob'] = y_prob
            st.session_state['feature_names'] = X.columns.tolist()
            st.session_state['scaler'] = model.scaler if hasattr(model, 'scaler') else None
            st.session_state['metrics'] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'auc': auc,
                'training_time': training_time,
                'mcc': mcc
            }
            
            st.success(f"Model trained successfully in {training_time:.2f} seconds!")
            st.balloons()
    
    # Show model info
    st.subheader("Model Information")
    st.json({
        "Model Type": model_name,
        "Features Used": list(X.columns),
        "Target Variable": target_col,
        "Training Samples": len(X_train),
        "Test Samples": len(X_test),
        "Feature Scaling": "Enabled" if scale_features else "Disabled"
    })

# -------------------------------
# Model Evaluation Tab
# -------------------------------
with tab3:
    st.header("Model Evaluation")
    
    if 'model_trained' not in st.session_state:
        st.warning("Please train a model in the 'Model Training' tab first.")
        st.stop()
    
    model = st.session_state['model']
    y_test = st.session_state['y_test']
    y_pred = st.session_state['y_pred']
    y_prob = st.session_state['y_prob']
    metrics = st.session_state['metrics']
    
    # Get X_test if available (for probability display)
    X_test = st.session_state.get('X_test', None)
    
    # Display metrics in a nice layout
    st.subheader("Performance Metrics")
    
    if metrics is None:
        st.warning("No metrics available. Please train a model first.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        
        if 'accuracy' in metrics:
            col1.metric("Accuracy", f"{metrics['accuracy']:.3f}" if metrics['accuracy'] is not None else "N/A")
        if 'precision' in metrics:
            col2.metric("Precision", f"{metrics['precision']:.3f}" if metrics['precision'] is not None else "N/A")
        if 'recall' in metrics:
            col3.metric("Recall", f"{metrics['recall']:.3f}" if metrics['recall'] is not None else "N/A")
        if 'f1' in metrics:
            col4.metric("F1 Score", f"{metrics['f1']:.3f}" if metrics['f1'] is not None else "N/A")
        
        if 'auc' in metrics and metrics['auc'] is not None:
            st.metric("AUC-ROC Score", f"{metrics['auc']:.3f}")
        
        if 'training_time' in metrics:
            st.metric("Training Time", f"{metrics['training_time']:.2f} seconds")
        
        if 'mcc' in metrics:
            st.metric("Matthews Correlation Coefficient", f"{metrics['mcc']:.3f}")

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    
    if y_test is None or y_pred is None:
        st.warning("No evaluation data available. Please train a model first.")
    else:
        try:
            # Get class names if available
            if hasattr(model, 'classes_'):
                class_names = [str(cls) for cls in model.classes_]
            else:
                class_names = [f"Class {i}" for i in range(len(np.unique(y_test)))]
            
            cm = confusion_matrix(y_test, y_pred)
            
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=class_names,
                yticklabels=class_names,
                ax=ax
            )
            
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("True Label")
            ax.set_title("Confusion Matrix")
            
            st.pyplot(fig)
            
        except Exception as e:
            st.error(f"Error generating confusion matrix: {str(e)}")
            st.warning("Please make sure you have trained a model with valid data.")
    
    # Classification Report
    st.subheader("Classification Report")
    
    if y_test is None or y_pred is None:
        st.warning("No evaluation data available for classification report. Please train a model first.")
    else:
        try:
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            
            # Display metrics with color coding
            def color_metric(val):
                if isinstance(val, (int, float)) and 0 <= val <= 1:
                    # Color code based on value (red to green)
                    if val > 0.7:
                        return 'color: green; font-weight: bold'
                    elif val > 0.4:
                        return 'color: orange; font-weight: bold'
                    else:
                        return 'color: red; font-weight: bold'
                return ''
            
            st.dataframe(
                report_df.style.map(color_metric)
            )
            
        except Exception as e:
            st.error(f"Error generating classification report: {str(e)}")
            st.warning("Please make sure you have trained a model with valid data and the target variable has the correct format.")
    
    # Feature Importance (for tree-based models)
    if hasattr(model, 'feature_importances_'):
        st.subheader("Feature Importance")
        
        importances = model.get_feature_importances()
        indices = np.argsort(importances)[::-1]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            x=importances[indices],
            y=[X.columns[i] for i in indices],
            palette="viridis"
        )
        ax.set_title("Feature Importances")
        ax.set_xlabel("Importance Score")
        ax.set_ylabel("Features")
        
        st.pyplot(fig)
    
    # ROC Curve (for binary classification)
    if len(np.unique(y_test)) == 2:
        from sklearn.metrics import roc_curve, auc
        
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic (ROC) Curve')
        ax.legend(loc="lower right")
        
        st.subheader("ROC Curve")
        st.pyplot(fig)
    
    # Prediction Probabilities
    st.subheader("Prediction Probabilities")
    
    if model is None:
        st.warning("No trained model available. Please train a model first.")
    elif not hasattr(model, 'predict_proba'):
        st.info("The selected model does not support probability predictions.")
    else:
        try:
            if X_test is not None and hasattr(X_test, 'shape'):
                prob_df = pd.DataFrame({
                    'True Label': y_test,
                    'Predicted Label': y_pred,
                    'Prediction Confidence': np.max(model.predict_proba(X_test), axis=1)
                })
                
                st.dataframe(prob_df.head(10))
                
                # Download predictions
                csv = prob_df.to_csv(index=False)
                st.download_button(
                    label="Download Predictions (CSV)",
                    data=csv,
                    file_name="predictions.csv",
                    mime="text/csv"
                )
            else:
                st.info("Detailed probability data not available. This requires retraining the model with the updated version.")
        except Exception as e:
            st.error(f"Error generating predictions: {str(e)}")

# -------------------------------
# Test Model Tab
# -------------------------------
with tab4:
    st.header("Test Model")
    
    # Quick download section for test data
    st.subheader("📥 Download Test Data")
    st.write("Download sample test data to test the model predictions:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Download test data without target
        try:
            test_data = pd.read_csv("data/split/test.csv")
            csv = test_data.to_csv(index=False)
            st.download_button(
                label="💾 Download Test Data (No Target)",
                data=csv,
                file_name="heart_disease_test_data.csv",
                mime="text/csv",
                help="Download test data without target column for predictions"
            )
        except FileNotFoundError:
            st.warning("Test data file not found. Please run split_data.py first.")
    
    with col2:
        # Download test data with target (for evaluation)
        try:
            test_with_target = pd.read_csv("data/split/test_with_target.csv")
            csv = test_with_target.to_csv(index=False)
            st.download_button(
                label="💾 Download Test Data (With Target)",
                data=csv,
                file_name="heart_disease_test_with_target.csv",
                mime="text/csv",
                help="Download test data with target column for evaluation"
            )
        except FileNotFoundError:
            st.warning("Test data with target file not found. Please run split_data.py first.")
    
    st.markdown("---")
    
    if 'model_trained' in st.session_state and st.session_state['model_trained']:
        st.subheader("Make Predictions on Test Data")
        
        # Get expected features from the trained model
        model = st.session_state['model']
        if model is None:
            st.error("No trained model found. Please train a model first in the 'Model Training' tab.")
            st.stop()
            
        expected_features = None
        if hasattr(model, 'feature_names_in_'):
            expected_features = model.feature_names_in_
        elif st.session_state.get('feature_names'):
            expected_features = st.session_state['feature_names']
        
        if expected_features is None:
            st.error("Could not determine the expected features from the trained model.")
            st.stop()
            
        # Show expected features to the user
        with st.expander("Expected Features"):
            st.write("Your test data should contain exactly these columns (in any order):")
            st.code("\n".join(sorted(expected_features)))
            
            # Create a sample CSV with expected columns
            sample_data = {col: [] for col in expected_features}
            sample_df = pd.DataFrame(sample_data)
            csv = sample_df.to_csv(index=False)
            
            st.download_button(
                label="📥 Download Sample CSV Template",
                data=csv,
                file_name="test_data_template.csv",
                mime="text/csv",
                help="Download a template CSV with the expected column structure"
            )
        
        st.markdown("---")
        st.subheader("Upload Test Data")
        
        test_df = None  # Initialize test_df
        
        uploaded_file = st.file_uploader(
            "Upload your test data (CSV)",
            type=["csv"],
            help="Upload a CSV file containing test data with the features shown above"
        )
        
        if uploaded_file is not None:
            try:
                # Read and validate the uploaded file
                original_test_df = pd.read_csv(uploaded_file)
                
                if original_test_df.empty:
                    st.error("The uploaded file is empty.")
                    st.stop()
                
                # Check if we have ground truth for metrics calculation
                has_ground_truth = 'target' in original_test_df.columns
                
                # Check for missing/extra features (excluding target if present)
                test_df = original_test_df.drop('target', axis=1) if has_ground_truth else original_test_df
                
                missing = set(expected_features) - set(test_df.columns)
                extra = set(test_df.columns) - set(expected_features)
                
                if missing or extra:
                    error_msg = []
                    if missing:
                        error_msg.append(f"Missing columns: {', '.join(sorted(missing))}")
                    if extra:
                        error_msg.append(f"Extra columns (will be ignored): {', '.join(sorted(extra))}")
                    
                    st.error("\n\n".join(error_msg))
                    
                    # Allow continuing with extra columns (they'll be dropped)
                    if not missing:
                        if st.checkbox("Continue with extra columns? (They will be ignored)"):
                            test_df = test_df[list(expected_features)]
                        else:
                            st.stop()
                    else:
                        st.stop()
                
                # Check for missing values
                if test_df.isnull().any().any():
                    missing_count = test_df.isnull().sum().sum()
                    st.warning(f"Warning: Found {missing_count} missing values in the dataset.")
                    
                    if st.checkbox("Show rows with missing values"):
                        st.dataframe(test_df[test_df.isnull().any(axis=1)])
                
                st.success("Test data validated successfully!")
                
                # Store original dataframe with target for metrics calculation
                if has_ground_truth:
                    st.session_state['original_test_df'] = original_test_df
                
            except pd.errors.EmptyDataError:
                st.error("The uploaded file is empty or not a valid CSV.")
            except pd.errors.ParserError:
                st.error("Could not parse the CSV file. Please check the file format.")
            except Exception as e:
                st.error(f"An error occurred: {str(e)}")
                st.exception(e)  # Show full error for debugging
        
        # Make predictions if we have test data
        if test_df is not None:
            # Make predictions (model handles scaling internally)
            with st.spinner("Making predictions..."):
                test_predictions = model.predict(test_df)
                test_probabilities = model.predict_proba(test_df) if hasattr(model, 'predict_proba') else None
                
                # Create results dataframe
                result_df = test_df.copy()
                result_df["Prediction"] = test_predictions
                
                # Add probability of the predicted class if available
                if test_probabilities is not None:
                    result_df["Confidence"] = np.max(test_probabilities, axis=1)
                    result_df["Confidence"] = result_df["Confidence"].apply(lambda x: f"{x*100:.1f}%")
                
                # Display results
                st.subheader("Prediction Results")
                st.dataframe(result_df)
                
                # Calculate and display test metrics if we have ground truth
                if 'original_test_df' in st.session_state and 'target' in st.session_state['original_test_df'].columns:
                    st.subheader("Test Performance Metrics")
                    
                    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, matthews_corrcoef
                    
                    original_test_df = st.session_state['original_test_df']
                    y_true = original_test_df['target']
                    y_pred = test_predictions
                    
                    # Calculate metrics
                    test_accuracy = accuracy_score(y_true, y_pred)
                    test_precision = precision_score(y_true, y_pred, average='weighted')
                    test_recall = recall_score(y_true, y_pred, average='weighted')
                    test_f1 = f1_score(y_true, y_pred, average='weighted')
                    test_mcc = matthews_corrcoef(y_true, y_pred)
                    
                    # Calculate AUC if probabilities are available
                    test_auc = None
                    if test_probabilities is not None:
                        test_auc = roc_auc_score(y_true, test_probabilities[:, 1])
                    
                    # Display metrics
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Test Accuracy", f"{test_accuracy:.3f}")
                    col2.metric("Test Precision", f"{test_precision:.3f}")
                    col3.metric("Test Recall", f"{test_recall:.3f}")
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Test F1 Score", f"{test_f1:.3f}")
                    col2.metric("Test MCC", f"{test_mcc:.3f}")
                    if test_auc is not None:
                        col3.metric("Test AUC", f"{test_auc:.3f}")
                    
                    # Show confusion matrix
                    st.subheader("Confusion Matrix")
                    from sklearn.metrics import confusion_matrix
                    import seaborn as sns
                    import matplotlib.pyplot as plt
                    
                    cm = confusion_matrix(y_true, y_pred)
                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                              xticklabels=['No Disease', 'Disease'],
                              yticklabels=['No Disease', 'Disease'])
                    ax.set_title('Test Data Confusion Matrix')
                    ax.set_ylabel('Actual')
                    ax.set_xlabel('Predicted')
                    st.pyplot(fig)
                    plt.close()
                
                # Download results
                csv = result_df.to_csv(index=False)
                st.download_button(
                    label="Download Predictions (CSV)",
                    data=csv,
                    file_name=f"predictions_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
    else:
        st.info("Please train a model in the 'Model Training' tab before making predictions.")
