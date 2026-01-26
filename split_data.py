import pandas as pd
from sklearn.model_selection import train_test_split
import os

def split_data():
    """Split heart.csv into training and test datasets"""
    
    # Load the full dataset
    df = pd.read_csv('data/heart.csv')
    
    # Separate features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split the data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Create training dataset (with target)
    train_df = pd.concat([X_train, y_train], axis=1)
    
    # Create test dataset (without target for prediction)
    test_df = X_test.copy()
    
    # Also create test dataset with target for evaluation (local use)
    test_with_target_df = pd.concat([X_test, y_test], axis=1)
    
    # Save the datasets
    os.makedirs('data/split', exist_ok=True)
    
    train_df.to_csv('data/split/train.csv', index=False)
    test_df.to_csv('data/split/test.csv', index=False)
    test_with_target_df.to_csv('data/split/test_with_target.csv', index=False)
    
    print(f"Original dataset: {len(df)} records")
    print(f"Training dataset: {len(train_df)} records (saved as train.csv)")
    print(f"Test dataset (no target): {len(test_df)} records (saved as test.csv)")
    print(f"Test dataset (with target): {len(test_with_target_df)} records (saved as test_with_target.csv)")
    
    # Display class distribution
    print(f"\nClass distribution:")
    print(f"Original: {y.value_counts().to_dict()}")
    print(f"Train: {y_train.value_counts().to_dict()}")
    print(f"Test: {y_test.value_counts().to_dict()}")

if __name__ == "__main__":
    split_data()
