# src/preprocess.py
import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import sklearn
from src.config import ENCODER_FILE, PROCESSED_DATA_DIR, RANDOM_STATE, SCALER_FILE, TARGET_COLUMN, TEST_SIZE, TRAIN_PICKLE, TEST_PICKLE, X_TEST_PICKLE, X_TRAIN_PICKLE, X_VALID_PICKLE, Y_TRAIN_PICKLE, Y_VALID_PICKLE

def preprocess_data(train: pd.DataFrame, test: pd.DataFrame):
    """
    Preprocess train and test data for ML pipeline.
    Handles numeric and categorical features separately, fills missing values,
    applies one-hot encoding, and scales features.

    Returns:
        X_train_scaled, X_valid_scaled, y_train, y_valid, X_test_scaled, scaler, encoder
    """

    y = train[TARGET_COLUMN]
    X = train.drop(columns=[TARGET_COLUMN])

    # Separate numeric and categorical columns
    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns
    categorical_cols = X.select_dtypes(include=['object', 'str', 'category']).columns

    # Fill missing values
    X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())
    test[numeric_cols] = test[numeric_cols].fillna(X[numeric_cols].median())

    X[categorical_cols] = X[categorical_cols].fillna(X[categorical_cols].mode().iloc[0])
    test[categorical_cols] = test[categorical_cols].fillna(X[categorical_cols].mode().iloc[0])

    # One-hot encode categorical features
    if sklearn.__version__ >= "1.2":
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    else:
        encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')

    X_cat = encoder.fit_transform(X[categorical_cols])
    X_test_cat = encoder.transform(test[categorical_cols])

    # Combine numeric + categorical features
    X_numeric = X[numeric_cols].to_numpy()
    X_test_numeric = test[numeric_cols].to_numpy()
    X_combined = np.hstack([X_numeric, X_cat])
    X_test_combined = np.hstack([X_test_numeric, X_test_cat])

    # Split train into train/validation
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_combined, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_valid_scaled = scaler.transform(X_valid)
    X_test_scaled = scaler.transform(X_test_combined)

    return X_train_scaled, X_valid_scaled, y_train, y_valid, X_test_scaled, scaler, encoder

def main():
    # Load raw pickled data
    train = pd.read_pickle(TRAIN_PICKLE)
    test = pd.read_pickle(TEST_PICKLE)

    # Preprocess
    X_train_scaled, X_valid_scaled, y_train, y_valid, X_test_scaled, scaler, encoder = preprocess_data(train, test)

    # Save processed data
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    pd.to_pickle(X_train_scaled, X_TRAIN_PICKLE)
    pd.to_pickle(X_valid_scaled, X_VALID_PICKLE)
    pd.to_pickle(y_train, Y_TRAIN_PICKLE)
    pd.to_pickle(y_valid, Y_VALID_PICKLE)
    pd.to_pickle(X_test_scaled, X_TEST_PICKLE)

    # Save scaler and encoder
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump(encoder, ENCODER_FILE)

    print("Preprocessing complete. Processed data, scaler, and encoder saved.")

if __name__ == "__main__":
    main()