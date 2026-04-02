# src/config.py

import os

# ----------------------------
# Data paths
# ----------------------------
RAW_DATA_DIR = os.path.join('./data/', 'raw')
PROCESSED_DATA_DIR = os.path.join('./data/', 'processed')
MODEL_DIR = './models'

TRAIN_CSV = os.path.join(RAW_DATA_DIR, 'train.csv')
TEST_CSV = os.path.join(RAW_DATA_DIR, 'test.csv')

TRAIN_PICKLE = os.path.join(PROCESSED_DATA_DIR, 'train.pkl')
TEST_PICKLE = os.path.join(PROCESSED_DATA_DIR, 'test.pkl')

X_TRAIN_PICKLE = os.path.join(PROCESSED_DATA_DIR, 'X_train.pkl')
X_VALID_PICKLE = os.path.join(PROCESSED_DATA_DIR, 'X_valid.pkl')
Y_TRAIN_PICKLE = os.path.join(PROCESSED_DATA_DIR, 'y_train.pkl')
Y_VALID_PICKLE = os.path.join(PROCESSED_DATA_DIR, 'y_valid.pkl')
X_TEST_PICKLE = os.path.join(PROCESSED_DATA_DIR, 'X_test.pkl')

SCALER_FILE = os.path.join(PROCESSED_DATA_DIR, 'scaler.pkl')
ENCODER_FILE = os.path.join(PROCESSED_DATA_DIR, 'encoder.pkl')

MODEL_FILE = os.path.join(MODEL_DIR, 'random_forest.pkl')

# ----------------------------
# ML Settings
# ----------------------------
TARGET_COLUMN = 'SalePrice'   # Update if your dataset has a different target
TEST_SIZE = 0.2               # Fraction of training data used for validation
RANDOM_STATE = 42             # For reproducibility

# ----------------------------
# Model Hyperparameters
# ----------------------------
MODEL_PARAMS = {
    'n_estimators': 100,
    'random_state': RANDOM_STATE
}