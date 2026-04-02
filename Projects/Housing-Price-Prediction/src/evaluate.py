# src/evaluate.py
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_squared_error, r2_score
from src.config import MODEL_FILE, Y_VALID_PICKLE, X_VALID_PICKLE

def evaluate_model(model, X_valid, y_valid):
    predictions = model.predict(X_valid)
    mse = mean_squared_error(y_valid, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_valid, predictions)
    
    print(f"Validation MSE: {mse:.4f}")
    print(f"Validation RMSE: {rmse:.4f}")
    print(f"Validation R2: {r2:.4f}")

def main():
    # Load processed validation data
    X_valid = pd.read_pickle(X_VALID_PICKLE)
    y_valid = pd.read_pickle(Y_VALID_PICKLE)
    
    # Load trained model
    model = joblib.load(MODEL_FILE)
    
    # Evaluate model
    evaluate_model(model, X_valid, y_valid)

if __name__ == "__main__":
    main()