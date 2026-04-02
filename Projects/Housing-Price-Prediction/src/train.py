# src/train.py
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from src.config import X_TRAIN_PICKLE, Y_TRAIN_PICKLE, MODEL_FILE, MODEL_PARAMS

def train_model(X_train, y_train):
    """
    Train a regression model.
    """
    model = RandomForestRegressor(**MODEL_PARAMS)
    model.fit(X_train, y_train)
    return model

def main():
    # Load processed training data
    X_train = pd.read_pickle(X_TRAIN_PICKLE)
    y_train = pd.read_pickle(Y_TRAIN_PICKLE)
    
    # Train model
    model = train_model(X_train, y_train)
    
    # Save trained model
    # os.makedirs('./models', exist_ok=True)
    # model_path = './models/random_forest.pkl'
    
    joblib.dump(model, MODEL_FILE)
    
    print(f"Training complete. Model saved to {MODEL_FILE}")

if __name__ == "__main__":
    main()