# src/predict.py
import pandas as pd
import joblib
import os
from src.config import X_TEST_PICKLE, MODEL_FILE, PROCESSED_DATA_DIR

def main():
    # Load preprocessed test data
    X_test = pd.read_pickle(X_TEST_PICKLE)
    
    # Load trained model
    model = joblib.load(MODEL_FILE)
    
    # Make predictions
    predictions = model.predict(X_test)
    
    # Save predictions to CSV
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    output_file = os.path.join(PROCESSED_DATA_DIR, 'test_predictions.csv')
    pd.DataFrame({'SalePrice': predictions}).to_csv(output_file, index=False)
    
    print(f"Predictions saved to {output_file}")

if __name__ == "__main__":
    main()