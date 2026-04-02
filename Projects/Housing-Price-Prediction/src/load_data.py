# src/load_data.py
import pandas as pd
import os
from src.config import PROCESSED_DATA_DIR, TRAIN_PICKLE, TEST_PICKLE, TRAIN_CSV, TEST_CSV
def main():
    # Load raw CSVs
    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(TEST_CSV)
    
    # Create processed data folder
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    
    # Save as pickle (faster load later)
    train.to_pickle(TRAIN_PICKLE)
    test.to_pickle(TEST_PICKLE)
    
    print("Raw CSVs loaded and saved as pickle files.")

if __name__ == "__main__":
    main()