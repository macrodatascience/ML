# 🏠 House Price Prediction — Machine Learning Project

## 📌 Project Overview

This project implements a complete machine learning pipeline to predict house prices using the Kaggle House Prices dataset.

The objective is to analyze housing features, identify key drivers of price, and build a predictive model capable of estimating house sale prices accurately.

This project is designed in a production-ready modular structure, covering data ingestion, preprocessing, model training, evaluation, and prediction.
---

# 📊 Dataset

Dataset used: House Prices — Advanced Regression Techniques (Kaggle)

The dataset contains detailed information about residential homes, including:

* Lot size and area
* Year built and renovation details
* Number of rooms and bathrooms
* Neighborhood and location features
* Garage and basement details
* Exterior and interior quality

Target variable:

- SalePrice (continuous value representing house price)
---

# ⚙️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib

---

# 🔎 Machine Learning Workflow

## 1. Data Loading

* Loaded raw data from `train.csv` and `test.csv`
* Saved datasets as **pickle files** for faster processing
* Ensured separation between raw and processed data

---

## 2. Data Preprocessing

Visualizations were created to understand relationships between features and survival.

* Separated **numeric and categorical features**
* Handled missing values:
    - Filled with Median for numeric features
    - Filled with Mode for categorical features
* Applied **One-Hot Encoding** for categorical variables
* Scaled features using **StandardScaler**
* Split training data into:
    - Training set
    - Validation set

---

## 3. Feature Engineering

* Encoded categorical variables using OneHotEncoder
* Combined numeric and encoded features into a single feature matrix
* Prepared data for model training

---

# 🤖 Model Development

**Random Forest Regressor**

An ensemble learning model used for regression based prediction tasks.

Steps:

* Train model on processed training data
* Learn non-linear relationships between features and house prices
* Save trained model for reuse

---

# 📈 Model Evaluation

Model performance was evaluated using:

* Mean Squared Error (MSE)
* R² Score (Coefficient of Determination)

Evaluation was performed on the validation dataset, ensuring the model generalizes well to unseen data.

---

# 🔍 Prediction on Test Data

* The trained model was used to generate predictions on unseen test dataset
* Predictions were saved as a CSV file:

```data/processed/test_predictions.csv
```
This file can be used for further analysis.

---

#⚡ Pipeline Design (Production Mode)

This project follows a **modular pipeline architecture**:

1. Load raw data
2. Preprocess and transform features
3. Train model
4. Evaluate performance
5. Generate predictions

Each step is implemented as a separate script for scalability and maintainability.

# 📂 Project Structure

```
Housing-Price-Prediction
│
├── data
│   ├
│   └── raw
│   ├    ├── train.csv
│   ├    └── test.csv
│   ├── processed
│        ├── *.pkl
│        └── test_predictions.csv
│
├── src
│   ├── __init__.py
│   ├── config.py
│   ├── load_data.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models
│   └── random_forest.pkl
│
├── .venv
│
└── README.md

```

# 🚀 How to Run the Pipeline

From the project root directory:

```bash
python -m src.load_data
python -m src.preprocess
python -m src.train
python -m src.evaluate
python -m src.predict
```
---

# 📊 Final Model Performance

The Random Forest Regressor model was evaluated on the validation dataset.

* Root Mean Squared Error (RMSE): $29.5 K
* R² Score: 0.8863

Evaluation metrics show a high R2 score confirming strong prediction performance of the model.
RMSE of $29.5 K is within the practical error range for house prices. 

---
# 🧠 Key Skills Demonstrated

* Data Preprocessing (numeric + categorical handling)
* Feature Engineering
* Machine Learning Pipeline Design
* Model Training & Evaluation
* Production-ready Code Structure
* Serialization (Pickle & Joblib)
* Modular Python Development

---

# 📌 Future Improvements

* Implement advanced models (XGBoost, LightGBM)
* Add cross-validation
* Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
* Build an inference pipeline for real-time predictions
* Deploy model using Flask/FastAPI
* Add experiment tracking (MLflow)

---

# 📚 Author: Naveen Kumar K

Data Science / Machine Learning Project
