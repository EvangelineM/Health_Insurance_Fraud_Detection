# Health Insurance Fraud Detection

This project focuses on identifying potentially fraudulent health insurance providers using historical claim data and machine learning techniques.

## Overview

Health insurance fraud leads to significant financial losses and inefficient claim processing.
This project analyzes provider level claim behavior to distinguish between genuine and fraudulent providers based on their billing patterns.

## Approach

- Combined inpatient, outpatient, beneficiary, and provider datasets to create a provider level analytical view.
- Performed data cleaning and feature engineering on claim amounts, claim frequency, and claim duration.
- Addressed class imbalance using SMOTE to improve fraud detection performance.
- Trained an XGBoost classification model to identify fraudulent providers.
- Built a Streamlit based web interface to visualize predictions and model outcomes.

## Model Performance

- Classification Accuracy: **82%**

## Repository Structure

- `app.py` – Streamlit application for fraud prediction and visualization
- `model_training.ipynb` – Data preprocessing, feature engineering, model training, and evaluation (Google Colab)
- `data/` – Dataset directory (excluded from version control)
- `model/` – Trained model artifacts (excluded from version control)

## Running the Application

```bash
pip install -r requirements.txt
streamlit run app.py
```

Note:
Model training was performed in Google Colab.
Dataset and trained model files are excluded from the repository.
