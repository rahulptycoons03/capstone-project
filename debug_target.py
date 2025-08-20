import pandas as pd
import numpy as np

# Load the raw data
print("=== RAW DATA ANALYSIS ===")
raw_data = pd.read_csv("data/raw/Covid_Dataset.csv")
print(f"Raw data shape: {raw_data.shape}")
print(f"Raw data columns: {raw_data.columns.tolist()}")

# Check DATE_DIED column
print(f"\nDATE_DIED column analysis:")
print(f"Data type: {raw_data['DATE_DIED'].dtype}")
print(f"Unique values: {raw_data['DATE_DIED'].unique()}")
print(f"Value counts:\n{raw_data['DATE_DIED'].value_counts().head(10)}")

# Load the preprocessed data
print("\n=== PREPROCESSED DATA ANALYSIS ===")
try:
    preprocessed_data = pd.read_csv("data/processed/covid_preprocessed.csv")
    print(f"Preprocessed data shape: {preprocessed_data.shape}")
    print(f"Preprocessed data columns: {preprocessed_data.columns.tolist()}")
    
    # Check for DIED column
    if 'DIED' in preprocessed_data.columns:
        print(f"\nDIED column analysis:")
        print(f"Data type: {preprocessed_data['DIED'].dtype}")
        print(f"Unique values: {preprocessed_data['DIED'].unique()}")
        print(f"Value counts:\n{preprocessed_data['DIED'].value_counts()}")
    
    # Check for DATE_DIED column
    if 'DATE_DIED' in preprocessed_data.columns:
        print(f"\nDATE_DIED column analysis:")
        print(f"Data type: {preprocessed_data['DATE_DIED'].dtype}")
        print(f"Unique values: {preprocessed_data['DATE_DIED'].unique()}")
        print(f"Value counts:\n{preprocessed_data['DATE_DIED'].value_counts().head(10)}")
    
    # Check for NaN values
    print(f"\nNaN values in each column:")
    nan_counts = preprocessed_data.isnull().sum()
    print(nan_counts[nan_counts > 0])
    
except FileNotFoundError:
    print("Preprocessed data file not found")
