"""
Data loader module for COVID-19 dataset
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class COVIDDataLoader:
    """Class to load and explore COVID-19 dataset"""
    
    def __init__(self, data_path):
        """
        Initialize the data loader
        
        Args:
            data_path (str): Path to the COVID-19 dataset CSV file
        """
        self.data_path = Path(data_path)
        self.data = None
        self.data_info = {}
        
    def load_data(self):
        """
        Load the COVID-19 dataset
        
        Returns:
            pd.DataFrame: Loaded dataset
        """
        try:
            self.data = pd.read_csv(self.data_path)
            print(f"Dataset loaded successfully! Shape: {self.data.shape}")
            return self.data
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return None
    
    def get_basic_info(self):
        """
        Get basic information about the dataset
        
        Returns:
            dict: Basic dataset information
        """
        if self.data is None:
            print("Please load the data first using load_data()")
            return {}
        
        self.data_info = {
            'shape': self.data.shape,
            'columns': list(self.data.columns),
            'dtypes': self.data.dtypes.to_dict(),
            'memory_usage': self.data.memory_usage(deep=True).sum(),
            'null_counts': self.data.isnull().sum().to_dict(),
            'duplicate_rows': self.data.duplicated().sum()
        }
        
        return self.data_info
    
    def get_variable_categories(self):
        """
        Categorize variables as numeric or categorical
        
        Returns:
            dict: Variable categorization
        """
        if self.data is None:
            print("Please load the data first using load_data()")
            return {}
        
        numeric_cols = []
        categorical_cols = []
        
        for col in self.data.columns:
            if self.data[col].dtype in ['int64', 'float64']:
                numeric_cols.append(col)
            else:
                categorical_cols.append(col)
        
        return {
            'numeric': numeric_cols,
            'categorical': categorical_cols,
            'numeric_count': len(numeric_cols),
            'categorical_count': len(categorical_cols)
        }
    
    def get_data_dictionary(self):
        """
        Create a data dictionary for the dataset
        
        Returns:
            pd.DataFrame: Data dictionary
        """
        if self.data is None:
            print("Please load the data first using load_data()")
            return None
        
        data_dict = []
        
        for col in self.data.columns:
            col_info = {
                'Variable': col,
                'Data_Type': str(self.data[col].dtype),
                'Missing_Count': self.data[col].isnull().sum(),
                'Missing_Percentage': round(self.data[col].isnull().sum() / len(self.data) * 100, 2),
                'Unique_Values': self.data[col].nunique(),
                'Sample_Values': str(list(self.data[col].dropna().unique()[:5]))
            }
            
            if self.data[col].dtype in ['int64', 'float64']:
                col_info.update({
                    'Min': self.data[col].min(),
                    'Max': self.data[col].max(),
                    'Mean': round(self.data[col].mean(), 2) if self.data[col].dtype == 'float64' else 'N/A'
                })
            
            data_dict.append(col_info)
        
        return pd.DataFrame(data_dict)
    
    def get_sample_data(self, n_samples=5):
        """
        Get sample data for exploration
        
        Args:
            n_samples (int): Number of samples to return
            
        Returns:
            pd.DataFrame: Sample data
        """
        if self.data is None:
            print("Please load the data first using load_data()")
            return None
        
        return self.data.sample(n=n_samples, random_state=42)
    
    def save_processed_data(self, data, filename, output_dir):
        """
        Save processed data to specified directory
        
        Args:
            data (pd.DataFrame): Data to save
            filename (str): Name of the file
            output_dir (str): Output directory path
        """
        output_path = Path(output_dir) / filename
        data.to_csv(output_path, index=False)
        print(f"Data saved to: {output_path}")

if __name__ == "__main__":
    # Example usage
    loader = COVIDDataLoader("data/raw/Covid_Dataset.csv")
    data = loader.load_data()
    
    if data is not None:
        print("\n=== Basic Dataset Information ===")
        basic_info = loader.get_basic_info()
        for key, value in basic_info.items():
            print(f"{key}: {value}")
        
        print("\n=== Variable Categories ===")
        categories = loader.get_variable_categories()
        for key, value in categories.items():
            print(f"{key}: {value}")
        
        print("\n=== Data Dictionary ===")
        data_dict = loader.get_data_dictionary()
        print(data_dict)
        
        print("\n=== Sample Data ===")
        sample = loader.get_sample_data(3)
        print(sample)
