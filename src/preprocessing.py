"""
Data preprocessing module for COVID-19 dataset
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

class COVIDDataPreprocessor:
    """Class to preprocess COVID-19 dataset"""
    
    def __init__(self, data):
        """
        Initialize the preprocessor
        
        Args:
            data (pd.DataFrame): Input dataset
        """
        self.data = data.copy()
        self.original_shape = data.shape
        self.preprocessing_steps = []
        self.label_encoders = {}
        self.scalers = {}
        
    def analyze_missing_values(self):
        """
        Analyze missing values in the dataset
        
        Returns:
            dict: Missing value analysis
        """
        missing_analysis = {}
        
        for col in self.data.columns:
            missing_count = self.data[col].isnull().sum()
            missing_pct = (missing_count / len(self.data)) * 100
            
            missing_analysis[col] = {
                'missing_count': missing_count,
                'missing_percentage': round(missing_pct, 2),
                'data_type': str(self.data[col].dtype)
            }
        
        return missing_analysis
    
    def handle_missing_values(self, strategy='auto'):
        """
        Handle missing values based on strategy
        
        Args:
            strategy (str): Strategy for handling missing values
                           'auto': Automatic based on data type
                           'drop': Drop rows with missing values
                           'impute': Impute missing values
        """
        if strategy == 'drop':
            self.data = self.data.dropna()
            self.preprocessing_steps.append(f"Removed rows with missing values. New shape: {self.data.shape}")
            
        elif strategy == 'impute':
            # Separate numeric and categorical columns
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            categorical_cols = self.data.select_dtypes(include=['object']).columns
            
            # Impute numeric columns with median
            if len(numeric_cols) > 0:
                numeric_imputer = SimpleImputer(strategy='median')
                self.data[numeric_cols] = numeric_imputer.fit_transform(self.data[numeric_cols])
                self.preprocessing_steps.append(f"Imputed numeric columns with median: {list(numeric_cols)}")
            
            # Impute categorical columns with mode
            if len(categorical_cols) > 0:
                categorical_imputer = SimpleImputer(strategy='most_frequent')
                self.data[categorical_cols] = categorical_imputer.fit_transform(self.data[categorical_cols])
                self.preprocessing_steps.append(f"Imputed categorical columns with mode: {list(categorical_cols)}")
                
        elif strategy == 'auto':
            # Handle special cases first
            self._handle_special_missing_values()
            
            # Then apply appropriate strategy
            missing_pct = self.data.isnull().sum().sum() / (self.data.shape[0] * self.data.shape[1]) * 100
            
            if missing_pct < 5:
                self.handle_missing_values('impute')
            elif missing_pct < 30:
                self.handle_missing_values('impute')
            else:
                self.handle_missing_values('drop')
    
    def _handle_special_missing_values(self):
        """Handle special missing value patterns in COVID data"""
        # Handle DATE_DIED column (9999-99-99 indicates no death)
        if 'DATE_DIED' in self.data.columns:
            self.data['DATE_DIED'] = self.data['DATE_DIED'].replace('9999-99-99', np.nan)
            self.data['DIED'] = self.data['DATE_DIED'].isna().astype(int)
            self.preprocessing_steps.append("Created DIED binary variable from DATE_DIED")
        
        # Handle other special missing value codes
        special_codes = ['97', '98', '99', '999']
        for col in self.data.columns:
            if self.data[col].dtype == 'object':
                for code in special_codes:
                    if code in self.data[col].values:
                        self.data[col] = self.data[col].replace(code, np.nan)
        
        self.preprocessing_steps.append("Replaced special missing value codes with NaN")
    
    def remove_duplicates(self):
        """Remove duplicate rows"""
        initial_count = len(self.data)
        self.data = self.data.drop_duplicates()
        removed_count = initial_count - len(self.data)
        
        if removed_count > 0:
            self.preprocessing_steps.append(f"Removed {removed_count} duplicate rows")
    
    def encode_categorical_variables(self, method='label'):
        """
        Encode categorical variables
        
        Args:
            method (str): Encoding method ('label', 'onehot')
        """
        categorical_cols = self.data.select_dtypes(include=['object']).columns
        
        if method == 'label':
            for col in categorical_cols:
                le = LabelEncoder()
                self.data[col] = le.fit_transform(self.data[col].astype(str))
                self.label_encoders[col] = le
                
            self.preprocessing_steps.append(f"Label encoded categorical columns: {list(categorical_cols)}")
            
        elif method == 'onehot':
            self.data = pd.get_dummies(self.data, columns=categorical_cols, drop_first=True)
            self.preprocessing_steps.append(f"One-hot encoded categorical columns: {list(categorical_cols)}")
    
    def scale_numeric_variables(self, method='standard'):
        """
        Scale numeric variables
        
        Args:
            method (str): Scaling method ('standard', 'minmax', 'robust')
        """
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        # Do not scale target column if present
        if 'DIED' in numeric_cols:
            numeric_cols.remove('DIED')
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            raise ValueError("Method must be 'standard', 'minmax', or 'robust'")
        
        if len(numeric_cols) > 0:
            self.data[numeric_cols] = scaler.fit_transform(self.data[numeric_cols])
        self.scalers[method] = scaler
        
        self.preprocessing_steps.append(f"Scaled numeric columns using {method} scaling: {list(numeric_cols)}")
    
    def handle_outliers(self, method='iqr', threshold=1.5):
        """
        Handle outliers in numeric columns
        
        Args:
            method (str): Method for outlier detection ('iqr', 'zscore')
            threshold (float): Threshold for outlier detection
        """
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        # Do not treat target column as outlier
        if 'DIED' in numeric_cols:
            numeric_cols.remove('DIED')
        
        for col in numeric_cols:
            if method == 'iqr':
                Q1 = self.data[col].quantile(0.25)
                Q3 = self.data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                outliers = (self.data[col] < lower_bound) | (self.data[col] > upper_bound)
                
            elif method == 'zscore':
                z_scores = np.abs((self.data[col] - self.data[col].mean()) / self.data[col].std())
                outliers = z_scores > threshold
            
            outlier_count = outliers.sum()
            if outlier_count > 0:
                # Cap outliers instead of removing them
                self.data.loc[self.data[col] < lower_bound, col] = lower_bound
                self.data.loc[self.data[col] > upper_bound, col] = upper_bound
                
                self.preprocessing_steps.append(f"Capped {outlier_count} outliers in {col} using {method} method")
    
    def create_derived_features(self):
        """Create derived features for better analysis"""
        # Age groups
        if 'AGE' in self.data.columns:
            # Handle missing values in AGE before creating groups
            if self.data['AGE'].isnull().any():
                self.data['AGE'] = self.data['AGE'].fillna(self.data['AGE'].median())
                self.preprocessing_steps.append("Filled missing AGE values with median")
            
            self.data['AGE_GROUP'] = pd.cut(self.data['AGE'], 
                                           bins=[0, 18, 35, 50, 65, 100], 
                                           labels=[0, 1, 2, 3, 4])
        
        # Comorbidity count
        comorbidity_cols = ['DIABETES', 'COPD', 'ASTHMA', 'INMSUPR', 'HIPERTENSION', 
                           'OTHER_DISEASE', 'CARDIOVASCULAR', 'OBESITY', 'RENAL_CHRONIC', 'TOBACCO']
        
        existing_comorbidity_cols = [col for col in comorbidity_cols if col in self.data.columns]
        if existing_comorbidity_cols:
            self.data['COMORBIDITY_COUNT'] = self.data[existing_comorbidity_cols].sum(axis=1)
            self.preprocessing_steps.append(f"Created COMORBIDITY_COUNT from {len(existing_comorbidity_cols)} conditions")
        
        # Risk score (simple weighted combination)
        if 'AGE' in self.data.columns and 'COMORBIDITY_COUNT' in self.data.columns:
            self.data['RISK_SCORE'] = (self.data['AGE'] * 0.01 + 
                                      self.data['COMORBIDITY_COUNT'] * 0.2)
            self.preprocessing_steps.append("Created RISK_SCORE combining age and comorbidities")
        
        # Final cleanup: handle any remaining NaN values
        if self.data.isnull().any().any():
            # Fill numeric columns with median
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if self.data[col].isnull().any():
                    self.data[col] = self.data[col].fillna(self.data[col].median())
            
            # Fill categorical columns with mode
            categorical_cols = self.data.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if self.data[col].isnull().any():
                    self.data[col] = self.data[col].fillna(self.data[col].mode()[0])
            
            self.preprocessing_steps.append("Final cleanup: filled remaining NaN values")
    
    def get_preprocessing_summary(self):
        """Get summary of all preprocessing steps applied"""
        summary = {
            'original_shape': self.original_shape,
            'final_shape': self.data.shape,
            'rows_removed': self.original_shape[0] - self.data.shape[0],
            'columns_removed': self.original_shape[1] - self.data.shape[1],
            'preprocessing_steps': self.preprocessing_steps,
            'label_encoders': list(self.label_encoders.keys()),
            'scalers': list(self.scalers.keys())
        }
        
        return summary
    
    def get_clean_data(self):
        """Get the cleaned dataset"""
        return self.data.copy()
    
    def save_preprocessing_info(self, output_path):
        """Save preprocessing information to file"""
        summary = self.get_preprocessing_summary()
        
        with open(output_path, 'w') as f:
            f.write("COVID-19 Dataset Preprocessing Summary\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Original Shape: {summary['original_shape']}\n")
            f.write(f"Final Shape: {summary['final_shape']}\n")
            f.write(f"Rows Removed: {summary['rows_removed']}\n")
            f.write(f"Columns Removed: {summary['columns_removed']}\n\n")
            
            f.write("Preprocessing Steps Applied:\n")
            for i, step in enumerate(summary['preprocessing_steps'], 1):
                f.write(f"{i}. {step}\n")
            
            f.write(f"\nLabel Encoders: {summary['label_encoders']}\n")
            f.write(f"Scalers: {summary['scalers']}\n")
        
        print(f"Preprocessing summary saved to: {output_path}")

if __name__ == "__main__":
    # Example usage
    from data_loader import COVIDDataLoader
    
    # Load data
    loader = COVIDDataLoader("data/raw/Covid_Dataset.csv")
    data = loader.load_data()
    
    if data is not None:
        # Initialize preprocessor
        preprocessor = COVIDDataPreprocessor(data)
        
        # Analyze missing values
        print("=== Missing Value Analysis ===")
        missing_analysis = preprocessor.analyze_missing_values()
        for col, info in missing_analysis.items():
            if info['missing_count'] > 0:
                print(f"{col}: {info['missing_count']} ({info['missing_percentage']}%)")
        
        # Apply preprocessing
        preprocessor.handle_missing_values('auto')
        preprocessor.remove_duplicates()
        preprocessor.encode_categorical_variables('label')
        preprocessor.scale_numeric_variables('standard')
        preprocessor.handle_outliers('iqr')
        preprocessor.create_derived_features()
        
        # Get summary
        print("\n=== Preprocessing Summary ===")
        summary = preprocessor.get_preprocessing_summary()
        print(f"Original shape: {summary['original_shape']}")
        print(f"Final shape: {summary['final_shape']}")
        print(f"Steps applied: {len(summary['preprocessing_steps'])}")
        
        # Save processed data
        clean_data = preprocessor.get_clean_data()
        loader.save_processed_data(clean_data, "covid_cleaned.csv", "data/processed")
        
        # Save preprocessing info
        preprocessor.save_preprocessing_info("data/processed/preprocessing_summary.txt")
