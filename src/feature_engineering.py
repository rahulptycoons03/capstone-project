"""
Feature engineering module for COVID-19 dataset
"""

import pandas as pd
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.feature_selection import f_regression as f_regr, mutual_info_regression as mutual_info_regr
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class COVIDFeatureEngineer:
    """Class to perform feature engineering on COVID-19 dataset"""
    
    def __init__(self, data, target_column=None):
        """
        Initialize the feature engineer
        
        Args:
            data (pd.DataFrame): Input dataset
            target_column (str): Target variable for supervised feature selection
        """
        self.data = data.copy()
        self.target_column = target_column
        self.feature_importance = {}
        self.selected_features = []
        self.pca_model = None
        self.polynomial_features = None
        
    def analyze_feature_distributions(self):
        """
        Analyze distributions of numeric features
        
        Returns:
            dict: Distribution analysis results
        """
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        
        distribution_analysis = {}
        
        for col in numeric_cols:
            if col == self.target_column:
                continue
                
            values = self.data[col].dropna()
            
            # Basic statistics
            stats_info = {
                'mean': values.mean(),
                'median': values.median(),
                'std': values.std(),
                'skewness': stats.skew(values),
                'kurtosis': stats.kurtosis(values),
                'min': values.min(),
                'max': values.max(),
                'q25': values.quantile(0.25),
                'q75': values.quantile(0.75)
            }
            
            # Normality test
            try:
                normality_test = stats.normaltest(values)
                stats_info['normality_pvalue'] = normality_test.pvalue
                stats_info['is_normal'] = normality_test.pvalue > 0.05
            except:
                stats_info['normality_pvalue'] = None
                stats_info['is_normal'] = None
            
            distribution_analysis[col] = stats_info
        
        return distribution_analysis
    
    def check_multicollinearity(self, threshold=0.8):
        """
        Check for multicollinearity between features
        
        Args:
            threshold (float): Correlation threshold for multicollinearity
            
        Returns:
            dict: Multicollinearity analysis results
        """
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        
        if self.target_column in numeric_cols:
            numeric_cols = numeric_cols.drop(self.target_column)
        
        correlation_matrix = self.data[numeric_cols].corr()
        
        # Find highly correlated pairs
        high_corr_pairs = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                if abs(correlation_matrix.iloc[i, j]) > threshold:
                    high_corr_pairs.append({
                        'feature1': correlation_matrix.columns[i],
                        'feature2': correlation_matrix.columns[j],
                        'correlation': correlation_matrix.iloc[i, j]
                    })
        
        multicollinearity_analysis = {
            'correlation_matrix': correlation_matrix,
            'high_correlation_pairs': high_corr_pairs,
            'high_correlation_count': len(high_corr_pairs),
            'threshold_used': threshold
        }
        
        return multicollinearity_analysis
    
    def create_interaction_features(self, method='polynomial', degree=2):
        """
        Create interaction features between variables
        
        Args:
            method (str): Method for creating interactions ('polynomial', 'manual')
            degree (int): Degree of polynomial features
        """
        if method == 'polynomial':
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            
            if self.target_column in numeric_cols:
                numeric_cols = numeric_cols.drop(self.target_column)
            
            # Create polynomial features
            poly = PolynomialFeatures(degree=degree, include_bias=False, interaction_only=True)
            poly_features = poly.fit_transform(self.data[numeric_cols])
            
            # Create feature names
            feature_names = poly.get_feature_names_out(numeric_cols)
            
            # Add to dataset
            for i, name in enumerate(feature_names):
                if name not in self.data.columns:
                    self.data[f'INTERACTION_{name}'] = poly_features[:, i]
            
            self.polynomial_features = poly
            print(f"Created {len(feature_names)} polynomial interaction features")
            
        elif method == 'manual':
            # Manual interaction features based on domain knowledge
            if 'AGE' in self.data.columns and 'DIABETES' in self.data.columns:
                self.data['AGE_DIABETES'] = self.data['AGE'] * self.data['DIABETES']
            
            if 'AGE' in self.data.columns and 'HYPERTENSION' in self.data.columns:
                self.data['AGE_HYPERTENSION'] = self.data['AGE'] * self.data['HYPERTENSION']
            
            if 'COMORBIDITY_COUNT' in self.data.columns and 'AGE' in self.data.columns:
                self.data['AGE_COMORBIDITY'] = self.data['AGE'] * self.data['COMORBIDITY_COUNT']
            
            print("Created manual interaction features")
    
    def perform_feature_selection(self, method='mutual_info', k=20):
        """
        Perform feature selection
        
        Args:
            method (str): Feature selection method ('mutual_info', 'f_score', 'rfe', 'random_forest')
            k (int): Number of features to select
        """
        if self.target_column is None:
            print("Target column not specified. Cannot perform supervised feature selection.")
            return
        
        X = self.data.drop(columns=[self.target_column])
        y = self.data[self.target_column]
        
        # Remove non-numeric columns
        X = X.select_dtypes(include=[np.number])
        
        # Determine if target is classification or regression
        # For targets with many unique values like DATE_DIED, we want regression
        is_classification = (y.dtype == 'object' and len(y.unique()) <= 10)
        
        if method == 'mutual_info':
            if is_classification:
                selector = SelectKBest(score_func=mutual_info_classif, k=min(k, X.shape[1]))
            else:
                selector = SelectKBest(score_func=mutual_info_regr, k=min(k, X.shape[1]))
            selector.fit(X, y)
            
            # Get feature scores
            scores = selector.scores_
            feature_names = X.columns
            
        elif method == 'f_score':
            if is_classification:
                selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
            else:
                selector = SelectKBest(score_func=f_regr, k=min(k, X.shape[1]))
            selector.fit(X, y)
            
            scores = selector.scores_
            feature_names = X.columns
            
        elif method == 'rfe':
            if is_classification:
                estimator = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                estimator = RandomForestRegressor(n_estimators=100, random_state=42)
            selector = RFE(estimator=estimator, n_features_to_select=min(k, X.shape[1]))
            selector.fit(X, y)
            
            scores = np.ones(X.shape[1])  # RFE doesn't provide scores
            feature_names = X.columns
            
        elif method == 'random_forest':
            if is_classification:
                estimator = RandomForestClassifier(n_estimators=100, random_state=42)
            else:
                estimator = RandomForestRegressor(n_estimators=100, random_state=42)
            estimator.fit(X, y)
            
            scores = estimator.feature_importances_
            feature_names = X.columns
            
        else:
            raise ValueError("Method must be 'mutual_info', 'f_score', 'rfe', or 'random_forest'")
        
        # Create feature importance dataframe
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'score': scores,
            'selected': np.arange(len(feature_names)) < k
        }).sort_values('score', ascending=False)
        
        self.feature_importance = feature_importance_df
        self.selected_features = feature_importance_df[feature_importance_df['selected']]['feature'].tolist()
        
        print(f"Selected {len(self.selected_features)} features using {method} method")
        return feature_importance_df
    
    def apply_pca(self, n_components=0.95, random_state=42):
        """
        Apply Principal Component Analysis for dimensionality reduction
        
        Args:
            n_components (float or int): Number of components or variance to retain
            random_state (int): Random state for reproducibility
        """
        if len(self.selected_features) == 0:
            print("No features selected. Please run feature selection first.")
            return
        
        X = self.data[self.selected_features]
        
        # Apply PCA
        if isinstance(n_components, float):
            pca = PCA(n_components=n_components, random_state=random_state)
        else:
            pca = PCA(n_components=min(n_components, X.shape[1]), random_state=random_state)
        
        pca_features = pca.fit_transform(X)
        
        # Create PCA feature names
        pca_feature_names = [f'PC_{i+1}' for i in range(pca_features.shape[1])]
        
        # Add PCA features to dataset
        for i, name in enumerate(pca_feature_names):
            self.data[name] = pca_features[:, i]
        
        self.pca_model = pca
        
        # PCA analysis results
        pca_analysis = {
            'n_components': pca.n_components_,
            'explained_variance_ratio': pca.explained_variance_ratio_,
            'cumulative_variance_ratio': np.cumsum(pca.explained_variance_ratio_),
            'total_variance_explained': np.sum(pca.explained_variance_ratio_)
        }
        
        print(f"PCA applied: {pca.n_components_} components explain {pca_analysis['total_variance_explained']:.2%} of variance")
        return pca_analysis
    
    def create_risk_categories(self):
        """Create risk categories based on multiple factors"""
        risk_factors = []
        
        # Age risk
        if 'AGE' in self.data.columns:
            age_risk = np.where(self.data['AGE'] < 50, 0, 
                               np.where(self.data['AGE'] < 65, 1, 2))
            self.data['AGE_RISK'] = age_risk
            risk_factors.append('AGE_RISK')
        
        # Comorbidity risk
        if 'COMORBIDITY_COUNT' in self.data.columns:
            comorbidity_risk = np.where(self.data['COMORBIDITY_COUNT'] == 0, 0,
                                      np.where(self.data['COMORBIDITY_COUNT'] <= 2, 1, 2))
            self.data['COMORBIDITY_RISK'] = comorbidity_risk
            risk_factors.append('COMORBIDITY_RISK')
        
        # Overall risk score
        if len(risk_factors) > 0:
            risk_scores = self.data[risk_factors].sum(axis=1)
            self.data['OVERALL_RISK'] = pd.cut(risk_scores, 
                                              bins=[-1, 1, 3, 5], 
                                              labels=[0, 1, 2])
            print("Created risk categories: Low, Medium, High")
        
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
            
            print("Final cleanup: filled remaining NaN values in feature engineering")
    
    def get_feature_summary(self):
        """Get summary of feature engineering steps"""
        summary = {
            'original_features': len(self.data.columns),
            'selected_features': len(self.selected_features),
            'pca_components': self.pca_model.n_components_ if self.pca_model else 0,
            'interaction_features': len([col for col in self.data.columns if 'INTERACTION' in col]),
            'risk_features': len([col for col in self.data.columns if 'RISK' in col]),
            'feature_importance_available': len(self.feature_importance) > 0
        }
        
        return summary
    
    def plot_feature_importance(self, top_k=20):
        """Plot feature importance scores"""
        if len(self.feature_importance) == 0:
            print("No feature importance data available. Run feature selection first.")
            return
        
        plt.figure(figsize=(12, 8))
        top_features = self.feature_importance.head(top_k)
        
        plt.barh(range(len(top_features)), top_features['score'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance Score')
        plt.title(f'Top {top_k} Feature Importance Scores')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
    
    def plot_pca_variance(self):
        """Plot PCA explained variance"""
        if self.pca_model is None:
            print("PCA not applied yet. Run apply_pca() first.")
            return
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(self.pca_model.explained_variance_ratio_) + 1),
                np.cumsum(self.pca_model.explained_variance_ratio_), 'bo-')
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Explained Variance Ratio')
        plt.title('PCA Explained Variance')
        plt.grid(True)
        plt.show()
    
    def get_engineered_data(self):
        """Get the dataset with engineered features"""
        return self.data.copy()
    
    def save_feature_engineering_info(self, output_path):
        """Save feature engineering information to file"""
        summary = self.get_feature_summary()
        
        with open(output_path, 'w') as f:
            f.write("COVID-19 Dataset Feature Engineering Summary\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Original Features: {summary['original_features']}\n")
            f.write(f"Selected Features: {summary['selected_features']}\n")
            f.write(f"PCA Components: {summary['pca_components']}\n")
            f.write(f"Interaction Features: {summary['interaction_features']}\n")
            f.write(f"Risk Features: {summary['risk_features']}\n\n")
            
            if len(self.selected_features) > 0:
                f.write("Selected Features:\n")
                for i, feature in enumerate(self.selected_features, 1):
                    f.write(f"{i}. {feature}\n")
            
            if self.pca_model:
                f.write(f"\nPCA Analysis:\n")
                f.write(f"Components: {self.pca_model.n_components_}\n")
                f.write(f"Total Variance Explained: {np.sum(self.pca_model.explained_variance_ratio_):.2%}\n")
        
        print(f"Feature engineering summary saved to: {output_path}")

if __name__ == "__main__":
    # Example usage
    from data_loader import COVIDDataLoader
    from preprocessing import COVIDDataPreprocessor
    
    # Load and preprocess data
    loader = COVIDDataLoader("data/raw/Covid_Dataset.csv")
    data = loader.load_data()
    
    if data is not None:
        # Preprocess data
        preprocessor = COVIDDataPreprocessor(data)
        preprocessor.handle_missing_values('auto')
        preprocessor.remove_duplicates()
        preprocessor.encode_categorical_variables('label')
        preprocessor.create_derived_features()
        
        clean_data = preprocessor.get_clean_data()
        
        # Feature engineering
        feature_engineer = COVIDFeatureEngineer(clean_data, target_column='DIED')
        
        # Analyze features
        print("=== Feature Distribution Analysis ===")
        dist_analysis = feature_engineer.analyze_feature_distributions()
        
        print("=== Multicollinearity Analysis ===")
        multicoll_analysis = feature_engineer.check_multicollinearity()
        print(f"Found {multicoll_analysis['high_correlation_count']} highly correlated feature pairs")
        
        # Feature selection
        print("\n=== Feature Selection ===")
        feature_importance = feature_engineer.perform_feature_selection('mutual_info', k=15)
        
        # Create interaction features
        feature_engineer.create_interaction_features('manual')
        
        # Apply PCA
        pca_analysis = feature_engineer.apply_pca(n_components=0.95)
        
        # Create risk categories
        feature_engineer.create_risk_categories()
        
        # Get summary
        summary = feature_engineer.get_feature_summary()
        print(f"\nFeature Engineering Summary: {summary}")
        
        # Save engineered data
        engineered_data = feature_engineer.get_engineered_data()
        loader.save_processed_data(engineered_data, "covid_engineered.csv", "data/processed")
        
        # Save feature engineering info
        feature_engineer.save_feature_engineering_info("data/processed/feature_engineering_summary.txt")
