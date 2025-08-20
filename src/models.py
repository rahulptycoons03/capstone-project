"""
Machine Learning Models module for COVID-19 dataset
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC

from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, 
                           precision_score, recall_score, f1_score, roc_auc_score,
                           roc_curve, precision_recall_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
warnings.filterwarnings('ignore')

class COVIDModelBuilder:
    """Class to build and evaluate machine learning models for COVID-19 data"""
    
    def __init__(self, data, target_column, test_size=0.2, random_state=42):
        """
        Initialize the model builder
        
        Args:
            data (pd.DataFrame): Input dataset
            target_column (str): Target variable column
            test_size (float): Proportion of test set
            random_state (int): Random state for reproducibility
        """
        self.data = data.copy()
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        
        # Split data
        self.X = self.data.drop(columns=[target_column]).copy()
        self.y = self.data[target_column].copy()

        # Sanitize features: handle inf/NaN and non-numerics
        self.X = self.X.replace([np.inf, -np.inf], np.nan)

        # Convert categorical/object to numeric codes and impute
        categorical_cols = self.X.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            # Fill missing with mode then factorize to codes
            try:
                if self.X[col].isnull().any():
                    mode_val = self.X[col].mode().iloc[0] if not self.X[col].mode().empty else 'missing'
                    self.X[col] = self.X[col].fillna(mode_val)
                self.X[col], _ = pd.factorize(self.X[col].astype(str), sort=True)
            except Exception:
                # As fallback, set missing to -1 and coerce errors to NaN then fill
                self.X[col] = pd.to_numeric(self.X[col], errors='coerce').fillna(-1)

        # Impute numeric columns with median
        numeric_cols = self.X.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if self.X[col].isnull().any():
                self.X[col] = self.X[col].fillna(self.X[col].median())

        # Drop any remaining rows with NaN to be safe
        if self.X.isnull().any().any():
            valid_mask = ~self.X.isnull().any(axis=1)
            self.X = self.X.loc[valid_mask].copy()
            self.y = self.y.loc[valid_mask].copy()

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
        
        # Store models and results
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_score = 0
        
    def check_class_balance(self):
        """Check for class imbalance in the target variable"""
        class_counts = self.y.value_counts()
        class_balance = {
            'class_counts': class_counts.to_dict(),
            'total_samples': len(self.y),
            'minority_class': class_counts.min(),
            'majority_class': class_counts.max(),
            'imbalance_ratio': class_counts.max() / class_counts.min()
        }
        
        print("=== Class Balance Analysis ===")
        print(f"Total samples: {class_balance['total_samples']}")
        for class_name, count in class_counts.items():
            percentage = (count / len(self.y)) * 100
            print(f"Class {class_name}: {count} ({percentage:.2f}%)")
        
        if class_balance['imbalance_ratio'] > 2:
            print(f"⚠️  Class imbalance detected! Ratio: {class_balance['imbalance_ratio']:.2f}")
        
        return class_balance
    
    def build_basic_models(self):
        """Build basic classification models"""
        basic_models = {
            'Logistic Regression': LogisticRegression(random_state=self.random_state, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=self.random_state),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=self.random_state),
            'SVM': SVC(random_state=self.random_state, probability=True),
            'Naive Bayes': GaussianNB()
        }
        
        print("=== Building Basic Models ===")
        
        for name, model in basic_models.items():
            print(f"Training {name}...")
            start_time = time.time()
            
            # Train model
            model.fit(self.X_train, self.y_train)
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='weighted')
            recall = recall_score(self.y_test, y_pred, average='weighted')
            f1 = f1_score(self.y_test, y_pred, average='weighted')
            
            # Calculate AUC if probabilities available
            auc = roc_auc_score(self.y_test, y_pred_proba) if y_pred_proba is not None else None
            
            training_time = time.time() - start_time
            
            # Store results
            self.models[name] = model
            self.results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc': auc,
                'training_time': training_time,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"  {name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}, Time: {training_time:.2f}s")
            
            # Update best model
            if f1 > self.best_score:
                self.best_score = f1
                self.best_model = name
        
        print(f"\n🏆 Best basic model: {self.best_model} (F1: {self.best_score:.4f})")
    
    def build_ensemble_models(self):
        """Build ensemble models"""
        ensemble_models = {
            'Gradient Boosting': GradientBoostingClassifier(random_state=self.random_state),
            'AdaBoost': AdaBoostClassifier(random_state=self.random_state),
            'Random Forest (Tuned)': RandomForestClassifier(n_estimators=200, random_state=self.random_state)
        }
        
        print("\n=== Building Ensemble Models ===")
        
        for name, model in ensemble_models.items():
            print(f"Training {name}...")
            start_time = time.time()
            
            # Train model
            model.fit(self.X_train, self.y_train)
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='weighted')
            recall = recall_score(self.y_test, y_pred, average='weighted')
            f1 = f1_score(self.y_test, y_pred, average='weighted')
            auc = roc_auc_score(self.y_test, y_pred_proba)
            
            training_time = time.time() - start_time
            
            # Store results
            self.models[name] = model
            self.results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc': auc,
                'training_time': training_time,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"  {name} - Accuracy: {accuracy:.4f}, F1: {f1:.4f}, Time: {training_time:.2f}s")
            
            # Update best model
            if f1 > self.best_score:
                self.best_score = f1
                self.best_model = name
        
        print(f"\n🏆 Best overall model: {self.best_model} (F1: {self.best_score:.4f})")
    
    def perform_hyperparameter_tuning(self, model_name, param_grid, cv=5):
        """
        Perform hyperparameter tuning using GridSearchCV
        
        Args:
            model_name (str): Name of the model to tune
            param_grid (dict): Parameter grid for tuning
            cv (int): Number of cross-validation folds
        """
        if model_name not in self.models:
            print(f"Model {model_name} not found. Please build it first.")
            return
        
        print(f"\n=== Hyperparameter Tuning for {model_name} ===")
        
        # Use StratifiedKFold for classification
        cv_fold = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        # Perform grid search
        grid_search = GridSearchCV(
            estimator=self.models[model_name],
            param_grid=param_grid,
            cv=cv_fold,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=1
        )
        
        start_time = time.time()
        grid_search.fit(self.X_train, self.y_train)
        tuning_time = time.time() - start_time
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best CV score: {grid_search.best_score_:.4f}")
        print(f"Tuning time: {tuning_time:.2f}s")
        
        # Update model with best parameters
        self.models[f"{model_name} (Tuned)"] = grid_search.best_estimator_
        
        # Evaluate tuned model
        y_pred = grid_search.predict(self.X_test)
        y_pred_proba = grid_search.predict_proba(self.X_test)[:, 1]
        
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred, average='weighted')
        recall = recall_score(self.y_test, y_pred, average='weighted')
        f1 = f1_score(self.y_test, y_pred, average='weighted')
        auc = roc_auc_score(self.y_test, y_pred_proba)
        
        self.results[f"{model_name} (Tuned)"] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc,
            'training_time': tuning_time,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'best_params': grid_search.best_params_
        }
        
        # Update best model if necessary
        if f1 > self.best_score:
            self.best_score = f1
            self.best_model = f"{model_name} (Tuned)"
            print(f"🏆 New best model: {self.best_model} (F1: {self.best_score:.4f})")
    
    def perform_cross_validation(self, model_name, cv=5):
        """
        Perform cross-validation for a specific model
        
        Args:
            model_name (str): Name of the model
            cv (int): Number of cross-validation folds
        """
        if model_name not in self.models:
            print(f"Model {model_name} not found.")
            return
        
        print(f"\n=== Cross-Validation for {model_name} ===")
        
        # Use StratifiedKFold for classification
        cv_fold = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        
        # Perform cross-validation
        cv_scores = cross_val_score(
            estimator=self.models[model_name],
            X=self.X_train,
            y=self.y_train,
            cv=cv_fold,
            scoring='f1_weighted',
            n_jobs=-1
        )
        
        cv_results = {
            'mean_score': cv_scores.mean(),
            'std_score': cv_scores.std(),
            'min_score': cv_scores.min(),
            'max_score': cv_scores.max(),
            'all_scores': cv_scores
        }
        
        print(f"CV Scores: {cv_scores}")
        print(f"Mean CV Score: {cv_results['mean_score']:.4f} (+/- {cv_results['std_score'] * 2:.4f})")
        print(f"CV Score Range: {cv_results['min_score']:.4f} - {cv_results['max_score']:.4f}")
        
        return cv_results
    
    def build_clustering_model(self, n_clusters=3, method='kmeans'):
        """
        Build clustering model for unsupervised learning
        
        Args:
            n_clusters (int): Number of clusters
            method (str): Clustering method ('kmeans')
        """
        print(f"\n=== Building Clustering Model ({method.upper()}) ===")
        
        if method == 'kmeans':
            # Use PCA features if available, otherwise use all numeric features
            if 'PC_1' in self.X.columns:
                clustering_features = [col for col in self.X.columns if col.startswith('PC_')]
                print(f"Using {len(clustering_features)} PCA features for clustering")
            else:
                clustering_features = self.X.select_dtypes(include=[np.number]).columns
                print(f"Using {len(clustering_features)} numeric features for clustering")
            
            X_cluster = self.X[clustering_features]
            
            # Build K-Means model
            kmeans = KMeans(n_clusters=n_clusters, random_state=self.random_state, n_init=10)
            cluster_labels = kmeans.fit_predict(X_cluster)
            
            # Add cluster labels to data
            self.data['CLUSTER'] = cluster_labels
            
            # Calculate clustering metrics
            inertia = kmeans.inertia_
            silhouette_score = self._calculate_silhouette_score(X_cluster, cluster_labels)
            
            clustering_results = {
                'model': kmeans,
                'cluster_labels': cluster_labels,
                'inertia': inertia,
                'silhouette_score': silhouette_score,
                'n_clusters': n_clusters,
                'features_used': list(clustering_features)
            }
            
            print(f"Clustering completed!")
            print(f"  Number of clusters: {n_clusters}")
            print(f"  Inertia: {inertia:.2f}")
            print(f"  Silhouette Score: {silhouette_score:.4f}")
            
            # Store clustering results
            self.models['K-Means Clustering'] = clustering_results
            
            return clustering_results
    
    def _calculate_silhouette_score(self, X, labels):
        """Calculate silhouette score for clustering evaluation"""
        try:
            from sklearn.metrics import silhouette_score
            return silhouette_score(X, labels)
        except:
            return None
    
    def get_model_comparison(self):
        """Get comprehensive comparison of all models"""
        comparison_data = []
        
        for model_name, results in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score'],
                'AUC': results['auc'] if results['auc'] is not None else np.nan,
                'Training Time (s)': results['training_time']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('F1-Score', ascending=False)
        
        return comparison_df
    
    def plot_model_performance(self):
        """Plot model performance comparison"""
        comparison_df = self.get_model_comparison()
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Accuracy comparison
        axes[0, 0].bar(range(len(comparison_df)), comparison_df['Accuracy'])
        axes[0, 0].set_title('Model Accuracy Comparison')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xticks(range(len(comparison_df)))
        axes[0, 0].set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
        
        # F1-Score comparison
        axes[0, 1].bar(range(len(comparison_df)), comparison_df['F1-Score'])
        axes[0, 1].set_title('Model F1-Score Comparison')
        axes[0, 1].set_ylabel('F1-Score')
        axes[0, 1].set_xticks(range(len(comparison_df)))
        axes[0, 1].set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
        
        # Training time comparison
        axes[1, 0].bar(range(len(comparison_df)), comparison_df['Training Time (s)'])
        axes[1, 0].set_title('Model Training Time Comparison')
        axes[1, 0].set_ylabel('Training Time (seconds)')
        axes[1, 0].set_xticks(range(len(comparison_df)))
        axes[1, 0].set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
        
        # ROC curves for models with probabilities
        axes[1, 1].set_title('ROC Curves Comparison')
        axes[1, 1].set_xlabel('False Positive Rate')
        axes[1, 1].set_ylabel('True Positive Rate')
        
        for model_name, results in self.results.items():
            if results['probabilities'] is not None:
                fpr, tpr, _ = roc_curve(self.y_test, results['probabilities'])
                auc = results['auc']
                axes[1, 1].plot(fpr, tpr, label=f'{model_name} (AUC: {auc:.3f})')
        
        axes[1, 1].plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.show()
    
    def get_detailed_classification_report(self, model_name):
        """Get detailed classification report for a specific model"""
        if model_name not in self.results:
            print(f"Model {model_name} not found.")
            return
        
        results = self.results[model_name]
        y_pred = results['predictions']
        
        print(f"\n=== Detailed Classification Report for {model_name} ===")
        print(classification_report(self.y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.show()
        
        return classification_report(self.y_test, y_pred, output_dict=True)
    
    def save_model_results(self, output_path):
        """Save all model results to file"""
        comparison_df = self.get_model_comparison()
        
        with open(output_path, 'w') as f:
            f.write("COVID-19 Model Building Results\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Best Model: {self.best_model}\n")
            f.write(f"Best F1-Score: {self.best_score:.4f}\n\n")
            
            f.write("Model Comparison:\n")
            f.write(comparison_df.to_string(index=False))
            
            f.write("\n\nDetailed Results:\n")
            for model_name, results in self.results.items():
                f.write(f"\n{model_name}:\n")
                f.write(f"  Accuracy: {results['accuracy']:.4f}\n")
                f.write(f"  Precision: {results['precision']:.4f}\n")
                f.write(f"  Recall: {results['recall']:.4f}\n")
                f.write(f"  F1-Score: {results['f1_score']:.4f}\n")
                if results['auc'] is not None:
                    f.write(f"  AUC: {results['auc']:.4f}\n")
                f.write(f"  Training Time: {results['training_time']:.2f}s\n")
        
        print(f"Model results saved to: {output_path}")

if __name__ == "__main__":
    # Example usage
    from data_loader import COVIDDataLoader
    from preprocessing import COVIDDataPreprocessor
    from feature_engineering import COVIDFeatureEngineer
    
    # Load and prepare data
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
        feature_engineer.create_interaction_features('manual')
        feature_engineer.perform_feature_selection('mutual_info', k=15)
        
        engineered_data = feature_engineer.get_engineered_data()
        
        # Build models
        model_builder = COVIDModelBuilder(engineered_data, target_column='DIED')
        
        # Check class balance
        class_balance = model_builder.check_class_balance()
        
        # Build basic models
        model_builder.build_basic_models()
        
        # Build ensemble models
        model_builder.build_ensemble_models()
        
        # Hyperparameter tuning for Random Forest
        rf_params = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5]
        }
        model_builder.perform_hyperparameter_tuning('Random Forest', rf_params)
        
        # Cross-validation for best model
        model_builder.perform_cross_validation(model_builder.best_model)
        
        # Clustering
        model_builder.build_clustering_model(n_clusters=3)
        
        # Get results
        comparison = model_builder.get_model_comparison()
        print("\n=== Final Model Comparison ===")
        print(comparison)
        
        # Plot performance
        model_builder.plot_model_performance()
        
        # Save results
        model_builder.save_model_results("data/processed/model_results.txt")
