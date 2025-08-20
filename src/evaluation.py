"""
Model evaluation and business insights module for COVID-19 dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix, roc_curve, 
                           precision_recall_curve, roc_auc_score, average_precision_score)
import warnings
warnings.filterwarnings('ignore')

class COVIDModelEvaluator:
    """Class to evaluate models and provide business insights for COVID-19 data"""
    
    def __init__(self, model_builder, data):
        """
        Initialize the evaluator
        
        Args:
            model_builder: COVIDModelBuilder instance with trained models
            data (pd.DataFrame): Original dataset
        """
        self.model_builder = model_builder
        self.data = data
        self.business_insights = {}
        self.recommendations = {}
        
    def comprehensive_model_evaluation(self):
        """Perform comprehensive evaluation of all models"""
        print("=== Comprehensive Model Evaluation ===")
        
        # Get model comparison
        comparison = self.model_builder.get_model_comparison()
        
        # Evaluate each model in detail
        for model_name in self.model_builder.results.keys():
            print(f"\n--- Evaluating {model_name} ---")
            self._evaluate_single_model(model_name)
        
        # Overall model ranking
        print("\n=== Overall Model Ranking ===")
        print(comparison.to_string(index=False))
        
        return comparison
    
    def _evaluate_single_model(self, model_name):
        """Evaluate a single model in detail"""
        if model_name not in self.model_builder.results:
            print(f"Model {model_name} not found.")
            return
        
        results = self.model_builder.results[model_name]
        
        # Basic metrics
        print(f"Accuracy: {results['accuracy']:.4f}")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall: {results['recall']:.4f}")
        print(f"F1-Score: {results['f1_score']:.4f}")
        if results['auc'] is not None:
            print(f"AUC: {results['auc']:.4f}")
        print(f"Training Time: {results['training_time']:.2f}s")
        
        # Detailed classification report
        y_pred = results['predictions']
        y_true = self.model_builder.y_test
        
        # Confusion matrix analysis
        cm = confusion_matrix(y_true, y_pred)
        self._analyze_confusion_matrix(cm, model_name)
        
        # ROC and PR curves if probabilities available
        if results['probabilities'] is not None:
            self._plot_roc_curve(y_true, results['probabilities'], model_name)
            self._plot_pr_curve(y_true, results['probabilities'], model_name)
    
    def _analyze_confusion_matrix(self, cm, model_name):
        """Analyze confusion matrix and provide insights"""
        tn, fp, fn, tp = cm.ravel()
        
        # Calculate additional metrics
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive Predictive Value
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
        
        print(f"\nConfusion Matrix Analysis for {model_name}:")
        print(f"True Negatives: {tn}")
        print(f"False Positives: {fp}")
        print(f"False Negatives: {fn}")
        print(f"True Positives: {tp}")
        print(f"Sensitivity (Recall): {sensitivity:.4f}")
        print(f"Specificity: {specificity:.4f}")
        print(f"Positive Predictive Value: {ppv:.4f}")
        print(f"Negative Predictive Value: {npv:.4f}")
        
        # Business implications
        if fn > fp:
            print("⚠️  Model has more False Negatives - may miss COVID-19 cases")
        if fp > fn:
            print("⚠️  Model has more False Positives - may cause unnecessary concern")
    
    def _plot_roc_curve(self, y_true, y_proba, model_name):
        """Plot ROC curve for a model"""
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'{model_name} (AUC: {auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend()
        plt.grid(True)
        plt.show()
    
    def _plot_pr_curve(self, y_true, y_proba, model_name):
        """Plot Precision-Recall curve for a model"""
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        avg_precision = average_precision_score(y_true, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, label=f'{model_name} (AP: {avg_precision:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.legend()
        plt.grid(True)
        plt.show()
    
    def analyze_feature_importance(self):
        """Analyze feature importance for business insights"""
        print("\n=== Feature Importance Analysis ===")
        
        if hasattr(self.model_builder, 'feature_engineer') and self.model_builder.feature_engineer:
            feature_importance = self.model_builder.feature_engineer.feature_importance
            
            if len(feature_importance) > 0:
                print("Top 10 Most Important Features:")
                top_features = feature_importance.head(10)
                for idx, row in top_features.iterrows():
                    print(f"{idx+1}. {row['feature']}: {row['score']:.4f}")
                
                # Business insights from feature importance
                self._extract_business_insights_from_features(top_features)
        
        # Analyze best model's feature importance if available
        best_model_name = self.model_builder.best_model
        if best_model_name and 'Random Forest' in best_model_name:
            self._analyze_random_forest_importance(best_model_name)
    
    def _extract_business_insights_from_features(self, top_features):
        """Extract business insights from feature importance"""
        insights = []
        
        for _, row in top_features.iterrows():
            feature = row['feature']
            score = row['score']
            
            if 'AGE' in feature:
                insights.append("Age is a critical factor in COVID-19 outcomes")
            elif 'DIABETES' in feature:
                insights.append("Diabetes significantly impacts COVID-19 severity")
            elif 'HYPERTENSION' in feature:
                insights.append("Hypertension is a key risk factor")
            elif 'COMORBIDITY' in feature:
                insights.append("Number of comorbidities strongly predicts outcomes")
            elif 'INTUBED' in feature:
                insights.append("Intubation status is highly predictive")
            elif 'ICU' in feature:
                insights.append("ICU admission indicates severe cases")
        
        if insights:
            print("\nBusiness Insights:")
            for insight in insights:
                print(f"• {insight}")
    
    def _analyze_random_forest_importance(self, model_name):
        """Analyze Random Forest feature importance"""
        if model_name in self.model_builder.models:
            model = self.model_builder.models[model_name]
            
            if hasattr(model, 'feature_importances_'):
                feature_importance = model.feature_importances_
                feature_names = self.model_builder.X.columns
                
                # Create feature importance dataframe
                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': feature_importance
                }).sort_values('importance', ascending=False)
                
                print(f"\nRandom Forest Feature Importance for {model_name}:")
                print(importance_df.head(10).to_string(index=False))
    
    def generate_business_recommendations(self):
        """Generate business recommendations based on model performance"""
        print("\n=== Business Recommendations ===")
        
        # Get best model performance
        best_model_name = self.model_builder.best_model
        best_results = self.model_builder.results[best_model_name]
        
        recommendations = []
        
        # Performance-based recommendations
        if best_results['f1_score'] > 0.8:
            recommendations.append("Model performance is excellent - ready for production deployment")
        elif best_results['f1_score'] > 0.7:
            recommendations.append("Model performance is good - consider additional feature engineering")
        else:
            recommendations.append("Model performance needs improvement - review data quality and features")
        
        # Class imbalance recommendations
        class_balance = self.model_builder.check_class_balance()
        if class_balance['imbalance_ratio'] > 2:
            recommendations.append("Address class imbalance through data augmentation or sampling techniques")
        
        # Feature recommendations
        if hasattr(self.model_builder, 'feature_engineer'):
            feature_summary = self.model_builder.feature_engineer.get_feature_summary()
            if feature_summary['pca_components'] > 0:
                recommendations.append("PCA dimensionality reduction applied - consider feature selection")
        
        # Deployment recommendations
        recommendations.extend([
            "Implement model monitoring for performance drift detection",
            "Establish feedback loop for continuous model improvement",
            "Consider ensemble methods for improved robustness",
            "Regular retraining with new data recommended"
        ])
        
        # Print recommendations
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec}")
        
        self.recommendations = recommendations
        return recommendations
    
    def analyze_model_bias_and_variance(self):
        """Analyze bias and variance trade-off"""
        print("\n=== Bias and Variance Analysis ===")
        
        # Compare training vs test performance
        bias_variance_analysis = {}
        
        for model_name, results in self.model_builder.results.items():
            # This is a simplified analysis - in practice, you'd need cross-validation scores
            test_f1 = results['f1_score']
            
            # Estimate bias and variance (simplified approach)
            if test_f1 > 0.8:
                bias_variance_analysis[model_name] = "Low bias, Low variance - Good model"
            elif test_f1 > 0.6:
                bias_variance_analysis[model_name] = "Medium bias, Medium variance - Acceptable model"
            else:
                bias_variance_analysis[model_name] = "High bias, High variance - Needs improvement"
        
        for model_name, analysis in bias_variance_analysis.items():
            print(f"{model_name}: {analysis}")
        
        return bias_variance_analysis
    
    def generate_healthcare_insights(self):
        """Generate healthcare-specific insights"""
        print("\n=== Healthcare Insights ===")
        
        insights = []
        
        # Analyze age distribution
        if 'AGE' in self.data.columns:
            age_stats = self.data['AGE'].describe()
            insights.append(f"Patient age range: {age_stats['min']:.0f} - {age_stats['max']:.0f} years")
            insights.append(f"Average patient age: {age_stats['mean']:.1f} years")
            
            # Age group analysis
            age_groups = pd.cut(self.data['AGE'], bins=[0, 18, 35, 50, 65, 100], labels=['0-18', '19-35', '36-50', '51-65', '65+'])
            age_group_counts = age_groups.value_counts()
            insights.append("Age group distribution:")
            for group, count in age_group_counts.items():
                percentage = (count / len(self.data)) * 100
                insights.append(f"  {group}: {count} patients ({percentage:.1f}%)")
        
        # Analyze comorbidities
        comorbidity_cols = ['DIABETES', 'COPD', 'ASTHMA', 'HYPERTENSION', 'CARDIOVASCULAR', 'OBESITY']
        existing_comorbidity_cols = [col for col in comorbidity_cols if col in self.data.columns]
        
        if existing_comorbidity_cols:
            comorbidity_counts = self.data[existing_comorbidity_cols].sum()
            insights.append("\nComorbidity prevalence:")
            for condition, count in comorbidity_counts.items():
                percentage = (count / len(self.data)) * 100
                insights.append(f"  {condition}: {count} patients ({percentage:.1f}%)")
        
        # Mortality analysis
        if 'DIED' in self.data.columns:
            mortality_rate = self.data['DIED'].mean() * 100
            insights.append(f"\nOverall mortality rate: {mortality_rate:.2f}%")
        
        # Print insights
        for insight in insights:
            print(insight)
        
        self.business_insights['healthcare'] = insights
        return insights
    
    def create_evaluation_report(self, output_path):
        """Create comprehensive evaluation report"""
        print(f"\n=== Creating Evaluation Report ===")
        
        with open(output_path, 'w') as f:
            f.write("COVID-19 Model Evaluation Report\n")
            f.write("=" * 50 + "\n\n")
            
            # Executive Summary
            f.write("EXECUTIVE SUMMARY\n")
            f.write("-" * 20 + "\n")
            best_model = self.model_builder.best_model
            best_results = self.model_builder.results[best_model]
            f.write(f"Best Model: {best_model}\n")
            f.write(f"Best F1-Score: {best_results['f1_score']:.4f}\n")
            f.write(f"Best Accuracy: {best_results['accuracy']:.4f}\n")
            if best_results['auc']:
                f.write(f"Best AUC: {best_results['auc']:.4f}\n")
            f.write(f"Training Time: {best_results['training_time']:.2f}s\n\n")
            
            # Model Performance
            f.write("MODEL PERFORMANCE COMPARISON\n")
            f.write("-" * 30 + "\n")
            comparison = self.model_builder.get_model_comparison()
            f.write(comparison.to_string(index=False))
            f.write("\n\n")
            
            # Business Insights
            f.write("BUSINESS INSIGHTS\n")
            f.write("-" * 20 + "\n")
            healthcare_insights = self.generate_healthcare_insights()
            for insight in healthcare_insights:
                f.write(f"• {insight}\n")
            f.write("\n")
            
            # Recommendations
            f.write("RECOMMENDATIONS\n")
            f.write("-" * 20 + "\n")
            recommendations = self.generate_business_recommendations()
            for rec in recommendations:
                f.write(f"• {rec}\n")
            f.write("\n")
            
            # Technical Details
            f.write("TECHNICAL DETAILS\n")
            f.write("-" * 20 + "\n")
            f.write(f"Dataset Size: {self.data.shape[0]} samples, {self.data.shape[1]} features\n")
            f.write(f"Test Set Size: {len(self.model_builder.y_test)} samples\n")
            f.write(f"Random State: {self.model_builder.random_state}\n")
        
        print(f"Evaluation report saved to: {output_path}")
    
    def plot_comprehensive_analysis(self):
        """Create comprehensive visualization analysis"""
        print("\n=== Creating Comprehensive Visualizations ===")
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Model Performance Comparison
        comparison = self.model_builder.get_model_comparison()
        axes[0, 0].bar(range(len(comparison)), comparison['F1-Score'])
        axes[0, 0].set_title('Model F1-Score Comparison')
        axes[0, 0].set_ylabel('F1-Score')
        axes[0, 0].set_xticks(range(len(comparison)))
        axes[0, 0].set_xticklabels(comparison['Model'], rotation=45, ha='right')
        
        # 2. Training Time Comparison
        axes[0, 1].bar(range(len(comparison)), comparison['Training Time (s)'])
        axes[0, 1].set_title('Model Training Time Comparison')
        axes[0, 1].set_ylabel('Training Time (seconds)')
        axes[0, 1].set_xticks(range(len(comparison)))
        axes[0, 1].set_xticklabels(comparison['Model'], rotation=45, ha='right')
        
        # 3. Age Distribution
        if 'AGE' in self.data.columns:
            axes[0, 2].hist(self.data['AGE'].dropna(), bins=30, alpha=0.7, color='skyblue')
            axes[0, 2].set_title('Patient Age Distribution')
            axes[0, 2].set_xlabel('Age')
            axes[0, 2].set_ylabel('Frequency')
        
        # 4. Comorbidity Analysis
        comorbidity_cols = ['DIABETES', 'COPD', 'ASTHMA', 'HYPERTENSION', 'CARDIOVASCULAR', 'OBESITY']
        existing_comorbidity_cols = [col for col in comorbidity_cols if col in self.data.columns]
        if existing_comorbidity_cols:
            comorbidity_counts = self.data[existing_comorbidity_cols].sum()
            axes[1, 0].bar(range(len(existing_comorbidity_cols)), comorbidity_counts.values)
            axes[1, 0].set_title('Comorbidity Prevalence')
            axes[1, 0].set_ylabel('Number of Patients')
            axes[1, 0].set_xticks(range(len(existing_comorbidity_cols)))
            axes[1, 0].set_xticklabels(existing_comorbidity_cols, rotation=45, ha='right')
        
        # 5. Mortality by Age Group
        if 'AGE' in self.data.columns and 'DIED' in self.data.columns:
            age_groups = pd.cut(self.data['AGE'], bins=[0, 18, 35, 50, 65, 100], labels=['0-18', '19-35', '36-50', '51-65', '65+'])
            mortality_by_age = self.data.groupby(age_groups)['DIED'].mean() * 100
            axes[1, 1].bar(range(len(mortality_by_age)), mortality_by_age.values, color='red', alpha=0.7)
            axes[1, 1].set_title('Mortality Rate by Age Group')
            axes[1, 1].set_ylabel('Mortality Rate (%)')
            axes[1, 1].set_xticks(range(len(mortality_by_age)))
            axes[1, 1].set_xticklabels(mortality_by_age.index, rotation=45, ha='right')
        
        # 6. Feature Importance (if available)
        if hasattr(self.model_builder, 'feature_engineer') and self.model_builder.feature_engineer:
            feature_importance = self.model_builder.feature_engineer.feature_importance
            if len(feature_importance) > 0:
                top_features = feature_importance.head(10)
                axes[1, 2].barh(range(len(top_features)), top_features['score'])
                axes[1, 2].set_title('Top 10 Feature Importance')
                axes[1, 2].set_xlabel('Importance Score')
                axes[1, 2].set_yticks(range(len(top_features)))
                axes[1, 2].set_yticklabels(top_features['feature'])
                axes[1, 2].invert_yaxis()
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Example usage
    from data_loader import COVIDDataLoader
    from preprocessing import COVIDDataPreprocessor
    from feature_engineering import COVIDFeatureEngineer
    from models import COVIDModelBuilder
    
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
        model_builder.build_basic_models()
        model_builder.build_ensemble_models()
        
        # Evaluate models
        evaluator = COVIDModelEvaluator(model_builder, engineered_data)
        
        # Comprehensive evaluation
        evaluator.comprehensive_model_evaluation()
        
        # Business insights
        evaluator.analyze_feature_importance()
        evaluator.generate_business_recommendations()
        evaluator.analyze_model_bias_and_variance()
        evaluator.generate_healthcare_insights()
        
        # Create report and visualizations
        evaluator.create_evaluation_report("data/processed/evaluation_report.txt")
        evaluator.plot_comprehensive_analysis()
