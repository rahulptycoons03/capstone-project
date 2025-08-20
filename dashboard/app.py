"""
COVID-19 Data Analysis Dashboard
Flask application for interactive data visualization and model insights
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.utils
import json
import os
import sys
from pathlib import Path

# Resolve project paths robustly (works regardless of CWD)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / 'src'
DATA_PATH = PROJECT_ROOT / 'data' / 'raw' / 'Covid_Dataset.csv'

# Ensure `src` is importable
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Import our custom modules
from data_loader import COVIDDataLoader
from preprocessing import COVIDDataPreprocessor
from feature_engineering import COVIDFeatureEngineer
from models import COVIDModelBuilder
from evaluation import COVIDModelEvaluator

app = Flask(__name__)

# Global variables to store data and models
data = None
model_builder = None
evaluator = None

def load_data_and_models():
    """Load data and build models for the dashboard"""
    global data, model_builder, evaluator
    
    try:
        # Load data
        loader = COVIDDataLoader(str(DATA_PATH))
        raw_data = loader.load_data()
        
        if raw_data is not None:
            # Preprocess data
            preprocessor = COVIDDataPreprocessor(raw_data)
            preprocessor.handle_missing_values('auto')
            preprocessor.remove_duplicates()
            preprocessor.encode_categorical_variables('label')
            preprocessor.create_derived_features()
            
            clean_data = preprocessor.get_clean_data()

            # Final cleanup: ensure no NaNs remain (median for numeric, mode for categorical)
            try:
                numeric_cols = clean_data.select_dtypes(include=[np.number]).columns
                for col in numeric_cols:
                    if clean_data[col].isnull().any():
                        clean_data[col] = clean_data[col].fillna(clean_data[col].median())

                categorical_cols = clean_data.select_dtypes(include=['object']).columns
                for col in categorical_cols:
                    if clean_data[col].isnull().any():
                        clean_data[col] = clean_data[col].fillna(clean_data[col].mode().iloc[0])
            except Exception as _:
                pass
            
            # Feature engineering
            feature_engineer = COVIDFeatureEngineer(clean_data, target_column='DIED')
            feature_engineer.create_interaction_features('manual')
            feature_engineer.perform_feature_selection('mutual_info', k=15)
            # Optional: trigger FE cleanup routine
            try:
                feature_engineer.create_risk_categories()
            except Exception:
                pass
            
            engineered_data = feature_engineer.get_engineered_data().copy()

            # Robust final cleanup for modeling: handle NaNs across dtypes
            try:
                # Replace inf/-inf
                engineered_data = engineered_data.replace([np.inf, -np.inf], np.nan)

                # Category dtypes: fill with mode and convert to int codes
                category_cols = engineered_data.select_dtypes(include=['category']).columns
                for col in category_cols:
                    if engineered_data[col].isnull().any():
                        mode_val = engineered_data[col].mode().iloc[0] if not engineered_data[col].mode().empty else -1
                        engineered_data[col] = engineered_data[col].cat.add_categories([mode_val]).fillna(mode_val)
                    engineered_data[col] = engineered_data[col].cat.codes

                # Numeric: median
                numeric_cols = engineered_data.select_dtypes(include=[np.number]).columns
                for col in numeric_cols:
                    if engineered_data[col].isnull().any():
                        engineered_data[col] = engineered_data[col].fillna(engineered_data[col].median())

                # Object: mode
                object_cols = engineered_data.select_dtypes(include=['object']).columns
                for col in object_cols:
                    if engineered_data[col].isnull().any():
                        engineered_data[col] = engineered_data[col].fillna(engineered_data[col].mode().iloc[0])

                # Drop any remaining rows with NaN as a last resort
                if engineered_data.isnull().any().any():
                    engineered_data = engineered_data.dropna()
            except Exception as _:
                pass
            
            # Build models
            model_builder = COVIDModelBuilder(engineered_data, target_column='DIED')
            model_builder.build_basic_models()
            model_builder.build_ensemble_models()
            
            # Evaluate models
            evaluator = COVIDModelEvaluator(model_builder, engineered_data)
            
            data = engineered_data
            print("Data and models loaded successfully!")
            return True
        else:
            print("Failed to load data")
            return False
            
    except Exception as e:
        print(f"Error loading data and models: {e}")
        return False


def ensure_loaded() -> bool:
    """Ensure data and models are loaded exactly once (lazy init for non-__main__ runs)."""
    global data, model_builder, evaluator
    if data is None or model_builder is None:
        return load_data_and_models()
    return True

@app.route('/')
def index():
    """Main dashboard page"""
    ensure_loaded()
    return render_template('index.html')

@app.route('/data_overview')
def data_overview():
    """Data overview page"""
    if data is None:
        return jsonify({'error': 'Data not loaded'})
    
    # Basic statistics
    stats = {
        'total_samples': len(data),
        'total_features': len(data.columns),
        'numeric_features': len(data.select_dtypes(include=[np.number]).columns),
        'categorical_features': len(data.select_dtypes(include=['object']).columns),
        'missing_data_percentage': (data.isnull().sum().sum() / (data.shape[0] * data.shape[1])) * 100
    }
    
    return render_template('data_overview.html', stats=stats)

@app.route('/exploratory_analysis')
def exploratory_analysis():
    """Exploratory data analysis page"""
    if data is None:
        return jsonify({'error': 'Data not loaded'})
    
    return render_template('exploratory_analysis.html')

@app.route('/model_performance')
def model_performance():
    """Model performance page"""
    if model_builder is None:
        return jsonify({'error': 'Models not loaded'})
    
    return render_template('model_performance.html')

@app.route('/api/data_summary')
def api_data_summary():
    """API endpoint for data summary"""
    if not ensure_loaded():
        return jsonify({'error': 'Data not loaded'})
    
    summary = {
        'shape': data.shape,
        'columns': list(data.columns),
        'dtypes': {col: str(dtype) for col, dtype in data.dtypes.items()},
        'missing_counts': data.isnull().sum().to_dict(),
        'numeric_summary': data.describe().to_dict() if len(data.select_dtypes(include=[np.number]).columns) > 0 else {}
    }
    
    return jsonify(summary)

@app.route('/api/age_distribution')
def api_age_distribution():
    """API endpoint for age distribution"""
    if not ensure_loaded() or 'AGE' not in data.columns:
        return jsonify({'error': 'Age data not available'})
    
    age_data = data['AGE'].dropna()
    
    # Create histogram data
    hist, bins = np.histogram(age_data, bins=20)
    
    return jsonify({
        'histogram': hist.tolist(),
        'bins': bins.tolist(),
        'mean': float(age_data.mean()),
        'median': float(age_data.median()),
        'std': float(age_data.std())
    })

@app.route('/api/comorbidity_analysis')
def api_comorbidity_analysis():
    """API endpoint for comorbidity analysis"""
    if not ensure_loaded():
        return jsonify({'error': 'Data not loaded'})
    
    # Column name in dataset is 'HIPERTENSION' (single P)
    comorbidity_cols = ['DIABETES', 'COPD', 'ASTHMA', 'HIPERTENSION', 'CARDIOVASCULAR', 'OBESITY', 'HIPERTENSION']
    # Deduplicate while preserving order
    seen = set()
    comorbidity_cols = [c for c in comorbidity_cols if not (c in seen or seen.add(c))]
    existing_cols = [col for col in comorbidity_cols if col in data.columns]
    
    if not existing_cols:
        return jsonify({'error': 'No comorbidity data available'})
    
    comorbidity_counts = data[existing_cols].sum()
    
    return jsonify({
        'conditions': existing_cols,
        'counts': comorbidity_counts.tolist(),
        'percentages': [(count / len(data)) * 100 for count in comorbidity_counts.values]
    })

@app.route('/api/mortality_analysis')
def api_mortality_analysis():
    """API endpoint for mortality analysis"""
    if not ensure_loaded() or 'DIED' not in data.columns:
        return jsonify({'error': 'Mortality data not available'})
    
    mortality_data = data.groupby('DIED').size()
    total_patients = len(data)
    
    return jsonify({
        'survived': int(mortality_data.get(0, 0)),
        'died': int(mortality_data.get(1, 0)),
        'total': total_patients,
        'mortality_rate': float(mortality_data.get(1, 0) / total_patients * 100)
    })

@app.route('/api/model_comparison')
def api_model_comparison():
    """API endpoint for model comparison"""
    if not ensure_loaded():
        return jsonify({'error': 'Models not loaded'})
    
    comparison = model_builder.get_model_comparison()
    
    return jsonify({
        'models': comparison['Model'].tolist(),
        'accuracy': comparison['Accuracy'].tolist(),
        'precision': comparison['Precision'].tolist(),
        'recall': comparison['Recall'].tolist(),
        'f1_score': comparison['F1-Score'].tolist(),
        'auc': [float(x) if not pd.isna(x) else None for x in comparison['AUC']],
        'training_time': comparison['Training Time (s)'].tolist()
    })

@app.route('/api/feature_importance')
def api_feature_importance():
    """API endpoint for feature importance"""
    if not ensure_loaded() or not hasattr(model_builder, 'feature_engineer'):
        return jsonify({'error': 'Feature engineering not available'})
    
    feature_importance = model_builder.feature_engineer.feature_importance
    
    if len(feature_importance) == 0:
        return jsonify({'error': 'No feature importance data available'})
    
    top_features = feature_importance.head(15)
    
    return jsonify({
        'features': top_features['feature'].tolist(),
        'scores': top_features['score'].tolist()
    })

@app.route('/api/confusion_matrix/<model_name>')
def api_confusion_matrix(model_name):
    """API endpoint for confusion matrix of a specific model"""
    if not ensure_loaded() or model_name not in model_builder.results:
        return jsonify({'error': 'Model not found'})
    
    results = model_builder.results[model_name]
    y_pred = results['predictions']
    y_true = model_builder.y_test
    
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    
    return jsonify({
        'matrix': cm.tolist(),
        'labels': ['Survived', 'Died'],
        'true_negatives': int(cm[0, 0]),
        'false_positives': int(cm[0, 1]),
        'false_negatives': int(cm[1, 0]),
        'true_positives': int(cm[1, 1])
    })

@app.route('/api/roc_curve/<model_name>')
def api_roc_curve(model_name):
    """API endpoint for ROC curve of a specific model"""
    if not ensure_loaded() or model_name not in model_builder.results:
        return jsonify({'error': 'Model not found'})
    
    results = model_builder.results[model_name]
    
    if results['probabilities'] is None:
        return jsonify({'error': 'Model does not provide probabilities'})
    
    from sklearn.metrics import roc_curve, roc_auc_score
    fpr, tpr, _ = roc_curve(model_builder.y_test, results['probabilities'])
    auc = roc_auc_score(model_builder.y_test, results['probabilities'])
    
    return jsonify({
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist(),
        'auc': float(auc)
    })

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for making predictions"""
    if model_builder is None:
        return jsonify({'error': 'Models not loaded'})
    
    try:
        # Get input data from request
        input_data = request.get_json()
        
        # This is a simplified prediction - in practice, you'd need to preprocess the input
        # and use the actual trained model
        prediction = {
            'prediction': 'Sample prediction',
            'confidence': 0.85,
            'risk_factors': ['Age', 'Diabetes', 'Hypertension']
        }
        
        return jsonify(prediction)
        
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'data_loaded': data is not None,
        'models_loaded': model_builder is not None
    })

if __name__ == '__main__':
    print("Loading data and models...")
    if load_data_and_models():
        print("Starting Flask application...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load data and models. Exiting.")
