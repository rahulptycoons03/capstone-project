#!/usr/bin/env python3
"""
COVID-19 Data Analysis Pipeline - Main Execution Script

This script runs the complete analysis pipeline:
1. Data loading and exploration
2. Data preprocessing
3. Feature engineering
4. Model building
5. Model evaluation
6. Dashboard generation
"""

import os
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append('src')

def main():
    """Main execution function"""
    print("🦠 COVID-19 Data Analysis Pipeline")
    print("=" * 50)
    
    # Check if data exists
    data_path = Path("data/raw/Covid_Dataset.csv")
    if not data_path.exists():
        print(f"❌ Error: Data file not found at {data_path}")
        print("Please ensure the COVID-19 dataset is in the data/raw/ directory")
        return False
    
    try:
        # Import our modules
        from data_loader import COVIDDataLoader
        from preprocessing import COVIDDataPreprocessor
        from feature_engineering import COVIDFeatureEngineer
        from models import COVIDModelBuilder
        from evaluation import COVIDModelEvaluator
        
        print("✅ All modules imported successfully")
        
        # Step 1: Data Loading and Exploration
        print("\n📊 Step 1: Loading and exploring the dataset...")
        loader = COVIDDataLoader(data_path)
        data = loader.load_data()
        
        if data is None:
            print("❌ Failed to load dataset")
            return False
        
        print(f"✅ Dataset loaded: {data.shape[0]:,} samples, {data.shape[1]} features")
        
        # Get basic information
        basic_info = loader.get_basic_info()
        print(f"📈 Dataset size: {basic_info['shape'][0]:,} × {basic_info['shape'][1]}")
        print(f"💾 Memory usage: {basic_info['memory_usage'] / 1024**2:.2f} MB")
        print(f"🔍 Duplicate rows: {basic_info['duplicate_rows']}")
        
        # Step 2: Data Preprocessing
        print("\n🧹 Step 2: Preprocessing the dataset...")
        preprocessor = COVIDDataPreprocessor(data)
        
        # Analyze missing values
        missing_analysis = preprocessor.analyze_missing_values()
        missing_vars = [var for var, info in missing_analysis.items() if info['missing_count'] > 0]
        if missing_vars:
            print(f"⚠️  Found missing values in {len(missing_vars)} variables")
        
        # Apply preprocessing
        preprocessor.handle_missing_values('auto')
        preprocessor.remove_duplicates()
        preprocessor.encode_categorical_variables('label')
        preprocessor.scale_numeric_variables('standard')
        preprocessor.handle_outliers('iqr')
        preprocessor.create_derived_features()
        
        # Get preprocessing summary
        preprocessing_summary = preprocessor.get_preprocessing_summary()
        print(f"✅ Preprocessing completed:")
        print(f"   • Original shape: {preprocessing_summary['original_shape']}")
        print(f"   • Final shape: {preprocessing_summary['final_shape']}")
        print(f"   • Steps applied: {len(preprocessing_summary['preprocessing_steps'])}")
        
        # Save preprocessed data
        clean_data = preprocessor.get_clean_data()
        loader.save_processed_data(clean_data, "covid_preprocessed.csv", "data/processed")
        preprocessor.save_preprocessing_info("data/processed/preprocessing_summary.txt")
        
        # Step 3: Feature Engineering
        print("\n🔧 Step 3: Feature engineering...")
        feature_engineer = COVIDFeatureEngineer(clean_data, target_column='DIED')
        
        # Analyze features
        dist_analysis = feature_engineer.analyze_feature_distributions()
        multicoll_analysis = feature_engineer.check_multicollinearity()
        print(f"✅ Feature analysis completed:")
        print(f"   • High correlation pairs: {multicoll_analysis['high_correlation_count']}")
        
        # Feature selection
        feature_importance = feature_engineer.perform_feature_selection('mutual_info', k=15)
        print(f"   • Selected {len(feature_engineer.selected_features)} features")
        
        # Create interaction features
        feature_engineer.create_interaction_features('manual')
        
        # Apply PCA
        pca_analysis = feature_engineer.apply_pca(n_components=0.95)
        print(f"   • PCA components: {pca_analysis['n_components']}")
        print(f"   • Variance explained: {pca_analysis['total_variance_explained']:.2%}")
        
        # Create risk categories
        feature_engineer.create_risk_categories()
        
        # Save engineered data
        engineered_data = feature_engineer.get_engineered_data()
        loader.save_processed_data(engineered_data, "covid_engineered.csv", "data/processed")
        feature_engineer.save_feature_engineering_info("data/processed/feature_engineering_summary.txt")
        
        # Step 4: Model Building
        print("\n🤖 Step 4: Building machine learning models...")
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
        print(f"✅ Model building completed:")
        print(f"   • Best model: {model_builder.best_model}")
        print(f"   • Best F1-Score: {model_builder.best_score:.4f}")
        print(f"   • Total models built: {len(model_builder.results)}")
        
        # Save model results
        model_builder.save_model_results("data/processed/model_results.txt")
        
        # Step 5: Model Evaluation
        print("\n📊 Step 5: Evaluating models and generating insights...")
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
        
        print("✅ Model evaluation completed")
        
        # Step 6: Dashboard Generation
        print("\n🌐 Step 6: Dashboard ready for launch...")
        print("To launch the dashboard, run:")
        print("   python dashboard/app.py")
        print("Then open http://localhost:5000 in your browser")
        
        # Final summary
        print("\n🎉 Pipeline completed successfully!")
        print("=" * 50)
        print("Generated files:")
        print("   • data/processed/covid_preprocessed.csv")
        print("   • data/processed/covid_engineered.csv")
        print("   • data/processed/preprocessing_summary.txt")
        print("   • data/processed/feature_engineering_summary.txt")
        print("   • data/processed/model_results.txt")
        print("   • data/processed/evaluation_report.txt")
        
        return True
        
    except Exception as e:
        print(f"❌ Error during pipeline execution: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🚀 Pipeline completed! Check the generated files and reports.")
    else:
        print("\n💥 Pipeline failed. Check the error messages above.")
        sys.exit(1)
