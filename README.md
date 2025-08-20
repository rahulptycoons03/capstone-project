# COVID-19 Data Analysis Capstone Project

## Project Overview
This project analyzes COVID-19 patient data to understand factors affecting patient outcomes and build predictive models for patient classification and mortality prediction.

## Project Structure
```
capstone-project/
├── data/
│   ├── raw/
│   │   └── Covid_Dataset.csv
│   └── processed/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_building.ipynb
│   └── 05_model_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── models.py
│   └── evaluation.py
├── dashboard/
│   ├── app.py
│   └── templates/
├── requirements.txt
├── config.py
└── README.md
```

## Dataset Description
The COVID-19 dataset contains patient information with the following key variables:
- **Demographics**: USMER, SEX, AGE, PREGNANT
- **Medical Conditions**: DIABETES, COPD, ASTHMA, HYPERTENSION, CARDIOVASCULAR, OBESITY, RENAL_CHRONIC
- **Treatment**: INTUBED, ICU, PATIENT_TYPE
- **Outcomes**: DATE_DIED, CLASSIFICATION_FINAL

## Project Phases

### Phase 1: Data Understanding & Preprocessing
- Data dictionary creation
- Variable categorization (numeric vs categorical)
- Missing value analysis
- Data quality assessment

### Phase 2: Exploratory Data Analysis (EDA)
- Variable relationships
- Multi-collinearity analysis
- Distribution analysis
- Outlier detection and treatment
- Statistical significance testing

### Phase 3: Feature Engineering
- Data transformations
- Scaling and normalization
- Feature selection
- Dimensionality reduction (PCA)

### Phase 4: Model Building
- **Classification Models**: Decision Tree, Random Forest, SVM, Logistic Regression
- **Clustering**: K-Means with PCA
- Cross-validation and hyperparameter tuning
- Ensemble methods

### Phase 5: Model Evaluation
- Performance metrics (Precision, Recall, F1-score, AUC)
- Model comparison
- Bias-variance analysis
- Business recommendations

### Phase 6: Dashboard Development
- Interactive visualizations
- Model performance metrics
- Real-time predictions
- Failure case analysis

## Getting Started
1. Install requirements: `pip install -r requirements.txt`
2. Run Jupyter notebooks in sequence
3. Launch dashboard: `python dashboard/app.py`

## Business Value
- **Healthcare**: Improved patient risk assessment and resource allocation
- **Social**: Better understanding of COVID-19 risk factors
- **Research**: Insights for future pandemic preparedness
