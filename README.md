# Diabetes Prediction Using Machine Learning and Explainable AI

## Overview

This project investigates the application of machine learning for diabetes classification using the DiaBD Bangladesh Diabetes Dataset. Ten machine learning algorithms were developed and compared using a consistent evaluation framework.

The final model is integrated into an interactive Streamlit application that accepts demographic information, clinical measurements and medical history.

## Dataset

- Dataset: DiaBD — A Diabetes Dataset for Enhanced Risk Analysis and Research in Bangladesh
- Publication year: 2025
- Original samples: 5,288
- Source: https://data.mendeley.com/datasets/m8cgwxs9s6/3
- DOI: https://doi.org/10.1016/j.dib.2025.111746

## Methodology

- Data cleaning and exploratory data analysis
- Feature engineering and feature selection
- Comparison of ten machine learning algorithms
- Class imbalance handling
- Hyperparameter tuning
- Stratified cross-validation
- Model evaluation and overfitting assessment
- Explainable AI using SHAP and permutation importance
- Streamlit application development

## Final Model

Soft Voting Classifier combining Logistic Regression, Random Forest and XGBoost.

## Test Performance

| Metric | Score |
|---|---:|
| Accuracy | 93.18% |
| Precision | 46.00% |
| Recall | 33.82% |
| F1-score | 38.98% |
| ROC-AUC | 85.78% |
| Average Precision | 37.71% |

## Running the Application Locally

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py
```

## Limitations

The dataset contains a substantially smaller proportion of diabetic participants. Consequently, accuracy alone does not adequately represent model performance.

The model demonstrates limited sensitivity to diabetic participants and has not been externally validated. Blood glucose may also be closely related to the diagnostic criteria used to establish diabetes status.

## Disclaimer

This project was developed for educational purposes. The application is not a medical diagnostic tool or a clinically validated diabetes risk assessment system.
