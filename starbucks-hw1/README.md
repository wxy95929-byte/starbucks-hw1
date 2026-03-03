# Starbucks Customer Ordering Patterns - Complete ML Pipeline

This repository contains a full end-to-end machine learning workflow for the **Starbucks Customer Ordering Patterns** dataset.

## What is implemented

1. Data visualization and exploratory analysis
2. Regression models:
   - Linear Regression
   - Lasso
   - Ridge
   - CART (Decision Tree Regressor)
   - Random Forest Regressor
   - LightGBM Regressor
3. Five-fold cross-validation
4. SHAP explainability plots
5. Streamlit app with four tabs:
   - Executive Summary
   - Data Visualization
   - Model Reports
   - SHAP & Interactive Prediction

## Target

- `customer_satisfaction` (1-5)

## Project structure

```text
starbucks-hw1/
  app.py
  requirements.txt
  README.md
  data/raw/starbucks_customer_ordering_patterns.csv
  figures/
  models/
  src/
    preprocess.py
    make_eda.py
    train_models.py
    shap_analysis.py
```

## Setup

```bash
cd /Users/MichaelYan/Documents/Playground/starbucks-hw1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run full pipeline

```bash
python src/run_pipeline.py
streamlit run app.py
```

Or run each stage manually:

```bash
python src/make_eda.py
python src/train_models.py
python src/shap_analysis.py
streamlit run app.py
```

## Quick test run

```bash
python src/run_pipeline.py --quick
streamlit run app.py
```

## Outputs

- EDA figures saved to `figures/`
- Trained models and metrics saved to `models/`
- SHAP plots saved to `figures/`
- If `lightgbm` or `shap` are unavailable in your local environment, the pipeline still runs and reports what was skipped.
