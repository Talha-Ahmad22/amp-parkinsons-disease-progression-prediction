# Parkinson's Disease Progression Prediction Web App Implementation Plan

This plan details the process of refactoring the `MidEval(1).ipynb` notebook into a production-style, locally runnable Windows web application using Streamlit. The application will use the strongest realistic no-leakage strategy (Strategy 7) identified in the notebook.

## User Review Required

> [!IMPORTANT]
> The final app will extract the exact logic for Strategy 7 (No Data Leakage). Strategy 7 uses the following methodology:
> - **UPDRS 1-3:** MultiOutputRegressor with XGBRegressor.
> - **UPDRS 4:** A two-stage model: XGBClassifier to predict if UPDRS_4 > 0, followed by XGBRegressor for non-zero predictions, combined using a confidence threshold (0.6).
> - **Preprocessing:** Log-transformation, Mutual Information feature selection (top 129), and RobustScaler.
> 
> Does this align with your expectations for the final production model?

## Proposed Changes

### Configuration and Setup
#### [NEW] [config.py](file:///d:/FYP/final%20code/pd_webapp/config.py)
Centralized configuration for file paths, target variables, and hyperparameter defaults to keep code modular.

#### [NEW] [requirements.txt](file:///d:/FYP/final%20code/pd_webapp/requirements.txt)
Dependencies required for running the application locally on Windows (e.g., streamlit, pandas, xgboost, scikit-learn).

#### [NEW] [.gitignore](file:///d:/FYP/final%20code/pd_webapp/.gitignore)
Standard Python `.gitignore` excluding `__pycache__`, `.venv`, and large dataset artifacts.

#### [NEW] [README.md](file:///d:/FYP/final%20code/pd_webapp/README.md)
Detailed setup instructions, project structure, and usage guide for Windows terminal.

---

### Data and Machine Learning Pipeline
#### [NEW] [data_prep.py](file:///d:/FYP/final%20code/pd_webapp/data_prep.py)
Functions extracted from the notebook to ensure consistent preprocessing between training and inference:
- Loading and merging clinical, proteins, and peptides datasets.
- Log-transforming NPX and peptide abundance.
- Pivoting data to wide format.
- Selecting features based on MI (or loading saved MI features during inference).
- Scaling using `RobustScaler`.
- Leakage prevention by removing specific columns.

#### [NEW] [train_model.py](file:///d:/FYP/final%20code/pd_webapp/train_model.py)
Script to execute the complete training pipeline based on Strategy 7.
- Trains the models and saves the following artifacts to the `artifacts/` folder:
  - `scaler.pkl`
  - `feature_columns.json` (to ensure exact feature order during inference)
  - `model_updrs123.pkl`
  - `model_updrs4_classifier.pkl`
  - `model_updrs4_regressor.pkl`
  - `metadata.json` (containing model evaluation metrics)

#### [NEW] [predict.py](file:///d:/FYP/final%20code/pd_webapp/predict.py)
Inference-only logic.
- Loads saved artifacts.
- Preprocesses single or batch input records using functions from `data_prep.py` without refitting scalers or imputers.
- Generates predictions for UPDRS 1-4.

---

### Web Application
#### [NEW] [app.py](file:///d:/FYP/final%20code/pd_webapp/app.py)
Professional Streamlit application with a modern UI.
- Sidebar navigation.
- **Home:** Overview and severity interpretation.
- **Single Patient Prediction:** Form for manual data entry and visual prediction display.
- **Batch Prediction:** CSV upload and download functionality.
- **Model Info:** Details about Strategy 7, features used, metrics, and methodology.

#### [NEW] Sample Data Generation
A script to generate a `sample_patient.csv` containing a realistic inference schema for testing the Batch Prediction feature.

## Verification Plan

### Automated Tests
1. Run `python train_model.py` to ensure the entire training pipeline executes without errors and generates the expected artifacts.
2. Load a sample patient via `predict.py` to ensure inference works deterministically using saved artifacts.

### Manual Verification
1. Launch the app with `streamlit run app.py`.
2. Test the "Single Patient Prediction" UI, ensuring inputs yield predictions without errors.
3. Upload `sample_patient.csv` to the "Batch Prediction" page, verify successful batch prediction, and download the results.
