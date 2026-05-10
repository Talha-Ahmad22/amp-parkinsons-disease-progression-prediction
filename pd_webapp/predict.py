import os
import json
import joblib
import pandas as pd
import numpy as np

from config import (
    SCALER_FILE, FEATURE_COLS_FILE, MODEL_123_FILE, MODEL_4_CLF_FILE, 
    MODEL_4_REG_FILE, UPDRS4_CONFIDENCE_THRESHOLD, ARTIFACTS_DIR
)
from data_prep import prepare_inference_data

class ParkinsonPredictor:
    def __init__(self):
        self.scaler = None
        self.imputer = None
        self.feature_columns = None
        self.model_1_3 = None
        self.model_4_clf = None
        self.model_4_reg = None
        self.is_loaded = False
        
    def load_artifacts(self):
        """Load all saved models and artifacts."""
        try:
            self.scaler = joblib.load(SCALER_FILE)
            
            imputer_file = os.path.join(ARTIFACTS_DIR, "imputer.pkl")
            if os.path.exists(imputer_file):
                self.imputer = joblib.load(imputer_file)
                
            with open(FEATURE_COLS_FILE, "r") as f:
                self.feature_columns = json.load(f)
                
            self.model_1_3 = joblib.load(MODEL_123_FILE)
            self.model_4_clf = joblib.load(MODEL_4_CLF_FILE)
            self.model_4_reg = joblib.load(MODEL_4_REG_FILE)
            
            self.is_loaded = True
            return True
        except Exception as e:
            print(f"Error loading artifacts: {e}")
            return False
            
    def validate_input(self, df):
        """Basic validation to ensure df is a pandas DataFrame."""
        if not isinstance(df, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")
        if len(df) == 0:
            raise ValueError("Input DataFrame is empty.")
            
    def predict_patient(self, df):
        """Predict UPDRS scores for the given DataFrame."""
        if not self.is_loaded:
            self.load_artifacts()
            
        self.validate_input(df)
        
        # Preprocess
        X_processed = prepare_inference_data(df, self.feature_columns, self.scaler, self.imputer)
        
        # Predict UPDRS 1-3
        preds_1_3 = self.model_1_3.predict(X_processed)
        
        # Predict UPDRS 4
        binary_probs = self.model_4_clf.predict_proba(X_processed)[:, 1]
        regression_preds = self.model_4_reg.predict(X_processed)
        
        preds_4 = np.where(binary_probs > UPDRS4_CONFIDENCE_THRESHOLD, regression_preds, 0)
        
        # Combine
        final_preds = np.column_stack((preds_1_3, preds_4))
        
        # Post-process (clip to valid ranges)
        final_preds[:, 0] = np.clip(final_preds[:, 0], 0, 40)
        final_preds[:, 1] = np.clip(final_preds[:, 1], 0, 50)
        final_preds[:, 2] = np.clip(final_preds[:, 2], 0, 100)
        final_preds[:, 3] = np.clip(final_preds[:, 3], 0, 20)
        
        return self.format_predictions(final_preds, df.index)
        
    def format_predictions(self, preds, index):
        """Format predictions into a DataFrame."""
        return pd.DataFrame({
            'updrs_1': preds[:, 0],
            'updrs_2': preds[:, 1],
            'updrs_3': preds[:, 2],
            'updrs_4': preds[:, 3]
        }, index=index)
        
    def get_feature_importances(self, df):
        """
        Calculate SHAP values for the given DataFrame.
        Returns a dictionary of SHAP values for each UPDRS score, and the processed feature dataframe.
        """
        if not self.is_loaded:
            self.load_artifacts()
            
        import shap
        
        self.validate_input(df)
        X_processed = prepare_inference_data(df, self.feature_columns, self.scaler, self.imputer)
        
        results = {}
        
        # UPDRS 1, 2, 3 (MultiOutputRegressor wrapper over XGBRegressor)
        for i, target_name in enumerate(['updrs_1', 'updrs_2', 'updrs_3']):
            estimator = self.model_1_3.estimators_[i]
            explainer = shap.TreeExplainer(estimator)
            shap_values = explainer.shap_values(X_processed)
            results[target_name] = shap_values
            
        # UPDRS 4 (We'll explain the regression part)
        explainer_4 = shap.TreeExplainer(self.model_4_reg)
        shap_values_4 = explainer_4.shap_values(X_processed)
        results['updrs_4'] = shap_values_4
        
        return results, X_processed
