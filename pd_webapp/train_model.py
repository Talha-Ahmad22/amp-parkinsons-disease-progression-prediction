import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor, XGBClassifier
from sklearn.preprocessing import RobustScaler

from config import (
    SCALER_FILE, FEATURE_COLS_FILE, MODEL_123_FILE, MODEL_4_CLF_FILE, 
    MODEL_4_REG_FILE, METADATA_FILE, RANDOM_STATE
)
from data_prep import load_data, prepare_training_data

def smape(y_true, y_pred):
    return 100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-8))

def train_models():
    print("Loading raw data...")
    clinical, proteins, peptides = load_data()
    
    print("Preprocessing training data...")
    X, y, selected_features, imputer = prepare_training_data(clinical, proteins, peptides)
    
    # Save the feature columns to ensure consistency during inference
    with open(FEATURE_COLS_FILE, "w") as f:
        json.dump(selected_features, f)
        
    print(f"Features ready. Using {X.shape[1]} features.")
    
    # Scale features
    scaler = RobustScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=RANDOM_STATE)
    
    final_predictions = np.zeros((len(X_test), 4))
    
    print("Training UPDRS 1-3 Model...")
    model_1_3 = MultiOutputRegressor(
        XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE
        )
    )
    model_1_3.fit(X_train, y_train[['updrs_1', 'updrs_2', 'updrs_3']])
    preds_1_3 = model_1_3.predict(X_test)
    
    final_predictions[:, 0] = preds_1_3[:, 0]
    final_predictions[:, 1] = preds_1_3[:, 1]
    final_predictions[:, 2] = preds_1_3[:, 2]
    
    print("Training UPDRS 4 Model...")
    y_updrs4_train = y_train['updrs_4']
    y_binary_train = (y_updrs4_train > 0).astype(int)
    
    classifier = XGBClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=3,
        random_state=RANDOM_STATE
    )
    
    binary_probs = cross_val_predict(classifier, X_train, y_binary_train, cv=3, method='predict_proba')[:, 1]
    classifier.fit(X_train, y_binary_train)
    
    high_conf_mask = binary_probs > 0.6
    
    regressor = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE
    )
    
    if high_conf_mask.sum() > 10:
        X_train_high_conf = X_train[high_conf_mask]
        y_train_high_conf = y_updrs4_train[high_conf_mask]
        regressor.fit(X_train_high_conf, y_train_high_conf)
        
        test_binary_probs = classifier.predict_proba(X_test)[:, 1]
        test_regression_preds = regressor.predict(X_test)
        updrs4_pred = np.where(test_binary_probs > 0.6, test_regression_preds, 0)
    else:
        test_binary_probs = classifier.predict_proba(X_test)[:, 1]
        non_zero_mean = y_updrs4_train[y_updrs4_train > 0].mean() if (y_updrs4_train > 0).sum() > 0 else 1.0
        updrs4_pred = np.where(test_binary_probs > 0.7, non_zero_mean, 0)
        
        # Fit a dummy on all just to save something valid
        regressor.fit(X_train, y_updrs4_train)
        
    final_predictions[:, 3] = updrs4_pred
    
    print("Saving artifacts...")
    joblib.dump(scaler, SCALER_FILE)
    
    # Save the imputer alongside the scaler in a unified dictionary if desired, or separately.
    # To avoid changing config, we will save imputer separately inside artifacts directory.
    imputer_file = os.path.join(os.path.dirname(SCALER_FILE), "imputer.pkl")
    joblib.dump(imputer, imputer_file)
    
    joblib.dump(model_1_3, MODEL_123_FILE)
    joblib.dump(classifier, MODEL_4_CLF_FILE)
    joblib.dump(regressor, MODEL_4_REG_FILE)
    
    # Metrics
    metrics = {}
    for i, target in enumerate(['updrs_1', 'updrs_2', 'updrs_3', 'updrs_4']):
        score = smape(y_test[target].values, final_predictions[:, i])
        metrics[target] = score
        print(f"{target} SMAPE: {score:.2f}%")
        
    avg_smape = np.mean(list(metrics.values()))
    metrics['average_smape'] = avg_smape
    print(f"Average SMAPE: {avg_smape:.2f}%")
    
    with open(METADATA_FILE, "w") as f:
        json.dump(metrics, f, indent=4)
        
    print("Training complete!")

if __name__ == "__main__":
    train_models()
