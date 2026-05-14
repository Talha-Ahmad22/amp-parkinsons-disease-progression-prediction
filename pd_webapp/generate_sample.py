import os
import json
import pandas as pd
import numpy as np
from config import FEATURE_COLS_FILE, SAMPLE_DATA_DIR

def generate_sample():
    print(f"Loading feature columns from {FEATURE_COLS_FILE}...")
    if not os.path.exists(FEATURE_COLS_FILE):
        print("Error: feature_columns.json not found. Please run train_model.py first.")
        return
        
    with open(FEATURE_COLS_FILE, "r") as f:
        feature_columns = json.load(f)
        
    print(f"Generating comprehensive demo data with {len(feature_columns)} features...")
    
    np.random.seed(42)
    sample_data = []
    
    # Generate 3 different patients to show dashboard selection
    patients = ['patient_101', 'patient_102', 'patient_103']
    months = [0, 6, 12, 24, 36, 48]
    
    for p_id in patients:
        # Give each patient a base profile
        base_profile = {col: np.random.normal(loc=11.0, scale=1.5) for col in feature_columns}
        
        # Give each patient a unique "drift" rate for each protein to simulate disease progression
        drifts = {col: np.random.normal(loc=0.01, scale=0.02) for col in feature_columns}
        
        for m in months:
            patient_visit = {}
            patient_visit['visit_id'] = f"{p_id}_month_{m}"
            patient_visit['patient_id'] = p_id
            
            for col in feature_columns:
                # Value = base + drift*month + some noise
                val = base_profile[col] + (drifts[col] * m) + np.random.normal(loc=0, scale=0.2)
                patient_visit[col] = val
                
            sample_data.append(patient_visit)
            
    df = pd.DataFrame(sample_data)
    
    # 1. Base Data
    cols = ['visit_id', 'patient_id'] + [c for c in df.columns if c not in ['visit_id', 'patient_id']]
    df = df[cols]
    output_path = os.path.join(SAMPLE_DATA_DIR, "sample_patient.csv")
    df.to_csv(output_path, index=False)
    print(f"Successfully generated {output_path}")

    # 2. Robust Demo Data (Extra + Missing Features)
    df_robust = df.copy()
    
    # Add Extra Features
    extra_features = ["Heart_Rate", "Blood_Pressure_Sys", "Blood_Pressure_Dia", "Cholesterol", "BMI", "Unrelated_Protein_XYZ"]
    for extra in extra_features:
        df_robust[extra] = np.random.normal(loc=50.0, scale=10.0, size=len(df_robust))
        
    # Drop some required features to simulate missing data (imputation needed)
    cols_to_drop = np.random.choice(feature_columns, size=3, replace=False)
    df_robust = df_robust.drop(columns=cols_to_drop)
    
    # Shuffle columns
    robust_cols = ['visit_id', 'patient_id'] + list(np.random.permutation([c for c in df_robust.columns if c not in ['visit_id', 'patient_id']]))
    df_robust = df_robust[robust_cols]
    
    robust_output_path = os.path.join(SAMPLE_DATA_DIR, "comprehensive_demo_data.csv")
    df_robust.to_csv(robust_output_path, index=False)
    print(f"Successfully generated {robust_output_path} (Contains multiple patients, longitudinal data, extra columns, and missing columns for full demo)")

if __name__ == "__main__":
    generate_sample()
