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
        
    print(f"Generating sample patient data with {len(feature_columns)} features...")
    
    # Create 3 sample patients with realistic random values
    # Based on notebook, features are log1p transformed NPX or PeptideAbundance, 
    # which generally range from 8 to 15.
    
    np.random.seed(42)
    sample_data = []
    
    for i in range(3):
        patient = {}
        for col in feature_columns:
            # Generate random realistic value for the feature
            patient[col] = np.random.normal(loc=11.0, scale=1.5)
            
        # Also include visit_id for identification (not used by model but good for CSV)
        patient['visit_id'] = f"patient_999_month_{i*6}"
        sample_data.append(patient)
        
    df = pd.DataFrame(sample_data)
    
    # Move visit_id to front
    cols = ['visit_id'] + [c for c in df.columns if c != 'visit_id']
    df = df[cols]
    
    output_path = os.path.join(SAMPLE_DATA_DIR, "sample_patient.csv")
    df.to_csv(output_path, index=False)
    print(f"Successfully generated {output_path}")

    # Generate a robust sample with extra features
    extra_features = ["Heart_Rate", "Blood_Pressure_Sys", "Blood_Pressure_Dia", "Cholesterol", "BMI", "Unrelated_Protein_XYZ"]
    df_extra = df.copy()
    for extra in extra_features:
        df_extra[extra] = np.random.normal(loc=50.0, scale=10.0, size=len(df_extra))
    
    # Shuffle columns a bit to simulate messy data (keeping visit_id first)
    cols_extra = ['visit_id'] + list(np.random.permutation([c for c in df_extra.columns if c != 'visit_id']))
    df_extra = df_extra[cols_extra]
    
    extra_output_path = os.path.join(SAMPLE_DATA_DIR, "sample_patient_with_extra_features.csv")
    df_extra.to_csv(extra_output_path, index=False)
    print(f"Successfully generated {extra_output_path} (for robust feature testing)")

if __name__ == "__main__":
    generate_sample()
