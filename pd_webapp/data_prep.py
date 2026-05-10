import os
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import mutual_info_regression
import logging

from config import DATA_DIR, TARGET_COLS

logger = logging.getLogger(__name__)

def load_data():
    """Load raw data from CSV files."""
    try:
        clinical = pd.read_csv(os.path.join(DATA_DIR, "train_clinical_data.csv"))
        proteins = pd.read_csv(os.path.join(DATA_DIR, "train_proteins.csv"))
        peptides = pd.read_csv(os.path.join(DATA_DIR, "train_peptides.csv"))
        return clinical, proteins, peptides
    except FileNotFoundError as e:
        logger.error(f"Dataset not found: {e}")
        raise

def merge_datasets(clinical, proteins, peptides):
    """Merge proteins, peptides, and clinical data."""
    # Aggregate peptides
    peptide_agg = (
        peptides.groupby(["visit_id", "UniProt"])["PeptideAbundance"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "PeptideAbundance_mean", "std": "PeptideAbundance_std"})
    )
    
    # Merge peptides to proteins
    merged_protein = proteins.merge(peptide_agg, on=["visit_id", "UniProt"], how="left")
    
    # Merge with clinical
    merged_all = clinical.merge(merged_protein, on=["visit_id", "patient_id", "visit_month"], how="inner")
    
    return merged_all

def transform_and_pivot(df):
    """Log-transform and pivot the dataset so UniProt features become columns."""
    df_norm = df.copy()
    
    for col in ["NPX", "PeptideAbundance_mean", "PeptideAbundance_std"]:
        if col in df_norm.columns:
            df_norm[col] = np.log1p(df_norm[col])
            
    wide_df = df_norm.pivot_table(
        index=['visit_id', 'patient_id', 'visit_month', 'updrs_1', 'updrs_2', 'updrs_3', 'updrs_4',
               'upd23b_clinical_state_on_medication'],
        columns='UniProt',
        values=['NPX', 'PeptideAbundance_mean', 'PeptideAbundance_std']
    )
    
    wide_df.columns = [f'{lvl1}_{lvl2}' for lvl1, lvl2 in wide_df.columns]
    wide_df.reset_index(inplace=True)
    return wide_df

def remove_leakage_columns(df):
    """Remove columns that can leak the target."""
    df_clean = df.copy()
    
    # Remove potentially leaky columns (except the targets themselves if we need them)
    leaky_columns = [col for col in df_clean.columns if any(target in col for target in ['updrs', 'UPDRS']) and col not in TARGET_COLS]
    if leaky_columns:
        df_clean = df_clean.drop(columns=leaky_columns)
        
    if 'patient_id' in df_clean.columns:
        df_clean = df_clean.drop(columns=['patient_id'])
        
    return df_clean

def prepare_training_data(clinical, proteins, peptides):
    """Full preprocessing pipeline for training."""
    merged_all = merge_datasets(clinical, proteins, peptides)
    wide_df = transform_and_pivot(merged_all)
    
    # Feature columns
    feature_cols = [c for c in wide_df.columns if any(x in c for x in ['NPX_', 'PeptideAbundance_'])]
    X = wide_df[feature_cols]
    
    # Impute
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols, index=wide_df.index)
    
    # MI Selection
    mi_scores = pd.Series(0.0, index=feature_cols)
    valid_targets = 0
    
    for target in TARGET_COLS:
        if target in wide_df.columns:
            mask = wide_df[target].notna()
            if mask.sum() > 10:
                mi = mutual_info_regression(
                    X_imputed.loc[mask],
                    wide_df.loc[mask, target],
                    random_state=42
                )
                mi_scores += pd.Series(mi, index=feature_cols)
                valid_targets += 1
                
    if valid_targets > 0:
        mi_scores = mi_scores / valid_targets
        
    top_k = min(129, len(feature_cols))
    selected_features = mi_scores.sort_values(ascending=False).head(top_k).index.tolist()
    
    # Final dataframe construction
    X_mi = X_imputed[selected_features]
    
    final_df = pd.concat([
        wide_df[['visit_id', 'updrs_1', 'updrs_2', 'updrs_3', 'updrs_4']],
        X_mi
    ], axis=1)
    
    # Clean leakage
    final_df = remove_leakage_columns(final_df)
    
    # Drop non-numeric
    non_numeric_cols = final_df.select_dtypes(exclude=['number']).columns
    final_df = final_df.drop(columns=non_numeric_cols)
    
    # Save training targets and features
    y = final_df[TARGET_COLS]
    X_final = final_df.drop(columns=TARGET_COLS)
    
    # Instead of just fillna, use an imputer so we can save it for inference
    final_imputer = SimpleImputer(strategy='median')
    X_final = pd.DataFrame(final_imputer.fit_transform(X_final), columns=X_final.columns, index=X_final.index)
    
    return X_final, y, selected_features, final_imputer

def prepare_inference_data(df, selected_features, scaler, imputer=None):
    """Preprocess data for inference. df should be a flattened dataframe containing the selected_features."""
    X = df.copy()
    
    # Ensure all selected features are present
    for col in selected_features:
        if col not in X.columns:
            X[col] = np.nan
            
    X = X[selected_features]
    
    # Impute missing values (using the median logic or simple fillna)
    if imputer is not None:
        X = pd.DataFrame(imputer.transform(X), columns=selected_features)
    else:
        # Fallback to median
        X = X.fillna(X.median())
        X = X.fillna(0) # In case all are NaN
        
    # Scale
    X_scaled = pd.DataFrame(scaler.transform(X), columns=selected_features)
    return X_scaled
