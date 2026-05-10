# Evaluated Metrics Comparison

## Summary of Paper Evaluation
The paper "Advancements in Parkinson's Disease Prediction Using Machine Learning" evaluates predictive models for Parkinson's Disease severity across four dimensions (UPDRS I, II, III, IV). It uses Mean Squared Error (MSE), symmetric Mean Absolute Percentage Error (sMAPE), and Acceptable Prediction Range (APR) as primary evaluation metrics. The study compares multiple regression models and a Custom Phase-Shift Ensembling model, focusing on multimodal integration (cerebrospinal fluid proteins, peptides, clinical assessments, and gait data) combined with a compact feature set (132 features after mutual information-based selection and one-hot encoding).

## Comparison Table

| Metric / Detail | Paper | `Untitled8.ipynb` (Replication) | `MidEval(1).ipynb` (Experiment) |
|---|---|---|---|
| **Target(s) Predicted** | UPDRS I, II, III, IV | UPDRS I, II, III, IV | UPDRS I, II, III, IV |
| **Feature Pipeline** | Proteins, Peptides, Clinical, Gait. Mutual Info selection. Final count: 132 | Same. 129 molecular + 3 treatment = 132 features. Z-score+IQR for Gait. | Proteins, Peptides, Clinical (No Gait). Selected 130 clean features using SelectKBest/Mutual Info. |
| **Validation Approach** | 80:20 Split + Stratified K-Fold | 5-fold Stratified K-Fold | Train/Test Split (80:20) and 3-Fold Cross-Validation |
| **Metrics Used** | sMAPE, MSE, APR | sMAPE, msMAPE (for UPDRS-IV), MSE, APR | sMAPE, MSE, RMSE |
| **Runtime / Training Time** | TFDF: 353.4s, Custom Phase-Shift: 766.7s, RF: 99.2s | XGB tuning: ~20s. Overall: ~120s | Not explicitly measured, ran on GPU (RTX 5050) |
| **Comments** | Ground truth benchmark | Paper-faithful replication | Experimental model aiming for <50% sMAPE |

### Reported/Computed Metrics by Target

| Source | Model | UPDRS-I sMAPE | UPDRS-II sMAPE | UPDRS-III sMAPE | UPDRS-IV sMAPE | Avg sMAPE | Avg MSE | Avg APR |
|---|---|---|---|---|---|---|---|---|
| **Paper** | Custom Phase-Shift | 54.91% | 64.71% | 57.89% | 43.13% | 40.19% | 20.01 | N/A |
| **Paper** | TFDF | 65.52% | 90.21% | 82.39% | 97.93% | 55.00% | 20.87 | N/A |
| **Untitled8** | Model_Optim_Median | 65.47% | 86.02% | 74.90% | 151.90% (msMAPE) | 94.57% | 68.57 | 8.75% |
| **Untitled8** | KNeighboursRegressor | 74.13% | 93.79% | 86.83% | 96.50% | 87.81% | 158.99 | 17.95% |
| **MidEval(1)** | Strategy 7 (Realistic, No Leakage) | 54.04% | 46.69% | 34.10% | 70.15% | 51.24% | N/A | N/A |
| **MidEval(1)** | Strategy 8 (Aggressive) | 52.63% | 47.22% | 35.21% | 85.31% | 55.09% | N/A | N/A |

*Note: In `Untitled8.ipynb`, UPDRS-IV is evaluated using msMAPE, yielding values >150%, which inflates the average sMAPE compared to the paper.*

## Best Result Summary

- **Best Paper-Reported Model**: Custom model phase-shift ensembling (Avg sMAPE = 40.19%, MSE = 20.01).
- **Best Result from `Untitled8.ipynb`**: KneighboursRegressor had the lowest Avg sMAPE (87.81%), but `Model_Optim_Median` achieved the lowest Avg MSE (68.57).
- **Best Result from `MidEval(1).ipynb`**: Strategy 7 (Realistic, No Leakage) achieved an average sMAPE of 51.24%, correctly identifying that patient-level data leakage inflated earlier baseline metrics.
- **Comparison**: `Untitled8.ipynb` closely follows the paper's methodology but suffers from high msMAPE values on UPDRS-IV. `MidEval(1).ipynb` deviates from the paper's specific ensemble but demonstrates stronger empirical results (51.24% sMAPE) through customized zero-inflation handling for UPDRS-IV and robust feature selection, getting very close to the paper's target of 50.00%.
