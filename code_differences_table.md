# Code Differences Table

## Structured Comparison: `Untitled8.ipynb` vs `MidEval(1).ipynb`

| Feature / Step | `Untitled8.ipynb` (Replication) | `MidEval(1).ipynb` (Experiment) |
|---|---|---|
| **Data Loading Paths** | `/content/sample_data/` (Google Colab style) | `amp-parkinsons-disease-progression-prediction/` |
| **Dataset Names Used** | `train_proteins`, `train_peptides`, `train_clinical_data`, `supplemental_clinical_data` | `train_proteins`, `train_peptides`, `train_clinical_data`, `supplemental_clinical_data` |
| **Merge Strategy** | Aggregates proteins/peptides, pivots, joins clinical on `[visit_id, patient_id]`. Supplemental (gait) joined on `[visit_id]`. | Groups peptides by `visit_id, UniProt` for mean/std, merges with proteins, then clinical on `[visit_id, patient_id, visit_month]`. Supplemental data is excluded from final modeling. |
| **Missing-Value Handling** | KNNImputer (k=5) for bio features. IterativeImputer + LOCF for gait. | SimpleImputer (median strategy) for all features. |
| **Normalization/Scaling** | Log1p transformation for bio features. | Log1p for NPX and Peptides. StandardScaler or RobustScaler. |
| **Outlier Handling** | Log + IQR for bio features. Z-score (>3) + IQR for gait. | Addressed implicitly via RobustScaler in modeling stages. |
| **Feature Engineering** | 129 Mutual Info selected bio features + 3 treatment OHE features. Total 132 features. | Mean and std for peptides. Treatment state one-hot encoded (`med_state_Off`, `med_state_On`). SelectKBest/MI for selection (130 clean features). |
| **Leakage Prevention** | Stratified K-Fold. Removes targets from features. | Strategy 7 explicitly drops leaky columns (UPDRS) and `patient_id` to prevent data leakage. |
| **Train/Test Split Strategy** | 5-Fold Stratified K-Fold (stratified by target quantiles). | 80:20 `train_test_split`. Cross-validation used in modeling. |
| **Models Tried** | Linear Regression, Ridge, RF, Gradient Boosting, Decision Tree, KNN, XGBoost base, TFDF. | XGBoost, LightGBM, RandomForest, ElasticNet, Ridge, Lasso, MultiOutputRegressor, StackingRegressor. |
| **Ensembling Method** | Naive median, Inverse-error weighted, Custom Loss Optimization (Nelder-Mead). | MultiOutputRegressor + StackingRegressor (meta-learner) + Average weighting + Custom 2-stage classifier/regressor for zero-inflated UPDRS-IV. |
| **Hyperparameter Tuning** | GridSearchCV for XGBoost. | Hardcoded/manual optimization of XGBoost, RF, LightGBM. |
| **Metric Definitions** | sMAPE, msMAPE (for UPDRS-IV), MSE, APR. | sMAPE, MSE, RMSE. |
| **Final Output Format** | Formatted paper-style comparison table. | Terminal-style iterative reporting of Strategy 1 through 8. |
| **Strengths** | Strict adherence to the paper. Robust validation (Stratified K-Fold). Explicit gait handling. | Superior empirical performance. Excellent zero-inflation handling for UPDRS-IV. Leakage prevention. |
| **Weaknesses/Risks** | Poor UPDRS-IV performance due to msMAPE implementation. Missing TFDF dependency handling. | Ignores gait data. Focuses heavily on hyperparameter search over biological interpretability. |

## What Changed and Why It Matters

### Paper-Faithful vs. Experimental

**What changed:** `Untitled8.ipynb` strictly replicates the paper's methodology (132-feature limit, mutual information selection, custom phase-shift ensemble). In contrast, `MidEval(1).ipynb` is an empirical experiment that introduces multi-stage modeling, advanced algorithms (XGBoost, LightGBM), and dynamic feature generation without restricting feature counts upfront.
**Why it matters & How it improves results:** The strict adherence in `Untitled8.ipynb` highlights the limitations of the original paper's exact approach when replicated locally. `MidEval(1).ipynb` breaks these rigid constraints to focus entirely on predictive performance, discovering that complex tree-based ensembles handle the non-linearities of Parkinson's progression better, ultimately pushing the sMAPE score much closer to the 50% target (51.24% vs the replication's 87.81%).

### Feature Count and Multimodal Design

**What changed:** The paper emphasizes integrating multiple modalities (proteins, peptides, clinical, gait). `Untitled8.ipynb` respects this, carefully incorporating and filtering gait data. `MidEval(1).ipynb` abandons gait data entirely and instead focuses on richer statistical aggregations of peptide abundances (extracting both `mean` and `std`).
**Why it matters & How it improves results:** While the paper argues for multimodal completeness, gait data often contains significant missingness and noise. By dropping gait and enriching the molecular features (`std` of peptides), `MidEval(1).ipynb` reduces noise and focuses the models on the most predictive biological markers. This leads to more robust models and higher accuracy for UPDRS I, II, and III compared to the original study's replication.

### Handling Gait, Outliers, and Missingness

**What changed:** `Untitled8.ipynb` uses strict statistical filters (Z-score > 3, IQR) and complex imputation techniques (KNN, IterativeImputer). `MidEval(1).ipynb` opts for computationally simpler median imputation but utilizes `RobustScaler` and tree-based models (XGBoost, Random Forest).
**Why it matters & How it improves results:** Strict outlier removal can inadvertently delete valuable disease signals, especially in progressive neurodegenerative diseases where "outliers" may just be severe cases. The experimental approach relies on models and scaling techniques that are naturally resistant to outliers. This improves the original study's methodology by preserving all patient data, leading to a more robust representation of severe disease states and lowering overall error.

### Leakage Reduction and Generalization

**What changed:** In `MidEval(1).ipynb` (Strategy 7), the author actively identifies and removes patient-level data leakage by dropping `patient_id` and closely related UPDRS columns that were inadvertently inflating the baseline model's performance. `Untitled8.ipynb` relies heavily on cross-validation but doesn't explicitly sanitize these specific leakage paths.
**Why it matters & How it improves results:** Data leakage produces falsely optimistic results. By rigorously eliminating it, the experimental notebook ensures an "Honest Comparison". While this initially makes the metrics look worse (dropping from a leaky 66.60% to 51.24%), it significantly improves upon the original study by ensuring the final model is genuinely predictive and highly likely to generalize to entirely unseen patients in a real clinical setting.

### Handling UPDRS-IV (Zero-Inflation)

**What changed:** UPDRS-IV scores are heavily zero-inflated (51% of values are zero). The original study and its replication struggle with this, often trying to use modified metrics (`msMAPE`) which mask the underlying prediction failure. `MidEval(1).ipynb` directly confronts this by implementing a two-stage architecture: first, an `XGBClassifier` predicts if the score is non-zero; if highly confident, an `XGBRegressor` predicts the actual severity.
**Why it matters & How it improves results:** Regression models universally struggle to predict exact zeros when trained on continuous noise. The two-stage approach allows the model to learn the distinct clinical threshold of "presence vs. absence" before predicting "severity". This structural change drastically reduces the error on UPDRS-IV (down to 70.15% from >150%), marking the single biggest methodological improvement over the original study's approach.
