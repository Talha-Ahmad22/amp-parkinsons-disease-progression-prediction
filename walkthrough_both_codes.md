# Walkthrough of Both Notebooks

## `Untitled8.ipynb` (Paper-Faithful Replication)

### Data Loading and Integration
The notebook starts by loading `train_proteins`, `train_peptides`, `train_clinical_data`, and `supplemental_clinical_data` (gait) from `/content/sample_data/`. It aggregates protein and peptide measurements by calculating the mean for each patient-visit. These are pivoted into a wide format (each protein/peptide becomes a column) and merged with the clinical data. A critical step is the aggregation of the supplemental gait data to ensure one row per visit before merging, preventing row multiplication.

### Preprocessing and Outlier Handling
The notebook strictly follows paper guidelines for preprocessing:
- **Proteins/Peptides**: Keeps features with at least 30% non-null values. Applies log1p transformation, removes outliers using 1.5 * IQR, and imputes remaining missing values using `KNNImputer(n_neighbors=5)`.
- **Gait Data**: Identifies numeric gait features, filters outliers using a strict Z-score (>3) and IQR rule, and imputes missing values using Last Observation Carried Forward (LOCF) grouped by patient, followed by `IterativeImputer`.

### Feature Selection
Mutual Information (MI) regression is used to select the top 36 proteins and top 93 peptides based on their correlation with the average UPDRS score. The clinical treatment state (`upd23b_clinical_state_on_medication`) is one-hot encoded. This results in exactly 132 features, exactly as specified in the paper. Notably, `visit_month` and gait columns are deliberately excluded from the final feature list to respect the paper's strict 132-feature limit.

### Modeling and Cross-Validation
A dictionary of models is defined (Linear Regression, Ridge, RF, Gradient Boosting, Decision Tree, KNN). The notebook uses `GridSearchCV` to specifically tune an XGBoost model using a custom negative sMAPE scorer.
Training is conducted using a 5-Fold Stratified K-Fold cross-validation strategy. Since UPDRS scores are continuous, the notebook bins the targets into quantiles to enable stratification.

### Metrics and Ensembling
The notebook implements custom metrics: standard `smape`, a modified `msmape` specifically for the zero-inflated UPDRS-IV, `mse`, and `apr` (Accurate Prediction Range with a 10% threshold).
For ensembling, it generates three variations of the paper's ensemble logic:
1. **Inverse-error weighted**: Weights model predictions inversely to their cross-validation error.
2. **Model_Optim_Median**: Uses `scipy.optimize.minimize` (Nelder-Mead) to find custom weights that minimize a combined loss function of $\alpha \cdot MSE + \beta \cdot sMAPE$.
3. **Naive median ensemble**: Simply takes the median of base model predictions.

### Output
The notebook attempts to run TensorFlow Decision Forests (TFDF) if available, then prints a highly formatted, paper-style table comparing all models across all targets and metrics. 

---

## `MidEval(1).ipynb` (Improved Experimental Model)

### Initial Exploration and Feature Engineering
The notebook begins by loading the datasets and performing basic exploratory data analysis. Instead of just taking the mean of peptides, it extracts both the `mean` and `std` of `PeptideAbundance` to capture variance. These are merged with proteins and clinical data. Log1p transformation is applied to normalize the heavy right-skew of the biological features.

### Flattening and Initial Feature Selection
The dataset is pivoted, creating a massive feature space (597 features). Missing values are imputed via a fast median `SimpleImputer`. It then performs Mutual Information selection, extracting the top 130 features. Early models (XGBoost) establish a baseline Average SMAPE of ~66.60%.

### Iterative Strategies (The "Sprint" to <50% SMAPE)
The notebook operates as a series of experiments ("Strategies"), progressively adding complexity to beat a 50% sMAPE benchmark:
- **Strategy 1 (Multi-Output + Advanced Ensemble)**: Introduces `RobustScaler` (better for outliers) and implements `MultiOutputRegressor` using XGBoost, LightGBM, and Ridge. It uses a `StackingRegressor` to combine these, bringing the average SMAPE down to 63.03%.
- **Addressing UPDRS-IV**: The notebook identifies that UPDRS-IV consists of 51% zeros, making SMAPE calculations highly unstable. It implements a log1p target transformation for this specific target.

### Strategy 7: The "Realistic Approach" (Leakage Prevention)
A critical turning point in the notebook. The author realizes that previous baseline models suffered from data leakage. 
- The notebook explicitly removes `patient_id` and any columns containing 'updrs' from the feature set.
- To tackle the UPDRS-IV zero-inflation, it implements a **Two-Stage Model**:
  1. An `XGBClassifier` predicts whether UPDRS-IV is zero or non-zero.
  2. If the classifier is highly confident (prob > 0.6) that the score is non-zero, an `XGBRegressor` predicts the continuous value.
- This realistic, non-leaky approach yields an impressive Average SMAPE of **51.24%**.

### Strategy 8: Aggressive Optimization
The final meaningful cell attempts to squeeze out the last bit of performance. 
- Uses `SelectKBest` with `f_regression` to select exactly 130 features.
- Builds an "Ultimate Ensemble" for UPDRS 1-3 using inverse SMAPE weighting across XGBoost, LightGBM, and Random Forest.
- Implements strict post-processing (clipping predictions to realistic clinical ranges: UPDRS-1 to 40, UPDRS-2 to 50, etc.).
- Despite the aggression, Strategy 8 yields a 55.09% SMAPE, proving that Strategy 7 was the strongest, most stable generalization.

### Final Conclusion
The notebook concludes by identifying Strategy 7 (51.24% sMAPE) as the most valid and strongest experimental result, dropping the baseline error significantly through smart two-stage classification/regression and strict leakage prevention, without relying on gait data.
