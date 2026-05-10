# Goal Description

The goal is to enhance the Streamlit application with deeper analytical and interpretive features for patient predictions. Specifically, we will add interactive longitudinal graphs showing predicted UPDRS scores over time (with a trendline extending into the future), implement Explainable AI (XAI) to interpret the model's predictions, and add helpful dashboard visualizations (gauges, radar charts) to give a comprehensive view of a patient's state.

## User Review Required

> [!IMPORTANT]
> - **Dependency Addition**: I will need to add the `shap` library to `requirements.txt` and install it in your environment to provide robust Explainable AI capabilities.
> - **Future Extrapolation Logic**: To "extend into the future," I propose fitting a simple linear trendline (Linear Regression) to the patient's predicted scores over their available visit months, and extending this dashed line 12-24 months ahead. Do you agree with this linear extrapolation method, or would you prefer a different mathematical approach?
> - **Patient-Centric View**: Since these visualizations are specific to an individual, I will add a "Patient Dashboard" section where you can select a specific patient (e.g., `patient_999`) from the uploaded batch to view their specific graphs and XAI explanations.

## Open Questions

- **SHAP Visualizations**: SHAP provides a lot of detail. I plan to show the top 5-10 proteins/peptides driving the score for *each* UPDRS category for the selected patient. Is that level of detail appropriate?

## Proposed Changes

### pd_webapp

#### [MODIFY] [requirements.txt](file:///d:/FYP/final%20code/pd_webapp/requirements.txt)
- Add `shap>=0.40.0` for Explainable AI capabilities.

#### [MODIFY] [app.py](file:///d:/FYP/final%20code/pd_webapp/app.py)
- **UI Structure**: Add a new "Patient Dashboard" expander or tab that activates after predictions are generated.
- **Patient Selector**: Add a dropdown to select a specific `patient_id` (parsed from `visit_id`).
- **Longitudinal Graph**: Use Plotly (`plotly.express.line` or `plotly.graph_objects`) to plot UPDRS 1, 2, 3, 4 over `visit_month`. Add `numpy.polyfit` logic to draw dashed extrapolation lines into future months.
- **Explainable AI (XAI)**: Add a function to instantiate `shap.TreeExplainer` on the underlying XGBoost models inside the `ParkinsonPredictor`. Calculate SHAP values for the selected patient's features and render a Plotly bar chart showing the highest positive/negative contributors.
- **Radar & Gauge Charts**: Implement Plotly radar/gauge charts for an immediate visual summary of the patient's severity across the 4 scores.

#### [MODIFY] [predict.py](file:///d:/FYP/final%20code/pd_webapp/predict.py)
- Add a helper method `get_feature_importances(patient_features)` that acts as an interface to compute and return SHAP values for the given patient's preprocessed feature vector.

## Verification Plan

### Automated Tests
- Upload the `sample_patient_with_extra_features.csv`.
- Verify the standard batch prediction table still works seamlessly.

### Manual Verification
- Select `patient_999` in the Patient Dashboard.
- Verify the Plotly line chart correctly graphs Month 0, 6, 12, and projects a trend line out to Month 24/36.
- Verify the SHAP feature importance chart correctly lists specific proteins (e.g., `NPX_P02656`) with positive/negative impacts on the UPDRS scores.
- Ensure the UI feels premium, dynamic, and responsive.
