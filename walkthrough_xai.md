# Implementation Walkthrough: Patient Dashboard & XAI

I have successfully implemented the requested features to provide a more robust, individualized, and understandable analysis of the predictions.

## 1. Explainable AI (SHAP)
- **Library Integration**: Installed the industry-standard `shap` library and added it to `requirements.txt`.
- **Backend Functionality**: Added `get_feature_importances()` to `predict.py`. This uses `shap.TreeExplainer` on the underlying XGBoost models to compute exactly how much each protein/peptide pushed the patient's score away from the average baseline.
- **Visualizations**: Rendered a highly readable Plotly bar chart in the Patient Dashboard that ranks the Top 10 driving factors (positive and negative) for a selected UPDRS score.
- **Dynamic Text Interpretation**: Included smart text snippets underneath the chart (e.g., "💡 **NPX_P02656** is the largest single factor driving this score higher").

## 2. Longitudinal Trajectory & Future Extrapolation
- **Patient Parser**: The app now parses `visit_id` strings (e.g. `patient_999_month_6`) into discrete `patient_id` and `visit_month` columns automatically.
- **Progression Plot**: Used Plotly to draw a line chart plotting UPDRS scores against the visit months.
- **Future Extrapolation**: Implemented `numpy.polyfit` (linear regression) to mathematically calculate the progression trendline based on available visits. This draws a **dashed trendline** extending 6, 12, and 24 months into the future!

## 3. Current Symptom Profile (Radar Chart)
- **Relative Severity Dashboard**: To give a quick sense of the patient's state, I added a Plotly **Radar Chart** (Spider chart). 
- It normalizes the patient's latest predicted scores against the theoretical maximums for each category (e.g., UPDRS 3 Max is 100, UPDRS 4 Max is 20) to show a unified "Symptom Area" at a glance.

## How to Test
1. Upload the `sample_patient_with_extra_features.csv` as usual and click **Predict UPDRS Scores**.
2. Scroll down below the results table to find the new **📊 Patient Dashboard & Explainable AI** section.
3. Select a patient from the dropdown.
4. Interact with the **Trajectory Graph** (hover over points, see the dashed future lines).
5. Look at the **Current Symptom Profile** Radar Chart.
6. Under Explainable AI, select a score (e.g., `updrs_3`) and click **Generate SHAP Explanation** to see the protein drivers for that patient!

> [!NOTE]
> The SHAP explanation may take a few seconds to compute the first time you click it, as it parses through all 129 features against the ensemble trees.
