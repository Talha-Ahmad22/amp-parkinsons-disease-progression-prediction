import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.express as px
import plotly.graph_objects as go

from predict import ParkinsonPredictor

# Page config
st.set_page_config(
    page_title="Parkinson's Disease Progression Predictor",
    page_icon="🧠",
    layout="wide"
)

# Initialize predictor
@st.cache_resource
def load_predictor():
    predictor = ParkinsonPredictor()
    # It won't be loaded until first predict call if artifacts aren't present
    return predictor

predictor = load_predictor()

def main():
    st.title("🧠 Parkinson's Disease Progression Predictor")
    st.markdown("""
    This application predicts Parkinson's Disease progression (UPDRS scores) using clinical and proteomic data.
    """)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home", "Batch Prediction (CSV)", "Model Information"])
    
    if page == "Home":
        show_home()
    elif page == "Batch Prediction (CSV)":
        show_batch_prediction()
    elif page == "Model Information":
        show_model_info()

def show_home():
    st.header("Welcome to the PD Progression Predictor")
    st.write("""
    This tool is designed to predict the Unified Parkinson's Disease Rating Scale (UPDRS) scores 
    for parts I, II, III, and IV based on proteomic and clinical markers.
    
    ### How to use:
    1. Navigate to the **Batch Prediction (CSV)** tab in the sidebar.
    2. Upload a CSV file containing patient features (flattened format: `NPX_UniProt`, `PeptideAbundance_mean_UniProt`, etc.).
    3. View and download the predicted UPDRS scores.
    
    ### Disclaimer
    > ⚠️ **Not for Medical Use:** This application is for research and demonstration purposes only. 
    > It is not intended to diagnose, treat, cure, or prevent any disease.
    """)

def show_batch_prediction():
    st.header("Batch Prediction via CSV")
    st.write("Upload a CSV file containing the necessary features to get predictions.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        if 'last_file' not in st.session_state or st.session_state['last_file'] != uploaded_file.name:
            st.session_state['last_file'] = uploaded_file.name
            if 'predictions' in st.session_state:
                del st.session_state['predictions']
                
        try:
            df = pd.read_csv(uploaded_file)
            st.success("File uploaded successfully!")
            
            with st.expander("Preview Uploaded Data"):
                st.dataframe(df.head())
                
            st.markdown("---")
            
            # Robust Data Parsing Summary
            if not predictor.is_loaded:
                predictor.load_artifacts()
                
            if predictor.is_loaded:
                required_cols = predictor.feature_columns
                found_cols = [c for c in required_cols if c in df.columns]
                extra_cols = [c for c in df.columns if c not in required_cols and c not in ['visit_id', 'patient_id']]
                missing_cols = [c for c in required_cols if c not in df.columns]
                
                st.write("**Robust Data Ingestion**")
                if extra_cols:
                    st.info(f"✅ Found {len(found_cols)} required features. 🗑️ Automatically ignored {len(extra_cols)} extra features.")
                elif missing_cols:
                    st.warning(f"⚠️ Found {len(found_cols)} required features. Missing {len(missing_cols)} features (these will be imputed).")
                else:
                    st.success(f"✅ Found all {len(required_cols)} required features exactly.")
                    
                with st.expander("View Feature Details"):
                    st.write(f"**Required Features matched:** {len(found_cols)}")
                    if extra_cols:
                        st.write(f"**Extra Features ignored:** {len(extra_cols)} (e.g., {', '.join(extra_cols[:5])}{'...' if len(extra_cols) > 5 else ''})")
                    if missing_cols:
                        st.write(f"**Missing Features to impute:** {len(missing_cols)} (e.g., {', '.join(missing_cols[:5])}{'...' if len(missing_cols) > 5 else ''})")

            st.markdown("---")
                
            if st.button("Predict UPDRS Scores", type="primary"):
                with st.spinner("Generating predictions..."):
                    if not predictor.is_loaded:
                        success = predictor.load_artifacts()
                        if not success:
                            st.error("Failed to load model artifacts. Have you run `train_model.py` yet?")
                            return
                            
                    predictions = predictor.predict_patient(df)
                    st.session_state['predictions'] = predictions
                    st.success("Predictions generated successfully!")
                    
            if 'predictions' in st.session_state:
                predictions = st.session_state['predictions']
                
                # Combine original data with predictions
                results_df = pd.concat([df, predictions], axis=1)
                
                st.subheader("Prediction Results")
                
                # Add identifier column for better display
                display_df = predictions.copy()
                if 'visit_id' in df.columns:
                    display_df.insert(0, 'visit_id', df['visit_id'])
                elif 'patient_id' in df.columns:
                    display_df.insert(0, 'patient_id', df['patient_id'])
                    
                st.dataframe(display_df)
                
                # Severity interpretation snippet
                st.info("""
                **Interpretation Guide:**
                - **UPDRS 1**: Non-motor experiences of daily living
                - **UPDRS 2**: Motor experiences of daily living
                - **UPDRS 3**: Motor examination
                - **UPDRS 4**: Motor complications
                *(Higher scores indicate higher severity)*
                """)
                
                # Download button
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="Download Full Results as CSV",
                    data=csv,
                    file_name="pd_predictions_results.csv",
                    mime="text/csv",
                )
                
                # Render Patient Dashboard
                render_patient_dashboard(df, predictions)
                
        except Exception as e:
            st.error(f"Error processing file: {e}")

def generate_clinical_summary(patient_data, shap_res, feature_names):
    if len(patient_data) < 2:
        return "Not enough longitudinal data (need at least 2 visits) to calculate progression speed or estimate future dependency."
        
    months = patient_data['month'].values
    updrs2_vals = patient_data['updrs_2'].values
    updrs3_vals = patient_data['updrs_3'].values
    
    # 1. Progression Speed (UPDRS 3 per year)
    z3 = np.polyfit(months, updrs3_vals, 1)
    slope3_per_month = z3[0]
    yearly_change3 = slope3_per_month * 12
    
    if yearly_change3 <= 2.0:
        speed_category = "Slow"
        speed_desc = "Symptoms are stable or progressing slowly."
    elif yearly_change3 <= 5.0:
        speed_category = "Moderate"
        speed_desc = "Symptoms are worsening at an expected clinical pace."
    else:
        speed_category = "Fast"
        speed_desc = "Symptoms are worsening quickly and should be discussed with a specialist."
        
    # 2. Dependency Estimation (UPDRS 2 >= 30 is Severe/Dependent)
    z2 = np.polyfit(months, updrs2_vals, 1)
    slope2 = z2[0]
    intercept2 = z2[1]
    
    current_updrs2 = updrs2_vals[-1]
    current_month = months[-1]
    
    dependency_text = ""
    if current_updrs2 >= 30:
        dependency_text = f"Current UPDRS Part II score is {current_updrs2:.1f} (Severe range). The patient has likely entered a stage of significant dependency requiring regular assistance."
    elif current_updrs2 >= 13:
        dependency_text = f"Current UPDRS Part II score is {current_updrs2:.1f} (Moderate range). Activities may be slower, and some tasks require help."
    else:
        dependency_text = f"Current UPDRS Part II score is {current_updrs2:.1f} (Mild range). The patient is mostly independent."

    if current_updrs2 < 30:
        if slope2 > 0:
            dependency_month = (30 - intercept2) / slope2
            months_until = dependency_month - current_month
            if months_until > 0:
                 years_until = months_until / 12
                 dependency_text += f" Based on the current trajectory, significant dependency (score 30+) may occur in approximately **{years_until:.1f} years**."
        else:
            dependency_text += " Scores are stable or improving; significant dependency is not projected in the near future."
            
    # 3. Top Molecular Drivers
    overall_importance = np.zeros(len(feature_names))
    count = 0
    for target, vals in shap_res.items():
        overall_importance += np.abs(vals[0])
        count += 1
    
    if count > 0:
        overall_importance /= count
        
    top_indices = np.argsort(overall_importance)[::-1][:3]
    top_proteins = [feature_names[i] for i in top_indices]
    drivers_text = f"The primary molecular markers driving these overall predictions are **{', '.join(top_proteins)}**."
    
    summary = f"""
- **Disease Progression (Motor Exam)**: **{speed_category}** ({yearly_change3:+.1f} points/year). {speed_desc}
- **Independence & Daily Living**: {dependency_text}
- **Molecular Drivers**: {drivers_text}
    """
    return summary

def render_patient_dashboard(df, predictions):
    st.markdown("---")
    st.header("📊 Patient Dashboard & Explainable AI")
    
    if 'visit_id' not in df.columns:
        st.warning("No 'visit_id' column found to identify patients. Cannot render dashboard.")
        return
        
    try:
        results_df = pd.concat([df, predictions], axis=1)
        # Assuming format patient_XYZ_month_M
        results_df['patient_id'] = results_df['visit_id'].apply(lambda x: x.split('_month_')[0] if '_month_' in x else x)
        results_df['month'] = results_df['visit_id'].apply(lambda x: int(x.split('_month_')[1]) if '_month_' in x else 0)
        
        patients = results_df['patient_id'].unique()
        selected_patient = st.selectbox("Select Patient to Analyze", patients)
        
        patient_data = results_df[results_df['patient_id'] == selected_patient].sort_values('month')
        
        if len(patient_data) == 0:
            st.warning("No data for selected patient.")
            return
            
        latest_data = patient_data.iloc[-1]
        
        st.subheader(f"📝 Automated Clinical Summary Report")
        with st.spinner("Analyzing progression and identifying molecular drivers..."):
             shap_res, _ = predictor.get_feature_importances(df[df['visit_id'] == latest_data['visit_id']])
             summary_text = generate_clinical_summary(patient_data, shap_res, predictor.feature_columns)
             st.info(summary_text)
             
        st.subheader(f"Trajectory for Patient {selected_patient}")
        
        # 1. Longitudinal Plotly graph
        fig_traj = go.Figure()
        months = patient_data['month'].values
        future_months = np.array([months[-1] + 6, months[-1] + 12, months[-1] + 24]) if len(months) > 0 else np.array([])
        
        for i, updrs_col in enumerate(['updrs_1', 'updrs_2', 'updrs_3', 'updrs_4']):
            y_vals = patient_data[updrs_col].values
            color = px.colors.qualitative.Plotly[i % len(px.colors.qualitative.Plotly)]
            fig_traj.add_trace(go.Scatter(x=months, y=y_vals, mode='lines+markers', name=updrs_col, line=dict(width=3, color=color), marker=dict(size=8)))
            
            # Future extrapolation if we have at least 2 points
            if len(months) > 1:
                z = np.polyfit(months, y_vals, 1)
                p = np.poly1d(z)
                
                # Connect seamlessly from the last actual month
                extrapolated_months = np.insert(future_months, 0, months[-1])
                future_y = p(extrapolated_months)
                future_y[0] = y_vals[-1] # force the start of the dashed line to connect perfectly to the last actual point
                future_y = np.clip(future_y, 0, None) # UPDRS can't be negative
                
                fig_traj.add_trace(go.Scatter(x=extrapolated_months, y=future_y, mode='lines', line=dict(dash='dash', width=2, color=color), showlegend=False))
                
        fig_traj.update_layout(title="Predicted UPDRS Progression (Dashed = Future Extrapolation)", xaxis_title="Visit Month", yaxis_title="Score", template="plotly_white")
        st.plotly_chart(fig_traj, use_container_width=True)
        
        st.markdown("---")
        
        # 2. Radar Chart for latest visit
        st.subheader("Current Symptom Profile (Latest Visit)")
        latest_data = patient_data.iloc[-1]
        
        # Max theoretical scores: UPDRS1=40, UPDRS2=50, UPDRS3=100, UPDRS4=20
        fig_radar = go.Figure(data=go.Scatterpolar(
          r=[latest_data['updrs_1']/40*100, latest_data['updrs_2']/50*100, latest_data['updrs_3']/100*100, latest_data['updrs_4']/20*100],
          theta=['UPDRS 1 (Max 40)', 'UPDRS 2 (Max 50)', 'UPDRS 3 (Max 100)', 'UPDRS 4 (Max 20)'],
          fill='toself',
          marker_color='indigo'
        ))
        fig_radar.update_layout(
          polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
          showlegend=False, title=f"Relative Severity (%) at Month {latest_data['month']}", template="plotly_white"
        )
        
        col1, col2 = st.columns([1, 2])
        with col1:
            st.plotly_chart(fig_radar, use_container_width=True)
            
        with col2:
            st.markdown("### Explainable AI (SHAP)")
            st.write(f"Analyzing factors driving Month {latest_data['month']} predictions:")
            shap_target = st.selectbox("Select score to explain", ['updrs_1', 'updrs_2', 'updrs_3', 'updrs_4'], key='shap_sel')
            
            if st.button("Generate SHAP Explanation", key='shap_btn'):
                with st.spinner("Calculating Explainability values..."):
                    shap_res, X_proc = predictor.get_feature_importances(df[df['visit_id'] == latest_data['visit_id']])
                    
                    if shap_target in shap_res:
                        vals = shap_res[shap_target][0]
                        feature_names = predictor.feature_columns
                        
                        df_shap = pd.DataFrame({'Feature': feature_names, 'SHAP Value': vals})
                        df_shap['Abs Value'] = df_shap['SHAP Value'].abs()
                        df_shap = df_shap.sort_values('Abs Value', ascending=False).head(10)
                        df_shap = df_shap.sort_values('SHAP Value') # sort for bar chart
                        
                        fig_shap = px.bar(df_shap, x='SHAP Value', y='Feature', orientation='h', 
                                         color='SHAP Value', color_continuous_scale='RdBu_r',
                                         title=f"Top 10 driving factors for {shap_target}")
                        fig_shap.update_layout(template="plotly_white")
                        st.plotly_chart(fig_shap, use_container_width=True)
                        
                        # Text interpretation
                        top_pos = df_shap[df_shap['SHAP Value'] > 0]
                        if len(top_pos) > 0:
                            st.info(f"💡 **{top_pos.iloc[-1]['Feature']}** is the largest single factor driving this score **higher**.")
                        top_neg = df_shap[df_shap['SHAP Value'] < 0]
                        if len(top_neg) > 0:
                            st.success(f"💡 **{top_neg.iloc[0]['Feature']}** is the largest factor pushing this score **lower** (protective).")
                            
    except Exception as e:
        st.error(f"Error rendering dashboard: {e}")

def show_model_info():
    st.header("Model Information")
    st.write("""
    ### Methodology (Strategy 7: No Data Leakage)
    This application utilizes an advanced, realistic machine learning strategy to predict UPDRS scores without data leakage.
    
    #### Preprocessing
    - **Normalization:** Log-transformation of NPX and peptide abundance values.
    - **Feature Selection:** Mutual Information feature selection to identify the most relevant molecular features (top 129).
    - **Scaling:** `RobustScaler` is used to handle potential outliers.
    - **Leakage Prevention:** Removed patient IDs and any columns containing target-related information.
    
    #### Architecture
    - **UPDRS 1-3:** Modeled using a `MultiOutputRegressor` wrapping an `XGBRegressor` to capture correlations between the scores.
    - **UPDRS 4:** Handled via a two-stage approach due to significant zero-inflation (many patients have a score of 0):
        1. `XGBClassifier` predicts whether the score is greater than 0.
        2. `XGBRegressor` predicts the specific score for patients with a high confidence (>0.6) of having a non-zero score.
    """)
    
    # Load and display metrics if available
    metadata_path = os.path.join(os.path.dirname(__file__), "artifacts", "metadata.json")
    if os.path.exists(metadata_path):
        import json
        with open(metadata_path, "r") as f:
            metrics = json.load(f)
            
        st.subheader("Evaluation Metrics (SMAPE)")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("UPDRS 1", f"{metrics.get('updrs_1', 0):.2f}%")
        col2.metric("UPDRS 2", f"{metrics.get('updrs_2', 0):.2f}%")
        col3.metric("UPDRS 3", f"{metrics.get('updrs_3', 0):.2f}%")
        col4.metric("UPDRS 4", f"{metrics.get('updrs_4', 0):.2f}%")
        
        st.metric("Average SMAPE", f"{metrics.get('average_smape', 0):.2f}%")

if __name__ == "__main__":
    main()
