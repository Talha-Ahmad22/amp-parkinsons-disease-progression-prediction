# Parkinson's Disease Progression Prediction Web App

This is a local Streamlit web application designed to predict Parkinson's Disease progression (UPDRS scores) using clinical and proteomic data. It uses the best performing "No Data Leakage" machine learning strategy from the research notebook.

## Features
- **Batch Prediction**: Upload a CSV file containing patient clinical and proteomic features to get predictions for UPDRS 1, 2, 3, and 4.
- **Model Information**: Details about the feature selection, preprocessing, and model architectures.
- **Robust Preprocessing**: Uses mutual information feature selection, robust scaling, and log-transformation to accurately predict disease progression.

## Setup Instructions for Windows

### Prerequisites
- Python 3.11+
- Windows Terminal / Command Prompt / PowerShell

### Installation

1. Navigate to the project directory:
   ```powershell
   cd "path\to\pd_webapp"
   ```

2. Create a virtual environment:
   ```powershell
   python -m venv venv
   ```

3. Activate the virtual environment:
   ```powershell
   venv\Scripts\activate
   ```

4. Install the required dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

### Running the App

1. Ensure the virtual environment is activated.
2. If you need to retrain the models and generate artifacts (scaler, models, etc.), ensure the original CSV datasets (`train_clinical_data.csv`, `train_proteins.csv`, `train_peptides.csv`) are placed in the `data/` folder, then run:
   ```powershell
   python train_model.py
   ```
3. To launch the web application:
   ```powershell
   streamlit run app.py
   ```

## Disclaimer
This tool is for research and demonstration purposes only and is not intended for medical diagnosis or clinical decision-making.
