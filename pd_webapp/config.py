import os

# Project Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
SAMPLE_DATA_DIR = os.path.join(BASE_DIR, "sample_data")
DATA_DIR = os.path.join(BASE_DIR, "data") # If needed for original dataset

# File Names
SCALER_FILE = os.path.join(ARTIFACTS_DIR, "scaler.pkl")
FEATURE_COLS_FILE = os.path.join(ARTIFACTS_DIR, "feature_columns.json")
MODEL_123_FILE = os.path.join(ARTIFACTS_DIR, "model_updrs123.pkl")
MODEL_4_CLF_FILE = os.path.join(ARTIFACTS_DIR, "model_updrs4_classifier.pkl")
MODEL_4_REG_FILE = os.path.join(ARTIFACTS_DIR, "model_updrs4_regressor.pkl")
METADATA_FILE = os.path.join(ARTIFACTS_DIR, "metadata.json")

# ML Settings
TARGET_COLS = ["updrs_1", "updrs_2", "updrs_3", "updrs_4"]
UPDRS4_CONFIDENCE_THRESHOLD = 0.6
RANDOM_STATE = 42

# Ensure directories exist
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(SAMPLE_DATA_DIR, exist_ok=True)
