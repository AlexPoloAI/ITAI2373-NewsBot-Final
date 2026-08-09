# Configuration settings
# config/settings.py
import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_PATH = os.path.join(DATA_DIR, 'raw', 'newsbot_dataset.csv')
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, 'processed', 'newsbot_processed.csv')

# Models directory
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# NLP Model parameters
SPACY_MODEL = "en_core_web_sm"
MAX_FEATURES = 5000
N_TOPICS = 5  # For LDA Topic Modeling
RANDOM_STATE = 42

print("Configuration settings loaded successfully.")