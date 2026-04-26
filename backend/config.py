"""Centralised configuration: paths, dataset descriptors, hyperparameters."""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "saved_model")

# Binary artifacts (loaded by FastAPI/Streamlit)
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")

# Human-readable training artifacts
TRAINING_LOG_PATH = os.path.join(MODEL_DIR, "training_log.txt")
LOSS_HISTORY_PATH = os.path.join(MODEL_DIR, "loss_history.csv")
LOSS_CURVE_PATH = os.path.join(MODEL_DIR, "loss_curve.png")

# Knowledge Base export
KB_PATH = os.path.join(DATA_DIR, "knowledge_base.csv")

# Datasets
KAGGLE_DATASET_1 = {
    "slug": "purusinghvi/email-spam-classification-dataset",
    "filename": "combined_data.csv",
    "text_col": "text",
    "label_col": "label",
}

KAGGLE_DATASET_2 = {
    "slug": "ganiyuolalekan/spam-assassin-email-classification-dataset",
    "filename": "spam_assassin.csv",
    "text_col": "text",
    "label_col": "target",
}

# TF-IDF
MAX_FEATURES = 15000
NGRAM_RANGE = (1, 2)

# Train/test split
TEST_SIZE = 0.2
RANDOM_STATE = 42

# LogisticRegression hyperparameters
C_VALUE = 1.0
MAX_ITER = 1000
SOLVER = "lbfgs"
N_ITER_LOG = 20  # number of warm-start fits to record loss history

# Label mapping
LABEL_MAP = {0: "Ham (Not Spam)", 1: "Spam"}
