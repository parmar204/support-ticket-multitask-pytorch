from pathlib import Path

# Base Projects Path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

PROCESSED_SPLITS_DIR = DATA_PROCESSED_DIR
LABEL_MAPPINGS_PATH = MODELS_DIR / "label_mappings.json"
BEST_MODEL_PATH = MODELS_DIR / "best_multitask_distilbert.pt"

# Public Hugging Face Customer Support Ticket Dataset
HF_DATASET_NAME = "Tobi-Bueck/customer-support-tickets"
TARGET_LANGUAGE = "en"
MIN_SAMPLES_PER_QUEUE = 250  # Filters out ultra-rare queues for clean multi-class evaluation

# Backbone & Tokenization
BACKBONE_MODEL_NAME = "distilbert-base-uncased"
MAX_SEQ_LENGTH = 192

# Training Hyperparameters (Tuned for Google Colab T4 GPU)
RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 4
LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
DROPOUT_RATE = 0.25
URGENCY_LOSS_WEIGHT = 1.0  # Weight balancing Task 2 (Urgency) vs Task 1 (Department)