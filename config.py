"""
=============================================================
Fine-Tuning a Small Language Model on a Regional/Custom Dataset
Configuration File
=============================================================
Lovely Professional University
Course: Python & Full Stack Development
=============================================================
"""

import os

# ── Base Paths ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# ── Model Configuration ────────────────────────────────────
# Using a small GPT-2 model (lightweight, works on CPU)
BASE_MODEL_NAME = "gpt2"  # Options: "gpt2", "distilgpt2", "sshleifer/tiny-gpt2"
FINE_TUNED_MODEL_DIR = os.path.join(MODELS_DIR, "fine_tuned_model")

# ── Training Hyperparameters ────────────────────────────────
TRAINING_CONFIG = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,
    "per_device_eval_batch_size": 2,
    "gradient_accumulation_steps": 4,
    "learning_rate": 5e-5,
    "weight_decay": 0.01,
    "warmup_steps": 100,
    "logging_steps": 10,
    "save_steps": 500,
    "eval_steps": 100,
    "max_seq_length": 256,
    "fp16": False,  # Set True if GPU supports it
}

# ── Dataset Configuration ──────────────────────────────────
DATASET_CONFIG = {
    "train_split": 0.85,
    "val_split": 0.15,
    "seed": 42,
    "supported_formats": [".txt", ".csv", ".json"],
}

# ── Text Generation Defaults ───────────────────────────────
GENERATION_CONFIG = {
    "max_new_tokens": 150,
    "temperature": 0.8,
    "top_k": 50,
    "top_p": 0.95,
    "repetition_penalty": 1.2,
    "do_sample": True,
    "num_return_sequences": 1,
}

# ── Flask App Configuration ────────────────────────────────
FLASK_CONFIG = {
    "host": "0.0.0.0",
    "port": 5001,
    "debug": True,
}
