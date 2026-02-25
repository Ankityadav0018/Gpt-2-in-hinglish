"""
=============================================================
Module 2: Data Preprocessing
=============================================================
Tokenization, noise removal, and train-validation split.
Prepares the dataset for model fine-tuning.
=============================================================
"""

import os
import json
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from config import (
    DATA_PROCESSED_DIR, BASE_MODEL_NAME,
    DATASET_CONFIG, TRAINING_CONFIG
)


def load_collected_data(filepath=None):
    """Load the collected dataset from processed directory."""
    if filepath is None:
        filepath = os.path.join(DATA_PROCESSED_DIR, "collected_data.txt")

    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Collected data not found at {filepath}. "
            "Run dataset_collection.py first."
        )

    with open(filepath, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    return lines


def remove_noise(lines):
    """Remove noisy/duplicate/too-short lines from the dataset."""
    print("  🔧 Removing noise...")
    original_count = len(lines)

    # Remove duplicates while preserving order
    seen = set()
    unique_lines = []
    for line in lines:
        if line not in seen:
            seen.add(line)
            unique_lines.append(line)

    # Remove lines that are too short or too long
    filtered = []
    for line in unique_lines:
        word_count = len(line.split())
        if 5 <= word_count <= 500:  # Reasonable length
            filtered.append(line)

    removed = original_count - len(filtered)
    print(f"     → Removed {removed} noisy/duplicate lines")
    print(f"     → Remaining: {len(filtered)} lines")
    return filtered


def create_train_val_split(lines):
    """Split dataset into training and validation sets."""
    print("  📊 Splitting into train/validation sets...")

    train_ratio = DATASET_CONFIG["train_split"]
    seed = DATASET_CONFIG["seed"]

    train_data, val_data = train_test_split(
        lines,
        test_size=1 - train_ratio,
        random_state=seed,
        shuffle=True
    )

    print(f"     → Training set:   {len(train_data)} samples ({train_ratio*100:.0f}%)")
    print(f"     → Validation set: {len(val_data)} samples ({(1-train_ratio)*100:.0f}%)")

    return train_data, val_data


def tokenize_data(lines, tokenizer, max_length=None):
    """Tokenize text data using the model's tokenizer."""
    if max_length is None:
        max_length = TRAINING_CONFIG["max_seq_length"]

    print(f"  🔤 Tokenizing {len(lines)} samples (max_length={max_length})...")

    # Combine lines with end-of-text token for causal LM
    tokenized_texts = []
    for line in lines:
        encoded = tokenizer(
            line,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt"
        )
        tokenized_texts.append({
            "input_ids": encoded["input_ids"].squeeze().tolist(),
            "attention_mask": encoded["attention_mask"].squeeze().tolist(),
        })

    # Token statistics
    all_lengths = [sum(t["attention_mask"]) for t in tokenized_texts]
    avg_len = sum(all_lengths) / len(all_lengths) if all_lengths else 0
    max_len = max(all_lengths) if all_lengths else 0
    min_len = min(all_lengths) if all_lengths else 0

    print(f"     → Token lengths — min: {min_len}, avg: {avg_len:.1f}, max: {max_len}")

    return tokenized_texts


def save_processed_data(train_data, val_data, train_tokenized, val_tokenized):
    """Save processed and tokenized data to disk."""
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)

    # Save text splits
    train_path = os.path.join(DATA_PROCESSED_DIR, "train.txt")
    val_path = os.path.join(DATA_PROCESSED_DIR, "val.txt")

    with open(train_path, "w", encoding="utf-8") as f:
        for line in train_data:
            f.write(line + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for line in val_data:
            f.write(line + "\n")

    # Save tokenized data
    train_tok_path = os.path.join(DATA_PROCESSED_DIR, "train_tokenized.json")
    val_tok_path = os.path.join(DATA_PROCESSED_DIR, "val_tokenized.json")

    with open(train_tok_path, "w", encoding="utf-8") as f:
        json.dump(train_tokenized, f)

    with open(val_tok_path, "w", encoding="utf-8") as f:
        json.dump(val_tokenized, f)

    print(f"\n  💾 Saved processed data:")
    print(f"     → {train_path}")
    print(f"     → {val_path}")
    print(f"     → {train_tok_path}")
    print(f"     → {val_tok_path}")


def preprocess_pipeline():
    """
    Complete preprocessing pipeline:
    1. Load collected data
    2. Remove noise
    3. Train-validation split
    4. Tokenize
    5. Save processed data
    """
    print("\n" + "=" * 60)
    print("⚙️  MODULE 2: Data Preprocessing")
    print("=" * 60)

    # Step 1: Load data
    print("\n  Step 1: Loading collected data...")
    lines = load_collected_data()
    print(f"     → Loaded {len(lines)} lines")

    # Step 2: Remove noise
    print("\n  Step 2: Noise removal...")
    lines = remove_noise(lines)

    # Step 3: Train-Val split
    print("\n  Step 3: Train-Validation split...")
    train_data, val_data = create_train_val_split(lines)

    # Step 4: Tokenize
    print("\n  Step 4: Tokenization...")
    print(f"     Loading tokenizer: {BASE_MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

    # Set padding token if not present (GPT-2 doesn't have one by default)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_tokenized = tokenize_data(train_data, tokenizer)
    val_tokenized = tokenize_data(val_data, tokenizer)

    # Step 5: Save
    print("\n  Step 5: Saving processed data...")
    save_processed_data(train_data, val_data, train_tokenized, val_tokenized)

    print("\n  ✅ Preprocessing complete!")
    print("=" * 60)

    return train_data, val_data, train_tokenized, val_tokenized, tokenizer


if __name__ == "__main__":
    train_data, val_data, train_tok, val_tok, tokenizer = preprocess_pipeline()
    print(f"\n📋 Summary:")
    print(f"   Training samples:   {len(train_data)}")
    print(f"   Validation samples: {len(val_data)}")
    print(f"   Vocabulary size:    {tokenizer.vocab_size}")
