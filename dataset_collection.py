"""
=============================================================
Module 1: Dataset Collection
=============================================================
Collect regional or domain-specific text data.
Supports .txt, .csv, .json formats.
Includes data cleaning and normalization.
=============================================================
"""

import os
import re
import json
import pandas as pd
from config import DATA_RAW_DIR, DATA_PROCESSED_DIR, DATASET_CONFIG


def load_txt_file(filepath):
    """Load text data from a .txt file."""
    print(f"  📄 Loading TXT: {os.path.basename(filepath)}")
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()
    lines = [line.strip() for line in lines if line.strip()]
    print(f"     → Loaded {len(lines)} lines")
    return lines


def load_csv_file(filepath, text_column=None):
    """Load text data from a .csv file."""
    print(f"  📄 Loading CSV: {os.path.basename(filepath)}")
    df = pd.read_csv(filepath, encoding="utf-8")
    if text_column and text_column in df.columns:
        lines = df[text_column].dropna().astype(str).tolist()
    else:
        # Use the first column if no text column specified
        lines = df.iloc[:, 0].dropna().astype(str).tolist()
    print(f"     → Loaded {len(lines)} entries")
    return lines


def load_json_file(filepath, text_key=None):
    """Load text data from a .json file."""
    print(f"  📄 Loading JSON: {os.path.basename(filepath)}")
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    lines = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and text_key and text_key in item:
                lines.append(str(item[text_key]))
            elif isinstance(item, str):
                lines.append(item)
    elif isinstance(data, dict) and text_key and text_key in data:
        entries = data[text_key]
        if isinstance(entries, list):
            lines = [str(e) for e in entries]
    print(f"     → Loaded {len(lines)} entries")
    return lines


def clean_text(text):
    """Clean and normalize a single text string."""
    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Remove special characters but keep Hindi/Devanagari, punctuation
    text = re.sub(r"[^\w\s\u0900-\u097F.,!?;:'\"-]", "", text)
    # Remove multiple punctuation
    text = re.sub(r"([.,!?;:])\1+", r"\1", text)
    return text


def normalize_text(text):
    """Normalize text for consistency."""
    # Lowercase English portions (keep Devanagari as-is)
    words = text.split()
    normalized = []
    for word in words:
        # Only lowercase if it's purely ASCII
        if word.isascii():
            normalized.append(word.lower())
        else:
            normalized.append(word)
    return " ".join(normalized)


def collect_dataset(raw_dir=None, text_column=None, text_key=None, do_clean=True):
    """
    Collect all data from the raw directory.
    Supports .txt, .csv, .json files.

    Args:
        raw_dir: Path to raw data directory
        text_column: Column name for CSV files
        text_key: Key name for JSON files
        do_clean: Whether to clean and normalize text

    Returns:
        list: Collected and cleaned text lines
    """
    if raw_dir is None:
        raw_dir = DATA_RAW_DIR

    print("\n" + "=" * 60)
    print("📂 MODULE 1: Dataset Collection")
    print("=" * 60)

    supported = DATASET_CONFIG["supported_formats"]
    all_lines = []

    if not os.path.exists(raw_dir):
        os.makedirs(raw_dir, exist_ok=True)
        print(f"⚠️  Raw data directory created: {raw_dir}")
        print("   Please add your dataset files (.txt, .csv, .json)")
        return all_lines

    files = [f for f in os.listdir(raw_dir)
             if os.path.splitext(f)[1].lower() in supported]

    if not files:
        print(f"⚠️  No supported files found in {raw_dir}")
        print(f"   Supported formats: {supported}")
        return all_lines

    print(f"  Found {len(files)} file(s) to process\n")

    for filename in sorted(files):
        filepath = os.path.join(raw_dir, filename)
        ext = os.path.splitext(filename)[1].lower()

        try:
            if ext == ".txt":
                lines = load_txt_file(filepath)
            elif ext == ".csv":
                lines = load_csv_file(filepath, text_column)
            elif ext == ".json":
                lines = load_json_file(filepath, text_key)
            else:
                continue

            all_lines.extend(lines)
        except Exception as e:
            print(f"  ❌ Error loading {filename}: {e}")

    if do_clean:
        print(f"\n  🧹 Cleaning and normalizing {len(all_lines)} lines...")
        cleaned = []
        for line in all_lines:
            line = clean_text(line)
            line = normalize_text(line)
            if len(line) > 10:  # Skip very short lines
                cleaned.append(line)
        all_lines = cleaned
        print(f"     → {len(all_lines)} lines after cleaning")

    # Save collected data
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    output_path = os.path.join(DATA_PROCESSED_DIR, "collected_data.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        for line in all_lines:
            f.write(line + "\n")
    print(f"\n  ✅ Collected data saved → {output_path}")
    print(f"  📊 Total lines: {len(all_lines)}")
    print("=" * 60)

    return all_lines


if __name__ == "__main__":
    data = collect_dataset()
    if data:
        print(f"\nSample entries:")
        for i, line in enumerate(data[:5]):
            print(f"  [{i+1}] {line[:80]}...")
