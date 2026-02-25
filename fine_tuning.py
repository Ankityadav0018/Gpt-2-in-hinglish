"""
=============================================================
Module 4: Fine-Tuning
=============================================================
Configure training parameters, train model on custom dataset,
and monitor training loss.
=============================================================
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, Trainer, DataCollatorForLanguageModeling
)
from config import (
    BASE_MODEL_NAME, FINE_TUNED_MODEL_DIR, MODELS_DIR,
    DATA_PROCESSED_DIR, TRAINING_CONFIG, OUTPUTS_DIR
)


class CustomTextDataset(Dataset):
    """Custom PyTorch Dataset for text data."""

    def __init__(self, tokenized_data):
        self.data = tokenized_data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(item["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(item["input_ids"], dtype=torch.long),
        }


def load_tokenized_data():
    """Load pre-processed tokenized data from disk."""
    train_path = os.path.join(DATA_PROCESSED_DIR, "train_tokenized.json")
    val_path = os.path.join(DATA_PROCESSED_DIR, "val_tokenized.json")

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"Tokenized data not found. Run data_preprocessing.py first."
        )

    print("  📂 Loading tokenized datasets...")
    with open(train_path, "r") as f:
        train_data = json.load(f)
    with open(val_path, "r") as f:
        val_data = json.load(f)

    print(f"     → Training samples:   {len(train_data)}")
    print(f"     → Validation samples: {len(val_data)}")

    return CustomTextDataset(train_data), CustomTextDataset(val_data)


def configure_training_args():
    """Configure Hugging Face TrainingArguments."""
    output_dir = os.path.join(OUTPUTS_DIR, "training_logs")
    os.makedirs(output_dir, exist_ok=True)

    args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=TRAINING_CONFIG["num_train_epochs"],
        per_device_train_batch_size=TRAINING_CONFIG["per_device_train_batch_size"],
        per_device_eval_batch_size=TRAINING_CONFIG["per_device_eval_batch_size"],
        gradient_accumulation_steps=TRAINING_CONFIG["gradient_accumulation_steps"],
        learning_rate=TRAINING_CONFIG["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        warmup_steps=TRAINING_CONFIG["warmup_steps"],
        logging_steps=TRAINING_CONFIG["logging_steps"],
        save_steps=TRAINING_CONFIG["save_steps"],
        evaluation_strategy="steps",
        eval_steps=TRAINING_CONFIG["eval_steps"],
        save_total_limit=2,
        fp16=TRAINING_CONFIG["fp16"],
        report_to="none",  # Disable wandb/tensorboard
        logging_dir=os.path.join(output_dir, "logs"),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    print("\n  ⚙️  Training Configuration:")
    print(f"     → Epochs:              {args.num_train_epochs}")
    print(f"     → Batch size (train):  {args.per_device_train_batch_size}")
    print(f"     → Gradient accum:      {args.gradient_accumulation_steps}")
    print(f"     → Learning rate:       {args.learning_rate}")
    print(f"     → Weight decay:        {args.weight_decay}")
    print(f"     → Warmup steps:        {args.warmup_steps}")
    print(f"     → FP16:                {args.fp16}")

    return args


def fine_tune_model():
    """
    Complete fine-tuning pipeline:
    1. Load tokenized data
    2. Load base model
    3. Configure training
    4. Train and monitor loss
    5. Save fine-tuned model
    """
    print("\n" + "=" * 60)
    print("🔥 MODULE 4: Fine-Tuning")
    print("=" * 60)

    # Step 1: Load data
    print("\n  Step 1: Loading tokenized data...")
    train_dataset, val_dataset = load_tokenized_data()

    # Step 2: Load model and tokenizer
    print("\n  Step 2: Loading base model...")
    print(f"     Model: {BASE_MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.resize_token_embeddings(len(tokenizer))

    total_params = sum(p.numel() for p in model.parameters())
    print(f"     → Parameters: {total_params:,}")

    # Step 3: Configure training
    print("\n  Step 3: Configuring training parameters...")
    training_args = configure_training_args()

    # Step 4: Create Trainer and train
    print("\n  Step 4: Starting fine-tuning...")
    print("  " + "─" * 50)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    # Train!
    print("\n  🚀 Training started...")
    train_result = trainer.train()

    # Log training metrics
    print("\n  📊 Training Results:")
    print(f"     → Training loss:     {train_result.training_loss:.4f}")
    print(f"     → Training runtime:  {train_result.metrics['train_runtime']:.1f}s")
    print(f"     → Samples/second:    {train_result.metrics['train_samples_per_second']:.2f}")

    # Evaluate
    print("\n  📊 Evaluation...")
    eval_results = trainer.evaluate()
    print(f"     → Eval loss:         {eval_results['eval_loss']:.4f}")
    try:
        import math
        perplexity = math.exp(eval_results['eval_loss'])
        print(f"     → Eval perplexity:   {perplexity:.2f}")
    except OverflowError:
        print(f"     → Eval perplexity:   inf (loss too high)")

    # Step 5: Save the fine-tuned model
    print("\n  Step 5: Saving fine-tuned model...")
    os.makedirs(FINE_TUNED_MODEL_DIR, exist_ok=True)
    trainer.save_model(FINE_TUNED_MODEL_DIR)
    tokenizer.save_pretrained(FINE_TUNED_MODEL_DIR)
    print(f"     → Model saved to: {FINE_TUNED_MODEL_DIR}")

    # Save training history
    history_path = os.path.join(OUTPUTS_DIR, "training_history.json")
    history = {
        "training_loss": train_result.training_loss,
        "eval_loss": eval_results["eval_loss"],
        "train_runtime": train_result.metrics["train_runtime"],
        "train_samples_per_second": train_result.metrics["train_samples_per_second"],
        "epochs": TRAINING_CONFIG["num_train_epochs"],
        "model": BASE_MODEL_NAME,
    }
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"     → Training history saved to: {history_path}")

    print("\n  ✅ Fine-tuning complete!")
    print("=" * 60)

    return model, tokenizer, train_result, eval_results


if __name__ == "__main__":
    model, tokenizer, train_result, eval_results = fine_tune_model()
