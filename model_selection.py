"""
=============================================================
Module 3: Model Selection
=============================================================
Choose a lightweight pre-trained language model.
Load tokenizer and base model.
Supports small GPT-style and distilled transformer models.
=============================================================
"""

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import BASE_MODEL_NAME, FINE_TUNED_MODEL_DIR, MODELS_DIR


# Available lightweight models for fine-tuning
AVAILABLE_MODELS = {
    "gpt2": {
        "name": "GPT-2 (Small)",
        "model_id": "gpt2",
        "params": "124M",
        "description": "OpenAI GPT-2 small — good balance of size and capability",
    },
    "distilgpt2": {
        "name": "DistilGPT-2",
        "model_id": "distilgpt2",
        "params": "82M",
        "description": "Distilled version of GPT-2 — faster, lighter",
    },
    "sshleifer/tiny-gpt2": {
        "name": "Tiny GPT-2",
        "model_id": "sshleifer/tiny-gpt2",
        "params": "~2M",
        "description": "Very small GPT-2 for testing — minimal resources needed",
    },
}


def list_available_models():
    """Display all available models for selection."""
    print("\n  📋 Available Models:")
    print("  " + "-" * 55)
    for key, info in AVAILABLE_MODELS.items():
        marker = " ✔ (selected)" if key == BASE_MODEL_NAME else ""
        print(f"  │ {info['name']}")
        print(f"  │   ID: {info['model_id']}")
        print(f"  │   Parameters: {info['params']}")
        print(f"  │   {info['description']}{marker}")
        print("  " + "-" * 55)


def get_device():
    """Detect and return the best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"  🖥️  Device: GPU ({gpu_name})")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"  🖥️  Device: Apple MPS (Metal)")
    else:
        device = torch.device("cpu")
        print(f"  🖥️  Device: CPU")
    return device


def load_tokenizer(model_name=None):
    """Load the tokenizer for the selected model."""
    if model_name is None:
        model_name = BASE_MODEL_NAME

    print(f"  🔤 Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # GPT-2 doesn't have a pad token by default
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"     → Set pad_token = eos_token ('{tokenizer.eos_token}')")

    print(f"     → Vocabulary size: {tokenizer.vocab_size:,}")
    return tokenizer


def load_base_model(model_name=None, device=None):
    """Load the pre-trained base model."""
    if model_name is None:
        model_name = BASE_MODEL_NAME
    if device is None:
        device = get_device()

    print(f"\n  🤖 Loading base model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # Resize embeddings if pad token was added
    tokenizer = load_tokenizer(model_name)
    model.resize_token_embeddings(len(tokenizer))

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"     → Total parameters:     {total_params:,}")
    print(f"     → Trainable parameters: {trainable_params:,}")
    print(f"     → Model size: ~{total_params * 4 / 1024 / 1024:.1f} MB (FP32)")

    model = model.to(device)
    print(f"     → Model moved to: {device}")

    return model, tokenizer, device


def load_fine_tuned_model(model_dir=None, device=None):
    """Load a previously fine-tuned model."""
    if model_dir is None:
        model_dir = FINE_TUNED_MODEL_DIR
    if device is None:
        device = get_device()

    if not os.path.exists(model_dir):
        raise FileNotFoundError(
            f"Fine-tuned model not found at {model_dir}. "
            "Run fine_tuning.py first."
        )

    print(f"\n  🤖 Loading fine-tuned model from: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = model.to(device)
    print(f"     → Model loaded and moved to: {device}")

    return model, tokenizer, device


def model_selection_pipeline(model_name=None):
    """
    Complete model selection pipeline.
    Lists models, selects one, loads tokenizer and model.
    """
    print("\n" + "=" * 60)
    print("🧠 MODULE 3: Model Selection")
    print("=" * 60)

    list_available_models()

    device = get_device()
    model, tokenizer, device = load_base_model(model_name, device)

    print("\n  ✅ Model selection complete!")
    print("=" * 60)

    return model, tokenizer, device


if __name__ == "__main__":
    model, tokenizer, device = model_selection_pipeline()
    print(f"\n📋 Summary:")
    print(f"   Model: {BASE_MODEL_NAME}")
    print(f"   Device: {device}")
    print(f"   Vocab size: {tokenizer.vocab_size:,}")
