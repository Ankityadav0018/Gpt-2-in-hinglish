"""
=============================================================
Module 6: Inference & Demonstration
=============================================================
Generate text using fine-tuned model.
CLI and simple web interface (Flask).
Save and reload trained models.
=============================================================
"""

import os
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import (
    BASE_MODEL_NAME, FINE_TUNED_MODEL_DIR,
    GENERATION_CONFIG
)


def get_device():
    """Detect best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(use_fine_tuned=True):
    """Load model for inference."""
    device = get_device()

    if use_fine_tuned and os.path.exists(FINE_TUNED_MODEL_DIR):
        model_path = FINE_TUNED_MODEL_DIR
        model_label = "Fine-Tuned"
    else:
        model_path = BASE_MODEL_NAME
        model_label = "Base (Pre-trained)"
        if use_fine_tuned:
            print("  ⚠️  Fine-tuned model not found, using base model.")

    print(f"  🤖 Loading {model_label} model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = model.to(device)
    model.eval()
    print(f"  ✅ Model loaded on {device}")

    return model, tokenizer, device, model_label


def generate(model, tokenizer, prompt, device, config=None):
    """Generate text from a prompt."""
    if config is None:
        config = GENERATION_CONFIG

    inputs = tokenizer(prompt, return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=config.get("max_new_tokens", 150),
            temperature=config.get("temperature", 0.8),
            top_k=config.get("top_k", 50),
            top_p=config.get("top_p", 0.95),
            repetition_penalty=config.get("repetition_penalty", 1.2),
            do_sample=config.get("do_sample", True),
            num_return_sequences=config.get("num_return_sequences", 1),
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated


def cli_interface():
    """Command-line interface for text generation."""
    print("\n" + "=" * 60)
    print("💬 MODULE 6: Inference — CLI Mode")
    print("=" * 60)

    model, tokenizer, device, label = load_model(use_fine_tuned=True)

    print(f"\n  Model: {label}")
    print(f"  Device: {device}")
    print(f"  Type 'quit' or 'exit' to stop.\n")
    print("─" * 60)

    while True:
        try:
            prompt = input("\n  📝 Enter prompt: ").strip()
            if prompt.lower() in ["quit", "exit", "q"]:
                print("\n  👋 Goodbye!")
                break
            if not prompt:
                print("  ⚠️  Please enter a non-empty prompt.")
                continue

            print("  ⏳ Generating...")
            output = generate(model, tokenizer, prompt, device)
            print(f"\n  🤖 Generated Text:")
            print(f"  {'─' * 50}")
            print(f"  {output}")
            print(f"  {'─' * 50}")

        except KeyboardInterrupt:
            print("\n\n  👋 Goodbye!")
            break


if __name__ == "__main__":
    cli_interface()
