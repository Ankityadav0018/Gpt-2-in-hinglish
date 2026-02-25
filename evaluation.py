"""
=============================================================
Module 5: Evaluation
=============================================================
Compare outputs before and after fine-tuning.
Generate sample prompts and analyze qualitative improvements.
=============================================================
"""

import os
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from config import (
    BASE_MODEL_NAME, FINE_TUNED_MODEL_DIR,
    GENERATION_CONFIG, OUTPUTS_DIR
)


# Sample prompts for evaluation (Hinglish / regional)
SAMPLE_PROMPTS = [
    "Python ek bahut",
    "Machine learning mein",
    "Aaj kal artificial intelligence",
    "Programming sikhne ke liye",
    "Deep learning neural networks",
    "Natural language processing se",
    "Data science mein statistics",
    "Fine-tuning se model ko",
    "Transformer architecture ne",
    "Hinglish mein baat karna",
]


def load_model_and_tokenizer(model_path, device):
    """Load a model and tokenizer from a given path."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = model.to(device)
    model.eval()
    return model, tokenizer


def generate_text(model, tokenizer, prompt, device, config=None):
    """Generate text from a prompt using the given model."""
    if config is None:
        config = GENERATION_CONFIG

    inputs = tokenizer(prompt, return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=config["max_new_tokens"],
            temperature=config["temperature"],
            top_k=config["top_k"],
            top_p=config["top_p"],
            repetition_penalty=config["repetition_penalty"],
            do_sample=config["do_sample"],
            num_return_sequences=config["num_return_sequences"],
            pad_token_id=tokenizer.pad_token_id,
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated


def compare_models(prompts=None):
    """
    Compare base model vs fine-tuned model outputs side by side.
    """
    if prompts is None:
        prompts = SAMPLE_PROMPTS

    print("\n" + "=" * 60)
    print("📊 MODULE 5: Evaluation — Model Comparison")
    print("=" * 60)

    # Detect device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"\n  🖥️  Device: {device}")

    # Load base model
    print(f"\n  Loading BASE model: {BASE_MODEL_NAME}...")
    base_model, base_tokenizer = load_model_and_tokenizer(BASE_MODEL_NAME, device)

    # Load fine-tuned model
    if not os.path.exists(FINE_TUNED_MODEL_DIR):
        print(f"\n  ⚠️  Fine-tuned model not found at {FINE_TUNED_MODEL_DIR}")
        print("     Run fine_tuning.py first!")
        return None

    print(f"  Loading FINE-TUNED model: {FINE_TUNED_MODEL_DIR}...")
    ft_model, ft_tokenizer = load_model_and_tokenizer(FINE_TUNED_MODEL_DIR, device)

    # Compare outputs
    results = []
    print("\n" + "─" * 60)
    print("  📝 Side-by-Side Comparison")
    print("─" * 60)

    for i, prompt in enumerate(prompts):
        print(f"\n  ┌─ Prompt [{i+1}]: \"{prompt}\"")
        print(f"  │")

        # Base model output
        base_output = generate_text(base_model, base_tokenizer, prompt, device)
        print(f"  │ 🔵 BASE MODEL:")
        # Show only the generated part (after the prompt)
        base_generated = base_output[len(prompt):].strip()
        for line in base_generated[:200].split('\n'):
            print(f"  │    {line}")

        print(f"  │")

        # Fine-tuned model output
        ft_output = generate_text(ft_model, ft_tokenizer, prompt, device)
        print(f"  │ 🟢 FINE-TUNED MODEL:")
        ft_generated = ft_output[len(prompt):].strip()
        for line in ft_generated[:200].split('\n'):
            print(f"  │    {line}")

        print(f"  └{'─' * 55}")

        results.append({
            "prompt": prompt,
            "base_output": base_output,
            "fine_tuned_output": ft_output,
        })

    # Save comparison results
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    results_path = os.path.join(OUTPUTS_DIR, "evaluation_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n  💾 Results saved → {results_path}")

    # Qualitative analysis summary
    print("\n" + "─" * 60)
    print("  📈 Qualitative Analysis")
    print("─" * 60)
    print("  The fine-tuned model is expected to show:")
    print("  ✔ Better Hinglish language understanding")
    print("  ✔ More contextually relevant completions")
    print("  ✔ Domain-specific vocabulary usage")
    print("  ✔ More coherent regional language generation")

    # Load and display training metrics if available
    history_path = os.path.join(OUTPUTS_DIR, "training_history.json")
    if os.path.exists(history_path):
        with open(history_path, "r") as f:
            history = json.load(f)
        print(f"\n  📊 Training Metrics:")
        print(f"     → Training Loss:  {history.get('training_loss', 'N/A')}")
        print(f"     → Eval Loss:      {history.get('eval_loss', 'N/A')}")
        print(f"     → Epochs:         {history.get('epochs', 'N/A')}")
        print(f"     → Runtime:        {history.get('train_runtime', 'N/A')}s")

    print("\n  ✅ Evaluation complete!")
    print("=" * 60)

    return results


if __name__ == "__main__":
    results = compare_models()
