"""
=============================================================
Flask Web Application — Inference & Demonstration
=============================================================
Simple web interface for text generation using the
fine-tuned language model.
=============================================================
"""

import os
import json
from flask import Flask, render_template, request, jsonify
from inference import load_model, generate, get_device
from config import FLASK_CONFIG, GENERATION_CONFIG, OUTPUTS_DIR, FINE_TUNED_MODEL_DIR

app = Flask(__name__)

# Global model references (loaded once at startup)
_model = None
_tokenizer = None
_device = None
_model_label = None


def get_model():
    """Lazy-load model on first request."""
    global _model, _tokenizer, _device, _model_label
    if _model is None:
        _model, _tokenizer, _device, _model_label = load_model(use_fine_tuned=True)
    return _model, _tokenizer, _device, _model_label


@app.route("/")
def index():
    """Render the main page."""
    # Load training history if available
    history = {}
    history_path = os.path.join(OUTPUTS_DIR, "training_history.json")
    if os.path.exists(history_path):
        with open(history_path, "r") as f:
            history = json.load(f)

    has_fine_tuned = os.path.exists(FINE_TUNED_MODEL_DIR)

    return render_template(
        "index.html",
        history=history,
        has_fine_tuned=has_fine_tuned,
    )


@app.route("/generate", methods=["POST"])
def generate_text():
    """API endpoint for text generation."""
    data = request.get_json()
    prompt = data.get("prompt", "").strip()

    if not prompt:
        return jsonify({"error": "Please enter a prompt."}), 400

    # Get generation config overrides
    config = GENERATION_CONFIG.copy()
    if "max_new_tokens" in data:
        config["max_new_tokens"] = int(data["max_new_tokens"])
    if "temperature" in data:
        config["temperature"] = float(data["temperature"])
    if "top_k" in data:
        config["top_k"] = int(data["top_k"])
    if "top_p" in data:
        config["top_p"] = float(data["top_p"])

    try:
        model, tokenizer, device, label = get_model()
        output = generate(model, tokenizer, prompt, device, config)
        return jsonify({
            "prompt": prompt,
            "generated_text": output,
            "model": label,
            "device": str(device),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "model_loaded": _model is not None})


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🌐 Starting Flask Web Application")
    print("=" * 60)
    print(f"   URL: http://localhost:{FLASK_CONFIG['port']}")
    print("=" * 60 + "\n")

    # Pre-load model
    get_model()

    app.run(
        host=FLASK_CONFIG["host"],
        port=FLASK_CONFIG["port"],
        debug=FLASK_CONFIG["debug"],
    )
