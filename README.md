# 🧠 Fine-Tuning a Small Language Model on a Regional / Custom Dataset

> **Lovely Professional University**
> Course: Python & Full Stack Development
> FM: 100 | PM: 50

---

## 📋 Project Description

Large language models are trained on generalized datasets and often fail to perform well on regional languages or domain-specific content. This project focuses on **fine-tuning a small pre-trained language model (GPT-2)** on a **Hinglish (Hindi-English)** dataset to adapt it for better regional language understanding and generation.

---

## 🏗️ Project Structure

```
model/
├── main.py                  # Main pipeline (entry point)
├── config.py                # Central configuration
├── dataset_collection.py    # Module 1: Dataset collection
├── data_preprocessing.py    # Module 2: Data preprocessing
├── model_selection.py       # Module 3: Model selection
├── fine_tuning.py           # Module 4: Fine-tuning
├── evaluation.py            # Module 5: Evaluation
├── inference.py             # Module 6: CLI inference
├── app.py                   # Module 6: Flask web interface
├── requirements.txt         # Python dependencies
├── .gitignore
├── data/
│   ├── raw/                 # Raw dataset files (.txt, .csv, .json)
│   │   └── hinglish_data.txt
│   └── processed/           # Processed & tokenized data
├── models/
│   └── fine_tuned_model/    # Saved fine-tuned model
├── outputs/                 # Training logs & evaluation results
├── templates/
│   └── index.html           # Flask web UI
└── static/                  # Static assets
```

---

## 🛠️ Technology Stack

| Component            | Technology                        |
|----------------------|-----------------------------------|
| Language             | Python 3.10+                      |
| Deep Learning        | PyTorch                           |
| NLP / Transformers   | Hugging Face Transformers         |
| Web Framework        | Flask                             |
| Data Processing      | Pandas, Scikit-learn              |
| Base Model           | GPT-2 (124M params)              |
| Dataset              | Hinglish (Hindi-English) corpus   |
| Version Control      | Git & GitHub                      |

---

## 🚀 Setup & Installation

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd model
```

### 2. Create Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Run Full Pipeline (Recommended for first time)
```bash
python main.py --all
```

This will sequentially:
1. **Collect** the Hinglish dataset from `data/raw/`
2. **Preprocess** — clean, tokenize, split into train/validation
3. **Select & Load** the GPT-2 base model
4. **Fine-tune** the model on your dataset
5. **Evaluate** — compare base vs fine-tuned outputs

### Run Individual Steps
```bash
python main.py --collect       # Step 1: Collect dataset
python main.py --preprocess    # Step 2: Preprocess data
python main.py --train         # Step 3-4: Fine-tune model
python main.py --evaluate      # Step 5: Evaluate
python main.py --cli           # Step 6: CLI text generation
python main.py --web           # Step 6: Web interface
```

### Launch Web Interface
```bash
python main.py --web
# Open http://localhost:5000 in your browser
```

### Launch CLI Interface
```bash
python main.py --cli
```

---

## 📦 Modules & Features

### Module 1: Dataset Collection (`dataset_collection.py`)
- Loads `.txt`, `.csv`, `.json` files from `data/raw/`
- Cleans text — removes noise, normalizes whitespace
- Supports Hindi, Hinglish, Punjabi, Tamil, or any custom text

### Module 2: Data Preprocessing (`data_preprocessing.py`)
- Tokenization using Hugging Face tokenizer
- Duplicate & noise removal
- Train–validation split (85/15)
- Token length statistics

### Module 3: Model Selection (`model_selection.py`)
- Lists available lightweight models (GPT-2, DistilGPT-2, Tiny-GPT-2)
- Auto-detects GPU / MPS / CPU
- Loads tokenizer and base model with parameter count

### Module 4: Fine-Tuning (`fine_tuning.py`)
- Configurable hyperparameters (epochs, batch size, learning rate, etc.)
- Uses Hugging Face `Trainer` API
- Monitors training & validation loss
- Saves model checkpoints

### Module 5: Evaluation (`evaluation.py`)
- Side-by-side comparison: base model vs fine-tuned model
- 10 sample Hinglish prompts
- Qualitative analysis of improvements
- Saves results to JSON

### Module 6: Inference & Demonstration (`inference.py`, `app.py`)
- **CLI mode** — interactive terminal-based text generation
- **Web mode** — Flask app with modern dark UI
- Adjustable generation parameters (temperature, top-k, top-p)
- Model reload & save support

---

## ⚙️ Configuration

All settings are in **`config.py`**:

| Parameter               | Default     | Description                    |
|--------------------------|-------------|--------------------------------|
| `BASE_MODEL_NAME`       | `"gpt2"`   | Pre-trained model to fine-tune |
| `num_train_epochs`      | `3`         | Number of training epochs      |
| `learning_rate`         | `5e-5`      | Learning rate                  |
| `per_device_train_batch_size` | `2`   | Batch size                     |
| `max_seq_length`        | `256`       | Maximum token sequence length  |
| `train_split`           | `0.85`      | Train/validation ratio         |

---

## 📊 Expected Outcomes

- ✅ Successfully fine-tuned GPT-2 on Hinglish data
- ✅ Improved text generation in regional language context
- ✅ Clear before/after comparison of model outputs
- ✅ Working CLI and web demo interfaces
- ✅ Hands-on experience with transformer fine-tuning workflow

---

## 📸 Screenshots

### Web Interface
After running `python main.py --web`, open `http://localhost:5000`:
- Enter Hinglish prompts
- Adjust temperature, top-k, top-p sliders
- View generated text in real-time

### CLI Interface
```
📝 Enter prompt: Python ek bahut
⏳ Generating...

🤖 Generated Text:
──────────────────────────────────────────────────
Python ek bahut powerful language hai jo coding ko
easy bana deti hai aur machine learning ke liye
sabse popular hai...
──────────────────────────────────────────────────
```

---

## 📝 Adding Your Own Dataset

1. Place your text files in `data/raw/`
2. Supported formats: `.txt` (one sentence per line), `.csv`, `.json`
3. Run `python main.py --all` to retrain

Example for Hindi:
```
data/raw/hindi_corpus.txt
```

Example for domain-specific (medical, legal, etc.):
```
data/raw/medical_terms.csv
```

---

## 👤 Author

**Lovely Professional University**
Python & Full Stack Development — Project 10

---

## 📄 License

This project is for educational purposes only.
