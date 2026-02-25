"""
=============================================================
MAIN PIPELINE — Fine-Tuning a Small Language Model
on a Regional / Custom Language Dataset
=============================================================
Lovely Professional University
Course: Python & Full Stack Development
=============================================================

Usage:
    python main.py --all          Run full pipeline
    python main.py --collect      Step 1: Collect dataset
    python main.py --preprocess   Step 2: Preprocess data
    python main.py --train        Step 3-4: Select model & fine-tune
    python main.py --evaluate     Step 5: Evaluate models
    python main.py --cli          Step 6: CLI inference
    python main.py --web          Step 6: Web interface
=============================================================
"""

import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def step_collect():
    """Step 1: Dataset Collection."""
    from dataset_collection import collect_dataset
    data = collect_dataset()
    return data


def step_preprocess():
    """Step 2: Data Preprocessing."""
    from data_preprocessing import preprocess_pipeline
    train_data, val_data, train_tok, val_tok, tokenizer = preprocess_pipeline()
    return train_data, val_data


def step_train():
    """Steps 3-4: Model Selection & Fine-Tuning."""
    from model_selection import model_selection_pipeline
    model_selection_pipeline()

    from fine_tuning import fine_tune_model
    model, tokenizer, train_result, eval_results = fine_tune_model()
    return model, tokenizer


def step_evaluate():
    """Step 5: Evaluation."""
    from evaluation import compare_models
    results = compare_models()
    return results


def step_cli():
    """Step 6: CLI Inference."""
    from inference import cli_interface
    cli_interface()


def step_web():
    """Step 6: Web Interface."""
    from app import app, get_model
    from config import FLASK_CONFIG

    print("\n" + "=" * 60)
    print("🌐 Starting Flask Web Application")
    print("=" * 60)
    print(f"   URL: http://localhost:{FLASK_CONFIG['port']}")
    print("=" * 60 + "\n")

    get_model()
    app.run(
        host=FLASK_CONFIG["host"],
        port=FLASK_CONFIG["port"],
        debug=FLASK_CONFIG["debug"],
    )


def run_full_pipeline():
    """Run the complete pipeline end-to-end."""
    print("\n" + "█" * 60)
    print("█  FINE-TUNING A SMALL LANGUAGE MODEL")
    print("█  ON A REGIONAL / CUSTOM DATASET")
    print("█" + "─" * 58 + "█")
    print("█  Lovely Professional University")
    print("█  Python & Full Stack Development")
    print("█" * 60)

    # Step 1
    print("\n\n▶ STEP 1/5: Dataset Collection")
    data = step_collect()
    if not data:
        print("❌ No data collected. Add files to data/raw/ and retry.")
        return

    # Step 2
    print("\n\n▶ STEP 2/5: Data Preprocessing")
    step_preprocess()

    # Step 3-4
    print("\n\n▶ STEP 3-4/5: Model Selection & Fine-Tuning")
    step_train()

    # Step 5
    print("\n\n▶ STEP 5/5: Evaluation")
    step_evaluate()

    # Summary
    print("\n\n" + "█" * 60)
    print("█  ✅ PIPELINE COMPLETE!")
    print("█" * 60)
    print("\n  Next steps:")
    print("    • Run CLI:  python main.py --cli")
    print("    • Run Web:  python main.py --web")
    print("    • Re-evaluate: python main.py --evaluate")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Fine-Tune a Language Model on Regional/Custom Dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --all          Run full pipeline
  python main.py --collect      Collect dataset only
  python main.py --preprocess   Preprocess data only
  python main.py --train        Fine-tune model only
  python main.py --evaluate     Evaluate models only
  python main.py --cli          Start CLI inference
  python main.py --web          Start web interface
        """
    )

    parser.add_argument("--all", action="store_true", help="Run full pipeline")
    parser.add_argument("--collect", action="store_true", help="Step 1: Collect dataset")
    parser.add_argument("--preprocess", action="store_true", help="Step 2: Preprocess data")
    parser.add_argument("--train", action="store_true", help="Steps 3-4: Model selection & fine-tuning")
    parser.add_argument("--evaluate", action="store_true", help="Step 5: Evaluate models")
    parser.add_argument("--cli", action="store_true", help="Step 6: CLI inference")
    parser.add_argument("--web", action="store_true", help="Step 6: Web interface")

    args = parser.parse_args()

    # If no args, show help
    if not any(vars(args).values()):
        parser.print_help()
        print("\n💡 Tip: Use --all to run the full pipeline.")
        return

    if args.all:
        run_full_pipeline()
    else:
        if args.collect:
            step_collect()
        if args.preprocess:
            step_preprocess()
        if args.train:
            step_train()
        if args.evaluate:
            step_evaluate()
        if args.cli:
            step_cli()
        if args.web:
            step_web()


if __name__ == "__main__":
    main()
