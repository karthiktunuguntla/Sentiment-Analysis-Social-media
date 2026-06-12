# ─────────────────────────────────────────────
#  src/data_collection.py
#  THE MASTER PIPELINE RUNNER
#
#  Run this ONE file to execute the entire SentimentLens pipeline:
#  Load data → Preprocess → Sentiment → Emotion → ABSA → Save
#
#  Command: python src/data_collection.py
# ─────────────────────────────────────────────

import os
import sys
import time
import pandas as pd

# Add project root to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import get_logger, load_config, save_dataframe, ensure_dirs
from src.preprocessing import TextPreprocessor
from src.sentiment_model import SentimentAnalyzer
from src.emotion_model import EmotionDetector
from src.absa import RuleBasedABSA

logger = get_logger(__name__)


def print_banner():
    print("""
╔═══════════════════════════════════════════════════════╗
║   SentimentLens — Multi-Dimensional Sentiment AI     ║
║   Running Full Analysis Pipeline...                  ║
╚═══════════════════════════════════════════════════════╝
    """)


def load_raw_data(config: dict) -> pd.DataFrame:
    """
    Loads the raw Kaggle dataset.

    Expected file: data/raw/Tweets.csv
    Download from: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
    """
    raw_path = os.path.join(
        config["paths"]["raw_data"],
        config["dataset"]["filename"]
    )

    if not os.path.exists(raw_path):
        logger.error(f"Dataset not found at: {raw_path}")
        print(f"""
❌ Dataset not found!

Please:
1. Go to: https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
2. Click 'Download'
3. Unzip and place 'Tweets.csv' inside:  data/raw/Tweets.csv
4. Run this script again
        """)
        sys.exit(1)

    df = pd.read_csv(raw_path)
    logger.info(f"Raw dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def select_and_clean_columns(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Keeps only the columns we need and standardizes their names.
    """
    text_col   = config["dataset"]["text_column"]       # "text"
    label_col  = config["dataset"]["label_column"]      # "airline_sentiment"
    date_col   = config["dataset"]["date_column"]       # "tweet_created"
    airline_col = config["dataset"]["airline_column"]   # "airline"

    # Select available columns
    keep = [c for c in [text_col, label_col, date_col, airline_col] if c in df.columns]
    df = df[keep].copy()

    # Rename date column to standard "date"
    if date_col in df.columns:
        df = df.rename(columns={date_col: "date"})
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])

    # Rename ground truth label to "true_label" (so "sentiment" is reserved for our model)
    if label_col in df.columns:
        df = df.rename(columns={label_col: "true_label"})
        df["true_label"] = df["true_label"].str.capitalize()

    return df


def run_pipeline(use_sample: bool = False, sample_size: int = 2000):
    """
    Runs the complete SentimentLens pipeline.

    Args:
        use_sample: If True, only processes a sample (faster for testing)
        sample_size: How many tweets to process in sample mode
    """
    print_banner()
    start_time = time.time()

    config = load_config()
    ensure_dirs(config)

    # ── Step 1: Load Data ──────────────────────────
    print("\n📂 Step 1/5: Loading dataset...")
    df = load_raw_data(config)
    df = select_and_clean_columns(df, config)

    if use_sample:
        df = df.sample(n=min(sample_size, len(df)), random_state=42).reset_index(drop=True)
        logger.info(f"Running in SAMPLE MODE: {len(df)} tweets")

    print(f"   ✓ {len(df)} tweets loaded")

    # ── Step 2: Preprocess ─────────────────────────
    print("\n🧹 Step 2/5: Preprocessing text...")
    preprocessor = TextPreprocessor(config)
    df = preprocessor.process_dataframe(df)
    print(f"   ✓ Text cleaned and normalized")

    # Save checkpoint
    save_dataframe(df, os.path.join(config["paths"]["processed_data"], "preprocessed.csv"))

    # ── Step 3: Sentiment Analysis ─────────────────
    print("\n🤖 Step 3/5: Running Sentiment Analysis (RoBERTa)...")
    sentiment_analyzer = SentimentAnalyzer(config)
    df = sentiment_analyzer.analyze_dataframe(df)

    dist = df["sentiment"].value_counts()
    print(f"   ✓ Sentiment classified:")
    for label, count in dist.items():
        pct = count / len(df) * 100
        print(f"      {label}: {count} ({pct:.1f}%)")

    save_dataframe(df, os.path.join(config["paths"]["processed_data"], "with_sentiment.csv"))

    # ── Step 4: Emotion Detection ──────────────────
    print("\n😡 Step 4/5: Running Emotion Detection (DistilRoBERTa)...")
    emotion_detector = EmotionDetector(config)
    df = emotion_detector.analyze_dataframe(df)

    emotion_dist = df["dominant_emotion"].value_counts()
    print(f"   ✓ Emotions detected:")
    for emotion, count in emotion_dist.items():
        print(f"      {emotion}: {count}")

    save_dataframe(df, os.path.join(config["paths"]["processed_data"], "with_emotions.csv"))

    # ── Step 5: ABSA ───────────────────────────────
    print("\n🔍 Step 5/5: Running Aspect-Based Sentiment Analysis...")
    absa = RuleBasedABSA(config)
    df = absa.analyze_dataframe(df)

    aspect_counts = (df["aspects_mentioned"] != "None").sum()
    print(f"   ✓ Aspects detected in {aspect_counts} tweets")

    # ── Save Final Output ──────────────────────────
    final_path = os.path.join(config["paths"]["processed_data"], "final_analyzed.csv")
    save_dataframe(df, final_path)

    elapsed = time.time() - start_time
    print(f"""
╔═══════════════════════════════════════════════════════╗
║   ✅ Pipeline Complete!                               ║
╠═══════════════════════════════════════════════════════╣
║   Tweets processed : {len(df):<35}║
║   Time taken       : {elapsed:.1f}s{'':<33}║
║   Output saved to  : {final_path:<35}║
╠═══════════════════════════════════════════════════════╣
║   Next step: streamlit run dashboard/app.py           ║
╚═══════════════════════════════════════════════════════╝
    """)

    return df


# ── Accuracy Evaluation ───────────────────────
def evaluate_against_ground_truth(df: pd.DataFrame) -> dict:
    """
    Compares our model's predictions against the Kaggle ground truth labels.
    This is a bonus — shows your model accuracy on the leaderboard.
    """
    if "true_label" not in df.columns:
        return {}

    # Align label formats
    label_map = {"positive": "Positive", "neutral": "Neutral", "negative": "Negative"}
    df["true_label_clean"] = df["true_label"].str.lower().map(label_map)

    correct = (df["sentiment"] == df["true_label_clean"]).sum()
    accuracy = correct / len(df) * 100

    logger.info(f"Model Accuracy vs Ground Truth: {accuracy:.1f}%")

    return {"accuracy": accuracy, "correct": correct, "total": len(df)}


# ── Entry Point ───────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SentimentLens Pipeline Runner")
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run on a sample of 2000 tweets (faster, for testing)"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=2000,
        help="Number of tweets to use in sample mode (default: 2000)"
    )
    args = parser.parse_args()

    df = run_pipeline(use_sample=args.sample, sample_size=args.sample_size)

    # Evaluate accuracy
    metrics = evaluate_against_ground_truth(df)
    if metrics:
        print(f"\n📊 Model Accuracy vs Kaggle Ground Truth: {metrics['accuracy']:.1f}%")
