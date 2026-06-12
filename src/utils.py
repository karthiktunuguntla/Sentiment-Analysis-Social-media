# ─────────────────────────────────────────────
#  src/utils.py
#  Helper functions used across the entire project
# ─────────────────────────────────────────────

import os
import yaml
import logging
import pandas as pd
from pathlib import Path
from datetime import datetime


# ── Load Config ──────────────────────────────
def load_config(config_path: str = "config.yaml") -> dict:
    """
    Reads config.yaml and returns it as a Python dictionary.
    Every other file uses this to get settings — one source of truth.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


# ── Logger Setup ─────────────────────────────
def get_logger(name: str) -> logging.Logger:
    """
    Creates a logger that prints to both terminal and a log file.
    Use this in every module: logger = get_logger(__name__)
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)

        # File handler
        os.makedirs("outputs", exist_ok=True)
        fh = logging.FileHandler("outputs/sentimentlens.log")
        fh.setLevel(logging.INFO)

        formatter = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch.setFormatter(formatter)
        fh.setFormatter(formatter)

        logger.addHandler(ch)
        logger.addHandler(fh)

    return logger


# ── Directory Creator ────────────────────────
def ensure_dirs(config: dict) -> None:
    """
    Creates all required project folders if they don't exist.
    Run this at the start of any script.
    """
    dirs = [
        config["paths"]["raw_data"],
        config["paths"]["processed_data"],
        config["paths"]["outputs"],
        config["paths"]["charts"],
        config["paths"]["reports"],
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


# ── Data Loader ──────────────────────────────
def load_processed_data(config: dict) -> pd.DataFrame:
    """
    Loads the fully processed dataset that has been run through
    preprocessing, sentiment, emotion, and ABSA pipelines.
    This is what the dashboard reads.
    """
    path = os.path.join(
        config["paths"]["processed_data"],
        "final_analyzed.csv"
    )
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Processed data not found at {path}. "
            "Please run the pipeline first: python src/data_collection.py"
        )
    df = pd.read_csv(path, parse_dates=["date"])
    return df


# ── Save DataFrame ───────────────────────────
def save_dataframe(df: pd.DataFrame, filepath: str) -> None:
    """Saves a DataFrame to CSV with a log message."""
    logger = get_logger(__name__)
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)
    logger.info(f"Saved {len(df)} rows → {filepath}")


# ── Batch Generator ──────────────────────────
def batch_generator(data: list, batch_size: int):
    """
    Splits a list into smaller batches for model inference.
    Prevents memory overflow when processing thousands of texts.

    Example:
        for batch in batch_generator(texts, 32):
            predictions = model(batch)
    """
    for i in range(0, len(data), batch_size):
        yield data[i: i + batch_size]


# ── Timestamp ────────────────────────────────
def get_timestamp() -> str:
    """Returns current timestamp string — used for naming output files."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ── Label Color Map ──────────────────────────
SENTIMENT_COLORS = {
    "Positive": "#2ecc71",
    "Neutral":  "#f39c12",
    "Negative": "#e74c3c",
}

EMOTION_COLORS = {
    "joy":      "#f1c40f",
    "anger":    "#e74c3c",
    "sadness":  "#3498db",
    "fear":     "#9b59b6",
    "disgust":  "#27ae60",
    "surprise": "#e67e22",
    "neutral":  "#95a5a6",
}
