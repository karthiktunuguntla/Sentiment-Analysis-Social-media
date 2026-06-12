# ─────────────────────────────────────────────
#  src/emotion_model.py
#  Detects 7 emotions per tweet using DistilRoBERTa
#  (joy, anger, sadness, fear, disgust, surprise, neutral)
#
#  This is what makes SentimentLens unique —
#  most projects only do pos/neg, we go deeper.
# ─────────────────────────────────────────────

import torch
import pandas as pd
from tqdm import tqdm
from transformers import pipeline

from src.utils import get_logger, load_config, save_dataframe, batch_generator

logger = get_logger(__name__)


class EmotionDetector:
    """
    Uses j-hartmann/emotion-english-distilroberta-base model.

    Why this model?
    - Trained specifically for emotion detection (not just sentiment)
    - Returns all 7 emotion scores simultaneously
    - Lightweight (DistilRoBERTa = faster than full RoBERTa)

    The 7 emotions (Ekman's basic emotions):
    joy | anger | sadness | fear | disgust | surprise | neutral
    """

    def __init__(self, config: dict):
        self.config = config["models"]["emotion"]
        self.model_name = self.config["name"]
        self.batch_size = self.config["batch_size"]

        self.device = 0 if torch.cuda.is_available() else -1  # HuggingFace pipeline format
        logger.info(f"Emotion model running on: {'GPU' if self.device == 0 else 'CPU'}")

        self._load_model()

    def _load_model(self):
        """
        Using HuggingFace pipeline API — simplest way to load a model.
        top_k=None means return scores for ALL emotions, not just the top one.
        """
        logger.info(f"Loading emotion model: {self.model_name}")
        self.pipeline = pipeline(
            "text-classification",
            model=self.model_name,
            top_k=None,         # Get all emotion scores
            device=self.device,
            truncation=True,
            max_length=128,
        )
        logger.info("Emotion model loaded successfully ✓")

    def predict_batch(self, texts: list) -> list:
        """
        Predicts emotions for a batch of texts.

        Returns a list of dicts, one per text:
        {
            "dominant_emotion": "anger",
            "emotion_joy": 0.05,
            "emotion_anger": 0.82,
            "emotion_sadness": 0.03,
            ...
        }
        """
        raw_outputs = self.pipeline(texts, batch_size=self.batch_size)
        results = []

        for output in raw_outputs:
            # output is a list of {label: ..., score: ...} dicts
            emotion_scores = {item["label"]: round(item["score"], 4) for item in output}

            # Find the dominant (highest scoring) emotion
            dominant = max(emotion_scores, key=emotion_scores.get)

            row = {"dominant_emotion": dominant}
            # Add individual emotion score columns
            for emotion, score in emotion_scores.items():
                row[f"emotion_{emotion}"] = score

            results.append(row)

        return results

    def analyze_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies emotion detection to all tweets.
        Adds: dominant_emotion + emotion_joy, emotion_anger, etc.
        """
        texts = df["clean_text"].tolist()
        all_results = []

        logger.info(f"Running emotion detection on {len(texts)} tweets...")

        for batch in tqdm(
            batch_generator(texts, self.batch_size),
            total=len(texts) // self.batch_size + 1,
            desc="Emotion Detection"
        ):
            results = self.predict_batch(batch)
            all_results.extend(results)

        results_df = pd.DataFrame(all_results)
        df = pd.concat([df.reset_index(drop=True), results_df], axis=1)

        # Log emotion distribution
        dist = df["dominant_emotion"].value_counts()
        logger.info(f"Emotion distribution:\n{dist.to_string()}")

        return df


# ── Run as Script ─────────────────────────────
if __name__ == "__main__":
    import os

    config = load_config()
    in_path = os.path.join(config["paths"]["processed_data"], "with_sentiment.csv")

    if not os.path.exists(in_path):
        print("ERROR: Run sentiment_model.py first!")
        exit(1)

    df = pd.read_csv(in_path, parse_dates=["date"])
    logger.info(f"Loaded data with sentiment: {df.shape}")

    detector = EmotionDetector(config)
    df = detector.analyze_dataframe(df)

    out_path = os.path.join(config["paths"]["processed_data"], "with_emotions.csv")
    save_dataframe(df, out_path)
    print(f"\n✅ Emotion detection complete → {out_path}")
    print(df[["text", "sentiment", "dominant_emotion"]].head(10))
