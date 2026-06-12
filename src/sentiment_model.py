# ─────────────────────────────────────────────
#  src/sentiment_model.py
#  Uses a pre-trained RoBERTa model (trained on 124M tweets)
#  to classify each tweet as Positive / Neutral / Negative
# ─────────────────────────────────────────────

import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax

from src.utils import get_logger, load_config, save_dataframe, batch_generator

logger = get_logger(__name__)


class SentimentAnalyzer:
    """
    Loads a Twitter-specific RoBERTa model from HuggingFace.

    Why RoBERTa instead of VADER/TextBlob?
    - Trained on 124 MILLION tweets — understands slang, abbreviations
    - Understands context: "not bad" → Positive (VADER gets this wrong)
    - Returns confidence scores, not just labels
    """

    def __init__(self, config: dict):
        self.config = config["models"]["sentiment"]
        self.model_name = self.config["name"]
        self.batch_size = self.config["batch_size"]
        self.labels = self.config["labels"]  # ["Negative", "Neutral", "Positive"]

        # Use GPU if available, else CPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Sentiment model will run on: {self.device.upper()}")

        self._load_model()

    def _load_model(self):
        """Downloads and caches the model (only downloads once)"""
        logger.info(f"Loading sentiment model: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()  # Set to inference mode (no gradient tracking)
        logger.info("Sentiment model loaded successfully ✓")

    def predict_batch(self, texts: list) -> list:
        """
        Predicts sentiment for a list of texts.

        Returns a list of dicts:
        [
            {"label": "Positive", "score": 0.94, "neg": 0.02, "neu": 0.04, "pos": 0.94},
            ...
        ]
        """
        # Tokenize: convert text → numbers the model understands
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():  # No gradient needed for inference
            output = self.model(**encoded)

        # Convert raw logits → probabilities using softmax
        scores = softmax(output.logits.cpu().numpy(), axis=1)

        results = []
        for score_row in scores:
            neg, neu, pos = score_row[0], score_row[1], score_row[2]
            predicted_idx = score_row.argmax()
            results.append({
                "sentiment": self.labels[predicted_idx],
                "sentiment_score": round(float(score_row[predicted_idx]), 4),
                "sentiment_neg": round(float(neg), 4),
                "sentiment_neu": round(float(neu), 4),
                "sentiment_pos": round(float(pos), 4),
            })
        return results

    def analyze_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Runs sentiment analysis on the entire dataset in batches.
        Adds columns: sentiment, sentiment_score, sentiment_neg, sentiment_neu, sentiment_pos
        """
        texts = df["clean_text"].tolist()
        all_results = []

        logger.info(f"Running sentiment analysis on {len(texts)} tweets...")

        for batch in tqdm(
            batch_generator(texts, self.batch_size),
            total=len(texts) // self.batch_size + 1,
            desc="Sentiment Analysis"
        ):
            batch_results = self.predict_batch(batch)
            all_results.extend(batch_results)

        # Add all result columns to the DataFrame
        results_df = pd.DataFrame(all_results)
        df = pd.concat([df.reset_index(drop=True), results_df], axis=1)

        # Log distribution
        dist = df["sentiment"].value_counts()
        logger.info(f"Sentiment distribution:\n{dist.to_string()}")

        return df


# ── Run as Script ─────────────────────────────
if __name__ == "__main__":
    import os

    config = load_config()
    in_path = os.path.join(config["paths"]["processed_data"], "preprocessed.csv")

    if not os.path.exists(in_path):
        print("ERROR: Run preprocessing.py first!")
        exit(1)

    df = pd.read_csv(in_path, parse_dates=["date"])
    logger.info(f"Loaded preprocessed data: {df.shape}")

    analyzer = SentimentAnalyzer(config)
    df = analyzer.analyze_dataframe(df)

    out_path = os.path.join(config["paths"]["processed_data"], "with_sentiment.csv")
    save_dataframe(df, out_path)
    print(f"\n✅ Sentiment analysis complete → {out_path}")
    print(df[["text", "clean_text", "sentiment", "sentiment_score"]].head(10))
