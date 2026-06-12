# ─────────────────────────────────────────────
#  src/absa.py
#  Aspect-Based Sentiment Analysis (ABSA)
#
#  Instead of: "This airline is terrible" → Negative
#  We do:      price → Negative | staff → Positive | delay → Negative
#
#  This is the most advanced feature of SentimentLens.
# ─────────────────────────────────────────────

import re
import torch
import pandas as pd
from tqdm import tqdm
from transformers import pipeline

from src.utils import get_logger, load_config, save_dataframe

logger = get_logger(__name__)


# ── Aspect Keyword Dictionary ─────────────────
# Maps each aspect to the words that represent it in tweets
ASPECT_KEYWORDS = {
    "price": [
        "price", "cost", "expensive", "cheap", "fare", "fee", "charge",
        "refund", "money", "overpriced", "affordable", "ticket"
    ],
    "service": [
        "service", "help", "support", "assist", "response", "customer service",
        "care", "attention", "representative", "agent"
    ],
    "staff": [
        "staff", "crew", "flight attendant", "steward", "pilot", "employee",
        "rude", "friendly", "polite", "professional", "attitude"
    ],
    "delay": [
        "delay", "late", "delayed", "on time", "wait", "waiting", "hours",
        "cancelled", "cancel", "reschedule", "missed", "connection"
    ],
    "comfort": [
        "seat", "comfort", "legroom", "space", "comfortable", "cramped",
        "small", "tiny", "room", "headroom"
    ],
    "food": [
        "food", "meal", "snack", "drink", "beverage", "eat", "hungry",
        "dining", "lunch", "dinner", "breakfast", "quality"
    ],
    "booking": [
        "book", "booking", "reservation", "website", "app", "online",
        "check in", "checkin", "checkout", "ticket"
    ],
    "luggage": [
        "luggage", "bag", "baggage", "lost", "missing", "suitcase",
        "carry on", "overhead", "cargo"
    ],
    "cleanliness": [
        "clean", "dirty", "hygiene", "mess", "filthy", "tidy",
        "sanitize", "bathroom", "toilet"
    ],
}


class AspectSentimentAnalyzer:
    """
    Performs Aspect-Based Sentiment Analysis using a zero-shot
    classification approach with a fine-tuned NLI model.

    How it works:
    1. Detect which aspects are mentioned in each tweet
    2. For each detected aspect, extract the relevant sentence
    3. Ask the model: "Is this text [positive/negative/neutral] about [aspect]?"
    4. Return the most confident answer
    """

    def __init__(self, config: dict):
        self.config = config
        self.aspects = config["models"]["absa"]["aspects"]

        self.device = 0 if torch.cuda.is_available() else -1
        logger.info("Loading ABSA zero-shot classifier...")

        # This model can classify text into any categories we define
        # without needing ABSA-specific training data
        self.classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=self.device,
        )
        logger.info("ABSA model loaded ✓")

    def detect_aspects(self, text: str) -> list:
        """
        Scans tweet text for aspect keywords.
        Returns a list of aspect names mentioned in the text.

        Example:
            text = "The seat was cramped but staff were very friendly"
            → ["comfort", "staff"]
        """
        text_lower = text.lower()
        detected = []
        for aspect, keywords in ASPECT_KEYWORDS.items():
            if any(kw in text_lower for kw in keywords):
                detected.append(aspect)
        return detected

    def get_aspect_sentiment(self, text: str, aspect: str) -> dict:
        """
        Uses zero-shot classification to determine sentiment
        specifically about the given aspect.

        Returns: {"aspect": "price", "sentiment": "Negative", "score": 0.87}
        """
        # Frame the aspect as a hypothesis for the NLI model
        candidate_labels = [
            f"positive about {aspect}",
            f"negative about {aspect}",
            f"neutral about {aspect}",
        ]

        try:
            result = self.classifier(
                text,
                candidate_labels=candidate_labels,
                hypothesis_template="This text is {}.",
            )

            # Map label back to clean sentiment name
            top_label = result["labels"][0]
            top_score = result["scores"][0]

            if "positive" in top_label:
                sentiment = "Positive"
            elif "negative" in top_label:
                sentiment = "Negative"
            else:
                sentiment = "Neutral"

            return {
                "aspect": aspect,
                "sentiment": sentiment,
                "score": round(top_score, 4),
            }
        except Exception as e:
            logger.warning(f"ABSA failed for aspect '{aspect}': {e}")
            return {"aspect": aspect, "sentiment": "Neutral", "score": 0.0}

    def analyze_text(self, text: str) -> list:
        """
        Full ABSA for a single text.
        Returns a list of aspect-sentiment pairs.
        """
        detected_aspects = self.detect_aspects(text)
        if not detected_aspects:
            return []

        results = []
        for aspect in detected_aspects:
            result = self.get_aspect_sentiment(text, aspect)
            results.append(result)

        return results

    def analyze_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Runs ABSA on the entire dataset.

        Adds columns per aspect:
            absa_price, absa_service, absa_staff, ... (Positive/Negative/Neutral/None)
        Also adds:
            aspects_mentioned — comma-separated list of detected aspects
            absa_summary      — human-readable string like "price: Neg | staff: Pos"
        """
        logger.info(f"Running ABSA on {len(df)} tweets...")

        # Initialize columns for each aspect
        for aspect in self.aspects:
            df[f"absa_{aspect}"] = "Not Mentioned"

        aspects_mentioned_col = []
        absa_summary_col = []

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="ABSA"):
            text = row["clean_text"]
            results = self.analyze_text(text)

            detected_names = []
            summary_parts = []

            for res in results:
                aspect = res["aspect"]
                sentiment = res["sentiment"]
                df.at[idx, f"absa_{aspect}"] = sentiment
                detected_names.append(aspect)
                summary_parts.append(f"{aspect}: {sentiment[:3]}")

            aspects_mentioned_col.append(", ".join(detected_names) if detected_names else "None")
            absa_summary_col.append(" | ".join(summary_parts) if summary_parts else "No aspects detected")

        df["aspects_mentioned"] = aspects_mentioned_col
        df["absa_summary"] = absa_summary_col

        # Log which aspects are most complained about
        neg_counts = {}
        for aspect in self.aspects:
            col = f"absa_{aspect}"
            neg_counts[aspect] = (df[col] == "Negative").sum()

        most_complained = max(neg_counts, key=neg_counts.get)
        logger.info(f"Most complained aspect: {most_complained} ({neg_counts[most_complained]} negative mentions)")

        return df


# ── Lightweight Rule-Based ABSA (No Model Needed) ────────────────
# Use this version if ABSA model is too slow on your machine

class RuleBasedABSA:
    """
    Faster alternative: uses keyword matching + the overall
    tweet sentiment to assign aspect sentiment.

    Trade-off: Less accurate than the model-based approach,
    but runs instantly and needs no GPU.
    """

    def __init__(self, config: dict):
        self.aspects = config["models"]["absa"]["aspects"]

    def analyze_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Running rule-based ABSA (fast mode)...")

        for aspect in self.aspects:
            df[f"absa_{aspect}"] = "Not Mentioned"

        aspects_mentioned_col = []
        absa_summary_col = []

        for idx, row in df.iterrows():
            text = row["clean_text"].lower()
            overall_sentiment = row.get("sentiment", "Neutral")

            detected = []
            for aspect, keywords in ASPECT_KEYWORDS.items():
                if any(kw in text for kw in keywords):
                    df.at[idx, f"absa_{aspect}"] = overall_sentiment
                    detected.append(aspect)

            aspects_mentioned_col.append(", ".join(detected) if detected else "None")
            summary = " | ".join([f"{a}: {overall_sentiment[:3]}" for a in detected])
            absa_summary_col.append(summary if summary else "No aspects detected")

        df["aspects_mentioned"] = aspects_mentioned_col
        df["absa_summary"] = absa_summary_col
        return df


# ── Run as Script ─────────────────────────────
if __name__ == "__main__":
    import os

    config = load_config()
    in_path = os.path.join(config["paths"]["processed_data"], "with_emotions.csv")

    if not os.path.exists(in_path):
        print("ERROR: Run emotion_model.py first!")
        exit(1)

    df = pd.read_csv(in_path, parse_dates=["date"])
    logger.info(f"Loaded data: {df.shape}")

    # Use rule-based ABSA for speed — switch to AspectSentimentAnalyzer for accuracy
    absa = RuleBasedABSA(config)
    df = absa.analyze_dataframe(df)

    out_path = os.path.join(config["paths"]["processed_data"], "with_absa.csv")
    save_dataframe(df, out_path)
    print(f"\n✅ ABSA complete → {out_path}")
    print(df[["text", "sentiment", "aspects_mentioned", "absa_summary"]].head(10))
