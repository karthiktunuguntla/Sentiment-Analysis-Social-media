# ─────────────────────────────────────────────
#  src/preprocessing.py
#  Cleans raw tweet text so AI models can understand it better
# ─────────────────────────────────────────────

import re
import string
import nltk
import emoji
import contractions
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from src.utils import get_logger, load_config, save_dataframe

# Download required NLTK data (only runs once)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("punkt", quiet=True)

logger = get_logger(__name__)


class TextPreprocessor:
    """
    A complete text cleaning pipeline for social media text.

    What it does step by step:
    1. Expand contractions (don't → do not)
    2. Convert emojis to text (:smile: → smile)
    3. Remove URLs (https://... → removed)
    4. Remove @mentions
    5. Remove numbers
    6. Remove punctuation
    7. Lowercase everything
    8. Remove stopwords (the, is, at...)
    9. Lemmatize words (running → run, flies → fly)
    """

    def __init__(self, config: dict):
        self.config = config["preprocessing"]
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

        # Keep these words even though they're "stopwords"
        # because they carry sentiment meaning
        sentiment_words = {"not", "no", "never", "nor", "but", "very", "too"}
        self.stop_words -= sentiment_words

    # ── Individual Cleaning Steps ─────────────

    def expand_contractions(self, text: str) -> str:
        """don't → do not | can't → cannot"""
        try:
            return contractions.fix(text)
        except Exception:
            return text

    def handle_emojis(self, text: str) -> str:
        """
        Converts emojis to their text description.
        😊 → :smiling_face:  →  smiling face
        """
        mode = self.config.get("handle_emojis", "convert")
        if mode == "convert":
            text = emoji.demojize(text, delimiters=(" ", " "))
            text = re.sub(r":[a-z_]+:", lambda m: m.group().replace(":", "").replace("_", " "), text)
        elif mode == "remove":
            text = emoji.replace_emoji(text, replace="")
        return text

    def remove_urls(self, text: str) -> str:
        """Removes http/https links"""
        return re.sub(r"http\S+|www\S+", "", text)

    def remove_mentions(self, text: str) -> str:
        """Removes @username mentions"""
        return re.sub(r"@\w+", "", text)

    def remove_hashtags(self, text: str) -> str:
        """Removes # symbol but keeps the word (optional based on config)"""
        if self.config.get("remove_hashtags", False):
            return re.sub(r"#\w+", "", text)
        return re.sub(r"#", "", text)  # Keep the word, remove #

    def remove_numbers(self, text: str) -> str:
        return re.sub(r"\d+", "", text)

    def remove_punctuation(self, text: str) -> str:
        return text.translate(str.maketrans("", "", string.punctuation))

    def remove_extra_spaces(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def to_lowercase(self, text: str) -> str:
        return text.lower()

    def remove_stopwords(self, text: str) -> str:
        words = text.split()
        return " ".join([w for w in words if w not in self.stop_words])

    def lemmatize(self, text: str) -> str:
        """Reduces words to their root form: running → run"""
        words = text.split()
        return " ".join([self.lemmatizer.lemmatize(w) for w in words])

    # ── Full Pipeline ─────────────────────────

    def clean(self, text: str) -> str:
        """
        Runs all cleaning steps in the correct order.
        This is the main function — pass raw text, get clean text back.
        """
        if not isinstance(text, str) or len(text.strip()) == 0:
            return ""

        text = self.expand_contractions(text)
        text = self.handle_emojis(text)

        if self.config.get("remove_urls", True):
            text = self.remove_urls(text)

        if self.config.get("remove_mentions", True):
            text = self.remove_mentions(text)

        text = self.remove_hashtags(text)
        text = self.remove_numbers(text)
        text = self.remove_punctuation(text)
        text = self.to_lowercase(text)

        if self.config.get("remove_stopwords", True):
            text = self.remove_stopwords(text)

        if self.config.get("lemmatize", True):
            text = self.lemmatize(text)

        text = self.remove_extra_spaces(text)
        return text

    def process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies cleaning to an entire DataFrame column.
        Adds a new 'clean_text' column alongside the original 'text'.
        """
        config = load_config()
        text_col = config["dataset"]["text_column"]
        min_len = self.config.get("min_text_length", 5)

        logger.info(f"Preprocessing {len(df)} tweets...")

        df = df.copy()
        df["clean_text"] = df[text_col].apply(self.clean)

        # Drop rows where cleaned text is too short to be meaningful
        before = len(df)
        df = df[df["clean_text"].str.len() >= min_len].reset_index(drop=True)
        logger.info(f"Removed {before - len(df)} rows with text too short after cleaning")
        logger.info(f"Preprocessing complete. {len(df)} tweets ready.")

        return df


# ── Run as Script ─────────────────────────────
if __name__ == "__main__":
    import os

    config = load_config()
    raw_path = os.path.join(config["paths"]["raw_data"], config["dataset"]["filename"])

    if not os.path.exists(raw_path):
        print(f"ERROR: Dataset not found at {raw_path}")
        print("Please download it from Kaggle and place it in data/raw/")
        exit(1)

    # Load raw data
    df = pd.read_csv(raw_path)
    logger.info(f"Loaded raw data: {df.shape}")

    # Select only needed columns
    needed = [
        config["dataset"]["text_column"],
        config["dataset"]["label_column"],
        config["dataset"]["date_column"],
        config["dataset"]["airline_column"],
    ]
    df = df[[col for col in needed if col in df.columns]]

    # Rename date column for consistency
    df = df.rename(columns={config["dataset"]["date_column"]: "date"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    # Preprocess
    preprocessor = TextPreprocessor(config)
    df = preprocessor.process_dataframe(df)

    # Save
    out_path = os.path.join(config["paths"]["processed_data"], "preprocessed.csv")
    save_dataframe(df, out_path)
    print(f"\n✅ Preprocessed data saved to: {out_path}")
