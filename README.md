# SentimentLens

A social media sentiment analysis project that analyzes tweets to understand how people feel — not just positive or negative, but *which topics* they're angry about, *what emotions* they're expressing, and *where sentiment is headed* in the next 2 weeks.

Built during my Data Analytics internship using real Twitter data (US Airlines dataset, 14,000+ tweets).

---

## What it does

Most sentiment analysis projects just label text as positive or negative. This one goes deeper:

- **Sentiment classification** — uses RoBERTa (a transformer model trained on 124M tweets) instead of basic rule-based tools
- **Emotion detection** — detects 7 emotions per tweet: joy, anger, sadness, fear, surprise, disgust, neutral
- **Aspect-based analysis** — figures out *what* people are complaining about (delay? luggage? staff? price?)
- **Trend forecasting** — uses Meta's Prophet to predict sentiment for the next 14 days
- **Interactive dashboard** — everything is visualized in a Streamlit app with filters, charts, and a tweet search

---

## Dashboard screenshots

*(Add your screenshots here)*

---

## How to run it

**1. Clone and install**
```bash
git clone https://github.com/YOUR_USERNAME/SentimentLens.git
cd SentimentLens
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

**2. Get the dataset**

Download `Tweets.csv` from [this Kaggle page](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) and place it in `data/raw/`.

**3. Run the analysis pipeline**
```bash
python src/data_collection.py --sample
```
This takes about 10 minutes the first time (it downloads the AI models). After that it's fast.

**4. Open the dashboard**
```bash
streamlit run dashboard/app.py
```
Goes to `http://localhost:8501` in your browser.

---

## Project structure

```
SentimentLens/
├── data/
│   ├── raw/              ← put Tweets.csv here
│   └── processed/        ← pipeline saves results here
├── src/
│   ├── data_collection.py   ← run this first
│   ├── preprocessing.py     ← cleans the tweet text
│   ├── sentiment_model.py   ← RoBERTa sentiment classifier
│   ├── emotion_model.py     ← detects emotions
│   ├── absa.py              ← aspect-based analysis
│   ├── forecasting.py       ← Prophet forecasting
│   └── utils.py             ← shared helpers
├── dashboard/
│   └── app.py            ← Streamlit dashboard
├── outputs/              ← charts and reports saved here
├── config.yaml           ← change settings here
└── requirements.txt
```

---

## What the dashboard shows

1. **KPI cards** — total tweets, positive %, negative %, top emotion, confidence score
2. **Sentiment donut chart** — overall split between positive, neutral, negative
3. **Emotion radar** — which emotions dominate across all tweets
4. **Sentiment over time** — how tweet sentiment changed day by day
5. **Emotion breakdown** — bar chart of all 7 emotions
6. **Aspect heatmap** — which topics (delay, price, staff...) are positive or negative
7. **Model confidence** — how sure the AI was about each prediction
8. **Airline comparison** — sentiment breakdown for each airline
9. **Word clouds** — most common words in positive vs negative tweets
10. **14-day forecast** — predicted sentiment trend using Prophet
11. **AI insights** — auto-generated findings like worst day, most complained topic
12. **Tweet explorer** — search and browse all tweets with their analysis

---

## Models used

| What for | Model |
|----------|-------|
| Sentiment | cardiffnlp/twitter-roberta-base-sentiment |
| Emotions | j-hartmann/emotion-english-distilroberta-base |
| Aspect analysis | facebook/bart-large-mnli (zero-shot) |
| Forecasting | Meta Prophet |

All models download automatically from HuggingFace on first run.

---

## Tech used

Python, HuggingFace Transformers, Streamlit, Plotly, Meta Prophet, spaCy, NLTK, Pandas, WordCloud, Matplotlib

---

## Key findings from the data

- 46% of airline tweets are negative — people mostly complain, not compliment
- **Delay** is the #1 complaint with 313 negative mentions
- **US Airways** has the highest negativity rate at 55.6%
- Peak negativity was February 22, 2015 with 243 negative tweets in one day
- Most common emotion is **sadness**, not anger (surprising!)