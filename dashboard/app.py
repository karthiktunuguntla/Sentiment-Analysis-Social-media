# ─────────────────────────────────────────────
#  dashboard/app.py  —  SentimentLens v2
#  Advanced Sentiment Intelligence Dashboard
#  Run: streamlit run dashboard/app.py
# ─────────────────────────────────────────────

import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import io

from src.utils import load_config, load_processed_data, SENTIMENT_COLORS, EMOTION_COLORS
from src.forecasting import SentimentForecaster

# ══════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════
st.set_page_config(
    page_title="SentimentLens — Intelligence Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════
#  DESIGN SYSTEM
#  Palette: deep navy bg, cyan accent, amber warn
# ══════════════════════════════════════════════
CYAN    = "#00D4FF"
AMBER   = "#FFB347"
GREEN   = "#00E676"
RED     = "#FF4560"
PURPLE  = "#A78BFA"
NEUTRAL = "#94A3B8"
BG_DEEP = "#0A0E1A"
BG_CARD = "#111827"
BG_PANEL= "#1A2234"
BORDER  = "#1E293B"
TEXT_1  = "#F1F5F9"
TEXT_2  = "#94A3B8"

SENT_COLORS = {"Positive": GREEN, "Neutral": AMBER, "Negative": RED}
EMO_COLORS  = {
    "joy":      "#FFD700",
    "anger":    "#FF4560",
    "sadness":  "#60A5FA",
    "fear":     "#A78BFA",
    "surprise": "#00D4FF",
    "disgust":  "#4ADE80",
    "neutral":  "#94A3B8",
}

# ══════════════════════════════════════════════
#  GLOBAL CSS
# ══════════════════════════════════════════════
st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

  /* ── Base ── */
  html, body, .stApp {{
    background-color: {BG_DEEP} !important;
    font-family: 'Inter', sans-serif;
    color: {TEXT_1};
  }}

  /* ── Header banner ── */
  .dash-header {{
    background: linear-gradient(135deg, {BG_PANEL} 0%, #0D1B2E 100%);
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
  }}
  .dash-header::before {{
    content: '';
    position: absolute;
    top: -40px; left: -40px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, {CYAN}22 0%, transparent 70%);
    pointer-events: none;
  }}
  .dash-title {{
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.5px;
    color: {TEXT_1};
    margin: 0;
  }}
  .dash-title span {{ color: {CYAN}; }}
  .dash-subtitle {{
    font-size: 0.9rem;
    color: {TEXT_2};
    margin-top: 4px;
    font-weight: 400;
  }}
  .live-badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: {GREEN}18;
    border: 1px solid {GREEN}44;
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 0.75rem;
    font-weight: 600;
    color: {GREEN};
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.5px;
  }}
  .live-dot {{
    width: 7px; height: 7px;
    border-radius: 50%;
    background: {GREEN};
    animation: pulse 1.8s ease-in-out infinite;
  }}
  @keyframes pulse {{
    0%, 100% {{ opacity: 1; transform: scale(1); }}
    50%       {{ opacity: 0.4; transform: scale(0.7); }}
  }}

  /* ── KPI Cards ── */
  .kpi-row {{ display: flex; gap: 14px; margin-bottom: 24px; }}
  .kpi-card {{
    flex: 1;
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
  }}
  .kpi-card:hover {{ border-color: {CYAN}55; }}
  .kpi-accent {{
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 14px 14px 0 0;
  }}
  .kpi-label {{
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    color: {TEXT_2};
    margin-bottom: 8px;
  }}
  .kpi-value {{
    font-size: 1.9rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    color: {TEXT_1};
    line-height: 1;
  }}
  .kpi-delta {{
    font-size: 0.75rem;
    margin-top: 6px;
    color: {TEXT_2};
  }}
  .kpi-delta.pos {{ color: {GREEN}; }}
  .kpi-delta.neg {{ color: {RED}; }}

  /* ── Section Labels ── */
  .section-label {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    color: {TEXT_2};
    margin: 28px 0 14px 0;
  }}
  .section-label::after {{
    content: '';
    flex: 1;
    height: 1px;
    background: {BORDER};
  }}

  /* ── Chart containers ── */
  .chart-card {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 4px;
    margin-bottom: 16px;
  }}

  /* ── Insight cards ── */
  .insight-grid {{ display: flex; flex-direction: column; gap: 10px; }}
  .insight-item {{
    background: {BG_PANEL};
    border: 1px solid {BORDER};
    border-left: 3px solid {CYAN};
    border-radius: 10px;
    padding: 14px 16px;
    font-size: 0.88rem;
    color: {TEXT_1};
    line-height: 1.5;
  }}
  .insight-icon {{
    font-size: 1rem;
    margin-right: 8px;
  }}
  .insight-highlight {{ color: {CYAN}; font-weight: 600; }}

  /* ── Search bar ── */
  .stTextInput input {{
    background: {BG_PANEL} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 10px !important;
    color: {TEXT_1} !important;
    font-family: 'Inter', sans-serif !important;
  }}
  .stTextInput input:focus {{
    border-color: {CYAN} !important;
    box-shadow: 0 0 0 2px {CYAN}22 !important;
  }}

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {{
    background: {BG_CARD} !important;
    border-right: 1px solid {BORDER} !important;
  }}
  section[data-testid="stSidebar"] .stSelectbox label,
  section[data-testid="stSidebar"] .stMultiSelect label,
  section[data-testid="stSidebar"] p {{
    color: {TEXT_2} !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px !important;
    text-transform: uppercase !important;
  }}

  /* ── Button ── */
  .stButton > button {{
    background: linear-gradient(135deg, {CYAN}22, {CYAN}11) !important;
    border: 1px solid {CYAN}66 !important;
    color: {CYAN} !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px !important;
    padding: 10px 24px !important;
    transition: all 0.2s !important;
  }}
  .stButton > button:hover {{
    background: {CYAN}33 !important;
    border-color: {CYAN} !important;
    box-shadow: 0 0 16px {CYAN}44 !important;
  }}

  /* ── Dataframe ── */
  .stDataFrame {{ border-radius: 12px; overflow: hidden; }}

  /* ── Hide Streamlit chrome ── */
  #MainMenu, footer, header {{ visibility: hidden; }}
  .stDeployButton {{ display: none; }}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
#  DATA LOADERS (cached)
# ══════════════════════════════════════════════
@st.cache_data
def load_data():
    config = load_config()
    df = load_processed_data(config)
    return df, config

@st.cache_data
def run_forecast(df_json: str):
    config = load_config()
    df = pd.read_json(df_json)
    df["date"] = pd.to_datetime(df["date"])
    forecaster = SentimentForecaster(config)
    return forecaster.run(df)


# ══════════════════════════════════════════════
#  PLOTLY DARK TEMPLATE (shared)
# ══════════════════════════════════════════════
PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color=TEXT_1),
    margin=dict(t=44, b=24, l=24, r=24),
    hoverlabel=dict(
        bgcolor=BG_PANEL,
        bordercolor=BORDER,
        font=dict(family="Inter", size=13),
    ),
)


# ══════════════════════════════════════════════
#  CHART BUILDERS
# ══════════════════════════════════════════════

def chart_sentiment_donut(df):
    counts = df["sentiment"].value_counts()
    colors = [SENT_COLORS.get(s, NEUTRAL) for s in counts.index]

    fig = go.Figure(go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.65,
        marker=dict(colors=colors, line=dict(color=BG_DEEP, width=3)),
        textinfo="label+percent",
        textfont=dict(size=13, family="Inter"),
        hovertemplate="<b>%{label}</b><br>%{value:,} tweets<br>%{percent}<extra></extra>",
    ))
    total = len(df)
    pos_pct = (df["sentiment"] == "Positive").mean() * 100
    score_color = GREEN if pos_pct >= 40 else (AMBER if pos_pct >= 20 else RED)
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Sentiment Split", font=dict(size=14, color=TEXT_2)),
        height=320,
        showlegend=True,
        legend=dict(orientation="h", y=-0.08, font=dict(size=12)),
        annotations=[dict(
            text=f"<b>{pos_pct:.0f}%</b><br><span style='font-size:10px'>Positive</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=18, color=score_color, family="JetBrains Mono"),
            align="center",
        )],
    )
    return fig


def chart_emotion_radar(df):
    ecols = [c for c in df.columns if c.startswith("emotion_") and c != "emotion_neutral"]
    if not ecols:
        return go.Figure()

    means = df[ecols].mean()
    labels = [c.replace("emotion_", "").capitalize() for c in ecols]
    vals   = means.values.tolist() + [means.values[0]]
    theta  = labels + [labels[0]]

    fig = go.Figure(go.Scatterpolar(
        r=vals, theta=theta,
        fill="toself",
        fillcolor="rgba(0,212,255,0.09)",
        line=dict(color=CYAN, width=2.5),
        marker=dict(size=7, color=CYAN, symbol="circle"),
        hovertemplate="<b>%{theta}</b><br>Score: %{r:.3f}<extra></extra>",
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Emotion Profile", font=dict(size=14, color=TEXT_2)),
        height=320,
        polar=dict(
            bgcolor=BG_PANEL,
            radialaxis=dict(
                visible=True, range=[0, max(vals)*1.15],
                tickfont=dict(size=9, color=TEXT_2),
                gridcolor=BORDER, linecolor=BORDER,
            ),
            angularaxis=dict(
                tickfont=dict(size=11, color=TEXT_1),
                gridcolor=BORDER, linecolor=BORDER,
            ),
        ),
        showlegend=False,
    )
    return fig


def chart_timeline(df):
    dfp = df.copy()
    dfp["day"] = dfp["date"].dt.normalize()
    daily = dfp.groupby(["day", "sentiment"]).size().unstack(fill_value=0).reset_index()

    fig = go.Figure()
    for sent, color in SENT_COLORS.items():
        if sent in daily.columns:
            fig.add_trace(go.Scatter(
                x=daily["day"], y=daily[sent],
                name=sent,
                mode="lines",
                stackgroup="one",
                line=dict(color=color, width=0),
                fillcolor=color,
                hovertemplate=f"<b>{sent}</b><br>%{{x|%b %d}}<br>%{{y}} tweets<extra></extra>",
            ))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Daily Sentiment Volume — Stacked Area", font=dict(size=14, color=TEXT_2)),
        height=300,
        xaxis=dict(title="", gridcolor=BORDER, showline=False),
        yaxis=dict(title="Tweets / Day", gridcolor=BORDER, showline=False),
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.15, font=dict(size=12)),
    )
    return fig


def chart_emotion_bar(df):
    counts = df["dominant_emotion"].value_counts().reset_index()
    counts.columns = ["emotion", "count"]
    counts["pct"] = (counts["count"] / len(df) * 100).round(1)
    counts["color"] = counts["emotion"].map(lambda e: EMO_COLORS.get(e, NEUTRAL))
    counts = counts.sort_values("count", ascending=True)  # horizontal bar: largest on top

    fig = go.Figure(go.Bar(
        x=counts["count"],
        y=counts["emotion"].str.capitalize(),
        orientation="h",
        marker=dict(
            color=counts["color"].tolist(),
            line=dict(color="rgba(0,0,0,0)", width=0),
        ),
        text=[f"{p}%" for p in counts["pct"]],
        textposition="inside",
        textfont=dict(size=11, color=BG_DEEP, family="JetBrains Mono"),
        hovertemplate="<b>%{y}</b><br>%{x:,} tweets (%{text})<extra></extra>",
        width=0.65,
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Emotion Breakdown", font=dict(size=14, color=TEXT_2)),
        height=320,
        xaxis=dict(title="", gridcolor=BORDER, showline=False),
        yaxis=dict(title="", gridcolor="rgba(0,0,0,0)"),
        bargap=0.3,
    )
    return fig


def chart_aspect_heatmap(df, config):
    aspects = config["models"]["absa"]["aspects"]
    sentiments = ["Positive", "Neutral", "Negative"]

    z, text_vals = [], []
    for asp in aspects:
        col = f"absa_{asp}"
        if col in df.columns:
            counts = df[col].value_counts()
            row = [int(counts.get(s, 0)) for s in sentiments]
            total_row = sum(row) or 1
            z.append([v / total_row * 100 for v in row])      # % for color intensity
            text_vals.append([f"{v}" for v in row])           # raw count as label
        else:
            z.append([0, 0, 0])
            text_vals.append(["0", "0", "0"])

    colorscale = [
        [0.0,  BG_PANEL],
        [0.3,  "rgba(255,179,71,0.53)"],
        [0.65, "rgba(0,230,118,0.73)"],
        [1.0,  GREEN],
    ]

    fig = go.Figure(go.Heatmap(
        z=z,
        x=sentiments,
        y=[a.capitalize() for a in aspects],
        colorscale=colorscale,
        showscale=True,
        colorbar=dict(
            thickness=10, len=0.8,
            tickfont=dict(size=10, color=TEXT_2),
            title=dict(text="%", side="right", font=dict(size=10, color=TEXT_2)),
        ),
        text=text_vals,
        texttemplate="<b>%{text}</b>",
        textfont=dict(size=12, family="JetBrains Mono"),
        hovertemplate="<b>%{y} — %{x}</b><br>%{text} tweets<extra></extra>",
        xgap=3, ygap=3,
    ))
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Aspect vs Sentiment — Mention Counts", font=dict(size=14, color=TEXT_2)),
        height=340,
        xaxis=dict(side="top", tickfont=dict(size=12, color=TEXT_1)),
        yaxis=dict(tickfont=dict(size=12, color=TEXT_1)),
    )
    return fig


def chart_sentiment_score_dist(df):
    """Violin / strip chart — shows confidence distribution per sentiment."""
    if "sentiment_score" not in df.columns:
        return None

    fig = go.Figure()
    for sent, color in SENT_COLORS.items():
        sub = df[df["sentiment"] == sent]["sentiment_score"].dropna()
        if len(sub) == 0:
            continue
        FILL_ALPHA = {"Positive": "rgba(0,230,118,0.2)", "Neutral": "rgba(255,179,71,0.2)", "Negative": "rgba(255,69,96,0.2)"}
        fig.add_trace(go.Violin(
            y=sub,
            name=sent,
            box_visible=True,
            meanline_visible=True,
            fillcolor=FILL_ALPHA.get(sent, "rgba(148,163,184,0.2)"),
            line_color=color,
            points=False,
            hoverinfo="y+name",
        ))
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Model Confidence by Sentiment", font=dict(size=14, color=TEXT_2)),
        height=300,
        xaxis=dict(title="", gridcolor=BORDER),
        yaxis=dict(title="Confidence Score", gridcolor=BORDER, range=[0, 1]),
        violingap=0.3,
        showlegend=False,
    )
    return fig


def chart_airline_breakdown(df):
    """Grouped bar: each airline, colored by sentiment %."""
    if "airline" not in df.columns:
        return None

    counts = df.groupby(["airline", "sentiment"]).size().unstack(fill_value=0)
    totals = counts.sum(axis=1)
    pct    = (counts.div(totals, axis=0) * 100).round(1)

    fig = go.Figure()
    for sent, color in SENT_COLORS.items():
        if sent in pct.columns:
            fig.add_trace(go.Bar(
                name=sent,
                x=pct.index,
                y=pct[sent],
                marker_color=color,
                marker_line=dict(color="rgba(0,0,0,0)"),
                hovertemplate=f"<b>%{{x}}</b><br>{sent}: %{{y:.1f}}%<extra></extra>",
                width=0.55,
            ))

    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Sentiment % by Airline", font=dict(size=14, color=TEXT_2)),
        height=320,
        barmode="stack",
        xaxis=dict(title="", gridcolor=BORDER, tickangle=-20),
        yaxis=dict(title="% of Tweets", gridcolor=BORDER),
        legend=dict(orientation="h", y=-0.18, font=dict(size=12)),
    )
    return fig


def make_wordcloud_fig(df, sentiment):
    filtered = df[df["sentiment"] == sentiment]["clean_text"].dropna()
    text = " ".join(filtered.values)
    if len(text.strip()) < 30:
        return None

    palette = {"Positive": "Greens", "Negative": "Reds", "Neutral": "YlOrBr"}
    wc = WordCloud(
        width=700, height=320,
        background_color=BG_CARD,
        colormap=palette.get(sentiment, "Blues"),
        max_words=90,
        collocations=False,
        prefer_horizontal=0.85,
        margin=6,
    ).generate(text)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_CARD)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    color_map = {"Positive": GREEN, "Negative": RED, "Neutral": AMBER}
    ax.set_title(
        f"{sentiment} Sentiment — Top Words",
        color=color_map.get(sentiment, TEXT_2),
        fontsize=12, fontweight="bold", pad=8, family="DejaVu Sans",
    )
    fig.tight_layout(pad=0.4)
    return fig


def build_insights(df, config):
    items = []

    # 1. Overall
    vc = df["sentiment"].value_counts()
    top_s = vc.idxmax()
    top_p = vc.max() / len(df) * 100
    items.append({
        "icon": "📊",
        "text": f"<span class='insight-highlight'>{top_s}</span> is the dominant sentiment "
                f"at <span class='insight-highlight'>{top_p:.1f}%</span> of all {len(df):,} tweets analyzed."
    })

    # 2. Most negative airline
    if "airline" in df.columns:
        neg_rate = (
            df.groupby("airline")
              .apply(lambda x: (x["sentiment"] == "Negative").mean() * 100)
              .sort_values(ascending=False)
        )
        if len(neg_rate):
            worst = neg_rate.index[0]
            items.append({
                "icon": "✈️",
                "text": f"<span class='insight-highlight'>{worst}</span> has the highest negativity rate: "
                        f"<span class='insight-highlight'>{neg_rate.iloc[0]:.1f}%</span> of its tweets are negative."
            })

    # 3. Emotion
    if "dominant_emotion" in df.columns:
        top_emo = df["dominant_emotion"].value_counts().idxmax()
        top_emo_p = df["dominant_emotion"].value_counts().max() / len(df) * 100
        items.append({
            "icon": "🎭",
            "text": f"The most detected emotion is <span class='insight-highlight'>"
                    f"{top_emo.capitalize()}</span>, found in "
                    f"<span class='insight-highlight'>{top_emo_p:.1f}%</span> of tweets."
        })

    # 4. Worst day
    dfp = df.copy()
    dfp["day"] = dfp["date"].dt.normalize()
    daily_neg = dfp[dfp["sentiment"] == "Negative"].groupby("day").size()
    if len(daily_neg) > 0:
        worst_day = daily_neg.idxmax()
        items.append({
            "icon": "📉",
            "text": f"Peak negativity occurred on "
                    f"<span class='insight-highlight'>{worst_day.strftime('%B %d, %Y')}</span> "
                    f"with <span class='insight-highlight'>{daily_neg.max()}</span> negative tweets in one day."
        })

    # 5. Most complained aspect
    aspects = config["models"]["absa"]["aspects"]
    neg_c = {}
    for asp in aspects:
        col = f"absa_{asp}"
        if col in df.columns:
            neg_c[asp] = (df[col] == "Negative").sum()
    if neg_c:
        worst_asp = max(neg_c, key=neg_c.get)
        items.append({
            "icon": "🔍",
            "text": f"<span class='insight-highlight'>{worst_asp.capitalize()}</span> is the most complained-about "
                    f"topic with <span class='insight-highlight'>{neg_c[worst_asp]:,}</span> negative mentions."
        })

    return items


# ══════════════════════════════════════════════
#  KPI CARD HTML
# ══════════════════════════════════════════════
def kpi_card(label, value, delta=None, delta_pos=None, accent=CYAN):
    delta_html = ""
    if delta:
        css_class = "pos" if delta_pos else "neg"
        arrow = "▲" if delta_pos else "▼"
        delta_html = f'<div class="kpi-delta {css_class}">{arrow} {delta}</div>'

    return f"""
    <div class="kpi-card">
      <div class="kpi-accent" style="background:{accent};"></div>
      <div class="kpi-label">{label}</div>
      <div class="kpi-value">{value}</div>
      {delta_html}
    </div>
    """


# ══════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════
def main():

    # ── Load data ─────────────────────────────
    try:
        df, config = load_data()
    except FileNotFoundError:
        st.markdown(f"""
        <div style='background:{BG_CARD};border:1px solid {RED}44;border-radius:14px;
                    padding:28px;text-align:center;margin-top:60px;'>
          <div style='font-size:2rem;margin-bottom:12px;'>⚠️</div>
          <div style='font-size:1.1rem;font-weight:600;color:{RED};margin-bottom:8px;'>
            No Analysis Data Found
          </div>
          <div style='color:{TEXT_2};font-size:0.9rem;'>
            Run the pipeline first:<br>
            <code style='color:{CYAN};background:{BG_PANEL};padding:4px 10px;
                         border-radius:6px;margin-top:8px;display:inline-block;'>
              python src/data_collection.py --sample
            </code>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    # ── Sidebar ────────────────────────────────
    with st.sidebar:
        st.markdown(f"""
        <div style='padding:16px 0 8px 0;'>
          <div style='font-size:1.1rem;font-weight:700;color:{CYAN};
                      font-family:"JetBrains Mono";letter-spacing:-0.3px;'>
            🧠 SentimentLens
          </div>
          <div style='font-size:0.75rem;color:{TEXT_2};margin-top:2px;'>
            Intelligence Dashboard
          </div>
        </div>
        <hr style='border:none;border-top:1px solid {BORDER};margin:8px 0 20px 0;'>
        """, unsafe_allow_html=True)

        st.markdown(f"<div style='font-size:0.72rem;color:{TEXT_2};font-weight:700;"
                    f"letter-spacing:0.8px;text-transform:uppercase;margin-bottom:6px;'>"
                    f"Filters</div>", unsafe_allow_html=True)

        if "airline" in df.columns:
            airlines = ["All Airlines"] + sorted(df["airline"].dropna().unique().tolist())
            sel_airline = st.selectbox("Airline", airlines, label_visibility="collapsed")
            if sel_airline != "All Airlines":
                df = df[df["airline"] == sel_airline]

        if df["date"].notna().any():
            min_d, max_d = df["date"].min().date(), df["date"].max().date()
            dr = st.date_input("Date range", value=(min_d, max_d),
                               min_value=min_d, max_value=max_d)
            if len(dr) == 2:
                df = df[(df["date"].dt.date >= dr[0]) & (df["date"].dt.date <= dr[1])]

        sel_sent = st.multiselect(
            "Sentiments",
            ["Positive", "Neutral", "Negative"],
            default=["Positive", "Neutral", "Negative"],
            label_visibility="collapsed",
        )
        if sel_sent:
            df = df[df["sentiment"].isin(sel_sent)]

        st.markdown(f"""
        <hr style='border:none;border-top:1px solid {BORDER};margin:20px 0 12px 0;'>
        <div style='font-size:0.78rem;color:{TEXT_2};'>
          <span style='color:{CYAN};font-family:"JetBrains Mono";font-weight:600;'>
            {len(df):,}
          </span> tweets in view
        </div>
        """, unsafe_allow_html=True)

    # ── Header ─────────────────────────────────
    col_h1, col_h2 = st.columns([4, 1])
    with col_h1:
        st.markdown(f"""
        <div class="dash-header">
          <h1 class="dash-title">🧠 Sentiment<span>Lens</span></h1>
          <p class="dash-subtitle">
            Multi-Dimensional Social Media Intelligence System &nbsp;·&nbsp;
            Twitter Airline Sentiment Dataset
          </p>
        </div>
        """, unsafe_allow_html=True)
    with col_h2:
        st.markdown(f"""
        <div style='padding-top:28px;text-align:right;'>
          <span class="live-badge">
            <span class="live-dot"></span> ANALYSIS READY
          </span>
        </div>
        """, unsafe_allow_html=True)

    # ── KPI Row ────────────────────────────────
    total  = len(df)
    pos_p  = (df["sentiment"] == "Positive").mean() * 100
    neg_p  = (df["sentiment"] == "Negative").mean() * 100
    neu_p  = (df["sentiment"] == "Neutral").mean()  * 100
    top_emo= df["dominant_emotion"].value_counts().idxmax() if "dominant_emotion" in df.columns else "N/A"
    avg_sc = df["sentiment_score"].mean() if "sentiment_score" in df.columns else 0

    st.markdown(f"""
    <div class="kpi-row">
      {kpi_card("Total Tweets", f"{total:,}", accent=CYAN)}
      {kpi_card("Positive Rate", f"{pos_p:.1f}%",
                delta=f"{pos_p-50:.1f}% vs 50% baseline",
                delta_pos=(pos_p >= 50), accent=GREEN)}
      {kpi_card("Negative Rate", f"{neg_p:.1f}%",
                delta=f"Watch: high negativity" if neg_p > 40 else "Within normal range",
                delta_pos=(neg_p < 40), accent=RED)}
      {kpi_card("Neutral Rate", f"{neu_p:.1f}%", accent=AMBER)}
      {kpi_card("Top Emotion", top_emo.capitalize(), accent=PURPLE)}
      {kpi_card("Avg Confidence", f"{avg_sc:.2f}", accent=NEUTRAL)}
    </div>
    """, unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 1 — Sentiment & Emotion Overview
    # ══════════════════════════════════════════
    st.markdown(f'<div class="section-label">01 &nbsp; Sentiment & Emotion Overview</div>',
                unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_sentiment_donut(df), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_emotion_radar(df), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 2 — Timeline
    # ══════════════════════════════════════════
    st.markdown(f'<div class="section-label">02 &nbsp; Sentiment Over Time</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.plotly_chart(chart_timeline(df), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 3 — Deep Dive
    # ══════════════════════════════════════════
    st.markdown(f'<div class="section-label">03 &nbsp; Deep-Dive Analysis</div>',
                unsafe_allow_html=True)

    ca, cb = st.columns(2)
    with ca:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_emotion_bar(df), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with cb:
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.plotly_chart(chart_aspect_heatmap(df, config), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Confidence violin + airline breakdown
    cc, cd = st.columns(2)
    with cc:
        violin = chart_sentiment_score_dist(df)
        if violin:
            st.markdown('<div class="chart-card">', unsafe_allow_html=True)
            st.plotly_chart(violin, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    with cd:
        airline_chart = chart_airline_breakdown(df)
        if airline_chart:
            st.markdown('<div class="chart-card">', unsafe_allow_html=True)
            st.plotly_chart(airline_chart, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 4 — Word Clouds
    # ══════════════════════════════════════════
    st.markdown(f'<div class="section-label">04 &nbsp; Language Patterns — Word Clouds</div>',
                unsafe_allow_html=True)

    wc_cols = st.columns(3)
    for col, sent in zip(wc_cols, ["Positive", "Negative", "Neutral"]):
        with col:
            fig = make_wordcloud_fig(df, sent)
            if fig:
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.markdown(f"""
                <div style='background:{BG_CARD};border:1px dashed {BORDER};
                            border-radius:12px;padding:40px;text-align:center;
                            color:{TEXT_2};font-size:0.85rem;'>
                  Not enough {sent} tweets to render
                </div>
                """, unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 5 — Forecast
    # ══════════════════════════════════════════
    st.markdown(f'<div class="section-label">05 &nbsp; 14-Day Sentiment Forecast</div>',
                unsafe_allow_html=True)

    st.markdown(f"""
    <div style='background:{BG_PANEL};border:1px solid {BORDER};border-radius:12px;
                padding:16px 20px;margin-bottom:16px;font-size:0.85rem;color:{TEXT_2};'>
      Uses <span style='color:{CYAN};font-weight:600;'>Meta's Prophet</span> model
      to forecast future sentiment trends based on historical daily patterns.
      Click below to run the time-series forecast.
    </div>
    """, unsafe_allow_html=True)

    if st.button("▶ Run 14-Day Sentiment Forecast"):
        with st.spinner("Training Prophet model on historical sentiment data…"):
            try:
                results = run_forecast(df.to_json())
                st.markdown('<div class="chart-card">', unsafe_allow_html=True)
                st.plotly_chart(results["forecast_chart"], use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)
                if "calendar_chart" in results:
                    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
                    st.plotly_chart(results["calendar_chart"], use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Forecast error: {e}")

    # ══════════════════════════════════════════
    #  SECTION 6 — AI Insights
    # ══════════════════════════════════════════
    st.markdown(f'<div class="section-label">06 &nbsp; Auto-Generated Intelligence Report</div>',
                unsafe_allow_html=True)

    insights = build_insights(df, config)
    st.markdown('<div class="insight-grid">', unsafe_allow_html=True)
    for item in insights:
        st.markdown(f"""
        <div class="insight-item">
          <span class="insight-icon">{item['icon']}</span>{item['text']}
        </div>
        """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ══════════════════════════════════════════
    #  SECTION 7 — Tweet Explorer
    # ══════════════════════════════════════════
    st.markdown(f'<div class="section-label">07 &nbsp; Tweet Explorer</div>',
                unsafe_allow_html=True)

    search = st.text_input(
        "", placeholder="🔎  Search tweets by keyword, airline, or emotion…",
        label_visibility="collapsed"
    )
    disp = df.copy()
    if search:
        disp = disp[disp["text"].str.contains(search, case=False, na=False)]

    cols_show = [c for c in ["date", "airline", "text", "sentiment",
                              "sentiment_score", "dominant_emotion",
                              "aspects_mentioned"] if c in disp.columns]

    st.markdown(f"""
    <div style='font-size:0.78rem;color:{TEXT_2};margin-bottom:8px;'>
      Showing <span style='color:{CYAN};font-family:"JetBrains Mono";font-weight:600;'>
      {min(len(disp), 300):,}</span> of {len(disp):,} results
    </div>
    """, unsafe_allow_html=True)

    st.dataframe(
        disp[cols_show].head(300),
        use_container_width=True,
        height=420,
    )

    # ── Footer ─────────────────────────────────
    st.markdown(f"""
    <div style='text-align:center;color:{TEXT_2};font-size:0.78rem;
                padding:32px 0 16px 0;border-top:1px solid {BORDER};margin-top:40px;'>
      <span style='color:{CYAN};font-weight:600;font-family:"JetBrains Mono"'>SentimentLens</span>
      &nbsp;·&nbsp; Built with HuggingFace Transformers · Prophet · Streamlit · Plotly
      &nbsp;·&nbsp; Data: Twitter US Airline Sentiment (Kaggle)
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()