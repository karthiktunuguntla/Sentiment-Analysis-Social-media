# ─────────────────────────────────────────────
#  src/forecasting.py
#  Uses Meta's Prophet to forecast future sentiment trends
# ─────────────────────────────────────────────

import os
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from prophet import Prophet

from src.utils import get_logger, load_config, save_dataframe

logger = get_logger(__name__)


class SentimentForecaster:
    """
    Forecasts how sentiment will trend in the next N days.

    Why Prophet?
    - Handles missing dates automatically
    - Detects weekly/yearly seasonality
    - Shows confidence intervals (uncertainty bands)
    - Built by Meta for production use

    How we encode sentiment for forecasting:
    Positive = +1 | Neutral = 0 | Negative = -1
    We average these daily to get a "sentiment score" between -1 and +1
    Then we forecast that score into the future.
    """

    SENTIMENT_MAP = {"Positive": 1, "Neutral": 0, "Negative": -1}

    def __init__(self, config: dict):
        self.config = config["forecasting"]
        self.forecast_days = self.config["forecast_days"]

    def prepare_time_series(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Converts the tweet DataFrame into a daily time series.

        Prophet requires exactly two columns:
        - ds: date
        - y:  value to forecast

        We compute daily average sentiment score.
        """
        df = df.copy()
        df["sentiment_score_numeric"] = df["sentiment"].map(self.SENTIMENT_MAP)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()

        daily = (
            df.groupby("date")
            .agg(
                y=("sentiment_score_numeric", "mean"),
                tweet_count=("text", "count"),
                positive_pct=("sentiment", lambda x: (x == "Positive").mean() * 100),
                negative_pct=("sentiment", lambda x: (x == "Negative").mean() * 100),
            )
            .reset_index()
            .rename(columns={"date": "ds"})
        )

        logger.info(f"Time series prepared: {len(daily)} days of data")
        return daily

    def fit_and_forecast(self, daily_df: pd.DataFrame) -> tuple:
        """
        Trains Prophet on historical data and forecasts future sentiment.
        """
        logger.info(f"Fitting Prophet model to forecast {self.forecast_days} days ahead...")

        model = Prophet(
            changepoint_prior_scale=self.config["changepoint_prior_scale"],
            seasonality_mode=self.config["seasonality_mode"],
            yearly_seasonality=False,
            weekly_seasonality=True,
            daily_seasonality=False,
            interval_width=0.95,
        )

        if "tweet_count" in daily_df.columns:
            model.add_regressor("tweet_count")

        model.fit(daily_df[["ds", "y"] + (["tweet_count"] if "tweet_count" in daily_df.columns else [])])

        future = model.make_future_dataframe(periods=self.forecast_days)

        if "tweet_count" in daily_df.columns:
            avg_tweets = daily_df["tweet_count"].tail(7).mean()
            future["tweet_count"] = avg_tweets

        forecast = model.predict(future)

        logger.info("Forecast complete")
        return forecast, model

    def get_forecast_chart(self, daily_df: pd.DataFrame, forecast: pd.DataFrame) -> go.Figure:
        """
        Creates a Plotly chart showing historical sentiment and forecast.
        """
        fig = go.Figure()

        # Historical data points
        fig.add_trace(go.Scatter(
            x=daily_df["ds"],
            y=daily_df["y"],
            mode="markers",
            name="Historical Sentiment",
            marker=dict(color="#3498db", size=6, opacity=0.7),
        ))

        last_historical = daily_df["ds"].max()
        forecast_only = forecast[forecast["ds"] > last_historical]
        historical_forecast = forecast[forecast["ds"] <= last_historical]

        # Historical fitted line
        fig.add_trace(go.Scatter(
            x=historical_forecast["ds"],
            y=historical_forecast["yhat"],
            mode="lines",
            name="Fitted Trend",
            line=dict(color="#2ecc71", width=2),
        ))

        # Future forecast line
        fig.add_trace(go.Scatter(
            x=forecast_only["ds"],
            y=forecast_only["yhat"],
            mode="lines",
            name=f"Forecast ({self.forecast_days} days)",
            line=dict(color="#e74c3c", width=2, dash="dash"),
        ))

        # Confidence interval shading
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast_only["ds"], forecast_only["ds"][::-1]]),
            y=pd.concat([forecast_only["yhat_upper"], forecast_only["yhat_lower"][::-1]]),
            fill="toself",
            fillcolor="rgba(231, 76, 60, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="95% Confidence Interval",
        ))

        # FIX: Use add_shape instead of add_vline (pandas timestamp compatible)
        fig.add_shape(
            type="line",
            x0=str(last_historical),
            x1=str(last_historical),
            y0=0,
            y1=1,
            yref="paper",
            line=dict(color="#f39c12", dash="dot", width=2)
        )

        # Add annotation separately
        fig.add_annotation(
            x=str(last_historical),
            y=1,
            yref="paper",
            text="Forecast starts here",
            showarrow=False,
            yanchor="bottom",
            font=dict(color="#f39c12")
        )

        fig.update_layout(
            title="Sentiment Trend Forecast",
            xaxis_title="Date",
            yaxis_title="Sentiment Score (-1 Negative to +1 Positive)",
            template="plotly_dark",
            height=500,
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )

        return fig

    def get_sentiment_calendar(self, daily_df: pd.DataFrame) -> go.Figure:
        """
        Heatmap calendar showing sentiment by day.
        Like a GitHub contribution graph but for sentiment.
        """
        daily_df = daily_df.copy()
        daily_df["week"] = daily_df["ds"].dt.isocalendar().week.astype(int)
        daily_df["day_of_week"] = daily_df["ds"].dt.dayofweek

        fig = go.Figure(go.Heatmap(
            x=daily_df["week"],
            y=daily_df["day_of_week"],
            z=daily_df["y"],
            colorscale=[
                [0.0, "#e74c3c"],
                [0.5, "#f39c12"],
                [1.0, "#2ecc71"],
            ],
            zmin=-1, zmax=1,
            text=daily_df["ds"].dt.strftime("%b %d"),
            hovertemplate="Date: %{text}<br>Sentiment: %{z:.2f}<extra></extra>",
            colorbar=dict(title="Sentiment"),
        ))

        fig.update_layout(
            title="Sentiment Calendar Heatmap",
            yaxis=dict(
                tickvals=[0, 1, 2, 3, 4, 5, 6],
                ticktext=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
            ),
            xaxis_title="Week of Year",
            template="plotly_dark",
            height=350,
        )

        return fig

    def run(self, df: pd.DataFrame) -> dict:
        """
        Full forecasting pipeline.
        """
        daily_df = self.prepare_time_series(df)
        forecast, model = self.fit_and_forecast(daily_df)

        forecast_chart = self.get_forecast_chart(daily_df, forecast)
        calendar_chart = self.get_sentiment_calendar(daily_df)

        config = load_config()
        out_path = os.path.join(config["paths"]["processed_data"], "forecast.csv")
        save_dataframe(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]], out_path)

        return {
            "daily_df": daily_df,
            "forecast": forecast,
            "forecast_chart": forecast_chart,
            "calendar_chart": calendar_chart,
        }


# ── Run as Script ─────────────────────────────
if __name__ == "__main__":
    config = load_config()
    in_path = os.path.join(config["paths"]["processed_data"], "final_analyzed.csv")

    if not os.path.exists(in_path):
        print("ERROR: Run data_collection.py (full pipeline) first!")
        exit(1)

    df = pd.read_csv(in_path, parse_dates=["date"])
    forecaster = SentimentForecaster(config)
    results = forecaster.run(df)

    chart_path = os.path.join(config["paths"]["charts"], "forecast.html")
    results["forecast_chart"].write_html(chart_path)
    print(f"\nForecast chart saved to {chart_path}")
    print(results["forecast"].tail(14)[["ds", "yhat", "yhat_lower", "yhat_upper"]])