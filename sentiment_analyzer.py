#!/usr/bin/env python3

"""
Market Sentiment Summarizer

Reads a CSV of headlines with columns:
  ticker,date,headline

Then, for a chosen ticker and date range, it:
  - Filters relevant headlines
  - Sends them to the OpenAI API
  - Asks for an overall sentiment classification + explanation
"""

import os
import pandas as pd
from datetime import datetime
from openai import OpenAI


MODEL_NAME = "gpt-4.1-mini"  # or another model you prefer


def load_headlines(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Headlines file not found: {csv_path}")
    df = pd.read_csv(csv_path)
    # Basic normalization
    df["date"] = pd.to_datetime(df["date"])
    df["ticker"] = df["ticker"].str.upper()
    return df


def filter_headlines(df: pd.DataFrame, ticker: str, start: str, end: str) -> pd.DataFrame:
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)
    mask = (
        (df["ticker"] == ticker.upper()) &
        (df["date"] >= start_dt) &
        (df["date"] <= end_dt)
    )
    return df[mask].sort_values("date")


def build_sentiment_prompt(ticker: str, start: str, end: str, rows: pd.DataFrame) -> str:
    if rows.empty:
        return f"""
There are no headlines available for {ticker} between {start} and {end}.
Explain that no sentiment can be derived due to missing data.
"""

    lines = "\n".join(
        f"- {r.date.date()}: {r.headline}"
        for r in rows.itertuples()
    )

    return f"""
You are a financial sentiment analyst.

Here are news headlines about {ticker} between {start} and {end}:

{lines}

Your tasks:

1. Give an overall sentiment for {ticker} in this period:
   Choose ONE of: Strongly Positive, Positive, Neutral, Negative, Strongly Negative.

2. Explain your choice in 3–5 bullet points, referring to the headlines.

3. If sentiment clearly shifts during the period (e.g., starts positive and turns negative),
   describe that shift briefly.

4. Do NOT give explicit buy/sell/hold recommendations. Focus only on sentiment.
"""


def main():
    csv_path = "data/headlines.csv"  # adjust if you put it elsewhere
    df = load_headlines(csv_path)

    print("=== Market Sentiment Summarizer ===")
    ticker = input("Enter ticker (e.g., META, AAPL): ").strip().upper()
    start = input("Enter START date (YYYY-MM-DD): ").strip()
    end = input("Enter END date (YYYY-MM-DD): ").strip()

    # Filter relevant headlines
    rows = filter_headlines(df, ticker, start, end)

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    prompt = build_sentiment_prompt(ticker, start, end, rows)

    print("\nCalling OpenAI API to analyze sentiment...\n")

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are a neutral financial sentiment analyst.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    )

    content = response.choices[0].message.content
    print(content)

    # Save output
    os.makedirs("output", exist_ok=True)
    out_path = f"output/sentiment_{ticker}_{start}_to_{end}.md".replace(":", "-")
    with open(out_path, "w") as f:
        f.write(content)

    print(f"\nSaved sentiment report to {out_path}")


if __name__ == "__main__":
    main()
