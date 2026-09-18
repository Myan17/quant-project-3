> **Archived — this project now lives in [quant-toolkit](https://github.com/Myan17/quant-toolkit).**
> Its code and full commit history are preserved there under
> [`legacy/quant-project-3`](https://github.com/Myan17/quant-toolkit/tree/main/legacy/quant-project-3).
> The rebuilt library adds tests, a walk-forward backtest, and fixes to the
> Sortino calculation and to weight/ticker alignment.

# Project 3 — Efficient Frontier + AI Portfolio Analysis + Live News Sentiment

This project extends earlier quant portfolio tools by adding AI interpretation and news-driven sentiment analysis. It gives you a full workflow that:

- Builds efficient frontiers (risk vs return)
- Finds max-Sharpe and min-volatility portfolios
- Generates AI-written portfolio explanations
- Fetches live news headlines for any stock
- Uses AI to summarize sentiment and key market events
- Combines quant analytics + market sentiment for richer insight

------------------------------------------------------------

## Features

1. Efficient Frontier (Modern Portfolio Theory)
- Downloads historical prices
- Computes returns and covariance matrix
- Generates random portfolios
- Plots the efficient frontier with max-Sharpe and min-vol points highlighted

Outputs include:
- output/ef_results.json
- output/efficient_frontier_plot.png

------------------------------------------------------------

2. AI Portfolio Report using OpenAI API
Reads ef_results.json and produces a simple human explanation of:
- Why certain portfolios are optimal
- How risk and return differ
- Which traders fit each portfolio type

Run it with:
python ai_portfolio_report.py

Requires:
OPENAI_API_KEY environment variable

------------------------------------------------------------

3. Live News Sentiment Analysis
Fetches real market headlines for a given ticker and uses AI to:
- Summarize market sentiment (positive, neutral, negative)
- Highlight major price-moving events
- Detect sentiment shifts

Run it with:
python live_news_sentiment.py

Requires:
OPENAI_API_KEY
NEWS_API_KEY

------------------------------------------------------------

## Project Structure (text-only, no code fences)

project3/
    efficient_frontier.py
    ai_portfolio_report.py
    live_news_sentiment.py
    data/
        headlines.csv (optional if using live API)
    output/
        ef_results.json
        ai_portfolio_report.md
        sentiment files
    requirements.txt
    README.md

------------------------------------------------------------


## Setup Instructions

1. Create virtual environment and install requirements:

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

------------------------------------------------------------

2. Add environment variables:

Add to ~/.zshrc:

export OPENAI_API_KEY="your-openai-key"
export NEWS_API_KEY="your-newsapi-key"

Reload your shell:

source ~/.zshrc

------------------------------------------------------------

3. Run Efficient Frontier analysis:

python efficient_frontier.py

------------------------------------------------------------

4. Generate AI-written portfolio interpretation:

python ai_portfolio_report.py

This produces output/ai_portfolio_report.md

------------------------------------------------------------

5. Run live news sentiment analysis:

python live_news_sentiment.py

This produces sentiment_<ticker>_<date>.md

------------------------------------------------------------

## Why This Project Matters

- Modern Portfolio Theory provides mathematically optimal allocations.
- AI explains complex risk/return concepts in simple language.
- Market sentiment adds real-world behavioral insight.
- Together, they form a personal quantitative research assistant.

------------------------------------------------------------

## Future Enhancements

- Combine all analysis into a single final report
- Add backtesting and risk overlays
- Add factor analysis (beta, momentum, volatility factors)
- Deploy to a Streamlit web dashboard

------------------------------------------------------------

License: MIT
