#!/usr/bin/env python3

"""
AI Portfolio Explainer

Reads the JSON output from efficient_frontier.py and uses the
OpenAI Chat Completions API to generate a human-friendly report
explaining the max-Sharpe and min-vol portfolios.
"""

import json
import os
from openai import OpenAI

MODEL_NAME = "gpt-4.1-mini"   # cheaper; you can use gpt-4.1 or gpt-5.1 if you want

def load_results(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find {path}. Run efficient_frontier.py first."
        )
    with open(path, "r") as f:
        return json.load(f)


def build_prompt(data: dict) -> str:
    return f"""
You are a quantitative finance assistant. Explain these efficient frontier results
to a non-expert trader using simple language, but stay accurate.

Data (JSON):
{json.dumps(data, indent=2)}

Tasks:

1. In 4–6 bullet points, explain:
   - What the max-Sharpe portfolio is
   - What the min-volatility portfolio is
   - How they differ in terms of return, risk, and Sharpe ratio.

2. For each of the two portfolios, describe:
   - Which tickers are heavily weighted
   - What kind of trader might prefer this portfolio (e.g., aggressive growth, cautious, etc.)

3. Do NOT give direct investment advice or tell the user what to buy.
   Focus on education and interpretation only.
"""


def main():
    # 1. Load results from efficient_frontier
    data = load_results("output/ef_results.json")

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    prompt = build_prompt(data)

    print("Calling OpenAI API to generate portfolio explanation...\n")

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful quantitative finance explainer.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    )

    content = response.choices[0].message.content
    print(content)

    # Optional: save to markdown
    os.makedirs("output", exist_ok=True)
    with open("output/ai_portfolio_report.md", "w") as f:
        f.write(content)

    print("\nSaved AI report to output/ai_portfolio_report.md")


if __name__ == "__main__":
    main()
