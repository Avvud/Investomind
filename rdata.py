import streamlit as st
import yfinance as yf
import datetime
import requests
import json
import time

# ---- FUNCTION TO FETCH STOCK DATA ----
def get_stock_summary(symbol):
    stock = yf.Ticker(symbol)
    info = stock.info
    return {
        "symbol": symbol,
        "current_price": info.get("currentPrice"),
        "market_cap": info.get("marketCap"),
        "sector": info.get("sector"),
        "beta": info.get("beta"),
        "trailingPE": info.get("trailingPE"),
        "forwardPE": info.get("forwardPE"),
        "dividendYield": info.get("dividendYield"),
    }

# ---- FUNCTION TO CALL OLLAMA (LLaMA 3) ----
def ask_llama_for_advice(summary, risk_attitude, investment_time, investment_amount):
    risk_description = (
        "Very Low" if risk_attitude <= 2 else
        "Low" if risk_attitude <= 4 else
        "Moderate" if risk_attitude <= 6 else
        "High" if risk_attitude <= 8 else
        "Very High"
    )
    
    prompt = f"""
    You are a financial advisor. Analyze the following stock for an investor with:
    - Risk attitude: {risk_description} (scale: {risk_attitude}/10)
    - Investment time horizon: {investment_time} years
    - Investment amount: ${investment_amount}
    Stock data: {summary}
    
    Provide:
    1. Current price and key metrics
    2. Recent news highlights
    3. Analyst sentiment
    4. Dividend and earnings information
    5. A clear recommendation (Buy/Hold/Sell) with reasoning
    6. Risks to consider

    Support mutual fund or institutional holding data and recent news if asked.
    """
    
    response = requests.post(
        "http://localhost:11434/api/chat",
        headers={"Content-Type": "application/json"},
        data=json.dumps({
            "model": "llama3",
            "messages": [
                {"role": "system", "content": "You are a financial investment advisor."},
                {"role": "user", "content": prompt}
            ],
            "stream": True
        }),
        stream=True
    )

    full_response = ""
    for line in response.iter_lines():
        if line:
            try:
                json_line = json.loads(line.decode("utf-8"))
                content = json_line.get("message", {}).get("content", "")
                yield content
                time.sleep(0.02)
            except Exception:
                continue
    return full_response

# ---- STREAMLIT UI ----
st.set_page_config(page_title="📈 Stock Market Advisor", layout="wide")
st.markdown("<h1 style='text-align: center; color: #2E86C1;'>💡 LLaMA-Powered Stock Advisor</h1>", unsafe_allow_html=True)

with st.sidebar:
    st.header("🔎 Stock Analysis Tool")
    ticker = st.text_input("Enter Stock Ticker (e.g. AAPL, GOOGL, TSLA)")
    investment_time = st.number_input("Investment Horizon (Years)", min_value=1, max_value=50, value=5)
    investment_amount = st.number_input("Investment Amount ($)", min_value=1000, step=500, value=10000)
    risk_attitude = st.slider("Risk Attitude (1 = Very Conservative, 10 = Very Aggressive)", 1, 10, 5)

if ticker:
    try:
        stock_data = yf.download(ticker, period="1y")  # fixed 1-year data

        if not stock_data.empty and 'Close' in stock_data.columns:
            st.subheader(f"📌 {ticker.upper()} Stock Price Data")
            st.dataframe(stock_data.tail(), use_container_width=True)

            st.subheader("📉 Closing Price Over Time")
            st.line_chart(stock_data['Close'])

            latest_price = float(stock_data['Close'].iloc[-1])
            previous_price = float(stock_data['Close'].iloc[-2]) if len(stock_data['Close']) > 1 else latest_price
            price_change = latest_price - previous_price
            percent_change = (price_change / previous_price) * 100 if previous_price != 0 else 0
            emoji = "🔺" if percent_change > 0 else "🔻" if percent_change < 0 else "➖"

            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            col1.metric("Latest Close Price", f"${latest_price:.2f}", f"{price_change:+.2f}")
            col2.metric("Percentage Change", f"{percent_change:.2f}%", emoji)
            col3.metric("Investment Duration", f"{investment_time} years", f"${investment_amount}")
            st.markdown("---")

            with st.spinner("🧠 Getting financial advice from LLaMA..."):
                summary = get_stock_summary(ticker)
                st.subheader("🧾 Investment Recommendation")
                placeholder = st.empty()
                streamed_text = ""

                for chunk in ask_llama_for_advice(summary, risk_attitude, investment_time, investment_amount):
                    streamed_text += chunk
                    placeholder.markdown(f"<div style='white-space: pre-wrap; font-family: monospace'>{streamed_text}</div>", unsafe_allow_html=True)
        else:
            st.warning("⚠ No data found. Check ticker symbol.")
    except Exception as e:
        st.error(f"❌ Error fetching data: {e}")
 