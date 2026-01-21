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
def ask_llama_for_advice(summary, risk_profile):
    prompt = f"""
You are a financial advisor. Analyze the following stock for a {risk_profile}-risk investor.
    Stock data: {summary}
    provide current stock price 
        Please provide:
    1. Current price and key metrics
    2. Recent news highlights
    3. Analyst sentiment
    4. Dividend and earnings information
    5. A clear recommendation (Buy/Hold/Sell) with reasoning
    6. Any risks to consider
    show all the similar news to the relavent stocks if asked 
    Get comprehensive company information if asked 
    Get dividend and earnings information if asked 
    if asked about mutal funds Get mutual fund holders information
    Get institutional holders information if asked 
    Get analyst recommendations and upgrades/downgrades if asked 
    Get recent news about the stock if stock is mentioned   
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
                time.sleep(0.02)  # <--- tiny delay to allow Streamlit to re-render
            except Exception:
                continue

    return full_response

# ---- STREAMLIT UI ----
st.set_page_config(page_title="📈 Stock Market Advisor", layout="wide")
st.markdown("<h1 style='text-align: center; color: #2E86C1;'>💡 LLaMA-Powered Stock Advisor</h1>", unsafe_allow_html=True)

with st.sidebar:
    st.header("🔎 Stock Analysis Tool")
    ticker = st.text_input("Enter Stock Ticker (e.g. AAPL, GOOGL, TSLA)", "AAPL")
    risk = st.selectbox("Select Investor Risk Profile", ["Low", "Medium", "High"], index=1)
    start_date = st.date_input("Start Date", datetime.date(2023, 1, 1))
    end_date = st.date_input("End Date", datetime.date.today())

if ticker:
    try:
        stock_data = yf.download(ticker, start=start_date, end=end_date)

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
            col3.metric("Date Range", f"{start_date}", f"to {end_date}")
            st.markdown("---")

            # Fetch stock summary & get LLaMA response
            with st.spinner("🧠 Getting financial advice from Investogpt..."):
                summary = get_stock_summary(ticker)
                st.subheader("🧾 Investment Recommendation")
                placeholder = st.empty()
                streamed_text = ""

                for chunk in ask_llama_for_advice(summary, risk):
                    streamed_text += chunk
                    placeholder.markdown(f"<div style='white-space: pre-wrap; font-family: monospace'>{streamed_text}</div>", unsafe_allow_html=True)

        else:
            st.warning("⚠ No data found. Check ticker symbol and date range.")
    except Exception as e:
        st.error(f"❌ Error fetching data: {e}")
