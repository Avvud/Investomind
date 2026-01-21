import streamlit as st
import yfinance as yf
import plotly.graph_objs as go
import matplotlib.pyplot as plt
import seaborn as sns
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from datetime import date
import pandas as pd
st.set_page_config(page_title="📈 Gemini Stock Advisor", layout="centered")  # <-- Move this here, only ONCE
# --- Tools ---
@tool
def company_information(ticker: str) -> dict:
    """Get company info like address, industry, officers, etc."""
    try:
        ticker_obj = yf.Ticker(ticker)
        info = ticker_obj.get_info()
        return {k: v for k, v in info.items() if v}
    except Exception as e:
        return {"error": str(e)}

@tool
def last_dividend_and_earnings_date(ticker: str) -> dict:
    """Get last dividend and earnings dates."""
    try:
        ticker_obj = yf.Ticker(ticker)
        dividends = ticker_obj.dividends
        last_dividend_date = dividends.index[-1].strftime("%Y-%m-%d") if not dividends.empty else "No dividend data"
        calendar = ticker_obj.calendar
        earnings_date = calendar.get("Earnings Date", "No earnings date available") if calendar is not None else "No earnings data"
        return {
            "last_dividend_date": last_dividend_date,
            "earnings_date": earnings_date
        }
    except Exception as e:
        return {"error": str(e)}

@tool
def summary_of_mutual_fund_holders(ticker: str) -> list:
    """Get top mutual fund holders."""
    try:
        holders = yf.Ticker(ticker).get_mutualfund_holders()
        return holders.to_dict(orient="records") if not holders.empty else []
    except Exception as e:
        return [{"error": str(e)}]

@tool
def summary_of_institutional_holders(ticker: str) -> list:
    """Get top institutional holders."""
    try:
        holders = yf.Ticker(ticker).get_institutional_holders()
        return holders.to_dict(orient="records") if not holders.empty else []
    except Exception as e:
        return [{"error": str(e)}]

@tool
def stock_grade_upgrades_downgrades(ticker: str) -> list:
    """Get stock grade changes (up/down) for the current year."""
    try:
        df = yf.Ticker(ticker).get_upgrades_downgrades()
        if df is not None and not df.empty:
            curr_year = date.today().year
            df = df[df.index > f"{curr_year}-01-01"]
            df = df[df["Action"].isin(["up", "down"])]
            return df.to_dict(orient="records")
        return []
    except Exception as e:
        return [{"error": str(e)}]

@tool
def stock_splits_history(ticker: str) -> dict:
    """Get stock splits history."""
    try:
        splits = yf.Ticker(ticker).splits
        return splits.to_dict() if not splits.empty else {}
    except Exception as e:
        return {"error": str(e)}

@tool
def stock_news(ticker: str) -> list:
    """Get recent news about the stock."""
    try:
        news = yf.Ticker(ticker).get_news()
        return news if news else []
    except Exception as e:
        return [{"error": str(e)}]

tools = [
    company_information,
    last_dividend_and_earnings_date,
    summary_of_mutual_fund_holders,
    summary_of_institutional_holders,
    stock_grade_upgrades_downgrades,
    stock_splits_history,
    stock_news
]

# --- LLM and Agent Setup ---
llm = ChatOllama(model="llama3.1:8b")
llm.bind_tools(tools)

prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a financial advisor with access to stock market data tools. Use the provided tools to answer queries accurately and concisely. If a tool fails or data is unavailable, explain the issue clearly and suggest alternatives if applicable. Only use the tools when necessary to answer the question.
   if any stock is mentioned get the recent news about the stock and use that particalar stock for graph analysis"""),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])


st.sidebar.title("Navigation")
pages = {
    "Home": "home",
    "Page 1": "page1",
    "Page 2": "page2"
}

# Let the user choose the page
page = st.sidebar.radio("Go to", pages.keys())

# Display the selected page content
if page == "Home":
    st.title("Home Page")
    st.write("Welcome to the stock Reccommendation page!")
elif page == "Page 1":
    st.title("Recommendation Page")
# --- Streamlit UI ---
    st.title("📊 Gemini Stock Advisor with Analysis")
    agent = create_tool_calling_agent(llm, tools, prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    intext=st.text_input("Enter your query about stocks:" )
    qresponse = executor.invoke({
        "input":intext,
        "agent_scratchpad": []
    })

    st.write(qresponse["output"])
elif page == "Page 2":
    st.title("Stock Analysis Page")
    st.write("This is Page 2.")
    st.markdown("Ask about a stock for detailed analysis or enter a ticker below.")
    st.divider()

    ticker = st.text_input("🔍 Enter Stock Ticker (e.g., AAPL, MSFT)" )

    def get_stock_summary(ticker: str):
        
        try:
            info = yf.Ticker(ticker).get_info()
            return {
                "current_price": info.get("currentPrice"),
                "market_cap": info.get("marketCap"),
                "trailingPE": info.get("trailingPE"),
                "forwardPE": info.get("forwardPE"),
                "dividendYield": info.get("dividendYield"),
                "beta": info.get("beta"),
                "52_week_high": info.get("fiftyTwoWeekHigh"),
                "52_week_low": info.get("fiftyTwoWeekLow")
            }
        except Exception as e:
            return {"error": str(e)}

    if ticker:
        try:
            ticker = ticker.upper()
            st.subheader(f"💡 Deep Stock Analysis for {ticker}")

            deep_analysis_query = f"""
            Perform a deep financial analysis of {ticker}.
            Include the following:
            1. Current price and key metrics
            2. Recent news highlights
            3. Analyst sentiment
            4. Dividend and earnings information
            5. A clear recommendation (Buy/Hold/Sell) with reasoning
            6. Any risks to consider
            """
            agent = create_tool_calling_agent(llm, tools, prompt)
            executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
            response = executor.invoke({
                "input": deep_analysis_query,
                "agent_scratchpad": []
            })

            st.write(response["output"])

            stock_info = get_stock_summary(ticker)
            if "error" not in stock_info:
                st.subheader(f"📊 Basic Stock Summary for {ticker}:")
                for key, label in [
                    ("current_price", "Current Price"),
                    ("market_cap", "Market Cap"),
                    ("trailingPE", "PE Ratio (Trailing)"),
                    ("forwardPE", "PE Ratio (Forward)"),
                    ("dividendYield", "Dividend Yield"),
                    ("beta", "Beta"),
                    ("52_week_high", "52 Week High"),
                    ("52_week_low", "52 Week Low"),
                ]:
                    if stock_info.get(key) is not None:
                        st.write(f"*{label}*: {stock_info[key]}")

                stock = yf.Ticker(ticker)
                hist = stock.history(period="6mo")

                # Candlestick Chart
                st.subheader(f"📈 Candlestick Chart for {ticker}")
                fig_candle = go.Figure(data=[go.Candlestick(
                    x=hist.index,
                    open=hist['Open'],
                    high=hist['High'],
                    low=hist['Low'],
                    close=hist['Close'],
                    increasing_line_color='green',
                    decreasing_line_color='red'
                )])
                fig_candle.update_layout(title=f"{ticker} - Candlestick Chart", xaxis_title="Date", yaxis_title="Price (USD)")
                st.plotly_chart(fig_candle)

                # Volume Chart
                st.subheader(f"📉 Volume Chart for {ticker}")
                fig_volume = go.Figure(data=[go.Bar(
                    x=hist.index,
                    y=hist['Volume'],
                    marker_color='rgba(255, 99, 71, 0.6)'
                )])
                fig_volume.update_layout(title=f"{ticker} - Volume Over Time", xaxis_title="Date", yaxis_title="Volume")
                st.plotly_chart(fig_volume)
                # Radar Chart (Snowflake Graph)
                st.subheader(f"❄️ Snowflake Chart of Key Metrics for {ticker}")

                from math import pi
                import matplotlib.pyplot as plt

                metrics = {
                    "PE Ratio (Trailing)": stock_info.get("trailingPE", 0),
                    "PE Ratio (Forward)": stock_info.get("forwardPE", 0),
                    "Dividend Yield": stock_info.get("dividendYield", 0),
                    "Beta": stock_info.get("beta", 0),
                    "52W High": stock_info.get("52_week_high", 0),
                    "52W Low": stock_info.get("52_week_low", 0),
                }

                # Normalize values for fair radar chart display
                values = list(metrics.values())
                max_value = max(v for v in values if v is not None and v != 0)
                values = [v / max_value if v else 0 for v in values]

                labels = list(metrics.keys())
                values += values[:1]  # Repeat first to close radar chart
                angles = [n / float(len(labels)) * 2 * pi for n in range(len(labels))]
                angles += angles[:1]

                fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
                ax.plot(angles, values, linewidth=2, linestyle='solid')
                ax.fill(angles, values, alpha=0.4)
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels(labels)
                st.pyplot(fig)

                # RSI Chart
                st.subheader(f"📊 Relative Strength Index (RSI) for {ticker}")
                delta = hist['Close'].diff()
                gain = delta.where(delta > 0, 0)
                loss = -delta.where(delta < 0, 0)
                avg_gain = gain.rolling(window=14, min_periods=1).mean()
                avg_loss = loss.rolling(window=14, min_periods=1).mean()
                rs = avg_gain / avg_loss
                rsi = 100 - (100 / (1 + rs))
                fig_rsi = go.Figure([go.Scatter(x=hist.index, y=rsi, mode='lines', name="RSI", line=dict(color='blue'))])
                fig_rsi.update_layout(title=f"{ticker} - RSI", xaxis_title="Date", yaxis_title="RSI")
                st.plotly_chart(fig_rsi)

                # Boxplot of Stock Returns
                st.subheader(f"📊 Boxplot of Stock Returns for {ticker}")
                daily_returns = hist['Close'].pct_change() * 100
                fig_box = plt.figure(figsize=(8, 6))
                sns.boxplot(y=daily_returns, color='lightblue')
                plt.title(f"Boxplot of Daily Returns for {ticker}")
                plt.ylabel('Daily Returns (%)')
                st.pyplot(fig_box)

            else:
                st.error(f"Error fetching stock data: {stock_info['error']}")

        except Exception as e:
            st.error(f"Failed to fetch or render data for {ticker}: {str(e)}")
