import streamlit as st
import yfinance as yf
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor

# --- SETUP ---
os.environ["GOOGLE_API_KEY"] = "AIzaSyBQSHxorFwAjN1acbHzINGR28kXWNeSwxw"  # Set your Gemini API key here

# --- LangChain Tools ---
@tool
def get_stock_summary(ticker: str) -> dict:
    """Get basic stock summary information like price, market cap, PE ratio, etc."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            "symbol": ticker,
            "current_price": info.get("currentPrice"),
            "market_cap": info.get("marketCap"),
            "sector": info.get("sector"),
            "beta": info.get("beta"),
            "trailingPE": info.get("trailingPE"),
            "forwardPE": info.get("forwardPE"),
            "dividendYield": info.get("dividendYield"),
            "previous_close": info.get("previousClose"),
            "52_week_high": info.get("fiftyTwoWeekHigh"),
            "52_week_low": info.get("fiftyTwoWeekLow")
        }
    except Exception as e:
        return {"error": str(e)}

tools = [get_stock_summary]
llm = ChatGoogleGenerativeAI(model="models/gemini-1.5-pro", temperature=0)
llm = llm.bind_tools(tools)

# --- Prompt Setup ---
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a financial advisor using Gemini + yfinance tools to help users with market data."),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])

agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=False)

# --- Streamlit UI ---
st.set_page_config(page_title="📈 Gemini Stock Advisor", layout="centered")
st.title("📊 Gemini Stock Advisor with Analysis")
st.markdown("Ask about a stock for detailed analysis or enter a ticker below.")

st.divider()
ticker = st.text_input("🔍 Enter Stock Ticker (e.g., AAPL, MSFT)", "AAPL")

if ticker:
    try:
        ticker = ticker.upper()
        st.subheader(f"💡 Deep Stock Analysis for {ticker}")

        # Example deep analysis query for Gemini
        deep_analysis_query = f"""
        Perform a deep financial analysis of {ticker}.
        Include the following:
        1. Overview of the stock's performance over the last 6 months.
        2. Key financial metrics like PE ratio, dividend yield, and market cap.
        3. Risk analysis: beta, 52-week high/low.
        4. Any major events or recent news that could affect stock price.
        5. Investment recommendation based on current market conditions and risk profile.
        """

        response = executor.invoke({
            "input": deep_analysis_query,
            "agent_scratchpad": []
        })

        analysis = response["output"]
        st.write(analysis)

        # Fetching stock summary and showing basic info
        stock_info = get_stock_summary(ticker)
        if "error" not in stock_info:
            st.subheader(f"📊 Basic Stock Summary for {ticker}:")
            st.write(f"*Current Price*: ${stock_info['current_price']}")
            st.write(f"*Market Cap*: {stock_info['market_cap']}")
            st.write(f"*PE Ratio (Trailing)*: {stock_info['trailingPE']}")
            st.write(f"*PE Ratio (Forward)*: {stock_info['forwardPE']}")
            st.write(f"*Dividend Yield*: {stock_info['dividendYield']}")
            st.write(f"*Beta*: {stock_info['beta']}")
            st.write(f"*52 Week High*: ${stock_info['52_week_high']}")
            st.write(f"*52 Week Low*: ${stock_info['52_week_low']}")

            # --- Fetching stock data ---
            stock = yf.Ticker(ticker)
            hist = stock.history(period="6mo")
            
            # --- Candlestick Chart ---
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

            # --- Volume Chart ---
            st.subheader(f"📉 Volume Chart for {ticker}")
            fig_volume = go.Figure(data=[go.Bar(
                x=hist.index,
                y=hist['Volume'],
                marker_color='rgba(255, 99, 71, 0.6)'
            )])
            fig_volume.update_layout(title=f"{ticker} - Volume Over Time", xaxis_title="Date", yaxis_title="Volume")
            st.plotly_chart(fig_volume)

            # --- RSI (Relative Strength Index) ---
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

            # --- Boxplot for Stock Returns ---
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