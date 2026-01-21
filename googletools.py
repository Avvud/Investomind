import yfinance as yf
from datetime import date
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
import pandas as pd
import os

# Set your Gemini API key (make sure this is set securely)
os.environ["GOOGLE_API_KEY"] = "AIzaSyC7O0DDHWFLW-qieQtjbkAWsygnx5ISJcM"

# --- Tools ---
@tool
def get_stock_summary(ticker: str) -> dict:
    """
    Get a quick stock summary including current price, market cap, sector,
    beta, PE ratios, and dividend yield.
    """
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
        }
    except Exception as e:
        return {"error": f"Failed to get stock summary for {ticker}: {str(e)}"}

@tool
def company_information(ticker: str) -> dict:
    """Get company info like address, industry, officers, etc."""
    try:
        ticker_obj = yf.Ticker(ticker)
        info = ticker_obj.get_info()
        return {k: v for k, v in info.items() if v}
    except Exception as e:
        return {"error": f"Failed to fetch company info for {ticker}: {str(e)}"}

@tool
def last_dividend_and_earnings_date(ticker: str) -> dict:
    """Get last dividend and earnings dates."""
    try:
        ticker_obj = yf.Ticker(ticker)
        dividends = ticker_obj.dividends
        last_dividend_date = dividends.index[-1].strftime("%Y-%m-%d") if not dividends.empty else "No dividend data"
        calendar = ticker_obj.calendar
        earnings_date = calendar.get("Earnings Date", "No earnings date available") if calendar else "No earnings data"
        return {
            "last_dividend_date": last_dividend_date,
            "earnings_date": earnings_date
        }
    except Exception as e:
        return {"error": f"Failed to fetch dividend/earnings data for {ticker}: {str(e)}"}

@tool
def summary_of_mutual_fund_holders(ticker: str) -> list:
    """Get top mutual fund holders."""
    try:
        ticker_obj = yf.Ticker(ticker)
        holders = ticker_obj.get_mutualfund_holders()
        return holders.to_dict(orient="records") if not holders.empty else []
    except Exception as e:
        return [{"error": f"Failed to fetch mutual fund holders for {ticker}: {str(e)}"}]

@tool
def summary_of_institutional_holders(ticker: str) -> list:
    """Get top institutional holders."""
    try:
        ticker_obj = yf.Ticker(ticker)
        holders = ticker_obj.get_institutional_holders()
        return holders.to_dict(orient="records") if not holders.empty else []
    except Exception as e:
        return [{"error": f"Failed to fetch institutional holders for {ticker}: {str(e)}"}]

@tool
def stock_grade_upgrades_downgrades(ticker: str) -> list:
    """Get stock grade changes (up/down) for the current year."""
    try:
        ticker_obj = yf.Ticker(ticker)
        curr_year = date.today().year
        df = ticker_obj.get_upgrades_downgrades()
        if df is not None and not df.empty:
            df = df[df.index > f"{curr_year}-01-01"]
            df = df[df["Action"].isin(["up", "down"])]
            return df.to_dict(orient="records")
        return []
    except Exception as e:
        return [{"error": f"Failed to fetch upgrades/downgrades for {ticker}: {str(e)}"}]
    

@tool
def stock_splits_history(ticker: str) -> dict:
    """Get historical stock splits."""
    try:
        ticker_obj = yf.Ticker(ticker)
        splits = ticker_obj.splits
        return splits.to_dict() if not splits.empty else {}
    except Exception as e:
        return {"error": f"Failed to fetch stock splits for {ticker}: {str(e)}"}

@tool
def stock_news(ticker: str) -> list:
    """Get latest news for stock."""
    try:
        ticker_obj = yf.Ticker(ticker)
        news = ticker_obj.get_news()
        return news if news else []
    except Exception as e:
        return [{"error": f"Failed to fetch news for {ticker}: {str(e)}"}]

# --- Tool List ---
tools = [
    get_stock_summary,
    company_information,
    last_dividend_and_earnings_date,
    summary_of_mutual_fund_holders,
    summary_of_institutional_holders,
    stock_grade_upgrades_downgrades,
    stock_splits_history,
    stock_news
]


# Initialize Gemini model
llm = ChatGoogleGenerativeAI(model="models/gemini-1.5-pro", temperature=0)
llm = llm.bind_tools(tools)  # Bind tool calling

# --- Prompt Template ---
prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are a financial advisor with access to stock market data tools. Use the provided tools to answer queries accurately and concisely. If a tool fails or data is unavailable, explain the issue clearly and suggest alternatives if applicable. Only use the tools when necessary to answer the question.
    """),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad")
])

# --- Create Agent ---
finance_agent = create_tool_calling_agent(llm, tools, prompt)
finance_agent_executor = AgentExecutor(agent=finance_agent, tools=tools, verbose=True)

# --- Run Query ---
qresponse = finance_agent_executor.invoke({
    "input": "current price of T. Rowe Price Blue Chip Growth",
    "agent_scratchpad": []
})
print(qresponse["output"])

