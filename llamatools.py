import yfinance as yf
import requests
import json
from datetime import datetime
import pandas as pd

# ---- TOOL FUNCTIONS ----
def company_information(symbol):
    """Get comprehensive company information"""
    stock = yf.Ticker(symbol)
    info = stock.info
    return {
        "name": info.get("longName"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "employees": info.get("fullTimeEmployees"),
        "description": info.get("longBusinessSummary"),
        "website": info.get("website"),
        "country": info.get("country")
    }

def last_dividend_and_earnings_date(symbol):
    """Get dividend and earnings information"""
    stock = yf.Ticker(symbol)
    dividends = stock.dividends
    last_div = dividends.tail(1).iloc[0] if not dividends.empty else None
    
    earnings = stock.earnings
    last_earnings = earnings.tail(1).iloc[0] if not earnings.empty else None
    
    return {
        "last_dividend": {
            "amount": last_div,
            "date": dividends.tail(1).index[0].strftime('%Y-%m-%d') if last_div else None
        },
        "last_earnings": {
            "date": earnings.tail(1).index[0].strftime('%Y-%m-%d') if not earnings.empty else None,
            "revenue": last_earnings['Revenue'] if last_earnings else None,
            "earnings": last_earnings['Earnings'] if last_earnings else None
        }
    }

def stock_splits_history(symbol):
    """Get historical stock splits"""
    stock = yf.Ticker(symbol)
    splits = stock.splits
    if splits.empty:
        return {"splits": "No stock splits found"}
    return {
        "splits": [{"date": date.strftime('%Y-%m-%d'), "ratio": ratio} 
                  for date, ratio in splits.items()]
    }

def summary_of_mutual_fund_holders(symbol):
    """Get mutual fund holders information"""
    stock = yf.Ticker(symbol)
    mf_holders = stock.mutualfund_holders
    if mf_holders is None or mf_holders.empty:
        return {"mutual_fund_holders": "No data available"}
    return {
        "top_holders": mf_holders.head(5).to_dict('records')
    }

def summary_of_institutional_holders(symbol):
    """Get institutional holders information"""
    stock = yf.Ticker(symbol)
    inst_holders = stock.institutional_holders
    if inst_holders is None or inst_holders.empty:
        return {"institutional_holders": "No data available"}
    return {
        "top_institutional_holders": inst_holders.head(5).to_dict('records')
    }

def stock_grade_upgrades_downgrades(symbol):
    """Get analyst recommendations and upgrades/downgrades"""
    stock = yf.Ticker(symbol)
    recommendations = stock.recommendations
    if recommendations is None or recommendations.empty:
        return {"recommendations": "No recent recommendations"}
    
    # Get most recent recommendations
    recent_recs = recommendations.sort_index(ascending=False).head(5)
    return {
        "recent_recommendations": recent_recs.to_dict('records')
    }

def stock_news(symbol):
    """Get recent news about the stock"""
    stock = yf.Ticker(symbol)
    news = stock.news
    if not news:
        return {"news": "No recent news"}
    return {
        "recent_news": [
            {
                "title": item['title'],
                "publisher": item['publisher'],
                "link": item['link'],
                "date": datetime.fromtimestamp(item['providerPublishTime']).strftime('%Y-%m-%d')
            } 
            for item in news[:5]  # Get top 5 news items
        ]
    }

def get_stock_price(symbol, period='1d'):
    """Get historical stock prices"""
    stock = yf.Ticker(symbol)
    hist = stock.history(period=period)
    if hist.empty:
        return {"price_data": "No data available"}
    return {
        "price_data": hist.to_dict('records')
    }

# ---- MAIN STOCK ANALYSIS FUNCTION ----
def analyze_stock(symbol, tools=None):
    """Run analysis using specified tools"""
    if tools is None:
        tools = [
            "company_information",
            "last_dividend_and_earnings_date",
            "stock_splits_history",
            "summary_of_mutual_fund_holders",
            "summary_of_institutional_holders",
            "stock_grade_upgrades_downgrades",
            "stock_news",
            "get_stock_price"
        ]
        
    
    results = {}
    
    # Map tool names to functions
    tool_functions = {
        "company_information": company_information,
        "last_dividend_and_earnings_date": last_dividend_and_earnings_date,
        "stock_splits_history": stock_splits_history,
        "summary_of_mutual_fund_holders": summary_of_mutual_fund_holders,
        "summary_of_institutional_holders": summary_of_institutional_holders,
        "stock_grade_upgrades_downgrades": stock_grade_upgrades_downgrades,
        "stock_news": stock_news,
        "get_stock_price": get_stock_price
    }
    
    for tool in tools:
        if tool in tool_functions:
            try:
                results[tool] = tool_functions[tool](symbol)
            except Exception as e:
                results[tool] = f"Error fetching {tool}: {str(e)}"
    
    return results

# ---- ENHANCED LLAMA ADVICE FUNCTION ----
def ask_llama_for_advice(stock_data, risk_profile):
    """Get investment advice from LLaMA with all the collected data"""
    prompt = f"""
    You are a financial advisor analyzing {stock_data.get('company_information', {}).get('name', 'a stock')} 
    (Symbol: {stock_data.get('symbol', 'N/A')}) for a {risk_profile}-risk investor.
    
    Here's the comprehensive data:
    {json.dumps(stock_data, indent=2)}
    
    Please provide:
    1. Current price and key metrics
    2. Recent news highlights
    3. Analyst sentiment
    4. Dividend and earnings information
    5. A clear recommendation (Buy/Hold/Sell) with reasoning
    6. Any risks to consider
    
    Format your response clearly for an investor.
    """

    response = requests.post(
        "http://localhost:11434/api/chat",
        headers={"Content-Type": "application/json"},
        data=json.dumps({
            "model": "llama3",
            "messages": [
                {"role": "system", "content": "You are a professional financial investment advisor."},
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
                full_response += content
            except Exception as e:
                print("⚠️ Error parsing line:", line)
                continue

    return full_response

# ---- MAIN EXECUTION ----
if __name__ == "__main__":
    symbol = input("Enter stock symbol (e.g., AAPL, TSLA): ").upper()
    risk = input("Investor risk type (Low/Medium/High): ").capitalize()
    
    print(f"\n🔍 Analyzing {symbol}...")
    
    # Get all available data
    stock_data = analyze_stock(symbol)
    stock_data['symbol'] = symbol  # Add symbol to the data
    
    # Get AI advice
    print("\n🤖 Consulting AI advisor...")
    advice = ask_llama_for_advice(stock_data, risk)
    
    # Display results
    print("\n📈 Comprehensive Stock Analysis Report")
    print("="*50)
    print(f"\nSymbol: {symbol}")
    print(f"Company: {stock_data.get('company_information', {}).get('name', 'N/A')}")
    print(f"Sector: {stock_data.get('company_information', {}).get('sector', 'N/A')}")
    
    # Display current price if available
    price_data = stock_data.get('get_stock_price', {}).get('price_data', [{}])
    if price_data and isinstance(price_data, list):
        latest_price = price_data[-1].get('Close', 'N/A')
        print(f"\n💵 Current Price: ${latest_price:.2f}" if isinstance(latest_price, float) else f"💵 Current Price: {latest_price}")
    
    print("\n📝 AI Investment Advice:")
    print("="*50)
    print(advice)
    
    # Option to save full report
    save = input("\nWould you like to save the full report? (y/n): ").lower()
    if save == 'y':
        filename = f"{symbol}_analysis_{datetime.now().strftime('%Y%m%d')}.json"
        with open(filename, 'w') as f:
            json.dump({"analysis": stock_data, "advice": advice}, f, indent=2)
        print(f"✅ Report saved as {filename}")