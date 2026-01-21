import yfinance as yf
import requests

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
    import json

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
    Give a simple recommendation in plain English.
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
                full_response += content
            except Exception as e:
                print("⚠️ Error parsing line:", line)
                continue

    return full_response

# ---- MAIN LOGIC ----
if __name__ == "__main__":
    symbol = input("Enter stock symbol (e.g., AAPL, TSLA): ").upper()
    risk = input("Investor risk type (Low / Medium / High): ").capitalize()

    stock_summary = get_stock_summary(symbol)
    advice = ask_llama_for_advice(stock_summary, risk)

    print("\n📈 Investment Advice from LLaMA 3:\n")
    print(advice)
