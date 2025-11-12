import yfinance as yf
import feedparser
from datetime import datetime
import time
import ollama  # LLM

# --- STOCK CATEGORIES ----------------------------------

TECH_STOCKS = {
    "AAPL": "Apple Inc.",
    "GOOGL": "Alphabet Inc. (Google)",
    "MSFT": "Microsoft Corporation",
    "AMZN": "Amazon.com Inc.",
    "META": "Meta Platforms Inc. (Facebook)",
    "NVDA": "NVIDIA Corporation",
    "TSLA": "Tesla Inc."
}

FINANCE_STOCKS = {
    "JPM": "JPMorgan Chase & Co.",
    "BAC": "Bank of America Corporation",
    "WFC": "Wells Fargo & Company",
    "GS": "Goldman Sachs Group Inc.",
    "MS": "Morgan Stanley",
    "C": "Citigroup Inc."
}

HEALTHCARE_STOCKS = {
    "JNJ": "Johnson & Johnson",
    "PFE": "Pfizer Inc.",
    "UNH": "UnitedHealth Group Inc.",
    "ABBV": "AbbVie Inc.",
    "BMY": "Bristol Myers Squibb Company",
    "MRK": "Merck & Co. Inc."
}

CONSUMER_STOCKS = {
    "KO": "The Coca-Cola Company",
    "PG": "Procter & Gamble Company",
    "WMT": "Walmart Inc.",
    "HD": "The Home Depot Inc.",
    "MCD": "McDonald's Corporation",
    "NKE": "Nike Inc."
}

ENERGY_STOCKS = {
    "XOM": "Exxon Mobil Corporation",
    "CVX": "Chevron Corporation",
    "COP": "ConocoPhillips",
    "EOG": "EOG Resources Inc.",
    "SLB": "Schlumberger Limited"
}

ALL_STOCKS = {
    **TECH_STOCKS,
    **FINANCE_STOCKS,
    **HEALTHCARE_STOCKS,
    **CONSUMER_STOCKS,
    **ENERGY_STOCKS
}

# --- AGENT 1: NEWS FETCHER ----------------------

class FreeNewsInfoExplorer:
    def get_company_news(self, company_name: str) -> str:
        try:
            feed_url = f"https://news.google.com/rss/search?q={company_name}+stock&hl=en&gl=US"
            feed = feedparser.parse(feed_url)
            news_summary = f"Latest news for {company_name}:\n"
            for entry in feed.entries[:3]: # Get top 3 headlines
                title = getattr(entry, "title", "").strip()
                if title:
                    news_summary += f"- {title}\n"
            if news_summary.strip().endswith(":"):
                news_summary += "- No recent news found."
            return news_summary
        except Exception:
            return f"Latest news about {company_name}:\n- No recent news found."

# --- AGENT 2: DATA FETCHER ----------------------

class FreeDataExplorer:
    def get_company_financials(self, symbol: str) -> dict:
        try:
            ticker = yf.Ticker(symbol)
            info = getattr(ticker, "info", {}) or {}
            financials = getattr(ticker, "financials", None)

            data = {
                "info": {
                    "market_cap": info.get("marketCap"),
                    "pe_ratio": info.get("trailingPE"),
                    "sector": info.get("sector"),
                    "industry": info.get("industry"),
                    "profit_margin": info.get("profitMargins"),
                    "revenue_growth": info.get("revenueGrowth"),
                },
                "income_statements": {}
            }

            if financials is not None and hasattr(financials, "empty") and not financials.empty:
                try:
                    latest_col = financials.columns[0]
                    def get_val(row_name):
                        return float(financials.loc[row_name, latest_col]) if row_name in financials.index else None
                    data["income_statements"] = {
                        "total_revenue": get_val("Total Revenue"),
                        "net_income": get_val("Net Income"),
                        "operating_income": get_val("Operating Income"),
                        "year": str(getattr(latest_col, "year", latest_col)),
                    }
                except Exception:
                    pass
            return data
        except Exception as e:
            return {"error": f"Data fetch error: {str(e)}"}

# --- AGENT 3: GENERATIVE ANALYST -----

class FreeAnalyst:
    """
    This agent is now a Generative agent.
    It takes the RETRIEVED data and uses it to AUGMENT a prompt.
    It then asks a *local* OLLAMA model to GENERATE the analysis. (RAG)
    """
    def __init__(self, model_name="llama3"): # local LLM Model
        self.model_name = model_name
        print(f"GenerativeAnalyst initialized with local model: {self.model_name}")
        print("Ensure Ollama is running and you have pulled the model (e.g., 'ollama run llama3')")

    def _format_data_for_prompt(self, news: str, financials: dict) -> str:
        """Helper function to create the 'Context' block for the prompt."""
        
        company_info = financials.get("info", {}) or {}
        fin_data = financials.get("income_statements", {}) or {}

        def fmt_money(value):
            try:
                if value is None: return "N/A"
                return f"${float(value):,.0f}"
            except Exception: return "N/A"

        def fmt_pct(value):
            try:
                if value is None: return "N/A"
                return f"{float(value):.2%}"
            except Exception: return "N/A"

        # Clean, markdown-formatted string of retrieved data
        context = f"""
### Company Fundamentals:
* **Market Cap:** {fmt_money(company_info.get("market_cap"))}
* **P/E Ratio:** {company_info.get('pe_ratio', 'N/A')}
* **Sector:** {company_info.get("sector", "N/A")}
* **Profit Margin:** {fmt_pct(company_info.get("profit_margin"))}
* **Revenue Growth (YoY):** {fmt_pct(company_info.get("revenue_growth"))}

### Latest Financial Performance (Year: {fin_data.get("year", "N/A")}):
* **Total Revenue:** {fmt_money(fin_data.get("total_revenue"))}
* **Net Income:** {fmt_money(fin_data.get("net_income"))}

### Market Sentiment (Latest News):
{news.strip()}
"""
        return context.strip()

    def analyse(self, news: str, financials: dict) -> str:
        """
        Runs the RAG analysis.
        Replaces the Google API call with a local Ollama call.
        """
        # R = Retrieve: We get this data from the other agents.
        # A = Augment: We format the data into a clear prompt.
        data_context = self._format_data_for_prompt(news, financials)

        prompt = f"""
You are a senior financial analyst. Your task is to provide a comprehensive analysis
and a clear investment recommendation. Use *only* the data provided in the
"RETRIEVED DATA" section. Do not make up any information.

--- BEGIN RETRIEVED DATA ---
{data_context}
--- END RETRIEVED DATA ---

Based *only* on the data above, please generate the following:

1.  **Executive Summary:** A 2-3 sentence overview of the company's current position,
    blending the financial health and news sentiment.
2.  **Financial Health Analysis:** A brief analysis of the provided fundamentals
    (P/E, margins, income). Is the company profitable? Growing?
3.  **Market & News Sentiment:** What do the latest news headlines imply?
    Is the sentiment positive, negative, or neutral?
4.  **Final Recommendation & Justification:**
    Provide a clear, one-word recommendation:
    **STRONG BUY**, **BUY**, **HOLD**, or **AVOID**.
    Follow this with a 1-2 sentence justification that connects the financials
    and the news sentiment to your rating.
"""
        try:
            # G = Generate: We call the local Ollama LLM to generate the analysis.
            response = ollama.chat(
                model=self.model_name,
                messages=[{'role': 'user', 'content': prompt}]
            )
            return response['message']['content']
        except Exception as e:
            return f"ANALYSIS FAILED: Error during local generation: {str(e)}\n" \
                   f"Is Ollama running and is the model '{self.model_name}' pulled?"


# --- AGENT 4: PRICE FETCHER ------------------

class FreeFinExpert:
    """
    This agent's role is now simpler.
    It just fetches the latest price and formats the final output.
    The "thinking" (analysis and recommendation) is now done by the FreeAnalyst.
    """
    def get_current_stock_price(self, symbol: str) -> dict:
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="5d")
            if hist is None or getattr(hist, "empty", True) or len(hist) < 2:
                # Try to get current price if history is short
                info = ticker.info
                if 'currentPrice' in info:
                    return {
                        "current_price": info['currentPrice'],
                        "change": info.get('regularMarketChange', 0.0),
                        "change_percent": info.get('regularMarketChangePercent', 0.0) * 100,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }
                return {"error": "Not enough price history"}
            
            current_price = float(hist["Close"].iloc[-1])
            prev_close = float(hist["Close"].iloc[-2])
            if prev_close <= 0:
                return {"error": "Invalid previous close"}
            
            change = current_price - prev_close
            change_percent = (change / prev_close) * 100.0
            
            if change_percent != change_percent:  # NaN check
                return {"error": "Change percent is NaN"}
                
            return {
                "current_price": current_price,
                "change": change,
                "change_percent": change_percent,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        except Exception as e:
            return {"error": f"Price fetch error: {str(e)}"}

    def advise(self, analysis: str, symbol: str) -> str:
        """
        This method no longer calculates a score or makes a recommendation.
        It just gets the price and prepends it to the AI-generated analysis.
        """
        price = self.get_current_stock_price(symbol)
        
        if "error" in price:
            price_line = f"Price: N/A | Reason: {price['error']} | Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        else:
            price_line = f"Price: ${price['current_price']:.2f} | Change: {price['change_percent']:+.2f}% | Time: {price['timestamp']}"

        # 'analysis' is the full text generated by the FreeAnalyst's LLM
        return f"""
🎯 GENERATIVE ANALYSIS FOR {symbol.upper()}:
{price_line}
{'-' * 60}
{analysis}
""".strip()

# --- MAIN PIPELINE ----------------------------

class FreeInvestmentAdvisorRAGPipeline:
    def __init__(self):
        self.news = FreeNewsInfoExplorer()
        self.data = FreeDataExplorer()
        self.analyst = FreeAnalyst() # Generative analyst
        self.fin_expert = FreeFinExpert()

    def get_company_full_name(self, symbol: str) -> str:
        return ALL_STOCKS.get(symbol.upper(), f"Company ({symbol.upper()})")

    def run_analysis(self, symbol: str) -> str:
        name = self.get_company_full_name(symbol)
        print(f"\n🚀 Analyzing {name} ({symbol})")
        print("   -> Fetching news...")
        news_data = self.news.get_company_news(name)
        
        print("   -> Fetching financial data...")
        financials = self.data.get_company_financials(symbol)
        
        print("   -> Running generative analysis (RAG)...")
        analysis = self.analyst.analyse(news_data, financials)

        print("   -> Getting price and finalizing report...")
        return self.fin_expert.advise(analysis, symbol)

# --- MAIN PROGRAM ----------------------------

if __name__ == "__main__":
    pipeline = FreeInvestmentAdvisorRAGPipeline()

    sector_map = {
        "1": ("TECHNOLOGY", TECH_STOCKS),
        "2": ("FINANCE", FINANCE_STOCKS),
        "3": ("HEALTHCARE", HEALTHCARE_STOCKS),
        "4": ("CONSUMER", CONSUMER_STOCKS),
        "5": ("ENERGY", ENERGY_STOCKS),
        "6": ("ALL", ALL_STOCKS),
    }

    print("🎯 GENERATIVE STOCK ANALYSIS SYSTEM (RAG)")
    print("=" * 50)
    print("1. TECH - Technology Stocks")
    print("2. FINANCE - Financial Services")
    print("3. HEALTHCARE - Healthcare & Pharmaceuticals")
    print("4. CONSUMER - Consumer Goods")
    print("5. ENERGY - Energy & Oil Companies")
    print("6. ALL - All Companies")
    print("=" * 50)

    raw_choice = input("Enter choice (1-6): ").strip()
    choice = None
    for token in raw_choice.split(","):
        t = token.strip()
        if t in sector_map:
            choice = t
            break
    if choice is None:
        choice = "1" 

    sector_name, stocks = sector_map[choice]
    print(f"\n📋 {sector_name} Stocks:")
    for i, (sym, cname) in enumerate(stocks.items(), 1):
        print(f"{i}. {cname} ({sym})")

    selection = input("\nEnter numbers separated by commas OR 'ALL': ").strip()
    if selection.upper() == "ALL":
        selected = list(stocks.keys())
    else:
        try:
            idxs = [int(x.strip()) for x in selection.split(",") if x.strip().isdigit()]
            selected = [list(stocks.keys())[i - 1] for i in idxs if 1 <= i <= len(stocks)]
            if not selected:
                selected = list(stocks.keys()) 
        except Exception:
            selected = list(stocks.keys())

    for sym in selected:
        try:
            result_text = pipeline.run_analysis(sym)
            print("\n" + "=" * 80)
            print(result_text)
        except Exception as e:
            print("\n" + "=" * 80)
            print(f"❌ Error analyzing {sym}: {e}")
            
        # Add a small delay to avoid spamming the APIs
        time.sleep(1)
