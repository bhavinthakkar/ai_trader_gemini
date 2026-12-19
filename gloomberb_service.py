import os
import json
import math
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Tuple
import requests
import yfinance as yf
from dotenv import load_dotenv

load_dotenv()

class GloomberbService:
    """
    Gloomberb Data Source: Sourcing market feeds directly from official open-source gloom-sh/gloomberb CLI terminal binary
    (~/.local/bin/gloomberb) across 6 primary channels with API fallbacks:
    1. News (market catalysts, headlines, press releases)
    2. Filings (SEC EDGAR 10-K, 10-Q, 8-K, Form 4, 13F corporate filings)
    3. Financials (Income statement, balance sheet, cash flows, key ratios)
    4. Options Chains & Flow (Implied volatility, Put/Call ratios, open interest)
    5. Insider & Institutional Activity (Form 4 insider buys/sells, 13F holdings)
    6. Peer Relative Valuation (EV/EBITDA, P/S, P/FCF, EV/Revenue metrics)
    """

    PEER_MAP = {
        "AAPL": ["MSFT", "GOOGL"],
        "META": ["GOOGL", "AMZN"],
        "NVDA": ["AMD", "AVGO"],
        "MSFT": ["AAPL", "GOOGL"],
        "GOOGL": ["META", "MSFT"],
        "AMZN": ["WMT", "META"],
        "TSLA": ["RIVN", "GM"],
    }

    SECTOR_ETF_MAP = {
        "Technology": "XLK",
        "Information Technology": "XLK",
        "Communication Services": "XLC",
        "Consumer Cyclical": "XLY",
        "Consumer Discretionary": "XLY",
        "Consumer Defensive": "XLP",
        "Consumer Staples": "XLP",
        "Financial Services": "XLF",
        "Financials": "XLF",
        "Healthcare": "XLV",
        "Health Care": "XLV",
        "Energy": "XLE",
        "Industrials": "XLI",
        "Basic Materials": "XLB",
        "Materials": "XLB",
        "Real Estate": "XLRE",
        "Utilities": "XLU",
    }

    def __init__(self):
        self.cli_bin = os.path.expanduser("~/.local/bin/gloomberb")
        if not os.path.exists(self.cli_bin):
            import shutil
            which_bin = shutil.which("gloomberb")
            if which_bin:
                self.cli_bin = which_bin
        self._cli_warned = False
        self.news_api_key = os.getenv("NEWS_API_KEY")
        self.fmp_api_key = os.getenv("FMP_API_KEY")
        self.sec_headers = {'User-Agent': 'GloomberbTradingAgent admin@ai-trader.com'}
        self._ensure_gloomberb_initialized()

    def _ensure_gloomberb_initialized(self):
        """Initializes ~/.gloomberb/config.json if not present so headless CLI commands work out of the box."""
        try:
            gloomberb_dir = os.path.expanduser("~/.gloomberb")
            config_file = os.path.join(gloomberb_dir, "config.json")
            if not os.path.exists(config_file):
                os.makedirs(gloomberb_dir, exist_ok=True)
                with open(config_file, "w", encoding="utf-8") as f:
                    json.dump({"dataDir": gloomberb_dir}, f, indent=2)
                print(f"[GloomberbService] Initialized default Gloomberb config at '{config_file}'.")
        except Exception as e:
            print(f"[GloomberbService] Warning initializing Gloomberb config: {e}")

    def run_cli(self, *args, timeout: int = 25):
        """Executes official gloom-sh/gloomberb CLI subcommands with arbitrary arguments and --json output mode."""
        if not os.path.exists(self.cli_bin):
            if not self._cli_warned:
                print(f"[GloomberbService] Notice: CLI binary not found at '{self.cli_bin}' or in PATH. Operating in fallback mode (install via: curl -fsSL gloomberb.com/install | bash).")
                self._cli_warned = True
            return None
        import tempfile
        try:
            cmd = [self.cli_bin] + [str(a) for a in args] + ["--json"]
            with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as out_f, tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as err_f:
                res = subprocess.run(cmd, stdout=out_f, stderr=err_f, timeout=timeout)
                out_f.seek(0)
                stdout_str = out_f.read()
                err_f.seek(0)
                stderr_str = err_f.read().strip()

                if res.returncode != 0:
                    err_msg = stderr_str or stdout_str[:200]
                    if err_msg:
                        try:
                            err_json = json.loads(err_msg)
                            err_msg = err_json.get("error", {}).get("message", err_msg)
                        except Exception:
                            pass
                    print(f"[GloomberbService] Official CLI non-zero exit ({res.returncode}) for '{' '.join(str(a) for a in args)}': {err_msg[:200]}")
                    return None

                if stdout_str:
                    parsed = json.loads(stdout_str)
                    if isinstance(parsed, dict):
                        if parsed.get("ok"):
                            return parsed.get("data")
                        else:
                            err_info = parsed.get("error")
                            print(f"[GloomberbService] Official CLI returned error for '{' '.join(str(a) for a in args)}': {err_info}")
                            return None
        except Exception as e:
            print(f"[GloomberbService] Official CLI warning for '{' '.join(str(a) for a in args)}': {e}")
        return None

    def fetch_quote(self, symbol: str) -> dict:
        """Sources live/delayed quote via gloomberb quote <symbol>."""
        quote_data = {
            "symbol": symbol,
            "price": "N/A",
            "change": "N/A",
            "change_pct": "N/A",
            "bid": "N/A",
            "ask": "N/A",
            "open": "N/A",
            "high": "N/A",
            "low": "N/A",
            "previous_close": "N/A",
            "high_52w": "N/A",
            "low_52w": "N/A",
            "currency": "USD",
            "market_state": "N/A",
            "category": "Quote"
        }
        cli_res = self.run_cli("quote", symbol)
        if cli_res and isinstance(cli_res, list) and len(cli_res) > 0:
            q = cli_res[0].get("quote", {})
            if q:
                price = q.get("price")
                quote_data["price"] = round(float(price), 2) if price is not None else "N/A"
                chg = q.get("change")
                quote_data["change"] = round(float(chg), 2) if chg is not None else "N/A"
                chg_pct = q.get("changePercent")
                quote_data["change_pct"] = f"{chg_pct:+.2f}%" if chg_pct is not None else "N/A"
                quote_data["bid"] = q.get("bid", "N/A")
                quote_data["ask"] = q.get("ask", "N/A")
                quote_data["open"] = q.get("open", "N/A")
                quote_data["high"] = q.get("high", "N/A")
                quote_data["low"] = q.get("low", "N/A")
                quote_data["previous_close"] = q.get("previousClose", "N/A")
                quote_data["high_52w"] = q.get("high52w", "N/A")
                quote_data["low_52w"] = q.get("low52w", "N/A")
                quote_data["currency"] = q.get("currency", "USD")
                quote_data["market_state"] = q.get("marketState", "N/A")
                return quote_data

        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info or {}
            quote_data["price"] = info.get("currentPrice") or info.get("regularMarketPrice", "N/A")
            chg = info.get("regularMarketChange")
            quote_data["change"] = round(float(chg), 2) if chg is not None else "N/A"
            chg_pct = info.get("regularMarketChangePercent")
            quote_data["change_pct"] = f"{chg_pct:+.2f}%" if chg_pct is not None else "N/A"
            quote_data["high_52w"] = info.get("fiftyTwoWeekHigh", "N/A")
            quote_data["low_52w"] = info.get("fiftyTwoWeekLow", "N/A")
        except Exception:
            pass
        return quote_data

    def fetch_history(self, symbol: str, range_str: str = "1Y") -> list:
        """Sources historical price bars via gloomberb history <symbol> [--range <range>]."""
        cli_res = self.run_cli("history", symbol, "--range", range_str)
        if cli_res and isinstance(cli_res, list):
            return cli_res
        return []

    def fetch_macro_econ(self) -> dict:
        """Sources Macro Market Sentiment (CNN Fear & Greed), Macro Interest Rate Outlook (US Treasury Yield Curve 3M/2Y/10Y/30Y), and Economic Calendar via Gloomberb."""
        macro_data = {
            "fear_greed_score": "N/A",
            "fear_greed_rating": "N/A",
            "market_volatility_rating": "N/A",
            "junk_bond_demand_rating": "N/A",
            "interest_rate_outlook": {
                "yield_3m": "N/A",
                "yield_2y": "N/A",
                "yield_10y": "N/A",
                "yield_30y": "N/A",
                "yield_curve_spread_2y10y": "N/A",
                "yield_curve_status": "N/A"
            },
            "upcoming_econ_events": [],
            "category": "MacroEcon"
        }
        fg = self.run_cli("fear-greed")
        if fg and isinstance(fg, list) and len(fg) > 0:
            item = fg[0]
            macro_data["fear_greed_score"] = round(float(item.get("score", 50)), 1)
            macro_data["fear_greed_rating"] = item.get("rating", "N/A")

        # Ingest US Treasury Yield Curve via gloomberb yield-curve
        yc = self.run_cli("yield-curve")
        if yc and isinstance(yc, list):
            y_map = {}
            for item in yc:
                sid = item.get("seriesId")
                val = item.get("value")
                if sid and val is not None:
                    y_map[sid] = float(val)

            y3m = y_map.get("DGS3MO")
            y2y = y_map.get("DGS2")
            y10y = y_map.get("DGS10")
            y30y = y_map.get("DGS30")

            if y3m: macro_data["interest_rate_outlook"]["yield_3m"] = f"{y3m:.2f}%"
            if y2y: macro_data["interest_rate_outlook"]["yield_2y"] = f"{y2y:.2f}%"
            if y10y: macro_data["interest_rate_outlook"]["yield_10y"] = f"{y10y:.2f}%"
            if y30y: macro_data["interest_rate_outlook"]["yield_30y"] = f"{y30y:.2f}%"

            if y2y is not None and y10y is not None:
                spread = y10y - y2y
                macro_data["interest_rate_outlook"]["yield_curve_spread_2y10y"] = f"{spread:+.2f}%"
                if spread > 0.15:
                    macro_data["interest_rate_outlook"]["yield_curve_status"] = "Normal / Steepening"
                elif spread < -0.05:
                    macro_data["interest_rate_outlook"]["yield_curve_status"] = "Inverted (Recession Warning)"
                else:
                    macro_data["interest_rate_outlook"]["yield_curve_status"] = "Flat / Uninverting"

        # Ingest Federal Reserve FRED series via gloomberb fred
        ff = self.fetch_fred_series("FEDFUNDS")
        if ff and len(ff) > 0 and ff[0].get("value") is not None:
            macro_data["interest_rate_outlook"]["fed_funds_rate"] = f"{ff[0].get('value')}%"

        un = self.fetch_fred_series("UNRATE")
        if un and len(un) > 0 and un[0].get("value") is not None:
            macro_data["interest_rate_outlook"]["unemployment_rate"] = f"{un[0].get('value')}%"

        econ = self.run_cli("econ")
        if econ and isinstance(econ, list):
            for event in econ[:5]:
                macro_data["upcoming_econ_events"].append({
                    "event": event.get("event"),
                    "country": event.get("country"),
                    "impact": event.get("impact"),
                    "forecast": event.get("forecast"),
                    "prior": event.get("prior")
                })
        return macro_data

    def fetch_fred_series(self, series_id: str) -> list:
        """Sources specific FRED economic series observations via gloomberb fred <series-id>."""
        cli_fred = self.run_cli("fred", series_id)
        if cli_fred and isinstance(cli_fred, list):
            return cli_fred
        return []

    def fetch_sector_benchmark(self, sector_name: str) -> dict:
        """Sources live sector ETF returns (XLK, XLC, XLY, XLF, etc.) via gloomberb sectors CLI."""
        sector_info = {
            "sector_etf": self.SECTOR_ETF_MAP.get(sector_name, "SPY"),
            "sector_change_pct": "N/A",
            "category": "SectorBenchmark"
        }
        sectors_data = self.run_cli("sectors")
        if sectors_data and isinstance(sectors_data, list):
            target_etf = sector_info["sector_etf"]
            for s in sectors_data:
                if s.get("symbol") == target_etf:
                    cp = s.get("changePercent")
                    sector_info["sector_change_pct"] = f"{float(cp):+.2f}%" if cp is not None else "N/A"
                    break
        return sector_info

    @staticmethod
    def _parse_rss_pub_date(raw_pub: str, fallback_date: str) -> str:
        """Parse an RSS RFC-2822 or ISO date string into YYYY-MM-DD."""
        if not raw_pub:
            return fallback_date
        try:
            from email.utils import parsedate_to_datetime
            dt = parsedate_to_datetime(str(raw_pub).strip())
            return dt.strftime("%Y-%m-%d")
        except Exception:
            text = str(raw_pub).strip()
            return text[:10] if len(text) >= 10 else fallback_date

    def _fetch_rss_news_for_ticker(self, symbol: str, max_items: int = 5) -> list:
        """Fetch recent headlines from Yahoo Finance RSS feed as a resilient fallback."""
        import datetime
        import urllib.request
        import xml.etree.ElementTree as ET

        today_str = datetime.datetime.now().strftime("%Y-%m-%d")
        url = f"https://finance.yahoo.com/rss/headline?s={symbol}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        items = []
        try:
            with urllib.request.urlopen(req, timeout=6) as resp:
                root = ET.fromstring(resp.read())
                for node in root.findall(".//item"):
                    title_el = node.find("title")
                    desc_el = node.find("description")
                    pub_el = node.find("pubDate")
                    link_el = node.find("link")
                    title = title_el.text.strip() if title_el is not None and title_el.text else ""
                    if not title:
                        continue
                    summary = desc_el.text.strip() if desc_el is not None and desc_el.text else title
                    pub_date = self._parse_rss_pub_date(pub_el.text if pub_el is not None else "", today_str)
                    link = link_el.text.strip() if link_el is not None and link_el.text else ""
                    items.append({
                        "source": "Yahoo Finance RSS",
                        "title": title,
                        "summary": summary[:280],
                        "published_at": pub_date,
                        "url": link,
                        "category": "News",
                    })
                    if len(items) >= max_items:
                        break
        except Exception:
            pass
        return items

    def _fetch_news_items_for_ticker(self, symbol: str, max_items: int = 6) -> list:
        """Shared news collector across Gloomberb CLI, Finnhub, yfinance, and Yahoo RSS."""
        import datetime
        news_items = []
        seen_titles = set()
        today_str = datetime.datetime.now().strftime("%Y-%m-%d")

        def _append_unique(entry: dict):
            title = (entry.get("title") or "").strip()
            norm = title.lower()
            if title and norm not in seen_titles:
                seen_titles.add(norm)
                news_items.append(entry)

        # 1. Official gloom-sh/gloomberb CLI News Feed
        cli_news = self.run_cli("news", symbol)
        if cli_news and isinstance(cli_news, list):
            for item in cli_news[:max_items]:
                title = item.get("title")
                source = item.get("source") or "Gloomberb CLI"
                url = item.get("url", "")
                pub_raw = item.get("publishedAt") or item.get("published_at") or ""
                pub_date = str(pub_raw)[:10] if pub_raw else today_str
                if title:
                    _append_unique({
                        "source": f"Gloomberb Terminal ({source})",
                        "title": title,
                        "summary": f"{title}. Full article available at {url[:100]}" if url else title,
                        "published_at": pub_date,
                        "url": url,
                        "category": "News",
                    })

        # 2. Finnhub Real-Time Company News API Fallback
        finnhub_key = os.getenv("FINNHUB_API_KEY")
        if finnhub_key and len(news_items) < max_items:
            try:
                today = datetime.datetime.now().strftime("%Y-%m-%d")
                week_ago = (datetime.datetime.now() - datetime.timedelta(days=7)).strftime("%Y-%m-%d")
                url = f"https://finnhub.io/api/v1/company-news?symbol={symbol}&from={week_ago}&to={today}&token={finnhub_key}"
                res = requests.get(url, timeout=5)
                if res.status_code == 200 and isinstance(res.json(), list):
                    for a in res.json()[:max_items]:
                        headline = a.get("headline")
                        summary = a.get("summary") or headline
                        source = a.get("source") or "Finnhub Live"
                        dt_val = a.get("datetime")
                        pub_date = datetime.datetime.fromtimestamp(dt_val).strftime("%Y-%m-%d") if dt_val else today
                        if headline:
                            _append_unique({
                                "source": f"Finnhub Live ({source})",
                                "title": headline,
                                "summary": summary[:250] if summary else headline,
                                "published_at": pub_date,
                                "url": a.get("url", ""),
                                "category": "News",
                            })
            except Exception:
                pass

        # 3. Yahoo Finance Live News Stream
        if len(news_items) < max_items:
            try:
                ticker = yf.Ticker(symbol)
                yf_news = ticker.news or []
                for item in yf_news[:max_items]:
                    title = item.get("title") or item.get("content", {}).get("title")
                    publisher = item.get("publisher") or item.get("content", {}).get("provider", {}).get("displayName")
                    summary = item.get("summary") or item.get("content", {}).get("summary", "")
                    pub_time = item.get("providerPublishTime")
                    pub_date = datetime.datetime.fromtimestamp(pub_time).strftime("%Y-%m-%d") if pub_time else today_str
                    if title:
                        _append_unique({
                            "source": publisher or "Yahoo Finance",
                            "title": title,
                            "summary": summary[:250] if summary else title,
                            "published_at": pub_date,
                            "category": "News",
                        })
            except Exception:
                pass

        # 4. Yahoo Finance RSS fallback when prior feeds returned fewer than 3 items
        if len(news_items) < 3:
            for item in self._fetch_rss_news_for_ticker(symbol, max_items=max_items):
                _append_unique(item)
                if len(news_items) >= max_items:
                    break

        return news_items[:max_items]

    def fetch_news(self, symbol: str) -> list:
        """Sources live breaking news from official gloomberb CLI terminal feed, with Finnhub/Yahoo/RSS fallbacks."""
        news_items = self._fetch_news_items_for_ticker(symbol, max_items=6)
        if news_items:
            print(f"[GloomberbService] Fetched {len(news_items)} news items for {symbol}.")
        else:
            print(f"[GloomberbService] News source unavailable for {symbol}: no real items from CLI/Finnhub/Yahoo/RSS streams.")
        return news_items

    def fetch_sector_news(
        self,
        symbol: str,
        sector_name: str = "Technology",
        sector_etf: str = None,
        peer_symbols: list = None,
        max_sector_items: int = 5,
        max_peer_items: int = 5,
    ) -> list:
        """
        Sources sector-wide ETF news and top industry-peer news so RAG receives
        broader sector catalysts, demand trends, and competitor developments.
        """
        etf = sector_etf or self.SECTOR_ETF_MAP.get(sector_name, "SPY")
        peers = [
            str(p).strip().upper()
            for p in (peer_symbols or [])
            if p and str(p).strip().upper() != str(symbol or "").strip().upper()
        ][:3]

        sector_news = []
        seen_titles = set()

        def _collect_for(target_sym: str, scope: str, limit: int) -> list:
            raw = self._fetch_news_items_for_ticker(target_sym, max_items=limit)
            tagged = []
            for item in raw:
                copy_item = dict(item)
                copy_item["category"] = "SectorNews"
                copy_item["news_scope"] = scope
                copy_item["sector_name"] = sector_name
                copy_item["sector_etf"] = etf
                if scope == "INDUSTRY_PEER":
                    copy_item["peer_symbol"] = target_sym
                tagged.append(copy_item)
            return tagged

        tasks = [(etf, "SECTOR_ETF", max_sector_items)]
        per_peer = max(2, max_peer_items // max(1, len(peers))) if peers else 0
        for peer_sym in peers:
            tasks.append((peer_sym, "INDUSTRY_PEER", per_peer))

        with ThreadPoolExecutor(max_workers=min(4, len(tasks))) as executor:
            futures = [executor.submit(_collect_for, t_sym, t_scope, t_lim) for t_sym, t_scope, t_lim in tasks]
            for fut in futures:
                try:
                    for item in fut.result():
                        norm = (item.get("title") or "").strip().lower()
                        if norm and norm not in seen_titles:
                            seen_titles.add(norm)
                            sector_news.append(item)
                except Exception:
                    continue

        if sector_news:
            print(
                f"[GloomberbService] Fetched {len(sector_news)} sector/peer news items "
                f"for {symbol} ({sector_name} / {etf}, peers={peers})."
            )
        return sector_news

    def fetch_filings(self, symbol: str) -> list:
        """Sources SEC EDGAR filings via official gloomberb CLI terminal and SEC API fallbacks."""
        filings_data = []

        # 1. Official gloom-sh/gloomberb CLI Filings Feed
        cli_filings = self.run_cli("filings", symbol)
        if cli_filings and isinstance(cli_filings, list):
            print(f"[GloomberbService] Fetched {len(cli_filings)} corporate SEC filings directly from official gloom-sh/gloomberb CLI feed.")
            for item in cli_filings[:6]:
                form_type = item.get("form") or "Filing"
                f_date = item.get("filingDate", "N/A")[:10]
                doc_desc = item.get("primaryDocDescription") or item.get("items") or "Material EDGAR disclosure"
                company = item.get("companyName") or symbol
                filings_data.append({
                    "form": form_type,
                    "date": f_date,
                    "summary": f"SEC Form {form_type} filed by {company} on {f_date}. Details: {doc_desc}. Official SEC URL: {item.get('filingUrl', '')}",
                    "category": "Filings"
                })

        # 2. Direct SEC EDGAR Submissions API Fallback
        if not filings_data:
            try:
                cik = None
                clean_sym = symbol.split(".")[0].upper()
                tickers = {}

                cache_path = os.path.join(os.path.dirname(__file__), "sec_company_tickers.json")
                if os.path.exists(cache_path):
                    try:
                        with open(cache_path, "r", encoding="utf-8") as f:
                            tickers = json.load(f)
                    except Exception:
                        pass

                if not tickers:
                    cik_res = requests.get("https://www.sec.gov/files/company_tickers.json", headers=self.sec_headers, timeout=6)
                    if cik_res.status_code == 200:
                        tickers = cik_res.json()

                if isinstance(tickers, dict):
                    for key, val in tickers.items():
                        if isinstance(val, dict) and val.get("ticker") == clean_sym:
                            cik = str(val.get("cik_str")).zfill(10)
                            break

                if cik:
                    sub_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
                    sub_res = requests.get(sub_url, headers=self.sec_headers, timeout=6)
                    if sub_res.status_code == 200:
                        data = sub_res.json()
                        recent = data.get("filings", {}).get("recent", {})
                        forms = recent.get("form", [])
                        filing_dates = recent.get("filingDate", [])
                        items = recent.get("items", [])

                        count = 0
                        for i in range(len(forms)):
                            form_type = forms[i]
                            if form_type in ["10-K", "10-Q", "8-K", "Form 4", "13F-HR"]:
                                f_date = filing_dates[i] if i < len(filing_dates) else "N/A"
                                f_item = items[i] if i < len(items) else ""
                                filings_data.append({
                                    "form": form_type,
                                    "date": f_date,
                                    "summary": f"SEC Form {form_type} filed on {f_date}. Item details: {f_item or 'Regulatory disclosure submitted.'}",
                                    "category": "Filings"
                                })
                                count += 1
                                if count >= 6:
                                    break
            except Exception as e:
                print(f"[GloomberbService] SEC filings API fallback warning for {symbol}: {e}")

        if not filings_data:
            print(f"[GloomberbService] SEC filings source unavailable for {symbol}: no real filings from CLI or SEC EDGAR feed.")

        return filings_data

    def fetch_financials(self, symbol: str) -> dict:
        """Sources Financial Statements (Income, Balance Sheet, Cash Flow) and valuation ratios via Gloomberb CLI."""
        financials = {
            "income_statement": {},
            "balance_sheet": {},
            "cash_flow": {},
            "key_ratios": {},
            "category": "Financials"
        }

        # 1. Native Gloomberb valuation & fundamentals
        val_data = self.run_cli("valuation", symbol)
        if val_data and isinstance(val_data, dict):
            fund = val_data.get("fundamentals", {}) or {}
            financials["key_ratios"] = {
                "forward_pe": round(float(fund.get("forwardPE")), 2) if fund.get("forwardPE") else "N/A",
                "trailing_pe": round(float(fund.get("trailingPE")), 2) if fund.get("trailingPE") else "N/A",
                "peg_ratio": round(float(fund.get("pegRatio")), 2) if fund.get("pegRatio") else "N/A",
                "operating_margins": f"{fund.get('operatingMargin', 0) * 100:.2f}%" if fund.get("operatingMargin") else "N/A",
                "profit_margins": f"{fund.get('profitMargin', 0) * 100:.2f}%" if fund.get("profitMargin") else "N/A",
                "return_1y": f"{fund.get('return1Y', 0) * 100:.2f}%" if fund.get("return1Y") else "N/A",
                "return_3y": f"{fund.get('return3Y', 0) * 100:.2f}%" if fund.get("return3Y") else "N/A",
            }
            financials["income_statement"]["revenue"] = fund.get("revenue", "N/A")
            financials["income_statement"]["net_income"] = fund.get("netIncome", "N/A")
            financials["income_statement"]["eps"] = fund.get("eps", "N/A")
            financials["cash_flow"]["operating_cash_flow"] = fund.get("operatingCashFlow", "N/A")
            financials["cash_flow"]["free_cash_flow"] = fund.get("freeCashFlow", "N/A")

        # 2. Native Gloomberb financials (annual & quarterly statements)
        fin_data = self.run_cli("financials", symbol)
        if fin_data and isinstance(fin_data, dict):
            q_stmts = fin_data.get("quarterlyStatements")
            if isinstance(q_stmts, list) and len(q_stmts) > 0:
                latest_q = q_stmts[0]
                financials["income_statement"]["gross_profits"] = latest_q.get("grossProfit", "N/A")
                financials["income_statement"]["ebitda"] = latest_q.get("ebitda", "N/A")
                financials["income_statement"]["operating_income"] = latest_q.get("operatingIncome", "N/A")
                financials["balance_sheet"]["total_assets"] = latest_q.get("totalAssets", "N/A")
                financials["balance_sheet"]["total_debt"] = latest_q.get("totalDebt", "N/A")
                financials["balance_sheet"]["cash_and_equivalents"] = latest_q.get("cashAndCashEquivalents", "N/A")
                financials["balance_sheet"]["working_capital"] = latest_q.get("workingCapital", "N/A")
                financials["cash_flow"]["capital_expenditure"] = latest_q.get("capitalExpenditure", "N/A")

        # 3. yfinance Fallback/Enrichment for missing items
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info or {}
            kr = financials["key_ratios"]
            if kr.get("forward_pe") == "N/A" and info.get("forwardPE"):
                kr["forward_pe"] = info.get("forwardPE")
            if kr.get("trailing_pe") == "N/A" and info.get("trailingPE"):
                kr["trailing_pe"] = info.get("trailingPE")
            if "price_to_book" not in kr or kr["price_to_book"] == "N/A":
                kr["price_to_book"] = info.get("priceToBook", "N/A")
            if "revenue_growth" not in kr or kr["revenue_growth"] == "N/A":
                kr["revenue_growth"] = f"{info.get('revenueGrowth', 0) * 100:.2f}%" if info.get('revenueGrowth') else "N/A"
            if "earnings_growth" not in kr or kr["earnings_growth"] == "N/A":
                kr["earnings_growth"] = f"{info.get('earningsGrowth', 0) * 100:.2f}%" if info.get('earningsGrowth') else "N/A"
            if "return_on_equity" not in kr or kr["return_on_equity"] == "N/A":
                kr["return_on_equity"] = f"{info.get('returnOnEquity', 0) * 100:.2f}%" if info.get('returnOnEquity') else "N/A"

            bs = financials["balance_sheet"]
            if "total_cash" not in bs or bs.get("total_cash") == "N/A":
                bs["total_cash"] = info.get("totalCash", "N/A")
            if "quick_ratio" not in bs or bs.get("quick_ratio") == "N/A":
                bs["quick_ratio"] = info.get("quickRatio", "N/A")
            if "current_ratio" not in bs or bs.get("current_ratio") == "N/A":
                bs["current_ratio"] = info.get("currentRatio", "N/A")
            if "total_debt" not in bs or bs.get("total_debt") == "N/A":
                bs["total_debt"] = info.get("totalDebt", "N/A")
            if "ebitda" not in financials["income_statement"] or financials["income_statement"].get("ebitda") == "N/A":
                financials["income_statement"]["ebitda"] = info.get("ebitda", "N/A")
            if "operating_cash_flow" not in financials["cash_flow"] or financials["cash_flow"].get("operating_cash_flow") == "N/A":
                financials["cash_flow"]["operating_cash_flow"] = info.get("operatingCashflow", "N/A")
            if "free_cash_flow" not in financials["cash_flow"] or financials["cash_flow"].get("free_cash_flow") == "N/A":
                financials["cash_flow"]["free_cash_flow"] = info.get("freeCashflow", "N/A")
            if "shares_outstanding" not in bs or bs.get("shares_outstanding") == "N/A":
                bs["shares_outstanding"] = info.get("sharesOutstanding", "N/A")
        except Exception as e:
            print(f"[GloomberbService] Financials enrichment warning for {symbol}: {e}")

        # 4. Financial Quality, Cash Flow Margins & Balance-Sheet Solvency Metrics
        fq = {
            "free_cash_flow": None,
            "operating_cash_flow": None,
            "revenue": None,
            "net_income": None,
            "ebitda": None,
            "operating_income": None,
            "total_debt": None,
            "total_cash": None,
            "net_debt": None,
            "fcf_margin": None,
            "fcf_trend": None,
            "operating_margin": None,
            "operating_margin_trend": None,
            "net_debt_to_ebitda": None,
            "interest_coverage": None,
            "earnings_quality_ratio": None,
            "shares_outstanding": None,
            "share_dilution_rate": None,
        }

        def _to_clean_float(val):
            if val is None or str(val).strip().upper() in ("N/A", "-", "", "NONE"):
                return None
            try:
                s = str(val).replace("%", "").replace("$", "").replace(",", "").strip()
                return float(s)
            except Exception:
                return None

        inc_data = financials.get("income_statement", {})
        cf_data = financials.get("cash_flow", {})
        bs_data = financials.get("balance_sheet", {})

        rev_val = _to_clean_float(inc_data.get("revenue"))
        op_inc_val = _to_clean_float(inc_data.get("operating_income"))
        net_inc_val = _to_clean_float(inc_data.get("net_income"))
        ebitda_val = _to_clean_float(inc_data.get("ebitda"))

        ocf_val = _to_clean_float(cf_data.get("operating_cash_flow"))
        fcf_val = _to_clean_float(cf_data.get("free_cash_flow"))
        capex_val = _to_clean_float(cf_data.get("capital_expenditure"))

        if fcf_val is None and ocf_val is not None and capex_val is not None:
            fcf_val = ocf_val - abs(capex_val)

        debt_val = _to_clean_float(bs_data.get("total_debt"))
        cash_val = _to_clean_float(bs_data.get("total_cash") or bs_data.get("cash_and_equivalents"))

        fq["revenue"] = rev_val
        fq["operating_income"] = op_inc_val
        fq["net_income"] = net_inc_val
        fq["ebitda"] = ebitda_val
        fq["operating_cash_flow"] = ocf_val
        fq["free_cash_flow"] = fcf_val
        fq["total_debt"] = debt_val
        fq["total_cash"] = cash_val

        # Free Cash Flow Margin
        if fcf_val is not None and rev_val is not None and rev_val > 0:
            fq["fcf_margin"] = round((fcf_val / rev_val) * 100.0, 2)
            financials["key_ratios"]["fcf_margin"] = f"{fq['fcf_margin']:.2f}%"

        # Operating Margin
        if op_inc_val is not None and rev_val is not None and rev_val > 0:
            fq["operating_margin"] = round((op_inc_val / rev_val) * 100.0, 2)
        elif "operating_margins" in financials["key_ratios"]:
            fq["operating_margin"] = _to_clean_float(financials["key_ratios"]["operating_margins"])

        # Net Debt & Net Debt / EBITDA
        if debt_val is not None and cash_val is not None:
            net_debt_calc = round(debt_val - cash_val, 2)
            fq["net_debt"] = net_debt_calc
            if ebitda_val and ebitda_val > 0:
                fq["net_debt_to_ebitda"] = round(net_debt_calc / ebitda_val, 2)
                financials["key_ratios"]["net_debt_to_ebitda"] = f"{fq['net_debt_to_ebitda']:.2f}x"
            elif net_debt_calc <= 0:
                fq["net_debt_to_ebitda"] = 0.0
                financials["key_ratios"]["net_debt_to_ebitda"] = "Net Cash"

        # Earnings Quality Ratio (Operating Cash Flow / Net Income)
        if ocf_val is not None and net_inc_val is not None and abs(net_inc_val) > 0:
            fq["earnings_quality_ratio"] = round(ocf_val / net_inc_val if net_inc_val > 0 else ocf_val / abs(net_inc_val), 2)
            financials["key_ratios"]["earnings_quality_ratio"] = f"{fq['earnings_quality_ratio']:.2f}x"

        # Interest Coverage
        int_exp = _to_clean_float(inc_data.get("interest_expense"))
        if int_exp is not None and int_exp > 0 and op_inc_val is not None:
            fq["interest_coverage"] = round(op_inc_val / int_exp, 2)
            financials["key_ratios"]["interest_coverage"] = f"{fq['interest_coverage']:.2f}x"
        elif debt_val == 0 or (fq["net_debt"] is not None and fq["net_debt"] <= 0):
            fq["interest_coverage"] = 999.0  # Unleveraged / pristine
            financials["key_ratios"]["interest_coverage"] = "Fortress (Net Cash)"

        # Share count and historical trend
        shares_curr = _to_clean_float(bs_data.get("shares_outstanding"))
        if shares_curr is not None:
            fq["shares_outstanding"] = shares_curr

        # Multi-period trend evaluation across quarterly or annual statements
        if fin_data and isinstance(fin_data, dict):
            stmts = fin_data.get("quarterlyStatements") or fin_data.get("annualStatements")
            if isinstance(stmts, list) and len(stmts) >= 2:
                prev = stmts[1]
                prev_rev = _to_clean_float(prev.get("revenue") or prev.get("totalRevenue"))
                prev_op = _to_clean_float(prev.get("operatingIncome"))
                prev_ocf = _to_clean_float(prev.get("operatingCashFlow"))
                prev_capex = _to_clean_float(prev.get("capitalExpenditure"))
                prev_fcf = prev_ocf - abs(prev_capex) if (prev_ocf is not None and prev_capex is not None) else None

                if prev_rev and prev_rev > 0:
                    if prev_op is not None and fq["operating_margin"] is not None:
                        fq["operating_margin_trend"] = round(fq["operating_margin"] - ((prev_op / prev_rev) * 100.0), 2)
                    if prev_fcf is not None and fq["fcf_margin"] is not None:
                        fq["fcf_trend"] = round(fq["fcf_margin"] - ((prev_fcf / prev_rev) * 100.0), 2)

                prev_shares = _to_clean_float(prev.get("sharesOutstanding") or prev.get("commonStockSharesOutstanding"))
                if prev_shares and fq["shares_outstanding"]:
                    fq["share_dilution_rate"] = round(((fq["shares_outstanding"] - prev_shares) / prev_shares) * 100.0, 2)

        financials["financial_quality"] = fq
        return financials

    @staticmethod
    def _select_horizon_expiration(expirations, target_dte: int = 20, min_dte: int = 14):
        """Selects an options expiration aligned with the ~20-day trade horizon instead of 0-7 DTE weeklies."""
        import datetime
        today = datetime.date.today()
        parsed = []
        for exp_str in expirations:
            try:
                exp_dt = datetime.datetime.strptime(str(exp_str)[:10], "%Y-%m-%d").date()
                dte = (exp_dt - today).days
                if dte >= 1:
                    parsed.append((str(exp_str), dte))
            except Exception:
                continue
        if not parsed:
            return str(expirations[0]), 7
        eligible = [p for p in parsed if p[1] >= min_dte]
        if eligible:
            return min(eligible, key=lambda p: (abs(p[1] - target_dte), p[1]))
        return max(parsed, key=lambda p: p[1])

    @staticmethod
    def _classify_iv_regime(iv_pct: float) -> str:
        if iv_pct < 20.0:
            return "CALM"
        if iv_pct <= 40.0:
            return "NORMAL"
        if iv_pct <= 150.0:
            return "ELEVATED"
        return "EXTREME"

    @staticmethod
    def _compute_atm_iv_pct(calls, underlying_price) -> Tuple[Optional[float], Optional[float]]:
        """Computes outlier-resistant median ATM Implied Volatility (mean_iv_dec, iv_pct) from call contracts."""
        import statistics
        if calls is None:
            return None, None
        s_price = None
        if underlying_price:
            try:
                s_price = float(underlying_price)
            except (ValueError, TypeError):
                s_price = None

        # Normalize to list of dicts whether calls is a list or a pandas DataFrame
        if hasattr(calls, "to_dict"):
            if calls.empty:
                return None, None
            records = calls.to_dict("records")
        else:
            records = list(calls)
        if not records:
            return None, None

        atm = records
        if s_price and s_price > 0:
            filtered = []
            for c in records:
                try:
                    strike = float(c.get("strike"))
                except (TypeError, ValueError):
                    continue
                if abs(strike - s_price) / s_price <= 0.075:
                    filtered.append(c)
            if filtered:
                atm = filtered

        liquid = []
        for c in atm:
            try:
                if (float(c.get("bid") or 0) > 0
                        or float(c.get("volume") or 0) > 0
                        or float(c.get("openInterest") or 0) > 0):
                    liquid.append(c)
            except (TypeError, ValueError):
                continue
        if liquid:
            atm = liquid

        raw_ivs = []
        for c in atm:
            val = c.get("impliedVolatility")
            if val is None:
                continue
            try:
                f = float(val)
            except (TypeError, ValueError):
                continue
            if not math.isnan(f) and 0.01 <= f <= 5.0:
                raw_ivs.append(f)

        if not raw_ivs:
            return None, None

        bounded = [v for v in raw_ivs if v <= 2.50]
        vals = bounded if bounded else raw_ivs
        med_iv = float(statistics.median(vals))
        return med_iv, round(med_iv * 100.0, 2)

    def fetch_options_chain(self, symbol: str) -> dict:
        """Sources Options Chains, Put/Call ratios, and Implied Volatility (IV) metrics natively via Gloomberb CLI."""
        import datetime
        options_data = {
            "implied_volatility": "N/A",
            "implied_volatility_pct": None,
            "put_call_ratio": "N/A",
            "call_volume": 0,
            "put_volume": 0,
            "call_open_interest": 0,
            "put_open_interest": 0,
            "expiration_dates": [],
            "nearest_expiration": None,
            "days_to_expiration": None,
            "expected_move": None,
            "expected_move_pct": None,
            "atm_straddle": None,
            "volatility_regime": "NORMAL",
            "unusual_activity": "Normal options volume flow",
            "category": "Options"
        }

        # 1. Native Gloomberb CLI Options Feed
        cli_options = self.run_cli("options", symbol)
        if cli_options and isinstance(cli_options, dict):
            print(f"[GloomberbService] Processing native Gloomberb options chain for {symbol}...")
            calls = cli_options.get("calls", []) or []
            puts = cli_options.get("puts", []) or []
            exp_timestamps = cli_options.get("expirationDates", []) or []
            underlying_price = cli_options.get("underlyingPrice") or cli_options.get("stockPrice")

            # Format expiration dates
            formatted_exps = []
            for ts in exp_timestamps[:4]:
                try:
                    formatted_exps.append(datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d"))
                except Exception:
                    formatted_exps.append(str(ts))
            options_data["expiration_dates"] = formatted_exps
            if formatted_exps:
                options_data["nearest_expiration"] = formatted_exps[0]
                try:
                    exp_dt = datetime.datetime.strptime(formatted_exps[0], "%Y-%m-%d").date()
                    dte = max((exp_dt - datetime.date.today()).days, 1)
                except Exception:
                    dte = 7
                options_data["days_to_expiration"] = dte
            else:
                dte = 7

            call_vol = sum(c.get("volume", 0) or 0 for c in calls)
            put_vol = sum(p.get("volume", 0) or 0 for p in puts)
            call_oi = sum(c.get("openInterest", 0) or 0 for c in calls)
            put_oi = sum(p.get("openInterest", 0) or 0 for p in puts)

            options_data["call_volume"] = call_vol
            options_data["put_volume"] = put_vol
            options_data["call_open_interest"] = call_oi
            options_data["put_open_interest"] = put_oi

            if call_vol > 0:
                pc_ratio = round(put_vol / call_vol, 2)
                options_data["put_call_ratio"] = pc_ratio
                if pc_ratio > 1.5:
                    options_data["unusual_activity"] = "Elevated put buying detected (Bearish flow bias)"
                elif pc_ratio < 0.6:
                    options_data["unusual_activity"] = "Aggressive call buying detected (Bullish momentum flow)"
            elif put_vol > 0:
                options_data["put_call_ratio"] = 2.0
                options_data["unusual_activity"] = "Dominant put flow with near-zero call volume"

            # Compute ATM Implied Volatility using outlier-resistant median over liquid ATM strikes
            mean_iv, iv_pct = self._compute_atm_iv_pct(calls, underlying_price)
            if iv_pct is not None:
                options_data["implied_volatility"] = f"{iv_pct:.1f}%"
                options_data["implied_volatility_pct"] = iv_pct
                options_data["volatility_regime"] = self._classify_iv_regime(iv_pct)

            # Compute ATM Straddle & Expected Move
            if underlying_price and calls and puts:
                try:
                    s_price = float(underlying_price)
                    atm_c = min(calls, key=lambda c: abs(float(c.get("strike", 0)) - s_price))
                    atm_p = min(puts, key=lambda p: abs(float(p.get("strike", 0)) - s_price))
                    c_bid, c_ask = float(atm_c.get("bid", 0) or 0), float(atm_c.get("ask", 0) or 0)
                    c_price = (c_bid + c_ask) / 2.0 if (c_bid > 0 and c_ask > 0) else float(atm_c.get("lastPrice", 0) or 0)
                    p_bid, p_ask = float(atm_p.get("bid", 0) or 0), float(atm_p.get("ask", 0) or 0)
                    p_price = (p_bid + p_ask) / 2.0 if (p_bid > 0 and p_ask > 0) else float(atm_p.get("lastPrice", 0) or 0)
                    if c_price > 0 and p_price > 0:
                        straddle = round(c_price + p_price, 2)
                        em = round(0.85 * straddle, 2)
                        options_data["atm_straddle"] = straddle
                        options_data["expected_move"] = em
                        options_data["expected_move_pct"] = round((em / s_price) * 100.0, 2)
                except Exception:
                    pass

            if not options_data.get("expected_move") and mean_iv and underlying_price:
                try:
                    s_price = float(underlying_price)
                    em = round(s_price * mean_iv * ((dte / 365.0) ** 0.5), 2)
                    options_data["expected_move"] = em
                    options_data["expected_move_pct"] = round(mean_iv * ((dte / 365.0) ** 0.5) * 100.0, 2)
                except Exception:
                    pass
            elif not options_data.get("expected_move_pct") and mean_iv:
                options_data["expected_move_pct"] = round(mean_iv * ((dte / 365.0) ** 0.5) * 100.0, 2)

            return options_data

        # 2. YFinance Options Flow Fallback
        try:
            ticker = yf.Ticker(symbol)
            expirations = ticker.options
            stock_price = None
            try:
                fast_info = getattr(ticker, "fast_info", None)
                if fast_info and getattr(fast_info, "last_price", None):
                    stock_price = float(fast_info.last_price)
            except Exception:
                pass
            if not stock_price:
                try:
                    info = getattr(ticker, "info", {}) or {}
                    stock_price = float(info.get("regularMarketPrice") or info.get("currentPrice") or 0.0)
                except Exception:
                    pass

            if expirations:
                options_data["expiration_dates"] = list(expirations[:6])
                near_exp, dte = self._select_horizon_expiration(expirations, target_dte=20, min_dte=14)
                options_data["nearest_expiration"] = near_exp
                options_data["days_to_expiration"] = dte

                opt_chain = ticker.option_chain(near_exp)
                calls = opt_chain.calls
                puts = opt_chain.puts

                call_vol = int(calls['volume'].sum()) if 'volume' in calls and not calls['volume'].empty else 0
                put_vol = int(puts['volume'].sum()) if 'volume' in puts and not puts['volume'].empty else 0

                options_data["call_volume"] = call_vol
                options_data["put_volume"] = put_vol

                pc_ratio = round(put_vol / call_vol, 2) if call_vol > 0 else 0.85
                options_data["put_call_ratio"] = pc_ratio

                if not stock_price and not calls.empty and 'underlyingPrice' in calls.columns:
                    try:
                        stock_price = float(calls['underlyingPrice'].iloc[0])
                    except Exception:
                        pass

                mean_iv, iv_pct = self._compute_atm_iv_pct(calls, stock_price)
                if iv_pct is not None:
                    options_data["implied_volatility"] = f"{iv_pct:.1f}%"
                    options_data["implied_volatility_pct"] = iv_pct
                    options_data["volatility_regime"] = self._classify_iv_regime(iv_pct)

                if stock_price and stock_price > 0 and not calls.empty and not puts.empty:
                    try:
                        idx_c = (calls['strike'] - stock_price).abs().idxmin()
                        c_row = calls.loc[idx_c]
                        c_bid, c_ask = float(c_row.get('bid', 0) or 0), float(c_row.get('ask', 0) or 0)
                        c_price = (c_bid + c_ask) / 2.0 if (c_bid > 0 and c_ask > 0) else float(c_row.get('lastPrice', 0) or 0)

                        idx_p = (puts['strike'] - stock_price).abs().idxmin()
                        p_row = puts.loc[idx_p]
                        p_bid, p_ask = float(p_row.get('bid', 0) or 0), float(p_row.get('ask', 0) or 0)
                        p_price = (p_bid + p_ask) / 2.0 if (p_bid > 0 and p_ask > 0) else float(p_row.get('lastPrice', 0) or 0)

                        if c_price > 0 and p_price > 0:
                            straddle = round(c_price + p_price, 2)
                            em = round(0.85 * straddle, 2)
                            options_data["atm_straddle"] = straddle
                            options_data["expected_move"] = em
                            options_data["expected_move_pct"] = round((em / stock_price) * 100.0, 2)
                    except Exception:
                        pass

                if not options_data.get("expected_move") and mean_iv and stock_price and stock_price > 0:
                    em = round(stock_price * mean_iv * ((dte / 365.0) ** 0.5), 2)
                    options_data["expected_move"] = em
                    options_data["expected_move_pct"] = round(mean_iv * ((dte / 365.0) ** 0.5) * 100.0, 2)
                elif not options_data.get("expected_move_pct") and mean_iv:
                    options_data["expected_move_pct"] = round(mean_iv * ((dte / 365.0) ** 0.5) * 100.0, 2)
        except Exception as e:
            print(f"[GloomberbService] Options chain fetch warning for {symbol}: {e}")

        return options_data

    def fetch_insider_institutional(self, symbol: str) -> dict:
        """Sources Form 4 Insider transactions & 13F Institutional manager activity via Gloomberb CLI."""
        insider_data = {
            "insider_transactions": [],
            "top_institutional_holders": [],
            "institutional_ownership_pct": "N/A",
            "insider_ownership_pct": "N/A",
            "institutions_count": "N/A",
            "category": "InsiderInstitutional"
        }

        # 1. Native Gloomberb 13F Institutional Feed
        cli_13f = self.run_cli("13f", symbol)
        if cli_13f and isinstance(cli_13f, dict):
            summary = cli_13f.get("summary", {}) or {}
            inst_held = summary.get("institutionsPercentHeld")
            if inst_held is not None:
                insider_data["institutional_ownership_pct"] = f"{inst_held * 100:.2f}%"
            ins_held = summary.get("insidersPercentHeld")
            if ins_held is not None:
                insider_data["insider_ownership_pct"] = f"{ins_held * 100:.2f}%"
            insider_data["institutions_count"] = summary.get("institutionsCount", "N/A")

            for h in cli_13f.get("holders", [])[:5]:
                insider_data["top_institutional_holders"].append({
                    "name": h.get("name"),
                    "shares": h.get("shares"),
                    "percent_held": f"{h.get('percentHeld', 0) * 100:.2f}%" if h.get('percentHeld') else "N/A",
                    "report_date": h.get("reportDate"),
                    "change_shares": h.get("changeShares")
                })

        # 2. Native Gloomberb Insider Feed
        cli_insider = self.run_cli("insider", symbol)
        if cli_insider and isinstance(cli_insider, dict):
            for h in cli_insider.get("holders", [])[:4]:
                if h.get("ownerType") == "insider":
                    insider_data["insider_transactions"].append({
                        "insider": h.get("name"),
                        "position": "Insider / Director",
                        "transaction": f"Reported {h.get('shares')} shares held",
                        "shares": str(h.get("shares", "N/A"))
                    })

        # 3. YFinance Insider Transactions Supplemental
        try:
            ticker = yf.Ticker(symbol)
            insider_df = getattr(ticker, "insider_transactions", None)
            if insider_df is not None and not insider_df.empty:
                for idx, row in insider_df.head(4).iterrows():
                    insider_data["insider_transactions"].append({
                        "insider": str(row.get("Insider", "Executive")),
                        "position": str(row.get("Position", "Officer")),
                        "transaction": str(row.get("Text", "Transaction logged")),
                        "shares": str(row.get("Shares", "N/A"))
                    })
        except Exception:
            pass

        return insider_data

    def fetch_analyst_ratings(self, symbol: str) -> dict:
        """Sources Wall Street investment bank ratings, price targets, consensus, and estimates via gloomberb analyst."""
        analyst_data = {
            "symbol": symbol,
            "mean_target_price": "N/A",
            "median_target_price": "N/A",
            "high_target_price": "N/A",
            "low_target_price": "N/A",
            "recommendation_rating": "N/A",
            "recommendations_breakdown": {},
            "recent_major_bank_actions": [],
            "earnings_estimates": [],
            "category": "AnalystRatings"
        }

        cli_analyst = self.run_cli("analyst", symbol)
        if cli_analyst and isinstance(cli_analyst, dict):
            pt = cli_analyst.get("priceTarget", {}) or {}
            analyst_data["mean_target_price"] = round(float(pt.get("average", 0)), 2) if pt.get("average") else "N/A"
            analyst_data["median_target_price"] = round(float(pt.get("median", 0)), 2) if pt.get("median") else "N/A"
            analyst_data["high_target_price"] = round(float(pt.get("high", 0)), 2) if pt.get("high") else "N/A"
            analyst_data["low_target_price"] = round(float(pt.get("low", 0)), 2) if pt.get("low") else "N/A"
            analyst_data["recommendation_rating"] = round(float(cli_analyst.get("recommendationRating", 0)), 2) if cli_analyst.get("recommendationRating") else "N/A"

            recs = cli_analyst.get("recommendations", [])
            if recs and isinstance(recs, list):
                analyst_data["recommendations_breakdown"] = recs[0]

            ratings = cli_analyst.get("ratings", [])
            if ratings and isinstance(ratings, list):
                for r in ratings[:15]:
                    firm = r.get("firm", "")
                    action = r.get("action", "")
                    current = r.get("current", "")
                    tgt = r.get("currentPriceTarget")
                    dt = r.get("date", "")
                    analyst_data["recent_major_bank_actions"].append(
                        f"[{dt}] {firm}: {action} -> {current}" + (f" (Target: ${tgt})" if tgt else "")
                    )

            analyst_data["earnings_estimates"] = cli_analyst.get("earningsEstimates", [])[:3]

        return analyst_data

    def fetch_earnings(self, symbol: str) -> dict:
        """Sources upcoming earnings date, timing, EPS estimates, and revision trends via gloomberb earnings."""
        earnings_data = {
            "symbol": symbol,
            "earnings_date": "N/A",
            "earnings_call_date": "N/A",
            "timing": "N/A",
            "eps_estimate": "N/A",
            "eps_growth_yoy": "N/A",
            "revenue_estimate": "N/A",
            "eps_revisions_7d": {"up": 0, "down": 0},
            "eps_revisions_30d": {"up": 0, "down": 0},
            "category": "Earnings"
        }

        cli_earnings = self.run_cli("earnings", symbol)
        if cli_earnings and isinstance(cli_earnings, list) and len(cli_earnings) > 0:
            e = cli_earnings[0]
            earnings_data["earnings_date"] = e.get("earningsDate", "N/A")[:10] if e.get("earningsDate") else "N/A"
            earnings_data["earnings_call_date"] = e.get("earningsCallDate", "N/A")[:10] if e.get("earningsCallDate") else "N/A"
            earnings_data["timing"] = e.get("timing", "N/A")
            earnings_data["eps_estimate"] = round(float(e.get("epsEstimate", 0)), 2) if e.get("epsEstimate") is not None else "N/A"
            growth = e.get("epsGrowth")
            earnings_data["eps_growth_yoy"] = f"{growth * 100:+.2f}%" if growth is not None else "N/A"
            rev = e.get("revenueEstimate")
            earnings_data["revenue_estimate"] = f"${rev / 1e9:.2f}B" if rev else "N/A"
            earnings_data["eps_revisions_7d"] = {
                "up": e.get("epsRevisionUp7d", 0),
                "down": e.get("epsRevisionDown7d", 0)
            }
            earnings_data["eps_revisions_30d"] = {
                "up": e.get("epsRevisionUp30d", 0),
                "down": e.get("epsRevisionDown30d", 0)
            }

        return earnings_data

    def fetch_events(self, symbol: str) -> dict:
        """Sources historical quarterly earnings surprises, dividends, splits, and upcoming scheduled company events."""
        import datetime
        events_data = {
            "symbol": symbol,
            "historical_earnings_surprises": [],
            "recent_dividends": [],
            "upcoming_events": [],
            "days_to_next_event": None,
            "next_event_type": None,
            "next_event_date": None,
            "days_to_ex_dividend": None,
            "ex_dividend_date": None,
            "category": "Events"
        }

        today_dt = datetime.date.today()

        cli_events = self.run_cli("events", symbol)
        if cli_events and isinstance(cli_events, dict):
            surprises = cli_events.get("earnings", []) or []
            for s in surprises:
                if s.get("epsActual") is not None and s.get("epsEstimate") is not None:
                    sp = s.get("surprisePercent")
                    events_data["historical_earnings_surprises"].append({
                        "date": s.get("date"),
                        "estimate": s.get("epsEstimate"),
                        "actual": s.get("epsActual"),
                        "surprise_pct": f"{float(sp):+.2f}%" if sp is not None else "N/A"
                    })
            events_data["recent_dividends"] = cli_events.get("dividends", [])[:3]

            # Check CLI dividends for upcoming ex-dividend
            for div in cli_events.get("dividends", []):
                div_date_str = div.get("date") or div.get("exDate")
                if div_date_str:
                    try:
                        d_dt = datetime.datetime.strptime(str(div_date_str)[:10], "%Y-%m-%d").date()
                        diff = (d_dt - today_dt).days
                        if diff >= 0:
                            if events_data["days_to_ex_dividend"] is None or diff < events_data["days_to_ex_dividend"]:
                                events_data["days_to_ex_dividend"] = diff
                                events_data["ex_dividend_date"] = d_dt.isoformat()
                                events_data["upcoming_events"].append({
                                    "event_type": "EX_DIVIDEND",
                                    "date": d_dt.isoformat(),
                                    "days_to_event": diff,
                                    "description": f"Ex-dividend date (${div.get('amount', 'N/A')})"
                                })
                    except Exception:
                        pass

        # Supplemental upcoming company events from yfinance calendar / info
        try:
            ticker = yf.Ticker(symbol)
            cal = getattr(ticker, "calendar", None)
            ex_dt_val = None
            if isinstance(cal, dict):
                for k in ("Ex-Dividend Date", "Dividend Date", "exDividendDate"):
                    if k in cal and cal[k]:
                        ex_dt_val = cal[k]
                        break
            elif hasattr(cal, "empty") and not cal.empty:
                for k in ("Ex-Dividend Date", "Dividend Date"):
                    if k in cal.index:
                        ex_dt_val = cal.loc[k].iloc[0]
                        break

            if ex_dt_val is None:
                info = getattr(ticker, "info", {}) or {}
                ex_div_ts = info.get("exDividendDate")
                if ex_div_ts:
                    if isinstance(ex_div_ts, (int, float)):
                        ex_dt_val = datetime.date.fromtimestamp(ex_div_ts)
                    else:
                        ex_dt_val = str(ex_div_ts)

            if ex_dt_val is not None:
                if isinstance(ex_dt_val, (datetime.date, datetime.datetime)):
                    t_dt = ex_dt_val.date() if isinstance(ex_dt_val, datetime.datetime) else ex_dt_val
                else:
                    t_dt = datetime.datetime.strptime(str(ex_dt_val)[:10], "%Y-%m-%d").date()
                diff = (t_dt - today_dt).days
                if diff >= 0:
                    if events_data["days_to_ex_dividend"] is None or diff < events_data["days_to_ex_dividend"]:
                        events_data["days_to_ex_dividend"] = diff
                        events_data["ex_dividend_date"] = t_dt.isoformat()
                        events_data["upcoming_events"].append({
                            "event_type": "EX_DIVIDEND",
                            "date": t_dt.isoformat(),
                            "days_to_event": diff,
                            "description": "Ex-Dividend Date"
                        })
        except Exception:
            pass

        # Resolve nearest scheduled company event
        if events_data["upcoming_events"]:
            nearest = min(events_data["upcoming_events"], key=lambda e: e.get("days_to_event", 999))
            events_data["days_to_next_event"] = nearest.get("days_to_event")
            events_data["next_event_type"] = nearest.get("event_type")
            events_data["next_event_date"] = nearest.get("date")

        return events_data

    def fetch_market_indices(self) -> list:
        """Sources live quotes for major US benchmark indices (^GSPC, ^DJI, ^IXIC, ^RUT) via gloomberb indices."""
        cli_indices = self.run_cli("indices")
        indices_list = []
        if cli_indices and isinstance(cli_indices, list):
            for item in cli_indices:
                cp = item.get("changePercent")
                indices_list.append({
                    "symbol": item.get("symbol"),
                    "name": item.get("name"),
                    "price": item.get("price"),
                    "change_pct": f"{float(cp):+.2f}%" if cp is not None else "N/A"
                })
        return indices_list

    def fetch_market_movers(self, category: str = "active") -> list:
        """Sources market movers (gainers, losers, active, trending) via gloomberb movers <category>."""
        cli_movers = self.run_cli("movers", category)
        movers_list = []
        if cli_movers and isinstance(cli_movers, list):
            for m in cli_movers[:5]:
                cp = m.get("changePercent")
                movers_list.append({
                    "symbol": m.get("symbol"),
                    "name": m.get("name"),
                    "price": m.get("price"),
                    "change_pct": f"{float(cp):+.2f}%" if cp is not None else "N/A",
                    "volume_ratio": round(float(m.get("volumeRatio", 1.0)), 2) if m.get("volumeRatio") is not None else "N/A"
                })
        return movers_list

    def fetch_correlation(self, symbol_a: str, symbol_b: str) -> dict:
        """Computes 1-year statistical close-price correlation between two symbols via gloomberb correlation."""
        cor_data = {
            "symbol_a": symbol_a,
            "symbol_b": symbol_b,
            "correlation": "N/A",
            "samples": 0,
            "interpretation": "N/A"
        }
        cli_cor = self.run_cli("correlation", symbol_a, symbol_b)
        if cli_cor and isinstance(cli_cor, list) and len(cli_cor) > 0:
            item = cli_cor[0]
            val = item.get("correlation")
            if val is not None:
                r = round(float(val), 3)
                cor_data["correlation"] = r
                cor_data["samples"] = item.get("samples", 252)
                if r > 0.70:
                    cor_data["interpretation"] = "Strong Positive"
                elif r > 0.30:
                    cor_data["interpretation"] = "Moderate Positive"
                elif r < -0.30:
                    cor_data["interpretation"] = "Inverse / Hedged"
                else:
                    cor_data["interpretation"] = "Uncorrelated / Independent"
        return cor_data

    @staticmethod
    def _clean_positive_float(val):
        """Return positive finite float or None."""
        try:
            if val is None or isinstance(val, bool):
                return None
            fval = float(val)
            if math.isnan(fval) or math.isinf(fval) or fval <= 0.0:
                return None
            return fval
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _company_name_root(name: str) -> str:
        """Normalize a company name to strip legal suffixes and share-class labels."""
        if not name:
            return ""
        cleaned = re.sub(r"[^\w\s]", " ", str(name).lower())
        cleaned = re.sub(r"\bclass\s+[a-z0-9]+\b", " ", cleaned)
        suffixes = {
            "inc", "incorporated", "corp", "corporation", "co", "company",
            "ltd", "limited", "plc", "llc", "lp", "nv", "sa", "se", "ag",
            "holdings", "holding", "group", "the",
        }
        tokens = [t for t in cleaned.split() if t not in suffixes]
        return " ".join(tokens).strip()

    @classmethod
    def _extract_yf_valuation_metrics(cls, info: dict) -> dict:
        """Extract normalized valuation multiples and quality ratios from a yfinance info dict."""
        if not isinstance(info, dict):
            return {}
        metrics = {}
        name = info.get("shortName") or info.get("longName")
        if name:
            metrics["peer_name"] = str(name)

        fwd_pe = cls._clean_positive_float(info.get("forwardPE"))
        if fwd_pe is not None:
            metrics["forward_pe"] = round(fwd_pe, 2)

        ev = cls._clean_positive_float(info.get("enterpriseValue"))
        ebitda = cls._clean_positive_float(info.get("ebitda"))
        ev_ebitda = cls._clean_positive_float(info.get("enterpriseToEbitda"))
        if ev_ebitda is None and ev is not None and ebitda is not None:
            ev_ebitda = ev / ebitda
        if ev_ebitda is not None:
            metrics["ev_to_ebitda"] = round(ev_ebitda, 2)

        p_to_s = cls._clean_positive_float(info.get("priceToSalesTrailing12Months"))
        if p_to_s is not None:
            metrics["price_to_sales"] = round(p_to_s, 2)

        fcf = info.get("freeCashflow")
        rev = cls._clean_positive_float(info.get("totalRevenue"))
        if fcf is not None and not isinstance(fcf, bool) and rev is not None:
            try:
                fcf_val = float(fcf)
                if not math.isnan(fcf_val) and not math.isinf(fcf_val):
                    metrics["fcf_margin"] = round((fcf_val / rev) * 100.0, 2)
            except (TypeError, ValueError):
                pass

        debt = info.get("totalDebt")
        cash = info.get("totalCash")
        if debt is not None and cash is not None and ebitda is not None:
            try:
                debt_val = float(debt)
                cash_val = float(cash)
                if not (math.isnan(debt_val) or math.isnan(cash_val)):
                    metrics["net_debt_to_ebitda"] = round((debt_val - cash_val) / ebitda, 2)
            except (TypeError, ValueError):
                pass

        return metrics

    @staticmethod
    def _safe_ticker_info(symbol: str) -> dict:
        """Best-effort yfinance info lookup returning {} on errors."""
        try:
            info = yf.Ticker(symbol).info
            return info if isinstance(info, dict) else {}
        except Exception:
            return {}

    def resolve_peers_with_info(
        self,
        symbol: str,
        max_peers: int = 4,
        target_info: dict = None,
    ) -> tuple:
        """
        Globally resolve comparable same-industry peers for any ticker.

        Resolution order:
        1. Explicit curated overrides in PEER_MAP (for multi-segment mega-caps).
        2. Dynamic same-industry peers from yfinance Industry.top_companies,
           ranked by market-cap proximity and verified to have valuation data.
        3. Broad sector fallback (yfinance Sector.top_companies) only when the
           industry pool yields fewer than 2 non-self candidates.
        4. Empty list [] when no valid peers exist (never falls back to unrelated MSFT/GOOGL).
        """
        sym = str(symbol or "").strip().upper()
        if not sym or max_peers <= 0:
            return [], {}

        if sym in self.PEER_MAP:
            curated = [p.upper() for p in self.PEER_MAP[sym] if p.upper() != sym][:max_peers]
            return curated, {}

        info = target_info if isinstance(target_info, dict) and target_info else self._safe_ticker_info(sym)
        if not info:
            return [], {}

        industry_key = info.get("industryKey")
        sector_key = info.get("sectorKey")
        target_mcap = self._clean_positive_float(info.get("marketCap"))
        target_name_root = self._company_name_root(info.get("shortName") or info.get("longName") or "")
        base_sym = sym.split(".")[0].split("-")[0]

        def _is_same_entity_symbol(cand: str) -> bool:
            cu = str(cand or "").strip().upper()
            if not cu or cu == sym:
                return True
            return cu.split(".")[0].split("-")[0] == base_sym

        candidates = []
        if industry_key:
            try:
                ind_df = yf.Industry(industry_key).top_companies
                if ind_df is not None and not ind_df.empty:
                    for idx_sym in ind_df.index:
                        cu = str(idx_sym).strip().upper()
                        if not _is_same_entity_symbol(cu) and cu not in candidates:
                            candidates.append(cu)
            except Exception:
                pass

        # Fall back to sector only if industry pool cannot supply at least 2 candidates
        if len(candidates) < 2 and sector_key:
            try:
                sec_df = yf.Sector(sector_key).top_companies
                if sec_df is not None and not sec_df.empty:
                    for idx_sym in sec_df.index:
                        cu = str(idx_sym).strip().upper()
                        if not _is_same_entity_symbol(cu) and cu not in candidates:
                            candidates.append(cu)
            except Exception:
                pass

        candidates = candidates[:12]
        if not candidates:
            return [], {}

        peer_info_cache = {}
        with ThreadPoolExecutor(max_workers=min(6, len(candidates))) as executor:
            futures = {c: executor.submit(self._safe_ticker_info, c) for c in candidates}
            for c, fut in futures.items():
                try:
                    peer_info_cache[c] = fut.result() or {}
                except Exception:
                    peer_info_cache[c] = {}

        scored = []
        for idx, c in enumerate(candidates):
            c_info = peer_info_cache.get(c, {})
            if not c_info:
                continue

            # Exclude dual-class shares of the same company (e.g., GOOG vs GOOGL)
            c_name_root = self._company_name_root(c_info.get("shortName") or c_info.get("longName") or "")
            if target_name_root and c_name_root:
                if c_name_root == target_name_root or (
                    len(target_name_root) >= 5
                    and (c_name_root.startswith(target_name_root) or target_name_root.startswith(c_name_root))
                ):
                    continue

            has_fwd_pe = self._clean_positive_float(c_info.get("forwardPE")) is not None
            has_ev_ebitda = (
                self._clean_positive_float(c_info.get("enterpriseToEbitda")) is not None
                or (
                    self._clean_positive_float(c_info.get("enterpriseValue")) is not None
                    and self._clean_positive_float(c_info.get("ebitda")) is not None
                )
            )
            if not has_fwd_pe and not has_ev_ebitda:
                continue

            c_mcap = self._clean_positive_float(c_info.get("marketCap"))
            if target_mcap is not None and c_mcap is not None:
                dist = abs(math.log(c_mcap / target_mcap))
            else:
                dist = float(idx) + 100.0
            scored.append((dist, idx, c))

        scored.sort(key=lambda item: (item[0], item[1]))
        selected = [item[2] for item in scored[:max_peers]]
        return selected, {p: peer_info_cache[p] for p in selected if p in peer_info_cache}

    def resolve_peers(self, symbol: str, max_peers: int = 4, target_info: dict = None) -> list:
        """Public helper returning resolved comparable peer tickers for any symbol."""
        peers, _ = self.resolve_peers_with_info(symbol, max_peers=max_peers, target_info=target_info)
        return peers

    def fetch_peer_valuation(self, symbol: str) -> dict:
        """Sources EV/EBITDA, Price/Sales, Price/Free Cash Flow, and statistical correlations against direct peers."""
        valuation = {
            "enterprise_value": "N/A",
            "ev_to_ebitda": "N/A",
            "price_to_sales": "N/A",
            "price_to_free_cash_flow": "N/A",
            "direct_peer_benchmarks": [],
            "category": "PeerValuation"
        }

        # 1. Target ticker valuation (CLI first, yfinance enrichment for missing fields)
        target_val = self.run_cli("valuation", symbol)
        target_info = self._safe_ticker_info(symbol)
        if target_info.get("industry"):
            valuation["industry"] = target_info.get("industry")
        if target_info.get("sector"):
            valuation["sector"] = target_info.get("sector")

        if target_val and isinstance(target_val, dict):
            fund = target_val.get("fundamentals", {}) or {}
            ev = self._clean_positive_float(fund.get("enterpriseValue"))
            ebitda = self._clean_positive_float(fund.get("ebitda"))
            rev = self._clean_positive_float(fund.get("revenue"))
            if ev is not None:
                valuation["enterprise_value"] = f"${ev / 1e9:.2f}B"
            if ev is not None and ebitda is not None:
                valuation["ev_to_ebitda"] = round(ev / ebitda, 2)
            fcf = fund.get("freeCashFlow")
            q = target_val.get("quote", {}) or {}
            mcap = self._clean_positive_float(q.get("marketCap"))
            if fcf and mcap and fcf > 0:
                valuation["price_to_free_cash_flow"] = f"{mcap / fcf:.2f}x"
            if mcap is not None and rev is not None:
                valuation["price_to_sales"] = round(mcap / rev, 2)

        if target_info:
            if valuation["enterprise_value"] == "N/A":
                t_ev = self._clean_positive_float(target_info.get("enterpriseValue"))
                if t_ev is not None:
                    valuation["enterprise_value"] = f"${t_ev / 1e9:.2f}B"
            if valuation["ev_to_ebitda"] == "N/A":
                t_ev_ebitda = self._clean_positive_float(target_info.get("enterpriseToEbitda"))
                if t_ev_ebitda is None:
                    t_ev = self._clean_positive_float(target_info.get("enterpriseValue"))
                    t_ebitda = self._clean_positive_float(target_info.get("ebitda"))
                    if t_ev is not None and t_ebitda is not None:
                        t_ev_ebitda = t_ev / t_ebitda
                if t_ev_ebitda is not None:
                    valuation["ev_to_ebitda"] = round(t_ev_ebitda, 2)
            if valuation["price_to_sales"] == "N/A":
                t_ps = self._clean_positive_float(target_info.get("priceToSalesTrailing12Months"))
                if t_ps is not None:
                    valuation["price_to_sales"] = round(t_ps, 2)
            if valuation["price_to_free_cash_flow"] == "N/A":
                t_mcap = self._clean_positive_float(target_info.get("marketCap"))
                t_fcf = self._clean_positive_float(target_info.get("freeCashflow"))
                if t_mcap is not None and t_fcf is not None:
                    valuation["price_to_free_cash_flow"] = f"{t_mcap / t_fcf:.2f}x"

        # 2. Dynamically resolve direct industry peers (no unrelated MSFT/GOOGL fallback)
        peers, peer_info_cache = self.resolve_peers_with_info(symbol, max_peers=4, target_info=target_info)
        if not peers:
            return valuation

        def _build_peer_item(peer: str) -> dict:
            peer_item = {
                "peer_symbol": peer,
                "forward_pe": "N/A",
                "ev_to_ebitda": "N/A",
                "price_to_sales": "N/A",
                "correlation_1y": "N/A",
            }
            cor = self.fetch_correlation(symbol, peer)
            if cor.get("correlation") != "N/A":
                peer_item["correlation_1y"] = f"{cor['correlation']} ({cor['interpretation']})"

            p_val = self.run_cli("valuation", peer)
            if p_val and isinstance(p_val, dict):
                p_fund = p_val.get("fundamentals", {}) or {}
                p_quote = p_val.get("quote", {}) or {}
                if p_fund.get("forwardPE"):
                    peer_item["forward_pe"] = round(float(p_fund["forwardPE"]), 2)
                p_ev = self._clean_positive_float(p_fund.get("enterpriseValue"))
                p_ebitda = self._clean_positive_float(p_fund.get("ebitda"))
                if p_ev is not None and p_ebitda is not None:
                    peer_item["ev_to_ebitda"] = round(float(p_ev / p_ebitda), 2)
                p_fcf = p_fund.get("freeCashFlow")
                p_rev = self._clean_positive_float(p_fund.get("revenue"))
                p_mcap = self._clean_positive_float(p_quote.get("marketCap"))
                if p_mcap is not None and p_rev is not None:
                    peer_item["price_to_sales"] = round(float(p_mcap / p_rev), 2)
                if p_fcf is not None and p_rev is not None:
                    peer_item["fcf_margin"] = round(float((p_fcf / p_rev) * 100.0), 2)
                p_debt = p_fund.get("totalDebt")
                p_cash = p_fund.get("totalCash")
                if p_debt is not None and p_cash is not None and p_ebitda is not None:
                    peer_item["net_debt_to_ebitda"] = round(float((p_debt - p_cash) / p_ebitda), 2)

            # Enrich missing peer metrics from yfinance (cached during resolution or fetched for PEER_MAP)
            p_info = peer_info_cache.get(peer)
            if p_info is None:
                p_info = self._safe_ticker_info(peer)
            if p_info:
                yf_metrics = self._extract_yf_valuation_metrics(p_info)
                for key, val in yf_metrics.items():
                    if key not in peer_item or peer_item[key] == "N/A":
                        peer_item[key] = val

            return peer_item

        with ThreadPoolExecutor(max_workers=min(4, len(peers))) as executor:
            futures = [executor.submit(_build_peer_item, peer) for peer in peers]
            for fut in futures:
                valuation["direct_peer_benchmarks"].append(fut.result())

        return valuation

    def fetch_profile(self, symbol: str) -> dict:
        """Sources Company Description, Product Architecture, Shares Outstanding, and Returns via gloomberb ticker CLI."""
        profile_data = {
            "description": "N/A",
            "sector": "N/A",
            "industry": "N/A",
            "shares_outstanding": "N/A",
            "peg_ratio": "N/A",
            "return_1y": "N/A",
            "return_3y": "N/A",
            "category": "Profile"
        }
        cli_ticker = self.run_cli("ticker", symbol)
        if cli_ticker and isinstance(cli_ticker, dict):
            prof = cli_ticker.get("profile", {}) or {}
            fund = cli_ticker.get("fundamentals", {}) or {}
            profile_data["description"] = prof.get("description", "N/A")
            profile_data["sector"] = prof.get("sector", "N/A")
            profile_data["industry"] = prof.get("industry", "N/A")
            profile_data["shares_outstanding"] = fund.get("sharesOutstanding", "N/A")
            profile_data["peg_ratio"] = fund.get("pegRatio", "N/A")
            if fund.get("return1Y") is not None:
                profile_data["return_1y"] = f"{fund.get('return1Y') * 100:.2f}%"
            if fund.get("return3Y") is not None:
                profile_data["return_3y"] = f"{fund.get('return3Y') * 100:.2f}%"
        return profile_data

    def compare_symbols(self, symbols: list) -> list:
        """Compares multiple symbols via gloomberb compare <symbol...>."""
        if not symbols:
            return []
        cli_comp = self.run_cli("compare", *symbols)
        if cli_comp and isinstance(cli_comp, list):
            return cli_comp
        return []

    def search_symbols(self, query: str) -> list:
        """Searches tickers and company names via gloomberb search or provider-search."""
        res = self.run_cli("provider-search", query) or self.run_cli("search", query)
        return res if isinstance(res, list) else []

    def get_watchlist(self) -> list:
        """Fetches terminal watchlists via gloomberb watchlist list."""
        res = self.run_cli("watchlist", "list")
        return res if isinstance(res, list) else []

    def get_portfolio(self) -> dict:
        """Fetches terminal portfolios via gloomberb portfolio list."""
        res = self.run_cli("portfolio", "list")
        return res if isinstance(res, dict) else {}

    def get_all_gloomberb_data(self, symbol: str) -> dict:
        """
        Gloomberb Top Node Aggregator:
        Ingests the complete spectrum of Gloomberb functionalities concurrently using ThreadPoolExecutor:
        Quotes, News, Filings, Financials, Options Flow, Insiders/13F, Peer Valuation,
        Analyst Research, Earnings Calendar, Historical Surprises, Macro Econ,
        Sector Benchmarks, Benchmark Indices, Market Movers, and Correlations.
        """
        from concurrent.futures import ThreadPoolExecutor

        print(f"[GloomberbService] Ingesting comprehensive Gloomberb data stream via official CLI for {symbol}...")

        with ThreadPoolExecutor(max_workers=5) as executor:
            fut_quote = executor.submit(self.fetch_quote, symbol)
            fut_news = executor.submit(self.fetch_news, symbol)
            fut_filings = executor.submit(self.fetch_filings, symbol)
            fut_financials = executor.submit(self.fetch_financials, symbol)
            fut_options = executor.submit(self.fetch_options_chain, symbol)
            fut_insider = executor.submit(self.fetch_insider_institutional, symbol)
            fut_peer_val = executor.submit(self.fetch_peer_valuation, symbol)
            fut_analyst = executor.submit(self.fetch_analyst_ratings, symbol)
            fut_earnings = executor.submit(self.fetch_earnings, symbol)
            fut_events = executor.submit(self.fetch_events, symbol)
            fut_profile = executor.submit(self.fetch_profile, symbol)
            fut_macro = executor.submit(self.fetch_macro_econ)
            fut_indices = executor.submit(self.fetch_market_indices)
            fut_movers = executor.submit(self.fetch_market_movers, "active")
            fut_spy_cor = executor.submit(self.fetch_correlation, symbol, "SPY")

            quote = fut_quote.result()
            news = fut_news.result()
            filings = fut_filings.result()
            financials = fut_financials.result()
            options = fut_options.result()
            insider = fut_insider.result()
            peer_val = fut_peer_val.result()
            analyst_ratings = fut_analyst.result()
            earnings = fut_earnings.result()
            events = fut_events.result()
            profile = fut_profile.result()
            macro_econ = fut_macro.result()
            market_indices = fut_indices.result()
            market_movers = fut_movers.result()
            spy_correlation = fut_spy_cor.result()

        sector_name = profile.get("sector", "Technology")
        if sector_name == "N/A" and isinstance(peer_val, dict) and peer_val.get("sector"):
            sector_name = peer_val.get("sector")
        sector_etf = self.SECTOR_ETF_MAP.get(sector_name, "SPY")
        peer_symbols = [
            p.get("peer_symbol")
            for p in (peer_val.get("direct_peer_benchmarks", []) if isinstance(peer_val, dict) else [])
            if isinstance(p, dict) and p.get("peer_symbol")
        ]

        with ThreadPoolExecutor(max_workers=2) as sec_executor:
            fut_sec_bench = sec_executor.submit(self.fetch_sector_benchmark, sector_name)
            fut_sec_news = sec_executor.submit(
                self.fetch_sector_news,
                symbol,
                sector_name=sector_name,
                sector_etf=sector_etf,
                peer_symbols=peer_symbols,
            )
            sector_bench = fut_sec_bench.result()
            sector_news = fut_sec_news.result()

        # Deduplicate sector_news against direct ticker news titles
        ticker_titles = {(n.get("title") or "").strip().lower() for n in (news or [])}
        sector_news = [
            sn for sn in (sector_news or [])
            if (sn.get("title") or "").strip().lower() not in ticker_titles
        ]

        return {
            "symbol": symbol,
            "quote": quote,
            "news": news,
            "sector_news": sector_news,
            "filings": filings,
            "financials": financials,
            "options": options,
            "insider_institutional": insider,
            "peer_valuation": peer_val,
            "analyst_ratings": analyst_ratings,
            "earnings": earnings,
            "events": events,
            "profile": profile,
            "macro_econ": macro_econ,
            "sector_benchmark": sector_bench,
            "market_indices": market_indices,
            "market_movers": market_movers,
            "market_spy_correlation": spy_correlation,
            "data_source_status": {
                "news": "available" if news else "source_unavailable",
                "sector_news": "available" if sector_news else "source_unavailable",
                "filings": "available" if filings else "source_unavailable"
            }
        }
