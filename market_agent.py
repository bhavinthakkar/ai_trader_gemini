import pandas as pd
import ta
import yfinance as yf
from ticker_resolver import resolve_symbol

class MarketAgent:
    """
    Market Agent: Collects price action history, 5-day velocity, 
    technical indicators (RSI14, EMA20, EMA50, ATR), and forward fundamental metrics.
    Supports US, European (gettex / EIX / XETRA) tickers, ISINs, and WKNs.
    """
    
    def analyze(self, symbol: str, prefer_exchange: str = "AUTO", force_european: bool = False) -> dict:
        resolved = resolve_symbol(symbol, prefer_exchange=prefer_exchange, force_european=force_european)
        query_sym = resolved["symbol"]

        if query_sym != symbol:
            print(f"[MarketAgent] Sourcing '{symbol}' as '{query_sym}' ({resolved.get('exchange', 'Exchange')}) | Currency: {resolved.get('currency_symbol', '$')}")
        else:
            print(f"[MarketAgent] Fetching technicals and fundamentals for {symbol}...")

        try:
            ticker = yf.Ticker(query_sym)
            df = ticker.history(period="6mo", interval="1d")

            # Fallback to underlying US symbol if European quote is empty or delisted on Yahoo Finance
            if (df.empty or len(df.dropna(subset=["Close"])) < 20) and resolved.get("underlying_symbol") and resolved["underlying_symbol"] != query_sym:
                fallback_sym = resolved["underlying_symbol"]
                print(f"[MarketAgent] Price data unavailable for '{query_sym}'; attempting fallback to underlying '{fallback_sym}'...")
                ticker_fb = yf.Ticker(fallback_sym)
                df_fb = ticker_fb.history(period="6mo", interval="1d")
                if not df_fb.empty and len(df_fb.dropna(subset=["Close"])) >= 20:
                    query_sym = fallback_sym
                    ticker = ticker_fb
                    df = df_fb

            if df.empty:
                return {}

            df = df.dropna(subset=["Close"])
            if len(df) < 20:
                return {}

            df["RSI"] = ta.momentum.RSIIndicator(close=df["Close"], window=14).rsi()
            df["EMA20"] = ta.trend.EMAIndicator(close=df["Close"], window=20).ema_indicator()
            df["EMA50"] = ta.trend.EMAIndicator(close=df["Close"], window=50).ema_indicator()
            atr = ta.volatility.AverageTrueRange(high=df["High"], low=df["Low"], close=df["Close"], window=14)
            df["ATR"] = atr.average_true_range()

            latest = df.iloc[-1]
            price = latest["Close"]
            rsi = latest["RSI"]
            ema20 = latest["EMA20"]
            ema50 = latest["EMA50"]
            atr_val = latest["ATR"]

            if pd.isna(price):
                return {}

            # Short-term 5-day price return %
            price_5d_ago = df["Close"].iloc[-6] if len(df) >= 6 else df["Close"].iloc[0]
            change_5d_pct = ((price - price_5d_ago) / price_5d_ago) * 100

            # Volume & Liquidity dynamics (RVOL & 20-day volume average)
            volume = int(latest["Volume"]) if "Volume" in df and not pd.isna(latest["Volume"]) else 0
            vol_20d_mean = float(df["Volume"].tail(20).mean()) if "Volume" in df and len(df) >= 20 else None
            rvol_20d = round(volume / vol_20d_mean, 2) if (vol_20d_mean and vol_20d_mean > 0) else 1.0
            avg_dollar_vol_20d = round(float((df["Close"] * df["Volume"]).tail(20).mean()), 0) if "Volume" in df and len(df) >= 20 else None

            # 20-day Channel Extremes (Breakout / Support / Resistance levels)
            high_20d = round(float(df["High"].tail(20).max()), 2) if len(df) >= 20 else round(float(price), 2)
            low_20d = round(float(df["Low"].tail(20).min()), 2) if len(df) >= 20 else round(float(price), 2)

            # 20-day Realized / Historical Volatility (annualized %)
            hv_20d = None
            if len(df) >= 20:
                try:
                    daily_ret = df["Close"].pct_change().dropna().tail(20)
                    if not daily_ret.empty and daily_ret.std() > 0:
                        hv_20d = round(float(daily_ret.std() * (252 ** 0.5) * 100.0), 2)
                except Exception:
                    hv_20d = None

            # Quantitative stop-loss and swing target price levels (2.5x ATR stops + 4.5x ATR = 1.8R scaled targets
            # to survive choppy intraday swings without premature noise shakeouts)
            suggested_stop_loss = round(float(price - (2.5 * atr_val)), 2) if atr_val else round(float(price * 0.92), 2)
            suggested_target_price = round(float(price + (4.5 * atr_val)), 2) if atr_val else round(float(price * 1.14), 2)
            suggested_short_stop_loss = round(float(price + (2.5 * atr_val)), 2) if atr_val else round(float(price * 1.08), 2)
            suggested_short_target_price = round(float(price - (4.5 * atr_val)), 2) if atr_val else round(float(price * 0.86), 2)

            # Forward fundamentals & analyst consensus
            try:
                info = ticker.info or {}
            except Exception:
                info = {}

            # Days until next quarterly earnings announcement & scheduled events
            days_to_earnings = None
            days_to_ex_dividend = None
            ex_dividend_date = None
            try:
                import datetime
                cal = getattr(ticker, "calendar", None)
                if cal is not None:
                    # calendar can be dict or DataFrame
                    e_date = None
                    if isinstance(cal, dict) and "Earnings Date" in cal:
                        raw_dates = cal["Earnings Date"]
                        if isinstance(raw_dates, list) and len(raw_dates) > 0:
                            e_date = raw_dates[0]
                        elif raw_dates:
                            e_date = raw_dates
                    elif isinstance(cal, pd.DataFrame) and not cal.empty:
                        if "Earnings Date" in cal.index:
                            e_date = cal.loc["Earnings Date"].iloc[0]
                    
                    if e_date is not None:
                        if isinstance(e_date, (datetime.date, datetime.datetime)):
                            target_dt = e_date.date() if isinstance(e_date, datetime.datetime) else e_date
                        else:
                            target_dt = pd.to_datetime(str(e_date)).date()
                        now_dt = datetime.date.today()
                        diff = (target_dt - now_dt).days
                        if diff >= 0:
                            days_to_earnings = int(diff)

                    # Check for Ex-Dividend Date in calendar
                    ex_dt_val = None
                    if isinstance(cal, dict):
                        for k in ("Ex-Dividend Date", "Dividend Date", "exDividendDate"):
                            if k in cal and cal[k]:
                                ex_dt_val = cal[k]
                                break
                    elif isinstance(cal, pd.DataFrame) and not cal.empty:
                        for k in ("Ex-Dividend Date", "Dividend Date"):
                            if k in cal.index:
                                ex_dt_val = cal.loc[k].iloc[0]
                                break

                    if ex_dt_val is not None:
                        t_dt = ex_dt_val.date() if isinstance(ex_dt_val, (datetime.date, datetime.datetime)) else pd.to_datetime(str(ex_dt_val)).date()
                        now_dt = datetime.date.today()
                        diff = (t_dt - now_dt).days
                        if diff >= 0:
                            days_to_ex_dividend = int(diff)
                            ex_dividend_date = t_dt.isoformat()

                if days_to_ex_dividend is None:
                    ex_div_ts = info.get("exDividendDate")
                    if ex_div_ts:
                        if isinstance(ex_div_ts, (int, float)):
                            t_dt = datetime.date.fromtimestamp(ex_div_ts)
                        else:
                            t_dt = pd.to_datetime(str(ex_div_ts)).date()
                        now_dt = datetime.date.today()
                        diff = (t_dt - now_dt).days
                        if diff >= 0:
                            days_to_ex_dividend = int(diff)
                            ex_dividend_date = t_dt.isoformat()
            except Exception:
                pass

            # S&P 500 Market Benchmark (SPY) 5-day relative return comparison
            market_5d_pct = "N/A"
            relative_alpha_5d = "N/A"
            try:
                spy_df = yf.Ticker("SPY").history(period="1mo", interval="1d")
                if not spy_df.empty and len(spy_df) >= 6:
                    spy_latest = spy_df["Close"].iloc[-1]
                    spy_5d_ago = spy_df["Close"].iloc[-6]
                    spy_change = ((spy_latest - spy_5d_ago) / spy_5d_ago) * 100
                    market_5d_pct = f"{spy_change:+.2f}%"
                    rel_diff = change_5d_pct - spy_change
                    relative_alpha_5d = f"{rel_diff:+.2f}%"
            except Exception:
                pass

            forward_pe = info.get("forwardPE")
            profit_margins = info.get("profitMargins")
            earnings_growth = info.get("earningsGrowth")
            rev_growth = info.get("revenueGrowth")
            target_mean_price = info.get("targetMeanPrice")
            recommendation_key = info.get("recommendationKey")

            # Fallback to underlying asset for cross-listed dual equities (e.g. NVD.DE -> NVDA)
            underlying_sym = resolved.get("underlying_symbol")
            if underlying_sym and underlying_sym != query_sym and (not forward_pe or not recommendation_key or not rev_growth):
                try:
                    u_info = yf.Ticker(underlying_sym).info or {}
                    forward_pe = forward_pe or u_info.get("forwardPE")
                    profit_margins = profit_margins if profit_margins is not None else u_info.get("profitMargins")
                    earnings_growth = earnings_growth if earnings_growth is not None else u_info.get("earningsGrowth")
                    rev_growth = rev_growth if rev_growth is not None else u_info.get("revenueGrowth")
                    recommendation_key = recommendation_key or u_info.get("recommendationKey")
                    target_mean_price = target_mean_price or u_info.get("targetMeanPrice")
                except Exception:
                    pass

            is_fallback = (query_sym != resolved.get("symbol"))
            final_curr = "USD" if is_fallback else resolved.get("currency", "USD")
            final_curr_sym = "$" if is_fallback else resolved.get("currency_symbol", "$")
            final_is_eu = False if is_fallback else resolved.get("is_european", False)
            final_venue = "US Exchange (NYSE/NASDAQ)" if is_fallback else resolved.get("exchange", "")

            return {
                "symbol": query_sym,
                "input_symbol": symbol,
                "underlying_symbol": resolved.get("underlying_symbol", query_sym),
                "company_name": resolved.get("company_name", query_sym),
                "currency": final_curr,
                "currency_symbol": final_curr_sym,
                "isin": resolved.get("isin", ""),
                "exchange": final_venue,
                "is_european": final_is_eu,
                "current_price": round(float(price), 2),
                "change_5d_pct": f"{change_5d_pct:+.2f}%",
                "market_spy_5d_pct": market_5d_pct,
                "relative_alpha_5d": relative_alpha_5d,
                "rsi14": round(float(rsi), 2) if not pd.isna(rsi) else None,
                "ema20": round(float(ema20), 2) if not pd.isna(ema20) else None,
                "ema50": round(float(ema50), 2) if not pd.isna(ema50) else None,
                "atr": round(float(atr_val), 2) if not pd.isna(atr_val) else None,
                "volume": volume,
                "vol_20d_mean": int(vol_20d_mean) if vol_20d_mean else None,
                "rvol_20d": rvol_20d,
                "avg_dollar_vol_20d": avg_dollar_vol_20d,
                "high_20d": high_20d,
                "low_20d": low_20d,
                "suggested_stop_loss": suggested_stop_loss,
                "suggested_target_price": suggested_target_price,
                "suggested_short_stop_loss": suggested_short_stop_loss,
                "suggested_short_target_price": suggested_short_target_price,
                "days_to_earnings": days_to_earnings,
                "days_to_ex_dividend": days_to_ex_dividend,
                "ex_dividend_date": ex_dividend_date,
                "days_to_next_event": days_to_ex_dividend,
                "next_event_type": "EX_DIVIDEND" if days_to_ex_dividend is not None else None,
                "next_event_date": ex_dividend_date,
                "hv_20d": hv_20d,
                "forward_pe": round(float(forward_pe), 2) if forward_pe else "N/A",
                "profit_margins": f"{profit_margins * 100:.1f}%" if profit_margins else "N/A",
                "earnings_growth_yoy": f"{earnings_growth * 100:.1f}%" if earnings_growth else "N/A",
                "revenue_growth_yoy": f"{rev_growth * 100:.1f}%" if rev_growth else "N/A",
                "wall_street_consensus": recommendation_key.upper() if recommendation_key else "N/A",
                "target_price": suggested_target_price,
                "analyst_target_price": round(float(target_mean_price), 2) if target_mean_price else None
            }
        except Exception as e:
            print(f"[MarketAgent] Error analyzing {symbol}: {e}")
            return {}
