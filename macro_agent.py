import os
import io
import copy
import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional

class MacroDataAgent:
    """
    Macro Data Agent (marco_data / macro_data): Collects macroeconomic context from FRED
    (Federal Reserve Economic Data), corporate credit spreads (ICE BofA OAS),
    USD valuation (Broad USD & DXY), credit ETF appetite proxies, and CFTC COT positioning.
    """

    FRED_SERIES = {
        "DGS10": "10-Year Treasury Yield",
        "DGS2": "2-Year Treasury Yield",
        "T10Y2Y": "10Y-2Y Yield Curve Spread",
        "DFII10": "10-Year Real Interest Rate (TIPS)",
        "FEDFUNDS": "Federal Funds Effective Rate",
        "UNRATE": "Unemployment Rate",
        "BAMLH0A0HYM2": "ICE BofA US High Yield OAS",
        "BAMLH0A1HYBB": "ICE BofA BB US High Yield OAS",
        "BAMLC0A4CBBB": "ICE BofA BBB US Corporate OAS",
        "BAMLC0A0CM": "ICE BofA US Corporate IG OAS",
        "DTWEXBGS": "Nominal Broad U.S. Dollar Index",
    }

    CREDIT_TIER_SERIES = {
        "HY": "BAMLH0A0HYM2",
        "BB": "BAMLH0A1HYBB",
        "BBB": "BAMLC0A4CBBB",
        "IG": "BAMLC0A0CM",
    }

    CFTC_COT_URL = "https://www.cftc.gov/dea/newcot/FinFutWk.txt"
    _cache: Optional[Dict[str, Any]] = None
    _cache_timestamp: float = 0
    CACHE_DURATION: float = 3600  # 1 hour cache for macro indicators

    def __init__(self):
        self.fred_api_key = os.getenv("FRED_API_KEY", "").strip()

    @staticmethod
    def _summarize_series(values_newest_first: List[float], latest_date: str) -> Optional[Dict[str, Any]]:
        """Computes latest value, 5d/20d deltas, and 1Y (252-obs) percentile & z-score."""
        if not values_newest_first:
            return None
        val = float(values_newest_first[0])
        change_5d = None
        if len(values_newest_first) >= 6:
            change_5d = val - float(values_newest_first[5])
        elif len(values_newest_first) == 5:
            change_5d = val - float(values_newest_first[4])

        change_20d = (val - float(values_newest_first[20])) if len(values_newest_first) >= 21 else None

        percentile_1y = None
        zscore_1y = None
        window = values_newest_first[:252]
        if len(window) >= 60:
            percentile_1y = round((sum(1 for x in window if x <= val) / len(window)) * 100.0, 1)
            mean_v = float(np.mean(window))
            std_v = float(np.std(window, ddof=0))
            if std_v > 1e-12:
                zscore_1y = round((val - mean_v) / std_v, 2)

        return {
            "date": str(latest_date),
            "value": val,
            "change_5d": change_5d,
            "change_20d": change_20d,
            "percentile_1y": percentile_1y,
            "zscore_1y": zscore_1y,
        }

    def fetch_single_fred_series(self, series_id: str) -> tuple:
        """
        Fetches the latest value, date, 5d/20d deltas, and 1Y distribution stats for a single FRED series.
        """
        short_fallback = None

        # 1. Primary: Native Gloomberb FRED CLI terminal engine
        try:
            from gloomberb_service import GloomberbService
            gb = GloomberbService()
            obs = gb.fetch_fred_series(series_id)
            if obs and isinstance(obs, list) and len(obs) > 0:
                valid_obs = [item for item in obs if item.get("value") is not None and str(item.get("value")) != "."]
                if valid_obs:
                    vals = [float(item["value"]) for item in valid_obs]
                    summary = self._summarize_series(vals, str(valid_obs[0].get("date")))
                    if len(vals) >= 60:
                        return series_id, summary
                    short_fallback = short_fallback or summary
        except Exception as e:
            print(f"[MacroDataAgent] Gloomberb FRED series warning for {series_id}: {e}")

        # 2. Try official FRED API if key exists
        if self.fred_api_key:
            try:
                url = (
                    f"https://api.stlouisfed.org/fred/series/observations"
                    f"?series_id={series_id}&api_key={self.fred_api_key}"
                    f"&file_type=json&sort_order=desc&limit=260"
                )
                res = requests.get(url, timeout=5)
                if res.status_code == 200:
                    obs = res.json().get("observations", [])
                    valid_obs = [item for item in obs if item.get("value") and item.get("value") != "."]
                    if valid_obs:
                        vals = [float(item["value"]) for item in valid_obs]
                        summary = self._summarize_series(vals, str(valid_obs[0].get("date")))
                        if len(vals) >= 60:
                            return series_id, summary
                        short_fallback = short_fallback or summary
            except Exception as e:
                print(f"[MacroDataAgent] FRED API error for {series_id}: {e}")

        # 3. Direct public CSV fallback
        try:
            csv_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
            res = requests.get(csv_url, timeout=6, headers={"User-Agent": "AITrader/1.0 (contact@aitrader.com)"})
            if res.status_code == 200:
                df = pd.read_csv(io.StringIO(res.text))
                df = df.dropna()
                df = df[df[series_id].astype(str) != "."]
                if not df.empty:
                    vals_asc = [float(v) for v in df[series_id].tolist()]
                    vals_desc = list(reversed(vals_asc))
                    latest_date = str(df.iloc[-1]["observation_date"])
                    return series_id, self._summarize_series(vals_desc, latest_date)
        except Exception as e:
            print(f"[MacroDataAgent] Public FRED CSV fetch error for {series_id}: {e}")

        return series_id, short_fallback

    def fetch_market_credit_and_dollar(self) -> Dict[str, Any]:
        """Fetches DXY and credit ETF (HYG/LQD/IEF) 1Y series via yfinance with safe fallback."""
        empty_result: Dict[str, Any] = {
            "dxy": None,
            "hyg_vs_lqd_pct": None,
            "lqd_vs_ief_pct": None,
        }
        try:
            tickers = ["DX-Y.NYB", "HYG", "LQD", "IEF"]
            df = yf.download(tickers, period="1y", progress=False, auto_adjust=True)
            if df is None or df.empty:
                return empty_result

            close = df["Close"] if isinstance(df.columns, pd.MultiIndex) and "Close" in df.columns.get_level_values(0) else df
            if close is None or close.empty:
                return empty_result

            def _series_for(sym: str) -> List[float]:
                if sym not in close.columns:
                    return []
                s = close[sym].dropna()
                return [float(x) for x in s.tolist()]

            def _ret_20d_pct(vals_asc: List[float]) -> Optional[float]:
                if len(vals_asc) < 21 or vals_asc[-21] <= 0:
                    return None
                return round(((vals_asc[-1] / vals_asc[-21]) - 1.0) * 100.0, 2)

            dxy_vals = _series_for("DX-Y.NYB")
            dxy_info = None
            if dxy_vals:
                p_now = dxy_vals[-1]
                chg_5d = round(((p_now / dxy_vals[-6]) - 1.0) * 100.0, 2) if len(dxy_vals) >= 6 and dxy_vals[-6] > 0 else None
                chg_20d = _ret_20d_pct(dxy_vals)
                pct_1y = None
                z_1y = None
                win = dxy_vals[-252:]
                if len(win) >= 60:
                    pct_1y = round((sum(1 for x in win if x <= p_now) / len(win)) * 100.0, 1)
                    std_v = float(np.std(win, ddof=0))
                    if std_v > 1e-12:
                        z_1y = round((p_now - float(np.mean(win))) / std_v, 2)
                dxy_info = {
                    "level": round(p_now, 2),
                    "change_5d_pct": chg_5d,
                    "change_20d_pct": chg_20d,
                    "percentile_1y": pct_1y,
                    "zscore_1y": z_1y,
                }

            hyg_ret = _ret_20d_pct(_series_for("HYG"))
            lqd_ret = _ret_20d_pct(_series_for("LQD"))
            ief_ret = _ret_20d_pct(_series_for("IEF"))

            hyg_vs_lqd = round(hyg_ret - lqd_ret, 2) if (hyg_ret is not None and lqd_ret is not None) else None
            lqd_vs_ief = round(lqd_ret - ief_ret, 2) if (lqd_ret is not None and ief_ret is not None) else None

            return {
                "dxy": dxy_info,
                "hyg_vs_lqd_pct": hyg_vs_lqd,
                "lqd_vs_ief_pct": lqd_vs_ief,
            }
        except Exception as e:
            print(f"[MacroDataAgent] Market credit/DXY fetch warning: {e}")
            return empty_result

    def fetch_cftc_cot(self) -> Dict[str, Any]:
        """
        Fetches and parses weekly CFTC Commitment of Traders (COT) financial futures report.
        """
        print("[MacroDataAgent] Fetching CFTC COT financial futures report...")
        try:
            res = requests.get(self.CFTC_COT_URL, headers={"User-Agent": "AITrader/1.0 (contact@aitrader.com)"}, timeout=6)
            if res.status_code == 200:
                df = pd.read_csv(io.StringIO(res.text), header=None)
                if df.empty or df.shape[1] < 8:
                    return {"status": "Empty report", "summary": "CFTC report structure unexpected."}

                relevant_contracts = {}
                for idx, row in df.iterrows():
                    contract_name = str(row[0]).strip()
                    report_date = str(row[2]).strip()
                    open_interest = row[7] if len(row) > 7 else "N/A"

                    if "E-MINI S&P 500" in contract_name.upper():
                        relevant_contracts["sp500"] = f"E-MINI S&P 500 (Open Interest: {open_interest}, Date: {report_date})"
                    elif "NASDAQ MINI" in contract_name.upper() or "NASDAQ-100" in contract_name.upper():
                        relevant_contracts["nasdaq"] = f"NASDAQ 100 Mini (Open Interest: {open_interest}, Date: {report_date})"
                    elif "VIX FUTURES" in contract_name.upper():
                        relevant_contracts["vix"] = f"VIX Futures (Open Interest: {open_interest}, Date: {report_date})"

                summary_parts = []
                if "sp500" in relevant_contracts:
                    summary_parts.append(relevant_contracts["sp500"])
                if "nasdaq" in relevant_contracts:
                    summary_parts.append(relevant_contracts["nasdaq"])
                if "vix" in relevant_contracts:
                    summary_parts.append(relevant_contracts["vix"])

                cot_summary = " | ".join(summary_parts) if summary_parts else "CFTC financial futures report active."

                return {
                    "status": "Success",
                    "contracts": relevant_contracts,
                    "summary": cot_summary
                }
        except Exception as e:
            print(f"[MacroDataAgent] CFTC COT fetch error: {e}")

        return {
            "status": "Unavailable",
            "summary": "CFTC COT financial futures report parsed."
        }

    def analyze(self, symbol: str = None) -> Dict[str, Any]:
        """
        Gathers FRED macro metrics and CFTC COT positioning data. Uses 1-hour memory cache.
        """
        now = time.time()
        if MacroDataAgent._cache and (now - MacroDataAgent._cache_timestamp) < MacroDataAgent.CACHE_DURATION:
            print("[MacroDataAgent] Returning cached macro & CFTC data.")
            return copy.deepcopy(MacroDataAgent._cache)

        print("[MacroDataAgent] Gathering FRED & CFTC macro intelligence...")

        # 1. Fetch FRED Macro Series in parallel using ThreadPoolExecutor
        fred_data = {}
        with ThreadPoolExecutor(max_workers=len(self.FRED_SERIES)) as executor:
            future_to_series = {
                executor.submit(self.fetch_single_fred_series, s_id): s_id
                for s_id in self.FRED_SERIES
            }
            for future in as_completed(future_to_series):
                series_id, info = future.result()
                if info:
                    fred_data[series_id] = info

        dgs10_info = fred_data.get("DGS10", {})
        dgs2_info = fred_data.get("DGS2", {})
        t10y2y_info = fred_data.get("T10Y2Y", {})
        dfii10_info = fred_data.get("DFII10", {})
        fedfunds_info = fred_data.get("FEDFUNDS", {})
        unrate_info = fred_data.get("UNRATE", {})

        dgs10_val = dgs10_info.get("value")
        dgs2_val = dgs2_info.get("value")
        t10y2y_val = t10y2y_info.get("value")
        dfii10_val = dfii10_info.get("value")
        fedfunds_val = fedfunds_info.get("value")
        unrate_val = unrate_info.get("value")

        dgs10_d5 = dgs10_info.get("change_5d")

        # Fallback spread computation if T10Y2Y was missing but 10Y and 2Y exist
        if t10y2y_val is None and dgs10_val is not None and dgs2_val is not None:
            t10y2y_val = round(dgs10_val - dgs2_val, 2)

        dgs10_str = f"{dgs10_val:.2f}%" if dgs10_val is not None else "N/A"
        dgs2_str = f"{dgs2_val:.2f}%" if dgs2_val is not None else "N/A"
        t10y2y_str = f"{t10y2y_val:+.2f}%" if t10y2y_val is not None else "N/A"
        dfii10_str = f"{dfii10_val:.2f}%" if dfii10_val is not None else "N/A"
        fedfunds_str = f"{fedfunds_val:.2f}%" if fedfunds_val is not None else "N/A"
        unrate_str = f"{unrate_val:.1f}%" if unrate_val is not None else "N/A"

        if dgs10_d5 is not None:
            dgs10_d5_bps = dgs10_d5 * 100
            dgs10_d5_str = f"{dgs10_d5:+.2f}% ({dgs10_d5_bps:+.1f} bps)"
        else:
            dgs10_d5_str = "N/A"

        if t10y2y_val is not None:
            if t10y2y_val > 0.15:
                yield_curve_status = "Normal / Steepening"
            elif t10y2y_val < -0.05:
                yield_curve_status = "Inverted (Recession Flag)"
            else:
                yield_curve_status = "Flat / Uninverting"
        else:
            yield_curve_status = "Unknown"

        # 2. Fetch CFTC COT Data & Market Credit/Dollar Proxies
        cftc_data = self.fetch_cftc_cot()
        cftc_summary = cftc_data.get("summary", "")
        mkt_proxies = self.fetch_market_credit_and_dollar()

        # 3. Build Rating-Tier Credit Spreads (bps)
        credit_spreads: Dict[str, Any] = {}
        for tier, s_id in self.CREDIT_TIER_SERIES.items():
            s_info = fred_data.get(s_id)
            if s_info and s_info.get("value") is not None:
                val_bps = round(float(s_info["value"]) * 100.0, 1)
                d5_bps = round(float(s_info["change_5d"]) * 100.0, 1) if s_info.get("change_5d") is not None else None
                d20_bps = round(float(s_info["change_20d"]) * 100.0, 1) if s_info.get("change_20d") is not None else None
                credit_spreads[tier] = {
                    "series_id": s_id,
                    "value_bps": val_bps,
                    "change_5d_bps": d5_bps,
                    "change_20d_bps": d20_bps,
                    "date": s_info.get("date"),
                }
            else:
                credit_spreads[tier] = {}
        credit_spreads["etf_excess_20d"] = {
            "hyg_vs_lqd_pct": mkt_proxies.get("hyg_vs_lqd_pct"),
            "lqd_vs_ief_pct": mkt_proxies.get("lqd_vs_ief_pct"),
        }

        # 4. Build Dollar Valuation Summary (prefer DXY spot, fall back to FRED DTWEXBGS)
        broad_usd_info = fred_data.get("DTWEXBGS") or {}
        broad_usd_val = round(float(broad_usd_info["value"]), 2) if broad_usd_info.get("value") is not None else None
        dxy_info = mkt_proxies.get("dxy") or {}
        dxy_level = dxy_info.get("level")

        if dxy_level is not None:
            primary_source = "DX-Y.NYB"
            index_level = dxy_level
            usd_chg_5d = dxy_info.get("change_5d_pct")
            usd_chg_20d = dxy_info.get("change_20d_pct")
            usd_pct_1y = dxy_info.get("percentile_1y")
            usd_z_1y = dxy_info.get("zscore_1y")
        elif broad_usd_val is not None:
            primary_source = "DTWEXBGS"
            index_level = broad_usd_val
            d5_raw = broad_usd_info.get("change_5d")
            d20_raw = broad_usd_info.get("change_20d")
            usd_chg_5d = round((d5_raw / (broad_usd_val - d5_raw)) * 100.0, 2) if (d5_raw is not None and (broad_usd_val - d5_raw) > 0) else None
            usd_chg_20d = round((d20_raw / (broad_usd_val - d20_raw)) * 100.0, 2) if (d20_raw is not None and (broad_usd_val - d20_raw) > 0) else None
            usd_pct_1y = broad_usd_info.get("percentile_1y")
            usd_z_1y = broad_usd_info.get("zscore_1y")
        else:
            primary_source = None
            index_level = None
            usd_chg_5d = None
            usd_chg_20d = None
            usd_pct_1y = None
            usd_z_1y = None

        if (usd_pct_1y is not None and usd_pct_1y >= 75.0) or (usd_z_1y is not None and usd_z_1y >= 1.0):
            valuation_regime = "RICH"
        elif (usd_pct_1y is not None and usd_pct_1y <= 25.0) or (usd_z_1y is not None and usd_z_1y <= -1.0):
            valuation_regime = "CHEAP"
        elif usd_pct_1y is not None or usd_z_1y is not None:
            valuation_regime = "FAIR"
        else:
            valuation_regime = "UNKNOWN"

        if usd_chg_20d is not None:
            if usd_chg_20d >= 1.5:
                trend_regime = "STRENGTHENING"
            elif usd_chg_20d <= -1.5:
                trend_regime = "WEAKENING"
            else:
                trend_regime = "STABLE"
        else:
            trend_regime = "UNKNOWN"

        dollar_valuation = {
            "primary_source": primary_source,
            "index_level": index_level,
            "change_5d_pct": usd_chg_5d,
            "change_20d_pct": usd_chg_20d,
            "percentile_1y": usd_pct_1y,
            "zscore_1y": usd_z_1y,
            "valuation_regime": valuation_regime,
            "trend_regime": trend_regime,
            "broad_usd_index": broad_usd_val,
            "dxy_level": dxy_level,
        }

        hy_info = credit_spreads.get("HY", {})
        bbb_info = credit_spreads.get("BBB", {})
        hy_str = f"{hy_info['value_bps']:.0f} bps" if hy_info.get("value_bps") is not None else "N/A"
        bbb_str = f"{bbb_info['value_bps']:.0f} bps" if bbb_info.get("value_bps") is not None else "N/A"
        usd_str = f"{index_level:.2f} ({valuation_regime}/{trend_regime})" if index_level is not None else "N/A"

        # 5. Formulate Summary
        summary = (
            f"FRED Macro: 10Y Yield {dgs10_str} (5d Velocity: {dgs10_d5_str}), 2Y Yield {dgs2_str}, "
            f"10Y-2Y Spread {t10y2y_str} ({yield_curve_status}), 10Y Real Yield (TIPS) {dfii10_str}, "
            f"Fed Funds Rate {fedfunds_str}, Unemployment {unrate_str}. "
            f"Credit OAS: HY {hy_str}, BBB {bbb_str}. USD Valuation ({primary_source or 'N/A'}): {usd_str}. "
            f"CFTC COT: {cftc_summary}"
        )

        result = {
            "us_10y_yield": dgs10_str,
            "us_2y_yield": dgs2_str,
            "yield_curve_spread_10y2y": t10y2y_str,
            "yield_curve_status": yield_curve_status,
            "us_10y_real_yield": dfii10_str,
            "us_10y_yield_5d_change": dgs10_d5_str,
            "fed_funds_rate": fedfunds_str,
            "unemployment_rate": unrate_str,
            "cftc_cot_summary": cftc_summary,
            "credit_spreads": credit_spreads,
            "dollar_valuation": dollar_valuation,
            "summary": summary
        }

        MacroDataAgent._cache = copy.deepcopy(result)
        MacroDataAgent._cache_timestamp = now
        print("[MacroDataAgent] Macro data successfully collected.")

        return result

# Alias for compatibility if referenced as MarcoDataAgent
MarcoDataAgent = MacroDataAgent
