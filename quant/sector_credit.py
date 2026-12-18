"""Sector & Thematic Credit Spread and Dollar Valuation Engine.

Maps each analyzed equity to its GICS sector or thematic credit cohort
(such as the Neocloud / AI Data Center buildout group), resolves the
corresponding FRED corporate OAS tier and sector USD sensitivity, and
produces a deterministic, missing-data-safe `raw_macro_score` in [-1.0, +1.0].

Non-USD equities bypass deterministic macro adjustment (`EXEMPT_NON_USD`).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from quant.normalization import clamp
from quant.policy_config import SectorMacroConfidenceConfig, TradingPolicy, get_default_policy
from quant.sector_frameworks import normalize_sector_name

_NON_US_EXCHANGE_CURRENCIES: Dict[str, str] = {
    ".DE": "EUR",
    ".MU": "EUR",
    ".HA": "EUR",
    ".TG": "EUR",
    ".HM": "EUR",
    ".DU": "EUR",
    ".BE": "EUR",
    ".SG": "EUR",
    ".LS": "EUR",
    ".F": "EUR",
    ".PA": "EUR",
    ".AS": "EUR",
    ".BR": "EUR",
    ".MI": "EUR",
    ".MC": "EUR",
    ".VI": "EUR",
    ".HE": "EUR",
    ".L": "GBP",
    ".SW": "CHF",
    ".ST": "SEK",
    ".CO": "DKK",
    ".OL": "NOK",
    ".KS": "KRW",
    ".KQ": "KRW",
    ".T": "JPY",
    ".HK": "HKD",
    ".TO": "CAD",
    ".V": "CAD",
    ".AX": "AUD",
    ".NS": "INR",
    ".BO": "INR",
    ".SS": "CNY",
    ".SZ": "CNY",
    ".TW": "TWD",
    ".SI": "SGD",
    ".SA": "BRL",
}

_SECTOR_CREDIT_DEFAULTS: Dict[str, Tuple[str, str]] = {
    "Energy": ("HY", "HIGH_HEADWIND"),
    "Materials": ("BBB", "HIGH_HEADWIND"),
    "Information Technology": ("IG", "HIGH_HEADWIND"),
    "Consumer Discretionary": ("BB", "MODERATE_HEADWIND"),
    "Communication Services": ("BBB", "MODERATE_HEADWIND"),
    "Industrials": ("BBB", "MODERATE_HEADWIND"),
    "Real Estate": ("BBB", "DOMESTIC_DEFENSIVE"),
    "Utilities": ("BBB", "DOMESTIC_DEFENSIVE"),
    "Financials": ("IG", "NEUTRAL"),
    "Health Care": ("IG", "NEUTRAL"),
    "Consumer Staples": ("IG", "NEUTRAL"),
}

_USD_SENSITIVITY_WEIGHTS: Dict[str, float] = {
    "HIGH_HEADWIND": 1.0,
    "MODERATE_HEADWIND": 0.60,
    "NEUTRAL": 0.0,
    "DOMESTIC_DEFENSIVE": -0.25,
}


def _to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        cleaned = val.strip().rstrip("%").replace(",", "")
        if not cleaned or cleaned.upper() in ("N/A", "NONE", "NAN", "."):
            return None
        val = cleaned
    try:
        out = float(val)
        return None if (out != out) else out  # NaN guard
    except (TypeError, ValueError):
        return None


def _resolve_currency(
    symbol: str,
    currency: Optional[str] = None,
    m_data: Optional[Dict[str, Any]] = None,
    gloomberb_payload: Optional[Dict[str, Any]] = None,
) -> str:
    if currency and str(currency).strip():
        return str(currency).strip().upper()
    if isinstance(m_data, dict) and m_data.get("currency"):
        return str(m_data["currency"]).strip().upper()
    if isinstance(gloomberb_payload, dict):
        q_curr = (gloomberb_payload.get("quote") or {}).get("currency")
        if q_curr:
            return str(q_curr).strip().upper()
    sym_upper = str(symbol or "").strip().upper()
    for suffix, curr_code in _NON_US_EXCHANGE_CURRENCIES.items():
        if sym_upper.endswith(suffix):
            return curr_code
    return "USD"


def _extract_leverage_metrics(
    m_data: Optional[Dict[str, Any]] = None,
    gloomberb_payload: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[float], Optional[float]]:
    fin_block = gloomberb_payload.get("financials") if isinstance(gloomberb_payload, dict) else None
    raw_ratios = fin_block.get("key_ratios") if isinstance(fin_block, dict) else None
    ratios = raw_ratios if isinstance(raw_ratios, dict) else {}
    m = m_data if isinstance(m_data, dict) else {}
    nd_ebitda = _to_float(ratios.get("net_debt_to_ebitda"))
    if nd_ebitda is None:
        nd_ebitda = _to_float(m.get("net_debt_to_ebitda"))
    int_cov = _to_float(ratios.get("interest_coverage"))
    if int_cov is None:
        int_cov = _to_float(m.get("interest_coverage"))
    return nd_ebitda, int_cov


def resolve_credit_cohort(
    symbol: str,
    sector: Optional[str],
    currency: Optional[str] = None,
    policy: Optional[TradingPolicy] = None,
    m_data: Optional[Dict[str, Any]] = None,
    gloomberb_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolves ticker to its credit cohort (thematic or GICS sector), debt tier, and USD sensitivity."""
    active_policy = policy or get_default_policy()
    cfg: SectorMacroConfidenceConfig = active_policy.sector_macro_confidence
    sym_upper = str(symbol or "").strip().upper()
    resolved_currency = _resolve_currency(sym_upper, currency=currency, m_data=m_data, gloomberb_payload=gloomberb_payload)
    canon_sector = normalize_sector_name(sector)
    exempt_non_usd = resolved_currency != "USD"

    cohort_name = canon_sector
    debt_tier, usd_sensitivity = _SECTOR_CREDIT_DEFAULTS.get(canon_sector, ("BBB", "NEUTRAL"))
    is_thematic = False

    for theme_name, spec in (cfg.thematic_cohorts or {}).items():
        tickers = [str(t).strip().upper() for t in (spec.get("tickers") or [])]
        if sym_upper and sym_upper in tickers:
            cohort_name = str(theme_name)
            debt_tier = str(spec.get("debt_tier") or debt_tier).upper()
            usd_sensitivity = str(spec.get("usd_sensitivity") or usd_sensitivity).upper()
            is_thematic = True
            break

    # For non-thematic Information Technology names with elevated leverage, step up IG -> BB
    if not is_thematic and canon_sector == "Information Technology":
        nd_ebitda, _ = _extract_leverage_metrics(m_data, gloomberb_payload)
        if nd_ebitda is not None and nd_ebitda > 2.5:
            debt_tier = "BB"

    return {
        "cohort": cohort_name,
        "sector": canon_sector,
        "currency": resolved_currency,
        "exempt_non_usd": exempt_non_usd,
        "is_thematic": is_thematic,
        "debt_tier": debt_tier,
        "usd_sensitivity": usd_sensitivity,
    }


def evaluate_sector_credit_and_dollar(
    symbol: str,
    sector: Optional[str],
    macro_data: Optional[Dict[str, Any]],
    m_data: Optional[Dict[str, Any]] = None,
    gloomberb_payload: Optional[Dict[str, Any]] = None,
    policy: Optional[TradingPolicy] = None,
) -> Dict[str, Any]:
    """Evaluates sector/thematic credit spreads and USD valuation into an unaligned raw_macro_score."""
    active_policy = policy or get_default_policy()
    cfg: SectorMacroConfidenceConfig = active_policy.sector_macro_confidence
    cohort = resolve_credit_cohort(
        symbol=symbol,
        sector=sector,
        policy=active_policy,
        m_data=m_data,
        gloomberb_payload=gloomberb_payload,
    )

    macro = macro_data or {}
    credit_spreads = macro.get("credit_spreads") if isinstance(macro.get("credit_spreads"), dict) else {}
    dv = macro.get("dollar_valuation") if isinstance(macro.get("dollar_valuation"), dict) else {}

    tier = cohort["debt_tier"]
    tier_data = credit_spreads.get(tier) if isinstance(credit_spreads.get(tier), dict) else {}
    oas_bps = _to_float(tier_data.get("value_bps"))
    oas_5d_bps = _to_float(tier_data.get("change_5d_bps"))
    oas_20d_bps = _to_float(tier_data.get("change_20d_bps"))

    dollar_index = _to_float(dv.get("index_level"))
    dollar_pct_1y = _to_float(dv.get("percentile_1y"))
    dollar_chg_20d = _to_float(dv.get("change_20d_pct"))
    dollar_val_regime = str(dv.get("valuation_regime") or "UNKNOWN")
    dollar_trend_regime = str(dv.get("trend_regime") or "UNKNOWN")

    base_out: Dict[str, Any] = {
        "symbol": str(symbol or "").strip().upper(),
        "cohort": cohort["cohort"],
        "sector": cohort["sector"],
        "currency": cohort["currency"],
        "exempt_non_usd": cohort["exempt_non_usd"],
        "debt_tier": tier,
        "usd_sensitivity": cohort["usd_sensitivity"],
        "oas_bps": oas_bps,
        "oas_5d_change_bps": oas_5d_bps,
        "oas_20d_change_bps": oas_20d_bps,
        "sector_credit_score": 0.0,
        "sector_credit_regime": "UNAVAILABLE",
        "dollar_index": dollar_index,
        "dollar_percentile_1y": dollar_pct_1y,
        "dollar_valuation_regime": dollar_val_regime,
        "dollar_trend_regime": dollar_trend_regime,
        "dollar_score": 0.0,
        "raw_macro_score": 0.0,
        "max_confidence_boost": cfg.max_confidence_boost,
        "max_confidence_haircut": cfg.max_confidence_haircut,
        "stress_capped": False,
        "status": "UNAVAILABLE",
        "notes": [],
    }

    if cohort["exempt_non_usd"]:
        base_out["sector_credit_regime"] = "EXEMPT_NON_USD"
        base_out["status"] = "EXEMPT_NON_USD"
        base_out["notes"] = [f"Non-USD listing ({cohort['currency']}): US credit/USD confidence overlay bypassed."]
        return base_out

    if not cfg.enabled:
        base_out["status"] = "DISABLED"
        return base_out

    # 1. Sector Credit Spread Signal (65% mapped OAS trend + 35% ETF credit appetite)
    notes: List[str] = []
    credit_parts: List[Tuple[float, float]] = []

    if oas_20d_bps is not None:
        oas_sig = clamp(-oas_20d_bps / 25.0, -1.0, 1.0)
        credit_parts.append((0.65, oas_sig))
    elif oas_5d_bps is not None:
        oas_sig = clamp(-oas_5d_bps / 10.0, -1.0, 1.0)
        credit_parts.append((0.65, oas_sig))

    etf_excess = credit_spreads.get("etf_excess_20d") if isinstance(credit_spreads.get("etf_excess_20d"), dict) else {}
    etf_key = "hyg_vs_lqd_pct" if tier in ("HY", "BB") else "lqd_vs_ief_pct"
    etf_val = _to_float(etf_excess.get(etf_key))
    if etf_val is not None:
        etf_sig = clamp(etf_val / 2.5, -1.0, 1.0)
        credit_parts.append((0.35, etf_sig))

    credit_avail = len(credit_parts) > 0
    sector_credit_score = 0.0
    if credit_avail:
        w_sum = sum(w for w, _ in credit_parts)
        sector_credit_score = round(sum(w * v for w, v in credit_parts) / w_sum, 4)

    # Acute issuer balance-sheet stress cap (non-Financials only)
    stress_capped = False
    if cohort["sector"] != "Financials":
        nd_ebitda, int_cov = _extract_leverage_metrics(m_data, gloomberb_payload)
        if (nd_ebitda is not None and nd_ebitda > 4.5) or (int_cov is not None and int_cov < 1.5):
            stress_capped = True
            if sector_credit_score > 0.0:
                sector_credit_score = 0.0
            notes.append("Acute issuer balance-sheet stress capped positive sector credit lift.")

    if not credit_avail:
        credit_regime = "UNAVAILABLE"
    elif sector_credit_score >= 0.25:
        credit_regime = "IMPROVING"
        notes.append(f"{cohort['cohort']} ({tier}) credit spreads tightening (score {sector_credit_score:+.2f}).")
    elif sector_credit_score <= -0.25:
        credit_regime = "DETERIORATING"
        notes.append(f"{cohort['cohort']} ({tier}) credit spreads widening (score {sector_credit_score:+.2f}).")
    else:
        credit_regime = "STABLE"

    # 2. Sector-Aware Dollar Valuation Signal
    usd_parts: List[Tuple[float, float]] = []
    if dollar_pct_1y is not None:
        usd_parts.append((0.60, clamp((50.0 - dollar_pct_1y) / 50.0, -1.0, 1.0)))
    if dollar_chg_20d is not None:
        usd_parts.append((0.40, clamp(-dollar_chg_20d / 3.0, -1.0, 1.0)))

    dollar_avail = len(usd_parts) > 0
    dollar_score = 0.0
    if dollar_avail:
        w_usd = sum(w for w, _ in usd_parts)
        raw_usd = sum(w * v for w, v in usd_parts) / w_usd
        sens_weight = _USD_SENSITIVITY_WEIGHTS.get(cohort["usd_sensitivity"], 0.0)
        dollar_score = round(clamp(raw_usd * sens_weight, -1.0, 1.0), 4)
        if dollar_score <= -0.45 and cohort["usd_sensitivity"] == "HIGH_HEADWIND":
            notes.append(f"Rich/strengthening USD ({dollar_val_regime}/{dollar_trend_regime}) poses sector headwind.")

    # 3. Combine into unaligned raw_macro_score
    macro_parts: List[Tuple[float, float]] = []
    if credit_avail and cfg.credit_weight > 0.0:
        macro_parts.append((cfg.credit_weight, sector_credit_score))
    if dollar_avail and cfg.dollar_weight > 0.0:
        macro_parts.append((cfg.dollar_weight, dollar_score))

    if not macro_parts:
        raw_macro_score = 0.0
        status = "UNAVAILABLE"
    else:
        w_tot = sum(w for w, _ in macro_parts)
        raw_macro_score = round(clamp(sum(w * v for w, v in macro_parts) / w_tot, -1.0, 1.0), 4)
        status = "ACTIVE" if (credit_avail and dollar_avail) else "PARTIAL"

    base_out.update({
        "sector_credit_score": sector_credit_score,
        "sector_credit_regime": credit_regime,
        "dollar_score": dollar_score,
        "raw_macro_score": raw_macro_score,
        "stress_capped": stress_capped,
        "status": status,
        "notes": notes,
    })
    return base_out
