import pytest

from quant.sector_credit import (
    resolve_credit_cohort,
    evaluate_sector_credit_and_dollar,
)


def test_neocloud_cohort_maps_to_hy_and_tightening_oas_improves_score():
    macro_data = {
        "credit_spreads": {
            "HY": {"value_bps": 310.0, "change_5d_bps": -10.0, "change_20d_bps": -30.0},
            "BB": {"value_bps": 200.0, "change_5d_bps": -6.0, "change_20d_bps": -20.0},
            "BBB": {"value_bps": 110.0, "change_5d_bps": -2.0, "change_20d_bps": -8.0},
            "IG": {"value_bps": 85.0, "change_5d_bps": -1.0, "change_20d_bps": -5.0},
            "etf_excess_20d": {"hyg_vs_lqd_pct": 2.0, "lqd_vs_ief_pct": 0.6},
        },
        "dollar_valuation": {
            "index_level": 103.5,
            "percentile_1y": 45.0,
            "change_20d_pct": -0.5,
            "valuation_regime": "FAIR",
            "trend_regime": "STABLE",
        },
    }
    res = evaluate_sector_credit_and_dollar(
        symbol="CRWV",
        sector="Information Technology",
        macro_data=macro_data,
        m_data={"currency": "USD"},
    )
    assert res["cohort"] == "Neocloud / AI Data Center"
    assert res["debt_tier"] == "HY"
    assert res["exempt_non_usd"] is False
    assert res["sector_credit_regime"] == "IMPROVING"
    assert res["sector_credit_score"] > 0.5
    assert res["raw_macro_score"] > 0.0

    # Widening HY spreads must deteriorate sector_credit_score
    widen_macro = {
        "credit_spreads": {
            "HY": {"value_bps": 420.0, "change_5d_bps": 18.0, "change_20d_bps": 40.0},
            "etf_excess_20d": {"hyg_vs_lqd_pct": -2.5, "lqd_vs_ief_pct": -1.0},
        },
        "dollar_valuation": {
            "index_level": 108.0,
            "percentile_1y": 90.0,
            "change_20d_pct": 3.0,
            "valuation_regime": "RICH",
            "trend_regime": "STRENGTHENING",
        },
    }
    res_bad = evaluate_sector_credit_and_dollar(
        symbol="CRWV",
        sector="Information Technology",
        macro_data=widen_macro,
        m_data={"currency": "USD"},
    )
    assert res_bad["sector_credit_regime"] == "DETERIORATING"
    assert res_bad["sector_credit_score"] < -0.5
    assert res_bad["raw_macro_score"] < -0.5


def test_non_usd_equities_bypass_macro_delta_even_without_m_data_currency():
    macro_data = {
        "credit_spreads": {
            "HY": {"value_bps": 300.0, "change_5d_bps": -10.0, "change_20d_bps": -30.0},
            "IG": {"value_bps": 80.0, "change_5d_bps": -5.0, "change_20d_bps": -20.0},
            "etf_excess_20d": {"hyg_vs_lqd_pct": 2.0, "lqd_vs_ief_pct": 1.5},
        },
        "dollar_valuation": {
            "index_level": 108.0,
            "percentile_1y": 90.0,
            "change_20d_pct": 3.0,
            "valuation_regime": "RICH",
            "trend_regime": "STRENGTHENING",
        },
    }
    for sym, sec in (("ASML.DE", "Information Technology"), ("000660.KS", "Information Technology")):
        res = evaluate_sector_credit_and_dollar(
            symbol=sym,
            sector=sec,
            macro_data=macro_data,
            m_data={},
        )
        assert res["exempt_non_usd"] is True
        assert res["status"] == "EXEMPT_NON_USD"
        assert res["sector_credit_regime"] == "EXEMPT_NON_USD"
        assert res["raw_macro_score"] == 0.0


def test_missing_macro_data_produces_zero_raw_macro_score():
    res = evaluate_sector_credit_and_dollar(
        symbol="NVDA",
        sector="Information Technology",
        macro_data={},
        m_data={"currency": "USD"},
    )
    assert res["exempt_non_usd"] is False
    assert res["status"] == "UNAVAILABLE"
    assert res["sector_credit_regime"] == "UNAVAILABLE"
    assert res["raw_macro_score"] == 0.0
    assert res["sector_credit_score"] == 0.0
    assert res["dollar_score"] == 0.0


def test_acute_issuer_stress_caps_positive_credit_score_except_financials():
    tight_macro = {
        "credit_spreads": {
            "HY": {"value_bps": 300.0, "change_5d_bps": -12.0, "change_20d_bps": -30.0},
            "IG": {"value_bps": 80.0, "change_5d_bps": -5.0, "change_20d_bps": -25.0},
            "etf_excess_20d": {"hyg_vs_lqd_pct": 2.5, "lqd_vs_ief_pct": 2.0},
        },
        "dollar_valuation": {
            "index_level": 100.0,
            "percentile_1y": 50.0,
            "change_20d_pct": 0.0,
            "valuation_regime": "FAIR",
            "trend_regime": "STABLE",
        },
    }

    stressed_gloom = {
        "financials": {"key_ratios": {"net_debt_to_ebitda": 5.5, "interest_coverage": 1.1}}
    }
    res_stressed = evaluate_sector_credit_and_dollar(
        symbol="CRWV",
        sector="Information Technology",
        macro_data=tight_macro,
        m_data={"currency": "USD"},
        gloomberb_payload=stressed_gloom,
    )
    assert res_stressed["stress_capped"] is True
    assert res_stressed["sector_credit_score"] <= 0.0

    # Financials exempt from leverage cap and safe on None / 'N/A'
    fin_gloom = {
        "financials": {"key_ratios": {"net_debt_to_ebitda": 6.0, "interest_coverage": "N/A"}}
    }
    res_fin = evaluate_sector_credit_and_dollar(
        symbol="JPM",
        sector="Financials",
        macro_data=tight_macro,
        m_data={"currency": "USD"},
        gloomberb_payload=fin_gloom,
    )
    assert res_fin["stress_capped"] is False
    assert res_fin["sector_credit_score"] > 0.0


def test_gics_sectors_and_dollar_sensitivity_mapping():
    macro_rich_usd = {
        "credit_spreads": {"BBB": {"value_bps": 120.0, "change_20d_bps": 0.0}},
        "dollar_valuation": {
            "index_level": 109.0,
            "percentile_1y": 95.0,
            "change_20d_pct": 3.0,
            "valuation_regime": "RICH",
            "trend_regime": "STRENGTHENING",
        },
    }
    mat = evaluate_sector_credit_and_dollar("NEM", "Materials", macro_rich_usd, m_data={"currency": "USD"})
    hc = evaluate_sector_credit_and_dollar("LLY", "Health Care", macro_rich_usd, m_data={"currency": "USD"})
    util = evaluate_sector_credit_and_dollar("NEE", "Utilities", macro_rich_usd, m_data={"currency": "USD"})

    assert mat["usd_sensitivity"] == "HIGH_HEADWIND"
    assert mat["dollar_score"] < -0.5
    assert hc["usd_sensitivity"] == "NEUTRAL"
    assert hc["dollar_score"] == 0.0
    assert util["usd_sensitivity"] == "DOMESTIC_DEFENSIVE"
    assert util["dollar_score"] > 0.0
    cohort_info = resolve_credit_cohort("XOM", "Energy", currency="USD")
    assert cohort_info["debt_tier"] == "HY"


def test_extra_eu_suffixes_and_malformed_financials_payload():
    res_hm = evaluate_sector_credit_and_dollar("SAP.HM", "Information Technology", macro_data={}, m_data={})
    assert res_hm["currency"] == "EUR"
    assert res_hm["exempt_non_usd"] is True
    assert res_hm["symbol"] == "SAP.HM"

    res_bad_fin = evaluate_sector_credit_and_dollar(
        "NVDA",
        "Information Technology",
        macro_data={"credit_spreads": {"IG": {"value_bps": 80.0, "change_20d_bps": -10.0}}},
        m_data={"currency": "USD"},
        gloomberb_payload={"financials": "N/A"},
    )
    assert res_bad_fin["symbol"] == "NVDA"
    assert res_bad_fin["stress_capped"] is False
