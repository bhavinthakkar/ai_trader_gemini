import pandas as pd
import pytest

from macro_agent import MacroDataAgent


@pytest.fixture(autouse=True)
def _reset_macro_cache():
    MacroDataAgent._cache = None
    MacroDataAgent._cache_timestamp = 0
    yield
    MacroDataAgent._cache = None
    MacroDataAgent._cache_timestamp = 0


def test_fred_series_computes_5d_20d_and_1y_stats(monkeypatch):
    """Verifies 5d/20d deltas, 1Y percentile & z-score, '.' gap skipping, and sparse/zero-std guards."""
    monkeypatch.setattr("gloomberb_service.GloomberbService.fetch_fred_series", lambda self, s: [])

    # 260 daily observations (ascending values 1.00 .. 3.59, plus '.' gap)
    dates = pd.date_range("2025-11-01", periods=261, freq="D").strftime("%Y-%m-%d").tolist()
    vals = [f"{1.0 + i * 0.01:.2f}" for i in range(260)] + ["."]
    csv_text = "observation_date,BAMLH0A0HYM2\n" + "\n".join(f"{d},{v}" for d, v in zip(dates, vals))

    class _FakeResp:
        status_code = 200
        text = csv_text

    monkeypatch.setattr("macro_agent.requests.get", lambda *a, **kw: _FakeResp())
    agent = MacroDataAgent()
    agent.fred_api_key = ""

    sid, info = agent.fetch_single_fred_series("BAMLH0A0HYM2")
    assert sid == "BAMLH0A0HYM2"
    assert info is not None
    assert info["date"] == dates[-2]
    assert info["value"] == pytest.approx(3.59, abs=1e-6)
    assert info["change_5d"] == pytest.approx(0.05, abs=1e-6)
    assert info["change_20d"] == pytest.approx(0.20, abs=1e-6)
    assert info["percentile_1y"] == pytest.approx(100.0, abs=1e-6)
    assert info["zscore_1y"] > 1.5

    # Sparse history (< 21 rows): change_20d, percentile_1y, zscore_1y must be None
    sparse_csv = "observation_date,BAMLH0A0HYM2\n" + "\n".join(
        f"2026-12-{i+1:02d},{3.0 + i * 0.01:.2f}" for i in range(15)
    )
    monkeypatch.setattr(
        "macro_agent.requests.get",
        lambda *a, **kw: type("R", (), {"status_code": 200, "text": sparse_csv})(),
    )
    _, sparse_info = agent.fetch_single_fred_series("BAMLH0A0HYM2")
    assert sparse_info["change_5d"] == pytest.approx(0.05, abs=1e-6)
    assert sparse_info["change_20d"] is None
    assert sparse_info["percentile_1y"] is None
    assert sparse_info["zscore_1y"] is None

    # Constant series (zero std over 70 rows): zscore_1y must be None without ZeroDivisionError
    const_dates = pd.date_range("2026-09-01", periods=70, freq="D").strftime("%Y-%m-%d").tolist()
    const_csv = "observation_date,BAMLH0A0HYM2\n" + "\n".join(f"{d},4.00" for d in const_dates)
    monkeypatch.setattr(
        "macro_agent.requests.get",
        lambda *a, **kw: type("R", (), {"status_code": 200, "text": const_csv})(),
    )
    _, const_info = agent.fetch_single_fred_series("BAMLH0A0HYM2")
    assert const_info["change_20d"] == pytest.approx(0.0, abs=1e-6)
    assert const_info["zscore_1y"] is None


def test_macro_agent_populates_credit_spreads_and_dollar_valuation(monkeypatch):
    """Verifies OAS bps conversion, HYG/LQD excess returns, and DXY dollar valuation regimes."""
    fake_series = {
        "DGS10": {"date": "2026-12-17", "value": 4.25, "change_5d": 0.05, "change_20d": 0.10, "percentile_1y": 60.0, "zscore_1y": 0.3},
        "DGS2": {"date": "2026-12-17", "value": 3.95, "change_5d": 0.02, "change_20d": 0.05, "percentile_1y": 50.0, "zscore_1y": 0.0},
        "T10Y2Y": {"date": "2026-12-17", "value": 0.30, "change_5d": 0.03, "change_20d": 0.05, "percentile_1y": 65.0, "zscore_1y": 0.4},
        "DFII10": {"date": "2026-12-17", "value": 1.95, "change_5d": 0.02, "change_20d": 0.04, "percentile_1y": 55.0, "zscore_1y": 0.1},
        "FEDFUNDS": {"date": "2026-12-01", "value": 4.33, "change_5d": 0.0, "change_20d": 0.0, "percentile_1y": 40.0, "zscore_1y": -0.2},
        "UNRATE": {"date": "2026-12-01", "value": 4.1, "change_5d": 0.0, "change_20d": 0.1, "percentile_1y": 50.0, "zscore_1y": 0.0},
        "BAMLH0A0HYM2": {"date": "2026-12-17", "value": 3.20, "change_5d": -0.08, "change_20d": -0.30, "percentile_1y": 25.0, "zscore_1y": -0.8},
        "BAMLH0A1HYBB": {"date": "2026-12-17", "value": 2.10, "change_5d": -0.05, "change_20d": -0.20, "percentile_1y": 30.0, "zscore_1y": -0.6},
        "BAMLC0A4CBBB": {"date": "2026-12-17", "value": 1.15, "change_5d": -0.02, "change_20d": -0.10, "percentile_1y": 35.0, "zscore_1y": -0.4},
        "BAMLC0A0CM": {"date": "2026-12-17", "value": 0.90, "change_5d": -0.01, "change_20d": -0.05, "percentile_1y": 40.0, "zscore_1y": -0.2},
        "DTWEXBGS": {"date": "2026-12-17", "value": 124.5, "change_5d": 0.5, "change_20d": 2.1, "percentile_1y": 82.0, "zscore_1y": 1.2},
    }

    agent = MacroDataAgent()
    monkeypatch.setattr(agent, "fetch_single_fred_series", lambda sid: (sid, fake_series.get(sid)))
    monkeypatch.setattr(agent, "fetch_cftc_cot", lambda: {"status": "Success", "summary": "CFTC ok"})

    # Build 252 trading days of Close prices for DX-Y.NYB, HYG, LQD, IEF
    idx = pd.date_range("2026-01-01", periods=252, freq="B")
    dxy = [100.0] * 231 + [100.0 + (i * 0.12) for i in range(21)]  # +2.4% last 20d -> RICH & STRENGTHENING
    hyg = [75.0] * 231 + [75.0 + (i * 0.15) for i in range(21)]  # +4.0% last 20d
    lqd = [108.0] * 231 + [108.0 + (i * 0.05) for i in range(21)]  # +0.92% last 20d
    ief = [95.0] * 252  # flat 0.0%
    close_df = pd.DataFrame(
        {"DX-Y.NYB": dxy, "HYG": hyg, "LQD": lqd, "IEF": ief},
        index=idx,
    )
    dl_df = pd.concat({"Close": close_df}, axis=1)
    monkeypatch.setattr("macro_agent.yf.download", lambda *a, **kw: dl_df)

    res = agent.analyze()

    assert res["credit_spreads"]["HY"]["value_bps"] == pytest.approx(320.0, abs=1e-4)
    assert res["credit_spreads"]["HY"]["change_20d_bps"] == pytest.approx(-30.0, abs=1e-4)
    assert res["credit_spreads"]["HY"]["change_5d_bps"] == pytest.approx(-8.0, abs=1e-4)
    assert res["credit_spreads"]["BBB"]["value_bps"] == pytest.approx(115.0, abs=1e-4)
    assert res["credit_spreads"]["IG"]["value_bps"] == pytest.approx(90.0, abs=1e-4)
    assert res["credit_spreads"]["etf_excess_20d"]["hyg_vs_lqd_pct"] > 2.0
    assert res["credit_spreads"]["etf_excess_20d"]["lqd_vs_ief_pct"] > 0.5

    dv = res["dollar_valuation"]
    assert dv["primary_source"] == "DX-Y.NYB"
    assert dv["valuation_regime"] == "RICH"
    assert dv["trend_regime"] == "STRENGTHENING"
    assert dv["broad_usd_index"] == pytest.approx(124.5, abs=1e-4)
    assert dv["dxy_level"] == pytest.approx(dxy[-1], abs=1e-4)


def test_macro_agent_yfinance_failure_falls_back_to_fred_dtwexbgs(monkeypatch):
    """Verifies graceful fallback to FRED DTWEXBGS when yfinance raises."""
    fake_series = {
        "DGS10": {"date": "2026-12-17", "value": 4.20, "change_5d": 0.0, "change_20d": 0.0, "percentile_1y": 50.0, "zscore_1y": 0.0},
        "BAMLH0A0HYM2": {"date": "2026-12-17", "value": 3.50, "change_5d": 0.0, "change_20d": 0.0, "percentile_1y": 50.0, "zscore_1y": 0.0},
        "DTWEXBGS": {"date": "2026-12-17", "value": 115.0, "change_5d": -0.6, "change_20d": -2.4, "percentile_1y": 15.0, "zscore_1y": -1.4},
    }
    agent = MacroDataAgent()
    monkeypatch.setattr(agent, "fetch_single_fred_series", lambda sid: (sid, fake_series.get(sid)))
    monkeypatch.setattr(agent, "fetch_cftc_cot", lambda: {"status": "Success", "summary": "CFTC ok"})

    def _boom(*a, **kw):
        raise RuntimeError("yfinance timeout")

    monkeypatch.setattr("macro_agent.yf.download", _boom)

    res = agent.analyze()
    assert res["credit_spreads"]["etf_excess_20d"]["hyg_vs_lqd_pct"] is None
    assert res["credit_spreads"]["etf_excess_20d"]["lqd_vs_ief_pct"] is None

    dv = res["dollar_valuation"]
    assert dv["primary_source"] == "DTWEXBGS"
    assert dv["index_level"] == pytest.approx(115.0, abs=1e-4)
    assert dv["valuation_regime"] == "CHEAP"
    assert dv["trend_regime"] == "WEAKENING"


def test_macro_agent_cache_returns_copy_and_cannot_be_mutated_across_callers(monkeypatch):
    """Mutating a returned macro_data dict must not pollute MacroDataAgent._cache for subsequent calls."""
    fake_series = {"DGS10": {"date": "2026-12-17", "value": 4.20, "change_5d": 0.0, "change_20d": 0.0, "percentile_1y": 50.0, "zscore_1y": 0.0}}
    agent = MacroDataAgent()
    monkeypatch.setattr(agent, "fetch_single_fred_series", lambda sid: (sid, fake_series.get(sid)))
    monkeypatch.setattr(agent, "fetch_cftc_cot", lambda: {"status": "Success", "summary": "CFTC ok"})
    monkeypatch.setattr(agent, "fetch_market_credit_and_dollar", lambda: {"dxy": None, "hyg_vs_lqd_pct": None, "lqd_vs_ief_pct": None})

    first = agent.analyze()
    first["sector_credit_eval"] = {"symbol": "CRWV", "cohort": "Neocloud / AI Data Center"}

    second = agent.analyze()
    assert "sector_credit_eval" not in second


def test_fred_tier1_short_history_falls_back_to_csv(monkeypatch):
    """If Tier 1 gloomberb fred returns < 60 rows, fetch_single_fred_series falls through for full 1Y stats."""
    short_obs = [{"date": f"2026-12-{17 - i:02d}", "value": 3.50 - i * 0.01} for i in range(10)]
    monkeypatch.setattr("gloomberb_service.GloomberbService.fetch_fred_series", lambda self, s: short_obs)

    dates = pd.date_range("2025-11-01", periods=260, freq="D").strftime("%Y-%m-%d").tolist()
    vals = [f"{1.0 + i * 0.01:.2f}" for i in range(260)]
    csv_text = "observation_date,BAMLH0A0HYM2\n" + "\n".join(f"{d},{v}" for d, v in zip(dates, vals))
    monkeypatch.setattr(
        "macro_agent.requests.get",
        lambda *a, **kw: type("R", (), {"status_code": 200, "text": csv_text})(),
    )

    agent = MacroDataAgent()
    agent.fred_api_key = ""
    _, info = agent.fetch_single_fred_series("BAMLH0A0HYM2")
    assert info["change_20d"] == pytest.approx(0.20, abs=1e-6)
    assert info["percentile_1y"] == pytest.approx(100.0, abs=1e-6)
