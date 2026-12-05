"""Tests for global industry-based peer resolution and peer valuation enrichment."""

from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd

from gloomberb_service import GloomberbService
from quant.pillar_scores import calculate_peer_valuation_pillar
from quant.schemas import PillarStatus


def _mock_top_companies(symbols):
    return pd.DataFrame({"name": symbols}, index=symbols)


class TestGlobalPeerResolution:
    def test_non_mapped_ticker_uses_industry_and_market_cap_proximity(self):
        service = GloomberbService()
        info_map = {
            "SNDK": {
                "shortName": "Sandisk Corporation",
                "industryKey": "computer-hardware",
                "sectorKey": "technology",
                "marketCap": 100e9,
                "forwardPE": 2.89,
            },
            "ANET": {"shortName": "Arista Networks, Inc.", "marketCap": 250e9, "forwardPE": 32.47, "enterpriseToEbitda": 43.99},
            "DELL": {"shortName": "Dell Technologies Inc.", "marketCap": 225e9, "forwardPE": 10.21, "enterpriseToEbitda": 10.95},
            "STX": {"shortName": "Seagate Technology Holdings plc", "marketCap": 124e9, "forwardPE": 8.46, "enterpriseToEbitda": 21.49},
            "WDC": {"shortName": "Western Digital Corporation", "marketCap": 118e9, "forwardPE": 7.95, "enterpriseToEbitda": 18.66},
            "IONQ": {"shortName": "IonQ, Inc.", "marketCap": 15e9, "forwardPE": None, "enterpriseToEbitda": None},
            "HPQ": {"shortName": "HP Inc.", "marketCap": 28e9, "forwardPE": 9.35, "enterpriseToEbitda": 7.14},
        }

        def fake_ticker(sym):
            return SimpleNamespace(info=info_map.get(sym, {}))

        def fake_industry(ik):
            assert ik == "computer-hardware"
            return SimpleNamespace(top_companies=_mock_top_companies(["ANET", "DELL", "STX", "WDC", "SNDK", "IONQ", "HPQ"]))

        with patch("gloomberb_service.yf.Ticker", side_effect=fake_ticker), patch(
            "gloomberb_service.yf.Industry", side_effect=fake_industry
        ):
            peers = service.resolve_peers("SNDK", max_peers=4)

        assert peers == ["WDC", "STX", "DELL", "ANET"]
        assert "MSFT" not in peers
        assert "GOOGL" not in peers

    def test_excludes_cross_listings_and_dual_class_shares(self):
        service = GloomberbService()
        info_map = {
            "SAP.DE": {
                "longName": "SAP SE",
                "industryKey": "software-application",
                "sectorKey": "technology",
                "marketCap": 280e9,
            },
            "SAP": {"longName": "SAP SE", "marketCap": 280e9, "forwardPE": 28.0},
            "CRM": {"longName": "Salesforce, Inc.", "marketCap": 260e9, "forwardPE": 22.0},
            "NOW": {"longName": "ServiceNow, Inc.", "marketCap": 190e9, "forwardPE": 45.0},
            "ADBE": {"longName": "Adobe Inc.", "marketCap": 210e9, "forwardPE": 24.0},
        }

        with patch("gloomberb_service.yf.Ticker", side_effect=lambda s: SimpleNamespace(info=info_map.get(s, {}))), patch(
            "gloomberb_service.yf.Industry",
            return_value=SimpleNamespace(top_companies=_mock_top_companies(["SAP.DE", "SAP", "CRM", "NOW", "ADBE"])),
        ):
            peers = service.resolve_peers("SAP.DE", max_peers=4)

        assert "SAP" not in peers
        assert "SAP.DE" not in peers
        assert set(peers) == {"CRM", "NOW", "ADBE"}

    def test_excludes_dual_class_with_different_ticker_suffix(self):
        service = GloomberbService()
        info_map = {
            "FOXA": {
                "shortName": "Fox Corporation",
                "industryKey": "entertainment",
                "sectorKey": "communication-services",
                "marketCap": 20e9,
            },
            "FOX": {"shortName": "Fox Corporation", "marketCap": 19e9, "forwardPE": 11.0},
            "DIS": {"shortName": "The Walt Disney Company", "marketCap": 180e9, "forwardPE": 18.0},
            "WBD": {"shortName": "Warner Bros. Discovery, Inc.", "marketCap": 25e9, "forwardPE": 15.0},
        }

        with patch("gloomberb_service.yf.Ticker", side_effect=lambda s: SimpleNamespace(info=info_map.get(s, {}))), patch(
            "gloomberb_service.yf.Industry",
            return_value=SimpleNamespace(top_companies=_mock_top_companies(["FOXA", "FOX", "WBD", "DIS"])),
        ):
            peers = service.resolve_peers("FOXA", max_peers=4)

        assert "FOX" not in peers
        assert peers == ["WBD", "DIS"]

    def test_falls_back_to_sector_only_when_industry_has_fewer_than_two_candidates(self):
        service = GloomberbService()
        info_map = {
            "NICHE": {
                "shortName": "Niche Industrial Corp",
                "industryKey": "niche-industry",
                "sectorKey": "industrials",
                "marketCap": 50e9,
            },
            "CAT": {"shortName": "Caterpillar Inc.", "marketCap": 180e9, "forwardPE": 16.0},
            "DE": {"shortName": "Deere & Company", "marketCap": 110e9, "forwardPE": 15.0},
        }

        with patch("gloomberb_service.yf.Ticker", side_effect=lambda s: SimpleNamespace(info=info_map.get(s, {}))), patch(
            "gloomberb_service.yf.Industry",
            return_value=SimpleNamespace(top_companies=_mock_top_companies(["NICHE"])),
        ), patch(
            "gloomberb_service.yf.Sector",
            return_value=SimpleNamespace(top_companies=_mock_top_companies(["CAT", "DE"])),
        ):
            peers = service.resolve_peers("NICHE", max_peers=4)

        assert peers == ["DE", "CAT"]

    def test_returns_empty_instead_of_msft_googl_when_no_peers_exist(self):
        service = GloomberbService()
        with patch("gloomberb_service.yf.Ticker", side_effect=RuntimeError("offline")):
            peers = service.resolve_peers("UNKN")

        assert peers == []

        with patch.object(service, "run_cli", return_value=None), patch(
            "gloomberb_service.yf.Ticker", side_effect=RuntimeError("offline")
        ):
            val = service.fetch_peer_valuation("UNKN")

        assert val["direct_peer_benchmarks"] == []
        pillar = calculate_peer_valuation_pillar({"peer_valuation": val, "financials": {"key_ratios": {"forward_pe": 10.0}}})
        assert pillar.status == PillarStatus.UNAVAILABLE
        assert pillar.score is None

    def test_curated_peer_map_overrides_remain_active(self):
        service = GloomberbService()
        assert service.resolve_peers("AAPL") == ["MSFT", "GOOGL"]
        assert service.resolve_peers("NVDA") == ["AMD", "AVGO"]

    def test_fetch_peer_valuation_enriches_target_and_peers_from_yfinance(self):
        service = GloomberbService()
        info_map = {
            "SNDK": {
                "shortName": "Sandisk Corporation",
                "industry": "Computer Hardware",
                "sector": "Technology",
                "industryKey": "computer-hardware",
                "sectorKey": "technology",
                "marketCap": 100e9,
                "enterpriseValue": 111e9,
                "ebitda": 21.2e9,
                "enterpriseToEbitda": 5.26,
                "priceToSalesTrailing12Months": 4.9,
                "freeCashflow": 17.3e9,
                "forwardPE": 2.89,
            },
            "WDC": {
                "shortName": "Western Digital Corporation",
                "marketCap": 118e9,
                "forwardPE": 7.95,
                "enterpriseToEbitda": 18.66,
                "priceToSalesTrailing12Months": 9.1,
                "freeCashflow": 4.29e9,
                "totalRevenue": 12.92e9,
                "totalDebt": 5.0e9,
                "totalCash": 2.0e9,
                "ebitda": 6.31e9,
            },
            "STX": {
                "shortName": "Seagate Technology Holdings plc",
                "marketCap": 124e9,
                "forwardPE": 8.46,
                "enterpriseToEbitda": 21.49,
                "priceToSalesTrailing12Months": 10.2,
                "freeCashflow": 4.16e9,
                "totalRevenue": 12.20e9,
                "totalDebt": 6.0e9,
                "totalCash": 1.5e9,
                "ebitda": 5.87e9,
            },
        }

        with patch.object(service, "run_cli", return_value=None), patch.object(
            service, "fetch_correlation", return_value={"correlation": 0.72, "interpretation": "Strong Positive"}
        ), patch(
            "gloomberb_service.yf.Ticker", side_effect=lambda s: SimpleNamespace(info=info_map.get(s, {}))
        ), patch(
            "gloomberb_service.yf.Industry",
            return_value=SimpleNamespace(top_companies=_mock_top_companies(["STX", "WDC", "SNDK"])),
        ):
            val = service.fetch_peer_valuation("SNDK")

        assert val["ev_to_ebitda"] == 5.26
        assert val["price_to_sales"] == 4.9
        assert val["industry"] == "Computer Hardware"
        assert [p["peer_symbol"] for p in val["direct_peer_benchmarks"]] == ["WDC", "STX"]
        assert val["direct_peer_benchmarks"][0]["forward_pe"] == 7.95
        assert val["direct_peer_benchmarks"][0]["ev_to_ebitda"] == 18.66
