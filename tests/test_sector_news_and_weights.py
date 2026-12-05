"""Tests for sector/industry news ingestion, RAG retrieval, and trend/sector weighting."""

import datetime
from unittest.mock import patch

from gloomberb_service import GloomberbService
from quant.composite_score import BASE_WEIGHTS
from rag_service import RAGService


class TestSectorNewsIngestionAndRAG:
    def test_base_weights_prioritize_trend_and_sector_over_fundamentals(self):
        assert BASE_WEIGHTS["trend"] == 0.35
        assert BASE_WEIGHTS["sector"] == 0.30
        assert BASE_WEIGHTS["alpha"] == 0.15
        assert BASE_WEIGHTS["valuation_history"] == 0.10
        assert BASE_WEIGHTS["peer_valuation"] == 0.10
        assert abs(sum(BASE_WEIGHTS.values()) - 1.0) < 1e-9
        assert abs((BASE_WEIGHTS["trend"] + BASE_WEIGHTS["sector"] + BASE_WEIGHTS["alpha"]) - 0.80) < 1e-9

    def test_fetch_sector_news_collects_etf_and_peer_news_with_dedup(self):
        service = GloomberbService()
        today = datetime.datetime.now().strftime("%Y-%m-%d")

        def fake_ticker_news(sym, max_items=6):
            mapping = {
                "XLK": [
                    {
                        "source": "Gloomberb Terminal (Reuters)",
                        "title": "Tech sector rallies on enterprise AI storage demand",
                        "summary": "Cloud capex lifts XLK semiconductor and storage hardware names.",
                        "published_at": today,
                        "url": "https://example.com/xlk-1",
                        "category": "News",
                    },
                    {
                        "source": "Yahoo Finance RSS",
                        "title": "Shared headline",
                        "summary": "Duplicate check",
                        "published_at": today,
                        "url": "https://example.com/dup",
                        "category": "News",
                    },
                ],
                "WDC": [
                    {
                        "source": "Yahoo Finance RSS",
                        "title": "Western Digital sees tight NAND flash supply through 2027",
                        "summary": "Strong enterprise SSD orders drive margin expansion.",
                        "published_at": today,
                        "url": "https://example.com/wdc-1",
                        "category": "News",
                    },
                    {
                        "source": "Yahoo Finance RSS",
                        "title": "Shared headline",
                        "summary": "Duplicate check",
                        "published_at": today,
                        "url": "https://example.com/dup",
                        "category": "News",
                    },
                ],
                "STX": [
                    {
                        "source": "Yahoo Finance RSS",
                        "title": "Seagate reports accelerating nearline storage bookings",
                        "summary": "Hyperscaler storage cycle strengthens.",
                        "published_at": today,
                        "url": "https://example.com/stx-1",
                        "category": "News",
                    }
                ],
            }
            return mapping.get(sym, [])[:max_items]

        with patch.object(service, "_fetch_news_items_for_ticker", side_effect=fake_ticker_news):
            items = service.fetch_sector_news(
                "SNDK",
                sector_name="Technology",
                sector_etf="XLK",
                peer_symbols=["WDC", "STX"],
            )

        titles = [i["title"] for i in items]
        assert len(titles) == 4  # deduplicated Shared headline
        assert "Tech sector rallies on enterprise AI storage demand" in titles
        assert "Western Digital sees tight NAND flash supply through 2027" in titles
        assert "Seagate reports accelerating nearline storage bookings" in titles
        assert any(i["news_scope"] == "SECTOR_ETF" and i["sector_etf"] == "XLK" for i in items)
        assert any(i["news_scope"] == "INDUSTRY_PEER" and i["peer_symbol"] == "WDC" for i in items)

    def test_rag_retrieves_sector_and_peer_news_into_prompt_payload(self):
        rag = RAGService()
        today = datetime.datetime.now().strftime("%Y-%m-%d")
        payload = {
            "symbol": "SNDK",
            "profile": {"sector": "Technology", "description": "NAND flash storage maker."},
            "news": [
                {
                    "source": "Yahoo Finance RSS",
                    "title": "Sandisk expands enterprise SSD lineup",
                    "summary": "Sandisk launched next-gen PCIe Gen5 SSDs.",
                    "published_at": today,
                }
            ],
            "sector_news": [
                {
                    "source": "Gloomberb Terminal (Reuters)",
                    "title": "XLK tech hardware surges on hyperscaler NAND flash orders",
                    "summary": "Sector-wide storage and memory demand exceeds supply.",
                    "published_at": today,
                    "news_scope": "SECTOR_ETF",
                    "sector_name": "Technology",
                    "sector_etf": "XLK",
                },
                {
                    "source": "Yahoo Finance RSS",
                    "title": "Western Digital sees no NAND demand slowdown",
                    "summary": "Competitor WDC signs long-term enterprise storage supply agreements.",
                    "published_at": today,
                    "news_scope": "INDUSTRY_PEER",
                    "sector_name": "Technology",
                    "sector_etf": "XLK",
                    "peer_symbol": "WDC",
                },
            ],
            "filings": [],
            "financials": {"key_ratios": {"forward_pe": 3.0, "trailing_pe": 5.0}},
            "peer_valuation": {"direct_peer_benchmarks": [{"peer_symbol": "WDC", "forward_pe": 8.0}]},
            "sector_benchmark": {"sector_name": "Technology", "sector_etf": "XLK"},
            "options": {},
            "analyst_ratings": {"mean_target_price": 200.0},
        }
        tech_data = {
            "current_price": 100.0,
            "change_5d_pct": 5.0,
            "market_spy_5d_pct": 1.0,
            "relative_alpha_5d": 4.0,
            "rsi14": 60.0,
            "ema20": 95.0,
            "ema50": 90.0,
            "atr": 3.0,
            "high_20d": 105.0,
            "low_20d": 90.0,
            "suggested_stop_loss": 92.0,
            "suggested_target_price": 115.0,
            "analyst_target_price": 200.0,
        }

        out = rag.get_nemotron_payload(payload, technical_data=tech_data, prompt_profile="full")
        user_prompt = out["user_prompt"]
        assert "SUB-QUESTION: Sector & Industry News Catalysts (Last 24h / 7d)" in user_prompt
        assert "XLK tech hardware surges on hyperscaler NAND flash orders" in user_prompt
        assert "Western Digital sees no NAND demand slowdown" in user_prompt
