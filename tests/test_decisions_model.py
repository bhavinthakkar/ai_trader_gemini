"""Tests for OpenRouter Decisions API model routing (liquid/d1.3-ultra)."""

import json
import os
from unittest.mock import Mock, patch
import pytest

from llm_service import (
    MODEL_REGISTRY,
    OPENROUTER_DECISIONS_URL,
    get_model_label,
    normalize_model_key,
    query_llm,
)
from signal_schema import validate_signal_json


class TestDecisionsModelRouting:
    def test_aliases_resolve_to_liquid_d1_3_ultra(self):
        for alias in (
            "liquid/d1.3-ultra",
            "d1.3-ultra",
            "d1.3",
            "liquid-ultra",
            "liquid",
            "https://openrouter.ai/liquid/d1.3-ultra",
        ):
            assert normalize_model_key(alias) == "liquid/d1.3-ultra"

        cfg = MODEL_REGISTRY["liquid/d1.3-ultra"]
        assert cfg["provider"] == "openrouter_decisions"
        assert cfg["model"] == "liquid/d1.3-ultra"
        assert "LiquidAI: d1.3-ultra" in get_model_label("d1.3-ultra")

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-openrouter-key"}, clear=False)
    def test_query_llm_calls_decisions_api_and_passes_schema(self):
        recorded = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            recorded["url"] = url
            recorded["headers"] = headers
            recorded["payload"] = json
            resp = Mock()
            resp.status_code = 200
            resp.json.return_value = {
                "id": "gen-dec-test-123",
                "model": "liquid/d1.3-ultra-20261130",
                "provider": "Liquid",
                "answers": {
                    "decision": {
                        "type": "choice",
                        "choice": "BUY",
                        "probabilities": {"BUY": 0.78, "SELL": 0.22},
                        "confidence": 0.56,
                    },
                    "primary_driver": {
                        "type": "choice",
                        "choice": "QUANT_STRUCTURE",
                        "probabilities": {"QUANT_STRUCTURE": 0.65, "NEWS_CATALYST": 0.20},
                        "confidence": 0.45,
                    },
                    "forecast_20d_outlook": {
                        "type": "choice",
                        "choice": "OUTPERFORM",
                        "probabilities": {"OUTPERFORM": 0.72, "MARKET_LIKE": 0.18, "UNDERPERFORM": 0.10},
                        "confidence": 0.54,
                    },
                    "sector_catalyst_polarity": {"type": "score", "score": 3.4, "confidence": 0.70},
                    "short_term_trend_strength": {"type": "score", "score": 3.1, "confidence": 0.65},
                    "valuation_and_quality_support": {"type": "noul", "noul": 0.88, "confidence": 0.88},
                    "event_and_volatility_risk": {"type": "noul", "noul": 0.41, "confidence": 0.59},
                },
                "usage": {"input_tokens": 1200, "output_tokens": 0, "cost": 0.00005},
            }
            return resp

        user_prompt = (
            "Target Ticker: SNDK\n"
            '  "total_cash": 5206000128.0,\n'
            '  "net_debt": -5005000128.0,\n'
            "Official SEC URL: https://www.sec.gov/Archives/edgar/data/2023554/0001242648-26-000063-index.htm\n"
            "1. DETERMINISTIC QUANT SCORE: 79.96 / 100\n"
        )
        with patch("llm_service.requests.post", side_effect=fake_post):
            raw_out = query_llm("System text", user_prompt, model_choice="https://openrouter.ai/liquid/d1.3-ultra")

        assert recorded["url"] == OPENROUTER_DECISIONS_URL
        assert recorded["payload"]["model"] == "liquid/d1.3-ultra"
        assert isinstance(recorded["payload"]["state"], list)
        assert "0001242648-26-000063" not in recorded["payload"]["state"][1]
        assert "5206000128" not in recorded["payload"]["state"][1]
        assert '"5.21B"' in recorded["payload"]["state"][1]
        assert '"-5.01B"' in recorded["payload"]["state"][1]
        assert "[SEC-ACCESSION]" in recorded["payload"]["state"][1]
        assert "decision" in recorded["payload"]["questions"]

        parsed = json.loads(raw_out)
        norm, errs = validate_signal_json(
            parsed,
            require_ml_assessment=False,
            required_horizon_sessions=20,
            require_forecast_20d=True,
            expected_ticker="SNDK",
            require_binary_decision=True,
        )
        assert errs == []
        assert norm["decision"] == "BUY"
        assert norm["buy_score"] == pytest.approx(0.78, abs=1e-4)
        assert norm["sell_score"] == pytest.approx(0.22, abs=1e-4)
        assert norm["primary_driver"] == "QUANT_STRUCTURE"
        assert norm["forecast_20d"]["relative_outlook"] == "OUTPERFORM"
        assert parsed["decisions_api_raw"]["id"] == "gen-dec-test-123"

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-openrouter-key"}, clear=False)
    def test_decisions_api_refusal_triggers_fallback_or_raises(self):
        def fake_post(url, headers=None, json=None, timeout=None):
            resp = Mock()
            resp.status_code = 200
            resp.json.return_value = {
                "model": json["model"],
                "answers": {
                    "decision": {"type": "refusal"},
                    "primary_driver": {"type": "refusal"},
                    "forecast_20d_outlook": {"type": "refusal"},
                },
            }
            return resp

        with patch("llm_service.requests.post", side_effect=fake_post):
            with pytest.raises(ValueError, match="refused"):
                query_llm("System", "Target Ticker: SNDK", model_choice="d1.3-ultra")
