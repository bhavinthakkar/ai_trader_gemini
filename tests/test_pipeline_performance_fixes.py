"""Regression and behavior tests for live pipeline performance, IV, outcome, and LLM fallback fixes."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import db
import llm_service
import master
from gloomberb_service import GloomberbService
from main import normalize_master_trader_json
from quant.entry_setups import evaluate_pullback_setup
from quant.policy_config import load_policy_config


class TestPipelinePerformanceFixes(unittest.TestCase):
    def test_atm_iv_median_resists_wing_outliers(self):
        """Median ATM IV computation filters extreme wing quotes instead of spiking avg IV > 150%."""
        calls = [
            {"strike": 100.0, "bid": 3.0, "volume": 50, "openInterest": 200, "impliedVolatility": 0.40},
            {"strike": 102.0, "bid": 2.4, "volume": 40, "openInterest": 180, "impliedVolatility": 0.44},
            {"strike": 98.0, "bid": 4.2, "volume": 35, "openInterest": 150, "impliedVolatility": 0.42},
            {"strike": 105.0, "bid": 1.1, "volume": 10, "openInterest": 50, "impliedVolatility": 3.90},
        ]
        dec_iv, iv_pct = GloomberbService._compute_atm_iv_pct(calls, 100.0)
        self.assertIsNotNone(iv_pct)
        self.assertLess(iv_pct, 50.0)
        self.assertAlmostEqual(iv_pct, 42.0, places=1)
        self.assertAlmostEqual(dec_iv, 0.42, places=3)

    def test_pullback_ignores_annualized_hv_20d_and_positive_5d_rally(self):
        """Annualized hv_20d=45.0% must not be compared to max_vol_factor=2.50, and +5d gain is dd_5d=0."""
        policy = load_policy_config()
        tech = {
            "current_price": 146.0,
            "ema20": 147.0,
            "ema50": 140.0,
            "ema200": 125.0,
            "atr": 4.0,
            "change_5d_pct": "-2.5%",
            "rsi14": 46.0,
            "high_20d": 152.0,
            "low_20d": 142.0,
            "rvol_20d": 1.1,
            "reward_risk_ratio": 2.0,
            "avg_dollar_vol_20d": 80_000_000.0,
            "days_to_earnings": 45,
            "hv_20d": 45.0,  # Annualized 45% HV must NOT fail max_vol_factor=2.50
        }
        scores = {
            "composite_quantitative_score": 72.0,
            "trend_score": 75.0,
            "sector_relative_score": 68.0,
            "market_alpha_score": 70.0,
            "valuation_history_score": 65.0,
            "peer_valuation_score": 62.0,
        }
        res = evaluate_pullback_setup(tech, scores, policy=policy)
        self.assertTrue(res.qualified)

        # Positive 5d return in normalize_master_trader_json must record 0.0 drawdown (not trigger OVERSOLD_DIP_BUY)
        m_data = dict(
            tech,
            rsi14=35.0,
            change_5d_pct="+12.5%",
            suggested_stop_loss=136.0,
            suggested_target_price=168.0,
            target_price=120.0,  # Invalid target below entry 146.0 -> snapped to structural target > 146
            deterministic_5pillar_scores=scores,
            deterministic_data_completeness=0.95,
        )
        data = {
            "stock": "TEST",
            "decision": "BUY",
            "primary_driver": "QUANT_STRUCTURE",
            "confidence": 0.75,
            "buy_score": 0.75,
            "hold_score": 0.15,
            "sell_score": 0.10,
            "data_completeness": 0.95,
            "horizon_days": 20,
            "quant_score": 72.0,
            "pillar_scores": scores,
        }
        out = normalize_master_trader_json(data, "TEST", m_data, {}, {"news": []}, policy=policy)
        self.assertGreater(out["target_price"], 146.0)
        self.assertEqual(out["setup_evidence"]["drawdown_5d_pct"], 0.0)

    def test_update_signal_outcomes_skips_nan_and_handles_sell_stops(self):
        """NaN tail bars are skipped cleanly, and SELL outcomes track directional stop/target + dedup stats."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
            db_path = tf.name

        try:
            db.init_db(db_path)
            past_dt = (datetime.now(timezone.utc) - timedelta(days=40)).strftime("%Y-%m-%d %H:%M:%S")

            # Insert 2 identical SELLs in same week + 1 BUY with NaN forward bar
            db.save_results([
                {
                    "stock": "XYZ",
                    "decision": "SELL",
                    "model_decision": "SELL",
                    "entry_price": 100.0,
                    "stop_loss_price": 110.0,
                    "target_price": 82.0,
                    "horizon_days": 20,
                },
                {
                    "stock": "XYZ",
                    "decision": "SELL",
                    "model_decision": "SELL",
                    "entry_price": 100.0,
                    "stop_loss_price": 110.0,
                    "target_price": 82.0,
                    "horizon_days": 20,
                },
                {
                    "stock": "NAN_SYM",
                    "decision": "BUY",
                    "model_decision": "BUY",
                    "entry_price": 50.0,
                    "stop_loss_price": 45.0,
                    "target_price": 60.0,
                    "horizon_days": 20,
                },
            ], db_path=db_path)
            with db.get_connection(db_path) as conn:
                conn.execute("UPDATE signals SET timestamp = ?", (past_dt,))
                conn.commit()

            dates = pd.bdate_range(end=datetime.now(timezone.utc).date(), periods=22)
            sell_df = pd.DataFrame({
                "Open": [100.0] * 22,
                "High": [103.0] * 22,   # Never reached stop=110
                "Low": [81.0 if i == 10 else 92.0 for i in range(22)],  # Hit target=82
                "Close": [88.0] * 22,
            }, index=dates)

            nan_df = pd.DataFrame({
                "Open": [50.0, 50.5],
                "High": [51.0, np.nan],
                "Low": [49.0, np.nan],
                "Close": [50.0, np.nan],
            }, index=dates[:2])

            def fake_ticker(sym):
                t = MagicMock()
                t.history.return_value = sell_df if sym == "XYZ" else nan_df
                return t

            with patch("yfinance.Ticker", side_effect=fake_ticker):
                evaluated = db.update_signal_outcomes(db_path=db_path, min_bars=20, force=False)

            self.assertEqual(evaluated, 2)
            stats = db.get_outcome_performance_stats(db_path=db_path)
            self.assertEqual(stats["total_evaluated"], 2)
            self.assertEqual(stats["win_rate_pct"], 100.0)
            self.assertEqual(stats["executed_trades"]["count"], 2)
            self.assertEqual(stats["dedup_executed_trades"]["count"], 1)

            with db.get_connection(db_path) as conn:
                rows = conn.execute(
                    "SELECT hit_target, hit_stop, is_profitable FROM signal_outcomes"
                ).fetchall()
                self.assertEqual(len(rows), 2)
                for r in rows:
                    self.assertEqual(r["hit_target"], 1)
                    self.assertEqual(r["hit_stop"], 0)
                    self.assertEqual(r["is_profitable"], 1)
        finally:
            if os.path.exists(db_path):
                os.remove(db_path)

    def test_llm_first_token_stall_falls_back_quickly(self):
        """A stalled primary OpenRouter stream with 0 content tokens falls back before 600s exhaustion."""
        seen = []

        def fake_post(url, headers=None, json=None, timeout=None, stream=None):
            seen.append(json["model"])
            resp = Mock()
            resp.status_code = 200
            if json["model"] == "~recursive/flint-latest:free":
                # Stream keepalives slowly enough to trip first_token_timeout (~0.02s in test)
                def slow_lines():
                    for _ in range(5):
                        time.sleep(0.015)
                        yield b": ping"
                resp.iter_lines.side_effect = slow_lines
            else:
                chunk = f'data: {{"choices": [{{"delta": {{"content": "{{\\"decision\\": \\"HOLD\\"}}"}}, "finish_reason": "stop"}}]}}\n\n'
                resp.iter_lines.side_effect = lambda: iter([chunk.encode("utf-8"), b"data: [DONE]"])
            return resp

        with (
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
            patch.object(llm_service, "OPENROUTER_FIRST_TOKEN_TIMEOUT", 0.02),
            patch.object(llm_service, "OPENROUTER_PER_MODEL_TIMEOUT", 5),
            patch.object(llm_service, "OPENROUTER_TOTAL_TIMEOUT", 60),
            patch("llm_service.requests.post", side_effect=fake_post),
        ):
            out = llm_service.query_llm("sys", "usr", model_choice="flint")

        self.assertEqual(out, '{"decision": "HOLD"}')
        self.assertEqual(seen, ["~recursive/flint-latest:free", "openrouter/free"])

    def test_master_cooldown_hours_skips_recent_symbol(self):
        """master.run_master skips recently scanned symbols when cooldown_hours is set."""
        fake_stocks = [
            {"symbol": "NU", "price": 13.0, "volume": 1000000},
            {"symbol": "AAPL", "price": 200.0, "volume": 1000000},
        ]
        recent_ts = (datetime.now(timezone.utc) - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")

        def fake_latest(sym):
            if sym == "NU":
                return {"symbol": "NU", "decision": "BUY", "confidence": 0.67, "timestamp": recent_ts}
            return None

        with (
            patch("master.ensure_streamlit_running", return_value=(True, "http://localhost:8501", "http://localhost:8501")),
            patch("master.run_dashboard_script", return_value=(0, {"stocks": fake_stocks})),
            patch("master.get_latest_signal", side_effect=fake_latest),
            patch("master.run_main_analysis", return_value=(0, 0.1)) as mock_main,
        ):
            report = master.run_master(
                model="free",
                limit=2,
                delay=0.0,
                cooldown_hours=24.0,
                dry_run=False,
            )

        self.assertEqual(mock_main.call_count, 1)
        self.assertEqual(mock_main.call_args.kwargs["symbol"], "AAPL")
        self.assertTrue(report["results"][0]["skipped"])


if __name__ == "__main__":
    unittest.main()
