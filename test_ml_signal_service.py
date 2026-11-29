import csv
import datetime
import os
import tempfile
import unittest
from unittest import mock
from ml_signal_service import (
    classify_ml_signal,
    get_ml_context,
    get_all_ml_scores,
    get_out_of_scope_context,
)
from db import _enrich_signal_dict


def _write_temp_scores_csv(path: str, score_date: str) -> None:
    fieldnames = [
        "ticker",
        "date",
        "score_date",
        "sector",
        "model_as_of",
        "ml_rank",
        "ml_rank_percentile",
        "predicted_20d_excess_return",
        "ml_model_name",
        "target_horizon_sessions",
        "in_top_5_portfolio",
        "in_top_10_portfolio",
    ]
    rows = [
        {"ticker": "MRVL", "rank": 1, "pct": 1.0, "ret": 0.085, "top5": "True"},
        {"ticker": "NVDA", "rank": 2, "pct": 0.85, "ret": 0.062, "top5": "True"},
        {"ticker": "AVGO", "rank": 3, "pct": 0.70, "ret": 0.041, "top5": "True"},
        {"ticker": "AMD", "rank": 4, "pct": 0.50, "ret": 0.015, "top5": "True"},
        {"ticker": "AAPL", "rank": 5, "pct": 0.30, "ret": -0.010, "top5": "True"},
        {"ticker": "MSFT", "rank": 6, "pct": 0.15, "ret": -0.025, "top5": "False"},
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                "ticker": r["ticker"],
                "date": score_date,
                "score_date": score_date,
                "sector": "Information Technology",
                "model_as_of": score_date,
                "ml_rank": r["rank"],
                "ml_rank_percentile": r["pct"],
                "predicted_20d_excess_return": r["ret"],
                "ml_model_name": "xgb_focused_test",
                "target_horizon_sessions": 20,
                "in_top_5_portfolio": r["top5"],
                "in_top_10_portfolio": "True",
            })


class TestMLSignalService(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
        self._tmp.close()
        _write_temp_scores_csv(self._tmp.name, datetime.date.today().isoformat())
        self._env_patch = mock.patch.dict(os.environ, {"STOCK_ML_SCORES_PATH": self._tmp.name})
        self._env_patch.start()

    def tearDown(self):
        self._env_patch.stop()
        if os.path.exists(self._tmp.name):
            os.remove(self._tmp.name)
    def test_classify_ml_signal_tiers(self):
        # Top quintile (>= 80)
        c85 = classify_ml_signal(85.0)
        self.assertEqual(c85["signal"], "STRONG OUTPERFORM")
        self.assertEqual(c85["stance"], "BULLISH")
        self.assertIn("Top Quintile", c85["tier"])

        # Quintile 2 (60-80)
        c70 = classify_ml_signal(70.0)
        self.assertEqual(c70["signal"], "OUTPERFORM")
        self.assertEqual(c70["stance"], "BULLISH")

        # Quintile 3 (40-60)
        c50 = classify_ml_signal(50.0)
        self.assertEqual(c50["signal"], "MARKET PERFORM")
        self.assertEqual(c50["stance"], "NEUTRAL")

        # Quintile 4 (20-40)
        c30 = classify_ml_signal(30.0)
        self.assertEqual(c30["signal"], "UNDERPERFORM")
        self.assertEqual(c30["stance"], "BEARISH")

        # Bottom quintile (< 20)
        c10 = classify_ml_signal(10.0)
        self.assertEqual(c10["signal"], "STRONG UNDERPERFORM")
        self.assertEqual(c10["stance"], "BEARISH")

        # None / unavailable
        c_none = classify_ml_signal(None)
        self.assertEqual(c_none["signal"], "UNAVAILABLE")
        self.assertEqual(c_none["stance"], "UNAVAILABLE")

    def test_get_ml_context_focused_ticker(self):
        ctx = get_ml_context("MRVL")
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx["ticker"], "MRVL")
        self.assertTrue(ctx["in_scope"])
        self.assertEqual(ctx["rank"], 1)
        self.assertGreaterEqual(ctx["universe_size"], 1)
        self.assertEqual(ctx["target_horizon_sessions"], 20)
        self.assertGreaterEqual(ctx["score_0_100"], 0.0)
        self.assertLessEqual(ctx["score_0_100"], 100.0)
        self.assertIn("signal", ctx)
        self.assertIn("badge", ctx)
        self.assertIn("predicted_20d_excess_return", ctx)
        self.assertTrue(ctx["in_top_5_portfolio"] or ctx["in_top_10_portfolio"])

    def test_get_ml_context_out_of_scope_returns_sensible_value(self):
        # A ticker outside the scope of both the focused model and broad model
        ctx = get_ml_context("NONEXISTENT_TICKER_12345")
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx["ticker"], "NONEXISTENT_TICKER_12345")
        self.assertFalse(ctx["in_scope"])
        self.assertEqual(ctx["status"], "OUT_OF_SCOPE")
        self.assertEqual(ctx["model_status"], "OUT_OF_SCOPE")
        self.assertIsNone(ctx["score_0_100"])
        self.assertEqual(ctx["ml_weight"], 0.0)
        self.assertIsNone(ctx["raw_score_0_100"])
        self.assertIsNone(ctx["predicted_20d_excess_return"])
        self.assertEqual(ctx["signal"], "OUT_OF_SCOPE")
        self.assertEqual(ctx["stance"], "UNAVAILABLE")
        self.assertIn("OUT OF SCOPE", ctx["badge"])
        self.assertFalse(ctx["in_top_10_portfolio"])
        self.assertIn("outside", ctx["message"].lower())

        # Empty / None inputs still return out of scope context or None
        empty_ctx = get_ml_context("")
        self.assertFalse(empty_ctx["in_scope"])
        none_ctx = get_ml_context(None)
        self.assertFalse(none_ctx["in_scope"])

    def test_get_all_ml_scores_returns_focused_universe(self):
        scores = get_all_ml_scores()
        self.assertIsInstance(scores, list)
        self.assertGreaterEqual(len(scores), 5)
        # Should be ordered by rank ascending
        self.assertEqual(scores[0]["rank"], 1)
        self.assertEqual(scores[0]["ticker"], "MRVL")
        self.assertLessEqual(scores[0]["rank"], scores[1]["rank"])
        self.assertIn("signal", scores[0])
        self.assertIn("predicted_20d_excess_return", scores[0])

    def test_enrich_signal_dict(self):
        sample = {
            "symbol": "MRVL",
            "decision": "BUY",
            "quant_score": 85.0,
            "raw_json": None,
        }
        enriched = _enrich_signal_dict(sample)
        self.assertIsNotNone(enriched.get("ml_score"))
        self.assertIsNotNone(enriched.get("ml_signal_label"))
        self.assertIsNotNone(enriched.get("ml_predicted_return"))
        self.assertEqual(enriched.get("ml_rank"), 1)

    def test_stale_scores_rejected_with_no_neutral_fallback(self):
        old_date = (datetime.date.today() - datetime.timedelta(days=45)).isoformat()
        _write_temp_scores_csv(self._tmp.name, old_date)
        ctx = get_ml_context("MRVL", max_age_days=30)
        self.assertFalse(ctx["in_scope"])
        self.assertEqual(ctx["model_status"], "STALE_SCORE")
        self.assertIsNone(ctx["ml_score"])
        self.assertEqual(ctx["ml_weight"], 0.0)
        self.assertEqual(get_all_ml_scores(max_age_days=30), [])


if __name__ == "__main__":
    unittest.main()
