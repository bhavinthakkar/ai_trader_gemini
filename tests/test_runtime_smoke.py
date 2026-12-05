"""Runtime smoke tests for RAG optimization, Danelfin daily runner, and app.py contracts."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from quant.order_execution import OperationalKillSwitch
from rag_service import RAGService, _compute_bm25_normalized, _tokenize_bm25


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestRAGOptimizations(unittest.TestCase):
    def test_rag_service_shares_cached_embed_model(self):
        rag_a = RAGService(top_k=2)
        rag_b = RAGService(top_k=4)
        self.assertIs(rag_a.embed_model, rag_b.embed_model)

    def test_retrieve_knowledge_batches_all_question_embeddings(self):
        rag = RAGService.__new__(RAGService)
        rag.top_k = 2
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        rag.text_splitter = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=50)
        rag.last_retrieved_evidence_records = []

        calls = []

        def fake_embed(texts):
            calls.append(list(texts))
            return np.ones((len(texts), 8), dtype=np.float32)

        rag.generate_embeddings = fake_embed
        payload = {
            "symbol": "NVDA",
            "news": [
                {
                    "title": "NVDA SEC 8-K capex guidance update",
                    "summary": "Management raised Q4 data center capex outlook.",
                    "source": "Reuters",
                    "published_at": "2026-11-28",
                }
            ],
        }
        res = rag.retrieve_knowledge_by_questions(payload, {}, max_per_question=1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(calls[1]), 7)
        self.assertIn("Recent Material Events (Last 24h / 7d)", res)
        self.assertIn("Sector & Industry News Catalysts (Last 24h / 7d)", res)

    def test_bm25_boosts_exact_keyword_match(self):
        from collections import Counter
        import math

        docs = [
            "SEC Form 8-K disclosed new NVDA data center capex guidance.",
            "General macro commentary about interest rates and housing starts.",
        ]
        toks = [_tokenize_bm25(d) for d in docs]
        tfs = [Counter(t) for t in toks]
        dls = [len(t) for t in toks]
        avg_dl = sum(dls) / len(dls)
        idf = {term: math.log(1.0 + (2 - 1 + 0.5) / 1.5) for tf in tfs for term in tf}
        scores = _compute_bm25_normalized(_tokenize_bm25("NVDA 8-K capex"), tfs, dls, idf, avg_dl)
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(scores[0], 1.0)
        self.assertEqual(scores[1], 0.0)


class TestDanelfinDailyRunnerSmoke(unittest.TestCase):
    def test_run_daily_danelfin_pipeline_handles_empty_picks(self):
        import danelfin_daily_runner

        mock_svc = MagicMock()
        mock_svc.get_usage.return_value = {"call_count": 1, "monthly_limit": 500, "safe_remaining": 499, "remaining": 499}
        mock_svc.get_daily_picks_tickers.return_value = []
        with patch("danelfin_daily_runner.DanelfinService", return_value=mock_svc):
            res = danelfin_daily_runner.run_daily_danelfin_pipeline(limit=5, min_score=7, dry_run=True)
        self.assertEqual(res.get("status"), "error")

    def test_run_daily_danelfin_pipeline_runs_master_with_filtered_tickers(self):
        import danelfin_daily_runner

        mock_svc = MagicMock()
        mock_svc.get_usage.side_effect = [
            {"call_count": 1, "monthly_limit": 500, "safe_remaining": 499, "remaining": 499},
            {"call_count": 2, "monthly_limit": 500, "safe_remaining": 498, "remaining": 498},
        ]
        mock_svc.get_daily_picks_tickers.return_value = ["NVDA", "MSFT"]
        with patch("danelfin_daily_runner.DanelfinService", return_value=mock_svc), patch(
            "danelfin_daily_runner.run_master", return_value={"stocks_analyzed": 2}
        ) as mock_master:
            res = danelfin_daily_runner.run_daily_danelfin_pipeline(model="flint", limit=2, min_score=7, dry_run=True)
        self.assertEqual(res.get("stocks_analyzed"), 2)
        mock_master.assert_called_once()
        self.assertEqual(mock_master.call_args.kwargs["tickers"], "NVDA,MSFT")


class TestAppPyContracts(unittest.TestCase):
    def test_app_py_has_valid_ast_no_use_container_width_and_valid_kill_switch_calls(self):
        app_src = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
        tree = ast.parse(app_src, filename="app.py")
        self.assertNotIn("use_container_width=", app_src)

        reset_calls = []
        trip_calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "GLOBAL_KILL_SWITCH"
                ):
                    kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
                    if node.func.attr == "reset":
                        reset_calls.append(kw_names)
                    elif node.func.attr == "trip":
                        trip_calls.append(kw_names)

        self.assertTrue(reset_calls, "Expected GLOBAL_KILL_SWITCH.reset call in app.py")
        self.assertTrue(trip_calls, "Expected GLOBAL_KILL_SWITCH.trip call in app.py")
        for kws in reset_calls:
            self.assertNotIn("operator", kws)
            self.assertIn("actor", kws)
            self.assertIn("reason", kws)
        for kws in trip_calls:
            self.assertNotIn("operator", kws)
            self.assertIn("actor", kws)
            self.assertIn("reason", kws)

        # Ensure OperationalKillSwitch signatures actually accept those kwargs
        ks = OperationalKillSwitch(persist_db=False)
        ks.trip(reason="MANUAL_OPERATOR_TRIP", details="smoke", actor="WebConsole")
        self.assertTrue(ks.is_tripped)
        ks.reset(actor="WebConsole", reason="smoke reset")
        self.assertFalse(ks.is_tripped)


if __name__ == "__main__":
    unittest.main()
