#!/usr/bin/env python3
"""Tests for Raspberry Pi CPU/thread limits, lazy quant imports, and batched RAG."""

import os
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from runtime_limits import apply_cpu_thread_limits


class TestRuntimeLimits(unittest.TestCase):
    def test_apply_cpu_thread_limits_sets_defaults_without_overwriting(self):
        env_patch = {
            "OMP_NUM_THREADS": "6",
        }
        keys = [
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "TORCH_NUM_THREADS",
            "FASTEMBED_THREADS",
            "TOKENIZERS_PARALLELISM",
            "AI_TRADER_CPU_THREADS",
        ]
        saved = {k: os.environ.get(k) for k in keys}
        try:
            for k in keys:
                os.environ.pop(k, None)
            os.environ.update(env_patch)

            threads = apply_cpu_thread_limits(default_threads=2)
            self.assertEqual(threads, 2)
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "6")
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "2")
            self.assertEqual(os.environ["FASTEMBED_THREADS"], "2")
            self.assertEqual(os.environ["TOKENIZERS_PARALLELISM"], "false")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_apply_cpu_thread_limits_honors_ai_trader_cpu_threads(self):
        saved = os.environ.get("AI_TRADER_CPU_THREADS")
        saved_omp = os.environ.get("OMP_NUM_THREADS")
        try:
            os.environ["AI_TRADER_CPU_THREADS"] = "3"
            os.environ.pop("OMP_NUM_THREADS", None)
            self.assertEqual(apply_cpu_thread_limits(default_threads=2), 3)
            self.assertEqual(os.environ["OMP_NUM_THREADS"], "3")
        finally:
            if saved is None:
                os.environ.pop("AI_TRADER_CPU_THREADS", None)
            else:
                os.environ["AI_TRADER_CPU_THREADS"] = saved
            if saved_omp is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = saved_omp


class TestLazyQuantImports(unittest.TestCase):
    def test_importing_composite_score_does_not_load_xgboost(self):
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import quant.composite_score; print('xgboost' in sys.modules)",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.stdout.strip(), "False")

    def test_lazy_attribute_resolution_on_quant_package(self):
        import quant

        self.assertIsNotNone(quant.MonteCarloSimulator)
        self.assertIsNotNone(quant.FROZEN_16_FACTORS)


class TestRAGThermalOptimizations(unittest.TestCase):
    def test_rag_init_caps_threads_and_falls_back_when_not_cached(self):
        import rag_service

        mock_model = MagicMock()
        with patch.dict(rag_service._EMBED_MODEL_CACHE, {}, clear=True), patch.object(
            rag_service,
            "TextEmbedding",
            side_effect=[RuntimeError("not cached"), mock_model],
        ) as mock_te:
            svc = rag_service.RAGService(threads=2)

        self.assertIs(svc.embed_model, mock_model)
        self.assertEqual(mock_te.call_count, 2)
        self.assertEqual(
            mock_te.call_args_list[0].kwargs,
            {"model_name": "BAAI/bge-small-en-v1.5", "threads": 2, "local_files_only": True},
        )
        self.assertEqual(
            mock_te.call_args_list[1].kwargs,
            {"model_name": "BAAI/bge-small-en-v1.5", "threads": 2},
        )

    def test_retrieve_knowledge_batches_all_six_queries_in_one_embed_call(self):
        from rag_service import RAGService
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        svc = RAGService.__new__(RAGService)
        svc.top_k = 8
        svc.text_splitter = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=50)
        svc.last_retrieved_evidence_records = []

        embed_calls = []

        def fake_embed(texts):
            embed_calls.append(list(texts))
            return np.ones((len(texts), 4), dtype=np.float32)

        svc.generate_embeddings = fake_embed
        payload = {
            "symbol": "AAPL",
            "news": [
                {"title": f"Headline {i}", "summary": f"Summary {i}", "source": "Reuters", "published_at": "2026-12-17"}
                for i in range(4)
            ],
        }
        result = svc.retrieve_knowledge_by_questions(payload)
        self.assertEqual(len(result), 7)
        # 1 call for document chunks + 1 batched call for all 7 analytical queries
        self.assertEqual(len(embed_calls), 2)
        self.assertEqual(len(embed_calls[1]), 7)


if __name__ == "__main__":
    unittest.main()
