"""Runtime CPU/thread guardrails for resource-constrained hosts (e.g., Raspberry Pi).

Import and call ``apply_cpu_thread_limits()`` before importing NumPy, PyTorch,
ONNX Runtime, XGBoost, or FastEmbed so native BLAS/OpenMP pools do not spawn
threads across every core by default. Explicit environment overrides always win.
"""

from __future__ import annotations

import os
from typing import Final

_THREAD_ENV_VARS: Final[tuple[str, ...]] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "FASTEMBED_THREADS",
)


def apply_cpu_thread_limits(default_threads: int = 2) -> int:
    """Cap native math/ML thread pools via ``os.environ.setdefault``."""
    raw = os.getenv("AI_TRADER_CPU_THREADS", "").strip()
    if raw:
        try:
            threads = max(1, int(raw))
        except ValueError:
            threads = max(1, default_threads)
    else:
        threads = max(1, default_threads)

    thread_str = str(threads)
    for var in _THREAD_ENV_VARS:
        os.environ.setdefault(var, thread_str)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return threads
