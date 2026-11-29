---
name: market-expert
description: >-
  Use when modifying, debugging, or testing the ai_trader_gemini quantitative
  scoring, ML ranking, RAG evidence, compliance gate, position sizing, order
  execution, shadow trading, FastAPI, or CLI pipelines in this repository.
---

# AI Trader Project Expert (`ai_trader_gemini`)

Project-specific architecture, non-negotiable invariants, and verification workflows.

## 1. Module Layout & Ownership

* **Canonical quant & execution logic lives in [`quant/`](../../quant/):**
  * Scoring & ML: `pillar_scores.py`, `quality_adjustments.py`, `volatility.py`, `composite_score.py`, `build_training_table.py`, `lambdamart_ranker.py`, `walk_forward_evaluation.py`
  * Policy, sizing & execution: `policy_config.py`, `trade_geometry.py`, `signal_strength.py`, `compliance_gates.py`, `decision_precedence.py`, `position_sizing.py`, `portfolio_controls.py`, `order_execution.py`, `shadow_trading.py`
* **Top-level wrappers** (`decision_precedence.py`, `order_execution.py`, `compliance_gates.py`, `policy_config.py`, `portfolio_controls.py`, `position_sizing.py`, `shadow_trading.py`, `signal_strength.py`, `trade_geometry.py`) re-export from `quant/`. Edit the `quant/` module, not only a root wrapper.
* **Single source of policy truth:** [`config/trading_policy.yaml`](../../config/trading_policy.yaml) (loaded by `policy_config.py`). Keep thresholds (`buy_minimum`, `dip_buy_minimum`, `short_maximum`, `reward_risk_minimum`, etc.) in config rather than hardcoding magic numbers.
* **Services & entrypoints:** `main.py` (CLI / 6-agent pipeline), `master.py` (universe runner), `quantitative_scoring_service.py`, `ml_signal_service.py`, `rag_service.py`, `llm_service.py`, `catalyst_service.py`, `ticker_resolver.py` (US + EU ISIN/gettex/XETRA), `db.py` (SQLite `trader.db`), `api.py` (FastAPI), `app.py` (Streamlit), `mobile_app/` (Expo — see `mobile_app/AGENTS.md`).

## 2. Non-Negotiable Domain Invariants

When editing scoring, ML, RAG, compliance, or execution code, preserve these contracts:

1. **Deterministic-first & LLM boundary:** LLMs synthesize qualitative evidence and theses; they must **never** override deterministic compliance gates (`BuyFloorGate`, `RewardToRiskGate`, `VolatilityEventLiquidityGate`, `SellExitSymmetryGate`, `GatedConfidenceGate`) or authorize an order with malformed JSON.
2. **Centered volatility dampening & missing-data safety:**
   * Volatility dampening is centered at `50.0`: `Q_final = 50.0 + (Q_adjusted - 50.0) * vol_factor` (so `50.0` remains invariant).
   * At least `MIN_REQUIRED_PILLARS = 3` of 5 pillars must be valid; missing required inputs must never produce a stronger signal merely by being missing.
   * Value traps use Design B hard eligibility veto (`FQ-VETO-01` -> `is_buy_eligible = False`), not arbitrary double-counted score deductions.
3. **ML score semantics & zero lookahead (`ML-SEM-01`, `ML-SEM-02`):**
   * `ml_score` (0–100) is an ordinal cross-sectional percentile within the peer group—not expected return or win probability.
   * For `OUT_OF_SCOPE`, `STALE_SCORE`, or `SCHEMA_MISMATCH`, set `ml_score = None` and `ml_weight = 0.0`. **Never** inject a synthetic `50.0` fallback.
   * Walk-forward training/evaluation must enforce purged cutoffs (`decision_date < cutoff` and `label_end_date <= cutoff`).
4. **Point-in-Time (PIT) RAG evidence:** Evidence chunks in `rag_service.py` / `evidence_record.py` must respect PIT timestamps and dual-horizon separation (`CURRENT` vs `HISTORICAL`).
5. **Execution state machine & kill switch:**
   * A `SIGNAL_GENERATED` recommendation must **never** be recorded as an executed trade.
   * `GLOBAL_KILL_SWITCH` (`OperationalKillSwitch`) fails closed for new risk entries (`BUY`, `SELL_SHORT`) while permitting defensive exits.
6. **LLM provider contracts (`llm_service.py`):**
   * SSE stream parsing in `_collect_sse_content` must terminate on either `finish_reason` OR `[DONE]` (NVIDIA NIM does not reliably send `[DONE]`).
   * Keep `bunny` separate without adding a silent fallback unless explicitly requested.

## 3. Environment & Verification Commands

Always use the project virtualenv (`./venv/bin/python` / `./venv/bin/pytest`), never system Python:

```bash
# Root unit tests (fast, offline, mocked LLM/network)
./venv/bin/python -m unittest discover -s . -p "test_*.py"

# Quant, policy, execution, shadow & property-based invariant suites
./venv/bin/pytest tests/

# Targeted invariant / math checks
./venv/bin/pytest tests/test_math_components.py tests/test_property_based_invariants.py
```

### Before Claiming Done
* Run both relevant `tests/` suites and root `test_*.py` tests covering any touched module.
* Verify `db.py` schema changes migrate cleanly on existing SQLite tables (`init_db`) without breaking concurrent readers (`api.py`, `app.py`, `systemd/` timers).
* For `app.py` UI changes, also consult the `developing-with-streamlit` skill. For `mobile_app/`, follow `mobile_app/AGENTS.md`.
