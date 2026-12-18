# Sector-Specific Credit Spreads & Dollar Valuation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ingest free FRED corporate OAS credit spreads and USD valuation metrics, map GICS sectors and thematic cohorts (including `Neocloud / AI Data Center`) to deterministic credit/USD regimes, apply a bounded confidence adjustment (without flipping Gate 5 or applying to non-USD equities), and surface the context in RAG prompts, SQLite, and Streamlit.

**Architecture:** `MacroDataAgent` fetches rating-tier FRED OAS series (`BAMLH0A0HYM2`, `BAMLH0A1HYBB`, `BAMLC0A4CBBB`, `BAMLC0A0CM`), `DTWEXBGS`, and `yfinance` market proxies (`DX-Y.NYB`, `HYG`, `LQD`, `IEF`). A new deterministic module `quant/sector_credit.py` resolves each ticker's sector/theme cohort, enforces non-USD exemption (`currency != "USD"`), computes an unaligned `raw_macro_score` in `[-1.0, +1.0]`, and feeds `SignalStrengthEngine` / `GatedConfidenceGate` (where Gate 5 checks pre-macro `raw_signal_strength` and applies a `±0.08` bounded delta to reported `confidence`), plus `rag_service.py`, `quant/sector_frameworks.py`, `main.py`, `db.py`, and `app.py`.

**Tech Stack:** Python 3.11 (`./venv/bin/python`, `./venv/bin/pytest`), pandas, numpy, yfinance, PyYAML, SQLite3, Streamlit.

**Spec:** [2026-12-18-sector-credit-spreads-and-dollar-valuation-design.md](file:///home/bhavin-thakkar/gitClient/ai_trader_gemini/docs/superpowers/specs/2026-12-18-sector-credit-spreads-and-dollar-valuation-design.md)

## Global Constraints

- Free feeds only (FRED + `yfinance` + existing `gloomberb` CLI); no paid OAS feeds or extra third-party dependencies.
- Non-USD equities (`currency != "USD"`, e.g. `--market EU` or `000660.KS`) bypass deterministic macro adjustment (`macro_confidence_delta = 0.0`, `status = "EXEMPT_NON_USD"`).
- Gate 5 (`GatedConfidenceGate`) checks `min_confidence_threshold` strictly against pre-macro `raw_signal_strength`; `macro_confidence_delta` (`[-0.08, +0.08]` default) adjusts only reported `confidence` and never flips `BUY`/`HOLD`/`SELL` or overrides `HOLD <= 0.60`.
- Missing FRED/ETF/fundamental inputs yield `0.0` confidence adjustment (never inflate confidence).
- Do not alter the 5 deterministic equity pillars (`quant/composite_score.py`), `FROZEN_16_FACTORS`, or `quant/forward_prediction_engine.py`.
- Keep all policy thresholds/cohorts in `config/trading_policy.yaml` loaded via `quant/policy_config.py`; keep top-level wrappers synced with `quant/`.
- Preserve the negative constraint keeping raw FRED yield/rate/OAS numbers out of user-facing `decision_reasoning`.
- All DB migrations in `db.py` (`init_db`) must be additive `ALTER TABLE` statements compatible with existing `trader.db` readers.

## Review Focus

1. **Sign alignment when `model_decision` opposes `candidate_action` or gates force `HOLD`:** `SignalStrengthEngine` must apply `BUY`/`SELL`/`HOLD` sign strictly from its `decision` arg, and `main.py` must align final `confidence` with post-gate `final_decision` (`delta = 0.0` when `HOLD`). (Pinned in Task 3 & Task 5)
2. **Non-USD bypass when `m_data` omits `currency`:** `evaluate_sector_credit_and_dollar` must fall back to `ticker_resolver.get_currency_for_symbol(symbol)` so `ASML.DE` or `000660.KS` still gets `EXEMPT_NON_USD` cleanly. (Pinned in Task 2)
3. **Sparse FRED history (`< 21` or `< 60` valid rows, or `.` gaps):** `MacroDataAgent.fetch_single_fred_series` must return `None` for `change_20d`, `percentile_1y`, and `zscore_1y` without crashing or dividing by zero when std is `0`. (Pinned in Task 1)
4. **Borderline Gate 5 confidence (`0.62 + 0.08 = 0.70` and `0.67 - 0.08 = 0.59`):** `GatedConfidenceGate.evaluate()` must still FAIL `0.62` (pre-macro `< 0.65`) and PASS `0.67` (pre-macro `>= 0.65`) while reporting `0.59` post-macro. (Pinned in Task 3)
5. **Financials leverage exemption & `None`/`"N/A"` safety in stress cap:** `Financials` issuers with high `net_debt_to_ebitda` or missing `interest_coverage` must not trigger the non-Financial acute stress cap or raise `TypeError`. (Pinned in Task 2)

---

### Task 1: Extend `MacroDataAgent` with FRED OAS Tiers, Broad USD, and `yfinance` ETF Proxies

**Files:**
- Modify: `macro_agent.py:16-244`
- Create: `tests/test_macro_credit_and_dollar.py`

**Interfaces:**
- Produces: `MacroDataAgent.analyze(symbol: str = None) -> Dict[str, Any]` returning existing keys plus:
  - `"credit_spreads"`: dict keyed by `"HY"`, `"BB"`, `"BBB"`, `"IG"` (each `{series_id, value_bps, change_5d_bps, change_20d_bps, date}` or `{}`) and `"etf_excess_20d"`: `{"hyg_vs_lqd_pct": Optional[float], "lqd_vs_ief_pct": Optional[float]}`
  - `"dollar_valuation"`: `{primary_source, index_level, change_5d_pct, change_20d_pct, percentile_1y, zscore_1y, valuation_regime, trend_regime, broad_usd_index, dxy_level}`

- [ ] **Step 1: Write failing tests for FRED 20d/1Y stats, OAS bps conversion, Dollar Valuation regimes, sparse history, and `yfinance` timeout fallback**

In `tests/test_macro_credit_and_dollar.py`:
```python
def test_fred_series_computes_5d_20d_and_1y_stats(monkeypatch):
    # Mock 260 ascending/descending observations (including '.' gap and zero-std edge case)
    # Assert change_5d, change_20d, percentile_1y, zscore_1y, and None when < 60 rows

def test_macro_agent_populates_credit_spreads_and_dollar_valuation(monkeypatch):
    # Mock fetch_single_fred_series for DGS10..DTWEXBGS + yfinance DX-Y.NYB, HYG, LQD, IEF
    # Assert credit_spreads["HY"]["value_bps"] == 320.0 (3.20% * 100), change_20d_bps == -30.0
    # Assert credit_spreads["etf_excess_20d"]["hyg_vs_lqd_pct"] is computed
    # Assert dollar_valuation["valuation_regime"] in ("RICH", "FAIR", "CHEAP")
    # Assert dollar_valuation["trend_regime"] in ("STRENGTHENING", "STABLE", "WEAKENING")

def test_macro_agent_yfinance_failure_falls_back_to_fred_dtwexbgs(monkeypatch):
    # Force yfinance.download / Ticker.history to raise RuntimeError
    # Assert analyze() succeeds using DTWEXBGS for dollar_valuation and etf_excess_20d values are None
```

- [ ] **Step 2: Run tests to verify failure**

Run: `./venv/bin/pytest tests/test_macro_credit_and_dollar.py -v`  
Expected: FAIL (`credit_spreads` / `dollar_valuation` keys missing).

- [ ] **Step 3: Implement OAS & Dollar ingestion in `macro_agent.py`**

1. Expand `MacroDataAgent.FRED_SERIES` with:
   - `"BAMLH0A0HYM2": "ICE BofA US High Yield OAS"`
   - `"BAMLH0A1HYBB": "ICE BofA BB US High Yield OAS"`
   - `"BAMLC0A4CBBB": "ICE BofA BBB US Corporate OAS"`
   - `"BAMLC0A0CM": "ICE BofA US Corporate IG OAS"`
   - `"DTWEXBGS": "Nominal Broad U.S. Dollar Index"`
2. Update `fetch_single_fred_series(self, series_id: str)` (raise FRED API `limit=260`; normalize newest-first values across all 3 tiers) via a shared `_summarize_series(values: List[float], latest_date: str) -> Dict[str, Any]` helper returning `date`, `value`, `change_5d`, `change_20d` (index `20` if `len >= 21` else `None`), `percentile_1y` (rank percentile over up to `252` values if `len >= 60` else `None`), and `zscore_1y` (`None` if `len < 60` or `std == 0`).
3. Add `fetch_market_credit_and_dollar(self) -> Dict[str, Any]` using `yf.download(["DX-Y.NYB", "HYG", "LQD", "IEF"], period="1y", progress=False, auto_adjust=True)` wrapped in `try/except` returning `dxy` stats (`level`, `change_5d_pct`, `change_20d_pct`, `percentile_1y`, `zscore_1y`) and `hyg_vs_lqd_pct` / `lqd_vs_ief_pct` 20d excess returns (or `None`s on failure).
4. In `analyze(self, symbol: str = None)`, build `"credit_spreads"` (converting FRED percentage-point OAS values/deltas `× 100` to bps) and `"dollar_valuation"` (`RICH` if `pct >= 75` or `z >= 1.0`, `CHEAP` if `pct <= 25` or `z <= -1.0`, else `FAIR`; `STRENGTHENING` if `change_20d_pct >= 1.5`, `WEAKENING` if `<= -1.5`, else `STABLE`), preferring `DX-Y.NYB` and falling back to `DTWEXBGS`. Keep existing summary/keys intact and append concise credit/USD status to `summary`.

- [ ] **Step 4: Run tests and verify pass**

Run: `./venv/bin/pytest tests/test_macro_credit_and_dollar.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add macro_agent.py tests/test_macro_credit_and_dollar.py
git commit -m "feat(macro): ingest FRED OAS credit tiers, Broad USD, and HYG/LQD/DXY proxies"
```

---

### Task 2: Policy Configuration & Deterministic Sector/Theme Credit Engine (`quant/sector_credit.py`)

**Files:**
- Modify: `config/trading_policy.yaml`
- Modify: `quant/policy_config.py:445-580` (add `SectorMacroConfidenceConfig` & wire into `TradingPolicy`)
- Create: `quant/sector_credit.py`
- Modify: `quant/__init__.py`
- Test: `tests/test_sector_credit.py`

**Interfaces:**
- Produces:
  - `SectorMacroConfidenceConfig` dataclass in `quant/policy_config.py` (with `enabled: bool = True`, `credit_weight: float = 0.70`, `dollar_weight: float = 0.30`, `max_confidence_boost: float = 0.08`, `max_confidence_haircut: float = 0.08`, `thematic_cohorts: Dict[str, Dict[str, Any]]`)
  - `resolve_credit_cohort(symbol: str, sector: Optional[str], currency: Optional[str] = None, policy: Optional[TradingPolicy] = None) -> Dict[str, Any]`
  - `evaluate_sector_credit_and_dollar(symbol: str, sector: Optional[str], macro_data: Optional[Dict[str, Any]], m_data: Optional[Dict[str, Any]] = None, gloomberb_payload: Optional[Dict[str, Any]] = None, policy: Optional[TradingPolicy] = None) -> Dict[str, Any]` returning `{cohort, sector, currency, exempt_non_usd, debt_tier, usd_sensitivity, oas_bps, oas_5d_change_bps, oas_20d_change_bps, sector_credit_score, sector_credit_regime, dollar_index, dollar_percentile_1y, dollar_valuation_regime, dollar_trend_regime, dollar_score, raw_macro_score, max_confidence_boost, max_confidence_haircut, stress_capped, status, notes}`

- [ ] **Step 1: Write failing tests for cohort resolution, credit/USD scoring, non-USD bypass, acute stress cap, and missing-data safety**

In `tests/test_sector_credit.py`:
```python
def test_neocloud_cohort_maps_to_hy_and_tightening_oas_improves_score():
    # symbol="CRWV", sector="Information Technology", currency="USD"
    # HY OAS 20d change = -30 bps, HYG vs LQD = +2.0%, DXY 1Y pct = 45%
    # Assert cohort == "Neocloud / AI Data Center", debt_tier == "HY"
    # Assert sector_credit_regime == "IMPROVING", sector_credit_score > 0.5, raw_macro_score > 0.0

def test_non_usd_equities_bypass_macro_delta_even_without_m_data_currency():
    # symbol="ASML.DE" (m_data={}), symbol="000660.KS" (m_data={})
    # Assert exempt_non_usd is True, status == "EXEMPT_NON_USD", raw_macro_score == 0.0

def test_missing_macro_data_produces_zero_raw_macro_score():
    # macro_data={}, m_data={"currency": "USD"}
    # Assert status == "UNAVAILABLE", raw_macro_score == 0.0, sector_credit_score == 0.0, dollar_score == 0.0

def test_acute_issuer_stress_caps_positive_credit_score_except_financials():
    # Tech/Neocloud issuer with net_debt_to_ebitda=5.5 (or interest_coverage=1.1) and tightening OAS -> sector_credit_score <= 0.0, stress_capped is True
    # Financials issuer ("JPM") with net_debt_to_ebitda=6.0, interest_coverage=None -> stress_capped is False
```

- [ ] **Step 2: Run tests to verify failure**

Run: `./venv/bin/pytest tests/test_sector_credit.py -v`  
Expected: FAIL (`ModuleNotFoundError: No module named 'quant.sector_credit'`).

- [ ] **Step 3: Add `sector_macro_confidence` config to `config/trading_policy.yaml` and `quant/policy_config.py`**

Add `SectorMacroConfidenceConfig` (including `validate()` enforcing weights in `[0, 1]` summing `> 0` and bounds `>= 0`) with default `Neocloud / AI Data Center` cohort (`tickers: [CRWV, NBIS, IREN, APLD, ORCL, CIFR, WULF, HUT]`, `debt_tier: HY`, `usd_sensitivity: MODERATE_HEADWIND`), load it in `load_policy_config`, and add YAML block in `config/trading_policy.yaml`.

- [ ] **Step 4: Implement `quant/sector_credit.py` and export from `quant/__init__.py`**

Implement:
- Currency check using `m_data.get("currency")` or fallback `ticker_resolver.get_currency_for_symbol(symbol)`; return `EXEMPT_NON_USD` (`raw_macro_score = 0.0`) when `currency != "USD"`.
- Sector mapping across all 11 canonical GICS sectors (`normalize_sector_name`) + `Neocloud / AI Data Center` thematic override (`debt_tier` and `usd_sensitivity`).
- `sector_credit_score` (`65%` OAS 20d bps delta on `[-25, +25]` bps + `35%` `HYG/LQD` or `LQD/IEF` 20d excess return on `[-2.5%, +2.5%]`, re-normalized over available signals; acute stress cap `<= 0.0` for non-Financials with `net_debt_to_ebitda > 4.5` or `interest_coverage < 1.5`).
- `dollar_score` combining 1Y percentile `(50 - pct) / 50` (60%) and `-change_20d_pct / 3.0` (40%), clamped `[-1, 1]` and scaled by sector USD sensitivity (`HIGH_HEADWIND=1.0`, `MODERATE_HEADWIND=0.6`, `NEUTRAL=0.0`, `DOMESTIC_DEFENSIVE=-0.25`).
- `raw_macro_score` = weighted combination of `sector_credit_score` and `dollar_score` over available components (`0.0` if disabled or all unavailable).

- [ ] **Step 5: Run tests (including `test_policy_config.py`)**

Run: `./venv/bin/pytest tests/test_sector_credit.py tests/test_policy_config.py -v`  
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add config/trading_policy.yaml quant/policy_config.py quant/sector_credit.py quant/__init__.py tests/test_sector_credit.py
git commit -m "feat(quant): add sector/thematic credit spread and USD valuation scoring module"
```

---

### Task 3: Integrate `macro_confidence_delta` into `SignalStrengthEngine`, `GatedConfidenceGate`, and `StructuredDecision`

**Files:**
- Modify: `quant/signal_strength.py:256-400`
- Modify: `quant/compliance_gates.py:761-888`
- Modify: `quant/structured_decision.py:1271-1338,1455-1510,1544-1622`
- Modify: `tests/test_signal_strength.py` and `tests/test_compliance_gates.py`

**Interfaces:**
- Consumes: `raw_macro_score`, `max_macro_boost`, `max_macro_haircut`, `macro_confidence_context` from Task 2.
- Produces:
  - `SignalStrengthEngine.calculate(..., raw_macro_score: float = 0.0, max_macro_boost: float = 0.08, max_macro_haircut: float = 0.08, macro_confidence_context: Optional[Dict[str, Any]] = None) -> SignalStrengthResult`
  - `GatedConfidenceGate.evaluate(..., raw_macro_score: float = 0.0, macro_confidence_context: Optional[Dict[str, Any]] = None) -> GateResult`
  - `build_structured_decision(..., raw_macro_score: float = 0.0, macro_confidence_context: Optional[Dict[str, Any]] = None) -> StructuredDecision` (including `cert_metrics["confidence_details"]` on certified trades so callers get exact Gate 5 confidence).

- [ ] **Step 1: Write failing tests for direction-aligned delta (`BUY` vs `SELL` vs `HOLD`), Gate 5 pre-macro hurdle invariant, and `StructuredDecision` confidence details**

Add to `tests/test_signal_strength.py` and `tests/test_compliance_gates.py`:
```python
def test_macro_score_sign_aligns_with_buy_sell_hold():
    # Positive raw_macro_score = +1.0:
    # - BUY: signal_strength == round(raw_signal_strength + 0.08, 2), macro_confidence_delta == +0.08
    # - SELL: signal_strength == round(raw_signal_strength - 0.08, 2), macro_confidence_delta == -0.08
    # - HOLD: macro_confidence_delta == 0.0, signal_strength <= 0.60

def test_gate5_checks_pre_macro_confidence_and_never_flips_borderline_trades():
    # Case 1: pre-macro raw_confidence ~0.62 (< 0.65), raw_macro_score=+1.0 (+0.08 -> 0.70):
    #   GatedConfidenceGate.evaluate(...) MUST FAIL with CONFIDENCE_TOO_LOW
    # Case 2: pre-macro raw_confidence ~0.67 (>= 0.65), raw_macro_score=-1.0 (-0.08 -> 0.59):
    #   GatedConfidenceGate.evaluate(...) MUST PASS while final_confidence == 0.59
```

- [ ] **Step 2: Run tests to verify failure**

Run: `./venv/bin/pytest tests/test_signal_strength.py tests/test_compliance_gates.py -v`  
Expected: FAIL (`unexpected keyword argument 'raw_macro_score'`).

- [ ] **Step 3: Update `quant/signal_strength.py`, `quant/compliance_gates.py`, and `quant/structured_decision.py`**

1. In `quant/signal_strength.py`: compute `macro_confidence_delta` inside `calculate()` from `raw_macro_score` and `decision` (`+` for `BUY`/`DEEP BUY`, `-` for `SELL`/`BOOK PROFIT`, `0.0` for `HOLD`), clamped to `[-max_macro_haircut, +max_macro_boost]`. Store pre-macro `raw_signal_strength` BEFORE adding `macro_confidence_delta`; apply `macro_confidence_delta` after `raw_signal` (and dip-buy boost), then apply `HOLD` cap (`hold_ceiling = 0.60`) and clamp `[0.0, 1.0]`. Populate `metrics` (`pre_macro_signal_strength`, `macro_confidence_delta`, plus any keys from `macro_confidence_context`).
2. In `quant/compliance_gates.py`: pass `raw_macro_score`, policy `sector_macro_confidence` bounds, and `macro_confidence_context` through `GatedConfidenceGate.calculate_confidence` and `evaluate`. In `GatedConfidenceGate.evaluate()`, evaluate `if raw_conf < min_thresh:` (using `meta["raw_confidence"]`) so Gate 5 never flips borderline decisions, while `conf` / `meta["final_confidence"]` carries the macro-adjusted value.
3. In `quant/structured_decision.py`: thread `raw_macro_score` and `macro_confidence_context` through `StructuredDecisionEngine.evaluate()` and `build_structured_decision()` to `GatedConfidenceGate.evaluate()` for both `BUY` and `SELL`, and include `cert_metrics["confidence_details"] = dict(g5.metrics)` (and `g5_s.metrics` for `SELL`) when certified. (Confirm root wrappers `signal_strength.py`, `compliance_gates.py`, `structured_decision.py` re-export unchanged.)

- [ ] **Step 4: Run targeted & invariant test suites**

Run: `./venv/bin/pytest tests/test_signal_strength.py tests/test_compliance_gates.py tests/test_structured_decision.py tests/test_property_based_invariants.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add quant/signal_strength.py quant/compliance_gates.py quant/structured_decision.py tests/test_signal_strength.py tests/test_compliance_gates.py
git commit -m "feat(quant): align signal strength and Gate 5 pre-macro hurdle with sector credit/USD delta"
```

---

### Task 4: Sector Frameworks & RAG Prompt Enrichment (`quant/sector_frameworks.py`, `rag_service.py`)

**Files:**
- Modify: `quant/sector_frameworks.py:404-442`
- Modify: `rag_service.py:350-366,445-470,1220-1410,1450-1486`
- Modify: `tests/test_sector_frameworks.py` and `tests/test_plain_english_reasoning.py`

**Interfaces:**
- Consumes: `gloomberb_payload["macro_econ"]["sector_credit_outlook"]` and `["dollar_valuation"]` (populated in `main.py` in Task 5, or passed directly).
- Produces: Sector framework overlay mentioning credit spreads & USD transmission (including a `Neocloud / AI Data Center` thematic block when `credit_cohort` is passed) and bounded `sector_credit_outlook` / `dollar_valuation` keys in `rag_service.get_nemotron_payload` for both `full` and `compact` profiles.

- [ ] **Step 1: Write failing tests for sector credit/USD prompt injection and `decision_reasoning` negative constraint**

In `tests/test_sector_frameworks.py` and `tests/test_plain_english_reasoning.py`:
```python
def test_sector_overlay_includes_credit_and_dollar_guidance_for_neocloud_cohort():
    # format_sector_system_prompt_overlay("Information Technology", credit_cohort="Neocloud / AI Data Center")
    # Assert "Neocloud" and "credit spread" appear in overlay (both compact=False and compact=True)

def test_rag_payload_includes_sector_credit_and_dollar_context_without_breaking_compact_budget():
    # gloomberb_payload with macro_econ["sector_credit_outlook"] and ["dollar_valuation"]
    # Assert compact & full payloads carry sector_credit_outlook and dollar_valuation in STRUCTURED DATA
```

- [ ] **Step 2: Run tests to verify failure**

Run: `./venv/bin/pytest tests/test_sector_frameworks.py tests/test_plain_english_reasoning.py -v`  
Expected: FAIL (`unexpected keyword argument 'credit_cohort'` / missing keys).

- [ ] **Step 3: Implement overlay and RAG prompt updates**

1. In `quant/sector_frameworks.py`: add optional `credit_cohort: Optional[str] = None` to `format_sector_system_prompt_overlay` (default `None` for compatibility) appending a concise credit-spread & USD valuation transmission note (with explicit Neocloud data-center capex financing guidance when `credit_cohort == "Neocloud / AI Data Center"`).
2. In `rag_service.py`: extract `sector_credit_outlook` and `dollar_valuation` from `macro_econ`, include them in `market_benchmark_summary` for both `compact` and `full` prompt profiles (respecting `_bounded_json_value`), pass `credit_cohort` (from `sector_credit_outlook.get("cohort")`) into `format_sector_system_prompt_overlay`, and update step 6 / system instructions to integrate credit spreads & USD valuation internally while explicitly forbidding raw OAS/FRED/DXY statistics in `decision_reasoning`.

- [ ] **Step 4: Run tests**

Run: `./venv/bin/pytest tests/test_sector_frameworks.py tests/test_plain_english_reasoning.py tests/test_quant_and_ml_prompt_input.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add quant/sector_frameworks.py rag_service.py tests/test_sector_frameworks.py tests/test_plain_english_reasoning.py
git commit -m "feat(rag): inject sector credit spread and dollar valuation context into sector prompts"
```

---

### Task 5: Pipeline Integration (`main.py`), SQLite Migration (`db.py`), and Streamlit Display (`app.py`)

**Files:**
- Modify: `main.py:190-206,365-372,676-690,745-873,996-1156,1414-1465`
- Modify: `db.py:100-135,400-415,530-600`
- Modify: `app.py:1251-1260`
- Test: `tests/test_authoritative_decision_contract.py` and `test_db_recency.py`

**Interfaces:**
- Consumes: `MacroDataAgent.analyze()`, `evaluate_sector_credit_and_dollar()`, `build_structured_decision(..., raw_macro_score, macro_confidence_context)`, `SignalStrengthEngine`.
- Produces: Normalized signal dicts with `credit_cohort`, `sector_credit_regime`, `sector_oas_bps`, `sector_oas_20d_change_bps`, `dollar_index`, `dollar_valuation_regime`, `macro_confidence_delta`, persisted in `trader.db` `signals` table and rendered in `app.py`.

- [ ] **Step 1: Write failing integration tests for `main.py` normalization + `db.py` migration & persistence**

Add to `tests/test_authoritative_decision_contract.py` (or a new test in `tests/test_sector_credit.py`) and `test_db_recency.py`:
```python
def test_normalize_applies_macro_confidence_delta_for_usd_buy_and_zeroes_on_hold():
    # Case 1: USD BUY passing all gates with improving HY/Neocloud credit -> final confidence reflects +delta
    # Case 2: Non-USD ticker (e.g., ASML.DE) -> macro_confidence_delta == 0.0
    # Case 3: HOLD / gate-downgraded signal -> macro_confidence_delta == 0.0 and confidence <= 0.60

def test_db_init_migrates_existing_signals_table_and_saves_credit_and_dollar_columns(tmp_path):
    # Create legacy signals table without new columns, call init_db(), save_results() with credit/dollar fields
    # Assert new columns exist and values round-trip cleanly
```

- [ ] **Step 2: Run tests to verify failure**

Run: `./venv/bin/pytest tests/test_authoritative_decision_contract.py -v && ./venv/bin/python -m unittest test_db_recency.py`  
Expected: FAIL (missing credit/dollar fields and DB columns).

- [ ] **Step 3: Wire `main.py`, `db.py`, and `app.py`**

1. In `main.py`:
   - In `run_pipeline` (lines ~1418–1437): compute `sector_credit_eval = evaluate_sector_credit_and_dollar(symbol, sector=..., macro_data=macro_data, m_data=m_data, gloomberb_payload=gloomberb_payload, policy=active_policy)`, attach `macro_econ["sector_credit_outlook"]` and `macro_econ["dollar_valuation"]` before `rag_service.get_nemotron_payload(...)`, and attach `macro_data["sector_credit_eval"] = sector_credit_eval`.
   - In `normalize_master_trader_json`: evaluate `sector_credit_eval` (reusing `macro_data.get("sector_credit_eval")` or computing from `macro_data`/`m_data`/`gloomberb_payload` so direct calls in tests work too), pass `raw_macro_score` and `macro_confidence_context` into `build_structured_decision(...)`, and compute final `confidence` consistently from `final_decision` via `gated_confidence(..., raw_macro_score=raw_macro_score, macro_confidence_context=...)` (zeroing delta when `final_decision == "HOLD"` and preserving `analyst_rr < 1.0` `-0.10` / `catalyst_path` adjustments). Append `key_risks` note when `sector_credit_regime == "DETERIORATING"` or USD headwind is high. Return `credit_cohort`, `sector_credit_regime`, `sector_oas_bps`, `sector_oas_20d_change_bps`, `dollar_index`, `dollar_valuation_regime`, `macro_confidence_delta` in the output dict.
2. In `db.py`: add the 7 nullable columns (`credit_cohort TEXT`, `sector_credit_regime TEXT`, `sector_oas_bps REAL`, `sector_oas_20d_change_bps REAL`, `dollar_index REAL`, `dollar_valuation_regime TEXT`, `macro_confidence_delta REAL`) to `init_db` `new_columns` and `save_results` `INSERT`.
3. In `app.py`: under `"🌐 Macro Economy (FRED) & CFTC COT"`, display a compact `st.caption` / metric line showing Sector Credit (`credit_cohort`, `sector_credit_regime`, `sector_oas_bps`, `sector_oas_20d_change_bps`) and Dollar Valuation (`dollar_index`, `dollar_valuation_regime`, `macro_confidence_delta`) when present.

- [ ] **Step 4: Run full verification suite (`tests/` and root `test_*.py`)**

Run:
```bash
./venv/bin/pytest tests/ -v
./venv/bin/python -m unittest discover -s . -p "test_*.py"
```
Expected: All unit, invariant, DB, and dashboard tests PASS.

- [ ] **Step 5: Commit**

```bash
git add main.py db.py app.py tests/test_authoritative_decision_contract.py test_db_recency.py
git commit -m "feat(pipeline): wire sector credit spreads and dollar valuation into main, SQLite, and UI"
```

---

## Self-Review Checklist

1. **Spec coverage:** Every section of [2026-12-18-sector-credit-spreads-and-dollar-valuation-design.md](file:///home/bhavin-thakkar/gitClient/ai_trader_gemini/docs/superpowers/specs/2026-12-18-sector-credit-spreads-and-dollar-valuation-design.md) (5.1 ingestion -> Task 1; 5.2 cohort/credit/USD/non-USD/stress cap -> Task 2; 5.3 Gate 5 pre-macro hurdle & signal strength -> Task 3; 5.4 RAG/sector frameworks -> Task 4; 5.3/5.4 `main.py`/`db.py`/`app.py` -> Task 5) is mapped to an executable task.
2. **No contradictions:** `raw_macro_score` is unaligned in Task 2, sign-aligned by `decision` in Task 3 (`SignalStrengthEngine`), thresholded pre-macro in `GatedConfidenceGate.evaluate()`, and reconciled with `final_decision` in Task 5 (`main.py`).
3. **All 5 Review Focus items have explicit test steps** in Tasks 1, 2, 3, and 5.
