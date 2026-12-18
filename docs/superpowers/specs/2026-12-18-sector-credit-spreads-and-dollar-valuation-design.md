# Sector-Specific Credit Spreads & Dollar Valuation Design

**Date:** 2026-12-18  
**Status:** Draft (Pending Review)  
**Scope:** Macro data ingestion, sector/thematic credit & USD regime modeling, bounded confidence adjustment, RAG/LLM context, persistence, and dashboard visibility.

---

## 1. Intent & Why

Capital-intensive and debt-funded equity themes—such as the **Neocloud / AI Data-Center buildout** cohort (`CRWV`, `NBIS`, `IREN`, `APLD`, `ORCL`, etc.), Real Estate, Energy, and Utilities—depend heavily on corporate credit availability and refinancing costs. When sector-relevant credit spreads tighten (improve), project and balance-sheet financing conditions ease, raising conviction in the sector's fundamental thesis. Conversely, widening spreads signal credit stress and warrant lower conviction.

Similarly, **US Dollar (USD) valuation** (level vs. 1-year history and recent momentum) acts as a cross-sector macro transmission channel: an overvalued or surging dollar compresses foreign-currency revenues and commodity realizations (Materials, Energy, global Tech), whereas an easing/undervalued dollar provides an earnings translation and liquidity tailwind.

Currently, [macro_agent.py](file:///home/bhavin-thakkar/gitClient/ai_trader_gemini/macro_agent.py) and [gloomberb_service.py](file:///home/bhavin-thakkar/gitClient/ai_trader_gemini/gloomberb_service.py) only ingest sovereign Treasury yields (`DGS10`, `DGS2`, `T10Y2Y`, `DFII10`), Fed Funds (`FEDFUNDS`), Unemployment (`UNRATE`), Fear & Greed, and CFTC COT positioning—and pass them to the LLM as descriptive context. Neither corporate credit spreads nor USD valuation is tracked or reflected in confidence scoring.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Ingest Free Credit Spread & USD Valuation Feeds:** Extend `MacroDataAgent` to fetch FRED ICE BofA corporate OAS tiers (`BAMLH0A0HYM2` HY, `BAMLH0A1HYBB` BB, `BAMLC0A4CBBB` BBB, `BAMLC0A0CM` IG) and Broad USD (`DTWEXBGS`), enriched with `DX-Y.NYB` (DXY) and `HYG`/`LQD` ETF relative pricing via `yfinance`.
2. **Sector & Thematic Credit Mapping:** Map all 11 GICS sectors **plus configurable thematic credit cohorts** (starting with `Neocloud / AI Data Center`) to their representative debt tier, USD sensitivity profile, and a credit proxy combining `HYG`/`LQD`/`IEF` ETF relative trend with the subject issuer's and already-fetched peer balance-sheet metrics (`net_debt_to_ebitda`, `interest_coverage`). Non-USD equities (`currency != "USD"`, e.g. EU `EUR` or Korean `KRW` listings) bypass the deterministic confidence adjustment (`macro_confidence_delta = 0.0`).
3. **Bounded Deterministic Confidence Adjustment (No Gate Flips):** Compute a deterministic `macro_confidence_delta` (bounded by policy config, default `±0.08`) that adjusts the final reported `confidence` (`signal_strength`) when sector credit conditions and USD valuation align with or oppose the trade direction, while **Gate 5 (`GatedConfidenceGate`) continues evaluating its `0.65` hurdle strictly against pre-macro confidence** so trade decisions never flip.
4. **LLM & UI Integration:** Inject structured `sector_credit_outlook` and `dollar_valuation` into `rag_service.py` and `quant/sector_frameworks.py`, store key snapshots in SQLite (`db.py`), and display them in Streamlit (`app.py`).

### Non-Goals
* Integrating paid proprietary GICS sector OAS feeds (Bloomberg, ICE, FactSet, FINRA TRACE).
* Modifying the 5 deterministic equity pillars (`quant/composite_score.py`), `FROZEN_16_FACTORS`, or LambdaMART ranking weights.
* Adding a new hard trade-veto gate (`CreditMacroGate`) in `CompliancePolicyEngine`, or re-calibrating `BUY >= 60.0` score floors.
* Modifying the unwired prototype `quant/forward_prediction_engine.py`.

### Anti-Goals
* **No missing-data inflation:** Missing FRED, `yfinance`, or basket credit inputs must yield `0.0` confidence adjustment—never a synthetic positive boost.
* **No gate overrides or trade flips:** Tightening or widening sector credit spreads must never override `BuyFloorGate`, `RewardToRiskGate`, `VolatilityEventLiquidityGate`, `VALUE_TRAP`, or flip a Gate 5 (`GatedConfidenceGate`) pass/fail outcome (`GatedConfidenceGate` thresholds on pre-macro confidence), nor bypass the `HOLD` confidence cap (`<= 0.60`).
* **No non-USD misapplication:** Non-USD equities (`currency != "USD"`, e.g. `--market EU` EUR/GBP stocks or `000660.KS`) must not receive US credit-spread or USD-headwind confidence deltas (`delta = 0.0`, `EXEMPT_NON_USD`).
* **No raw macro-number leaks in user prose:** Preserve the existing `decision_reasoning` constraint in `rag_service.py` and `main.py` (keep raw FRED yield/rate/OAS series figures internal to reasoning and structured fields; express business takeaways plainly).

---

## 3. Constraints

* **Free Data Availability:** Public feeds (FRED, `gloomberb fred`, `yfinance`) do not publish 11 GICS sector OAS indices or a "Neocloud OAS" index. Sector specificity must come from mapping sectors/themes to rating-tier OAS benchmarks combined with live basket/issuer credit proxies.
* **Module Ownership & Single Policy Source:** Canonical quantitative and policy logic lives in `quant/` (re-exported by top-level wrappers), and all thresholds/bounds live in `config/trading_policy.yaml` loaded via `quant/policy_config.py`.
* **Schema & Reader Compatibility:** Changes to `trader.db` in `db.py` (`init_db`) must use additive `ALTER TABLE` column migrations so existing readers (`api.py`, `app.py`, `systemd/` timers) continue working without downtime.
* **Minimalism (`ponytail`):** Reuse `MacroDataAgent`'s existing 3-tier FRED fetcher, `ThreadPoolExecutor`, and 1-hour cache; avoid adding new third-party dependencies.

---

## 4. Approaches Considered

| Approach | Description | Trade-Offs |
|---|---|---|
| **Approach A: Macro Context + LLM Conviction Only** | Fetch FRED spreads + USD valuation, compute sector/theme summary, inject into `rag_service.py` / `sector_frameworks.py` / `db.py` / `app.py`. | Zero impact on deterministic math, **but** only alters LLM narrative and `model_confidence`; authoritative `confidence` (`signal_strength`) in `main.py` never changes. |
| **Approach B: Macro Context + Bounded Deterministic Sector-Confidence Adjustment (Selected)** | Everything in Approach A, **plus** a policy-bounded deterministic confidence delta (`±0.08` default) in `SignalStrengthEngine` / `GatedConfidenceGate` driven by sector/theme credit spread trend + sector-aware USD valuation. | Directly satisfies *"improving sector credit spreads raises overall confidence in that sector"* in both deterministic `confidence` and LLM output, while leaving the 5 equity pillars, `FROZEN_16_FACTORS`, and compliance vetoes untouched. |
| **Approach C: Full 5-Pillar & Hard Compliance Gate Integration** | Fold credit spreads and USD into `composite_score.py` pillar weights and add a hard veto gate in `compliance_gates.py`. | Can flip `BUY`/`HOLD`/`SELL` directly, **but** breaks calibrated `BUY >= 60` thresholds and backtest comparability without historical point-in-time sector-basket OAS data. |

**Decision:** **Approach B** is selected because it connects sector credit spreads and dollar valuation directly to conviction (`confidence`) without invalidating the calibrated equity composite or compliance gates.

---

## 5. Architecture & Detailed Design

### 5.1 Macro Data Ingestion (`macro_agent.py`)
Extend `MacroDataAgent`:
1. **Additional FRED Series** (fetched in parallel via existing `fetch_single_fred_series`, extended to also compute **20-day delta** and **252-observation 1Y percentile & z-score** when ≥60 observations are available):
   * `BAMLH0A0HYM2`: US High Yield Master II OAS (percentage points, converted to bps `× 100` for display/deltas)
   * `BAMLH0A1HYBB`: BB US High Yield OAS
   * `BAMLC0A4CBBB`: BBB US Corporate OAS
   * `BAMLC0A0CM`: US Corporate Master (IG) OAS
   * `DTWEXBGS`: Nominal Broad U.S. Dollar Index
   * *Note:* Keep `fetch_single_fred_series` backward compatible; use public FRED CSV / FRED API / Gloomberb CLI with 252-day history window where available (note: `gloomberb fred` / FRED API `limit` should be increased from `10` to `260` so 20d deltas and 1Y percentiles work cleanly across tiers).
2. **Market ETF / Index Enrichment (`yfinance`, best-effort inside 1h cache):**
   * `DX-Y.NYB` (DXY Spot): latest level, 5d % change, 20d % change, 1Y (252d) percentile & z-score.
   * `HYG`, `LQD`, and `IEF`: 20d relative returns (`HYG - LQD` for HY/BB/Neocloud appetite, `LQD - IEF` for IG/BBB appetite) as a real-time high-frequency credit appetite confirmation signal without firing per-ticker multi-stock network calls.
3. **Dollar Valuation Classification (`dollar_valuation` dict):**
   * Primary series: `DX-Y.NYB` if available, else `DTWEXBGS` (or both stored).
   * Valuation regime from 1Y percentile & z-score:
     * `RICH` (`percentile >= 75` or `z >= +1.0`)
     * `FAIR` (`25 < percentile < 75`)
     * `CHEAP` (`percentile <= 25` or `z <= -1.0`)
   * Trend regime from 20d change: `STRENGTHENING` (`>= +1.5%`), `STABLE`, `WEAKENING` (`<= -1.5%`).

### 5.2 Sector & Thematic Credit Proxy (`quant/sector_credit.py`)
Create a clean, deterministic module `quant/sector_credit.py` (exported in `quant/__init__.py`) driven by policy config:

1. **Non-USD Bypass & Cohort Resolution (`resolve_credit_cohort(symbol, sector, currency, policy)`):**
   * **Currency Guard (User Decision):** If `currency` (resolved from `m_data` / `ticker_resolver.get_currency_for_symbol`) is not `"USD"`, return `exempt_non_usd = True`, `macro_confidence_delta = 0.0`, and `status = "EXEMPT_NON_USD"` (macro data remains available for informational display only).
   * Checks configured **thematic cohorts** first (case-insensitive ticker match). Initial default cohort in `config/trading_policy.yaml`:
     * `Neocloud / AI Data Center`: tickers `["CRWV", "NBIS", "IREN", "APLD", "ORCL", "CIFR", "WULF", "HUT"]`, debt tier `"HY"` (`BAMLH0A0HYM2` blended with `BAMLH0A1HYBB`), USD sensitivity `"MODERATE_HEADWIND"` (global GPU/power capex + high-beta growth).
   * Falls back to canonical GICS sector mapping (`normalize_sector_name(sector)`):
     * **HY / Speculative Growth & Cyclical Tiers:** `Energy` (`HY`), `Consumer Discretionary` (`BB`), `Communication Services` (`BBB`), `Information Technology` (`IG` for mega-cap / `BB` if ticker leverage is elevated)
     * **BBB / Rate- & Refinancing-Sensitive:** `Real Estate` (`BBB`), `Utilities` (`BBB`), `Industrials` (`BBB`), `Materials` (`BBB`)
     * **IG / Defensive & Financial:** `Financials` (`IG`), `Health Care` (`IG`), `Consumer Staples` (`IG`)
   * **USD Sensitivity Mapping by Sector/Theme:**
     * `HIGH_HEADWIND` (strong/rising USD hurts): `Materials`, `Energy`, `Information Technology`
     * `MODERATE_HEADWIND`: `Communication Services`, `Industrials`, `Consumer Discretionary`, `Neocloud`
     * `NEUTRAL`: `Health Care`, `Consumer Staples`, `Financials`
     * `DOMESTIC_DEFENSIVE` (strong USD neutral/mildly supportive relative to global cyclicals): `Utilities`, `Real Estate`

2. **Sector Credit Spread Signal (`sector_credit_score` in `[-1.0, +1.0]`):**
   Combines two deterministic signals (weighted only across available inputs; if all are missing, returns `0.0` and `status = "UNAVAILABLE"`):
   * **Mapped Tier OAS Trend (`65%` weight):** 20-day change (in bps) of the sector/theme's mapped FRED OAS series, plus 5d velocity confirmation.
     * Tightening (`<= -25 bps` over 20d -> `+1.0`; scaled linearly between `-25` and `+25 bps`, widening `>= +25 bps` -> `-1.0`).
   * **Real-Time Credit Appetite & Issuer Stress Guard (`35%` weight, Builder Call — zero extra runtime ticker calls):**
     * Uses `HYG` vs `LQD` 20d excess return (for `HY`/`BB`/`Neocloud` tiers) or `LQD` vs `IEF` 20d excess return (for `IG`/`BBB` tiers), scaled linearly on `±2.5%`, **without** making extra runtime API calls to external peer tickers.
     * **Acute Issuer Balance-Sheet Stress Cap:** Using `net_debt_to_ebitda` and `interest_coverage` already present in `gloomberb_payload` / `m_data` (and `direct_peer_benchmarks` when present), if a non-Financial subject issuer shows acute solvency stress (`net_debt_to_ebitda > 4.5` or `interest_coverage < 1.5`), any positive `sector_credit_score` is capped at `0.0` so macro spread tightening cannot boost a distressed issuer.
   * **Regime Label:** `IMPROVING` (`>= +0.25`), `STABLE` (`-0.25 < s < +0.25`), `DETERIORATING` (`<= -0.25`), `EXEMPT_NON_USD`, or `UNAVAILABLE`.

3. **Dollar Valuation Signal (`dollar_score` in `[-1.0, +1.0]`):**
   * Computed from USD 1Y percentile (`(50 - pct) / 50`) and 20d % change (inverted when USD is strengthening), then multiplied by the sector's USD sensitivity weight (`1.0` for `HIGH_HEADWIND`, `0.6` for `MODERATE_HEADWIND`, `0.0` for `NEUTRAL`, `-0.25` for `DOMESTIC_DEFENSIVE`).
   * Missing USD data or `EXEMPT_NON_USD` -> `0.0`.

4. **Unaligned Macro Score & Bounded Confidence Delta (Builder Call):**
   * Policy config block `sector_macro_confidence` in `config/trading_policy.yaml`:
     * `enabled: true`
     * `credit_weight: 0.70`
     * `dollar_weight: 0.30`
     * `max_confidence_boost: 0.08`
     * `max_confidence_haircut: 0.08`
   * `sector_credit.py` outputs an **unaligned** `raw_macro_score = credit_weight * sector_credit_score + dollar_weight * dollar_score` (in `[-1.0, +1.0]`, or `0.0` if exempt/unavailable), along with `max_confidence_boost` and `max_confidence_haircut`.
   * Direction alignment happens inside `SignalStrengthEngine.calculate(...)` using the `decision` parameter currently being evaluated:
     * `BUY` / `DEEP BUY`: `aligned = raw_macro_score` (improving sector credit / favorable USD boosts confidence; deteriorating credit / USD headwind reduces confidence).
     * `SELL` / `BOOK PROFIT`: `aligned = -raw_macro_score` (deteriorating sector credit supports bearish conviction; improving sector credit trims short/exit conviction).
     * `HOLD`: `delta = 0.0` (and `HOLD` ceiling `<= 0.60` remains enforced).
   * Clamped to `[-max_confidence_haircut, +max_confidence_boost]` (`[-0.08, +0.08]`).

### 5.3 Confidence Engine & Gate Alignment (`quant/signal_strength.py`, `quant/compliance_gates.py`, `main.py`)
* **Gate 5 Pre-Macro Hurdle Invariant (User Decision):** `SignalStrengthEngine.calculate(...)` and `calculate_signal_strength(...)` accept optional `raw_macro_score: float = 0.0`, `max_macro_boost: float = 0.08`, `max_macro_haircut: float = 0.08`, and `macro_confidence_context: Optional[Dict[str, Any]] = None` (all defaulting to `0.0` / `None` for full backward compatibility).
  * `raw_signal_strength` remains the **pre-macro** signal strength (before applying `macro_confidence_delta`).
  * `macro_confidence_delta` is computed from `raw_macro_score` + `decision`, applied after `raw_signal_strength` (and dip-buy boost), clamped to `[0.0, 1.0]`, and capped at `hold_ceiling` (`0.60`) for `HOLD`.
  * `GatedConfidenceGate.evaluate(...)` checks `min_thresh` (`0.65` / `0.60` / `0.55`) strictly against **pre-macro** `raw_signal_strength` (so no borderline trade flips across Gate 5), while `SignalStrengthResult.signal_strength` (and `StructuredDecision.metrics["confidence_details"]["final_confidence"]`) carries the **post-macro** final `confidence`.
  * Both `SignalStrengthResult.metrics` and `StructuredDecision` record `pre_macro_signal_strength`, `macro_confidence_delta`, `sector_credit_cohort`, `sector_credit_regime`, and `dollar_valuation_regime`.
* **`main.py` Reconciliation (Builder Call):** `main.py` calls `evaluate_sector_credit_and_dollar(...)` once per symbol after `macro_data` and `gloomberb_payload` are collected, passes `raw_macro_score` (and policy bounds) into `build_structured_decision` / `GatedConfidenceGate`, and sets final `confidence` from the post-gate `final_decision` (applying existing `analyst_rr < 1.0` `-0.10` / `catalyst_confidence_boost` adjustments cleanly, and ensuring `delta == 0.0` whenever `final_decision == "HOLD"`). Appends a concise risk note to `key_risks` if `sector_credit_regime == "DETERIORATING"` or USD headwind is `HIGH`.

### 5.4 RAG, Sector Frameworks, Database & UI
* **`quant/sector_frameworks.py`:** Add sector-level credit spread & USD transmission notes (including a thematic `Neocloud / AI Data Center` overlay note when cohort matches) so the LLM explains *why* tightening/widening credit spreads and dollar valuation affect the setup.
* **`rag_service.py`:** Include `sector_credit_outlook` and `dollar_valuation` inside `interest_rate_outlook` / `market_benchmark_summary` (both full and compact profiles, respecting `_bounded_json_value` limits) and update system instruction step 6 so the LLM incorporates credit spread conditions and USD valuation internally without dumping raw FRED series strings into `decision_reasoning`.
* **`db.py`:** Add nullable columns to `signals` via `init_db` migration and `save_results`: `credit_cohort TEXT`, `sector_credit_regime TEXT`, `sector_oas_bps REAL`, `sector_oas_20d_change_bps REAL`, `dollar_index REAL`, `dollar_valuation_regime TEXT`, `macro_confidence_delta REAL`.
* **`app.py`:** Display Sector Credit Spread (cohort, tier OAS bps & 20d change, regime badge) and Dollar Valuation (DXY/Broad USD level, 1Y percentile, regime) in the Macro Economy panel on Stock Deep-Dive.

### 5.5 What Is Left to the Builder
* Exact selection of `yfinance` fallback handling if `DX-Y.NYB` or `HYG`/`LQD` temporarily times out (must degrade gracefully to FRED-only or `0.0` delta without blocking analysis).
* Exact wording of `app.py` Streamlit metric labels and `key_risks` strings.
* Unit and integration tests covering:
  * `MacroDataAgent` parsing of OAS tiers, 20d deltas, and USD 1Y percentiles (mocked network).
  * `quant/sector_credit.py` cohort resolution (including `Neocloud` tickers and GICS sectors), missing-data zero-delta invariant, and `BUY` vs `SELL` vs `HOLD` sign alignment.
  * `SignalStrengthEngine` + `GatedConfidenceGate` + `build_structured_decision` consistency and preservation of `HOLD <= 0.60` and hard gate vetoes.
  * `db.py` migration on an existing SQLite schema.
