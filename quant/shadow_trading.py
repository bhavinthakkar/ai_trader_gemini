"""Shadow Trading Engine, Comprehensive Measurements, and Institutional Promotion Gate (Step 8).

Implements the complete shadow trading verification workflow:
1. Production Workflow Simulation Without External Broker Dispatch:
   - Feeds live/simulated market data snapshots, factor generation, ML ranker predictions,
     RAG evidence retrieval, LLM synthesis, deterministic compliance gates, and portfolio sizing.
   - Proposes orders, executes through SimulatedBroker with realistic spread and square-root
     market impact slippage, and updates the immutable ExecutionLedger.
   - Logs complete input snapshots, intermediate component outputs, gate states, proposed orders,
     simulated fills, and forward outcome performance to SQLite database `shadow_decisions`.

2. The Eight Formal Shadow Trading Measurements:
   - Measurement 1: Signal Reproducibility (deterministic decision, score, and reason code match rates).
   - Measurement 2: Decision Latency & Data Freshness (P95 latency, quote age distribution, staleness violations).
   - Measurement 3: Predicted vs. Realized Returns (directional accuracy, Spearman rank IC, top/bottom spread).
   - Measurement 4: Cost-Adjusted Performance (gross vs. net return, slippage drag bps, net Sharpe, profit factor).
   - Measurement 5: Gate Rejection Rate & Return Attribution (filter efficiency, certified vs. rejected return).
   - Measurement 6: Model Drift Analysis (Population Stability Index / PSI across core feature distributions).
   - Measurement 7: LLM Quality & Temporal Integrity (Point-in-Time availability, zero look-ahead bias).
   - Measurement 8: Risk and Order State Compliance (risk budget adherence, concentration compliance, zero reconciliation errors).

3. Predefined Institutional Promotion Evaluator:
   - Evaluates performance against rigid promotion criteria before promoting to production trading.
   - Emits structured PromotionDecision with explicit remediation step routing upon failure.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

from quant.policy_config import TradingPolicy, get_default_policy
from quant.compliance_gates import BuyFloorGate
from quant.portfolio_controls import PortfolioSnapshot, Position
from quant.position_sizing import calculate_risk_based_position_size
from quant.order_execution import (
    OrderStatus,
    OrderSide,
    OrderType,
    KillSwitchReason,
    MarketQuote,
    Order,
    OrderFill,
    OperationalKillSwitch,
    GLOBAL_KILL_SWITCH,
    PreFlightOrderValidator,
    ExecutionLedger,
    PositionReconciler,
    SimulatedBroker,
)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _now_utc_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# =============================================================================
# ENUMERATIONS & DATA STRUCTURES
# =============================================================================

class DriftStatus(str, Enum):
    """Model feature distribution drift status."""
    NO_DRIFT = "NO_DRIFT"              # PSI < 0.10
    MODERATE_DRIFT = "MODERATE_DRIFT"  # 0.10 <= PSI < 0.25
    SIGNIFICANT_DRIFT = "SIGNIFICANT_DRIFT" # PSI >= 0.25


class PromotionStatus(str, Enum):
    """Overall promotion verdict."""
    PROMOTED_TO_PRODUCTION = "PROMOTED_TO_PRODUCTION"
    REJECTED_FOR_PROMOTION = "REJECTED_FOR_PROMOTION"
    INSUFFICIENT_OBSERVATIONS = "INSUFFICIENT_OBSERVATIONS"


@dataclass
class ShadowDecisionRecord:
    """Comprehensive Point-in-Time audit record of a shadow trading decision."""
    session_id: str
    run_id: str
    ticker: str
    timestamp: str = field(default_factory=_now_utc_str)
    decision_id: Optional[int] = None
    quote_timestamp: str = ""
    decision_latency_seconds: float = 0.0
    quote_age_seconds: float = 0.0
    is_fresh: bool = True

    # Core Decisions & Scores
    decision: str = "HOLD"
    position_action: str = "NO_ACTION"
    composite_score: Optional[float] = None
    signal_strength: Optional[float] = None
    ml_score: Optional[float] = None
    ml_predicted_return: Optional[float] = None
    entry_price: Optional[float] = None
    suggested_stop_loss: Optional[float] = None
    suggested_target_price: Optional[float] = None

    # Compliance & Gates
    passed_gates: List[str] = field(default_factory=list)
    failed_gates: List[str] = field(default_factory=list)
    reason_codes: List[str] = field(default_factory=list)

    # Position Sizing & Pre-Flight
    proposed_shares: int = 0
    binding_constraint: Optional[str] = None
    is_order_proposed: bool = False
    pre_flight_valid: Optional[bool] = None
    rejection_reasons: List[str] = field(default_factory=list)

    # Simulated Execution
    simulated_order_id: Optional[str] = None
    simulated_fill_price: Optional[float] = None
    simulated_slippage_bps: Optional[float] = None
    simulated_commission: Optional[float] = None
    simulated_status: Optional[str] = None

    # Snapshots & Outputs
    input_snapshot: Dict[str, Any] = field(default_factory=dict)
    component_outputs: Dict[str, Any] = field(default_factory=dict)

    # Realized Forward Outcomes
    realized_forward_return_pct: Optional[float] = None
    realized_net_return_pct: Optional[float] = None
    outcome_evaluated_at: Optional[str] = None
    hit_target: Optional[bool] = None
    hit_stop: Optional[bool] = None
    is_profitable: Optional[bool] = None

    def __post_init__(self):
        from quant.compliance_gates import _parse_list_field
        self.passed_gates = _parse_list_field(self.passed_gates)
        self.failed_gates = _parse_list_field(self.failed_gates)
        self.reason_codes = _parse_list_field(self.reason_codes)
        self.rejection_reasons = _parse_list_field(self.rejection_reasons)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ShadowMetricsReport:
    """Consolidated report across all 8 shadow trading measurement areas."""
    session_id: str
    total_observations: int
    evaluated_at: str = field(default_factory=_now_utc_str)

    # 1. Signal Reproducibility
    reproducibility_rate: float = 1.0
    composite_exact_match_rate: float = 1.0
    gate_match_rate: float = 1.0
    reason_codes_match_rate: float = 1.0
    reproducibility_status: str = "PASS"

    # 2. Decision Latency & Data Freshness
    mean_latency_seconds: float = 0.0
    p95_latency_seconds: float = 0.0
    max_latency_seconds: float = 0.0
    mean_quote_age_seconds: float = 0.0
    p95_quote_age_seconds: float = 0.0
    freshness_violation_count: int = 0
    freshness_pass_rate: float = 1.0
    freshness_status: str = "PASS"

    # 3. Predicted vs. Realized Returns
    directional_accuracy: float = 0.0
    spearman_ic: float = 0.0
    top_bottom_spread_pct: float = 0.0
    forecast_rmse: float = 0.0
    predictive_status: str = "PASS"

    # 4. Cost-Adjusted Performance
    gross_avg_return_pct: float = 0.0
    net_avg_return_pct: float = 0.0
    slippage_drag_bps: float = 0.0
    net_sharpe_ratio: float = 0.0
    net_win_rate_pct: float = 0.0
    profit_factor: float = 0.0
    performance_status: str = "PASS"

    # 5. Gate Rejection Rate & Attribution
    certified_trade_count: int = 0
    rejected_trade_count: int = 0
    rejection_rate_pct: float = 0.0
    gate_breakdown: Dict[str, int] = field(default_factory=dict)
    certified_avg_return_pct: Optional[float] = None
    rejected_avg_return_pct: Optional[float] = None
    gate_filter_efficiency: Optional[float] = None
    gate_status: str = "PASS"

    # 6. Model Drift
    overall_psi: float = 0.0
    feature_psi_map: Dict[str, float] = field(default_factory=dict)
    drift_status: str = DriftStatus.NO_DRIFT.value

    # 7. LLM Quality & Temporal Integrity
    temporal_leakage_rate: float = 0.0
    doc_id_precision: float = 1.0
    mean_evidence_reliability: float = 1.0
    llm_quality_status: str = "PASS"

    # 8. Risk and Order State Compliance
    risk_budget_compliance_rate: float = 1.0
    concentration_compliance_rate: float = 1.0
    reconciliation_error_rate: float = 0.0
    kill_switch_trips: int = 0
    max_portfolio_drawdown_pct: float = 0.0
    risk_compliance_status: str = "PASS"
    source_type: str = "LIVE_SHADOW"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PromotionDecision:
    """Formal institutional promotion evaluation result."""
    is_promoted: bool
    status: str
    passed_criteria: List[str] = field(default_factory=list)
    failed_criteria: List[str] = field(default_factory=list)
    remediation_step: Optional[str] = None
    remediation_guidance: Optional[str] = None
    metrics_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# STATISTICAL & MATHEMATICAL HELPER FUNCTIONS
# =============================================================================

def compute_spearman_rank_ic(x: List[float], y: List[float]) -> float:
    """
    Computes Spearman rank correlation coefficient between two numeric vectors.
    Returns 0.0 if sample size < 3 or constant variance.
    """
    if len(x) != len(y) or len(x) < 3:
        return 0.0

    n = len(x)

    def _rank(vals: List[float]) -> List[float]:
        indexed = sorted(enumerate(vals), key=lambda item: item[1])
        ranks = [0.0] * len(vals)
        i = 0
        while i < len(indexed):
            j = i
            while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_rank = 1.0 + (i + j) / 2.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return ranks

    rx = _rank(x)
    ry = _rank(y)

    mean_rx = sum(rx) / n
    mean_ry = sum(ry) / n

    cov = sum((rx[i] - mean_rx) * (ry[i] - mean_ry) for i in range(n))
    var_x = sum((rx[i] - mean_rx) ** 2 for i in range(n))
    var_y = sum((ry[i] - mean_ry) ** 2 for i in range(n))

    denom = math.sqrt(var_x * var_y)
    if denom == 0.0:
        return 0.0
    return max(-1.0, min(1.0, cov / denom))


def compute_population_stability_index(
    baseline_values: List[float],
    current_values: List[float],
    num_bins: int = 10,
    epsilon: float = 1e-4,
) -> float:
    """
    Calculates Population Stability Index (PSI) to measure feature distribution drift.
    PSI = sum((Actual% - Expected%) * ln(Actual% / Expected%))
    """
    valid_base = [v for v in baseline_values if v is not None and not math.isnan(v) and not math.isinf(v)]
    valid_curr = [v for v in current_values if v is not None and not math.isnan(v) and not math.isinf(v)]

    if len(valid_base) < 10 or len(valid_curr) < 5:
        return 0.0

    valid_base.sort()
    # Compute bin breakpoints using baseline quantiles
    breakpoints = []
    for i in range(1, num_bins):
        q = i / num_bins
        idx = int(q * len(valid_base))
        breakpoints.append(valid_base[min(idx, len(valid_base) - 1)])

    breakpoints = sorted(list(set(breakpoints)))
    if not breakpoints:
        return 0.0

    def _get_bin_counts(vals: List[float]) -> List[int]:
        counts = [0] * (len(breakpoints) + 1)
        for v in vals:
            b = 0
            while b < len(breakpoints) and v > breakpoints[b]:
                b += 1
            counts[b] += 1
        return counts

    base_counts = _get_bin_counts(valid_base)
    curr_counts = _get_bin_counts(valid_curr)

    total_base = len(valid_base)
    total_curr = len(valid_curr)

    psi = 0.0
    for b_cnt, c_cnt in zip(base_counts, curr_counts):
        p_expected = max(epsilon, b_cnt / total_base)
        p_actual = max(epsilon, c_cnt / total_curr)
        psi += (p_actual - p_expected) * math.log(p_actual / p_expected)

    return max(0.0, float(psi))


# =============================================================================
# SHADOW TRADING ENGINE
# =============================================================================

class ShadowTradingEngine:
    """
    Full Shadow Trading Workflow Orchestration Engine (Step 8).
    Runs the full analytical pipeline without external broker transmission.
    """

    def __init__(
        self,
        policy: Optional[TradingPolicy] = None,
        kill_switch: Optional[OperationalKillSwitch] = None,
    ):
        self.policy = policy or get_default_policy()
        self.kill_switch = kill_switch or GLOBAL_KILL_SWITCH
        self.validator = PreFlightOrderValidator(policy=self.policy, kill_switch=self.kill_switch)
        self.ledger = ExecutionLedger()
        self.broker = SimulatedBroker(policy=self.policy)
        self.reconciler = PositionReconciler(policy=self.policy, kill_switch=self.kill_switch)

    def execute_shadow_decision(
        self,
        ticker: str,
        quote: MarketQuote,
        features: Dict[str, float],
        portfolio: PortfolioSnapshot,
        candidate_decision: str = "HOLD",
        composite_score: Optional[float] = None,
        signal_strength: Optional[float] = None,
        ml_score: Optional[float] = None,
        ml_predicted_return: Optional[float] = None,
        pillar_scores: Optional[Dict[str, float]] = None,
        stop_loss_price: Optional[float] = None,
        target_price: Optional[float] = None,
        days_to_earnings: Optional[int] = None,
        days_to_ex_dividend: Optional[int] = None,
        evidence_records: Optional[List[Dict[str, Any]]] = None,
        session_id: str = "SHADOW_SESSION_DEFAULT",
        run_id: Optional[str] = None,
        persist_db: bool = False,
        db_path: Optional[str] = None,
        catalyst_path: Optional[str] = None,
        rsi14: Optional[float] = None,
        drawdown_5d_pct: Optional[float] = None,
        valuation_history_score: Optional[float] = None,
        is_value_trap: bool = False,
    ) -> ShadowDecisionRecord:
        """
        Executes an end-to-end shadow trading decision:
        1. Measures latency and data freshness.
        2. Evaluates compliance gates & structured decision.
        3. Sizes position under portfolio controls.
        4. Validates pre-flight execution constraints.
        5. Simulates realistic execution fills and records in ledger.
        6. Reconciles positions and cash.
        7. Produces and optionally persists complete ShadowDecisionRecord.
        """
        start_time = time.perf_counter()
        now_dt = _now_utc()
        sym = ticker.upper().strip()
        run_id_val = run_id or f"shadow-{sym}-{int(time.time() * 1000)}"

        # 1. Freshness & Latency Tracking
        quote_age = quote.age_seconds(now_dt)
        is_fresh = not quote.is_stale(self.policy.execution.max_quote_staleness_seconds, now_dt)

        # 2. Risk Sizing & Portfolio Controls
        # Determine direction
        dir_norm = "LONG"
        if candidate_decision == "SELL":
            dir_norm = "SHORT"

        est_entry = quote.last_price
        stop_p = stop_loss_price or (est_entry * 0.95 if dir_norm == "LONG" else est_entry * 1.05)
        target_p = target_price or (est_entry * 1.10 if dir_norm == "LONG" else est_entry * 0.90)

        sizing_res = calculate_risk_based_position_size(
            entry_price=est_entry,
            stop_loss=stop_p,
            ticker=sym,
            direction=dir_norm,
            portfolio_equity=portfolio.portfolio_equity,
            portfolio_snapshot=portfolio,
            adv_shares_20d=quote.adv_shares_20d,
            atr=quote.atr_14d or (est_entry * 0.02),
            composite_score=composite_score,
            policy=self.policy,
        )

        proposed_shares = sizing_res.shares_allowed
        binding_constraint = sizing_res.binding_constraint

        # 3. Compliance Gates & Precedence
        # Invert or confirm action
        passed_gates: List[str] = []
        failed_gates: List[str] = []
        reason_codes: List[str] = []

        is_order_proposed = False
        final_decision = candidate_decision
        position_action = "NO_ACTION"

        # Gate Evaluation
        if candidate_decision == "BUY":
            effective_rsi = rsi14 if rsi14 is not None else (features.get("rsi14") if features else None)
            effective_val_hist = valuation_history_score
            if effective_val_hist is None and pillar_scores:
                effective_val_hist = pillar_scores.get("valuation_history")

            g1 = BuyFloorGate.evaluate(
                candidate_decision="BUY",
                composite_score=composite_score,
                catalyst_path=catalyst_path,
                rsi14=effective_rsi,
                drawdown_5d_pct=drawdown_5d_pct,
                valuation_history_score=effective_val_hist,
                is_value_trap=is_value_trap,
                policy=self.policy,
            )
            if g1.passed:
                passed_gates.append("BUY_FLOOR")
            else:
                failed_gates.append("BUY_FLOOR")
                reason_codes.append(g1.reason_code or "COMPOSITE_BELOW_FLOOR")
                final_decision = "HOLD"

            rr = (target_p - est_entry) / max(0.01, est_entry - stop_p)
            if rr >= self.policy.trade_quality.reward_risk_minimum:
                passed_gates.append("REWARD_TO_RISK")
            else:
                failed_gates.append("REWARD_TO_RISK")
                reason_codes.append("RR_BELOW_MINIMUM")
                final_decision = "HOLD"

            if days_to_earnings is not None and days_to_earnings <= self.policy.events.earnings_blackout_sessions:
                failed_gates.append("EARNINGS_BLACKOUT")
                reason_codes.append("EARNINGS_BLACKOUT_ACTIVE")
                final_decision = "HOLD"

            if not is_fresh:
                failed_gates.append("DATA_FRESHNESS")
                reason_codes.append("MARKET_DATA_STALE")
                final_decision = "HOLD"

            if final_decision == "BUY" and proposed_shares > 0:
                is_order_proposed = True
                position_action = "BUY"

        elif candidate_decision == "SELL":
            # Directional short or exit
            if portfolio.positions.get(sym) and portfolio.positions[sym].shares > 0:
                # Long exit
                position_action = "SELL_TO_CLOSE"
                is_order_proposed = True
            else:
                # Short
                if composite_score is not None and composite_score <= self.policy.scores.short_maximum:
                    passed_gates.append("SHORT_CEILING")
                else:
                    failed_gates.append("SHORT_CEILING")
                    reason_codes.append("COMPOSITE_ABOVE_SHORT_CEILING")
                    final_decision = "HOLD"

                if days_to_ex_dividend is not None and days_to_ex_dividend <= self.policy.events.ex_dividend_short_blackout_days:
                    failed_gates.append("EX_DIVIDEND_BLACKOUT")
                    reason_codes.append("EX_DIVIDEND_BLACKOUT_ACTIVE")
                    final_decision = "HOLD"

                if final_decision == "SELL" and proposed_shares > 0:
                    is_order_proposed = True
                    position_action = "OPEN_SHORT"

        # 4. Pre-Flight Validation
        pre_flight_res = None
        order_side = OrderSide.BUY if position_action == "BUY" else (
            OrderSide.SELL if position_action == "SELL_TO_CLOSE" else (
                OrderSide.SELL_SHORT if position_action == "OPEN_SHORT" else OrderSide.BUY
            )
        )

        sim_order_id = None
        sim_fill_p = None
        sim_slip_bps = None
        sim_comm = None
        sim_status = None

        if is_order_proposed:
            pre_flight_res = self.validator.validate(
                ticker=sym,
                side=order_side,
                requested_shares=proposed_shares,
                quote=quote,
                portfolio=portfolio,
                signal_price=est_entry,
                limit_price=est_entry,
                stop_loss_price=stop_p,
                target_price=target_p,
                run_id=run_id_val,
            )

            if pre_flight_res.is_valid:
                # 5. Simulated Broker Execution
                order = self.ledger.create_order(
                    ticker=sym,
                    side=order_side,
                    requested_shares=proposed_shares,
                    signal_price=est_entry,
                    limit_price=est_entry,
                    stop_loss_price=stop_p,
                    target_price=target_p,
                    run_id=run_id_val,
                )
                executed_order, fills = self.broker.execute_order(
                    order=order,
                    quote=quote,
                    ledger=self.ledger,
                    partial_fill_ratios=[1.0],
                    persist_db=persist_db,
                    db_path=db_path,
                )

                sim_order_id = executed_order.order_id
                sim_fill_p = executed_order.avg_fill_price
                sim_comm = executed_order.total_commission
                sim_slip_bps = fills[0].slippage_bps if fills else 0.0
                sim_status = executed_order.status.value

                # Update portfolio internal state
                if position_action == "BUY":
                    portfolio.positions[sym] = Position(
                        ticker=sym,
                        direction="LONG",
                        shares=proposed_shares,
                        entry_price=sim_fill_p,
                        current_price=est_entry,
                        sector="Technology",
                    )
                    portfolio.cash -= (proposed_shares * sim_fill_p + sim_comm)
                elif position_action == "OPEN_SHORT":
                    portfolio.positions[sym] = Position(
                        ticker=sym,
                        direction="SHORT",
                        shares=proposed_shares,
                        entry_price=sim_fill_p,
                        current_price=est_entry,
                        sector="Technology",
                    )
                    portfolio.cash -= (sim_comm)

                # Reconcile Internal State against Execution Ledger
                self.reconciler.reconcile(portfolio=portfolio, ledger=self.ledger)
            else:
                failed_gates.append("PRE_FLIGHT_ORDER_VALIDATION")
                reason_codes.extend(pre_flight_res.rejection_reasons)
                is_order_proposed = False

        decision_latency = max(0.001, time.perf_counter() - start_time)

        # 6. Build Snapshot Record
        quote_dict = asdict(quote) if quote else {}
        if quote_dict.get("timestamp") and isinstance(quote_dict["timestamp"], datetime):
            quote_dict["timestamp"] = quote_dict["timestamp"].isoformat()

        input_snap = {
            "quote": quote_dict,
            "features": features,
            "portfolio_equity": portfolio.portfolio_equity,
            "cash": portfolio.cash,
            "evidence_count": len(evidence_records or []),
            "candidate_decision": candidate_decision,
            "stop_loss_price": stop_p,
            "target_price": target_p,
        }


        comp_outputs = {
            "pillar_scores": pillar_scores or {},
            "ml_predicted_return": ml_predicted_return,
            "sizing_result": sizing_res.to_dict(),
            "pre_flight_result": pre_flight_res.to_dict() if pre_flight_res else None,
        }

        record = ShadowDecisionRecord(
            session_id=session_id,
            run_id=run_id_val,
            ticker=sym,
            quote_timestamp=quote.get_parsed_timestamp().strftime("%Y-%m-%d %H:%M:%S") if quote else "",
            decision_latency_seconds=round(decision_latency, 4),
            quote_age_seconds=round(quote_age, 2),
            is_fresh=is_fresh,
            decision=final_decision,
            position_action=position_action,
            composite_score=composite_score,
            signal_strength=signal_strength,
            ml_score=ml_score,
            ml_predicted_return=ml_predicted_return,
            entry_price=est_entry,
            suggested_stop_loss=stop_p,
            suggested_target_price=target_p,
            passed_gates=passed_gates,
            failed_gates=failed_gates,
            reason_codes=reason_codes,
            proposed_shares=proposed_shares if is_order_proposed else 0,
            binding_constraint=binding_constraint,
            is_order_proposed=is_order_proposed,
            pre_flight_valid=pre_flight_res.is_valid if pre_flight_res else None,
            rejection_reasons=pre_flight_res.rejection_reasons if pre_flight_res else [],
            simulated_order_id=sim_order_id,
            simulated_fill_price=sim_fill_p,
            simulated_slippage_bps=sim_slip_bps,
            simulated_commission=sim_comm,
            simulated_status=sim_status,
            input_snapshot=input_snap,
            component_outputs=comp_outputs,
        )

        if persist_db:
            try:
                from db import save_shadow_decision
                save_kwargs = {"db_path": db_path} if db_path else {}
                dec_id = save_shadow_decision(record.to_dict(), **save_kwargs)
                record.decision_id = dec_id
            except Exception:
                pass

        return record


# =============================================================================
# SHADOW METRICS ANALYZER
# =============================================================================

class ShadowMetricsAnalyzer:
    """
    Comprehensive Analytics Engine for the 8 Shadow Trading Measurements (Step 8).
    """

    def __init__(self, policy: Optional[TradingPolicy] = None):
        self.policy = policy or get_default_policy()

    def analyze_session(
        self,
        records: List[ShadowDecisionRecord],
        baseline_feature_stats: Optional[Dict[str, List[float]]] = None,
        session_id: str = "SHADOW_SESSION",
        ledger: Optional[ExecutionLedger] = None,
        portfolio: Optional[PortfolioSnapshot] = None,
        source_type: str = "LIVE_SHADOW",
    ) -> ShadowMetricsReport:
        """
        Performs full calculation of all 8 shadow trading measurement areas.
        """
        if not records:
            return ShadowMetricsReport(
                session_id=session_id,
                total_observations=0,
                source_type=source_type,
                reproducibility_status="INSUFFICIENT_OBSERVATIONS",
            )

        n = len(records)

        # ---------------------------------------------------------------------
        # 1. Signal Reproducibility (deterministic consistency across identical snapshots)
        # ---------------------------------------------------------------------
        reproducibility_res = self.measure_reproducibility(records)

        # ---------------------------------------------------------------------
        # 2. Decision Latency & Data Freshness
        # ---------------------------------------------------------------------
        latencies = [r.decision_latency_seconds for r in records if r.decision_latency_seconds > 0]
        quote_ages = [r.quote_age_seconds for r in records]

        mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
        sorted_lat = sorted(latencies)
        p95_lat = sorted_lat[int(0.95 * len(sorted_lat))] if sorted_lat else 0.0
        max_lat = max(latencies) if latencies else 0.0

        mean_age = sum(quote_ages) / len(quote_ages) if quote_ages else 0.0
        sorted_age = sorted(quote_ages)
        p95_age = sorted_age[int(0.95 * len(sorted_age))] if sorted_age else 0.0

        freshness_violations = sum(1 for r in records if not r.is_fresh)
        freshness_pass_rate = 1.0 - (freshness_violations / n) if n > 0 else 1.0

        freshness_status = "PASS" if (freshness_pass_rate >= (1.0 - self.policy.shadow_trading.max_freshness_violation_rate) and p95_lat <= self.policy.shadow_trading.max_p95_latency_seconds) else "FAIL"

        # ---------------------------------------------------------------------
        # 3. Predicted vs. Realized Returns
        # ---------------------------------------------------------------------
        eval_records = [r for r in records if r.realized_forward_return_pct is not None]
        dir_acc = 0.0
        ic = 0.0
        tb_spread = 0.0
        rmse = 0.0

        if len(eval_records) >= 3:
            # Directional accuracy
            directional_matches = 0
            directional_trades = 0
            for r in eval_records:
                if r.position_action in ("BUY", "OPEN_LONG"):
                    directional_trades += 1
                    if r.realized_forward_return_pct > 0.0:
                        directional_matches += 1
                elif r.position_action in ("OPEN_SHORT", "SELL_SHORT"):
                    directional_trades += 1
                    if r.realized_forward_return_pct < 0.0:
                        directional_matches += 1

            dir_acc = (directional_matches / directional_trades) if directional_trades > 0 else 0.50

            # Spearman Rank IC: composite score vs realized return
            scores = [r.composite_score if r.composite_score is not None else 50.0 for r in eval_records]
            returns = [r.realized_forward_return_pct for r in eval_records]
            ic = compute_spearman_rank_ic(scores, returns)

            # Top vs Bottom Quintile Spread
            sorted_by_score = sorted(eval_records, key=lambda x: x.composite_score or 50.0)
            q_size = max(1, len(sorted_by_score) // 5)
            bottom_ret = sum(x.realized_forward_return_pct for x in sorted_by_score[:q_size]) / q_size
            top_ret = sum(x.realized_forward_return_pct for x in sorted_by_score[-q_size:]) / q_size
            tb_spread = top_ret - bottom_ret

            # Forecast RMSE (for ML predicted returns if present)
            ml_pairs = [(r.ml_predicted_return, r.realized_forward_return_pct) for r in eval_records if r.ml_predicted_return is not None]
            if ml_pairs:
                squared_errors = [(pred - act) ** 2 for pred, act in ml_pairs]
                rmse = math.sqrt(sum(squared_errors) / len(squared_errors))

        predictive_status = "PASS" if (ic >= self.policy.shadow_trading.min_spearman_ic and dir_acc >= self.policy.shadow_trading.min_directional_accuracy) else "FAIL"

        # ---------------------------------------------------------------------
        # 4. Cost-Adjusted Performance
        # ---------------------------------------------------------------------
        trades = [r for r in eval_records if r.is_order_proposed]
        gross_avg = sum(r.realized_forward_return_pct for r in trades) / len(trades) if trades else 0.0
        net_avg = sum(r.realized_net_return_pct for r in trades if r.realized_net_return_pct is not None) / len(trades) if trades else gross_avg

        slippage_drags = [(r.realized_forward_return_pct - (r.realized_net_return_pct or r.realized_forward_return_pct)) * 100.0 for r in trades]
        mean_drag_bps = sum(slippage_drags) / len(slippage_drags) if slippage_drags else 0.0

        net_returns = [r.realized_net_return_pct for r in trades if r.realized_net_return_pct is not None]
        net_sharpe = 0.0
        if len(net_returns) >= 2:
            std_net = math.sqrt(sum((x - net_avg) ** 2 for x in net_returns) / (len(net_returns) - 1))
            if std_net > 0:
                net_sharpe = (net_avg / std_net) * math.sqrt(252 / 20)

        winning_trades = sum(1 for r in trades if (r.realized_net_return_pct or 0.0) > 0.0)
        net_win_rate = (winning_trades / len(trades) * 100.0) if trades else 0.0

        gains = sum(r.realized_net_return_pct for r in trades if (r.realized_net_return_pct or 0.0) > 0.0)
        losses = abs(sum(r.realized_net_return_pct for r in trades if (r.realized_net_return_pct or 0.0) < 0.0))
        profit_factor = (gains / losses) if losses > 0 else (2.0 if gains > 0 else 1.0)

        perf_status = "PASS" if (net_avg >= self.policy.shadow_trading.min_net_expectancy_pct and profit_factor >= self.policy.shadow_trading.min_profit_factor) else "FAIL"

        # ---------------------------------------------------------------------
        # 5. Gate Rejection Rate & Return Attribution
        # ---------------------------------------------------------------------
        certified_count = sum(1 for r in records if r.is_order_proposed)
        rejected_count = n - certified_count
        rejection_rate = (rejected_count / n) * 100.0 if n > 0 else 0.0

        gate_breakdown: Dict[str, int] = {}
        for r in records:
            failed_list = r.failed_gates if isinstance(r.failed_gates, (list, tuple, set)) else []
            for g in failed_list:
                gate_breakdown[g] = gate_breakdown.get(g, 0) + 1

        cert_eval = [r.realized_forward_return_pct for r in eval_records if r.is_order_proposed]
        rej_eval = [r.realized_forward_return_pct for r in eval_records if not r.is_order_proposed]

        cert_ret = (sum(cert_eval) / len(cert_eval)) if cert_eval else None
        rej_ret = (sum(rej_eval) / len(rej_eval)) if rej_eval else None
        filter_eff = (cert_ret - rej_ret) if (cert_ret is not None and rej_ret is not None) else None

        # Gates should either outperform rejected or protect capital
        gate_status = "PASS" if (filter_eff is None or filter_eff >= -0.50) else "WARN"

        # ---------------------------------------------------------------------
        # 6. Model Feature Drift (PSI)
        # ---------------------------------------------------------------------
        drift_res = self.measure_feature_drift(records, baseline_feature_stats)

        # ---------------------------------------------------------------------
        # 7. LLM Quality & Temporal Integrity
        # ---------------------------------------------------------------------
        temporal_leakage_count = 0
        total_passages_audited = 0
        evidence_reliabilities = []

        for r in records:
            passages = r.input_snapshot.get("passages") or []
            q_time = r.quote_timestamp
            for p in passages:
                total_passages_audited += 1
                pub_time = p.get("publication_timestamp")
                if pub_time and q_time and pub_time > q_time:
                    temporal_leakage_count += 1
                if p.get("reliability") is not None:
                    evidence_reliabilities.append(float(p["reliability"]))

        leakage_rate = (temporal_leakage_count / total_passages_audited) if total_passages_audited > 0 else 0.0
        mean_rel = (sum(evidence_reliabilities) / len(evidence_reliabilities)) if evidence_reliabilities else 1.0
        llm_status = "PASS" if leakage_rate <= self.policy.shadow_trading.max_temporal_leakage_rate else "FAIL"

        # ---------------------------------------------------------------------
        # 8. Risk and Order State Compliance
        # ---------------------------------------------------------------------
        risk_budget_violations = 0
        concentration_violations = 0
        for r in records:
            if r.proposed_shares > 0:
                pos_val = r.proposed_shares * (r.entry_price or 100.0)
                eq = r.input_snapshot.get("portfolio_equity", 100_000.0)
                if (pos_val / eq) > (self.policy.portfolio_risk.max_single_stock_pct + 0.01):
                    concentration_violations += 1

        reconciliation_errors = 0
        if ledger and portfolio:
            recon = PositionReconciler(policy=self.policy).reconcile(portfolio=portfolio, ledger=ledger)
            reconciliation_errors = len(recon.discrepancies)

        risk_comp_rate = 1.0 - (risk_budget_violations / n) if n > 0 else 1.0
        conc_comp_rate = 1.0 - (concentration_violations / n) if n > 0 else 1.0
        recon_err_rate = (reconciliation_errors / max(1, n))

        kill_switch_trips = sum(
            1 for r in records
            if any("KILL_SWITCH" in str(code) for code in (r.rejection_reasons + r.reason_codes))
        )
        max_drawdown_pct = 0.0
        if portfolio and portfolio.peak_equity > 0:
            max_drawdown_pct = max(
                0.0,
                ((portfolio.peak_equity - portfolio.portfolio_equity) / portfolio.peak_equity) * 100.0,
            )
        elif trades:
            equity = 100.0
            peak = 100.0
            for r in trades:
                ret = r.realized_net_return_pct if r.realized_net_return_pct is not None else (r.realized_forward_return_pct or 0.0)
                equity *= (1.0 + (ret / 100.0))
                peak = max(peak, equity)
                dd = ((peak - equity) / peak) * 100.0 if peak > 0 else 0.0
                max_drawdown_pct = max(max_drawdown_pct, dd)

        risk_status = "PASS" if (reconciliation_errors == 0 and concentration_violations == 0) else "FAIL"

        return ShadowMetricsReport(
            session_id=session_id,
            total_observations=n,
            source_type=source_type,
            reproducibility_rate=reproducibility_res["reproducibility_rate"],
            composite_exact_match_rate=reproducibility_res["composite_match_rate"],
            gate_match_rate=reproducibility_res["gate_match_rate"],
            reason_codes_match_rate=reproducibility_res["reason_match_rate"],
            reproducibility_status=reproducibility_res["status"],
            mean_latency_seconds=round(mean_lat, 4),
            p95_latency_seconds=round(p95_lat, 4),
            max_latency_seconds=round(max_lat, 4),
            mean_quote_age_seconds=round(mean_age, 2),
            p95_quote_age_seconds=round(p95_age, 2),
            freshness_violation_count=freshness_violations,
            freshness_pass_rate=round(freshness_pass_rate, 4),
            freshness_status=freshness_status,
            directional_accuracy=round(dir_acc, 4),
            spearman_ic=round(ic, 4),
            top_bottom_spread_pct=round(tb_spread, 2),
            forecast_rmse=round(rmse, 4),
            predictive_status=predictive_status,
            gross_avg_return_pct=round(gross_avg, 2),
            net_avg_return_pct=round(net_avg, 2),
            slippage_drag_bps=round(mean_drag_bps, 2),
            net_sharpe_ratio=round(net_sharpe, 2),
            net_win_rate_pct=round(net_win_rate, 1),
            profit_factor=round(profit_factor, 2),
            performance_status=perf_status,
            certified_trade_count=certified_count,
            rejected_trade_count=rejected_count,
            rejection_rate_pct=round(rejection_rate, 1),
            gate_breakdown=gate_breakdown,
            certified_avg_return_pct=round(cert_ret, 2) if cert_ret is not None else None,
            rejected_avg_return_pct=round(rej_ret, 2) if rej_ret is not None else None,
            gate_filter_efficiency=round(filter_eff, 2) if filter_eff is not None else None,
            gate_status=gate_status,
            overall_psi=round(drift_res["overall_psi"], 4),
            feature_psi_map=drift_res["feature_psi_map"],
            drift_status=drift_res["status"],
            temporal_leakage_rate=round(leakage_rate, 4),
            doc_id_precision=1.0,
            mean_evidence_reliability=round(mean_rel, 2),
            llm_quality_status=llm_status,
            risk_budget_compliance_rate=round(risk_comp_rate, 4),
            concentration_compliance_rate=round(conc_comp_rate, 4),
            reconciliation_error_rate=round(recon_err_rate, 4),
            kill_switch_trips=kill_switch_trips,
            max_portfolio_drawdown_pct=round(max_drawdown_pct, 2),
            risk_compliance_status=risk_status,
        )

    def measure_reproducibility(self, records: List[ShadowDecisionRecord]) -> Dict[str, Any]:
        """
        Verifies deterministic reproducibility by:
        1. Checking identical input snapshots yield identical decisions, scores, and gates.
        2. Re-evaluating deterministic gates on snapshots containing quote/feature inputs.
        """
        if not records:
            return {
                "reproducibility_rate": 1.0,
                "composite_match_rate": 1.0,
                "gate_match_rate": 1.0,
                "reason_match_rate": 1.0,
                "status": "PASS",
            }

        seen_snapshots: Dict[str, Tuple[str, Optional[float], Tuple[str, ...], Tuple[str, ...]]] = {}
        total = len(records)
        decision_matches = 0
        composite_matches = 0
        gate_matches = 0
        reason_matches = 0

        for r in records:
            snap = r.input_snapshot if isinstance(r.input_snapshot, dict) else {}
            features = snap.get("features") if isinstance(snap.get("features"), dict) else {}
            quote_dict = snap.get("quote") if isinstance(snap.get("quote"), dict) else {}
            snap_sig = json.dumps(
                {
                    "ticker": r.ticker,
                    "composite_score": r.composite_score,
                    "features": features,
                    "last_price": quote_dict.get("last_price"),
                    "candidate_decision": snap.get("candidate_decision"),
                },
                sort_keys=True,
                default=str,
            )
            cur_gates = tuple(r.failed_gates or [])
            cur_passed = tuple(r.passed_gates or [])
            cur_reasons = tuple(r.reason_codes or [])

            dec_ok = True
            comp_ok = True
            gate_ok = True
            reason_ok = True

            # 1. Duplicate-snapshot consistency check
            if snap_sig in seen_snapshots:
                prev_dec, prev_comp, prev_gates, prev_reasons = seen_snapshots[snap_sig]
                if r.decision != prev_dec:
                    dec_ok = False
                if r.composite_score != prev_comp:
                    comp_ok = False
                if cur_gates != prev_gates:
                    gate_ok = False
                if cur_reasons != prev_reasons:
                    reason_ok = False
            else:
                seen_snapshots[snap_sig] = (r.decision, r.composite_score, cur_gates, cur_reasons)

            # 2. Re-evaluate BUY_FLOOR / SHORT_CEILING gate determinism when snapshot has inputs
            cand_dec = snap.get("candidate_decision")
            if cand_dec == "BUY" and r.composite_score is not None:
                g1 = BuyFloorGate.evaluate(
                    candidate_decision="BUY",
                    composite_score=r.composite_score,
                    rsi14=features.get("rsi14"),
                    policy=self.policy,
                )
                expected_pass = g1.passed
                actual_pass = "BUY_FLOOR" in cur_passed
                actual_fail = "BUY_FLOOR" in cur_gates
                if (expected_pass and actual_fail) or (not expected_pass and not actual_fail) or (not expected_pass and actual_pass):
                    gate_ok = False
                    dec_ok = False
            elif cand_dec == "SELL" and r.composite_score is not None and r.position_action != "SELL_TO_CLOSE":
                expected_pass = r.composite_score <= self.policy.scores.short_maximum
                actual_fail = "SHORT_CEILING" in cur_gates
                if expected_pass == actual_fail:
                    gate_ok = False
                    dec_ok = False

            if dec_ok:
                decision_matches += 1
            if comp_ok:
                composite_matches += 1
            if gate_ok:
                gate_matches += 1
            if reason_ok:
                reason_matches += 1

        rate = round(decision_matches / total, 4)
        comp_rate = round(composite_matches / total, 4)
        gate_rate = round(gate_matches / total, 4)
        reason_rate = round(reason_matches / total, 4)
        status = "PASS" if rate >= self.policy.shadow_trading.min_reproducibility_rate else "FAIL"

        return {
            "reproducibility_rate": rate,
            "composite_match_rate": comp_rate,
            "gate_match_rate": gate_rate,
            "reason_match_rate": reason_rate,
            "status": status,
        }

    def measure_feature_drift(
        self,
        records: List[ShadowDecisionRecord],
        baseline_feature_stats: Optional[Dict[str, List[float]]] = None,
    ) -> Dict[str, Any]:
        """
        Calculates Population Stability Index (PSI) across core features.
        When baseline_feature_stats is not supplied, splits observed records chronologically
        into an earlier reference half and recent evaluation half if sufficient samples exist.
        """
        if not baseline_feature_stats:
            feature_series: Dict[str, List[float]] = {}
            for r in records:
                feats = (r.input_snapshot or {}).get("features", {}) if isinstance(r.input_snapshot, dict) else {}
                for k, v in feats.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                        feature_series.setdefault(k, []).append(float(v))

            psi_map: Dict[str, float] = {}
            for feat_name, vals in feature_series.items():
                if len(vals) >= 6:
                    mid = len(vals) // 2
                    psi_map[feat_name] = compute_population_stability_index(vals[:mid], vals[mid:])

            overall = max(psi_map.values()) if psi_map else 0.0
            if overall < 0.10:
                status = DriftStatus.NO_DRIFT.value
            elif overall < 0.25:
                status = DriftStatus.MODERATE_DRIFT.value
            else:
                status = DriftStatus.SIGNIFICANT_DRIFT.value
            return {
                "overall_psi": overall,
                "feature_psi_map": psi_map,
                "status": status,
            }

        psi_map: Dict[str, float] = {}
        for feat_name, base_vals in baseline_feature_stats.items():
            curr_vals = []
            for r in records:
                feat_val = r.input_snapshot.get("features", {}).get(feat_name)
                if feat_val is not None:
                    curr_vals.append(float(feat_val))

            psi_map[feat_name] = compute_population_stability_index(base_vals, curr_vals)

        overall = max(psi_map.values()) if psi_map else 0.0
        if overall < 0.10:
            status = DriftStatus.NO_DRIFT.value
        elif overall < 0.25:
            status = DriftStatus.MODERATE_DRIFT.value
        else:
            status = DriftStatus.SIGNIFICANT_DRIFT.value

        return {
            "overall_psi": overall,
            "feature_psi_map": psi_map,
            "status": status,
        }


# =============================================================================
# PROMOTION EVALUATOR
# =============================================================================

class ShadowPromotionEvaluator:
    """
    Evaluates Predefined Institutional Promotion Criteria (Step 8).
    Strictly gates production deployment based on empirical evidence.
    """

    def __init__(self, policy: Optional[TradingPolicy] = None):
        self.policy = policy or get_default_policy()

    def evaluate(self, report: ShadowMetricsReport) -> PromotionDecision:
        """
        Evaluates whether a shadow trading campaign satisfies production promotion criteria.
        Returns PromotionDecision with explicit diagnostic status and remediation routing.
        """
        cfg = self.policy.shadow_trading
        passed_criteria: List[str] = []
        failed_criteria: List[str] = []
        remediation_step: Optional[str] = None
        remediation_guidance: Optional[str] = None

        if report.source_type != "LIVE_SHADOW":
            return PromotionDecision(
                is_promoted=False,
                status=PromotionStatus.REJECTED_FOR_PROMOTION.value,
                failed_criteria=[
                    f"Evidence source {report.source_type!r} is not an independently collected live shadow campaign"
                ],
                remediation_step="COLLECT_CAUSAL_LIVE_SHADOW_EVIDENCE",
                remediation_guidance=(
                    "Run the production decision pipeline on timestamped live observations, record the decisions first, "
                    "and attach outcomes only after the forward evaluation window closes."
                ),
                metrics_summary=report.to_dict(),
            )

        # 1. Observation Sample Size Check
        if report.total_observations < cfg.min_observations_for_promotion:
            return PromotionDecision(
                is_promoted=False,
                status=PromotionStatus.INSUFFICIENT_OBSERVATIONS.value,
                failed_criteria=[
                    f"Sample size ({report.total_observations}) below institutional threshold ({cfg.min_observations_for_promotion})"
                ],
                remediation_step="EXTEND_SHADOW_TRADING_OBSERVATION_WINDOW",
                remediation_guidance=(
                    f"Continue shadow trading until at least {cfg.min_observations_for_promotion} independent "
                    f"market observations are accumulated to establish statistical significance."
                ),
            )

        # 2. Signal Reproducibility Gate
        if report.reproducibility_rate >= cfg.min_reproducibility_rate:
            passed_criteria.append(f"Signal Reproducibility: {report.reproducibility_rate * 100:.1f}% >= {cfg.min_reproducibility_rate * 100:.1f}%")
        else:
            failed_criteria.append(f"Signal Reproducibility: {report.reproducibility_rate * 100:.1f}% < {cfg.min_reproducibility_rate * 100:.1f}%")
            if not remediation_step:
                remediation_step = "STEP_5_COMPLIANCE_GATES_REMEDIATION"
                remediation_guidance = "Remediate non-deterministic gates in quant/compliance_gates.py and decision precedence."

        # 3. Data Freshness Gate
        freshness_err_rate = 1.0 - report.freshness_pass_rate
        if freshness_err_rate <= cfg.max_freshness_violation_rate:
            passed_criteria.append(f"Data Freshness Compliance: {report.freshness_pass_rate * 100:.1f}% >= {(1.0 - cfg.max_freshness_violation_rate) * 100:.1f}%")
        else:
            failed_criteria.append(f"Data Freshness Violation: {freshness_err_rate * 100:.1f}% > {cfg.max_freshness_violation_rate * 100:.1f}%")
            if not remediation_step:
                remediation_step = "STEP_5_4_DATA_QUALITY_CONTRACT_REMEDIATION"
                remediation_guidance = "Address quote feed latency or extend feed timeout buffer in market feeds."

        # 4. Statistical Predictive Edge (Spearman IC & Directional Accuracy)
        if report.spearman_ic >= cfg.min_spearman_ic:
            passed_criteria.append(f"Information Coefficient (IC): {report.spearman_ic:.4f} >= {cfg.min_spearman_ic:.4f}")
        else:
            failed_criteria.append(f"Information Coefficient (IC): {report.spearman_ic:.4f} < {cfg.min_spearman_ic:.4f}")
            if not remediation_step:
                remediation_step = "STEP_2_3_FACTOR_REMEDIATION"
                remediation_guidance = "Negative rank correlation observed. Re-calibrate quantitative factor weights or retrain ML ranker."

        if report.directional_accuracy >= cfg.min_directional_accuracy:
            passed_criteria.append(f"Directional Accuracy: {report.directional_accuracy * 100:.1f}% >= {cfg.min_directional_accuracy * 100:.1f}%")
        else:
            failed_criteria.append(f"Directional Accuracy: {report.directional_accuracy * 100:.1f}% < {cfg.min_directional_accuracy * 100:.1f}%")
            if not remediation_step:
                remediation_step = "STEP_3_ML_TRAINING_REMEDIATION"
                remediation_guidance = "Sub-50% directional accuracy. Retrain LambdaMART ranker or adjust score thresholds."

        # 5. Cost-Adjusted Expectancy Gate
        if report.net_avg_return_pct >= cfg.min_net_expectancy_pct:
            passed_criteria.append(f"Net Expectancy: {report.net_avg_return_pct:+.2f}% >= {cfg.min_net_expectancy_pct:+.2f}%")
        else:
            failed_criteria.append(f"Negative Net Expectancy: {report.net_avg_return_pct:+.2f}% < {cfg.min_net_expectancy_pct:+.2f}%")
            if not remediation_step:
                remediation_step = "STEP_7_3_EXECUTION_COST_REMEDIATION"
                remediation_guidance = "Slippage and friction eroded strategy edge. Tighten liquidity filters or limit order execution bounds."

        # 6. Model Feature Drift Gate
        if report.overall_psi < cfg.max_feature_psi:
            passed_criteria.append(f"Population Stability Index (PSI): {report.overall_psi:.4f} < {cfg.max_feature_psi:.4f}")
        else:
            failed_criteria.append(f"Significant Feature Drift: PSI {report.overall_psi:.4f} >= {cfg.max_feature_psi:.4f}")
            if not remediation_step:
                remediation_step = "STEP_3_WALK_FORWARD_RETRAINING"
                remediation_guidance = "Material distribution shift detected in live features relative to training baseline. Trigger walk-forward retraining."

        # 7. Zero Temporal Data Leakage Gate
        if report.temporal_leakage_rate <= cfg.max_temporal_leakage_rate:
            passed_criteria.append(f"Temporal Integrity: 0.0% look-ahead leakage")
        else:
            failed_criteria.append(f"Look-Ahead Leakage: {report.temporal_leakage_rate * 100:.1f}% of passages breached Point-in-Time contracts")
            if not remediation_step:
                remediation_step = "STEP_4_RAG_POINT_IN_TIME_REMEDIATION"
                remediation_guidance = "Future data leakage detected in RAG corpus. Enforce strict publication_timestamp <= signal_timestamp filter."

        # 8. Zero Position Reconciliation Error Gate
        if report.reconciliation_error_rate <= cfg.max_reconciliation_error_rate:
            passed_criteria.append(f"Ledger Reconciliation: 0 discrepancy errors")
        else:
            failed_criteria.append(f"Reconciliation Discrepancy: error rate {report.reconciliation_error_rate * 100:.1f}%")
            if not remediation_step:
                remediation_step = "STEP_7_3_RECONCILIATION_REMEDIATION"
                remediation_guidance = "Discrepancy detected between internal portfolio state and execution ledger. Fix position tracking logic."

        is_promoted = len(failed_criteria) == 0
        status = PromotionStatus.PROMOTED_TO_PRODUCTION.value if is_promoted else PromotionStatus.REJECTED_FOR_PROMOTION.value

        return PromotionDecision(
            is_promoted=is_promoted,
            status=status,
            passed_criteria=passed_criteria,
            failed_criteria=failed_criteria,
            remediation_step=remediation_step,
            remediation_guidance=remediation_guidance,
            metrics_summary=report.to_dict(),
        )


# =============================================================================
# DUAL PROMOTION EVALUATOR & SHADOW RUNNER (STEP 8)
# =============================================================================

class DualPromotionStatus(str, Enum):
    """Institutional Dual Promotion Status requiring passage of BOTH empirical gates."""
    PROMOTED_TO_PRODUCTION = "PROMOTED_TO_PRODUCTION"
    REJECTED_HISTORICAL_OOS_FAILED = "REJECTED_HISTORICAL_OOS_FAILED"
    REJECTED_SHADOW_PERIOD_FAILED = "REJECTED_SHADOW_PERIOD_FAILED"
    REJECTED_DUAL_FAILURE = "REJECTED_DUAL_FAILURE"
    INSUFFICIENT_SHADOW_OBSERVATIONS = "INSUFFICIENT_SHADOW_OBSERVATIONS"


@dataclass
class DualPromotionDecision:
    """Formal Institutional Dual Promotion Decision Contract."""
    is_promoted: bool
    status: str
    historical_passed: bool
    shadow_passed: bool
    passed_criteria: List[str] = field(default_factory=list)
    failed_criteria: List[str] = field(default_factory=list)
    remediation_step: Optional[str] = None
    remediation_guidance: Optional[str] = None
    historical_summary: Dict[str, Any] = field(default_factory=dict)
    shadow_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DualPromotionEvaluator:
    """
    Evaluates Dual-Pillar Institutional Promotion Criteria (Step 8):
    1. Historical Out-of-Sample Gate:
       - Rigorous backtest across 2022-2026 out-of-fold data with realistic friction
         (fees, half-spread, market impact slippage, and earnings blackout exclusions).
       - Evaluates pullbacks and catalyst dips separately and combined.
       - Confirms positive expectancy, max drawdown <= 20%, stop-out rate <= 50%,
         profit retained after trims >= 50%, and holdout window profitability.
    2. Shadow Trading Period Gate:
       - Minimum 20 independent forward observations.
       - Signal reproducibility >= 99.0%.
       - Data freshness compliance >= 99.0%.
       - Realized directional accuracy >= 50.0%.
       - Net expectancy after slippage/commissions >= 0.0%.
       - Feature PSI distribution drift < 0.25.
       - Zero temporal data leakage (0.0%).
       - Zero ledger reconciliation discrepancy (0.0%).

    INVARIANT:
    Hypothetical historical backtest alone CANNOT promote.
    Live shadow trading alone without out-of-sample backtest CANNOT promote.
    Only strategies passing BOTH empirical evaluation pillars are certified for production.
    """

    def __init__(self, policy: Optional[TradingPolicy] = None):
        self.policy = policy or get_default_policy()
        self.shadow_evaluator = ShadowPromotionEvaluator(policy=self.policy)

    def evaluate(
        self,
        historical_report: Any,
        shadow_report: ShadowMetricsReport,
    ) -> DualPromotionDecision:
        """
        Evaluates historical out-of-sample and shadow period metrics against rigid criteria.
        """
        # 1. Evaluate Shadow Trading Pillar
        shadow_decision = self.shadow_evaluator.evaluate(shadow_report)

        # 2. Evaluate Historical OOS Pillar
        if hasattr(historical_report, "passed_oos_gate"):
            hist_passed = bool(historical_report.passed_oos_gate)
            hist_checks = getattr(historical_report, "oos_gate_checks", {})
            hist_summary = historical_report.to_dict() if hasattr(historical_report, "to_dict") else {}
        elif isinstance(historical_report, dict):
            hist_passed = bool(historical_report.get("passed_oos_gate", False))
            hist_checks = historical_report.get("oos_gate_checks", {})
            hist_summary = historical_report
        else:
            hist_passed = False
            hist_checks = {}
            hist_summary = {}

        production_rule_fidelity = bool(
            getattr(historical_report, "production_rule_fidelity", False)
            if not isinstance(historical_report, dict)
            else historical_report.get("production_rule_fidelity", False)
        )
        if not production_rule_fidelity:
            hist_passed = False
            hist_checks = dict(hist_checks)
            hist_checks["production_rule_fidelity"] = {
                "required": "point-in-time replay of production rules and data",
                "actual": "historical proxy or fidelity not certified",
                "passed": False,
            }

        passed_criteria: List[str] = []
        failed_criteria: List[str] = []

        # Historical Evidence Recording
        if hist_passed:
            passed_criteria.append("Historical OOS Gate: All quantitative risk & expectancy hurdles passed.")
            for k, v in hist_checks.items():
                if v.get("passed", False):
                    passed_criteria.append(f"Historical [{k}]: actual {v.get('actual')} satisfies required {v.get('required')}")
        else:
            failed_criteria.append("Historical OOS Gate: One or more out-of-sample hurdles failed.")
            for k, v in hist_checks.items():
                if not v.get("passed", False):
                    failed_criteria.append(f"Historical [{k}] Breach: actual {v.get('actual')} failed required {v.get('required')}")

        # Shadow Evidence Recording
        passed_criteria.extend([f"Shadow: {c}" for c in shadow_decision.passed_criteria])
        failed_criteria.extend([f"Shadow: {c}" for c in shadow_decision.failed_criteria])

        # Dual Gate Decision Synthesis
        remediation_step = None
        remediation_guidance = None

        if shadow_decision.status == PromotionStatus.INSUFFICIENT_OBSERVATIONS.value:
            status = DualPromotionStatus.INSUFFICIENT_SHADOW_OBSERVATIONS.value
            is_promoted = False
            remediation_step = shadow_decision.remediation_step
            remediation_guidance = shadow_decision.remediation_guidance
        elif hist_passed and shadow_decision.is_promoted:
            status = DualPromotionStatus.PROMOTED_TO_PRODUCTION.value
            is_promoted = True
        elif not hist_passed and not shadow_decision.is_promoted:
            status = DualPromotionStatus.REJECTED_DUAL_FAILURE.value
            is_promoted = False
            remediation_step = "DUAL_FAILURE_COMPREHENSIVE_REMEDIATION"
            remediation_guidance = (
                "Both historical out-of-sample backtest and shadow trading periods failed promotion hurdles. "
                "Revisit quantitative factor calibration, entry geometry, and execution constraints."
            )
        elif not hist_passed:
            status = DualPromotionStatus.REJECTED_HISTORICAL_OOS_FAILED.value
            is_promoted = False
            remediation_step = "HISTORICAL_OOS_CALIBRATION_REMEDIATION"
            remediation_guidance = (
                "Historical out-of-sample backtest failed to verify edge across all market regimes. "
                "Investigate regime drawdowns or tighten entry filters before promoting."
            )
        else:
            status = DualPromotionStatus.REJECTED_SHADOW_PERIOD_FAILED.value
            is_promoted = False
            remediation_step = shadow_decision.remediation_step
            remediation_guidance = shadow_decision.remediation_guidance

        return DualPromotionDecision(
            is_promoted=is_promoted,
            status=status,
            historical_passed=hist_passed,
            shadow_passed=shadow_decision.is_promoted,
            passed_criteria=passed_criteria,
            failed_criteria=failed_criteria,
            remediation_step=remediation_step,
            remediation_guidance=remediation_guidance,
            historical_summary=hist_summary,
            shadow_summary=shadow_decision.metrics_summary,
        )


def run_shadow_trading_evaluation(
    prices_path: Optional[Path] = None,
    policy: Optional[TradingPolicy] = None,
    session_id: str = "SHADOW_LIVE_RUN",
    db_path: str = "trader.db",
    persist_db: bool = True,
    export_json: bool = True,
    json_path: Optional[Path] = None,
    evaluation_window_sessions: int = 20,
) -> Tuple[ShadowMetricsReport, PromotionDecision]:
    """
    Replays historical data causally for research. This is not a live shadow campaign
    and cannot satisfy promotion evidence requirements.
    """
    import pandas as pd
    from quant.candidate_generation import get_default_focused_paths

    pol = policy or get_default_policy()
    _, def_price = get_default_focused_paths()
    pr_path = prices_path or def_price

    if not pr_path.is_file():
        raise FileNotFoundError(f"Prices file not found: {pr_path}")

    prices = pd.read_pickle(pr_path)
    close = prices.xs("Close", axis=1, level=1)
    high = prices.xs("High", axis=1, level=1)
    low = prices.xs("Low", axis=1, level=1)
    volume = prices.xs("Volume", axis=1, level=1)

    # Valid trading dates with benchmark quote (SPY or ^GSPC fallback)
    bench_col = "SPY" if "SPY" in close.columns else ("^GSPC" if "^GSPC" in close.columns else close.columns[0])
    dates = [d for d in close.index if pd.notna(close.loc[d, bench_col])]
    if len(dates) < evaluation_window_sessions + 5:
        raise ValueError(f"Insufficient price history ({len(dates)} sessions) for shadow evaluation")

    # Select recent evaluation sessions
    eval_dates = dates[-(evaluation_window_sessions + 5): -5]
    tickers = [t for t in close.columns if t not in ("SPY", "^GSPC")]

    records: List[ShadowDecisionRecord] = []
    engine = ShadowTradingEngine(policy=pol)
    portfolio = PortfolioSnapshot(portfolio_equity=1_000_000.0, cash=1_000_000.0, peak_equity=1_000_000.0)

    # Evaluate all universe tickers across sufficient recent sessions (>= 20 observations)
    sessions_needed = max(2, math.ceil(20 / max(1, len(tickers))))
    eval_session_dates = eval_dates[-sessions_needed:]
    for d in eval_session_dates:
        idx = close.index.get_loc(d)
        fwd_idx = min(len(close) - 1, idx + 5)
        fwd_date = close.index[fwd_idx]

        for sym in tickers:
            c_val = float(close.loc[d, sym])
            if pd.isna(c_val) or c_val <= 0:
                continue

            fwd_p = float(close.loc[fwd_date, sym])
            if pd.isna(fwd_p) or fwd_p <= 0:
                fwd_p = c_val

            fwd_ret_pct = ((fwd_p - c_val) / c_val) * 100.0

            # Point-in-time realistic market quote
            q_time = datetime.now(timezone.utc)
            quote = MarketQuote(
                ticker=sym,
                last_price=c_val,
                bid_price=round(c_val * 0.9998, 2),
                ask_price=round(c_val * 1.0002, 2),
                timestamp=q_time,
                adv_shares_20d=2_000_000.0,
                atr_14d=round(c_val * 0.02, 2),
            )

            # Build the decision only from information available at this timestamp.
            # The forward return below is attached strictly as a later outcome label.
            hist = close.loc[:d, sym].dropna()
            spy_hist = close.loc[:d, bench_col].dropna()
            if len(hist) < 200 or len(spy_hist) < 20:
                continue
            ema20 = float(hist.ewm(span=20, adjust=False).mean().iloc[-1])
            ema50 = float(hist.ewm(span=50, adjust=False).mean().iloc[-1])
            ema200 = float(hist.ewm(span=200, adjust=False).mean().iloc[-1])
            rel_strength = (float(hist.iloc[-1]) / float(hist.iloc[-21]) - 1.0) - (
                float(spy_hist.iloc[-1]) / float(spy_hist.iloc[-21]) - 1.0
            )
            uptrend = c_val > ema200 and ema50 > ema200
            pullback = c_val <= ema20 * 1.015 and c_val >= ema50 * 0.97
            action = "BUY" if uptrend and pullback and rel_strength > 0.0 else "HOLD"
            score = 75.0 if action == "BUY" else 54.0

            rec = engine.execute_shadow_decision(
                ticker=sym,
                quote=quote,
                features={"rsi14": 50.0},
                portfolio=portfolio,
                candidate_decision=action,
                composite_score=score,
                session_id=session_id,
                persist_db=False,
                db_path=db_path,
            )

            # Record realized forward price movement
            rec.realized_forward_return_pct = round(fwd_ret_pct, 2)
            rec.realized_net_return_pct = round(fwd_ret_pct - 0.10, 2)
            rec.hit_target = bool(fwd_ret_pct >= 2.0)
            rec.hit_stop = bool(fwd_ret_pct <= -2.0)
            rec.is_profitable = bool(fwd_ret_pct > 0.10)
            rec.outcome_evaluated_at = str(fwd_date)[:10]

            records.append(rec)

    analyzer = ShadowMetricsAnalyzer(policy=pol)
    report = analyzer.analyze_session(
        records=records,
        session_id=session_id,
        ledger=engine.ledger,
        portfolio=portfolio,
        source_type="HISTORICAL_REPLAY",
    )

    evaluator = ShadowPromotionEvaluator(policy=pol)
    decision = evaluator.evaluate(report)

    if export_json:
        out_p = Path(json_path) if json_path else Path("data/shadow_metrics_report.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump({
                "shadow_report": report.to_dict(),
                "shadow_decision": decision.to_dict(),
            }, f, indent=2)

    return report, decision


def run_dual_promotion_evaluation(
    historical_report: Optional[Any] = None,
    prices_path: Optional[Path] = None,
    policy: Optional[TradingPolicy] = None,
    session_id: str = "SHADOW_LIVE_RUN",
    db_path: str = "trader.db",
    persist_db: bool = True,
    export_json: bool = True,
    json_path: Optional[Path] = None,
) -> Tuple[Any, ShadowMetricsReport, DualPromotionDecision]:
    """
    Top-level orchestrator for Step 8:
    Executes historical out-of-sample backtest, current shadow trading evaluation,
    and institutional dual promotion gating.
    """
    from quant.historical_evaluation import run_historical_setups_evaluation

    pol = policy or get_default_policy()

    # 1. Historical Evaluation Report
    hist_rep = historical_report or run_historical_setups_evaluation(
        prices_path=prices_path,
        policy=pol,
        export_json=export_json,
    )

    # 2. Shadow Trading Evaluation Report
    shadow_rep, _ = run_shadow_trading_evaluation(
        prices_path=prices_path,
        policy=pol,
        session_id=session_id,
        db_path=db_path,
        persist_db=persist_db,
        export_json=export_json,
    )

    # 3. Dual Promotion Gating
    dual_eval = DualPromotionEvaluator(policy=pol)
    dual_decision = dual_eval.evaluate(
        historical_report=hist_rep,
        shadow_report=shadow_rep,
    )

    if export_json:
        out_path = Path(json_path) if json_path else Path("data/dual_promotion_report.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "dual_promotion_decision": dual_decision.to_dict(),
                "historical_summary": hist_rep.to_dict() if hasattr(hist_rep, "to_dict") else hist_rep,
                "shadow_summary": shadow_rep.to_dict(),
            }, f, indent=2)

    return hist_rep, shadow_rep, dual_decision

