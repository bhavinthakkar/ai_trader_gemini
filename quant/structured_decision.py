"""
Deterministic Structured Decision Engine (Step 6.4).

Separates the investment decision from any rendered narrative or explanation.
Produces a pure, machine-readable, reproducible structured decision contract:
{
  "run_id": "example-run-id",
  "ticker": "NVDA",
  "decision": "HOLD",
  "composite_score": 58.4,
  "model_status": "IN_SCOPE",
  "passed_gates": [],
  "failed_gates": ["BUY_FLOOR"],
  "data_quality_status": "VALID",
  "position_action": "NO_ACTION",
  "reason_codes": ["SCORE_BELOW_BUY_THRESHOLD"]
}

Mandatory gates evaluated:
- DATA_QUALITY: Data freshness and outage surveillance.
- INSUFFICIENT_PILLARS: Minimum 3 of 5 pillars available.
- EVENT_RISK: Binary gap risk (earnings blackout, scheduled corporate events).
- LIQUIDITY: Tradeable volume (RVOL, ADV).
- BUY_FLOOR: Minimum score threshold for long entry (60.0 standard / 52.0 dip-buy).
- SHORT_CEILING: Maximum score threshold for short entry (<= 45.0).
- BORROW_AVAILABILITY: Locate & borrow availability for short sales.
- REWARD_TO_RISK: Valid price geometry, non-negative risk, threshold RR, and statistical edge.
- CONFIDENCE_HURDLE: Signal strength clearing directional entry hurdle (>= 0.65).
- STOP_LOSS_SURVEILLANCE: Inviolable stop loss risk control on open positions.
- HOLDING_THESIS: Inviolable holding-thesis guard protecting winning positions.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import json
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid

from quant.policy_config import TradingPolicy, get_default_policy, load_policy_config
from quant.trade_geometry import TradeDirection, ExecutionCostModel
from quant.entry_setups import evaluate_pullback_setup, PullbackSetupResult
from quant.compliance_gates import (
    GateStatus,
    GateResult,
    BuyFloorGate,
    RewardToRiskGate,
    VolatilityEventLiquidityGate,
    SellExitSymmetryGate,
    GatedConfidenceGate,
)


class PositionAction(str, Enum):
    """Structured machine-readable action type for portfolio order management."""
    NO_ACTION = "NO_ACTION"
    OPEN_LONG = "OPEN_LONG"
    CLOSE_LONG = "CLOSE_LONG"
    OPEN_SHORT = "OPEN_SHORT"
    CLOSE_SHORT = "CLOSE_SHORT"
    TRIM_LONG = "TRIM_LONG"


class DataQualityStatus(str, Enum):
    """Categorical status of input data quality and integrity."""
    VALID = "VALID"
    PARTIAL = "PARTIAL"
    STALE = "STALE"
    OUTAGE = "OUTAGE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class ModelScopeStatus(str, Enum):
    """Categorical ML model scope status."""
    IN_SCOPE = "IN_SCOPE"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    STALE_SCORE = "STALE_SCORE"
    SCHEMA_MISMATCH = "SCHEMA_MISMATCH"
    LOOKAHEAD_VIOLATION = "LOOKAHEAD_VIOLATION"
    UNMODELED = "UNMODELED"


class StandardGateName:
    """Standardized identifier strings for all mandatory gates."""
    DATA_QUALITY = "DATA_QUALITY"
    INSUFFICIENT_PILLARS = "INSUFFICIENT_PILLARS"
    EVENT_RISK = "EVENT_RISK"
    LIQUIDITY = "LIQUIDITY"
    BUY_FLOOR = "BUY_FLOOR"
    SHORT_CEILING = "SHORT_CEILING"
    BORROW_AVAILABILITY = "BORROW_AVAILABILITY"
    REWARD_TO_RISK = "REWARD_TO_RISK"
    CONFIDENCE_HURDLE = "CONFIDENCE_HURDLE"
    STOP_LOSS_SURVEILLANCE = "STOP_LOSS_SURVEILLANCE"
    HOLDING_THESIS = "HOLDING_THESIS"
    PROFIT_TARGET = "PROFIT_TARGET"


class StandardReasonCode:
    """Standardized, machine-readable uppercase reason codes."""
    # Long Entry Gate Codes
    SCORE_BELOW_BUY_THRESHOLD = "SCORE_BELOW_BUY_THRESHOLD"
    DIP_CRITERIA_FAILED = "DIP_CRITERIA_FAILED"
    VALUE_TRAP_DETECTED = "VALUE_TRAP_DETECTED"
    BUY_ORDER_CERTIFIED = "BUY_ORDER_CERTIFIED"

    # Short Entry Gate Codes
    SHORT_CEILING_EXCEEDED = "SHORT_CEILING_EXCEEDED"
    BORROW_UNAVAILABLE = "BORROW_UNAVAILABLE"
    SHORT_ORDER_CERTIFIED = "SHORT_ORDER_CERTIFIED"

    # Geometry & Edge Codes
    REWARD_TO_RISK_INSUFFICIENT = "REWARD_TO_RISK_INSUFFICIENT"
    PRICE_ORDERING_INVALID = "PRICE_ORDERING_INVALID"
    NEGATIVE_OR_ZERO_RISK = "NEGATIVE_OR_ZERO_RISK"
    STATISTICAL_EDGE_INSUFFICIENT = "STATISTICAL_EDGE_INSUFFICIENT"

    # Event & Liquidity Codes
    EARNINGS_BLACKOUT_ACTIVE = "EARNINGS_BLACKOUT_ACTIVE"
    EVENT_RISK_BLACKOUT = "EVENT_RISK_BLACKOUT"
    EX_DIVIDEND_BLACKOUT = "EX_DIVIDEND_BLACKOUT"
    LIQUIDITY_INSUFFICIENT = "LIQUIDITY_INSUFFICIENT"
    STOP_INSIDE_VOLATILITY_NOISE = "STOP_INSIDE_VOLATILITY_NOISE"
    VOLATILITY_REGIME_EXTREME = "VOLATILITY_REGIME_EXTREME"

    # Position Management Codes
    STOP_LOSS_BREACHED = "STOP_LOSS_BREACHED"
    SHORT_STOP_BREACHED = "SHORT_STOP_BREACHED"
    PROFIT_TARGET_REACHED = "PROFIT_TARGET_REACHED"
    HOLDING_THESIS_INTACT = "HOLDING_THESIS_INTACT"
    THESIS_COLLAPSED = "THESIS_COLLAPSED"
    CRITICAL_EVIDENCE_VETO = "CRITICAL_EVIDENCE_VETO"

    # Data Quality & Fail-Safe Codes
    DATA_OUTAGE_BLOCK = "DATA_OUTAGE_BLOCK"
    DATA_OUTAGE_FAILSAFE_EXIT = "DATA_OUTAGE_FAILSAFE_EXIT"
    INSUFFICIENT_PILLARS = "INSUFFICIENT_PILLARS"
    CONFIDENCE_BELOW_HURDLE = "CONFIDENCE_BELOW_HURDLE"

    # LLM & Contract Safety Codes
    PROHIBITED_BROKER_COMMAND = "PROHIBITED_BROKER_COMMAND"
    UNSUPPORTED_ACTION = "UNSUPPORTED_ACTION"
    SCHEMA_VALIDATION_FAILED = "SCHEMA_VALIDATION_FAILED"

    # General Fallback
    NO_TRADE_DEFAULT = "NO_TRADE_DEFAULT"
    NO_QUALIFIED_SETUP = "NO_QUALIFIED_SETUP"
    VOLATILITY_REGIME = "VOLATILITY_REGIME"


@dataclass
class StructuredDecision:
    """
    Pure structured investment decision contract (Step 6.4 & Step 2 Contract).
    Contains no free-form narrative explanations; derived deterministically
    from mathematical components and policy configuration.
    """
    run_id: str
    ticker: str
    decision: str                                   # "BUY", "DEEP BUY", "HOLD", "BOOK PROFIT", "SELL"
    composite_score: Optional[float]                # e.g. 58.4
    model_status: str                              # e.g. "IN_SCOPE", "OUT_OF_SCOPE"
    passed_gates: List[str]                        # e.g. ["DATA_QUALITY", "EVENT_RISK"]
    failed_gates: List[str]                        # e.g. ["BUY_FLOOR"]
    data_quality_status: str                       # e.g. "VALID", "OUTAGE"
    position_action: str                           # e.g. "NO_ACTION", "OPEN_LONG", "CLOSE_LONG"
    reason_codes: List[str]                        # e.g. ["SCORE_BELOW_BUY_THRESHOLD"]
    timestamp: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    model_decision: Optional[str] = None
    candidate_action: Optional[str] = None
    candidate_type: Optional[str] = None
    setup_evidence: Dict[str, Any] = field(default_factory=dict)
    rejection_reasons: List[str] = field(default_factory=list)

    def __post_init__(self):
        if self.reason_codes is None or not isinstance(self.reason_codes, (list, tuple, set)):
            self.reason_codes = []
        if self.rejection_reasons is None or not isinstance(self.rejection_reasons, (list, tuple, set)):
            self.rejection_reasons = []
        if self.failed_gates is None or not isinstance(self.failed_gates, (list, tuple, set)):
            self.failed_gates = []
        if self.passed_gates is None or not isinstance(self.passed_gates, (list, tuple, set)):
            self.passed_gates = []
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()
        if self.composite_score is not None:
            self.composite_score = round(float(self.composite_score), 2)
        if not self.candidate_action:
            self.candidate_action = str(self.decision).upper()
        if not self.candidate_type:
            self.candidate_type = "NO_SETUP" if str(self.decision).upper() == "HOLD" else "GENERAL_SETUP"
        if not self.rejection_reasons:
            if self.failed_gates or (self.decision == "HOLD" and self.reason_codes):
                self.rejection_reasons = [
                    r for r in self.reason_codes
                    if r not in (
                        StandardReasonCode.BUY_ORDER_CERTIFIED,
                        StandardReasonCode.SHORT_ORDER_CERTIFIED,
                        StandardReasonCode.HOLDING_THESIS_INTACT,
                        StandardReasonCode.PROFIT_TARGET_REACHED,
                    )
                ]
            elif self.decision == "HOLD" and self.candidate_type == "NO_SETUP":
                self.rejection_reasons = [StandardReasonCode.NO_QUALIFIED_SETUP]

    def to_dict(self) -> Dict[str, Any]:
        """Returns clean serializable dictionary."""
        return {
            "run_id": str(self.run_id),
            "ticker": str(self.ticker).upper(),
            "decision": str(self.decision).upper(),
            "final_decision": str(self.decision).upper(),
            "model_decision": str(self.model_decision).upper() if self.model_decision else None,
            "candidate_action": str(self.candidate_action).upper() if self.candidate_action else None,
            "candidate_type": str(self.candidate_type).upper() if self.candidate_type else None,
            "setup_evidence": dict(self.setup_evidence) if self.setup_evidence else {},
            "composite_score": self.composite_score,
            "model_status": str(self.model_status),
            "passed_gates": list(self.passed_gates),
            "failed_gates": list(self.failed_gates),
            "data_quality_status": str(self.data_quality_status),
            "position_action": str(self.position_action),
            "reason_codes": list(self.reason_codes),
            "rejection_reasons": list(self.rejection_reasons),
            "gate_results": {
                "passed_gates": list(self.passed_gates),
                "failed_gates": list(self.failed_gates),
                "reason_codes": list(self.reason_codes),
                "data_quality_status": str(self.data_quality_status),
            },
            "timestamp": self.timestamp,
            "metrics": dict(self.metrics),
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        """Serializes structured decision to deterministic JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


def qualify_candidate_setup(
    ticker: str,
    composite_score: Optional[float],
    position_state: str = "FLAT",
    current_price: Optional[float] = None,
    stop_loss: Optional[float] = None,
    target_price: Optional[float] = None,
    atr: Optional[float] = None,
    rsi14: Optional[float] = None,
    drawdown_5d_pct: Optional[float] = None,
    pillar_scores: Optional[Dict[str, Optional[float]]] = None,
    reward_risk_ratio: Optional[float] = None,
    short_reward_risk_ratio: Optional[float] = None,
    catalyst_path: Optional[str] = None,
    catalyst_setup: Optional[Dict[str, Any]] = None,
    is_value_trap: bool = False,
    model_decision: Optional[str] = None,
    primary_driver: Optional[str] = None,
    policy: Optional[TradingPolicy] = None,
    technical_data: Optional[Dict[str, Any]] = None,
    market_data: Optional[Dict[str, Any]] = None,
    deterministic_scores: Optional[Dict[str, Any]] = None,
    pullback_setup: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Tuple[str, str, Dict[str, Any]]:
    """
    Deterministically qualifies candidate_action, candidate_type, and setup_evidence.
    Separates candidate generation from compliance gate verification and model opinion.
    """
    pol = policy or get_default_policy()
    pos_str = str(position_state).strip().upper()
    is_open_long = pos_str in ("LONG", "HOLDING", "TRUE", "1")
    is_open_short = pos_str in ("SHORT", "BORROWED")
    is_open = is_open_long or is_open_short

    raw_model_dec = str(model_decision or "HOLD").strip().upper()
    if raw_model_dec in ("DEEP BUY", "DIP BUY", "DEEP_BUY", "DIP_BUY"):
        m_dec = "DEEP BUY"
    elif raw_model_dec in ("BOOK PROFIT", "TAKE PROFIT", "BOOK_PROFIT", "TAKE_PROFIT"):
        m_dec = "BOOK PROFIT"
    elif "BUY" in raw_model_dec:
        m_dec = "BUY"
    elif "SELL" in raw_model_dec:
        m_dec = "SELL"
    else:
        m_dec = "HOLD"

    c_score = float(composite_score) if composite_score is not None else None
    c_price = float(current_price) if (current_price is not None and current_price > 0) else None
    c_stop = float(stop_loss) if (stop_loss is not None and stop_loss > 0) else None
    c_target = float(target_price) if (target_price is not None and target_price > 0) else None
    c_rsi = float(rsi14) if rsi14 is not None else None
    c_dd5 = float(drawdown_5d_pct) if drawdown_5d_pct is not None else None
    c_rr = float(reward_risk_ratio) if reward_risk_ratio is not None else None
    c_short_rr = float(short_reward_risk_ratio) if short_reward_risk_ratio is not None else None

    pillars = pillar_scores or {}
    trend_sc = float(pillars.get("trend")) if pillars.get("trend") is not None else None
    val_sc = float(pillars.get("valuation_history")) if pillars.get("valuation_history") is not None else None

    # 1. Existing Open Position Management
    if is_open:
        if is_open_long:
            if c_price is not None and c_stop is not None and c_price <= c_stop:
                return (
                    "SELL",
                    "STOP_LOSS_EXIT",
                    {"trigger": "stop_loss_breached", "current_price": c_price, "stop_loss": c_stop},
                )
            if c_price is not None and c_target is not None and c_price >= c_target:
                return (
                    "BOOK PROFIT",
                    "PROFIT_TARGET_EXIT",
                    {"trigger": "profit_target_reached", "current_price": c_price, "target_price": c_target},
                )
            if m_dec == "BOOK PROFIT":
                return (
                    "BOOK PROFIT",
                    "PROFIT_TARGET_EXIT",
                    {"trigger": "model_proposed_profit_taking", "model_decision": m_dec},
                )
            if c_score is not None and c_score < pol.holding_guard.catastrophic_composite_floor:
                return (
                    "SELL",
                    "THESIS_BREAKDOWN_EXIT",
                    {"trigger": "catastrophic_composite_floor_breached", "composite_score": c_score, "floor": pol.holding_guard.catastrophic_composite_floor},
                )
            if trend_sc is not None and trend_sc < 40.0:
                return (
                    "SELL",
                    "THESIS_BREAKDOWN_EXIT",
                    {"trigger": "trend_collapse", "trend_score": trend_sc},
                )
            if m_dec == "SELL":
                return (
                    "SELL",
                    "DISCRETIONARY_EXIT",
                    {"trigger": "model_proposed_exit", "model_decision": m_dec},
                )
            return (
                "HOLD",
                "HOLDING_THESIS_INTACT",
                {"trigger": "holding_intact", "composite_score": c_score, "current_price": c_price, "stop_loss": c_stop},
            )
        else: # is_open_short
            if c_price is not None and c_stop is not None and c_price >= c_stop:
                return (
                    "BUY",
                    "STOP_LOSS_EXIT",
                    {"trigger": "short_stop_breached", "current_price": c_price, "stop_loss": c_stop},
                )
            if c_price is not None and c_target is not None and c_price <= c_target:
                return (
                    "BUY",
                    "PROFIT_TARGET_EXIT",
                    {"trigger": "short_target_reached", "current_price": c_price, "target_price": c_target},
                )
            if c_score is not None and c_score > 60.0:
                return (
                    "BUY",
                    "THESIS_BREAKDOWN_EXIT",
                    {"trigger": "short_thesis_collapsed_score_rebound", "composite_score": c_score},
                )
            return (
                "HOLD",
                "HOLDING_THESIS_INTACT",
                {"trigger": "short_position_maintained", "composite_score": c_score, "current_price": c_price, "stop_loss": c_stop},
            )

    # 2. Refusal of unverified news / macro external events
    p_driver = str(primary_driver or "").strip().upper()
    cat_dir = str(catalyst_path).strip().upper() if catalyst_path else None
    if p_driver == "MACRO_EVENT":
        cat_dir = None
    elif not cat_dir and catalyst_setup and catalyst_setup.get("qualified"):
        cat_dir = str(catalyst_setup.get("direction", "")).strip().upper()

    if p_driver in ("NEWS_CATALYST", "MACRO_EVENT") and not cat_dir:
        return (
            "HOLD",
            "NO_SETUP",
            {"trigger": "unverified_external_catalyst_refused", "primary_driver": p_driver},
        )

    # 3. Flat Position Candidate Setup Qualification
    # A. Certified Catalyst Dip Buy (Step 4: Decoupled from model decision)
    if cat_dir == "DIP_BUY" and m_dec not in ("SELL", "BOOK PROFIT"):
        act = "DEEP BUY" if m_dec == "DEEP BUY" else "BUY"
        return (
            act,
            "CATALYST_DIP_BUY",
            {
                "trigger": "catalyst_dip_dislocation",
                "composite_score": c_score,
                "catalyst_direction": "DIP_BUY",
                "reasons": catalyst_setup.get("reasons", []) if catalyst_setup else ["verified_catalyst_dislocation"],
                "floor": pol.scores.dip_buy_minimum,
            },
        )

    # B. Certified Oversold Dip Buy
    if c_rsi is not None and c_rsi <= 35.0 and c_score is not None and c_score >= pol.scores.dip_buy_minimum and not is_value_trap:
        act = "DEEP BUY" if m_dec == "DEEP BUY" else "BUY"
        return (
            act,
            "OVERSOLD_DIP_BUY",
            {
                "trigger": "rsi_oversold_discount",
                "rsi14": c_rsi,
                "composite_score": c_score,
                "drawdown_5d_pct": c_dd5,
                "floor": pol.scores.dip_buy_minimum,
            },
        )

    # C. Certified Extension Sell Setup
    if cat_dir == "EXTENSION_SELL" or (c_rsi is not None and c_rsi >= 72.0 and c_score is not None and c_score <= 65.0 and m_dec in ("SELL", "BOOK PROFIT")):
        return (
            "SELL",
            "EXTENSION_SELL",
            {
                "trigger": "overextended_exhaustion",
                "composite_score": c_score,
                "rsi14": c_rsi,
                "short_reward_risk_ratio": c_short_rr,
                "catalyst_direction": cat_dir,
            },
        )

    # D. Quantitative Pullback Setup (Step 3: Separate Pullback Candidate Rule)
    tech_map = dict(technical_data or market_data or {})
    scores_map = dict(deterministic_scores or {})
    if pillar_scores:
        for k, v in pillar_scores.items():
            if f"{k}_score" not in scores_map:
                scores_map[f"{k}_score"] = v
            if k not in scores_map:
                scores_map[k] = v
    if c_score is not None and "composite_quantitative_score" not in scores_map:
        scores_map["composite_quantitative_score"] = c_score

    if pullback_setup and isinstance(pullback_setup, dict):
        pullback_is_qual = bool(pullback_setup.get("qualified"))
        pullback_ev = pullback_setup.get("evidence") or {}
        pullback_act = pullback_setup.get("candidate_action") or "BUY"
        pullback_typ = pullback_setup.get("candidate_type") or "PULLBACK_BUY"
        pullback_cond = pullback_setup.get("conditions_met") or {}
    else:
        pullback_res = evaluate_pullback_setup(
            technical_data=tech_map,
            deterministic_scores=scores_map,
            policy=pol,
            current_price=c_price,
            composite_score=c_score,
            trend_score=trend_sc,
            atr=atr,
            rsi14=c_rsi,
            drawdown_5d_pct=c_dd5,
            reward_risk_ratio=c_rr,
            is_value_trap=is_value_trap,
        )
        pullback_is_qual = pullback_res.qualified
        pullback_ev = pullback_res.evidence
        pullback_act = pullback_res.candidate_action
        pullback_typ = pullback_res.candidate_type
        pullback_cond = pullback_res.conditions_met

    # A pullback is a candidate only when the complete rule qualifies it.
    # Partial technical conditions must not bypass trend or exclusion failures.
    is_pullback_cand = pullback_is_qual

    if is_pullback_cand:
        return ("BUY", "PULLBACK_BUY", pullback_ev)

    # E. Other Quantitative Long Setups (composite score >= buy_minimum, default 60.0)
    if c_score is not None and c_score >= pol.scores.buy_minimum and not is_value_trap:
        if val_sc is not None and val_sc >= 65.0:
            return (
                "BUY",
                "VALUE_BUY",
                {
                    "trigger": "valuation_history_discount",
                    "composite_score": c_score,
                    "valuation_history": val_sc,
                    "reward_risk_ratio": c_rr,
                },
            )
        if (c_rsi is not None and c_rsi > 55.0) or (trend_sc is not None and trend_sc >= 65.0):
            return (
                "BUY",
                "MOMENTUM_BUY",
                {
                    "trigger": "trend_momentum_strength",
                    "composite_score": c_score,
                    "trend_score": trend_sc,
                    "rsi14": c_rsi,
                    "reward_risk_ratio": c_rr,
                },
            )
        return (
            "BUY",
            "QUANT_COMPOSITE_BUY",
            {
                "trigger": "composite_score_clears_buy_floor",
                "composite_score": c_score,
                "reward_risk_ratio": c_rr,
            },
        )

    # E. Short Breakdown Setup
    if c_score is not None and c_score <= pol.scores.short_maximum:
        return (
            "SELL",
            "BREAKDOWN_SHORT",
            {
                "trigger": "structural_breakdown",
                "composite_score": c_score,
                "trend_score": trend_sc,
                "short_reward_risk_ratio": c_short_rr,
            },
        )

    # E. Model Discretionary Proposals (Forwarded to gates for certification or rejection)
    if m_dec in ("BUY", "DEEP BUY"):
        return (
            m_dec,
            "MODEL_DISCRETIONARY_BUY",
            {
                "trigger": "model_proposed_buy",
                "model_decision": m_dec,
                "composite_score": c_score,
                "reward_risk_ratio": c_rr,
            },
        )
    if m_dec == "SELL":
        return (
            "SELL",
            "MODEL_DISCRETIONARY_SHORT",
            {
                "trigger": "model_proposed_short",
                "model_decision": m_dec,
                "composite_score": c_score,
                "short_reward_risk_ratio": c_short_rr,
            },
        )

    # F. Fallback: No Setup Qualified
    return (
        "HOLD",
        "NO_SETUP",
        {
            "trigger": "no_setup_qualified",
            "composite_score": c_score,
            "model_decision": m_dec,
        },
    )


class StructuredDecisionEngine:
    """
    Deterministic engine that derives structured decisions independently of narratives.
    """

    def __init__(self, policy: Optional[TradingPolicy] = None):
        self.policy = policy or load_policy_config()

    def evaluate(
        self,
        ticker: str,
        candidate_decision: str,
        composite_score: Optional[float],
        position_state: str = "FLAT",
        current_price: Optional[float] = None,
        stop_loss: Optional[float] = None,
        target_price: Optional[float] = None,
        atr: Optional[float] = None,
        pillar_scores: Optional[Dict[str, Optional[float]]] = None,
        data_completeness: float = 1.0,
        market_data_fresh: bool = True,
        ml_data_fresh: bool = True,
        outage_duration_hours: float = 0.0,
        days_to_earnings: Optional[int] = None,
        is_event_risk_blackout: bool = False,
        days_to_ex_dividend: Optional[int] = None,
        iv_pct: Optional[float] = None,
        rvol_20d: Optional[float] = None,
        avg_dollar_volume_20d: Optional[float] = None,
        borrow_available: bool = True,
        has_critical_evidence_veto: bool = False,
        catalyst_path: Optional[str] = None,
        rsi14: Optional[float] = None,
        drawdown_5d_pct: Optional[float] = None,
        valuation_history_score: Optional[float] = None,
        is_value_trap: bool = False,
        model_status: Optional[str] = None,
        run_id: Optional[str] = None,
        intended_order_value: float = 25_000.0,
        execution_costs: Optional[ExecutionCostModel] = None,
        portfolio_equity: Optional[float] = None,
        risk_fraction: Optional[float] = None,
        mandate: Optional[Any] = None,
        candidate_action: Optional[str] = None,
        candidate_type: Optional[str] = None,
        model_decision: Optional[str] = None,
        setup_evidence: Optional[Dict[str, Any]] = None,
        is_extreme_volatility: bool = False,
        raw_macro_score: float = 0.0,
        macro_confidence_context: Optional[Dict[str, Any]] = None,
    ) -> StructuredDecision:
        cand_dec = str(candidate_action or candidate_decision).strip().upper()
        eff_cand_action = cand_dec
        eff_cand_type = str(candidate_type).strip().upper() if candidate_type else None
        eff_model_decision = str(model_decision).strip().upper() if model_decision else None
        eff_setup_evidence = dict(setup_evidence) if setup_evidence else {}

        res = self._evaluate_impl(
            ticker=ticker,
            candidate_decision=cand_dec,
            composite_score=composite_score,
            position_state=position_state,
            current_price=current_price,
            stop_loss=stop_loss,
            target_price=target_price,
            atr=atr,
            pillar_scores=pillar_scores,
            data_completeness=data_completeness,
            market_data_fresh=market_data_fresh,
            ml_data_fresh=ml_data_fresh,
            outage_duration_hours=outage_duration_hours,
            days_to_earnings=days_to_earnings,
            is_event_risk_blackout=is_event_risk_blackout,
            days_to_ex_dividend=days_to_ex_dividend,
            iv_pct=iv_pct,
            rvol_20d=rvol_20d,
            avg_dollar_volume_20d=avg_dollar_volume_20d,
            borrow_available=borrow_available,
            has_critical_evidence_veto=has_critical_evidence_veto,
            catalyst_path=catalyst_path,
            rsi14=rsi14,
            drawdown_5d_pct=drawdown_5d_pct,
            valuation_history_score=valuation_history_score,
            is_value_trap=is_value_trap,
            model_status=model_status,
            run_id=run_id,
            intended_order_value=intended_order_value,
            execution_costs=execution_costs,
            portfolio_equity=portfolio_equity,
            risk_fraction=risk_fraction,
            mandate=mandate,
            candidate_type=eff_cand_type,
            is_extreme_volatility=is_extreme_volatility,
            raw_macro_score=raw_macro_score,
            macro_confidence_context=macro_confidence_context,
        )

        if eff_model_decision:
            res.model_decision = eff_model_decision
        if eff_cand_action:
            res.candidate_action = eff_cand_action
        if eff_cand_type:
            res.candidate_type = eff_cand_type
        if eff_setup_evidence:
            res.setup_evidence = eff_setup_evidence

        if not res.rejection_reasons:
            rejs = [
                r for r in res.reason_codes
                if r not in (
                    StandardReasonCode.BUY_ORDER_CERTIFIED,
                    StandardReasonCode.SHORT_ORDER_CERTIFIED,
                    StandardReasonCode.HOLDING_THESIS_INTACT,
                    StandardReasonCode.PROFIT_TARGET_REACHED,
                )
            ]
            if not rejs and res.decision == "HOLD" and res.candidate_type == "NO_SETUP":
                rejs = [StandardReasonCode.NO_QUALIFIED_SETUP]
            res.rejection_reasons = rejs

        return res

    def _evaluate_impl(
        self,
        ticker: str,
        candidate_decision: str,
        composite_score: Optional[float],
        position_state: str = "FLAT",
        current_price: Optional[float] = None,
        stop_loss: Optional[float] = None,
        target_price: Optional[float] = None,
        atr: Optional[float] = None,
        pillar_scores: Optional[Dict[str, Optional[float]]] = None,
        data_completeness: float = 1.0,
        market_data_fresh: bool = True,
        ml_data_fresh: bool = True,
        outage_duration_hours: float = 0.0,
        days_to_earnings: Optional[int] = None,
        is_event_risk_blackout: bool = False,
        days_to_ex_dividend: Optional[int] = None,
        iv_pct: Optional[float] = None,
        rvol_20d: Optional[float] = None,
        avg_dollar_volume_20d: Optional[float] = None,
        borrow_available: bool = True,
        has_critical_evidence_veto: bool = False,
        catalyst_path: Optional[str] = None,
        rsi14: Optional[float] = None,
        drawdown_5d_pct: Optional[float] = None,
        valuation_history_score: Optional[float] = None,
        is_value_trap: bool = False,
        model_status: Optional[str] = None,
        run_id: Optional[str] = None,
        intended_order_value: float = 25_000.0,
        execution_costs: Optional[ExecutionCostModel] = None,
        portfolio_equity: Optional[float] = None,
        risk_fraction: Optional[float] = None,
        mandate: Optional[Any] = None,
        candidate_type: Optional[str] = None,
        is_extreme_volatility: bool = False,
        raw_macro_score: float = 0.0,
        macro_confidence_context: Optional[Dict[str, Any]] = None,
    ) -> StructuredDecision:
        """
        Evaluates the trade setup across all mandatory compliance gates and derives
        the exact structured decision without free-form natural language.
        """
        run_id_val = run_id or f"run-{uuid.uuid4().hex[:12]}"
        ticker_val = str(ticker).strip().upper()
        cand_dec = str(candidate_decision).strip().upper()

        passed_gates: List[str] = []
        failed_gates: List[str] = []
        reason_codes: List[str] = []
        metrics: Dict[str, Any] = {}

        # ---------------------------------------------------------------------
        # 1. Determine Model Status
        # ---------------------------------------------------------------------
        if model_status:
            eff_model_status = str(model_status).upper()
        elif not ml_data_fresh:
            eff_model_status = ModelScopeStatus.STALE_SCORE.value
        else:
            eff_model_status = ModelScopeStatus.IN_SCOPE.value

        # ---------------------------------------------------------------------
        # 2. Determine Data Quality Status
        # ---------------------------------------------------------------------
        price_val = float(current_price) if (current_price is not None and current_price > 0) else None
        atr_val = float(atr) if (atr is not None and atr > 0) else None

        # Check pillar count
        avail_pillars = 0
        if pillar_scores:
            avail_pillars = sum(1 for v in pillar_scores.values() if v is not None)

        if not market_data_fresh or price_val is None or (atr is not None and atr <= 0):
            data_quality_status = DataQualityStatus.OUTAGE.value
        elif pillar_scores is not None and avail_pillars < getattr(self.policy.data_quality, "min_valid_pillars", 3):
            data_quality_status = DataQualityStatus.INSUFFICIENT_DATA.value
        elif not ml_data_fresh or data_completeness < 1.0 or (pillar_scores is not None and avail_pillars < 5):
            data_quality_status = DataQualityStatus.PARTIAL.value
        else:
            data_quality_status = DataQualityStatus.VALID.value

        pos_str = str(position_state).strip().upper()
        is_open_long = pos_str in ("LONG", "HOLDING", "TRUE", "1")
        is_open_short = pos_str in ("SHORT", "BORROWED")
        is_open_position = is_open_long or is_open_short

        # ---------------------------------------------------------------------
        # STAGE 1: Data Freshness & Fail-Safe Surveillance
        # ---------------------------------------------------------------------
        data_outage = (data_quality_status == DataQualityStatus.OUTAGE.value)
        if data_outage:
            failed_gates.append(StandardGateName.DATA_QUALITY)
            if not is_open_position:
                reason_codes.append(StandardReasonCode.DATA_OUTAGE_BLOCK)
                return StructuredDecision(
                    run_id=run_id_val,
                    ticker=ticker_val,
                    decision="HOLD",
                    composite_score=composite_score,
                    model_status=eff_model_status,
                    passed_gates=passed_gates,
                    failed_gates=failed_gates,
                    data_quality_status=data_quality_status,
                    position_action=PositionAction.NO_ACTION.value,
                    reason_codes=reason_codes,
                    metrics={"outage": True},
                )
            else:
                # Open position fail-safe
                if price_val is not None and stop_loss is not None:
                    if is_open_long and price_val <= stop_loss:
                        failed_gates.append(StandardGateName.STOP_LOSS_SURVEILLANCE)
                        reason_codes.append(StandardReasonCode.DATA_OUTAGE_FAILSAFE_EXIT)
                        return StructuredDecision(
                            run_id=run_id_val,
                            ticker=ticker_val,
                            decision="SELL",
                            composite_score=composite_score,
                            model_status=eff_model_status,
                            passed_gates=passed_gates,
                            failed_gates=failed_gates,
                            data_quality_status=data_quality_status,
                            position_action=PositionAction.CLOSE_LONG.value,
                            reason_codes=reason_codes,
                            metrics={"failsafe_stop": True},
                        )
                    elif is_open_short and price_val >= stop_loss:
                        failed_gates.append(StandardGateName.STOP_LOSS_SURVEILLANCE)
                        reason_codes.append(StandardReasonCode.DATA_OUTAGE_FAILSAFE_EXIT)
                        return StructuredDecision(
                            run_id=run_id_val,
                            ticker=ticker_val,
                            decision="BUY",
                            composite_score=composite_score,
                            model_status=eff_model_status,
                            passed_gates=passed_gates,
                            failed_gates=failed_gates,
                            data_quality_status=data_quality_status,
                            position_action=PositionAction.CLOSE_SHORT.value,
                            reason_codes=reason_codes,
                            metrics={"failsafe_short_stop": True},
                        )
                if outage_duration_hours >= self.policy.data_quality.max_outage_tolerance_hours:
                    reason_codes.append(StandardReasonCode.DATA_OUTAGE_FAILSAFE_EXIT)
                    act = PositionAction.CLOSE_LONG.value if is_open_long else PositionAction.CLOSE_SHORT.value
                    dec = "SELL" if is_open_long else "BUY"
                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision=dec,
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=act,
                        reason_codes=reason_codes,
                        metrics={"outage_hours": outage_duration_hours},
                    )
        else:
            passed_gates.append(StandardGateName.DATA_QUALITY)

        # Check pillar hurdle (>= 3 pillars required for fresh entry)
        if not is_open_position and pillar_scores is not None and avail_pillars < getattr(self.policy.data_quality, "min_valid_pillars", 3):
            failed_gates.append(StandardGateName.INSUFFICIENT_PILLARS)
            reason_codes.append(StandardReasonCode.INSUFFICIENT_PILLARS)
            return StructuredDecision(
                run_id=run_id_val,
                ticker=ticker_val,
                decision="HOLD",
                composite_score=None,
                model_status=eff_model_status,
                passed_gates=passed_gates,
                failed_gates=failed_gates,
                data_quality_status=data_quality_status,
                position_action=PositionAction.NO_ACTION.value,
                reason_codes=reason_codes,
                metrics={"available_pillars": avail_pillars},
            )
        elif pillar_scores is not None and avail_pillars >= getattr(self.policy.data_quality, "min_valid_pillars", 3):
            passed_gates.append(StandardGateName.INSUFFICIENT_PILLARS)

        # ---------------------------------------------------------------------
        # STAGE 2: Mandatory Existing-Position Risk Controls (NEVER OVERRIDABLE)
        # ---------------------------------------------------------------------
        if is_open_position:
            # 1. Stop loss surveillance
            if price_val is not None and stop_loss is not None:
                if is_open_long and price_val <= stop_loss:
                    failed_gates.append(StandardGateName.STOP_LOSS_SURVEILLANCE)
                    reason_codes.append(StandardReasonCode.STOP_LOSS_BREACHED)
                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision="SELL",
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=PositionAction.CLOSE_LONG.value,
                        reason_codes=reason_codes,
                        metrics={"stop_loss": stop_loss, "price": price_val},
                    )
                elif is_open_short and price_val >= stop_loss:
                    failed_gates.append(StandardGateName.STOP_LOSS_SURVEILLANCE)
                    reason_codes.append(StandardReasonCode.SHORT_STOP_BREACHED)
                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision="BUY",
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=PositionAction.CLOSE_SHORT.value,
                        reason_codes=reason_codes,
                        metrics={"short_stop": stop_loss, "price": price_val},
                    )

            # 2. Critical Qualitative Evidence Veto
            if has_critical_evidence_veto:
                reason_codes.append(StandardReasonCode.CRITICAL_EVIDENCE_VETO)
                act = PositionAction.CLOSE_LONG.value if is_open_long else PositionAction.CLOSE_SHORT.value
                dec = "SELL" if is_open_long else "BUY"
                return StructuredDecision(
                    run_id=run_id_val,
                    ticker=ticker_val,
                    decision=dec,
                    composite_score=composite_score,
                    model_status=eff_model_status,
                    passed_gates=passed_gates,
                    failed_gates=failed_gates,
                    data_quality_status=data_quality_status,
                    position_action=act,
                    reason_codes=reason_codes,
                    metrics={"critical_veto": True},
                )

            # 3. Scheduled Binary Earnings Blackout
            if days_to_earnings is not None and days_to_earnings <= self.policy.events.earnings_blackout_sessions:
                failed_gates.append(StandardGateName.EVENT_RISK)
                reason_codes.append(StandardReasonCode.EARNINGS_BLACKOUT_ACTIVE)
                act = PositionAction.CLOSE_LONG.value if is_open_long else PositionAction.CLOSE_SHORT.value
                dec = "SELL" if is_open_long else "BUY"
                return StructuredDecision(
                    run_id=run_id_val,
                    ticker=ticker_val,
                    decision=dec,
                    composite_score=composite_score,
                    model_status=eff_model_status,
                    passed_gates=passed_gates,
                    failed_gates=failed_gates,
                    data_quality_status=data_quality_status,
                    position_action=act,
                    reason_codes=reason_codes,
                    metrics={"days_to_earnings": days_to_earnings},
                )

            # 4. Thesis Collapse
            if composite_score is not None:
                if is_open_long and float(composite_score) < self.policy.holding_guard.catastrophic_composite_floor:
                    failed_gates.append(StandardGateName.HOLDING_THESIS)
                    reason_codes.append(StandardReasonCode.THESIS_COLLAPSED)
                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision="SELL",
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=PositionAction.CLOSE_LONG.value,
                        reason_codes=reason_codes,
                        metrics={"composite_score": composite_score},
                    )
                elif is_open_short and float(composite_score) > 60.0:
                    failed_gates.append(StandardGateName.HOLDING_THESIS)
                    reason_codes.append(StandardReasonCode.THESIS_COLLAPSED)
                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision="BUY",
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=PositionAction.CLOSE_SHORT.value,
                        reason_codes=reason_codes,
                        metrics={"composite_score": composite_score},
                    )

            # Passed mandatory position risk controls
            passed_gates.append(StandardGateName.STOP_LOSS_SURVEILLANCE)

            # Profit target check
            if price_val is not None and target_price is not None:
                if is_open_long and price_val >= target_price:
                    passed_gates.append(StandardGateName.PROFIT_TARGET)
                    reason_codes.append(StandardReasonCode.PROFIT_TARGET_REACHED)
                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision="SELL",
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=PositionAction.CLOSE_LONG.value,
                        reason_codes=reason_codes,
                        metrics={"target_price": target_price, "price": price_val},
                    )
                elif is_open_short and price_val <= target_price:
                    passed_gates.append(StandardGateName.PROFIT_TARGET)
                    reason_codes.append(StandardReasonCode.PROFIT_TARGET_REACHED)
                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision="BUY",
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=PositionAction.CLOSE_SHORT.value,
                        reason_codes=reason_codes,
                        metrics={"short_target": target_price, "price": price_val},
                    )

            # Holding thesis guard on winning long position
            if is_open_long and cand_dec == "SELL":
                is_blackout_e = (
                    days_to_earnings is not None
                    and days_to_earnings <= self.policy.events.earnings_blackout_sessions
                )
                g4 = SellExitSymmetryGate.evaluate(
                    candidate_decision="SELL",
                    is_holding=True,
                    current_price=price_val or 0.0,
                    stop_loss=stop_loss,
                    target_price=target_price,
                    composite_score=composite_score,
                    has_critical_evidence_veto=has_critical_evidence_veto,
                    is_earnings_blackout=is_blackout_e,
                    policy=self.policy,
                )
                if not g4.passed and g4.reason_code == "HOLDING_THESIS_INTACT":
                    passed_gates.append(StandardGateName.HOLDING_THESIS)
                    reason_codes.append(StandardReasonCode.HOLDING_THESIS_INTACT)
                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision="HOLD",
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=PositionAction.NO_ACTION.value,
                        reason_codes=reason_codes,
                        metrics=g4.metrics,
                    )
                else:
                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision="SELL",
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=PositionAction.CLOSE_LONG.value,
                        reason_codes=[g4.reason_code or "DISCRETIONARY_EXIT"],
                        metrics=g4.metrics,
                    )

            # Position maintained
            return StructuredDecision(
                run_id=run_id_val,
                ticker=ticker_val,
                decision="HOLD",
                composite_score=composite_score,
                model_status=eff_model_status,
                passed_gates=passed_gates,
                failed_gates=failed_gates,
                data_quality_status=data_quality_status,
                position_action=PositionAction.NO_ACTION.value,
                reason_codes=[StandardReasonCode.HOLDING_THESIS_INTACT],
                metrics={"position_maintained": True},
            )

        # ---------------------------------------------------------------------
        # STAGE 3: Event, Liquidity, & Noise Restrictions (for Fresh Entries)
        # ---------------------------------------------------------------------
        if cand_dec in ("BUY", "DEEP BUY", "DIP BUY", "SELL"):
            dir_eval = TradeDirection.LONG if cand_dec in ("BUY", "DEEP BUY", "DIP BUY") else TradeDirection.SHORT

            # Check extreme volatility regime against policy crisis ceiling
            extreme_iv_ceiling = float(getattr(self.policy.volatility, "extreme_iv_ceiling", 150.0))
            is_extreme_triggered = (iv_pct is not None and iv_pct > extreme_iv_ceiling) or is_extreme_volatility
            if is_extreme_triggered:
                if getattr(self.policy.volatility, "reject_extreme_regime", True):
                    failed_gates.append(StandardGateName.EVENT_RISK)
                    reason_codes.append(StandardReasonCode.VOLATILITY_REGIME)
                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision="HOLD",
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=PositionAction.NO_ACTION.value,
                        reason_codes=reason_codes,
                        metrics={"is_extreme_volatility": True, "iv_pct": iv_pct},
                    )
                extreme_haircut = float(getattr(self.policy.volatility, "extreme_iv_sizing_haircut", 0.40))
                metrics["is_extreme_volatility"] = True
                metrics["extreme_iv_sizing_haircut"] = extreme_haircut
                if iv_pct is not None:
                    metrics["iv_pct"] = iv_pct

            atr_calc = atr_val or (0.02 * (price_val or 100.0))
            stop_calc = stop_loss if stop_loss is not None else (
                (price_val or 100.0) - 1.5 * atr_calc if dir_eval == TradeDirection.LONG else (price_val or 100.0) + 1.5 * atr_calc
            )

            g3 = VolatilityEventLiquidityGate.evaluate(
                direction=dir_eval,
                price=price_val or 100.0,
                stop_loss=stop_calc,
                atr=atr_calc,
                days_to_earnings=days_to_earnings,
                is_event_risk_blackout=is_event_risk_blackout,
                days_to_ex_dividend=days_to_ex_dividend,
                iv_pct=iv_pct,
                rvol_20d=rvol_20d,
                avg_dollar_volume_20d=avg_dollar_volume_20d,
                intended_order_value=intended_order_value,
                policy=self.policy,
            )

            if not g3.passed:
                short_noise_haircut_ok = (
                    dir_eval == TradeDirection.SHORT
                    and getattr(self.policy.volatility, "short_noise_as_sizing_haircut", False)
                )
                if "NOISE" in (g3.reason_code or "") and (dir_eval == TradeDirection.LONG or short_noise_haircut_ok):
                    # Downgraded from hard veto to position sizing risk dampener
                    metrics["stop_inside_volatility_noise"] = True
                    metrics["noise_sizing_haircut"] = 0.70
                    passed_gates.append(StandardGateName.EVENT_RISK)
                    passed_gates.append(StandardGateName.LIQUIDITY)
                else:
                    if any(k in (g3.reason_code or "") for k in ("BLACKOUT", "EVENT")):
                        gate_id = StandardGateName.EVENT_RISK
                    elif any(k in (g3.reason_code or "") for k in ("RVOL", "VOLUME", "LIQUIDITY", "IMPACT")):
                        gate_id = StandardGateName.LIQUIDITY
                    elif "NOISE" in (g3.reason_code or ""):
                        gate_id = StandardGateName.REWARD_TO_RISK
                    else:
                        gate_id = StandardGateName.DATA_QUALITY
                    failed_gates.append(gate_id)
                    # Map reason code
                    if g3.reason_code == "EARNINGS_BLACKOUT":
                        rc = StandardReasonCode.EARNINGS_BLACKOUT_ACTIVE
                    elif g3.reason_code in ("EVENT_RISK_BLACKOUT", "EVENT_RISK"):
                        rc = StandardReasonCode.EVENT_RISK_BLACKOUT
                    elif g3.reason_code == "EX_DIVIDEND_BLACKOUT":
                        rc = StandardReasonCode.EX_DIVIDEND_BLACKOUT
                    elif g3.reason_code == "STOP_INSIDE_NOISE_ZONE":
                        rc = StandardReasonCode.STOP_INSIDE_VOLATILITY_NOISE
                    elif g3.reason_code in ("LOW_RVOL", "LOW_DOLLAR_VOLUME", "LOW_LIQUIDITY", "LIQUIDITY_INSUFFICIENT"):
                        rc = StandardReasonCode.LIQUIDITY_INSUFFICIENT
                    else:
                        rc = g3.reason_code or "RESTRICTION_ACTIVE"
                    reason_codes.append(rc)

                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision="HOLD",
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=PositionAction.NO_ACTION.value,
                        reason_codes=reason_codes,
                        metrics=g3.metrics,
                    )
            else:
                passed_gates.append(StandardGateName.EVENT_RISK)
                passed_gates.append(StandardGateName.LIQUIDITY)

        # ---------------------------------------------------------------------
        # STAGE 5: Directional Entry Certification
        # ---------------------------------------------------------------------
        if cand_dec in ("BUY", "DEEP BUY", "DIP BUY"):
            effective_catalyst = "DIP_BUY" if cand_dec in ("DEEP BUY", "DIP BUY") else catalyst_path
            # 1. Gate 1: BUY Floor & Value Trap Veto
            if is_value_trap:
                failed_gates.append(StandardGateName.BUY_FLOOR)
                reason_codes.append(StandardReasonCode.VALUE_TRAP_DETECTED)
                return StructuredDecision(
                    run_id=run_id_val,
                    ticker=ticker_val,
                    decision="HOLD",
                    composite_score=composite_score,
                    model_status=eff_model_status,
                    passed_gates=passed_gates,
                    failed_gates=failed_gates,
                    data_quality_status=data_quality_status,
                    position_action=PositionAction.NO_ACTION.value,
                    reason_codes=reason_codes,
                    metrics={"is_value_trap": True, "buy_vetoed": True},
                )

            g1 = BuyFloorGate.evaluate(
                candidate_decision=cand_dec,
                composite_score=composite_score,
                catalyst_path=effective_catalyst,
                rsi14=rsi14,
                drawdown_5d_pct=drawdown_5d_pct,
                valuation_history_score=valuation_history_score,
                is_value_trap=is_value_trap,
                policy=self.policy,
            )
            if not g1.passed:
                failed_gates.append(StandardGateName.BUY_FLOOR)
                if effective_catalyst == "DIP_BUY" and not g1.metrics.get("dip_certified", False):
                    rc = StandardReasonCode.DIP_CRITERIA_FAILED
                elif g1.reason_code == "VALUE_TRAP_CONFIRMED":
                    rc = StandardReasonCode.VALUE_TRAP_DETECTED
                else:
                    rc = StandardReasonCode.SCORE_BELOW_BUY_THRESHOLD
                reason_codes.append(rc)
                return StructuredDecision(
                    run_id=run_id_val,
                    ticker=ticker_val,
                    decision="HOLD",
                    composite_score=composite_score,
                    model_status=eff_model_status,
                    passed_gates=passed_gates,
                    failed_gates=failed_gates,
                    data_quality_status=data_quality_status,
                    position_action=PositionAction.NO_ACTION.value,
                    reason_codes=reason_codes,
                    metrics=g1.metrics,
                )
            passed_gates.append(StandardGateName.BUY_FLOOR)

            # 2. Gate 2: Reward-to-Risk
            if price_val is not None and stop_loss is not None and target_price is not None:
                g2 = RewardToRiskGate.evaluate(
                    direction=TradeDirection.LONG,
                    entry_price=price_val,
                    stop_loss=stop_loss,
                    target_price=target_price,
                    composite_score=composite_score,
                    policy=self.policy,
                    execution_costs=execution_costs,
                )
                if not g2.passed:
                    failed_gates.append(StandardGateName.REWARD_TO_RISK)
                    if g2.reason_code in (
                        "INVALID_PRICE_ORDERING",
                        "INVALID_ORDERING_LONG",
                        "ZERO_OR_NEGATIVE_REWARD",
                        "NON_POSITIVE_PRICE",
                    ):
                        rc = StandardReasonCode.PRICE_ORDERING_INVALID
                    elif g2.reason_code in ("ZERO_OR_NEGATIVE_RISK", "RISK_DENOMINATOR_ZERO"):
                        rc = StandardReasonCode.NEGATIVE_OR_ZERO_RISK
                    elif g2.reason_code in ("NO_STATISTICAL_EDGE", "INSUFFICIENT_STATISTICAL_EDGE"):
                        rc = StandardReasonCode.STATISTICAL_EDGE_INSUFFICIENT
                    else:
                        rc = StandardReasonCode.REWARD_TO_RISK_INSUFFICIENT
                    reason_codes.append(rc)
                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision="HOLD",
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=PositionAction.NO_ACTION.value,
                        reason_codes=reason_codes,
                        metrics=g2.metrics,
                    )
                passed_gates.append(StandardGateName.REWARD_TO_RISK)

            is_certified_dip_buy = bool(g1.metrics.get("dip_certified", False))

            # 3. Gate 5: Gated Confidence
            g5 = GatedConfidenceGate.evaluate(
                candidate_decision="BUY",
                composite_score=composite_score,
                pillar_scores=pillar_scores,
                data_completeness=data_completeness,
                policy=self.policy,
                is_certified_dip_buy=is_certified_dip_buy,
                candidate_type=candidate_type,
                raw_macro_score=raw_macro_score,
                macro_confidence_context=macro_confidence_context,
            )
            if not g5.passed:
                failed_gates.append(StandardGateName.CONFIDENCE_HURDLE)
                reason_codes.append(StandardReasonCode.CONFIDENCE_BELOW_HURDLE)
                return StructuredDecision(
                    run_id=run_id_val,
                    ticker=ticker_val,
                    decision="HOLD",
                    composite_score=composite_score,
                    model_status=eff_model_status,
                    passed_gates=passed_gates,
                    failed_gates=failed_gates,
                    data_quality_status=data_quality_status,
                    position_action=PositionAction.NO_ACTION.value,
                    reason_codes=reason_codes,
                    metrics=g5.metrics,
                )
            passed_gates.append(StandardGateName.CONFIDENCE_HURDLE)

            # ALL GATES PASSED -> LONG ORDER CERTIFIED!
            reason_codes.append(StandardReasonCode.BUY_ORDER_CERTIFIED)
            sizing_metrics: Dict[str, Any] = {}
            if price_val is not None and stop_loss is not None:
                from quant.position_sizing import calculate_risk_based_position_size
                sizing_res = calculate_risk_based_position_size(
                    entry_price=price_val,
                    stop_loss=stop_loss,
                    ticker=ticker_val,
                    direction="LONG",
                    portfolio_equity=portfolio_equity,
                    risk_fraction=risk_fraction,
                    atr=atr,
                    avg_dollar_volume_20d=avg_dollar_volume_20d,
                    composite_score=composite_score,
                    days_to_earnings=days_to_earnings,
                    iv_pct=iv_pct,
                    mandate=mandate,
                    policy=self.policy,
                )
                sizing_metrics = sizing_res.to_dict()

            cert_metrics = {"certified": True, "confidence_details": dict(g5.metrics)}
            if sizing_metrics:
                cert_metrics["position_sizing"] = sizing_metrics

            out_dec = "DEEP BUY" if cand_dec in ("DEEP BUY", "DIP BUY") else "BUY"
            return StructuredDecision(
                run_id=run_id_val,
                ticker=ticker_val,
                decision=out_dec,
                composite_score=composite_score,
                model_status=eff_model_status,
                passed_gates=passed_gates,
                failed_gates=failed_gates,
                data_quality_status=data_quality_status,
                position_action=PositionAction.OPEN_LONG.value,
                reason_codes=reason_codes,
                metrics=cert_metrics,
            )

        elif cand_dec in ("BOOK PROFIT", "TAKE PROFIT", "BOOK_PROFIT", "TAKE_PROFIT"):
            # Profit-Taking / Exit Certification (Step 5.4)
            if not is_open_long:
                return StructuredDecision(
                    run_id=run_id_val,
                    ticker=ticker_val,
                    decision="HOLD",
                    composite_score=composite_score,
                    model_status=eff_model_status,
                    passed_gates=passed_gates,
                    failed_gates=["POSITION_REQUIRED_FOR_PROFIT_TAKING"],
                    data_quality_status=data_quality_status,
                    position_action=PositionAction.NO_ACTION.value,
                    reason_codes=["POSITION_REQUIRED_FOR_PROFIT_TAKING"],
                    rejection_reasons=["Profit taking requires an open long position."],
                    metrics={"profit_taking": False},
                )
            return StructuredDecision(
                run_id=run_id_val,
                ticker=ticker_val,
                decision="BOOK PROFIT",
                composite_score=composite_score,
                model_status=eff_model_status,
                passed_gates=passed_gates,
                failed_gates=[],
                data_quality_status=data_quality_status,
                position_action=PositionAction.TRIM_LONG.value,
                reason_codes=[StandardReasonCode.PROFIT_TARGET_REACHED if (target_price and price_val and price_val >= target_price) else StandardReasonCode.POSITION_MAINTAINED],
                metrics={"profit_taking": True},
            )

        elif cand_dec == "SELL":
            is_certified_ext_sell = (
                candidate_type == "EXTENSION_SELL"
                or catalyst_path == "EXTENSION_SELL"
            )
            # 1. Gate 4: Short Ceiling & Borrow Availability
            g4_s = SellExitSymmetryGate.evaluate(
                candidate_decision="SELL",
                is_holding=False,
                current_price=price_val or 0.0,
                stop_loss=stop_loss,
                target_price=target_price,
                composite_score=composite_score,
                borrow_available=borrow_available,
                policy=self.policy,
                is_certified_extension_sell=is_certified_ext_sell,
            )
            if not g4_s.passed:
                if g4_s.reason_code == "BORROW_UNAVAILABLE":
                    failed_gates.append(StandardGateName.BORROW_AVAILABILITY)
                    rc = StandardReasonCode.BORROW_UNAVAILABLE
                else:
                    failed_gates.append(StandardGateName.SHORT_CEILING)
                    rc = StandardReasonCode.SHORT_CEILING_EXCEEDED
                reason_codes.append(rc)
                return StructuredDecision(
                    run_id=run_id_val,
                    ticker=ticker_val,
                    decision="HOLD",
                    composite_score=composite_score,
                    model_status=eff_model_status,
                    passed_gates=passed_gates,
                    failed_gates=failed_gates,
                    data_quality_status=data_quality_status,
                    position_action=PositionAction.NO_ACTION.value,
                    reason_codes=reason_codes,
                    metrics=g4_s.metrics,
                )
            passed_gates.append(StandardGateName.SHORT_CEILING)
            passed_gates.append(StandardGateName.BORROW_AVAILABILITY)

            # 2. Gate 2: Short Reward-to-Risk
            if price_val is not None and stop_loss is not None and target_price is not None:
                g2_s = RewardToRiskGate.evaluate(
                    direction=TradeDirection.SHORT,
                    entry_price=price_val,
                    stop_loss=stop_loss,
                    target_price=target_price,
                    composite_score=composite_score,
                    policy=self.policy,
                    execution_costs=execution_costs,
                )
                if not g2_s.passed:
                    failed_gates.append(StandardGateName.REWARD_TO_RISK)
                    if g2_s.reason_code in (
                        "INVALID_PRICE_ORDERING",
                        "INVALID_ORDERING_SHORT",
                        "ZERO_OR_NEGATIVE_REWARD",
                        "NON_POSITIVE_PRICE",
                    ):
                        rc = StandardReasonCode.PRICE_ORDERING_INVALID
                    elif g2_s.reason_code in ("ZERO_OR_NEGATIVE_RISK", "RISK_DENOMINATOR_ZERO"):
                        rc = StandardReasonCode.NEGATIVE_OR_ZERO_RISK
                    elif g2_s.reason_code in ("NO_STATISTICAL_EDGE", "INSUFFICIENT_STATISTICAL_EDGE"):
                        rc = StandardReasonCode.STATISTICAL_EDGE_INSUFFICIENT
                    else:
                        rc = StandardReasonCode.REWARD_TO_RISK_INSUFFICIENT
                    reason_codes.append(rc)
                    return StructuredDecision(
                        run_id=run_id_val,
                        ticker=ticker_val,
                        decision="HOLD",
                        composite_score=composite_score,
                        model_status=eff_model_status,
                        passed_gates=passed_gates,
                        failed_gates=failed_gates,
                        data_quality_status=data_quality_status,
                        position_action=PositionAction.NO_ACTION.value,
                        reason_codes=reason_codes,
                        metrics=g2_s.metrics,
                    )
                passed_gates.append(StandardGateName.REWARD_TO_RISK)

            # 3. Gate 5: Gated Confidence
            is_certified_ext_sell = (
                candidate_type == "EXTENSION_SELL"
                or catalyst_path == "EXTENSION_SELL"
            )
            g5_s = GatedConfidenceGate.evaluate(
                candidate_decision="SELL",
                composite_score=composite_score,
                pillar_scores=pillar_scores,
                data_completeness=data_completeness,
                policy=self.policy,
                is_certified_dip_buy=is_certified_ext_sell,
                candidate_type=candidate_type,
                raw_macro_score=raw_macro_score,
                macro_confidence_context=macro_confidence_context,
            )
            if not g5_s.passed:
                failed_gates.append(StandardGateName.CONFIDENCE_HURDLE)
                reason_codes.append(StandardReasonCode.CONFIDENCE_BELOW_HURDLE)
                return StructuredDecision(
                    run_id=run_id_val,
                    ticker=ticker_val,
                    decision="HOLD",
                    composite_score=composite_score,
                    model_status=eff_model_status,
                    passed_gates=passed_gates,
                    failed_gates=failed_gates,
                    data_quality_status=data_quality_status,
                    position_action=PositionAction.NO_ACTION.value,
                    reason_codes=reason_codes,
                    metrics=g5_s.metrics,
                )
            passed_gates.append(StandardGateName.CONFIDENCE_HURDLE)

            # ALL GATES PASSED -> SHORT ORDER CERTIFIED!
            reason_codes.append(StandardReasonCode.SHORT_ORDER_CERTIFIED)
            sizing_metrics_s: Dict[str, Any] = {}
            if price_val is not None and stop_loss is not None:
                from quant.position_sizing import calculate_risk_based_position_size
                sizing_res_s = calculate_risk_based_position_size(
                    entry_price=price_val,
                    stop_loss=stop_loss,
                    ticker=ticker_val,
                    direction="SHORT",
                    portfolio_equity=portfolio_equity,
                    risk_fraction=risk_fraction,
                    atr=atr,
                    avg_dollar_volume_20d=avg_dollar_volume_20d,
                    composite_score=composite_score,
                    iv_pct=iv_pct,
                    mandate=mandate,
                    policy=self.policy,
                )
                sizing_metrics_s = sizing_res_s.to_dict()

            cert_metrics_s = {"certified": True, "confidence_details": dict(g5_s.metrics)}
            if sizing_metrics_s:
                cert_metrics_s["position_sizing"] = sizing_metrics_s

            return StructuredDecision(
                run_id=run_id_val,
                ticker=ticker_val,
                decision="SELL",
                composite_score=composite_score,
                model_status=eff_model_status,
                passed_gates=passed_gates,
                failed_gates=failed_gates,
                data_quality_status=data_quality_status,
                position_action=PositionAction.OPEN_SHORT.value,
                reason_codes=reason_codes,
                metrics=cert_metrics_s,
            )

        # ---------------------------------------------------------------------
        # STAGE 6: Default Fallback
        # ---------------------------------------------------------------------
        reason_codes.append(StandardReasonCode.NO_TRADE_DEFAULT)
        return StructuredDecision(
            run_id=run_id_val,
            ticker=ticker_val,
            decision="HOLD",
            composite_score=composite_score,
            model_status=eff_model_status,
            passed_gates=passed_gates,
            failed_gates=failed_gates,
            data_quality_status=data_quality_status,
            position_action=PositionAction.NO_ACTION.value,
            reason_codes=reason_codes,
            metrics={"default_fallback": True},
        )


def build_structured_decision(
    ticker: str,
    candidate_decision: str,
    composite_score: Optional[float],
    position_state: str = "FLAT",
    current_price: Optional[float] = None,
    stop_loss: Optional[float] = None,
    target_price: Optional[float] = None,
    atr: Optional[float] = None,
    pillar_scores: Optional[Dict[str, Optional[float]]] = None,
    data_completeness: float = 1.0,
    market_data_fresh: bool = True,
    ml_data_fresh: bool = True,
    outage_duration_hours: float = 0.0,
    days_to_earnings: Optional[int] = None,
    is_event_risk_blackout: bool = False,
    days_to_ex_dividend: Optional[int] = None,
    iv_pct: Optional[float] = None,
    rvol_20d: Optional[float] = None,
    avg_dollar_volume_20d: Optional[float] = None,
    borrow_available: bool = True,
    has_critical_evidence_veto: bool = False,
    catalyst_path: Optional[str] = None,
    rsi14: Optional[float] = None,
    drawdown_5d_pct: Optional[float] = None,
    valuation_history_score: Optional[float] = None,
    is_value_trap: bool = False,
    model_status: Optional[str] = None,
    run_id: Optional[str] = None,
    portfolio_equity: Optional[float] = None,
    risk_fraction: Optional[float] = None,
    mandate: Optional[Any] = None,
    policy: Optional[TradingPolicy] = None,
    candidate_action: Optional[str] = None,
    candidate_type: Optional[str] = None,
    model_decision: Optional[str] = None,
    setup_evidence: Optional[Dict[str, Any]] = None,
    is_extreme_volatility: bool = False,
    raw_macro_score: float = 0.0,
    macro_confidence_context: Optional[Dict[str, Any]] = None,
) -> StructuredDecision:
    """Convenience helper to evaluate and build a StructuredDecision."""
    engine = StructuredDecisionEngine(policy)
    return engine.evaluate(
        ticker=ticker,
        candidate_decision=candidate_decision,
        composite_score=composite_score,
        position_state=position_state,
        current_price=current_price,
        stop_loss=stop_loss,
        target_price=target_price,
        atr=atr,
        pillar_scores=pillar_scores,
        data_completeness=data_completeness,
        market_data_fresh=market_data_fresh,
        ml_data_fresh=ml_data_fresh,
        outage_duration_hours=outage_duration_hours,
        days_to_earnings=days_to_earnings,
        is_event_risk_blackout=is_event_risk_blackout,
        days_to_ex_dividend=days_to_ex_dividend,
        iv_pct=iv_pct,
        rvol_20d=rvol_20d,
        avg_dollar_volume_20d=avg_dollar_volume_20d,
        borrow_available=borrow_available,
        has_critical_evidence_veto=has_critical_evidence_veto,
        catalyst_path=catalyst_path,
        rsi14=rsi14,
        drawdown_5d_pct=drawdown_5d_pct,
        valuation_history_score=valuation_history_score,
        is_value_trap=is_value_trap,
        model_status=model_status,
        run_id=run_id,
        portfolio_equity=portfolio_equity,
        risk_fraction=risk_fraction,
        mandate=mandate,
        candidate_action=candidate_action,
        candidate_type=candidate_type,
        model_decision=model_decision,
        setup_evidence=setup_evidence,
        is_extreme_volatility=is_extreme_volatility,
        raw_macro_score=raw_macro_score,
        macro_confidence_context=macro_confidence_context,
    )
