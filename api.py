#!/usr/bin/env python3
"""
AI Trader Mobile Backend REST API
=================================
FastAPI backend providing REST endpoints for mobile applications:
- Live and historical swing trade signals
- Screener of most active / high-volume movers (US & EU gettex/XETRA)
- Background execution of 6-agent AI stock synthesis & master runner
- Model outcome tracking & portfolio risk memos
- ISIN / European symbol resolution
"""

from __future__ import annotations

import os
import sys
import json
import asyncio
import secrets
import threading
import subprocess
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from runtime_limits import apply_cpu_thread_limits

apply_cpu_thread_limits()

from fastapi import FastAPI, BackgroundTasks, Depends, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from db import (
    init_db,
    get_latest_signals,
    get_signal_history,
    get_summary_stats,
    get_outcome_performance_stats,
    get_latest_portfolio_reviews,
    delete_signals_older_than,
    update_signal_outcomes,
    get_connection,
    get_shadow_decisions,
    get_execution_orders,
    get_execution_fills,
    get_execution_events,
    get_latest_kill_switch_state,
    save_kill_switch_state,
    get_evidence_records_for_signal,
    query_evidence_as_of,
)
from dashboard import collect_dashboard_data
from ticker_resolver import resolve_symbol, get_currency_for_symbol
from ml_signal_service import get_ml_context, get_all_ml_scores
from quant.compliance_gates import (
    is_signal_vetoed,
    format_compliance_gate_action,
    format_model_recommendation,
    format_executed_action,
    parse_list_field,
)
from quant.shadow_trading import (
    ShadowTradingEngine,
    ShadowMetricsAnalyzer,
    ShadowPromotionEvaluator,
    ShadowDecisionRecord,
)
from quant.order_execution import (
    GLOBAL_KILL_SWITCH,
    KillSwitchReason,
)


BASE_DIR = Path(__file__).resolve().parent
MAX_TRACKED_JOBS = 100
_LOCAL_CLIENT_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}

# In-memory background task registry & concurrency semaphore
RUNNING_JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()
ANALYSIS_SEMAPHORE = threading.BoundedSemaphore(1)


def _prune_finished_jobs_locked() -> None:
    """Evict oldest finished jobs when RUNNING_JOBS exceeds MAX_TRACKED_JOBS."""
    if len(RUNNING_JOBS) <= MAX_TRACKED_JOBS:
        return
    removable = [
        jid for jid, info in RUNNING_JOBS.items()
        if info.get("status") not in ("queued", "running")
    ]
    for jid in removable:
        if len(RUNNING_JOBS) <= MAX_TRACKED_JOBS:
            break
        RUNNING_JOBS.pop(jid, None)


def require_api_auth(request: Request) -> None:
    """Enforce API token auth on mutating endpoints when configured or called non-locally."""
    expected_key = os.environ.get("AI_TRADER_API_KEY", "").strip()
    provided_key = (request.headers.get("X-API-Key") or "").strip()
    if not provided_key:
        auth_header = (request.headers.get("Authorization") or "").strip()
        if auth_header.lower().startswith("bearer "):
            provided_key = auth_header[7:].strip()

    if expected_key:
        if not provided_key or not secrets.compare_digest(provided_key, expected_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return

    client_host = request.client.host if request.client else ""
    if client_host not in _LOCAL_CLIENT_HOSTS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Non-local mutating API access requires AI_TRADER_API_KEY to be configured.",
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


# Initialize FastAPI app
app = FastAPI(
    title="AI Trader API",
    description="High-performance REST API powering the AI Trader mobile and web applications",
    version="1.0.0",
    lifespan=lifespan,
)

# Restrict CORS origins; credentials disabled if wildcard is explicitly configured
_raw_cors = os.environ.get(
    "AI_TRADER_CORS_ORIGINS",
    "http://localhost:8501,http://127.0.0.1:8501,http://localhost:8081,http://127.0.0.1:8081,http://localhost:19006",
)
ALLOWED_CORS_ORIGINS = [o.strip() for o in _raw_cors.split(",") if o.strip()] or ["http://localhost:8501"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_CORS_ORIGINS,
    allow_credentials=("*" not in ALLOWED_CORS_ORIGINS),
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# Pydantic Request / Response Models
# ==========================================

class AnalyzeRequest(BaseModel):
    symbol: str = Field(..., description="Stock symbol or European ISIN (e.g. NVDA, US67066G1040, NVD.DE)")
    model: str = Field(default="flint", description="AI Model to run (Recursive: Flint (free))")
    is_eu: bool = Field(default=False, description="Flag for European gettex/XETRA tickers")


class MasterRunRequest(BaseModel):
    model: str = Field(default="flint", description="AI Model to run across top active stocks (Recursive: Flint (free))")
    limit: int = Field(default=5, ge=1, le=25, description="Number of top active stocks to analyze")
    dashboard_limit: int = Field(default=10, ge=1, le=50, description="Number of active stocks to screen")
    market: str = Field(default="US", description="Market to scan: 'US' or 'EU'")
    prefer_exchange: str = Field(default="DE", description="Preferred German exchange suffix (e.g. DE, MU)")


class PurgeRequest(BaseModel):
    days: int = Field(default=7, ge=1, le=365, description="Purge signals older than this number of days")


# ==========================================
# Lifecycle & Health Endpoints
# ==========================================

@app.get("/api/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "app": "AI Trader API",
        "version": "1.0.0",
    }


@app.get("/", response_class=HTMLResponse, tags=["Dashboard"])
@app.get("/dashboard", response_class=HTMLResponse, tags=["Dashboard"])
def get_dashboard_html():
    """
    Serves the standalone mobile-optimized HTML dashboard for phone browsers (specifically Brave browser).
    Returns the latest Danelfin daily report or Gloomberb active dashboard.
    """
    base_dir = Path(__file__).resolve().parent
    for fname in ["danelfin_daily_report.html", "dashboard.html"]:
        fpath = base_dir / fname
        if fpath.exists():
            return HTMLResponse(content=fpath.read_text(encoding="utf-8"))
    return HTMLResponse(
        "<h1>AI Trader Dashboard</h1><p>No dashboard generated yet. Run <code>danelfin_daily_runner.py</code> or <code>dashboard.py</code> first.</p>",
        status_code=404,
    )


@app.get("/api/danelfin/quota", tags=["Danelfin"])
def get_danelfin_quota():
    """Returns current Danelfin API monthly usage and quota status."""
    from danelfin_service import DanelfinService
    return DanelfinService().get_usage()


# ==========================================
# Signals & Reporting Endpoints
# ==========================================

@app.get("/api/signals/latest", tags=["Signals"])
def fetch_latest_signals(
    days: Optional[int] = Query(default=7, ge=1, le=365, description="Filter signals within last N days (null for all-time)"),
    decision: Optional[str] = Query(default=None, description="Filter by decision: BUY, SELL, or HOLD"),
    search: Optional[str] = Query(default=None, description="Search ticker symbol or company name"),
    sort_by: Optional[str] = Query(default="date", description="Sort by 'date' (analysis execution timestamp) or 'symbol'"),
    order: Optional[str] = Query(default="desc", description="Sort order: 'desc' (newest first) or 'asc' (oldest first)"),
):
    """Returns the newest signal for each stock within the recency window."""
    days_val = days if isinstance(days, int) else (days.default if hasattr(days, "default") and isinstance(days.default, int) else 7)
    signals = get_latest_signals(max_age_days=days_val)

    # Ensure company_name and formatted recommendation/gate fields are populated
    for s in signals:
        if not s.get("company_name"):
            info = resolve_symbol(s.get("symbol", ""))
            s["company_name"] = info.get("company_name") or s.get("symbol")
        s["model_recommendation"] = format_model_recommendation(s)
        s["compliance_gate_action"] = format_compliance_gate_action(s)
        s["is_vetoed"] = is_signal_vetoed(s)
        s["executed_action"] = format_executed_action(s)
        s["decision_reasoning"] = s.get("decision_reasoning") or s.get("reason") or ""

    # Discard any signals where Danelfin AI score is less than 7
    signals = [
        s for s in signals
        if s.get("danelfin_score") is None or s.get("danelfin_score") >= 7
    ]

    if decision and isinstance(decision, str):
        dec_filter = decision.strip().upper()
        signals = [s for s in signals if s.get("decision") == dec_filter]

    if search and isinstance(search, str):
        q = search.strip().upper()
        signals = [
            s for s in signals
            if q in s.get("symbol", "").upper() or q in (s.get("company_name") or "").upper()
        ]

    # Sort signals
    sort_key = sort_by if isinstance(sort_by, str) else "date"
    order_val = order.lower() if isinstance(order, str) else "desc"
    if sort_key == "date":
        signals.sort(key=lambda s: str(s.get("timestamp") or ""), reverse=(order_val != "asc"))
    elif sort_key == "symbol":
        signals.sort(key=lambda s: str(s.get("symbol") or "").upper(), reverse=(order_val == "desc"))

    return {
        "count": len(signals),
        "days_window": days,
        "signals": signals,
    }


@app.get("/api/signals/summary", tags=["Signals"])
def fetch_summary_metrics(
    days: Optional[int] = Query(default=7, ge=1, le=365, description="Recency window in days for metrics calculation")
):
    """Returns decision counts, HOLD origins, performance, and last run."""
    stats = get_summary_stats(max_age_days=days)
    outcome_stats = get_outcome_performance_stats()

    return {
        "recency_days": days,
        "summary": stats,
        "performance": outcome_stats,
    }


@app.get("/api/signals/history", tags=["Signals"])
def fetch_signal_history(
    symbol: Optional[str] = Query(default=None, description="Filter by ticker symbol"),
    limit: int = Query(default=100, ge=1, le=500, description="Maximum number of historical records"),
):
    """Returns chronologically sorted historical analysis signals."""
    records = get_signal_history(symbol=symbol, limit=limit)
    for r in records:
        r["model_recommendation"] = format_model_recommendation(r)
        r["compliance_gate_action"] = format_compliance_gate_action(r)
        r["is_vetoed"] = is_signal_vetoed(r)
        r["executed_action"] = format_executed_action(r)
        r["decision_reasoning"] = r.get("decision_reasoning") or r.get("reason") or ""
    return {
        "count": len(records),
        "symbol": symbol.strip().upper() if symbol else None,
        "records": records,
    }


@app.get("/api/signals/{signal_id}/evidence", tags=["Signals"])
def fetch_signal_evidence(signal_id: int):
    """Returns all auditable evidence documents ingested for a specific signal ID before LLM analysis."""
    records = get_evidence_records_for_signal(signal_id)
    return {
        "signal_id": signal_id,
        "count": len(records),
        "evidence_records": records,
    }


@app.get("/api/stocks/{ticker}/evidence", tags=["Signals"])
def fetch_stock_evidence(
    ticker: str,
    limit: int = Query(default=12, ge=1, le=50, description="Max evidence documents to return"),
):
    """Returns auditable evidence documents processed for a ticker symbol."""
    from datetime import datetime, timezone
    now_iso = datetime.now(timezone.utc).isoformat()
    records = query_evidence_as_of(ticker.strip().upper(), now_iso, limit=limit)
    return {
        "ticker": ticker.strip().upper(),
        "count": len(records),
        "evidence_records": records,
    }


@app.delete("/api/signals/purge", tags=["Signals"], dependencies=[Depends(require_api_auth)])
def purge_old_signals(req: PurgeRequest):
    """Permanently purges records older than N days from SQLite database."""
    deleted_count = delete_signals_older_than(days=req.days)
    return {
        "purged_records": deleted_count,
        "cutoff_days": req.days,
        "message": f"Successfully purged {deleted_count} signals older than {req.days} days.",
    }


# ==========================================
# Market Screener (Most Traded Movers)
# ==========================================

@app.get("/api/stocks/active", tags=["Market Screener"])
def fetch_active_movers(
    limit: int = Query(default=10, ge=1, le=50, description="Number of active stocks to return"),
    market: str = Query(default="US", description="Market: 'US' or 'EU'"),
    prefer_exchange: str = Query(default="DE", description="German exchange suffix for EU stocks (e.g. DE, MU)"),
):
    """Returns real-time high-volume active stocks and news catalysts."""
    try:
        active = collect_dashboard_data(limit=limit, market=market.upper(), prefer_exchange=prefer_exchange.upper())
        return {
            "market": market.upper(),
            "count": len(active),
            "stocks": active,
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to fetch market mover data: {str(e)}",
        )


# ==========================================
# Ticker & ISIN Resolver
# ==========================================

@app.get("/api/resolve", tags=["Market Screener"])
def resolve_ticker(
    query: str = Query(..., description="ISIN, WKN, or ticker symbol (e.g. US67066G1040, NVD.DE, AAPL, MU)"),
    prefer_exchange: str = Query(default="AUTO", description="Preferred exchange (AUTO, DE, MU, US)"),
    force_european: bool = Query(default=False, description="Map US tickers to German gettex/XETRA equivalents"),
):
    """Resolves ISIN or ticker to exchange symbol and currency."""
    info = resolve_symbol(query, prefer_exchange=prefer_exchange, force_european=force_european)
    curr_code, curr_sym = get_currency_for_symbol(info["symbol"])
    return {
        "query": query,
        "resolved_symbol": info["symbol"],
        "company_name": info.get("company_name", info["symbol"]),
        "currency_code": curr_code,
        "currency_symbol": curr_sym,
        "exchange": info.get("exchange", "Unknown"),
        "isin": info.get("isin"),
    }


# ==========================================
# Background Execution (AI Analysis & Master)
# ==========================================

def _run_single_analysis_job(job_id: str, symbol: str, model: str, is_eu: bool):
    """Worker task executing main.py in a serialized background subprocess."""
    with ANALYSIS_SEMAPHORE:
        with JOBS_LOCK:
            if job_id not in RUNNING_JOBS:
                return
            RUNNING_JOBS[job_id]["status"] = "running"
            RUNNING_JOBS[job_id]["started_at"] = datetime.now(timezone.utc).isoformat()

        effective_model = model or "flint"

        main_script = BASE_DIR / "main.py"
        cmd = [sys.executable, str(main_script), effective_model, symbol]
        if is_eu:
            cmd.append("--eu")

        try:
            proc = subprocess.run(cmd, cwd=str(BASE_DIR), capture_output=True, text=True, timeout=300)
            with JOBS_LOCK:
                RUNNING_JOBS[job_id]["exit_code"] = proc.returncode
                RUNNING_JOBS[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
                if proc.returncode == 0:
                    if "No analysis results generated." in (proc.stdout or ""):
                        RUNNING_JOBS[job_id]["status"] = "failed"
                        RUNNING_JOBS[job_id]["error"] = f"No analysis results generated for {symbol}. Insufficient price data or ticker not found."
                    else:
                        RUNNING_JOBS[job_id]["status"] = "completed"
                else:
                    RUNNING_JOBS[job_id]["status"] = "failed"
                    RUNNING_JOBS[job_id]["error"] = proc.stderr[-1000:] if proc.stderr else proc.stdout[-1000:]
        except subprocess.TimeoutExpired:
            with JOBS_LOCK:
                RUNNING_JOBS[job_id]["status"] = "timeout"
                RUNNING_JOBS[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
                RUNNING_JOBS[job_id]["error"] = "Analysis exceeded timeout limit (300s)."
        except Exception as e:
            with JOBS_LOCK:
                RUNNING_JOBS[job_id]["status"] = "error"
                RUNNING_JOBS[job_id]["completed_at"] = datetime.now(timezone.utc).isoformat()
                RUNNING_JOBS[job_id]["error"] = str(e)


@app.post("/api/analyze", tags=["Execution"], dependencies=[Depends(require_api_auth)])
def trigger_analysis(req: AnalyzeRequest, background_tasks: BackgroundTasks):
    """Triggers a 6-agent AI analysis on a specific stock symbol or ISIN."""
    clean_sym = req.symbol.strip().upper()
    # If explicitly EU or an ISIN / WKN format, resolve to German ticker
    if req.is_eu or len(clean_sym) == 12 or clean_sym.endswith(".DE") or clean_sym.endswith(".MU"):
        resolved = resolve_symbol(clean_sym, prefer_exchange="DE", force_european=True)
        target_symbol = resolved["symbol"]
    else:
        resolved = resolve_symbol(clean_sym, prefer_exchange="AUTO", force_european=False)
        target_symbol = resolved["symbol"]

    req_model = req.model if req.model else "flint"

    with JOBS_LOCK:
        for existing in RUNNING_JOBS.values():
            if (
                existing.get("target_symbol") == target_symbol
                and existing.get("model") == req_model
                and existing.get("status") in ("queued", "running")
            ):
                return {
                    "job_id": existing["job_id"],
                    "target_symbol": target_symbol,
                    "model": existing.get("model", req_model),
                    "status": existing["status"],
                    "deduplicated": True,
                    "message": f"Analysis already {existing['status']} for '{target_symbol}'.",
                }

        _prune_finished_jobs_locked()
        job_id = f"job_{target_symbol}_{int(datetime.now(timezone.utc).timestamp())}_{secrets.token_hex(3)}"
        RUNNING_JOBS[job_id] = {
            "job_id": job_id,
            "target_symbol": target_symbol,
            "model": req_model,
            "status": "queued",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

    background_tasks.add_task(
        _run_single_analysis_job,
        job_id=job_id,
        symbol=target_symbol,
        model=req_model,
        is_eu=req.is_eu,
    )

    return {
        "job_id": job_id,
        "target_symbol": target_symbol,
        "model": req_model,
        "status": "queued",
        "message": f"Queued 6-agent analysis for '{target_symbol}' using model '{req_model}'.",
    }


@app.get("/api/jobs/{job_id}", tags=["Execution"])
def get_job_status(job_id: str):
    """Checks the status of an ongoing or completed background job."""
    if job_id not in RUNNING_JOBS:
        raise HTTPException(status_code=404, detail="Job ID not found")
    return RUNNING_JOBS[job_id]


# ==========================================
# Standalone Machine Learning Alpha Pipeline
# ==========================================

@app.get("/api/ml/context/{symbol}", tags=["Machine Learning"])
def fetch_ml_context(symbol: str):
    """Returns standalone point-in-time ML pipeline alpha prediction for a given symbol."""
    clean_sym = symbol.strip().upper().split(".")[0]
    ctx = get_ml_context(clean_sym)
    if not ctx or not ctx.get("in_scope", True):
        return {
            "available": False,
            "in_scope": False,
            "symbol": clean_sym,
            "model_status": ctx.get("model_status", "OUT_OF_SCOPE") if ctx else "UNAVAILABLE",
            "message": ctx.get("message") if ctx else f"'{clean_sym}' is outside the active ML model universe.",
            "data": None,
            "out_of_scope_context": ctx,
        }
    return {
        "available": True,
        "in_scope": True,
        "symbol": clean_sym,
        "data": ctx,
    }


@app.get("/api/ml/leaderboard", tags=["Machine Learning"])
def fetch_ml_leaderboard(
    limit: int = Query(default=10, ge=1, le=50, description="Number of top and bottom picks")
):
    """Returns top and bottom S&P 500 ML model picks from the standalone XGBoost pipeline."""
    scores = get_all_ml_scores()
    if not scores:
        return {
            "count": 0,
            "universe_size": 0,
            "top_picks": [],
            "bottom_picks": [],
        }
    return {
        "count": len(scores),
        "universe_size": len(scores),
        "top_picks": scores[:limit],
        "bottom_picks": scores[-limit:],
    }


# ==========================================
# Outcome Evaluation & Portfolio Reviews
# ==========================================

@app.post("/api/outcomes/evaluate", tags=["Evaluation"], dependencies=[Depends(require_api_auth)])
def evaluate_outcomes():
    """Evaluates pending forward trade outcomes against actual historical market price action."""
    evaluated_count = update_signal_outcomes()
    performance = get_outcome_performance_stats()
    return {
        "evaluated_count": evaluated_count,
        "performance": performance,
    }


@app.get("/api/portfolio/reviews", tags=["Evaluation"])
def fetch_portfolio_reviews(
    limit: int = Query(default=10, ge=1, le=50, description="Max reviews to return")
):
    """Returns stored investment-committee risk memos."""
    reviews = get_latest_portfolio_reviews(limit=limit)
    formatted = []
    for r in reviews:
        try:
            rev_dict = json.loads(r.get("review_json") or "{}")
        except Exception:
            rev_dict = {}
        formatted.append({
            "id": r.get("id"),
            "timestamp": r.get("timestamp"),
            "model_used": r.get("model_used"),
            "review": rev_dict,
        })
    return {
        "count": len(formatted),
        "reviews": formatted,
    }


# ==========================================
# Shadow Trading & Execution Endpoints (Steps 7.3 & 8)
# ==========================================

class KillSwitchTripRequest(BaseModel):
    reason: str = Field(default="MANUAL_OPERATOR_TRIP", description="Reason for tripping kill switch")
    operator: str = Field(default="MobileClient", description="Operator identity or system tag")


@app.get("/api/shadow/decisions", tags=["Shadow Trading"])
def fetch_shadow_decisions(
    session_id: Optional[str] = Query(default=None, description="Filter by session ID"),
    ticker: Optional[str] = Query(default=None, description="Filter by ticker symbol"),
    limit: int = Query(default=50, ge=1, le=500, description="Max records to return"),
):
    """Returns Point-in-Time shadow trading decision audit records."""
    records = get_shadow_decisions(session_id=session_id, ticker=ticker, limit=limit)
    return {
        "count": len(records),
        "session_id": session_id,
        "ticker": ticker.upper() if ticker else None,
        "decisions": records,
    }


@app.get("/api/shadow/metrics", tags=["Shadow Trading"])
def fetch_shadow_metrics(
    session_id: Optional[str] = Query(default=None, description="Filter by session ID"),
    limit: int = Query(default=100, ge=1, le=500, description="Number of recent shadow records to analyze"),
):
    """Computes the 8 formal shadow trading measurements and promotion scorecard."""
    raw_records = get_shadow_decisions(session_id=session_id, limit=limit)
    if not raw_records:
        return {
            "status": "NO_DATA",
            "message": "No shadow trading records found. Run shadow_trader.py to accumulate observations.",
            "metrics": None,
            "promotion_decision": None,
        }

    record_objs = []
    for r in raw_records:
        rec = ShadowDecisionRecord(
            session_id=r.get("session_id", ""),
            run_id=r.get("run_id", ""),
            ticker=r.get("ticker", ""),
            timestamp=r.get("timestamp", ""),
            decision=r.get("decision", "HOLD"),
            position_action=r.get("position_action", "NO_ACTION"),
            composite_score=r.get("composite_score"),
            signal_strength=r.get("signal_strength"),
            ml_score=r.get("ml_score"),
            ml_predicted_return=r.get("ml_predicted_return"),
            entry_price=r.get("entry_price"),
            suggested_stop_loss=r.get("suggested_stop_loss"),
            suggested_target_price=r.get("suggested_target_price"),
            passed_gates=parse_list_field(r.get("passed_gates")),
            failed_gates=parse_list_field(r.get("failed_gates")),
            reason_codes=parse_list_field(r.get("reason_codes")),
            proposed_shares=r.get("proposed_shares", 0),
            binding_constraint=r.get("binding_constraint"),
            is_order_proposed=bool(r.get("is_order_proposed")),
            simulated_order_id=r.get("simulated_order_id"),
            simulated_fill_price=r.get("simulated_fill_price"),
            simulated_slippage_bps=r.get("simulated_slippage_bps"),
            simulated_commission=r.get("simulated_commission"),
            simulated_status=r.get("simulated_status"),
            realized_forward_return_pct=r.get("realized_forward_return_pct"),
            realized_net_return_pct=r.get("realized_net_return_pct"),
            is_fresh=bool(r.get("is_fresh", True)),
            decision_latency_seconds=r.get("decision_latency_seconds", 0.001),
            quote_age_seconds=r.get("quote_age_seconds", 0.0),
            input_snapshot=r.get("input_snapshot_json") or {},
            component_outputs=r.get("component_outputs_json") or {},
        )
        record_objs.append(rec)

    analyzer = ShadowMetricsAnalyzer()
    report = analyzer.analyze_session(records=record_objs, session_id=session_id or "RECENT_AGGREGATE")
    evaluator = ShadowPromotionEvaluator()
    promo = evaluator.evaluate(report)

    return {
        "status": "SUCCESS",
        "total_analyzed": len(record_objs),
        "metrics": report.to_dict(),
        "promotion_decision": promo.to_dict(),
    }


@app.get("/api/execution/orders", tags=["Execution"])
def fetch_execution_orders(
    ticker: Optional[str] = Query(default=None, description="Filter by ticker"),
    status: Optional[str] = Query(default=None, description="Filter by order status"),
    limit: int = Query(default=50, ge=1, le=500, description="Max orders to return"),
):
    """Returns execution ledger order history and fills."""
    orders = get_execution_orders(ticker=ticker, status=status, limit=limit)
    return {
        "count": len(orders),
        "orders": orders,
    }


@app.get("/api/execution/kill-switch", tags=["Execution"])
def get_kill_switch_state():
    """Returns current operational kill switch state."""
    GLOBAL_KILL_SWITCH.sync_from_db()
    status_dict = GLOBAL_KILL_SWITCH.get_status()
    db_state = get_latest_kill_switch_state()
    return {
        "is_tripped": status_dict["is_tripped"],
        "reason": status_dict["trip_reason"] or (db_state.get("reason") if db_state else None),
        "tripped_at": status_dict["trip_timestamp"] or (db_state.get("timestamp") if db_state else None),
        "details": status_dict["trip_details"] or (db_state.get("details") if db_state else ""),
        "actor": status_dict["tripped_by"] or (db_state.get("actor") if db_state else "SYSTEM"),
    }


@app.post("/api/execution/kill-switch/trip", tags=["Execution"], dependencies=[Depends(require_api_auth)])
def trip_kill_switch(req: KillSwitchTripRequest):
    """Trips the operational kill switch to freeze all new trade risk."""
    reason_enum = KillSwitchReason.MANUAL_OPERATOR_TRIP
    try:
        reason_enum = KillSwitchReason(req.reason)
    except ValueError:
        pass
    GLOBAL_KILL_SWITCH.trip(reason=reason_enum, details=f"Tripped via API: {req.reason}", actor=req.operator)
    return {
        "status": "TRIPPED",
        "is_tripped": True,
        "reason": GLOBAL_KILL_SWITCH.trip_reason.value if GLOBAL_KILL_SWITCH.trip_reason else "MANUAL_OPERATOR_TRIP",
        "tripped_at": GLOBAL_KILL_SWITCH.trip_timestamp,
    }


@app.post("/api/execution/kill-switch/reset", tags=["Execution"], dependencies=[Depends(require_api_auth)])
def reset_kill_switch(operator: str = Query(default="MobileClient"), reason: str = Query(default="Manual operator reset")):
    """Resets the operational kill switch to allow trading."""
    GLOBAL_KILL_SWITCH.reset(actor=operator, reason=reason)
    return {
        "status": "ACTIVE",
        "is_tripped": False,
        "reset_by": operator,
    }


# ==========================================
# Monte Carlo Simulation Endpoints
# ==========================================

@app.get("/api/risk/monte-carlo", tags=["Risk Management"])
def run_monte_carlo_endpoint(
    simulations: int = Query(default=5000, ge=500, le=25000, description="Number of bootstrap simulations"),
    horizon_trades: int = Query(default=100, ge=10, le=500, description="Forward trade sequence length"),
    risk_pct: float = Query(default=1.0, ge=0.1, le=5.0, description="Risk budget fraction per trade (r %)"),
    apply_dampening: bool = Query(default=True, description="Enable 5% de-risking and 10% circuit breaker regime dampening"),
    gap_prob: float = Query(default=0.0, ge=0.0, le=0.20, description="Stress test overnight gap probability"),
):
    """
    Executes vectorized Monte Carlo simulation to evaluate drawdown percentiles,
    circuit breaker breach probability, and expected equity curves.
    """
    from quant.monte_carlo import MonteCarloSimulator, MonteCarloConfig

    cfg = MonteCarloConfig(
        n_simulations=simulations,
        horizon_trades=horizon_trades,
        risk_per_trade_pct=risk_pct,
        apply_regime_dampening=apply_dampening,
        overnight_gap_prob=gap_prob,
    )
    sim = MonteCarloSimulator()
    results = sim.run_simulation(config=cfg)
    return {
        "status": "SUCCESS",
        "results": results.to_dict(),
    }


if __name__ == "__main__":

    import uvicorn
    reload_enabled = os.getenv("API_RELOAD", "").strip().lower() in ("1", "true", "yes")
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=reload_enabled)
