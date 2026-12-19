import os
import json
import re
import time
import requests
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_READ_TIMEOUT = int(os.getenv("OPENROUTER_READ_TIMEOUT", "90"))
OPENROUTER_CONNECT_TIMEOUT = int(os.getenv("OPENROUTER_CONNECT_TIMEOUT", "30"))
OPENROUTER_PER_MODEL_TIMEOUT = int(os.getenv("OPENROUTER_PER_MODEL_TIMEOUT", "180"))
OPENROUTER_FIRST_TOKEN_TIMEOUT = int(os.getenv("OPENROUTER_FIRST_TOKEN_TIMEOUT", "90"))
OPENROUTER_TOTAL_TIMEOUT = int(os.getenv("OPENROUTER_TOTAL_TIMEOUT", "600"))
OPENROUTER_PROGRESS_INTERVAL = int(os.getenv("OPENROUTER_PROGRESS_INTERVAL", "15"))

NVIDIA_READ_TIMEOUT = int(os.getenv("NVIDIA_READ_TIMEOUT", "300"))
NVIDIA_CONNECT_TIMEOUT = int(os.getenv("NVIDIA_CONNECT_TIMEOUT", "30"))
NVIDIA_TOTAL_TIMEOUT = int(os.getenv("NVIDIA_TOTAL_TIMEOUT", "600"))
NVIDIA_PROGRESS_INTERVAL = int(os.getenv("NVIDIA_PROGRESS_INTERVAL", "15"))


class TimeBudgetExceeded(RuntimeError):
    """A streamed response outlived the total wall-clock budget."""


def _collect_sse_content(response, label, deadline, progress_interval, total_budget) -> str:
    parts = []
    started = time.monotonic()
    last_report = started
    token_count = 0
    first_token_timeout = OPENROUTER_FIRST_TOKEN_TIMEOUT

    for raw_line in response.iter_lines():
        now = time.monotonic()
        if now > deadline:
            raise TimeBudgetExceeded(
                f"{label} exceeded the {total_budget}s budget"
            )
        if token_count == 0 and first_token_timeout > 0 and (now - started) >= first_token_timeout:
            raise TimeBudgetExceeded(
                f"{label} stalled with 0 content tokens for {first_token_timeout}s"
            )
        if now - last_report >= progress_interval:
            last_report = now
            print(f"[llm_service] {label} still generating: {now - started:.0f}s elapsed, "
                  f"~{token_count} content tokens received")
        if not raw_line:
            continue
        line = raw_line.decode("utf-8", "ignore") if isinstance(raw_line, bytes) else raw_line
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except ValueError:
            continue
        for choice in chunk.get("choices") or []:
            piece = (choice.get("delta") or {}).get("content") or ""
            if piece:
                parts.append(piece)
                token_count += 1
            if choice.get("finish_reason"):
                return "".join(parts)
    return "".join(parts)


MODEL_REGISTRY = {
    # Recursive: Flint Latest (free) via OpenRouter (Primary / Default)
    "flint": {
        "provider": "openrouter",
        "model": "~recursive/flint-latest:free",
        "fallbacks": [
            "openrouter/free",
            "xingchen-agi/xing4.0-29b-a4b:free",
            "liquid/lfm-2.5-2.6b:free",
        ],
        "label": "Recursive: Flint Latest (free) (~recursive/flint-latest:free)",
    },
    "~recursive/flint-latest:free": {
        "provider": "openrouter",
        "model": "~recursive/flint-latest:free",
        "fallbacks": [
            "openrouter/free",
            "xingchen-agi/xing4.0-29b-a4b:free",
            "liquid/lfm-2.5-2.6b:free",
        ],
        "label": "Recursive: Flint Latest (free) (~recursive/flint-latest:free)",
    },

    # OpenRouter Free Models Auto-Router (Optional Provider)
    "openrouter/free": {
        "provider": "openrouter",
        "model": "openrouter/free",
        "fallbacks": [
            "~recursive/flint-latest:free",
            "xingchen-agi/xing4.0-29b-a4b:free",
            "liquid/lfm-2.5-2.6b:free",
        ],
        "label": "OpenRouter Free (Auto-routed, free)",
    },
    "free": {
        "provider": "openrouter",
        "model": "openrouter/free",
        "fallbacks": [
            "~recursive/flint-latest:free",
            "xingchen-agi/xing4.0-29b-a4b:free",
            "liquid/lfm-2.5-2.6b:free",
        ],
        "label": "OpenRouter Free (Auto-routed, free)",
    },
    "openrouter": {
        "provider": "openrouter",
        "model": "openrouter/free",
        "fallbacks": [
            "~recursive/flint-latest:free",
            "xingchen-agi/xing4.0-29b-a4b:free",
            "liquid/lfm-2.5-2.6b:free",
        ],
        "label": "OpenRouter Free (Auto-routed, free)",
    },
    "xingchen": {
        "provider": "openrouter",
        "model": "openrouter/free",
        "fallbacks": [
            "~recursive/flint-latest:free",
            "xingchen-agi/xing4.0-29b-a4b:free",
            "liquid/lfm-2.5-2.6b:free",
        ],
        "label": "OpenRouter Free (Auto-routed, free)",
    },
    "xingchen-agi/xing4.0-29b-a4b:free": {
        "provider": "openrouter",
        "model": "openrouter/free",
        "fallbacks": [
            "~recursive/flint-latest:free",
            "xingchen-agi/xing4.0-29b-a4b:free",
            "liquid/lfm-2.5-2.6b:free",
        ],
        "label": "OpenRouter Free (Auto-routed, free)",
    },

    # LiquidAI: d1.3-ultra via OpenRouter Decisions API (/api/alpha/decisions)
    "liquid/d1.3-ultra": {
        "provider": "openrouter_decisions",
        "model": "liquid/d1.3-ultra",
        "fallbacks": [
            "~liquid/d1-ultra-latest",
            "liquid/d1.2-ultra",
        ],
        "label": "LiquidAI: d1.3-ultra (liquid/d1.3-ultra)",
    },
}


def clean_think_tags(text: str) -> str:
    """
    Strips reasoning tokens from reasoning models before JSON parsing:
    - XML-style <think>...</think> blocks
    - model-specific " thinking ... response " markers
    and removes markdown code fence blocks if present.
    """
    if not text:
        return ""
    cleaned = re.sub(r'<think(?:ing)?>.*?</think(?:ing)?>', '', text, flags=re.DOTALL)
    cleaned = re.sub(r' thinking.*? response', '', cleaned, flags=re.DOTALL)
    cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r'\s*```$', '', cleaned, flags=re.MULTILINE)
    return cleaned.strip()


def extract_json(text: str):
    """
    Safely parses JSON from an LLM response string.
    Strips markdown code fences, think tags, leading/trailing commentary,
    handles unescaped control characters, missing commas, unescaped quotes,
    trailing commas, and extra trailing data.
    """
    if not text or not str(text).strip():
        raise ValueError("Empty response string from LLM")

    cleaned = clean_think_tags(text)

    # Attempt 1: Standard json.loads
    try:
        return json.loads(cleaned, strict=False)
    except Exception:
        pass

    # Attempt 2: Use json_repair library if available
    try:
        from json_repair import repair_json
        parsed = repair_json(cleaned, return_objects=True)
        if parsed:
            return parsed
    except Exception:
        pass

    start_brace = cleaned.find("{")
    start_bracket = cleaned.find("[")

    if start_brace == -1 and start_bracket == -1:
        raise ValueError(f"No JSON object or array found in response: {cleaned[:100]}")

    if start_brace != -1 and (start_bracket == -1 or start_brace < start_bracket):
        start_idx = start_brace
    else:
        start_idx = start_bracket

    end_brace = cleaned.rfind("}")
    end_bracket = cleaned.rfind("]")
    end_idx = max(end_brace, end_bracket)

    if end_idx > start_idx:
        json_candidate = cleaned[start_idx:end_idx + 1]
        try:
            return json.loads(json_candidate, strict=False)
        except Exception:
            pass

        # Attempt to repair missing commas and trailing commas
        fixed_candidate = re.sub(r'("(?:[^"\\]|\\.)*"|\d+(?:\.\d+)?|true|false|null)\s*\n\s*(")', r'\1,\n\2', json_candidate)
        fixed_candidate = re.sub(r',\s*([\}\]])', r'\1', fixed_candidate)
        try:
            return json.loads(fixed_candidate, strict=False)
        except Exception:
            pass

        try:
            from json_repair import repair_json
            parsed = repair_json(json_candidate, return_objects=True)
            if parsed:
                return parsed
        except Exception:
            pass

    try:
        decoder = json.JSONDecoder(strict=False)
        obj, _ = decoder.raw_decode(cleaned[start_idx:])
        return obj
    except Exception as e:
        raise e


def normalize_model_key(model_choice: str) -> str:
    if not model_choice:
        return "flint"
    key = str(model_choice).strip().lower()
    if key in [
        "flint", "flint-latest", "~recursive/flint-latest:free", "recursive/flint-latest:free",
        "https://openrouter.ai/~recursive/flint-latest:free",
        "flint-v1.0", "recursive/flint-v1.0:free", "recursive", "flint-free", "default"
    ]:
        return "flint"
    if key in [
        "claude-haiku-5-5", "claude-5-5-haiku", "claude-haiku",
        "haiku", "haike", "haiku-5.5", "haike-5.5",
        "claude", "anthropic"
    ]:
        return "flint"
    if key in [
        "openrouter/free", "free", "openrouter", "auto", "or",
        "xingchen", "xing", "xing4", "xingchen-agi/xing4.0-29b-a4b:free",
        "ultra", "kimi", "ling", "nemotron", "gemini", "qwen", "minimax", "minimax-m3", "m3",
        "bunny", "space-bunny", "space-bunny-alpha", "sb", "stealth/space-bunny-alpha"
    ]:
        return "openrouter/free"
    if key in [
        "liquid/d1.3-ultra", "d1.3-ultra", "d1.3", "liquid-ultra", "liquid",
        "https://openrouter.ai/liquid/d1.3-ultra",
    ]:
        return "liquid/d1.3-ultra"
    if key in MODEL_REGISTRY:
        return key
    # Default to Recursive: Flint Latest (free)
    return "flint"


def get_model_label(model_choice: str) -> str:
    key = normalize_model_key(model_choice)
    if key in MODEL_REGISTRY:
        return MODEL_REGISTRY[key]["label"]
    return "Recursive: Flint Latest (free) (~recursive/flint-latest:free)"


def uses_compact_prompt_profile(model_choice: str) -> bool:
    if not model_choice:
        return False
    return str(model_choice).strip().lower() in ["qwen", "llamacpp", "qwen-llamacpp"]


def _query_openrouter(
    config: dict,
    system_instruction: str,
    user_prompt: str,
    temperature: float = None,
    reasoning_effort: str = None,
) -> str:
    """Executes an LLM chat query using OpenRouter Free auto-routing."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable is not set in .env")

    eff_temp = float(temperature) if temperature is not None else float(os.getenv("LLM_TEMPERATURE", "0.2"))
    eff_effort = (str(reasoning_effort) if reasoning_effort is not None
                  else config.get("default_reasoning_effort"))

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/bhavinthakkar/ai_trader_gemini",
        "X-Title": "AI Trader Gemini"
    }

    candidates = [config["model"]] + config.get("fallbacks", [])
    last_error = None
    chain_deadline = time.monotonic() + OPENROUTER_TOTAL_TIMEOUT

    for candidate_model in candidates:
        if time.monotonic() > chain_deadline:
            print(f"[llm_service] OpenRouter total budget of {OPENROUTER_TOTAL_TIMEOUT}s exhausted; "
                  f"not attempting '{candidate_model}'.")
            break

        payload = {
            "model": candidate_model,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": eff_temp,
            "response_format": {"type": "json_object"},
            "stream": True
        }
        if eff_effort:
            payload["reasoning_effort"] = eff_effort
        for attempt in range(2):
            try:
                response = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=(OPENROUTER_CONNECT_TIMEOUT, OPENROUTER_READ_TIMEOUT),
                    stream=True
                )
                if response.status_code == 200:
                    model_budget = min(OPENROUTER_PER_MODEL_TIMEOUT, max(1, int(chain_deadline - time.monotonic())))
                    model_deadline = min(chain_deadline, time.monotonic() + OPENROUTER_PER_MODEL_TIMEOUT)
                    cleaned = clean_think_tags(_collect_sse_content(
                        response, candidate_model, model_deadline,
                        OPENROUTER_PROGRESS_INTERVAL, model_budget))
                    try:
                        _ = extract_json(cleaned)
                        return cleaned
                    except Exception as parse_err:
                        print(f"[llm_service] OpenRouter model '{candidate_model}' returned "
                              f"non-JSON/invalid output ({parse_err}). Trying fallback...")
                        last_error = parse_err
                        break
                elif response.status_code == 429:
                    if attempt == 0:
                        print(f"[llm_service] OpenRouter model '{candidate_model}' rate limited (429). Retrying in 2s...")
                        time.sleep(2)
                        continue
                    else:
                        print(f"[llm_service] OpenRouter model {candidate_model} returned 429: {response.text[:200]}. Trying fallback...")
                        last_error = RuntimeError(f"OpenRouter call failed (429): {response.text}")
                        break
                elif response.status_code in [502, 503, 504]:
                    if attempt == 0:
                        print(f"[llm_service] OpenRouter model '{candidate_model}' returned {response.status_code}. Retrying in 2s...")
                        time.sleep(2)
                        continue
                    else:
                        print(f"[llm_service] OpenRouter model {candidate_model} returned {response.status_code}. Trying fallback...")
                        last_error = RuntimeError(f"OpenRouter call failed ({response.status_code}): {response.text}")
                        break
                else:
                    print(f"[llm_service] OpenRouter model {candidate_model} returned {response.status_code}. Trying fallback...")
                    last_error = RuntimeError(f"OpenRouter API call failed ({response.status_code}): {response.text}")
                    break
            except TimeBudgetExceeded as e:
                last_error = e
                print(f"[llm_service] OpenRouter model {candidate_model} hit the "
                      f"{OPENROUTER_TOTAL_TIMEOUT}s total budget. Trying fallback...")
                break
            except requests.exceptions.RequestException as e:
                last_error = e
                print(f"[llm_service] OpenRouter connection error with {candidate_model}: {e}. Trying fallback...")
                break

    if last_error:
        raise last_error
    raise RuntimeError("OpenRouter query failed across all candidate models.")


OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"


def _build_trading_decision_questions() -> dict:
    """Build typed Decisions API questions aligned with the 20-session trading contract."""
    return {
        "decision": {
            "type": "choice",
            "instructions": (
                "Determine the 20-session directional equity trading decision from the supplied "
                "quantitative pillars, short-term trend, sector/peer news catalysts, and risk geometry."
            ),
            "criteria": {
                "BUY": "Positive 20-session directional expectancy; short-term trend, sector catalysts, and setup geometry favor appreciation/outperformance.",
                "SELL": "Negative 20-session directional expectancy; broken trend, adverse sector/company catalysts, or asymmetric downside risk favors underperformance/decline.",
            },
        },
        "primary_driver": {
            "type": "choice",
            "instructions": "Select the single primary driver behind the trading decision.",
            "criteria": {
                "QUANT_STRUCTURE": "Price trend, moving averages, sector relative strength, alpha, and reward:risk geometry.",
                "FUNDAMENTAL": "Valuation multiples, margins, cash flow quality, or institutional/insider positioning.",
                "NEWS_CATALYST": "Breaking company, sector ETF, or industry peer news catalysts.",
                "MACRO_EVENT": "Broad market, interest-rate, or geopolitical macro drivers.",
                "EARNINGS_CATALYST": "Upcoming earnings report, estimate revisions, or recent earnings surprises.",
            },
        },
        "forecast_20d_outlook": {
            "type": "choice",
            "instructions": "Forecast relative stock performance vs. the broad market over the next 20 trading sessions.",
            "criteria": {
                "OUTPERFORM": "Expected to beat the market benchmark over the next 20 sessions.",
                "MARKET_LIKE": "Expected to perform roughly in line with the market benchmark.",
                "UNDERPERFORM": "Expected to lag the market benchmark or decline over the next 20 sessions.",
            },
        },
        "sector_catalyst_polarity": {
            "type": "score",
            "instructions": "Evaluate the net polarity of recent sector ETF and industry-peer news catalysts for this stock.",
            "criteria": [
                "Strongly negative sector and peer headwinds",
                "Moderately negative sector or peer news",
                "Neutral or mixed sector and peer catalysts",
                "Moderately positive sector and peer catalysts",
                "Strongly positive sector demand and peer pricing catalysts",
            ],
        },
        "short_term_trend_strength": {
            "type": "score",
            "instructions": "Evaluate short-term price trend, moving-average alignment, RSI, and relative sector momentum.",
            "criteria": [
                "Broken bearish trend with weak momentum",
                "Weak or fragile near-term trend",
                "Mixed or consolidating trend",
                "Constructive bullish trend and positive momentum",
                "Strong bullish leadership and breakout momentum",
            ],
        },
        "valuation_and_quality_support": {
            "type": "noul",
            "instructions": "Does financial quality and peer/historical valuation support a long thesis without value-trap distress?",
            "criteria": {
                "true": "Valuation vs. direct peers and financial quality/solvency support upside.",
                "false": "Valuation is stretched or shows cyclical-peak/value-trap distress.",
            },
        },
        "event_and_volatility_risk": {
            "type": "noul",
            "instructions": "Do imminent earnings (<=3 days), extreme implied volatility, or insider selling create elevated near-term risk?",
            "criteria": {
                "true": "Elevated event, volatility, or insider-selling risk threatens stop placement.",
                "false": "Near-term event and volatility risks are contained relative to setup geometry.",
            },
        },
    }


def _decisions_response_to_signal_json(
    raw_resp: dict,
    system_instruction: str,
    user_prompt: str,
) -> str:
    """Translate an OpenRouter /api/alpha/decisions response into the pipeline JSON schema."""
    answers = raw_resp.get("answers") or {}
    if not isinstance(answers, dict):
        raise ValueError("Decisions API response missing 'answers' object")

    dec_ans = answers.get("decision") or {}
    drv_ans = answers.get("primary_driver") or {}
    fc_ans = answers.get("forecast_20d_outlook") or {}
    if (
        dec_ans.get("type") != "choice"
        or drv_ans.get("type") != "choice"
        or fc_ans.get("type") != "choice"
    ):
        raise ValueError(
            f"Decisions API refused or returned non-choice core answer: "
            f"decision={dec_ans.get('type')}, driver={drv_ans.get('type')}, forecast={fc_ans.get('type')}"
        )

    probs = dec_ans.get("probabilities") or {}
    p_buy = float(probs.get("BUY", 1.0 if dec_ans.get("choice") == "BUY" else 0.0))
    p_sell = float(probs.get("SELL", 1.0 - p_buy))
    tot = p_buy + p_sell
    if tot > 0:
        p_buy, p_sell = p_buy / tot, p_sell / tot
    else:
        p_buy, p_sell = (1.0, 0.0) if dec_ans.get("choice") == "BUY" else (0.0, 1.0)

    buy_score = round(p_buy, 4)
    sell_score = round(1.0 - buy_score, 4)
    decision = "BUY" if buy_score >= sell_score else "SELL"
    confidence = round(max(buy_score, sell_score), 4)

    primary_driver = str(drv_ans.get("choice") or "QUANT_STRUCTURE").strip().upper()
    fc_choice = str(fc_ans.get("choice") or ("OUTPERFORM" if decision == "BUY" else "UNDERPERFORM")).strip().upper()
    fc_probs = fc_ans.get("probabilities") or {}
    fc_conf = round(float(fc_probs.get(fc_choice, fc_ans.get("confidence", confidence))), 4)

    sec_score_ans = answers.get("sector_catalyst_polarity") or {}
    trend_score_ans = answers.get("short_term_trend_strength") or {}
    val_noul_ans = answers.get("valuation_and_quality_support") or {}
    risk_noul_ans = answers.get("event_and_volatility_risk") or {}

    sec_pol = sec_score_ans.get("score") if sec_score_ans.get("type") == "score" else None
    trend_pol = trend_score_ans.get("score") if trend_score_ans.get("type") == "score" else None
    val_prob = val_noul_ans.get("noul") if val_noul_ans.get("type") == "noul" else None
    risk_prob = risk_noul_ans.get("noul") if risk_noul_ans.get("type") == "noul" else None

    ticker_match = re.search(r"Target Ticker:\s*([A-Z0-9._-]+)", user_prompt or "")
    stock_sym = ticker_match.group(1) if ticker_match else "UNKNOWN"
    q_match = re.search(r"1\.\s*DETERMINISTIC QUANT SCORE:\s*([0-9.]+)\s*/\s*100", user_prompt or "")
    quant_val = float(q_match.group(1)) if q_match else None

    sec_desc = f"{float(sec_pol):.2f}/4.00" if sec_pol is not None else "N/A"
    trend_desc = f"{float(trend_pol):.2f}/4.00" if trend_pol is not None else "N/A"
    val_desc = f"{float(val_prob) * 100:.1f}% true" if val_prob is not None else "N/A"
    risk_desc = f"{float(risk_prob) * 100:.1f}% true" if risk_prob is not None else "N/A"

    reasoning = (
        f"Executive Thesis: LiquidAI d1.3-ultra Decisions model selected {decision} for {stock_sym} "
        f"(calibrated probability BUY={buy_score * 100:.1f}% vs SELL={sell_score * 100:.1f}%, "
        f"primary driver={primary_driver}, 20d outlook={fc_choice}). "
        f"Core Catalysts: Sector/peer news polarity scored {sec_desc} and short-term trend strength scored {trend_desc}, "
        f"while peer valuation & quality support scored {val_desc}. "
        f"Key Risks: Near-term event/volatility risk probability scored {risk_desc}."
    )

    bull_case = [
        f"Calibrated 20-session BUY probability {buy_score * 100:.1f}% ({fc_choice} outlook).",
        f"Sector/peer news catalyst polarity {sec_desc}; short-term trend strength {trend_desc}; valuation/quality support {val_desc}.",
    ]
    bear_case = [
        f"Calibrated 20-session SELL probability {sell_score * 100:.1f}%.",
        f"Near-term event/volatility risk probability {risk_desc}.",
    ]
    key_risks = [
        f"Elevated event/volatility risk probability ({risk_desc}) could challenge stop-loss boundaries.",
    ]

    result = {
        "stock": stock_sym,
        "decision": decision,
        "decision_reasoning": reasoning,
        "primary_driver": primary_driver,
        "confidence": confidence,
        "buy_score": buy_score,
        "hold_score": 0.0,
        "sell_score": sell_score,
        "horizon_days": 20,
        "horizon_sessions": 20,
        "forecast_20d": {
            "relative_outlook": fc_choice,
            "confidence": min(max(fc_conf, 0.0), 1.0),
            "rationale": f"Decisions API 20d outlook={fc_choice} (sector polarity {sec_desc}, trend {trend_desc}).",
        },
        "bull_case": bull_case,
        "bear_case": bear_case,
        "key_risks": key_risks,
        "falsification_bull": f"SELL case invalidates if sector polarity ({sec_desc}) and trend strength ({trend_desc}) drive sustained breakout.",
        "falsification_bear": f"BUY case invalidates if event/volatility risk ({risk_desc}) triggers a structural stop breakdown.",
        "missing_information": ["OpenRouter Decisions API returns calibrated typed probabilities rather than free-form prose."],
        "decisions_api_raw": raw_resp,
    }
    if quant_val is not None:
        result["quant_score"] = quant_val
    return json.dumps(result)


def _sanitize_decisions_state(text: str) -> str:
    """Redact SEC accession IDs, phone numbers, and 9+ digit integers that trigger Liquid's PII filter."""
    if not text:
        return ""
    cleaned = re.sub(r"\b\d{10}-\d{2}-\d{6}\b", "[SEC-ACCESSION]", str(text))
    cleaned = re.sub(
        r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\b\d{3})[\s.-]\d{3}[\s.-]\d{4}\b",
        "[REDACTED-NUMBER]",
        cleaned,
    )

    def _compact_large_num(match: re.Match) -> str:
        prefix = match.group(1) or ""
        raw_num = match.group(2)
        try:
            val = float(raw_num)
            if abs(val) >= 1e9:
                formatted = f"{val / 1e9:.2f}B"
            else:
                formatted = f"{val / 1e6:.2f}M"
            if prefix:
                return f'{prefix}"{formatted}"'
            return formatted
        except Exception:
            return match.group(0)

    # Compact JSON numeric values with 9+ integer digits (e.g. 5206000128.0 -> "5.21B")
    cleaned = re.sub(r"(:\s*)(-?\d{9,}(?:\.\d+)?)\b", _compact_large_num, cleaned)
    # Compact any remaining standalone 9+ digit sequences in text
    cleaned = re.sub(r"()(?<![.\d])(-?\d{9,}(?:\.\d+)?)(?![.\d])", _compact_large_num, cleaned)
    return cleaned


def _query_openrouter_decisions(
    config: dict,
    system_instruction: str,
    user_prompt: str,
) -> str:
    """Execute a judgment request against OpenRouter's /api/alpha/decisions endpoint."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable is not set in .env")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/bhavinthakkar/ai_trader_gemini",
        "X-Title": "AI Trader Gemini",
    }

    candidates = [config["model"]] + config.get("fallbacks", [])
    questions = _build_trading_decision_questions()
    clean_sys = _sanitize_decisions_state(system_instruction)
    clean_user = _sanitize_decisions_state(user_prompt)
    state_payload = [clean_sys, clean_user] if clean_sys else clean_user
    last_error = None

    for candidate_model in candidates:
        payload = {
            "model": candidate_model,
            "state": state_payload,
            "questions": questions,
        }
        for attempt in range(2):
            try:
                response = requests.post(
                    OPENROUTER_DECISIONS_URL,
                    headers=headers,
                    json=payload,
                    timeout=(OPENROUTER_CONNECT_TIMEOUT, OPENROUTER_READ_TIMEOUT),
                )
                if response.status_code == 200:
                    raw_json = response.json()
                    return _decisions_response_to_signal_json(raw_json, system_instruction, user_prompt)
                elif response.status_code in (429, 502, 503, 504):
                    last_error = RuntimeError(
                        f"OpenRouter Decisions API failed ({response.status_code}): {response.text[:300]}"
                    )
                    if attempt == 0:
                        print(f"[llm_service] Decisions model '{candidate_model}' returned {response.status_code}. Retrying in 2s...")
                        time.sleep(2)
                        continue
                    print(f"[llm_service] Decisions model '{candidate_model}' returned {response.status_code}. Trying fallback...")
                    break
                else:
                    last_error = RuntimeError(
                        f"OpenRouter Decisions API failed ({response.status_code}): {response.text[:300]}"
                    )
                    print(f"[llm_service] Decisions model '{candidate_model}' returned {response.status_code}. Trying fallback...")
                    break
            except Exception as e:
                last_error = e
                print(f"[llm_service] Decisions model '{candidate_model}' error: {e}. Trying fallback...")
                break

    if last_error:
        raise last_error
    raise RuntimeError("OpenRouter Decisions query failed across all candidate models.")


def query_llm(
    system_instruction: str,
    user_prompt: str,
    model_choice: str = "flint",
    temperature: float = None,
    reasoning_budget: int = None,
    reasoning_effort: str = None
) -> str:
    """
    Executes an LLM chat or Decisions API query.
    Defaults to Recursive: Flint Latest (free) from OpenRouter.
    """
    key = normalize_model_key(model_choice or "flint")
    config = MODEL_REGISTRY.get(key, MODEL_REGISTRY["flint"])
    if config.get("provider") == "openrouter_decisions":
        return _query_openrouter_decisions(
            config=config,
            system_instruction=system_instruction,
            user_prompt=user_prompt,
        )
    return _query_openrouter(
        config=config,
        system_instruction=system_instruction,
        user_prompt=user_prompt,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )
