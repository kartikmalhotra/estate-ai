import json
import os
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from sqlalchemy.orm import Session

from app.agent.prompts import INTENT_PROMPT, RESULTS_PROMPT
from app.agent.tools import search_properties


class LocalLLMUnavailable(RuntimeError):
    """Raised when the configured local model cannot answer."""


def _ollama_chat(messages: List[Dict[str, str]], json_mode: bool = False) -> str:
    host = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "llama3.2")
    payload: Dict[str, Any] = {"model": model, "messages": messages, "stream": False}
    if json_mode:
        payload["format"] = "json"
    request = Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=float(os.getenv("OLLAMA_TIMEOUT", "120"))) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (URLError, HTTPError, TimeoutError, OSError, ValueError) as exc:
        raise LocalLLMUnavailable(
            "The local Ollama model is unavailable. Start Ollama and make sure the configured model is installed."
        ) from exc
    try:
        return result["message"]["content"].strip()
    except (KeyError, TypeError, AttributeError) as exc:
        raise LocalLLMUnavailable("Ollama returned an unexpected chat response.") from exc


def _clean_filters(value: Any) -> Dict[str, Any]:
    value = value if isinstance(value, dict) else {}
    location = value.get("location")
    property_type = value.get("property_type")
    budget = value.get("max_budget")
    bedrooms = value.get("bedrooms")
    try:
        budget = float(budget) if budget is not None and float(budget) > 0 else None
    except (TypeError, ValueError):
        budget = None
    try:
        bedrooms = int(bedrooms) if bedrooms is not None and int(bedrooms) >= 0 else None
    except (TypeError, ValueError):
        bedrooms = None
    return {
        "location": location.strip()[:200] if isinstance(location, str) and location.strip() else None,
        "max_budget": budget,
        "bedrooms": bedrooms,
        "property_type": property_type.strip()[:80] if isinstance(property_type, str) and property_type.strip() else None,
    }


def _conversation(history: Optional[List[Dict[str, str]]], message: str) -> List[Dict[str, str]]:
    turns: List[Dict[str, str]] = []
    for item in (history or [])[-12:]:
        if not isinstance(item, dict) or item.get("role") not in {"user", "assistant"}:
            continue
        content = item.get("content")
        if isinstance(content, str) and content.strip():
            turns.append({"role": item["role"], "content": content[:2000]})
    turns.append({"role": "user", "content": message.strip()})
    return turns


def handle_message(
    db: Session, message: str, history: Optional[List[Dict[str, str]]] = None
) -> dict:
    """Use local Ollama for conversation and the database for factual listings."""
    conversation = _conversation(history, message)
    planned = _ollama_chat(
        [{"role": "system", "content": INTENT_PROMPT}] + conversation,
        json_mode=True,
    )
    try:
        plan = json.loads(planned)
    except json.JSONDecodeError as exc:
        raise LocalLLMUnavailable("The local model returned an unreadable search plan. Please try again.") from exc

    filters = _clean_filters(plan.get("filters"))
    if not plan.get("search", False):
        return {"message": str(plan.get("reply") or "What kind of home are you looking for?"), "properties": [], "filters": filters}

    properties = search_properties(db, **filters)
    results_context = json.dumps(properties[:12], ensure_ascii=False)
    response_messages = [
        {"role": "system", "content": RESULTS_PROMPT},
        {"role": "user", "content": f"Recent conversation: {json.dumps(conversation[-6:], ensure_ascii=False)}\n\nVerified matching listings: {results_context}"},
    ]
    reply = _ollama_chat(response_messages)
    return {"message": reply, "properties": properties, "filters": filters}
