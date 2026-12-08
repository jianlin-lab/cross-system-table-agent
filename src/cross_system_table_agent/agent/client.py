"""A small synchronous OpenAI-compatible HTTP client.

The GUI calls this client from a worker thread.  It intentionally uses the public
HTTP protocol instead of an SDK so custom enterprise gateways can be configured by
Base URL without pulling in provider-specific behaviour.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx

from .models import (
    LLMConnectionError,
    LLMResponse,
    LLMResponseError,
    LLMSettings,
    StructuredResponseError,
)


_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL)


def _safe_error_text(response: httpx.Response, limit: int = 500) -> str:
    """Return a bounded provider error without ever echoing request headers."""

    try:
        body = response.json()
        if isinstance(body, Mapping):
            error = body.get("error", body)
            if isinstance(error, Mapping):
                value = error.get("message") or error.get("code")
            else:
                value = error
            if value:
                return str(value)[:limit]
    except (ValueError, TypeError):
        pass
    return response.text.strip()[:limit] or response.reason_phrase


def _extract_content(payload: Mapping[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMResponseError("LLM response is missing choices[0]")
    first = choices[0]
    if not isinstance(first, Mapping):
        raise LLMResponseError("LLM response contains an invalid choice")
    message = first.get("message")
    content: Any = message.get("content") if isinstance(message, Mapping) else first.get("text")
    if isinstance(content, list):
        pieces: list[str] = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, Mapping) and isinstance(part.get("text"), str):
                pieces.append(part["text"])
        content = "".join(pieces)
    if not isinstance(content, str) or not content.strip():
        raise LLMResponseError("LLM response contains no text content")
    return content.strip()


def parse_json_object(content: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating only a surrounding Markdown JSON fence.

    We do not use a permissive parser: silently repairing model text is dangerous
    for executable plans.  The caller asks the model to correct malformed JSON.
    """

    candidate = content.strip().lstrip("\ufeff")
    fenced = _FENCE_RE.match(candidate)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise StructuredResponseError(
            f"Model returned invalid JSON at line {exc.lineno}, column {exc.colno}"
        ) from exc
    if not isinstance(value, dict):
        raise StructuredResponseError("Model response must be a JSON object")
    return value


class OpenAICompatibleClient:
    """Real HTTP client for OpenAI-compatible ``/chat/completions`` endpoints."""

    def __init__(
        self,
        settings: LLMSettings,
        *,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._sleep = sleep
        self._owns_client = http_client is None
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if settings.api_key:
            headers["Authorization"] = f"Bearer {settings.api_key}"
        self._headers = headers
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(settings.timeout),
            headers=headers,
            follow_redirects=False,
        )

    def __enter__(self) -> "OpenAICompatibleClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _url(self, path: str) -> str:
        return f"{self.settings.base_url}/{path.lstrip('/')}"

    def _backoff(self, attempt: int, response: httpx.Response | None = None) -> None:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    self._sleep(min(float(retry_after), 10.0))
                    return
                except ValueError:
                    pass
        # Small jitter prevents several desktop jobs retrying in lockstep.
        self._sleep(min(0.4 * (2**attempt) + random.uniform(0.0, 0.1), 5.0))

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Mapping[str, Any] | None = None,
    ) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries + 1):
            response: httpx.Response | None = None
            try:
                response = self._client.request(
                    method,
                    self._url(path),
                    headers=self._headers,
                    json=dict(json_body) if json_body is not None else None,
                    timeout=self.settings.timeout,
                )
                if response.status_code in _RETRYABLE_STATUS and attempt < self.settings.max_retries:
                    self._backoff(attempt, response)
                    continue
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                message = _safe_error_text(exc.response)
                if self.settings.api_key:
                    message = message.replace(self.settings.api_key, "***")
                status = exc.response.status_code
                raise LLMConnectionError(f"LLM endpoint returned HTTP {status}: {message}") from exc
            except (httpx.TimeoutException, httpx.NetworkError, httpx.ProtocolError) as exc:
                last_error = exc
                if attempt < self.settings.max_retries:
                    self._backoff(attempt)
                    continue
                kind = "timed out" if isinstance(exc, httpx.TimeoutException) else "could not be reached"
                raise LLMConnectionError(f"LLM endpoint {kind}: {type(exc).__name__}") from exc
        raise LLMConnectionError(f"LLM request failed: {type(last_error).__name__}")

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if not messages:
            raise ValueError("messages must not be empty")
        body: dict[str, Any] = {
            "model": self.settings.model,
            "messages": [dict(message) for message in messages],
            "temperature": self.settings.temperature,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        response = self._request("POST", "chat/completions", json_body=body)
        try:
            payload = response.json()
        except ValueError as exc:
            raise LLMResponseError("LLM endpoint returned non-JSON response data") from exc
        if not isinstance(payload, dict):
            raise LLMResponseError("LLM endpoint returned an invalid response object")
        content = _extract_content(payload)
        request_id = response.headers.get("x-request-id") or payload.get("id")
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
        return LLMResponse(
            content=content,
            model=str(payload.get("model")) if payload.get("model") else None,
            request_id=str(request_id) if request_id else None,
            usage=usage,
            raw=payload,
        )

    def chat_json(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        validation: Callable[[dict[str, Any]], None] | None = None,
        parse_retries: int = 2,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Request strict JSON and retry when the model violates its output contract."""

        if parse_retries < 0 or parse_retries > 5:
            raise ValueError("parse_retries must be between 0 and 5")
        working = [dict(message) for message in messages]
        last_error: Exception | None = None
        for attempt in range(parse_retries + 1):
            response = self.chat(working, json_mode=True, max_tokens=max_tokens)
            try:
                value = parse_json_object(response.content)
                if validation is not None:
                    validation(value)
                return value
            except (StructuredResponseError, ValueError, TypeError, KeyError) as exc:
                last_error = exc
                if attempt >= parse_retries:
                    break
                working.extend(
                    [
                        {"role": "assistant", "content": response.content},
                        {
                            "role": "user",
                            "content": (
                                "The previous response violated the required JSON contract: "
                                f"{str(exc)[:300]}. Return one corrected JSON object only."
                            ),
                        },
                    ]
                )
        raise StructuredResponseError(
            f"Model failed the structured response contract after {parse_retries + 1} attempts: "
            f"{str(last_error)[:300]}"
        ) from last_error

    def test_connection(self) -> dict[str, Any]:
        """Perform a real authenticated request against the configured endpoint.

        The method obtains the model catalogue when available, then always performs
        a tiny chat completion with the configured model.  This proves more than a
        reachable/authenticated catalogue: it verifies that the exact runtime path
        the Agent will use can generate a response.  Authentication and network
        failures are returned as a UI-friendly result instead of raising.
        """

        started = time.perf_counter()
        try:
            model_ids: list[str] = []
            catalogue_available = True
            try:
                response = self._request("GET", "models")
                payload = response.json()
                if isinstance(payload, Mapping) and isinstance(payload.get("data"), list):
                    model_ids = [
                        str(item["id"])
                        for item in payload["data"]
                        if isinstance(item, Mapping) and item.get("id")
                    ]
            except LLMConnectionError as models_error:
                text = str(models_error)
                if "HTTP 404" not in text and "HTTP 405" not in text:
                    raise
                catalogue_available = False
            probe = self.chat(
                [
                    {
                        "role": "system",
                        "content": "Return exactly one JSON object and no Markdown.",
                    },
                    {
                        "role": "user",
                        "content": 'Connection probe. Return {"status":"ok"}.',
                    },
                ],
                json_mode=True,
                max_tokens=20,
            )
            probe_value = parse_json_object(probe.content)
            if str(probe_value.get("status", "")).casefold() != "ok":
                raise LLMResponseError(
                    "Configured model did not satisfy the structured JSON probe contract"
                )
            if probe.model and probe.model not in model_ids:
                model_ids.append(probe.model)
            detail = (
                "Configured model returned a real chat completion"
                if catalogue_available
                else "Configured model returned a real chat completion; /models is unavailable"
            )
            available = True
            elapsed = int((time.perf_counter() - started) * 1000)
            return {
                "success": True,
                "message": detail,
                "latency_ms": elapsed,
                "model": self.settings.model,
                "model_available": available,
                "available_models": model_ids[:200],
            }
        except (LLMConnectionError, LLMResponseError, ValueError) as exc:
            elapsed = int((time.perf_counter() - started) * 1000)
            return {
                "success": False,
                "message": str(exc),
                "latency_ms": elapsed,
                "model": self.settings.model,
                "model_available": False,
                "available_models": [],
            }
