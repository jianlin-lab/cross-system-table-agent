from __future__ import annotations

import json

import httpx
import pytest

from cross_system_table_agent.agent import (
    LLMConnectionError,
    LLMSettings,
    OpenAICompatibleClient,
    StructuredResponseError,
    parse_json_object,
)


def _completion(content: str, *, model: str = "enterprise-model") -> dict:
    return {
        "id": "req-1",
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def test_settings_normalises_endpoint_and_masks_key() -> None:
    settings = LLMSettings(
        api_key=" top-secret ",
        base_url="https://llm.example/v1/chat/completions/",
        model=" model-a ",
    )
    assert settings.base_url == "https://llm.example/v1"
    assert settings.model == "model-a"
    assert "top-secret" not in repr(settings)
    with pytest.raises(ValueError):
        LLMSettings(api_key="x", base_url="file:///tmp/api", model="m")
    with pytest.raises(ValueError):
        LLMSettings(api_key="x", base_url="https://user:pass@example/v1", model="m")


def test_parse_json_object_accepts_only_json_or_outer_fence() -> None:
    assert parse_json_object('{"ok": true}') == {"ok": True}
    assert parse_json_object('```json\n{"ok": true}\n```') == {"ok": True}
    with pytest.raises(StructuredResponseError):
        parse_json_object("preface {\"ok\": true}")
    with pytest.raises(StructuredResponseError):
        parse_json_object("[1, 2]")


def test_chat_posts_real_openai_compatible_request_and_retries_http() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": {"message": "busy"}}, request=request)
        body = json.loads(request.content)
        assert body["model"] == "model-a"
        assert body["response_format"] == {"type": "json_object"}
        assert request.headers["Authorization"] == "Bearer secret"
        return httpx.Response(200, json=_completion('{"answer": 1}'), request=request)

    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    client = OpenAICompatibleClient(
        LLMSettings(
            api_key="secret",
            base_url="https://llm.example/v1",
            model="model-a",
            max_retries=1,
        ),
        http_client=http,
        sleep=lambda _: None,
    )
    value = client.chat_json(
        [{"role": "user", "content": "return JSON"}], parse_retries=0
    )
    assert value == {"answer": 1}
    assert len(calls) == 2
    assert calls[-1].url == httpx.URL("https://llm.example/v1/chat/completions")


def test_structured_response_retries_with_contract_feedback() -> None:
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        content = "not-json" if len(requests) == 1 else '{"columns": []}'
        return httpx.Response(200, json=_completion(content), request=request)

    client = OpenAICompatibleClient(
        LLMSettings(api_key="x", base_url="https://llm.example/v1", model="m"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = client.chat_json(
        [{"role": "user", "content": "analyse"}],
        validation=lambda value: None if "columns" in value else (_ for _ in ()).throw(
            ValueError("missing columns")
        ),
        parse_retries=1,
    )
    assert result == {"columns": []}
    assert len(requests[1]["messages"]) == 3
    assert "violated" in requests[1]["messages"][-1]["content"]


def test_test_connection_uses_authenticated_models_route() -> None:
    methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        assert request.headers["Authorization"] == "Bearer key-123"
        if request.method == "POST":
            assert json.loads(request.content)["response_format"] == {"type": "json_object"}
            return httpx.Response(
                200, json=_completion('{"status":"ok"}', model="configured"), request=request
            )
        return httpx.Response(
            200,
            json={"data": [{"id": "configured"}, {"id": "other"}]},
            request=request,
        )

    client = OpenAICompatibleClient(
        LLMSettings(
            api_key="key-123", base_url="https://gateway.example/openai/v1", model="configured"
        ),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = client.test_connection()
    assert result["success"] is True
    assert result["model_available"] is True
    assert result["available_models"] == ["configured", "other"]
    assert methods == ["GET", "POST"]


def test_test_connection_falls_back_only_when_models_route_is_absent() -> None:
    methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "GET":
            return httpx.Response(404, json={"error": {"message": "missing"}}, request=request)
        assert json.loads(request.content)["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200, json=_completion('{"status":"ok"}', model="configured"), request=request
        )

    client = OpenAICompatibleClient(
        LLMSettings(api_key="x", base_url="https://gateway.example/v1", model="configured"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = client.test_connection()
    assert result["success"] is True
    assert methods == ["GET", "POST"]


def test_connection_fails_when_gateway_does_not_support_runtime_json_mode() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "configured"}]}, request=request)
        body = json.loads(request.content)
        assert body["response_format"] == {"type": "json_object"}
        return httpx.Response(
            400,
            json={"error": {"message": "response_format unsupported"}},
            request=request,
        )

    client = OpenAICompatibleClient(
        LLMSettings(api_key="x", base_url="https://gateway.example/v1", model="configured"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = client.test_connection()
    assert result["success"] is False
    assert result["model_available"] is False
    assert "response_format unsupported" in result["message"]


def test_provider_error_cannot_echo_api_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": "bad credential super-secret"}},
            request=request,
        )

    client = OpenAICompatibleClient(
        LLMSettings(api_key="super-secret", base_url="https://llm.example/v1", model="m"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(LLMConnectionError) as error:
        client.chat([{"role": "user", "content": "x"}])
    assert "super-secret" not in str(error.value)
