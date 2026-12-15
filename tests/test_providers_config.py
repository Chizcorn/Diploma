import asyncio
import json

import httpx
import pytest

from app.config import AgentConfig, ConfigError, ModelConfig, dump_config, parse_config
from app.providers import Completion, ProviderError, make_provider


MODEL = dict(id="sample", name="Проверочная модель", model="selected-model")
MESSAGES = [
    {"role": "system", "content": "Соблюдайте формат JSON."},
    {"role": "user", "content": "Верните результат."},
]


def test_model_config_yaml_to_json_round_trip(monkeypatch):
    key = "test-key-not-for-export"
    monkeypatch.setenv("MY_OPENAI_KEY", key)
    original = """
id: sample
name: Пример модели
provider: openai
model: selected-model
api_key_env: MY_OPENAI_KEY
parameters:
  top_p: 0.9
"""
    config = parse_config(original.encode("utf-8-sig"), "sample.yml", ModelConfig)
    assert config.base_url == "https://api.openai.com/v1"
    result = dump_config(config, "json")
    assert "MY_OPENAI_KEY" in result
    assert key not in result
    assert parse_config(result.encode(), "sample.json", ModelConfig) == config


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("bad.yaml", "id: x\nid: y"),
        ("bad.json", '{"id":"x","id":"y"}'),
        ("bad.yml", "id: &id x\nname: *id"),
        ("bad.yml", "!!python/object/apply:builtins.print ['never execute']"),
        ("bad.yml", "!!map [one, two]"),
        ("bad.json", '{"api_key":"sk-0000000000testingOnly"}'),
        ("bad.json", '{"temperature":NaN}'),
        ("bad.txt", "{}"),
    ],
)
def test_unsafe_or_malformed_config_is_rejected(name, source):
    with pytest.raises(ConfigError) as error:
        parse_config(source.encode(), name, ModelConfig)
    assert "sk-0000000000testingOnly" not in str(error.value)


def test_builtin_agent_must_select_model():
    source = b'{"id":"a","name":"ReAct","strategy":"react","tools":["read_file"]}'
    with pytest.raises(ConfigError, match="идентификатор модели"):
        parse_config(source, "agent.json", AgentConfig)


def test_ollama_check_generation_and_usage():
    config = ModelConfig(
        **MODEL, provider="ollama", parameters={"top_p": 0.9, "keep_alive": "5m"}
    )

    def handle(request):
        body = json.loads(request.content)
        assert request.method == "POST"
        assert request.url.host == "127.0.0.1"
        assert body["model"] == config.model
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"details": {"family": "qwen2"}})
        assert request.url.path == "/api/chat"
        assert body["messages"] == MESSAGES
        assert body["stream"] is False
        assert body["keep_alive"] == "5m"
        assert body["options"] == {"top_p": 0.9, "temperature": 0.2, "num_predict": 2048}
        return httpx.Response(200, json={
            "message": {"content": "result"}, "prompt_eval_count": 8, "eval_count": 2
        })

    provider = make_provider(config, httpx.MockTransport(handle))
    assert "Ollama" in asyncio.run(provider.check())
    assert asyncio.run(provider.complete(MESSAGES)) == Completion("result", 8, 2)


def test_openai_headers_check_generation_and_key_redaction(monkeypatch):
    key = "test-openai-key-value"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    config = ModelConfig(**MODEL, provider="openai", max_tokens=1024, temperature=None)

    def handle(request):
        assert request.headers["authorization"] == f"Bearer {key}"
        if request.method == "GET":
            assert request.url.path == "/v1/models/selected-model"
            return httpx.Response(200, json={"id": config.model})
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["max_completion_tokens"] == 1024
        assert "temperature" not in body
        assert body["store"] is False
        return httpx.Response(200, json={
            "choices": [{"message": {"content": f"result {key}"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        })

    provider = make_provider(config, httpx.MockTransport(handle))
    assert "OpenAI" in asyncio.run(provider.check())
    assert asyncio.run(provider.complete(MESSAGES)) == Completion("result [скрыто]", 10, 4)


def test_compatibility_probe_and_missing_usage():
    config = ModelConfig(**MODEL, provider="openai_compatible", base_url="http://localhost:1234/v1")
    token_limits = []

    def handle(request):
        assert request.method == "POST" and request.url.path == "/v1/chat/completions"
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert body["model"] == config.model
        token_limits.append(body["max_tokens"])
        if body["max_tokens"] == 2048:
            assert body["messages"] == [
                MESSAGES[0], {"role": "user", "content": "Верните результат.\n\nНаблюдение."},
            ]
        return httpx.Response(200, json={"choices": [{"message": {"content": "result"}}]})

    provider = make_provider(config, httpx.MockTransport(handle))
    assert "пробный запрос" in asyncio.run(provider.check())
    messages = [*MESSAGES, {"role": "user", "content": "Наблюдение."}]
    assert asyncio.run(provider.complete(messages)) == Completion("result")
    assert messages[1]["content"] == "Верните результат."
    assert token_limits == [16, 2048]


def test_anthropic_auth_system_blocks_and_usage(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    config = ModelConfig(**MODEL, provider="anthropic")

    def handle(request):
        assert request.headers["x-api-key"] == "test-anthropic-key"
        assert request.headers["anthropic-version"] == "2023-06-01"
        if request.method == "GET":
            assert request.url.path == "/v1/models/selected-model"
            return httpx.Response(200, json={"id": config.model})
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content)
        assert body["system"] == MESSAGES[0]["content"]
        assert body["messages"] == MESSAGES[1:]
        assert body["max_tokens"] == 2048
        return httpx.Response(200, json={
            "content": [
                {"type": "thinking", "thinking": "ignore"},
                {"type": "text", "text": "first"},
                {"type": "text", "text": "second"},
            ],
            "usage": {"input_tokens": 2, "cache_read_input_tokens": 7, "output_tokens": 3},
        })

    provider = make_provider(config, httpx.MockTransport(handle))
    assert "Anthropic" in asyncio.run(provider.check())
    assert asyncio.run(provider.complete(MESSAGES)) == Completion("first\nsecond", 9, 3)


@pytest.mark.parametrize(
    ("failure", "message"),
    [(401, "HTTP 401"), (429, "HTTP 429"), ("timeout", "время ожидания"), ("offline", "доступность сервера")],
)
def test_provider_errors_omit_remote_body(failure, message):
    def handle(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("private server details", request=request)
        if failure == "offline":
            raise httpx.ConnectError("private server details", request=request)
        return httpx.Response(failure, json={"error": "private server details"})

    config = ModelConfig(**MODEL, provider="ollama")
    provider = make_provider(config, httpx.MockTransport(handle))
    with pytest.raises(ProviderError, match=message) as error:
        asyncio.run(provider.check())
    assert "private server details" not in str(error.value)
