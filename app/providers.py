import asyncio
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from urllib.parse import quote

import httpx

from .config import ModelConfig


_RESPONSE_LIMIT = 2 * 1024 * 1024


class ProviderError(RuntimeError):
    pass


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class Provider(ABC):
    def __init__(self, config: ModelConfig):
        self.config = config

    @abstractmethod
    async def complete(self, messages: list[dict]) -> Completion:
        raise NotImplementedError

    @abstractmethod
    async def check(self) -> str:
        raise NotImplementedError


class HTTPProvider(Provider):
    def __init__(self, config: ModelConfig, transport: httpx.AsyncBaseTransport | None = None):
        super().__init__(config)
        self.transport = transport

    def api_key(self) -> str | None:
        env_name = self.config.api_key_env
        if env_name is None:
            return None
        key = os.getenv(env_name, "").strip()
        if not key:
            raise ProviderError(f"В переменной окружения {env_name} отсутствует API-ключ.")
        return key

    def headers(self) -> dict[str, str]:
        key = self.api_key()
        return {"Authorization": f"Bearer {key}"} if key else {}

    async def request(self, method: str, path: str, payload: dict | None = None) -> dict:
        try:
            async with asyncio.timeout(self.config.timeout):
                async with httpx.AsyncClient(
                    timeout=self.config.timeout,
                    follow_redirects=False,
                    trust_env=False,
                    transport=self.transport,
                ) as client:
                    async with client.stream(
                        method, f"{self.config.base_url}{path}", headers=self.headers(), json=payload
                    ) as response:
                        response.raise_for_status()
                        data = bytearray()
                        async for chunk in response.aiter_bytes():
                            if len(data) + len(chunk) > _RESPONSE_LIMIT:
                                raise ProviderError("Ответ провайдера превышает 2 МБ.")
                            data.extend(chunk)
            result = json.loads(data)
        except (TimeoutError, httpx.TimeoutException):
            raise ProviderError("Истекло время ожидания ответа провайдера.") from None
        except httpx.HTTPStatusError as exc:
            raise ProviderError(_status_message(exc.response.status_code)) from None
        except (httpx.RequestError, httpx.InvalidURL, UnicodeEncodeError):
            raise ProviderError("Не удалось выполнить запрос. Проверьте адрес, доступность сервера и ключ.") from None
        except (ValueError, RecursionError):
            raise ProviderError("Провайдер вернул некорректный JSON.") from None
        if not isinstance(result, dict) or result.get("error"):
            raise ProviderError("Провайдер вернул ошибку или ответ в неожиданном формате.")
        return result

    def completion(self, text, input_tokens, output_tokens) -> Completion:
        if not isinstance(text, str) or not text.strip():
            raise ProviderError("В ответе провайдера нет текста. Проверьте лимит токенов и настройки модели.")
        key = self.api_key()
        if key:
            text = text.replace(key, "[скрыто]")
        return Completion(text, _token_count(input_tokens), _token_count(output_tokens))


def _status_message(status: int) -> str:
    details = {
        400: "проверьте выбранную модель и параметры запроса",
        401: "проверьте API-ключ",
        403: "проверьте права доступа к модели",
        404: "проверьте базовый адрес API и идентификатор модели",
        408: "сервер превысил время ожидания",
        429: "проверьте лимиты запросов и доступную квоту",
    }
    if status in details:
        return f"Провайдер вернул HTTP {status} — {details[status]}."
    return f"Провайдер вернул HTTP {status}."


def _token_count(value) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _object(value) -> dict:
    return value if isinstance(value, dict) else {}


def _chat_messages(messages: list[dict]) -> list[dict]:
    # Некоторые локальные chat templates требуют чередования user и assistant.
    combined = []
    for message in messages:
        if combined and combined[-1]["role"] == message["role"]:
            combined[-1]["content"] += "\n\n" + message["content"]
        else:
            combined.append(message.copy())
    return combined


class OllamaProvider(HTTPProvider):
    async def check(self) -> str:
        data = await self.request("POST", "/api/show", {"model": self.config.model})
        if not {"details", "model_info", "modelfile"}.intersection(data):
            raise ProviderError("Ollama не вернула сведения о модели.")
        return "Ollama вернула сведения о выбранной модели."

    async def complete(self, messages: list[dict]) -> Completion:
        top_level = {"format", "keep_alive", "think", "logprobs", "top_logprobs"}
        parameters = self.config.parameters
        options = {key: value for key, value in parameters.items() if key not in top_level}
        options["num_predict"] = self.config.max_tokens
        if self.config.temperature is not None:
            options["temperature"] = self.config.temperature
        payload = {
            "model": self.config.model,
            "messages": _chat_messages(messages),
            "stream": False,
            "options": options,
            **{key: parameters[key] for key in top_level if key in parameters},
        }
        data = await self.request("POST", "/api/chat", payload)
        return self.completion(
            _object(data.get("message")).get("content"),
            data.get("prompt_eval_count"),
            data.get("eval_count"),
        )


class OpenAIProvider(HTTPProvider):
    async def check(self) -> str:
        if self.config.provider == "openai":
            model = quote(self.config.model, safe="")
            data = await self.request("GET", f"/models/{model}")
            if not isinstance(data.get("id"), str) or not data["id"]:
                raise ProviderError("OpenAI не вернула сведения о модели.")
            return "OpenAI вернула сведения о выбранной модели."
        messages = [{"role": "user", "content": 'Верните короткий ответ JSON {"ok":true}.'}]
        data = await self.chat(messages, min(self.config.max_tokens, 16))
        self.message(data)
        return "Совместимый сервер принял пробный запрос к выбранной модели."

    async def chat(self, messages: list[dict], max_tokens: int) -> dict:
        payload = {
            **self.config.parameters,
            "model": self.config.model,
            "messages": _chat_messages(messages),
            "stream": False,
        }
        if self.config.provider == "openai":
            payload.update(max_completion_tokens=max_tokens, store=False)
        else:
            payload["max_tokens"] = max_tokens
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        return await self.request("POST", "/chat/completions", payload)

    @staticmethod
    def message(data: dict) -> dict:
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            message = _object(choices[0]).get("message")
            if isinstance(message, dict):
                return message
        raise ProviderError("Ответ совместимого API не содержит сообщения модели.")

    async def complete(self, messages: list[dict]) -> Completion:
        data = await self.chat(messages, self.config.max_tokens)
        usage = _object(data.get("usage"))
        return self.completion(
            self.message(data).get("content"),
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )


class AnthropicProvider(HTTPProvider):
    def headers(self) -> dict[str, str]:
        return {"x-api-key": self.api_key(), "anthropic-version": "2023-06-01"}

    async def check(self) -> str:
        model = quote(self.config.model, safe="")
        data = await self.request("GET", f"/models/{model}")
        if not isinstance(data.get("id"), str) or not data["id"]:
            raise ProviderError("Anthropic не вернула сведения о модели.")
        return "Anthropic вернула сведения о выбранной модели."

    async def complete(self, messages: list[dict]) -> Completion:
        system = "\n\n".join(message["content"] for message in messages if message["role"] == "system")
        payload = {
            **self.config.parameters,
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "messages": _chat_messages([message for message in messages if message["role"] != "system"]),
        }
        if system:
            payload["system"] = system
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        data = await self.request("POST", "/messages", payload)
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise ProviderError("Ответ Anthropic не содержит текстовых блоков.")
        text = "\n".join(
            block["text"] for block in blocks
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        )
        usage = _object(data.get("usage"))
        input_tokens = _token_count(usage.get("input_tokens"))
        if input_tokens is not None:
            input_tokens += (_token_count(usage.get("cache_read_input_tokens")) or 0)
            input_tokens += (_token_count(usage.get("cache_creation_input_tokens")) or 0)
        return self.completion(text, input_tokens, usage.get("output_tokens"))


@dataclass(frozen=True)
class DemoStep:
    description: str
    tool: str
    args: dict[str, str]


_DEMO_SCENARIOS = {
    "logs": (
        (DemoStep("Прочитать журнал приложения", "read_file", {"path": "app.log"}),),
        "error=ConnectionRefusedError, port=5432",
    ),
    "json_config": (
        (DemoStep("Проверить поля конфигурации", "parse_json", {"path": "service.json"}),),
        "parameter=timeout_ms, observed_value=-200, recommended_value=2500",
    ),
    "cross_file": (
        (
            DemoStep("Найти упоминания каталога выгрузки", "search_text", {"query": "export_dir"}),
            DemoStep("Проверить регламент хранения", "read_file", {"path": "docs/operations.txt"}),
        ),
        "/srv/reports/daily, retention_days=14",
    ),
    "fix_code": (
        (
            DemoStep("Прочитать функцию расчёта цены", "read_file", {"path": "pricing.py"}),
            DemoStep("Исправить расчёт цены", "write_file", {
                "path": "pricing.py",
                "content": "def total_price(unit_price, quantity):\n    return unit_price * quantity\n",
            }),
        ),
        "Исправил расчёт цены в pricing.py.",
    ),
    "write_file": (
        (
            DemoStep("Прочитать требования", "read_file", {"path": "requirements.txt"}),
            DemoStep("Создать файл настроек", "write_file", {
                "path": "settings.json",
                "content": '{"host": "127.0.0.1", "port": 8080, "debug": false}\n',
            }),
        ),
        "Создал settings.json.",
    ),
}


class DemoProvider(Provider):
    async def check(self) -> str:
        return "Демонстрационные сценарии доступны. Сетевой запрос не выполнялся."

    async def complete(self, messages: list[dict]) -> Completion:
        system = messages[0]["content"].splitlines()
        task = next((line.removeprefix("TASK_ID: ") for line in system if line.startswith("TASK_ID: ")), "")
        if task not in _DEMO_SCENARIOS:
            raise ProviderError("Для этой задачи отсутствует демонстрационный сценарий.")
        steps, answer = _DEMO_SCENARIOS[task]
        mode = messages[-1]["content"].splitlines()[0].removeprefix("MODE: ")
        observations = [
            json.loads(message["content"].removeprefix("TOOL_RESULT: "))
            for message in messages
            if message["role"] == "user" and message["content"].startswith("TOOL_RESULT: ")
        ]
        if mode == "plan":
            response = {"steps": [step.description for step in steps]}
        elif mode == "plan_finish" or len(observations) == len(steps) or any(
            not observation["ok"] for observation in observations
        ):
            final = answer if len(observations) == len(steps) and all(
                observation["ok"] for observation in observations
            ) else "Не удалось выполнить демонстрационный сценарий."
            response = {"note" if mode == "plan_step" else "final": final}
        else:
            step = steps[len(observations)]
            response = {"tool": step.tool, "args": step.args}
        return Completion(json.dumps(response, ensure_ascii=False))


def make_provider(config: ModelConfig, transport: httpx.AsyncBaseTransport | None = None) -> Provider:
    if config.provider == "demo":
        return DemoProvider(config)
    if config.provider == "ollama":
        return OllamaProvider(config, transport)
    if config.provider == "anthropic":
        return AnthropicProvider(config, transport)
    return OpenAIProvider(config, transport)
