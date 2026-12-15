import json
import os
import re
from pathlib import Path
from typing import Annotated, Literal, TypeVar, get_args
from urllib.parse import urlsplit

import yaml
from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)


ProviderName = Literal["ollama", "openai", "openai_compatible", "anthropic", "demo"]
ToolName = Literal["list_files", "read_file", "search_text", "write_file", "parse_json"]
TOOL_NAMES = get_args(ToolName)
BUILTIN_STRATEGIES = ("react", "plan_execute", "graph")
DEFAULT_URLS = {
    "ollama": "http://127.0.0.1:11434",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
}
DEFAULT_KEY_ENVS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
MAX_CONFIG_BYTES = 64 * 1024
Identifier = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")]
DisplayName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
EnvName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")]

_HTTP_URL = TypeAdapter(AnyHttpUrl)
_SECRET_PATTERN = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|Bearer\s+\S+)", re.IGNORECASE)
_SECRET_FIELDS = {
    "apikey", "accesskey", "secretkey", "xapikey", "key", "authorization", "auth",
    "cookie", "token", "accesstoken", "authtoken", "refreshtoken", "password",
    "secret", "credentials", "clientsecret", "privatekey", "headers",
}
_MANAGED_FIELDS = {
    "model", "messages", "stream", "stream_options", "system", "tools",
    "tool_choice", "functions", "function_call", "max_tokens", "max_completion_tokens",
    "n", "options", "temperature", "num_predict", "store",
}


class ConfigError(ValueError):
    pass


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class ModelConfig(_Config):
    id: Identifier
    name: DisplayName
    provider: ProviderName
    model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    base_url: str | None = None
    api_key_env: EnvName | None = None
    temperature: float | None = Field(default=0.2, ge=0, le=2)
    max_tokens: int = Field(default=2048, ge=1, le=131072, strict=True)
    timeout: float = Field(default=120, ge=0.1, le=7200)
    parameters: dict[str, JsonValue] = Field(default_factory=dict)

    @field_validator("base_url", "api_key_env", mode="before")
    @classmethod
    def blank_to_none(cls, value):
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("base_url")
    @classmethod
    def validate_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            parts = urlsplit(value)
            url = _HTTP_URL.validate_python(value)
        except ValueError:
            raise ValueError("Укажите корректный адрес HTTP или HTTPS.") from None
        if (
            not parts.netloc or parts.username is not None or parts.password is not None
            or "?" in value or "#" in value or "\\" in value
            or any(character.isspace() for character in value)
        ):
            raise ValueError("Адрес должен быть без учётных данных, строки запроса и фрагмента.")
        return str(url).rstrip("/")

    @field_validator("parameters")
    @classmethod
    def validate_parameters(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        if _MANAGED_FIELDS.intersection(value):
            raise ValueError("Дополнительные параметры пересекаются с полями, которыми управляет стенд.")
        try:
            size = len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        except (ValueError, RecursionError):
            raise ValueError("Дополнительные параметры должны быть обычным объектом JSON.") from None
        if size > 20000:
            raise ValueError("Дополнительные параметры должны занимать до 20 000 байт.")
        return value

    @model_validator(mode="after")
    def provider_defaults(self):
        if self.provider == "anthropic" and self.temperature is not None and self.temperature > 1:
            raise ValueError("Для Anthropic значение temperature должно быть от 0 до 1.")
        if self.provider == "demo":
            if self.base_url or self.api_key_env or self.parameters:
                raise ValueError("Для демонстрационного провайдера адрес, ключ и параметры не требуются.")
        else:
            self.base_url = self.base_url or DEFAULT_URLS.get(self.provider)
            self.api_key_env = self.api_key_env or DEFAULT_KEY_ENVS.get(self.provider)
            if self.base_url is None:
                raise ValueError("Для OpenAI-совместимого провайдера укажите базовый адрес API.")
        _check_credentials(self.model_dump(), self.api_key_env)
        return self


class AgentSettings(_Config):
    max_steps: int = Field(default=15, ge=1, le=200, strict=True)
    timeout: float = Field(default=300, ge=0.1, le=7200)


class AgentConfig(_Config):
    id: Identifier
    name: DisplayName
    type: Literal["builtin", "external"] = "builtin"
    strategy: Identifier
    model: Identifier | None = None
    settings: AgentSettings = Field(default_factory=AgentSettings)
    tools: list[ToolName] = Field(default_factory=lambda: list(TOOL_NAMES), max_length=len(TOOL_NAMES))

    @field_validator("tools")
    @classmethod
    def unique_tools(cls, tools: list[ToolName]) -> list[ToolName]:
        if len(set(tools)) != len(tools):
            raise ValueError("Названия инструментов должны быть уникальными.")
        return tools

    @model_validator(mode="after")
    def builtin_settings(self):
        if self.type == "builtin":
            if self.strategy not in BUILTIN_STRATEGIES:
                raise ValueError("Для встроенного агента выберите react, plan_execute или graph.")
            if self.model is None:
                raise ValueError("Для встроенного агента укажите идентификатор модели.")
        _check_credentials(self.model_dump())
        return self


def _check_credentials(value, api_key_env: str | None = None):
    env_values = (os.environ.get(name) for name in {*DEFAULT_KEY_ENVS.values(), api_key_env} if name)
    secrets = tuple(secret for secret in env_values if secret and len(secret) >= 8)

    def validate(item):
        if isinstance(item, dict):
            for key, child in item.items():
                if key.lower().replace("_", "").replace("-", "") in _SECRET_FIELDS:
                    raise ValueError("Храните ключи в переменных окружения и указывайте только api_key_env.")
                validate(key)
                validate(child)
        elif isinstance(item, list):
            for child in item:
                validate(child)
        elif isinstance(item, str) and (_SECRET_PATTERN.search(item) or any(secret in item for secret in secrets)):
            raise ValueError("Храните ключи в переменных окружения и указывайте только api_key_env.")

    validate(value)


_ERROR_LABELS = {
    "missing": "обязательное поле",
    "extra_forbidden": "неподдерживаемое поле",
    "literal_error": "недопустимое значение",
    "string_pattern_mismatch": "недопустимый формат",
    "string_too_short": "значение слишком короткое",
    "string_too_long": "значение слишком длинное",
    "string_type": "ожидается строка",
    "int_type": "ожидается целое число",
    "float_type": "ожидается число",
    "float_parsing": "ожидается число",
    "list_type": "ожидается список",
    "dict_type": "ожидается объект",
    "model_type": "ожидается объект",
    "less_than_equal": "значение больше допустимого",
    "greater_than_equal": "значение меньше допустимого",
    "finite_number": "ожидается конечное число",
    "too_long": "превышено допустимое число элементов",
}
_ERROR_FIELDS = set(ModelConfig.model_fields) | set(AgentConfig.model_fields) | set(AgentSettings.model_fields)


def format_validation_error(exc: ValidationError) -> str:
    messages = []
    for error in exc.errors(include_url=False, include_input=False):
        parts = [
            str(part) if isinstance(part, int) or part in _ERROR_FIELDS else "поле"
            for part in error["loc"]
        ]
        location = ".".join(parts)
        if error["type"] == "value_error":
            message = str(error["ctx"]["error"])
        else:
            message = _ERROR_LABELS.get(error["type"], "некорректное значение")
        messages.append(f"{location} — {message}" if location else message)
    return " • ".join(messages)


class _ConfigLoader(yaml.SafeLoader):
    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise ConfigError("Ссылки на якоря YAML в конфигурациях не поддерживаются.")
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        if not isinstance(node, yaml.MappingNode):
            return super().construct_mapping(node, deep=deep)
        keys = [self.construct_object(key_node, deep=deep) for key_node, _ in node.value]
        if any(not isinstance(key, str) for key in keys):
            raise ConfigError("Названия полей YAML должны быть строками.")
        if len(set(keys)) != len(keys):
            raise ConfigError("В конфигурации YAML повторяется название поля.")
        return super().construct_mapping(node, deep=deep)


def _json_object(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ConfigError("В конфигурации JSON повторяется название поля.")
    return result


def _reject_json_constant(_: str):
    raise ConfigError("Значения NaN и Infinity не поддерживаются в конфигурациях.")


ConfigType = TypeVar("ConfigType", bound=BaseModel)


def parse_config(raw: bytes, filename: str, schema: type[ConfigType]) -> ConfigType:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".yaml", ".yml", ".json"}:
        raise ConfigError("Выберите файл с расширением .yaml, .yml или .json.")
    if len(raw) > MAX_CONFIG_BYTES:
        raise ConfigError("Размер файла конфигурации превышает 64 КБ.")
    try:
        source = raw.decode("utf-8-sig")
    except UnicodeError:
        raise ConfigError("Сохраните файл конфигурации в кодировке UTF-8.") from None
    try:
        if suffix == ".json":
            data = json.loads(source, object_pairs_hook=_json_object, parse_constant=_reject_json_constant)
        else:
            data = yaml.load(source, Loader=_ConfigLoader)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Ошибка синтаксиса JSON в строке {exc.lineno}, столбце {exc.colno}.") from None
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f" в строке {mark.line + 1}, столбце {mark.column + 1}" if mark else ""
        raise ConfigError(f"Некорректный синтаксис YAML{location}.") from None
    except RecursionError:
        raise ConfigError("Поля конфигурации имеют слишком большую вложенность.") from None
    except ConfigError:
        raise
    except ValueError:
        raise ConfigError("В файле конфигурации обнаружено недопустимое значение.") from None
    if not isinstance(data, dict):
        raise ConfigError("В корне файла конфигурации должен быть объект с именованными полями.")
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(format_validation_error(exc)) from None


def dump_config(config: _Config, format: Literal["yaml", "json"] = "yaml") -> str:
    data = config.model_dump(mode="json")
    try:
        _check_credentials(data, getattr(config, "api_key_env", None))
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    if format == "json":
        return json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if format == "yaml":
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    raise ConfigError("Доступные форматы экспорта — JSON и YAML.")
