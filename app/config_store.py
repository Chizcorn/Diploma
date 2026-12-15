import hashlib
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError
from sqlalchemy import select

from .config import (
    MAX_CONFIG_BYTES, AgentConfig, ConfigError, ModelConfig, format_validation_error, parse_config,
)
from .database import ConfigFile, Configuration

SCHEMAS = {"models": ModelConfig, "agents": AgentConfig}
class StoreError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class ConfigurationStore:
    def __init__(self, sessions) -> None:
        self.sessions = sessions
        self.warnings: dict[str, list[str]] = {kind: [] for kind in SCHEMAS}

    def load_files(self, root: Path) -> None:
        for kind, schema in SCHEMAS.items():
            folder = root / kind
            for path in sorted(folder.glob("*")):
                if path.suffix.lower() not in {".yaml", ".yml", ".json"} or not path.is_file():
                    continue
                source = f"{kind}/{path.name}"
                try:
                    with path.open("rb") as file:
                        raw = file.read(MAX_CONFIG_BYTES + 1)
                    if len(raw) > MAX_CONFIG_BYTES:
                        raise StoreError("Размер файла превышает 64 КБ.")
                    digest = hashlib.sha256(raw).hexdigest()
                    with self.sessions.begin() as session:
                        marker = session.get(ConfigFile, source)
                        if marker and marker.digest == digest:
                            continue
                        config = parse_config(raw, path.name, schema)
                        current = session.get(Configuration, (kind, config.id))
                        if current and current.source != source:
                            raise StoreError(f"Идентификатор «{config.id}» уже используется.")
                        self._save(session, kind, config, current, source)
                        if marker:
                            marker.digest = digest
                        else:
                            session.add(ConfigFile(path=source, digest=digest))
                except (ConfigError, StoreError, ValidationError, OSError) as exc:
                    if isinstance(exc, OSError):
                        detail = "Не удалось прочитать файл."
                    elif isinstance(exc, ValidationError):
                        detail = format_validation_error(exc)
                    else:
                        detail = str(exc)
                    self.warnings[kind].append(f"{source} — {detail}")

    def list(self, kind: str) -> list[Configuration]:
        with self.sessions() as session:
            query = select(Configuration).where(Configuration.kind == kind)
            rows = list(session.scalars(query.order_by(Configuration.id)))
        return rows

    def get(self, kind: str, config_id: str) -> Configuration:
        with self.sessions() as session:
            return self._require(session, kind, config_id)

    def save_json(self, kind: str, document: dict, config_id: str | None = None) -> Configuration:
        values = document.copy()
        if config_id:
            if values.get("id", config_id) != config_id:
                raise StoreError("Идентификатор существующей конфигурации изменить нельзя.")
            values["id"] = config_id
        else:
            values.setdefault("id", f"{kind[:-1]}_{uuid4().hex[:12]}")
        try:
            config = SCHEMAS[kind].model_validate(values)
        except ValidationError as exc:
            raise StoreError(format_validation_error(exc), 422) from None
        return self.save(kind, config, config_id)

    def save(self, kind: str, config, config_id: str | None = None) -> Configuration:
        with self.sessions.begin() as session:
            if config_id:
                current = self._require(session, kind, config_id)
            else:
                current = None
                if session.get(Configuration, (kind, config.id)):
                    raise StoreError("Конфигурация с таким идентификатором уже существует.", 409)
            row = self._save(session, kind, config, current, current.source if current else None)
        return row

    def delete(self, kind: str, config_id: str) -> None:
        with self.sessions.begin() as session:
            row = self._require(session, kind, config_id)
            if kind == "models":
                agents = session.scalars(
                    select(Configuration).where(Configuration.kind == "agents")
                )
                if any(agent.document.get("model") == config_id for agent in agents):
                    raise StoreError("Модель назначена агенту. Сначала измените его настройки.", 409)
            session.delete(row)

    def set_check(self, config_id: str, revision: str, status: str, message: str) -> None:
        with self.sessions.begin() as session:
            row = self._require(session, "models", config_id)
            if row.revision != revision:
                raise StoreError("Конфигурация изменилась во время проверки. Повторите проверку.", 409)
            row.status = status
            row.status_message = message

    @staticmethod
    def _require(session, kind: str, config_id: str) -> Configuration:
        row = session.get(Configuration, (kind, config_id))
        if row is None:
            raise StoreError("Конфигурация не найдена.", 404)
        return row

    @staticmethod
    def _save(session, kind: str, config, current: Configuration | None, source: str | None):
        if kind == "agents" and config.model and not session.get(Configuration, ("models", config.model)):
            raise StoreError("Для агента указана модель, которой нет в конфигурации.", 422)
        row = current if current else Configuration(kind=kind, id=config.id)
        row.document = config.model_dump(mode="json")
        row.revision = uuid4().hex
        row.source = source
        row.status = "unchecked"
        row.status_message = None
        session.add(row)
        return row
