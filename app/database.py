from pathlib import Path

from sqlalchemy import ForeignKey, create_engine, event
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.types import JSON


class Base(DeclarativeBase):
    pass


class Configuration(Base):
    __tablename__ = "configurations"

    kind: Mapped[str] = mapped_column(primary_key=True)
    id: Mapped[str] = mapped_column(primary_key=True)
    document: Mapped[dict] = mapped_column(JSON)
    revision: Mapped[str]
    source: Mapped[str | None]
    status: Mapped[str] = mapped_column(default="unchecked")
    status_message: Mapped[str | None]


class ConfigFile(Base):
    __tablename__ = "config_files"

    path: Mapped[str] = mapped_column(primary_key=True)
    digest: Mapped[str]


class Experiment(Base):
    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    task_id: Mapped[str]
    task_name: Mapped[str]
    status: Mapped[str]
    created_at: Mapped[str]
    finished_at: Mapped[str | None]
    settings: Mapped[dict] = mapped_column(JSON)


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id"), index=True)
    agent_id: Mapped[str]
    agent_name: Mapped[str]
    model_id: Mapped[str]
    model_name: Mapped[str]
    repetition: Mapped[int]
    status: Mapped[str]
    success: Mapped[bool | None]
    duration: Mapped[float | None]
    steps: Mapped[int] = mapped_column(default=0)
    llm_calls: Mapped[int] = mapped_column(default=0)
    tool_calls: Mapped[int] = mapped_column(default=0)
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    errors: Mapped[int] = mapped_column(default=0)
    reason: Mapped[str | None]
    answer: Mapped[str | None]
    evaluation: Mapped[str | None]


class LogEntry(Base):
    __tablename__ = "logs"

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id"), index=True)
    time: Mapped[str]
    message: Mapped[str]


def create_database(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(URL.create("sqlite+pysqlite", database=str(path)))

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys = ON")

    Base.metadata.create_all(engine)
    return engine, sessionmaker(engine, expire_on_commit=False)
