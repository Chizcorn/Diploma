import asyncio
import csv
import io
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select

from .agents import AgentError, AgentRegistry, RunContext, StepLimitReached
from .cli_agents import CliAgent, CliAgentError, CliResult, resolve_cli, run_cli
from .config import AgentConfig, ModelConfig
from .config_store import ConfigurationStore, StoreError
from .database import Experiment, LogEntry, Run
from .providers import make_provider
from .task_tools import Task, TaskError


class SelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: str = Field(min_length=1, max_length=80)
    model_id: str | None = Field(default=None, min_length=1, max_length=80)


class ExperimentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=80)
    selections: list[SelectionRequest] = Field(min_length=1, max_length=10)
    repeats: int = Field(default=1, ge=1, le=10)
    timeout: int | None = Field(default=None, ge=1, le=3600)
    max_steps: int | None = Field(default=None, ge=1, le=100)

    @model_validator(mode="after")
    def distinct_agents(self):
        if len({s.agent_id for s in self.selections}) != len(self.selections):
            raise ValueError("Каждого агента можно выбрать только один раз.")
        return self


class CliSelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_id: Literal["cursor_cli", "codex_cli"]
    model: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,119}$")


class CliComparisonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=80)
    selections: list[CliSelectionRequest] = Field(min_length=1, max_length=2)
    repeats: int = Field(default=1, ge=1, le=10)
    timeout: int | None = Field(default=None, ge=1, le=3600)

    @model_validator(mode="after")
    def distinct_agents(self):
        if len({s.agent_id for s in self.selections}) != len(self.selections):
            raise ValueError("Каждого агента можно выбрать только один раз.")
        return self


@dataclass(frozen=True)
class RunSettings:
    agent: AgentConfig
    model: ModelConfig
    max_steps: int
    timeout: float
    tools: list[str]

    def snapshot(self) -> dict:
        return {
            "agent": self.agent.model_dump(mode="json"),
            "model": self.model.model_dump(mode="json"),
            "max_steps": self.max_steps,
            "timeout": self.timeout,
            "tools": self.tools,
        }


@dataclass(frozen=True)
class CliRunSettings:
    agent: CliAgent
    model: str | None
    timeout: int

    def snapshot(self) -> dict:
        return {
            "agent": {"id": self.agent.id, "name": self.agent.name},
            "model": {
                "id": self.agent.id,
                "name": self.model or "По умолчанию в CLI",
                "provider": self.agent.id,
                "model": self.model,
            },
            "timeout": self.timeout,
        }


@dataclass(frozen=True)
class Job:
    task: Task
    selections: list[RunSettings | CliRunSettings]
    repeats: int


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class ExperimentRunner:
    def __init__(
        self, sessions, configs: ConfigurationStore, agents: AgentRegistry, work_root: Path
    ) -> None:
        self.sessions = sessions
        self.configs = configs
        self.agents = agents
        self.work_root = work_root
        self.pending: dict[int, Job] = {}
        self.wake = asyncio.Event()
        self.worker: asyncio.Task | None = None
        self.active_id: int | None = None
        self.active: asyncio.Task | None = None
        self.stopping = False

    async def start(self) -> None:
        self.work_root.mkdir(parents=True, exist_ok=True)
        with self.sessions.begin() as session:
            interrupted = session.scalars(
                select(Experiment).where(Experiment.status.in_(("running", "queued")))
            )
            for experiment in interrupted:
                reason = "Предыдущий процесс приложения завершился во время эксперимента."
                experiment.status = "failed"
                experiment.finished_at = now()
                session.add(LogEntry(experiment_id=experiment.id, time=now(), message=reason))
                running = session.scalars(
                    select(Run).where(Run.experiment_id == experiment.id, Run.status == "running")
                )
                for run in running:
                    run.status = "failed"
                    run.success = False
                    run.reason = reason
                    run.errors += 1
        self.worker = asyncio.create_task(self._work())

    async def close(self) -> None:
        self.stopping = True
        for experiment_id in list(self.pending):
            self.stop(experiment_id)
        if self.active_id is not None:
            self.stop(self.active_id)
        self.wake.set()
        if self.worker is not None:
            await self.worker

    def _check_queue(self) -> None:
        if self.stopping or len(self.pending) >= 10:
            raise StoreError("Очередь заполнена. Дождитесь завершения эксперимента.", 409)

    def enqueue(self, task: Task, request: ExperimentRequest) -> int:
        self._check_queue()
        selections = []
        for selection in request.selections:
            row = self.configs.get("agents", selection.agent_id)
            agent = AgentConfig.model_validate(row.document)
            if not self.agents.available(agent):
                raise StoreError(f"Для агента «{agent.name}» нет доступного адаптера.", 422)
            model_id = selection.model_id or agent.model
            if not model_id:
                raise StoreError(f"Выберите модель для агента «{agent.name}».", 422)
            row = self.configs.get("models", model_id)
            selections.append(
                RunSettings(
                    agent=agent,
                    model=ModelConfig.model_validate(row.document),
                    max_steps=request.max_steps or agent.settings.max_steps,
                    timeout=request.timeout or agent.settings.timeout,
                    tools=[tool for tool in agent.tools if tool in task.tools],
                )
            )

        return self._enqueue(Job(task, selections, request.repeats), {
            "timeout": request.timeout,
            "max_steps": request.max_steps,
            "demo": any(selection.model.provider == "demo" for selection in selections),
        })

    def enqueue_cli(self, task: Task, request: CliComparisonRequest) -> int:
        self._check_queue()
        timeout = request.timeout or 300
        selections = []
        for selection in request.selections:
            agent = resolve_cli(selection.agent_id)
            if agent is None:
                raise StoreError("Выбранный CLI недоступен. Проверьте установку и PATH.", 422)
            selections.append(CliRunSettings(agent, selection.model, timeout))
        return self._enqueue(Job(task, selections, request.repeats), {
            "mode": "cli",
            "timeout": timeout,
            "demo": False,
        })

    def _enqueue(self, job: Job, settings: dict) -> int:
        with self.sessions.begin() as session:
            experiment = Experiment(
                task_id=job.task.id,
                task_name=job.task.name,
                status="queued",
                created_at=now(),
                settings={
                    **settings,
                    "repeats": job.repeats,
                    "task": task_info(job.task),
                    "selections": [selection.snapshot() for selection in job.selections],
                },
            )
            session.add(experiment)
            session.flush()
            experiment_id = experiment.id
            session.add(LogEntry(experiment_id=experiment_id, time=now(), message="В очереди."))
        self.pending[experiment_id] = job
        self.wake.set()
        return experiment_id

    def stop(self, experiment_id: int) -> str:
        if self.pending.pop(experiment_id, None) is not None:
            self._finish(experiment_id, "cancelled", "Эксперимент остановлен до запуска.")
            return "cancelled"
        if self.active_id == experiment_id and self.active and not self.active.done():
            if not self.active.cancelling():
                self._log(experiment_id, "Запрошена остановка.")
                self.active.cancel()
            return "running"
        return self._get(experiment_id).status

    async def _work(self) -> None:
        while not self.stopping:
            if not self.pending:
                self.wake.clear()
                await self.wake.wait()
                continue
            experiment_id = next(iter(self.pending))
            job = self.pending.pop(experiment_id)
            self.active_id = experiment_id
            self.active = asyncio.create_task(self._execute(experiment_id, job))
            try:
                await self.active
            except asyncio.CancelledError:
                self._finish(experiment_id, "cancelled", "Эксперимент остановлен.")
            except Exception:
                self._finish(experiment_id, "failed", "Не удалось завершить эксперимент из-за внутренней ошибки.")
            else:
                self._finish(experiment_id, "completed", "Эксперимент завершён.")
            finally:
                self.active = None
                self.active_id = None

    async def _execute(self, experiment_id: int, job: Job) -> None:
        with self.sessions.begin() as session:
            session.get(Experiment, experiment_id).status = "running"
        self._log(experiment_id, f"Запуск эксперимента №{experiment_id}. Задача — {job.task.name}.")
        for repetition in range(1, job.repeats + 1):
            for selection in job.selections:
                await self._run(experiment_id, job.task, selection, repetition)
                await asyncio.sleep(0)

    async def _run(
        self, experiment_id: int, task: Task, selection: RunSettings | CliRunSettings, repetition: int
    ) -> None:
        snapshot = selection.snapshot()
        agent, model = snapshot["agent"], snapshot["model"]
        cli = isinstance(selection, CliRunSettings)
        secret_names = (
            ("CURSOR_API_KEY", "XAI_API_KEY", "CODEX_API_KEY", "OPENAI_API_KEY")
            if cli else (model.get("api_key_env"),)
        )
        secrets = [value for name in secret_names if name and (value := os.environ.get(name))]

        def redacted(message: str | None) -> str | None:
            if message:
                for secret in secrets:
                    message = message.replace(secret, "[скрыто]")
            return message

        def log(message: str) -> None:
            self._log(experiment_id, redacted(message))

        with self.sessions.begin() as session:
            run = Run(
                experiment_id=experiment_id,
                agent_id=agent["id"],
                agent_name=agent["name"],
                model_id=model["id"],
                model_name=model["name"],
                repetition=repetition,
                status="running",
            )
            session.add(run)
        run_id = run.id
        log(f"Повтор {repetition}. Агент — {agent['name']}. Модель — {model['name']}.")
        if model["provider"] == "demo":
            log("Используется сценарный демонстрационный провайдер.")

        started = time.monotonic()
        context = None
        cli_result: CliResult | None = None
        answer = None
        evaluation = None
        reason = "Агент вернул итоговый ответ."
        status = "completed"
        success = False
        extra_errors = 0
        try:
            async with asyncio.timeout(selection.timeout):
                temp_root = None if cli else self.work_root
                prefix = f"agentbench-cli-{run_id}-" if cli else f"run-{run_id}-"
                with TemporaryDirectory(prefix=prefix, dir=temp_root) as directory:
                    workspace = Path(directory)
                    task.prepare(workspace)
                    if isinstance(selection, CliRunSettings):
                        cli_result = await run_cli(selection.agent, task, workspace, selection.model, log)
                        answer = cli_result.answer
                    else:
                        context = RunContext(
                            task=task,
                            workspace=workspace,
                            provider=make_provider(selection.model),
                            allowed_tools=selection.tools,
                            max_steps=selection.max_steps,
                            log=log,
                        )
                        answer = await self.agents.run(selection.agent, context)
                    checked = task.evaluate(workspace, answer)
                    evaluation, success = checked.detail, checked.success
                    if time.monotonic() - started > selection.timeout:
                        raise TimeoutError
        except asyncio.CancelledError:
            status, success, reason = "cancelled", None, "Остановлено пользователем."
            raise
        except TimeoutError:
            status, success, reason, extra_errors = "failed", False, "Превышено время выполнения.", 1
            evaluation = None
        except (StepLimitReached, AgentError, TaskError, CliAgentError) as exc:
            status, success, reason = "failed", False, str(exc)
            extra_errors = int(not getattr(exc, "counted", False))
        except Exception:
            status, success, reason, extra_errors = "failed", False, "Внутренняя ошибка выполнения.", 1
        finally:
            duration = round(time.monotonic() - started, 3)
            metrics = context.metrics if context else None
            with self.sessions.begin() as session:
                run = session.get(Run, run_id)
                run.status = status
                run.success = success
                run.duration = duration
                run.reason = redacted(reason)
                run.answer = redacted(answer)
                run.evaluation = redacted(evaluation)
                run.errors = extra_errors
                if cli_result is not None:
                    run.input_tokens = cli_result.input_tokens
                    run.output_tokens = cli_result.output_tokens
                    if cli_result.model:
                        run.model_name = redacted(cli_result.model)
                if metrics:
                    run.steps = metrics.steps
                    run.llm_calls = metrics.llm_calls
                    run.tool_calls = metrics.tool_calls
                    run.errors += metrics.errors
                    if metrics.llm_calls:
                        run.input_tokens = metrics.input_tokens
                        run.output_tokens = metrics.output_tokens
            log(reason)
            if evaluation is not None:
                result = "успешно" if success else "неуспешно"
                log(f"Проверка — {result}. {evaluation}")

    def _log(self, experiment_id: int, message: str) -> None:
        with self.sessions.begin() as session:
            session.add(LogEntry(experiment_id=experiment_id, time=now(), message=message))

    def _finish(self, experiment_id: int, status: str, message: str) -> None:
        with self.sessions.begin() as session:
            experiment = session.get(Experiment, experiment_id)
            experiment.status = status
            experiment.finished_at = now()
            session.add(LogEntry(experiment_id=experiment_id, time=now(), message=message))

    def _get(self, experiment_id: int) -> Experiment:
        with self.sessions() as session:
            experiment = session.get(Experiment, experiment_id)
        if experiment is None:
            raise StoreError("Эксперимент не найден.", 404)
        return experiment

    def list(self) -> list[dict]:
        with self.sessions() as session:
            items = session.scalars(select(Experiment).order_by(Experiment.id.desc()))
            return [experiment_header(item) for item in items]

    def detail(self, experiment_id: int, after: int = 0) -> dict:
        experiment = self._get(experiment_id)
        providers = {
            entry["model"]["id"]: entry["model"]["provider"]
            for entry in experiment.settings["selections"]
        }
        with self.sessions() as session:
            logs = session.scalars(
                select(LogEntry)
                .where(LogEntry.experiment_id == experiment_id, LogEntry.id > after)
                .order_by(LogEntry.id)
            )
            log_items = [{"id": log.id, "time": log.time, "message": log.message} for log in logs]
            runs = session.scalars(
                select(Run).where(Run.experiment_id == experiment_id).order_by(Run.id)
            )
            mode = experiment.settings.get("mode")
            run_items = [
                run_record(
                    run, experiment.task_name, providers[run.model_id], mode=mode,
                )
                for run in runs
            ]
        return {
            **experiment_header(experiment),
            "finished_at": experiment.finished_at,
            "settings": experiment.settings,
            "logs": log_items,
            "runs": run_items,
            "comparison": comparisons(run_items),
        }


def task_info(task: Task) -> dict:
    return {
        "id": task.id,
        "name": task.name,
        "description": task.description,
        "constraints": task.constraints,
        "tools": task.tools,
        "inputs": task.inputs,
        "sha256": task.fingerprint,
    }


def experiment_header(experiment: Experiment) -> dict:
    result = {
        "id": experiment.id,
        "task_id": experiment.task_id,
        "task_name": experiment.task_name,
        "status": experiment.status,
        "created_at": experiment.created_at,
        "demo": experiment.settings.get("demo", False),
    }
    if mode := experiment.settings.get("mode"):
        result["mode"] = mode
    return result


def run_record(run: Run, task_name: str, provider: str, *, mode: str | None = None) -> dict:
    result = {
        column.name: getattr(run, column.name)
        for column in Run.__table__.columns
        if column.name != "experiment_id"
    }
    if mode == "ide":
        result.update(steps=None, llm_calls=None, tool_calls=None, errors=None)
    if mode == "cli":
        result.update(steps=None, llm_calls=None, tool_calls=None)
    return {**result, "task_name": task_name, "model_provider": provider, "demo": provider == "demo"}


def comparisons(runs: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for run in runs:
        if run["status"] in {"completed", "failed"}:
            groups[(run["agent_id"], run["model_id"])].append(run)
    result = []
    for (agent_id, model_id), group in groups.items():
        completed_models = {run["model_name"] for run in group if run["status"] == "completed"}
        durations = [run["duration"] for run in group if run["duration"] is not None]
        steps = [run["steps"] for run in group if run["steps"] is not None]
        tool_calls = [run["tool_calls"] for run in group if run["tool_calls"] is not None]
        tokens = [
            run["input_tokens"] + run["output_tokens"]
            for run in group
            if run["input_tokens"] is not None and run["output_tokens"] is not None
        ]
        result.append({
            "agent_id": agent_id,
            "agent_name": group[0]["agent_name"],
            "model_id": model_id,
            "model_name": ", ".join(sorted(completed_models)) if completed_models else group[0]["model_name"],
            "model_provider": group[0]["model_provider"],
            "demo": group[0]["demo"],
            "runs": len(group),
            "success_rate": sum(run["success"] is True for run in group) / len(group),
            "average_duration": round(mean(durations), 3) if durations else None,
            "average_steps": round(mean(steps), 2) if steps else None,
            "average_tool_calls": round(mean(tool_calls), 2) if tool_calls else None,
            "average_tokens": round(mean(tokens), 2) if tokens else None,
            "token_sample_size": len(tokens),
        })
    return result


CSV_COLUMNS = {
    "agent_id": "ID агента",
    "agent_name": "Агент",
    "model_id": "ID модели",
    "model_name": "Модель",
    "model_provider": "Провайдер",
    "demo": "Сценарный запуск",
    "task_name": "Задача",
    "repetition": "Повтор",
    "status": "Состояние",
    "success": "Успех",
    "duration": "Время (с)",
    "steps": "Шаги",
    "llm_calls": "Вызовы LLM",
    "tool_calls": "Вызовы инструментов",
    "input_tokens": "Входные токены",
    "output_tokens": "Выходные токены",
    "errors": "Ошибки",
    "reason": "Причина завершения",
    "evaluation": "Проверка",
    "answer": "Итоговый ответ",
}


def csv_export(detail: dict) -> bytes:
    def cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["Эксперимент", "Сценарный эксперимент", *CSV_COLUMNS.values()])
    for run in detail["runs"]:
        writer.writerow([detail["id"], detail["demo"], *(cell(run[key]) for key in CSV_COLUMNS)])
    return buffer.getvalue().encode("utf-8-sig")
