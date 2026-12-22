from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from .config_store import StoreError
from .database import Experiment, LogEntry, Run
from .experiments import now, task_info
from .task_tools import Task, TaskError, TaskRegistry, _workspace_path


class IDEComparisonRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=80)
    repeats: int = Field(default=1, ge=1, le=10)
    cursor_model: str | None = Field(default=None, max_length=120)
    codex_model: str | None = Field(default=None, max_length=120)


class IDEResultRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    answer: str = Field(default="", max_length=65_536)
    duration: float | None = Field(default=None, ge=0, le=86400)
    failure_reason: str | None = Field(default=None, min_length=1, max_length=500)


class IDEComparisons:
    def __init__(self, sessions, tasks: TaskRegistry, work_root: Path):
        self.sessions = sessions
        self.tasks = tasks
        self.work_root = work_root

    def create(self, task: Task, request: IDEComparisonRequest) -> int:
        profiles = (
            ("cursor_ide", "Cursor Agent", request.cursor_model),
            ("codex_ide", "Cursor с расширением Codex", request.codex_model),
        )
        selections = [
            {
                "agent": {"id": agent_id, "name": label},
                "model": {"id": agent_id, "name": (model or "").strip() or "Не указана", "provider": agent_id},
            }
            for agent_id, label, model in profiles
        ]
        prompt = f"{task.name}\n\n{task.description}"
        if task.constraints:
            prompt += "\n\nОграничения\n" + "\n".join(f"- {item}" for item in task.constraints)
        prompt += "\n\nРаботайте с файлами открытой рабочей папки."
        with self.sessions.begin() as session:
            experiment = Experiment(
                task_id=task.id,
                task_name=task.name,
                status="awaiting_manual",
                created_at=now(),
                settings={
                    "mode": "ide",
                    "demo": False,
                    "repeats": request.repeats,
                    "task": task_info(task),
                    "selections": selections,
                    "prompt": prompt,
                    "answer_required": task.check.type in {"answer_contains", "answer_fields"},
                },
            )
            session.add(experiment)
            session.flush()
            for repetition in range(1, request.repeats + 1):
                for selection in selections:
                    agent, model = selection["agent"], selection["model"]
                    session.add(Run(
                        experiment_id=experiment.id,
                        agent_id=agent["id"],
                        agent_name=agent["name"],
                        model_id=model["id"],
                        model_name=model["name"],
                        repetition=repetition,
                        status="awaiting_workspace",
                    ))
            self._log(session, experiment.id, "Создано ручное сравнение в Cursor.")
            return experiment.id

    def prepare(self, experiment_id: int, run_id: int) -> Path:
        with self.sessions.begin() as session:
            experiment, run = self._run(session, experiment_id, run_id)
            if run.status not in {"awaiting_workspace", "awaiting_result"}:
                raise StoreError("Рабочая папка для этого запуска уже закрыта.", 409)
            task = self._task(experiment)
            if run.status == "awaiting_result":
                workspace = self._workspace(run_id)
                if not workspace.is_dir():
                    raise StoreError("Рабочая папка запуска отсутствует.", 409)
                return workspace
            try:
                self.work_root.mkdir(parents=True, exist_ok=True)
                workspace = self._workspace(run_id)
                workspace.parent.mkdir(parents=True, exist_ok=True)
                if not workspace.is_dir():
                    with TemporaryDirectory(prefix="prepare-", dir=workspace.parent) as temp:
                        staging = Path(temp) / "workspace"
                        staging.mkdir()
                        task.prepare(staging)
                        staging.rename(workspace)
            except (OSError, TaskError) as exc:
                raise StoreError("Не удалось подготовить рабочую папку запуска.", 409) from exc
            run.status = "awaiting_result"
            self._log(session, experiment_id, f"Подготовлена папка запуска №{run_id} ({run.agent_name}).")
            return workspace

    def finish(self, experiment_id: int, run_id: int, request: IDEResultRequest) -> None:
        answer = request.answer.strip()
        failure = request.failure_reason.strip() if request.failure_reason is not None else None
        if failure is not None and (not failure or answer):
            raise StoreError("Для неуспеха укажите причину и оставьте итоговый ответ пустым.", 422)
        status = "completed" if failure is None else "failed"
        reason = "Результат внесён вручную из IDE." if failure is None else f"Панель IDE не выдала результат: {failure}"
        with self.sessions.begin() as session:
            experiment, run = self._run(session, experiment_id, run_id)
            if (
                run.status == status and run.answer == (answer if failure is None else None)
                and run.duration == request.duration and run.reason == reason
            ):
                return
            if run.status != "awaiting_result":
                raise StoreError("Результат можно добавить после подготовки рабочей папки.", 409)
            task = self._task(experiment)
            if failure is None:
                workspace = self._workspace(run_id)
                if not workspace.is_dir():
                    raise StoreError("Рабочая папка запуска отсутствует.", 409)
                if experiment.settings["answer_required"] and not answer:
                    raise StoreError("Для этой задачи нужен итоговый ответ агента.", 422)
                evaluation = task.evaluate(workspace, answer)
                run.success = evaluation.success
                run.answer = answer
                run.evaluation = evaluation.detail
                verdict = "успешно" if evaluation.success else "неуспешно"
                message = f"Проверка запуска №{run_id} — {verdict}. {evaluation.detail}"
            else:
                run.success = False
                message = f"Неуспех запуска №{run_id}. {reason}"
            run.status = status
            run.duration = request.duration
            run.reason = reason
            self._log(session, experiment_id, message)
            outstanding = session.scalar(select(Run.id).where(
                Run.experiment_id == experiment_id, Run.status.in_(("awaiting_workspace", "awaiting_result"))
            ).limit(1))
            if outstanding is None:
                experiment.status = "completed"
                experiment.finished_at = now()
                self._log(session, experiment_id, "Сравнение в Cursor завершено.")

    def stop(self, experiment_id: int) -> str:
        with self.sessions.begin() as session:
            experiment = self._experiment(session, experiment_id)
            if experiment.status == "awaiting_manual":
                unfinished = session.scalars(select(Run).where(
                    Run.experiment_id == experiment_id, Run.status.in_(("awaiting_workspace", "awaiting_result"))
                ))
                for run in unfinished:
                    run.status = "cancelled"
                    run.reason = "Запуск отменён пользователем."
                experiment.status = "cancelled"
                experiment.finished_at = now()
                self._log(session, experiment_id, "Ручное сравнение остановлено.")
            return experiment.status

    def add_workspaces(self, detail: dict) -> dict:
        for run in detail["runs"]:
            if run["status"] in {"awaiting_result", "completed", "failed"}:
                run["workspace"] = str(self.work_root.absolute() / "ide" / f"run-{run['id']}")
        return detail

    def _workspace(self, run_id: int) -> Path:
        try:
            return _workspace_path(self.work_root.absolute(), f"ide/run-{run_id}")
        except (TaskError, OSError) as exc:
            raise StoreError("Рабочая папка запуска недоступна.", 409) from exc

    def _task(self, experiment: Experiment) -> Task:
        try:
            task = self.tasks.get(experiment.task_id)
        except TaskError as exc:
            raise StoreError("Исходная задача эксперимента отсутствует.", 409) from exc
        if task.fingerprint != experiment.settings["task"]["sha256"]:
            raise StoreError("Исходные файлы или проверка задачи изменились после создания сравнения.", 409)
        return task

    @staticmethod
    def _experiment(session, experiment_id: int) -> Experiment:
        experiment = session.get(Experiment, experiment_id)
        if experiment is None or experiment.settings.get("mode") != "ide":
            raise StoreError("Сравнение в Cursor не найдено.", 404)
        return experiment

    def _run(self, session, experiment_id: int, run_id: int) -> tuple[Experiment, Run]:
        experiment = self._experiment(session, experiment_id)
        run = session.get(Run, run_id)
        if run is None or run.experiment_id != experiment_id:
            raise StoreError("Запуск не найден в этом сравнении.", 404)
        return experiment, run

    @staticmethod
    def _log(session, experiment_id: int, message: str) -> None:
        session.add(LogEntry(experiment_id=experiment_id, time=now(), message=message))
