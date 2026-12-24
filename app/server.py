import hashlib
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .agents import AgentRegistry
from .cli_agents import list_cli_agents
from .config import ConfigError, MAX_CONFIG_BYTES, dump_config, parse_config
from .config_store import SCHEMAS, ConfigurationStore, StoreError
from .database import create_database
from .experiments import CliComparisonRequest, ExperimentRequest, ExperimentRunner, csv_export, task_info
from .ide_comparisons import IDEComparisonRequest, IDEComparisons, IDEResultRequest
from .providers import ProviderError, make_provider
from .task_tools import TaskError, TaskRegistry

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = Path(__file__).resolve().parent


def create_app(root: Path = PROJECT_ROOT, data_dir: Path | None = None) -> FastAPI:
    data = data_dir if data_dir is not None else root / "data"
    ide_work_root = data / "work"
    if data_dir is None:
        profile = Path(os.environ["LOCALAPPDATA"]) if os.environ.get("LOCALAPPDATA") else Path.home()
        project_id = hashlib.sha256(os.fsencode(data.resolve())).hexdigest()[:16]
        ide_work_root = profile / "AgentBench" / "workspaces" / project_id

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        load_dotenv(root / ".env")
        engine, sessions = create_database(data / "agentbench.sqlite3")
        try:
            configs = ConfigurationStore(sessions)
            configs.load_files(root / "configs")
            tasks = TaskRegistry(root / "tasks")
            agents = AgentRegistry()
            runner = ExperimentRunner(sessions, configs, agents, data / "work")
            application.state.configs = configs
            application.state.tasks = tasks
            application.state.agents = agents
            application.state.runner = runner
            application.state.ide = IDEComparisons(sessions, tasks, ide_work_root)
            await runner.start()
            try:
                yield
            finally:
                await runner.close()
        finally:
            engine.dispose()

    application = FastAPI(
        title="AgentBench", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
    )
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    application.mount("/static", StaticFiles(directory=APP_ROOT / "static"), name="static")
    templates = Jinja2Templates(directory=APP_ROOT / "templates")

    @application.middleware("http")
    async def local_origin(request: Request, call_next):
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            allowed = f'{request.url.scheme}://{request.headers.get("host")}'
            if origin is not None and origin != allowed:
                return JSONResponse({"detail": "Запрос получен с другого сайта."}, status_code=403)
        return await call_next(request)

    @application.exception_handler(StoreError)
    async def store_error(_request, exc: StoreError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status)

    @application.exception_handler(ConfigError)
    async def config_error(_request, exc: ConfigError):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @application.exception_handler(RequestValidationError)
    async def invalid_request(_request, exc: RequestValidationError):
        fields = {
            "task_id": "задание",
            "selections": "выбранные агенты",
            "agent_id": "агент",
            "model_id": "модель",
            "model": "ID модели в CLI",
            "repeats": "число повторов (от 1 до 10)",
            "timeout": "время (от 1 до 3600 секунд)",
            "max_steps": "число шагов (от 1 до 100)",
            "file": "файл",
            "format": "формат экспорта",
            "answer": "итоговый ответ",
            "failure_reason": "причина неуспеха",
            "duration": "длительность (от 0 до 86400 секунд)",
        }
        issues = []
        for error in exc.errors():
            if error["type"] == "value_error" and not error["loc"][1:]:
                issue = str(error.get("ctx", {}).get("error", "Проверьте параметры."))
            else:
                labels = [fields[key] for key in error["loc"] if key in fields]
                issue = f"Проверьте поле «{labels[-1]}»." if labels else "Некорректные данные запроса."
            if issue not in issues:
                issues.append(issue)
        return JSONResponse({"detail": " ".join(issues)}, status_code=422)

    @application.get("/")
    async def index():
        return RedirectResponse("/configuration", status_code=303)

    @application.get("/configuration")
    async def configuration(request: Request):
        return templates.TemplateResponse(request=request, name="configuration.html")

    @application.get("/testing")
    async def testing(request: Request):
        return templates.TemplateResponse(request=request, name="testing.html")

    state = application.state

    def schema_for(kind: str):
        if kind not in SCHEMAS:
            raise StoreError("Раздел конфигурации не найден.", 404)
        return SCHEMAS[kind]

    def config_payload(row) -> dict:
        if row.kind == "models":
            return dict(row.document, status=row.status, status_message=row.status_message)
        available = state.agents.available(SCHEMAS["agents"].model_validate(row.document))
        message = None if available else "Внешний адаптер в этой установке недоступен."
        return dict(row.document, available=available, status_message=message)

    @application.get("/api/tasks")
    async def tasks():
        return {
            "items": [task_info(task) for task in state.tasks.list()],
            "warnings": state.tasks.warnings,
        }

    @application.get("/api/experiments")
    async def history():
        return {"items": state.runner.list()}

    @application.post("/api/experiments", status_code=201)
    async def enqueue(payload: ExperimentRequest):
        try:
            task = state.tasks.get(payload.task_id)
        except (TaskError, KeyError):
            raise StoreError("Задача не найдена.", 404) from None
        return {"id": state.runner.enqueue(task, payload)}

    @application.get("/api/cli-agents")
    async def cli_agents():
        return {"items": list_cli_agents()}

    @application.post("/api/cli-comparisons", status_code=201)
    async def create_cli_comparison(payload: CliComparisonRequest):
        try:
            task = state.tasks.get(payload.task_id)
        except TaskError:
            raise StoreError("Задача не найдена.", 404) from None
        return {"id": state.runner.enqueue_cli(task, payload)}

    @application.get("/api/experiments/{experiment_id}")
    async def experiment(experiment_id: int, after: int = Query(default=0, ge=0)):
        detail = state.runner.detail(experiment_id, after)
        return state.ide.add_workspaces(detail) if detail.get("mode") == "ide" else detail

    @application.post("/api/experiments/{experiment_id}/stop")
    async def stop(experiment_id: int):
        status = state.runner.stop(experiment_id)
        if status == "awaiting_manual":
            status = state.ide.stop(experiment_id)
        return {"status": status}

    @application.post("/api/ide-comparisons", status_code=201)
    async def create_ide_comparison(payload: IDEComparisonRequest):
        try:
            task = state.tasks.get(payload.task_id)
        except TaskError:
            raise StoreError("Задача не найдена.", 404) from None
        return {"id": state.ide.create(task, payload)}

    @application.post("/api/ide-comparisons/{experiment_id}/runs/{run_id}/prepare")
    async def prepare_ide_run(experiment_id: int, run_id: int):
        return {"workspace": str(state.ide.prepare(experiment_id, run_id))}

    @application.post("/api/ide-comparisons/{experiment_id}/runs/{run_id}/finish")
    async def finish_ide_run(experiment_id: int, run_id: int, payload: IDEResultRequest):
        state.ide.finish(experiment_id, run_id, payload)
        return {"id": run_id}

    @application.get("/api/experiments/{experiment_id}/export")
    async def result_export(experiment_id: int, format: str = "csv"):
        detail = state.runner.detail(experiment_id)
        name = f"experiment-{experiment_id}"
        if format == "csv":
            return download(csv_export(detail), f"{name}.csv", "text/csv")
        if format == "json":
            content = json.dumps(detail, ensure_ascii=False, indent=2)
            return download(content, f"{name}.json", "application/json")
        raise StoreError("Доступные форматы экспорта — CSV и JSON.", 422)

    @application.get("/api/{kind}")
    async def list_configs(kind: str):
        schema_for(kind)
        return {
            "items": [config_payload(row) for row in state.configs.list(kind)],
            "warnings": state.configs.warnings[kind],
        }

    @application.post("/api/{kind}", status_code=201)
    async def save_config(kind: str, payload: dict):
        schema_for(kind)
        return config_payload(state.configs.save_json(kind, payload))

    @application.post("/api/{kind}/import", status_code=201)
    async def import_config(kind: str, file: UploadFile = File()):
        schema = schema_for(kind)
        try:
            raw = await file.read(MAX_CONFIG_BYTES + 1)
            config = parse_config(raw, file.filename or "", schema)
        finally:
            await file.close()
        return config_payload(state.configs.save(kind, config))

    @application.put("/api/{kind}/{config_id}")
    async def update_config(kind: str, config_id: str, payload: dict):
        schema_for(kind)
        return config_payload(state.configs.save_json(kind, payload, config_id))

    @application.delete("/api/{kind}/{config_id}", status_code=204)
    async def delete_config(kind: str, config_id: str):
        schema_for(kind)
        state.configs.delete(kind, config_id)
        return Response(status_code=204)

    @application.get("/api/{kind}/{config_id}/export")
    async def config_export(kind: str, config_id: str, format: str = "yaml"):
        schema = schema_for(kind)
        row = state.configs.get(kind, config_id)
        config = schema.model_validate(row.document)
        content = dump_config(config, format)
        media_type = "application/json" if format == "json" else "application/yaml"
        return download(content, f"{row.id}.{format}", media_type)

    @application.post("/api/models/{config_id}/check")
    async def check_model(config_id: str):
        row = state.configs.get("models", config_id)
        model = SCHEMAS["models"].model_validate(row.document)
        try:
            message = await make_provider(model).check()
        except ProviderError as exc:
            status, message = "unavailable", str(exc)
        else:
            status = "available"
        state.configs.set_check(config_id, row.revision, status, message)
        return {"status": status, "status_message": message}

    return application


def download(content: str | bytes, filename: str, media_type: str) -> Response:
    return Response(
        content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


app = create_app()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
