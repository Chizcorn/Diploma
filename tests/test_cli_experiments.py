import asyncio
import csv
import io
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import cli_agents as cli_adapter
from app.cli_agents import CliAgent, CliAgentError, CliResult
from app.server import PROJECT_ROOT, create_app
from app.task_tools import TaskRegistry


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1") as session:
        yield session


@pytest.fixture
def cli_agents(monkeypatch, tmp_path):
    agents = {
        "cursor_cli": CliAgent("cursor_cli", "Cursor Agent CLI", tmp_path / "cursor.exe"),
        "codex_cli": CliAgent("codex_cli", "Codex CLI", tmp_path / "codex.exe"),
    }
    monkeypatch.setattr("app.experiments.resolve_cli", agents.get)
    return agents


def _start_cli(client, selections=None, **options):
    if selections is None:
        selections = [{"agent_id": "cursor_cli"}]
    return client.post(
        "/api/cli-comparisons",
        json={"task_id": "fix_code", "selections": selections, **options},
    )


def _wait_for_experiment(client, experiment_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(f"/api/experiments/{experiment_id}")
        assert response.status_code == 200
        detail = response.json()
        if detail["status"] in {"completed", "cancelled", "failed"}:
            return detail
        time.sleep(0.025)
    raise AssertionError(f"Experiment {experiment_id} did not finish")


def test_cli_capabilities_have_agent_ids_and_availability(client):
    response = client.get("/api/cli-agents")
    assert response.status_code == 200
    agents = response.json()["items"]
    assert {agent["id"] for agent in agents} == {"cursor_cli", "codex_cli"}
    assert all(agent["name"] and isinstance(agent["available"], bool) for agent in agents)


def test_grok_usage_limit_takes_precedence_over_sandbox_warning():
    stdout = b'{"type":"error","message":"Weekly usage limit reached. It resets in 6 days."}'
    stderr = b"warning: sandbox could not be applied: no sandbox enforcement for this platform"

    error = cli_adapter._failure(stdout, stderr, "cursor_cli")

    assert str(error) == "Провайдер CLI сообщил об исчерпании лимита запросов."


@pytest.mark.parametrize(("os_name", "prefers_mxc"), [("nt", True), ("posix", False)])
def test_codex_prefers_mxc_on_windows_with_workspace_sandbox(monkeypatch, tmp_path, os_name, prefers_mxc):
    monkeypatch.setattr(cli_adapter, "os", SimpleNamespace(name=os_name))
    monkeypatch.setattr(cli_adapter, "_executable", lambda path: path)
    agent = CliAgent("codex_cli", "Codex CLI", tmp_path / "codex.exe")
    task = TaskRegistry(PROJECT_ROOT / "tasks").get("fix_code")

    args, _ = cli_adapter._command(agent, task, tmp_path, None)

    options = list(zip(args, args[1:]))
    assert (("-c", "features.prefer_mxc=true") in options) is prefers_mxc
    assert ("--sandbox", "workspace-write") in options
    assert ("--ask-for-approval", "never") in options


def test_codex_child_environment_keeps_host_system_drive_on_windows(monkeypatch):
    host = {"SystemDrive": "D:", "AGENTBENCH_TEST_SECRET": "excluded"}
    monkeypatch.setattr(cli_adapter, "os", SimpleNamespace(name="nt", environ=host))

    assert cli_adapter._child_env("codex_cli") == {"SystemDrive": "D:"}
    assert cli_adapter._child_env("cursor_cli") == {}


def test_cli_default_model_groups_completed_and_failed_repeats(client, cli_agents, monkeypatch):
    attempts = 0

    async def run_cli(agent, task, workspace, model, log):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise CliAgentError("CLI не вернул результат.")
        (workspace / "pricing.py").write_text(
            "def total_price(unit_price, quantity):\n    return unit_price * quantity\n",
            encoding="utf-8",
        )
        return CliResult("Изменения сохранены.", 20, 5, "grok-4.7")

    monkeypatch.setattr("app.experiments.run_cli", run_cli)
    response = _start_cli(client, repeats=2)
    assert response.status_code == 201
    experiment = _wait_for_experiment(client, response.json()["id"])
    [comparison] = experiment["comparison"]
    assert comparison["runs"] == 2
    assert comparison["success_rate"] == 0.5
    assert comparison["model_name"] == "grok-4.7"
    assert comparison["token_sample_size"] == 1


def test_cli_comparison_runs_automatically_and_scores_saved_files(client, cli_agents, monkeypatch):
    original = PROJECT_ROOT / "tasks" / "04_fix" / "input" / "pricing.py"
    initial = original.read_bytes()
    workspaces = []
    model_requests = []

    async def run_cli(agent, task, workspace, model, log):
        assert task.id == "fix_code"
        assert not workspace.resolve().is_relative_to(PROJECT_ROOT.resolve())
        working_file = workspace / "pricing.py"
        assert working_file.read_bytes() == initial
        workspaces.append(workspace)
        model_requests.append((agent.id, model))
        log("Локальная проверка автоматического вызова.")
        if agent.id == "cursor_cli":
            working_file.write_text(
                "def total_price(unit_price, quantity):\n    return unit_price * quantity\n",
                encoding="utf-8",
            )
            return CliResult("Изменения внесены.", input_tokens=18, output_tokens=7, model="grok-reported")
        return CliResult("Изменения внесены.")

    monkeypatch.setattr("app.experiments.run_cli", run_cli)
    created = _start_cli(
        client,
        [{"agent_id": "cursor_cli", "model": "grok-test"}, {"agent_id": "codex_cli", "model": None}],
        repeats=2,
        timeout=None,
    )
    assert created.status_code == 201, created.text
    experiment_id = created.json()["id"]
    detail = _wait_for_experiment(client, experiment_id)

    assert detail["mode"] == detail["settings"]["mode"] == "cli"
    assert detail["status"] == "completed" and detail["demo"] is False
    assert len(detail["settings"]["task"]["sha256"]) == 64
    assert model_requests == [("cursor_cli", "grok-test"), ("codex_cli", None)] * 2
    assert len(workspaces) == len(set(workspaces)) == 4
    assert all(not workspace.exists() for workspace in workspaces)
    assert original.read_bytes() == initial
    assert [(run["repetition"], run["success"]) for run in detail["runs"]] == [
        (1, True), (1, False), (2, True), (2, False),
    ]
    assert all(run["status"] == "completed" for run in detail["runs"])
    assert all(run["duration"] >= 0 and run["evaluation"] for run in detail["runs"])
    assert all(
        run["steps"] is None and run["llm_calls"] is None and run["tool_calls"] is None
        for run in detail["runs"]
    )
    assert [(run["input_tokens"], run["output_tokens"]) for run in detail["runs"]] == [
        (18, 7), (None, None), (18, 7), (None, None),
    ]
    assert detail["runs"][0]["model_name"] == "grok-reported"
    comparison = {row["agent_id"]: row for row in detail["comparison"]}
    assert comparison["cursor_cli"]["success_rate"] == 1
    assert comparison["cursor_cli"]["average_tokens"] == 25
    assert comparison["codex_cli"]["success_rate"] == 0
    assert comparison["codex_cli"]["average_tokens"] is None

    history = client.get("/api/experiments").json()["items"]
    assert history[0]["id"] == experiment_id and history[0]["mode"] == "cli"
    assert any("Локальная проверка" in entry["message"] for entry in detail["logs"])
    assert client.get(f"/api/experiments/{experiment_id}/export?format=json").json() == detail
    download = client.get(f"/api/experiments/{experiment_id}/export?format=csv")
    records = list(csv.DictReader(io.StringIO(download.content.decode("utf-8-sig"))))
    assert len(records) == 4 and records[0]["Входные токены"] == "18"
    assert records[0]["Вызовы инструментов"] == records[1]["Выходные токены"] == ""


def test_cli_comparison_rejects_missing_executable_without_creating_partial_experiment(client, cli_agents):
    del cli_agents["codex_cli"]
    response = _start_cli(client, [{"agent_id": "cursor_cli"}, {"agent_id": "codex_cli"}])

    assert response.status_code == 422
    assert response.json()["detail"]
    assert client.get("/api/experiments").json()["items"] == []


def test_cli_comparison_can_stop_active_and_queued_runs(client, cli_agents, monkeypatch):
    started = threading.Event()
    ended = threading.Event()
    workspaces = []

    async def run_cli(_agent, _task, workspace, _model, _log):
        workspaces.append(workspace)
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            ended.set()

    monkeypatch.setattr("app.experiments.run_cli", run_cli)
    running = _start_cli(client)
    assert running.status_code == 201, running.text
    assert started.wait(2)
    waiting = _start_cli(client)
    assert waiting.status_code == 201, waiting.text
    running_id, waiting_id = running.json()["id"], waiting.json()["id"]

    stopped = client.post(f"/api/experiments/{waiting_id}/stop")
    assert stopped.status_code == 200 and stopped.json()["status"] == "cancelled"
    assert client.post(f"/api/experiments/{running_id}/stop").status_code == 200
    detail = _wait_for_experiment(client, running_id)
    assert ended.is_set() and len(workspaces) == 1 and not workspaces[0].exists()
    assert detail["status"] == detail["runs"][0]["status"] == "cancelled"
    assert detail["runs"][0]["success"] is None and detail["comparison"] == []
    assert _wait_for_experiment(client, waiting_id)["runs"] == []


def test_cli_comparison_applies_per_run_timeout(client, cli_agents, monkeypatch):
    ended = threading.Event()
    workspaces: list[Path] = []

    async def run_cli(_agent, _task, workspace, _model, _log):
        workspaces.append(workspace)
        try:
            await asyncio.sleep(60)
        finally:
            ended.set()

    monkeypatch.setattr("app.experiments.run_cli", run_cli)
    created = _start_cli(client, timeout=1)
    assert created.status_code == 201, created.text
    detail = _wait_for_experiment(client, created.json()["id"])
    assert ended.is_set() and len(workspaces) == 1 and not workspaces[0].exists()
    assert detail["status"] == "completed"
    assert detail["runs"][0]["status"] == "failed"
    assert detail["runs"][0]["success"] is False
    assert detail["runs"][0]["reason"] == "Превышено время выполнения."
