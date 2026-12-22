import asyncio
import csv
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.server import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1") as session:
        yield session


def wait_for_experiment(client, experiment_id):
    for _ in range(150):
        response = client.get(f"/api/experiments/{experiment_id}")
        assert response.status_code == 200
        detail = response.json()
        if detail["status"] in {"completed", "cancelled", "failed"}:
            return detail
        time.sleep(0.025)
    raise AssertionError(f"Experiment {experiment_id} did not finish")


def start_experiment(client, task_id, selections, **options):
    response = client.post(
        "/api/experiments", json={"task_id": task_id, "selections": selections, **options}
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_two_pages_and_validation(client):
    assert client.get("/", follow_redirects=False).headers["location"] == "/configuration"
    for path in ("/configuration", "/testing"):
        page = client.get(path)
        assert page.status_code == 200
        assert page.text.count('aria-current="page"') == 1
        assert 'lang="ru"' in page.text
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404
    assert client.get("/api/tasks").json()["warnings"] == []
    assert len(client.get("/api/tasks").json()["items"]) == 5
    assert client.post("/api/experiments", json={"repeats": 0}).status_code == 422
    assert client.post("/api/models", json={}, headers={"Origin": "https://other.invalid"}).status_code == 403


def test_config_import_switch_export_and_delete(client):
    config = b"id: test_ollama\nname: Test Ollama\nprovider: ollama\nmodel: example\n"
    response = client.post("/api/models/import", files={"file": ("model.yaml", config)})
    assert response.status_code == 201, response.text
    assert response.json()["status"] == "unchecked"
    assert client.post("/api/models/import", files={"file": ("model.yaml", config)}).status_code == 409
    malformed = b"id: error\nname: [\n"
    bad = client.post("/api/models/import", files={"file": ("bad.yaml", malformed)})
    assert bad.status_code == 422 and "YAML" in bad.json()["detail"]

    original = client.get("/api/agents/demo_react/export?format=json")
    assert original.status_code == 200
    agent = original.json()
    agent["model"] = "test_ollama"
    response = client.put("/api/agents/demo_react", json=agent)
    assert response.status_code == 200 and response.json()["model"] == "test_ollama"
    response = client.get("/api/agents/demo_react/export")
    assert "model: test_ollama" in response.text
    assert client.delete("/api/models/test_ollama").status_code == 409
    assert client.delete("/api/agents/demo_react").status_code == 204
    assert client.delete("/api/models/test_ollama").status_code == 204


def test_new_and_edited_disk_configs_load_on_startup(tmp_path):
    models = tmp_path / "configs" / "models"
    models.mkdir(parents=True)
    path = models / "project_model.json"
    document = {"id": "project_model", "name": "First", "provider": "ollama", "model": "qwen"}
    path.write_text(json.dumps(document), encoding="utf-8")
    (models / "invalid.yaml").write_text("name: [", encoding="utf-8")
    with TestClient(create_app(root=tmp_path), base_url="http://127.0.0.1") as session:
        models_response = session.get("/api/models").json()
        assert models_response["items"][0]["name"] == "First"
        assert "invalid.yaml" in models_response["warnings"][0]
    path.write_text(json.dumps(dict(document, name="Second")), encoding="utf-8")
    with TestClient(create_app(root=tmp_path), base_url="http://127.0.0.1") as session:
        assert session.get("/api/models").json()["items"][0]["name"] == "Second"


def test_demo_benchmark_metrics_persistence_and_csv(tmp_path):
    selections = [{"agent_id": agent} for agent in ("demo_react", "demo_plan", "demo_graph")]
    with TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1") as client:
        experiment_id = start_experiment(client, "fix_code", selections, repeats=2)
        detail = wait_for_experiment(client, experiment_id)
        assert detail["status"] == "completed" and detail["demo"] is True
        assert len(detail["settings"]["task"]["sha256"]) == 64
        assert len(detail["runs"]) == 6 and len(detail["comparison"]) == 3
        for run in detail["runs"]:
            assert run["success"] is True and run["duration"] >= 0
            assert run["steps"] == run["llm_calls"] >= 3
            assert run["tool_calls"] == 2 and run["errors"] == 0
            assert run["input_tokens"] is None and run["output_tokens"] is None
            assert "pricing.py" in run["answer"] and run["evaluation"]
        assert all(row["success_rate"] == 1 and row["runs"] == 2 for row in detail["comparison"])
        assert all(row["average_tokens"] is None for row in detail["comparison"])
        assert any("write_file" in line["message"] for line in detail["logs"])
        last_log = detail["logs"][-1]
        assert client.get(f"/api/experiments/{experiment_id}?after={last_log['id']}").json()["logs"] == []
        assert client.get(f"/api/experiments/{experiment_id}/export?format=json").json() == detail
        download = client.get(f"/api/experiments/{experiment_id}/export?format=csv")
        records = list(csv.DictReader(io.StringIO(download.content.decode("utf-8-sig"))))
        assert len(records) == 6 and records[0]["Входные токены"] == ""
        assert records[0]["Вызовы инструментов"] == "2"
        assert not list((tmp_path / "work").iterdir())
        assert client.delete("/api/agents/demo_graph").status_code == 204

    with TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1") as client:
        assert client.get("/api/experiments").json()["items"][0]["id"] == experiment_id
        assert client.get(f"/api/experiments/{experiment_id}").json() == detail
        assert all(item["id"] != "demo_graph" for item in client.get("/api/agents").json()["items"])


@pytest.fixture
def compatible_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), payload))
            content = payload["messages"][-1]["content"]
            if "Верните короткий ответ" in content:
                reply = '{"ok":true}'
            elif "TOOL_RESULT" not in content:
                reply = '{"tool":"parse_json","args":{"path":"service.json"}}'
            else:
                reply = '{"final":"=parameter=timeout_ms, observed_value=-200, recommended_value=2500"}'
            data = json.dumps({
                "choices": [{"message": {"content": reply}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 5},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, _format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", requests
        finally:
            server.shutdown()
            thread.join()


def test_live_http_model_check_and_override(client, monkeypatch, compatible_server):
    base_url, calls = compatible_server
    secret = "local-test-secret-123"
    monkeypatch.setenv("AGENTBENCH_FAKE_KEY", secret)
    config = {
        "id": "test_http", "name": "HTTP test model", "model": "example",
        "provider": "openai_compatible", "base_url": base_url, "api_key_env": "AGENTBENCH_FAKE_KEY",
    }
    created = client.post("/api/models", json=config)
    assert created.status_code == 201 and created.json()["status"] == "unchecked"
    check = client.post("/api/models/test_http/check")
    assert check.status_code == 200 and check.json()["status"] == "available"
    assert secret not in client.get("/api/models/test_http/export").text

    experiment_id = start_experiment(
        client, "json_config", [{"agent_id": "demo_react", "model_id": "test_http"}]
    )
    detail = wait_for_experiment(client, experiment_id)
    run = detail["runs"][0]
    assert run["success"] is True and run["model_id"] == "test_http"
    assert run["input_tokens"] == 30 and run["output_tokens"] == 10
    assert detail["comparison"][0]["average_tokens"] == 40
    assert detail["demo"] is False
    assert len(calls) == 3 and all(path == "/v1/chat/completions" for path, _, _ in calls)
    assert all(header == f"Bearer {secret}" for _, header, _ in calls)
    assert secret not in json.dumps(detail)
    download = client.get(f"/api/experiments/{experiment_id}/export?format=csv")
    assert "'=parameter=timeout_ms" in download.text
    assert client.put("/api/models/test_http", json=config).json()["status"] == "unchecked"
    monkeypatch.delenv("AGENTBENCH_FAKE_KEY")
    assert client.post("/api/models/test_http/check").json()["status"] == "unavailable"


def test_stop_running_and_queued(client, monkeypatch):
    begun = threading.Event()

    class SlowProvider:
        async def complete(self, _messages):
            begun.set()
            await asyncio.sleep(60)

    monkeypatch.setattr("app.experiments.make_provider", lambda _config: SlowProvider())
    selections = [{"agent_id": "demo_react"}]
    running_id = start_experiment(client, "logs", selections)
    assert begun.wait(2)
    queued_id = start_experiment(client, "logs", selections)
    assert client.post(f"/api/experiments/{queued_id}/stop").json()["status"] == "cancelled"
    assert client.post(f"/api/experiments/{running_id}/stop").status_code == 200
    detail = wait_for_experiment(client, running_id)
    assert detail["status"] == "cancelled"
    assert detail["runs"][0]["status"] == "cancelled"
    assert detail["runs"][0]["success"] is None
    assert detail["runs"][0]["llm_calls"] == 1
    assert detail["comparison"] == []
    assert wait_for_experiment(client, queued_id)["runs"] == []


def test_run_timeout(client, monkeypatch):
    class SlowProvider:
        async def complete(self, _messages):
            await asyncio.sleep(60)

    monkeypatch.setattr("app.experiments.make_provider", lambda _config: SlowProvider())
    agent = client.get("/api/agents/demo_react/export?format=json").json()
    agent["settings"]["timeout"] = 0.1
    assert client.put("/api/agents/demo_react", json=agent).status_code == 200
    experiment_id = start_experiment(client, "logs", [{"agent_id": "demo_react"}])
    run = wait_for_experiment(client, experiment_id)["runs"][0]
    assert run["status"] == "failed"
    assert run["llm_calls"] == 1 and run["errors"] == 1
    assert run["reason"] == "Превышено время выполнения."


def test_step_limit_and_independent_failure(client):
    selected = [{"agent_id": "demo_react"}]
    experiment_id = start_experiment(client, "logs", selected, max_steps=1)
    detail = wait_for_experiment(client, experiment_id)
    assert detail["runs"][0]["status"] == "failed"
    assert detail["runs"][0]["steps"] == 1
    assert "предел" in detail["runs"][0]["reason"]

    agent = client.get("/api/agents/demo_react/export?format=json").json()
    agent["tools"] = ["list_files"]
    assert client.put("/api/agents/demo_react", json=agent).status_code == 200
    experiment_id = start_experiment(client, "logs", selected)
    run = wait_for_experiment(client, experiment_id)["runs"][0]
    assert run["status"] == "completed" and not run["success"]
    assert run["errors"] == 1 and run["evaluation"]


def start_ide_comparison(client, task_id, **options):
    response = client.post("/api/ide-comparisons", json={"task_id": task_id, **options})
    assert response.is_success, response.text
    experiment_id = response.json()["id"]
    detail = client.get(f"/api/experiments/{experiment_id}").json()
    return experiment_id, detail


def prepare_ide_run(client, experiment_id, run_id):
    response = client.post(f"/api/ide-comparisons/{experiment_id}/runs/{run_id}/prepare")
    assert response.is_success, response.text
    workspace = Path(response.json()["workspace"])
    assert workspace.is_absolute() and workspace.is_dir()
    return workspace


def finish_ide_run(client, experiment_id, run_id, answer, duration=None):
    return client.post(
        f"/api/ide-comparisons/{experiment_id}/runs/{run_id}/finish",
        json={"answer": answer, "duration": duration},
    )


def test_ide_comparison_records_panel_failure_without_an_answer(client):
    experiment_id, detail = start_ide_comparison(client, "cross_file", repeats=2)
    failed, successful, *pending = detail["runs"]

    def endpoint(run, action):
        return f"/api/ide-comparisons/{experiment_id}/runs/{run['id']}/{action}"

    failure = {"failure_reason": "Истёк предел времени", "duration": 120}
    assert client.post(endpoint(failed, "finish"), json=failure).status_code == 409
    for run in (failed, successful):
        assert client.post(endpoint(run, "prepare")).status_code == 200
    assert client.post(endpoint(failed, "finish"), json={"failure_reason": " "}).status_code == 422
    assert client.post(endpoint(failed, "finish"), json={**failure, "answer": "Итог"}).status_code == 422
    assert client.post(endpoint(failed, "finish"), json=failure).status_code == 200
    assert client.post(endpoint(failed, "finish"), json=failure).status_code == 200
    assert client.post(endpoint(failed, "finish"), json={**failure, "duration": 121}).status_code == 409
    assert finish_ide_run(
        client, experiment_id, successful["id"], "export_dir=/srv/reports/daily\nretention_days=14"
    ).status_code == 200
    assert client.post(f"/api/experiments/{experiment_id}/stop").status_code == 200

    saved = client.get(f"/api/experiments/{experiment_id}").json()
    by_id = {run["id"]: run for run in saved["runs"]}
    assert by_id[failed["id"]]["status"] == "failed"
    assert by_id[failed["id"]]["success"] is False
    assert by_id[failed["id"]]["duration"] == 120
    assert by_id[failed["id"]]["answer"] is None
    assert by_id[failed["id"]]["evaluation"] is None
    assert all(by_id[run["id"]]["status"] == "cancelled" for run in pending)
    assert sum("Истёк предел времени" in event["message"] for event in saved["logs"]) == 1
    assert {row["agent_id"]: row["success_rate"] for row in saved["comparison"]} == {
        failed["agent_id"]: 0.0, successful["agent_id"]: 1.0,
    }


def test_ide_comparison_scores_answers_and_exports_without_a_model_call(client, monkeypatch):
    def unexpected_provider(_config):
        pytest.fail("An IDE comparison must not call a model provider")

    monkeypatch.setattr("app.experiments.make_provider", unexpected_provider)
    experiment_id, detail = start_ide_comparison(
        client, "cross_file", repeats=2,
        cursor_model="Cursor visible model", codex_model="Codex visible model",
    )
    assert detail["mode"] == "ide" and detail["status"] == "awaiting_manual"
    assert detail["settings"]["answer_required"] is True
    prompt = detail["settings"]["prompt"]
    assert "рабочий каталог выгрузки" in prompt
    assert "/srv/reports/daily" not in prompt and "retention_days=14" not in prompt
    assert detail["comparison"] == []

    runs = detail["runs"]
    assert len({run["agent_id"] for run in runs}) == 2
    assert {(run["model_name"], run["repetition"]) for run in runs} == {
        (name, repetition)
        for name in ("Cursor visible model", "Codex visible model")
        for repetition in (1, 2)
    }
    assert all(run["status"] == "awaiting_workspace" for run in runs)
    assert finish_ide_run(client, experiment_id, runs[0]["id"], "before preparation").is_client_error

    outcomes = {
        ("Cursor visible model", 1): False, ("Cursor visible model", 2): True,
        ("Codex visible model", 1): True, ("Codex visible model", 2): True,
    }
    isolated_workspaces = set()
    for run in runs:
        run_id = run["id"]
        workspace = prepare_ide_run(client, experiment_id, run_id)
        assert workspace not in isolated_workspaces and not (workspace / "local-note.txt").exists()
        isolated_workspaces.add(workspace)
        copied_files = {
            file.relative_to(workspace).as_posix()
            for file in workspace.rglob("*")
            if file.is_file()
        }
        assert copied_files == {"app/dev.ini", "app/production.ini", "docs/operations.txt"}
        (workspace / "local-note.txt").write_text("one IDE run", encoding="utf-8")
        assert prepare_ide_run(client, experiment_id, run_id) == workspace
        assert (workspace / "local-note.txt").exists()

        pending = client.get(f"/api/experiments/{experiment_id}").json()
        prepared = next(item for item in pending["runs"] if item["id"] == run_id)
        assert prepared["status"] == "awaiting_result" and Path(prepared["workspace"]) == workspace
        assert finish_ide_run(client, experiment_id, run_id, " ").is_client_error

        passed = outcomes[run["model_name"], run["repetition"]]
        answer = (
            '{"export_dir":"/srv/reports/daily","retention_days":14}' if passed
            else "retention_days=14"
        )
        duration = 6.25 if run["model_name"] == "Cursor visible model" else None
        response = finish_ide_run(client, experiment_id, run_id, answer, duration)
        assert response.is_success, response.text

    detail = client.get(f"/api/experiments/{experiment_id}").json()
    assert detail["status"] == "completed"
    for run in detail["runs"]:
        assert run["status"] == "completed"
        assert run["success"] is outcomes[run["model_name"], run["repetition"]]
        assert run["evaluation"]
        assert all(run[metric] is None for metric in (
            "steps", "llm_calls", "tool_calls", "input_tokens", "output_tokens",
        ))
    by_model = {row["model_name"]: row for row in detail["comparison"]}
    assert by_model["Cursor visible model"]["success_rate"] == 0.5
    assert by_model["Cursor visible model"]["average_duration"] == 6.25
    assert by_model["Codex visible model"]["success_rate"] == 1
    assert by_model["Codex visible model"]["average_duration"] is None
    assert all(row["average_tokens"] is None for row in by_model.values())

    export = client.get(f"/api/experiments/{experiment_id}/export?format=json").json()
    assert all("workspace" not in run for run in export["runs"])
    assert export == {
        **detail,
        "runs": [{key: value for key, value in run.items() if key != "workspace"}
                 for run in detail["runs"]],
    }
    export = client.get(f"/api/experiments/{experiment_id}/export?format=csv")
    records = list(csv.DictReader(io.StringIO(export.content.decode("utf-8-sig"))))
    assert len(records) == 4 and {row["Модель"] for row in records} == set(by_model)
    assert all(row["Входные токены"] == "" and row["Вызовы инструментов"] == "" for row in records)


def test_ide_artifact_evaluation_is_scoped_to_the_prepared_workspace(client):
    experiment_id, detail = start_ide_comparison(client, "write_file", repeats=1)
    assert detail["settings"]["answer_required"] is False
    first, second = detail["runs"]
    foreign_id, _ = start_ide_comparison(client, "write_file", repeats=1)
    foreign = client.post(f"/api/ide-comparisons/{foreign_id}/runs/{first['id']}/prepare")
    assert foreign.status_code == 404

    first_workspace = prepare_ide_run(client, experiment_id, first["id"])
    second_workspace = prepare_ide_run(client, experiment_id, second["id"])
    for workspace in (first_workspace, second_workspace):
        assert [file.name for file in workspace.iterdir()] == ["requirements.txt"]
    (first_workspace / "settings.json").write_text(
        '{"host":"127.0.0.1","port":8080,"debug":false}', encoding="utf-8",
    )
    assert not (second_workspace / "settings.json").exists()
    redirected = client.post(
        f"/api/ide-comparisons/{experiment_id}/runs/{second['id']}/finish",
        json={"answer": "", "workspace": str(first_workspace)},
    )
    assert redirected.status_code == 422
    assert finish_ide_run(client, experiment_id, first["id"], "", -1).status_code == 422
    response = finish_ide_run(client, experiment_id, first["id"], "")
    assert response.is_success, response.text
    response = finish_ide_run(client, experiment_id, second["id"], "Файл создан.")
    assert response.is_success, response.text

    detail = client.get(f"/api/experiments/{experiment_id}").json()
    assert detail["status"] == "completed"
    assert [run["success"] for run in detail["runs"]] == [True, False]


def test_ide_comparison_resumes_after_restart_and_stops_pending_runs(tmp_path):
    with TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1") as session:
        experiment_id, detail = start_ide_comparison(session, "cross_file", repeats=2)
        finished, prepared, *_ = detail["runs"]
        prepare_ide_run(session, experiment_id, finished["id"])
        workspace = prepare_ide_run(session, experiment_id, prepared["id"])
        response = finish_ide_run(
            session, experiment_id, finished["id"], "/srv/reports/daily\nretention_days = 14"
        )
        assert response.is_success, response.text

    with TestClient(create_app(data_dir=tmp_path), base_url="http://127.0.0.1") as session:
        detail = session.get(f"/api/experiments/{experiment_id}").json()
        assert detail["status"] == "awaiting_manual"
        assert prepare_ide_run(session, experiment_id, prepared["id"]) == workspace
        assert session.post(f"/api/experiments/{experiment_id}/stop").json()["status"] == "cancelled"
        detail = session.get(f"/api/experiments/{experiment_id}").json()
        assert detail["status"] == "cancelled"
        assert detail["runs"][0]["status"] == "completed" and detail["runs"][0]["success"] is True
        assert all(run["status"] == "cancelled" and run["success"] is None for run in detail["runs"][1:])
        assert finish_ide_run(session, experiment_id, prepared["id"], "late answer").is_client_error
