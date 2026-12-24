import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from app.agents import AgentError, AgentRegistry, RunContext, StepLimitReached
from app.config import AgentConfig, ModelConfig
from app.providers import Completion, make_provider
from app.task_tools import FileTools, TaskError, TaskRegistry


TASKS_DIR = Path(__file__).resolve().parents[1] / "tasks"


@pytest.mark.parametrize("filename", ["../outside.txt", "..\\outside.txt", "C:outside.txt",
                                      "C:/outside.txt", "\\outside.txt", "inside.txt:stream", "NUL.txt"])
def test_file_tools_reject_unsafe_paths(tmp_path, filename):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("unchanged", encoding="utf-8")
    tools = FileTools(workspace, ["read_file", "write_file"])

    with pytest.raises(TaskError):
        tools.call("read_file", {"path": filename})
    with pytest.raises(TaskError):
        tools.call("write_file", {"path": filename, "content": "changed"})
    assert outside.read_text(encoding="utf-8") == "unchanged"
    assert list(workspace.iterdir()) == []


def test_file_tools_reject_symbolic_links(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("unchanged", encoding="utf-8")
    try:
        (workspace / "linked.txt").symlink_to(outside)
        (workspace / "other").symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("Операционная система не разрешает создание символических ссылок.")

    tools = FileTools(workspace, ["list_files", "read_file", "write_file"])
    assert tools.call("list_files", {}) == []
    with pytest.raises(TaskError, match="ссылк"):
        tools.call("read_file", {"path": "linked.txt"})
    with pytest.raises(TaskError, match="ссылк"):
        tools.call("write_file", {"path": "other/outside.txt", "content": "changed"})
    assert outside.read_text(encoding="utf-8") == "unchanged"


@pytest.mark.skipif(os.name != "nt", reason="Проверка точки соединения NTFS выполняется в Windows.")
def test_file_tools_reject_windows_junction(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    control = outside / "control.txt"
    control.write_text("unchanged", encoding="utf-8")
    link = workspace / "other"
    subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "New-Item -ItemType Junction -Path $env:AGENTBENCH_TEST_JUNCTION_PATH "
            "-Target $env:AGENTBENCH_TEST_JUNCTION_TARGET -ErrorAction Stop",
        ],
        env={
            **os.environ,
            "AGENTBENCH_TEST_JUNCTION_PATH": str(link),
            "AGENTBENCH_TEST_JUNCTION_TARGET": str(outside),
        },
        check=True, capture_output=True,
    )
    try:
        tools = FileTools(workspace, ["list_files", "read_file", "write_file"])
        assert tools.call("list_files", {}) == []
        with pytest.raises(TaskError, match="ссылк"):
            tools.call("read_file", {"path": "other/control.txt"})
        with pytest.raises(TaskError, match="ссылк"):
            tools.call("write_file", {"path": "other/control.txt", "content": "changed"})
        assert control.read_text(encoding="utf-8") == "unchanged"
    finally:
        link.rmdir()


def test_file_tools_reject_hard_links(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("unchanged", encoding="utf-8")
    try:
        os.link(outside, workspace / "linked.txt")
    except OSError:
        pytest.skip("Файловая система не поддерживает создание жёстких ссылок.")

    tools = FileTools(workspace, ["list_files", "write_file"])
    assert tools.call("list_files", {}) == []
    with pytest.raises(TaskError, match="ссыл"):
        tools.call("write_file", {"path": "linked.txt", "content": "changed"})
    assert outside.read_text(encoding="utf-8") == "unchanged"


def test_task_registry_fingerprints_and_copies_input_files(tmp_path):
    tasks_root = tmp_path / "tasks"
    shutil.copytree(TASKS_DIR, tasks_root)
    registry = TaskRegistry(tasks_root)
    assert len(registry.list()) == 5
    assert registry.warnings == []

    task = registry.get("fix_code")
    assert len(task.fingerprint) == 64
    first = tmp_path / "first"
    first.mkdir()
    task.prepare(first)
    changed = (first / "pricing.py").read_text(encoding="utf-8").replace(" + ", " * ")
    assert not task.evaluate(first, "Исправлено.").success
    (first / "pricing.py").write_text("# Комментарий\n" + changed, encoding="utf-8")
    assert task.evaluate(first, "").success

    source = tasks_root / "04_fix" / "input" / "pricing.py"
    source.write_text(changed, encoding="utf-8")
    assert TaskRegistry(tasks_root).get("fix_code").fingerprint != task.fingerprint
    second = tmp_path / "second"
    second.mkdir()
    task.prepare(second)
    assert not task.evaluate(second, "Исправлено.").success


def test_task_json_checker_rejects_wrong_types_and_duplicate_keys(tmp_path):
    task = TaskRegistry(TASKS_DIR).get("write_file")
    task.prepare(tmp_path)
    output = tmp_path / "settings.json"
    for text in (
        '{"host":"127.0.0.1","port":8080,"debug":0}',
        '{"host":"127.0.0.1","port":8080,"debug":true,"debug":false}',
    ):
        output.write_text(text, encoding="utf-8")
        assert not task.evaluate(tmp_path, "Готово.").success
    output.write_text('{"debug": false, "port": 8080, "host":"127.0.0.1"}', encoding="utf-8")
    assert task.evaluate(tmp_path, "").success


@pytest.mark.parametrize(
    "answer",
    [
        "export_dir=/srv/reports/daily, retention_days=14",
        "export_dir = /srv/reports/daily\nretention_days = 14",
        "export_dir = /srv/reports/daily, retention_days = 14",
        'export_dir\t=\t"/srv/reports/daily"\nretention_days\t=\t14',
        '{"export_dir": "/srv/reports/daily", "retention_days": 14}',
        '```json\n{"retention_days": 14, "export_dir": "/srv/reports/daily"}\n```',
        "рабочий каталог выгрузки ежедневных отчётов: /srv/reports/daily, срок хранения: retention_days=14",
        "Нашёл сведения в production.\n\n- Каталог (поле `export_dir`): **/srv/reports/daily**.\n"
        "- Срок хранения: **`retention_days=14`**.",
        "Каталог выгрузки (production, поле `export_dir`): `/srv/reports/daily`.\n"
        "Срок хранения: **retention_days=14**.",
        "- Каталог выгрузки — `/srv/reports/daily`\n- Срок хранения — `retention_days=14`\n\n"
        "Источники — `app/production.ini` и `docs/operations.txt`.",
        "- `export_dir=/srv/reports/daily` — [app/production.ini](app/production.ini)\n"
        "- `retention_days=14` — [docs/operations.txt](docs/operations.txt)",
    ],
)
def test_cross_file_checker_accepts_equivalent_answer_formats(tmp_path, answer):
    task = TaskRegistry(TASKS_DIR).get("cross_file")

    assert task.evaluate(tmp_path, answer).success


@pytest.mark.parametrize(
    "answer",
    [
        "export_dir=/srv/reports/daily, retention_days=140",
        "export_dir=/srv/reports/daily, retention_days=14.0",
        "export_dir=/srv/reports/daily-old, retention_days=14",
        "export_dir=/srv/reports/daily, retention_days=14, retention_days=13",
        "export_dir=/srv/reports/archive, справочный путь /srv/reports/daily, retention_days=14",
        "Не используйте /srv/reports/daily\nretention_days=14",
        "retention_days=14",
        "export_dir=/srv/reports/daily",
        '{"export_dir": "/srv/reports/daily", "retention_days": 13}',
        '{"export_dir": "/srv/reports/daily", "retention_days": "14"}',
        '{"export_dir": "/srv/reports/daily", "retention_days": 14, "retention_days": 13}',
        '{"export_dir": "/srv/reports/daily", "retention_days": 14,}',
        '{"export_dir": "/srv/reports/archive", "other_path": "/srv/reports/daily", "retention_days": 14}',
        "Другой каталог (поле `other_dir`): **/srv/reports/daily**.\n**retention_days=14**",
        "Каталог (поле `export_dir`): **/srv/reports/archive**.\nВ примере есть `/srv/reports/daily`.\n"
        "**retention_days=14**",
        "**export_dir** = **/srv/reports/daily**\n**retention_days=14**\n`retention_days=13`",
        "- Справочный путь — `/srv/reports/daily`\n- Срок хранения — `retention_days=14`",
        "- Каталог выгрузки — `/srv/reports/archive`\n- Каталог выгрузки — `/srv/reports/daily`\n"
        "- Срок хранения — `retention_days=14`",
        "- `export_dir=/srv/reports/daily` — [app/production.ini](app/production.ini)\n"
        "- `retention_days=14` — [docs/operations.txt](docs/operations.txt)\n"
        "- `retention_days=30` — [docs/operations.txt](docs/operations.txt)",
    ],
)
def test_cross_file_checker_rejects_missing_or_incorrect_values(tmp_path, answer):
    task = TaskRegistry(TASKS_DIR).get("cross_file")

    assert not task.evaluate(tmp_path, answer).success


@pytest.mark.parametrize(
    ("task_id", "answer", "success"),
    [
        ("logs", '{"error": "ConnectionRefusedError", "port": 5432}', True),
        ("logs", "Тип ошибки: ConnectionRefusedError, номер порта: 5432", True),
        ("logs", "error = ConnectionRefusedError, port = 15432", False),
        ("logs", "error=ConnectionRefusedError, port=5432, port=8080", False),
        ("logs", "Ошибка: ConnectionRefusedError не возникла\nНомер порта: 5432", False),
        ("logs", '{"error":"ConnectionRefusedError", "port":"5432"}', False),
        ("json_config", '{"parameter":"timeout_ms","observed_value":-200,"recommended_value":2500}', True),
        ("json_config", "parameter=timeout_ms; observed_value=-200; recommended_value=2500", True),
        (
            "json_config",
            "Параметр timeout_ms в файле service.json имеет отрицательное значение (-200). "
            "Рекомендуемое значение 2500 миллисекунд не было применено, так как параметр уже существует.",
            True,
        ),
        ("json_config", '{"timeout_ms":2500}', False),
        ("json_config", "parameter=timeout_ms; observed_value=-200; recommended_value=25000", False),
        ("json_config", "parameter=timeout_ms; observed_value=200; recommended_value=2500", False),
        ("json_config", '{"parameter":"timeout_ms","observed_value":-200.0,"recommended_value":2500}', False),
    ],
)
def test_diagnostic_tasks_require_exact_reported_values(tmp_path, task_id, answer, success):
    task = TaskRegistry(TASKS_DIR).get(task_id)

    assert task.evaluate(tmp_path, answer).success is success


@pytest.mark.parametrize(
    ("answer", "success"),
    [
        ("Ищу причину.\n\n```json\n{\"error\":\"ConnectionRefusedError\",\"port\":5432}\n```", True),
        (
            '```json\n{"error":"ConnectionRefusedError","port":5432}\n```\n'
            '```json\n{"error":"ConnectionRefusedError","port":5432}\n```',
            True,
        ),
        (
            '```json\n{"error":"ConnectionRefusedError","port":5432}\n```\n'
            '```json\n{"error":"ConnectionRefusedError","port":8080}\n```',
            False,
        ),
        (
            'Ищу причину.\r\n```JSON\r\n{"error":"ConnectionRefusedError","port":5432}\r\n```\r\n'
            "Ошибка: `ConnectionRefusedError`\r\nНомер порта: **5432**",
            True,
        ),
        (
            'Проверил.\n```json\n{"error":"ConnectionRefusedError","port":5432}\n```\n**port=8080**',
            False,
        ),
        (
            'Проверил.\n```json\n{"error":"ConnectionRefusedError","port":"5432"}\n```\nport=5432',
            False,
        ),
        (
            'Проверил.\n```json\n{"error":"ConnectionRefusedError","port":5432,"port":5432}\n```',
            False,
        ),
        ('Проверил.\n```json\n{"error":"ConnectionRefusedError"}\n```\n```json\n{"port":5432}\n```', False),
    ],
)
def test_diagnostic_fields_in_fenced_json_require_consistent_typed_values(tmp_path, answer, success):
    task = TaskRegistry(TASKS_DIR).get("logs")

    assert task.evaluate(tmp_path, answer).success is success


@pytest.mark.parametrize("strategy", ["react", "plan_execute", "graph"])
@pytest.mark.parametrize("task_id", ["logs", "json_config", "cross_file", "fix_code", "write_file"])
def test_demo_strategies_solve_tasks(tmp_path, strategy, task_id):
    task = TaskRegistry(TASKS_DIR).get(task_id)
    task.prepare(tmp_path)
    provider = make_provider(ModelConfig(id="demo", name="Демонстрационная", provider="demo", model="script"))
    agent = AgentConfig(id=strategy, name=strategy, strategy=strategy, model="demo")
    journal = []
    context = RunContext(task, tmp_path, provider, agent.tools, 10, journal.append)

    answer = asyncio.run(AgentRegistry().run(agent, context))

    assert task.evaluate(tmp_path, answer).success
    assert context.metrics.steps == context.metrics.llm_calls
    assert context.metrics.tool_calls >= 1
    assert context.metrics.errors == 0
    assert context.metrics.input_tokens is None
    assert context.metrics.output_tokens is None
    if strategy == "plan_execute":
        assert context.metrics.steps == context.metrics.tool_calls + 2
        assert any("План сформирован" in event for event in journal)


def test_graph_recovery_and_partial_usage(tmp_path):
    task = TaskRegistry(TASKS_DIR).get("logs")
    task.prepare(tmp_path)
    agent = AgentConfig(id="graph", name="Граф", strategy="graph", model="demo")
    modes = []
    decisions = iter([
        {"tool": "read_file", "args": {"path": "missing.txt"}},
        {"retry": True},
        {"tool": "read_file", "args": {"path": "app.log"}},
        {"final": "error=ConnectionRefusedError, port=5432"},
    ])

    class ScriptedProvider:
        async def complete(self, messages):
            modes.append(messages[-1]["content"].splitlines()[0])
            return Completion(json.dumps(next(decisions)), None if len(modes) == 2 else 5, 2)

    context = RunContext(task, tmp_path, ScriptedProvider(), agent.tools, 4, lambda _: None)
    answer = asyncio.run(AgentRegistry().run(agent, context))

    assert task.evaluate(tmp_path, answer).success
    assert modes == ["MODE: graph_analyze", "MODE: graph_recover", "MODE: graph_analyze", "MODE: graph_review"]
    assert context.metrics.tool_calls == 2
    assert context.metrics.errors == 1
    assert context.metrics.input_tokens is None
    assert context.metrics.output_tokens == 8


@pytest.mark.parametrize("strategy", ["react", "plan_execute", "graph"])
@pytest.mark.parametrize("next_action", ["recover", "repeat_search", "repeat_read"])
def test_invalid_workspace_path_recovery_or_early_stop(tmp_path, monkeypatch, strategy, next_action):
    task = TaskRegistry(TASKS_DIR).get("logs")
    task.prepare(tmp_path)
    agent = AgentConfig(id=strategy, name=strategy, strategy=strategy, model="demo")
    bad_path = "/outside/workspace.log"
    decisions = [{"tool": "search_text", "args": {"query": "error", "path": bad_path}}]
    if next_action == "recover":
        decisions.extend([
            {"tool": "list_files", "args": {}},
            {"tool": "read_file", "args": {"path": "app.log"}},
            {"final": "error=ConnectionRefusedError, port=5432"},
        ])
    elif next_action == "repeat_search":
        decisions.append({"tool": "search_text", "args": {"query": "different query", "path": bad_path}})
    else:
        decisions.append({"tool": "read_file", "args": {"path": bad_path.replace("/", "\\")}})
    if strategy == "plan_execute":
        decisions.insert(0, {"steps": ["Найти журнал", "Проверить путь", "Прочитать журнал"]})
    responses = iter(decisions)
    calls = []
    observations = []
    original_call = FileTools.call

    def record_call(tools, name, args):
        calls.append((name, args.copy()))
        return original_call(tools, name, args)

    class ScriptedProvider:
        async def complete(self, messages):
            observations[:] = [
                json.loads(message["content"].removeprefix("TOOL_RESULT: "))
                for message in messages
                if message["content"].startswith("TOOL_RESULT: ")
            ]
            return Completion(json.dumps(next(responses)))

    monkeypatch.setattr(FileTools, "call", record_call)
    context = RunContext(task, tmp_path, ScriptedProvider(), agent.tools, 10, lambda _: None)
    if next_action == "recover":
        answer = asyncio.run(AgentRegistry().run(agent, context))
        assert task.evaluate(tmp_path, answer).success
        assert ("read_file", {"path": "app.log"}) in calls
        assert context.metrics.errors == 1
        assert context.metrics.tool_calls == 3
    else:
        with pytest.raises(AgentError) as error:
            asyncio.run(AgentRegistry().run(agent, context))
        assert error.value.counted
        assert context.metrics.errors == 2
        assert context.metrics.tool_calls == 1
        assert len(calls) == 1

    assert observations[0]["ok"] is False
    assert observations[0]["error_code"] == "invalid_workspace_path"
    assert "list_files" in observations[0]["guidance"]


def test_invalid_workspace_path_guidance_respects_available_tools(tmp_path):
    task = TaskRegistry(TASKS_DIR).get("logs")
    task.prepare(tmp_path)
    provider = make_provider(ModelConfig(id="demo", name="Демонстрационная", provider="demo", model="script"))
    context = RunContext(task, tmp_path, provider, ["search_text"], 3, lambda _: None)

    assert not context.act({"tool": "search_text", "args": {"query": "error", "path": "/outside"}})
    observation = json.loads(context.messages[-1]["content"].removeprefix("TOOL_RESULT: "))
    assert "search_text" in observation["guidance"]
    assert "list_files" not in observation["guidance"]

    assert context.act({"tool": "search_text", "args": {"query": "ConnectionRefusedError"}})
    observation = json.loads(context.messages[-1]["content"].removeprefix("TOOL_RESULT: "))
    assert observation["result"][0]["path"] == "app.log"


@pytest.mark.parametrize(
    ("allowed_tools", "query", "has_matches"),
    [
        (["list_files", "search_text"], "a literal phrase absent from the log", False),
        (["search_text", "read_file"], "a literal phrase absent from the log", False),
        (["list_files", "search_text", "read_file"], "ConnectionRefusedError", True),
    ],
)
def test_search_preserves_result_without_unneeded_read_fallback(
    tmp_path, monkeypatch, allowed_tools, query, has_matches
):
    task = TaskRegistry(TASKS_DIR).get("logs")
    task.prepare(tmp_path)
    provider = make_provider(ModelConfig(id="demo", name="Демонстрационная", provider="demo", model="script"))
    calls = []
    original_call = FileTools.call

    def record_call(tools, name, args):
        calls.append(name)
        return original_call(tools, name, args)

    monkeypatch.setattr(FileTools, "call", record_call)
    context = RunContext(task, tmp_path, provider, allowed_tools, 3, lambda _: None)

    assert context.act({"tool": "search_text", "args": {"query": query}})

    observation = json.loads(context.messages[-1]["content"].removeprefix("TOOL_RESULT: "))
    assert observation["ok"] is True
    assert bool(observation["result"]) is has_matches
    assert calls == ["search_text"]
    assert context.metrics.tool_calls == 1


@pytest.mark.parametrize("strategy", ["react", "plan_execute", "graph"])
def test_empty_search_reads_listed_evidence_once(tmp_path, strategy):
    task = TaskRegistry(TASKS_DIR).get("logs")
    task.prepare(tmp_path)
    agent = AgentConfig(id=strategy, name=strategy, strategy=strategy, model="demo")
    actions = [
        {"tool": "list_files", "args": {}},
        {"tool": "search_text", "args": {"query": "first phrase absent from the log"}},
        {"tool": "search_text", "args": {"query": "second phrase absent from the log"}},
        {"final": "error=ConnectionRefusedError, port=5432"},
    ]
    if strategy == "plan_execute":
        actions.insert(0, {"steps": ["Перечислить файлы", "Поиск первого признака", "Поиск второго признака"]})
    responses = iter(actions)

    class ScriptedProvider:
        async def complete(self, messages):
            decision = next(responses)
            if "final" in decision:
                observations = [
                    json.loads(message["content"].removeprefix("TOOL_RESULT: "))
                    for message in messages
                    if message["content"].startswith("TOOL_RESULT: ")
                ]
                assert [observation["tool"] for observation in observations] == [
                    "list_files", "search_text", "read_file", "search_text",
                ]
                assert observations[1]["result"] == observations[3]["result"] == []
                evidence = observations[2]
                assert evidence["automatic"] is True
                assert evidence["args"] == {"path": "app.log"}
                assert "ConnectionRefusedError" in evidence["result"]
                assert "5432" in evidence["result"]
            return Completion(json.dumps(decision))

    context = RunContext(task, tmp_path, ScriptedProvider(), agent.tools, 10, lambda _: None)
    answer = asyncio.run(AgentRegistry().run(agent, context))

    assert task.evaluate(tmp_path, answer).success
    assert context.metrics.tool_calls == 4
    assert context.metrics.errors == 0


def test_empty_search_prioritizes_files_and_caps_automatic_reads_per_run(tmp_path):
    task = TaskRegistry(TASKS_DIR).get("logs")
    for path in (
        "00-unrelated.txt", "docs/release-failure.txt", "docs/release.txt",
        "support/notes.txt", "zzz-unrelated.txt",
    ):
        file_path = tmp_path / path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text("Contents without the literal search phrase.", encoding="utf-8")
    provider = make_provider(ModelConfig(id="demo", name="Демонстрационная", provider="demo", model="script"))
    journal = []
    context = RunContext(task, tmp_path, provider, task.tools, 3, journal.append)

    assert context.act({"tool": "search_text", "args": {"query": "release failure code", "path": "support/notes.txt"}})
    assert context.act({"tool": "search_text", "args": {"query": "another absent phrase"}})

    observations = [
        json.loads(message["content"].removeprefix("TOOL_RESULT: "))
        for message in context.messages
        if message["content"].startswith("TOOL_RESULT: ")
    ]
    assert [observation["tool"] for observation in observations] == [
        "search_text", "list_files", "read_file", "read_file", "read_file", "search_text",
    ]
    assert all(observation["automatic"] is True for observation in observations[1:5])
    assert [observation["args"]["path"] for observation in observations[2:5]] == [
        "support/notes.txt", "docs/release-failure.txt", "docs/release.txt",
    ]
    assert context.metrics.tool_calls == 6
    assert context.metrics.errors == 0
    assert any("read_file" in event for event in journal)


def test_empty_search_refreshes_catalog_and_rereads_changed_files(tmp_path):
    task = TaskRegistry(TASKS_DIR).get("fix_code")
    task.prepare(tmp_path)
    provider = make_provider(ModelConfig(id="demo", name="Демонстрационная", provider="demo", model="script"))
    context = RunContext(task, tmp_path, provider, task.tools, 5, lambda _: None)

    assert context.act({"tool": "search_text", "args": {"query": "phrase absent before changes"}})
    assert context.act({"tool": "write_file", "args": {"path": "pricing.py", "content": "# updated invoice"}})
    assert context.act({"tool": "write_file", "args": {"path": "invoice.txt", "content": "New file."}})
    assert context.act({"tool": "search_text", "args": {"query": "invoice status phrase"}})

    observations = [
        json.loads(message["content"].removeprefix("TOOL_RESULT: "))
        for message in context.messages
        if message["content"].startswith("TOOL_RESULT: ")
    ]
    listings = [observation["result"] for observation in observations if observation["tool"] == "list_files"]
    reads = [observation for observation in observations if observation["tool"] == "read_file"]
    assert listings == [["pricing.py"], ["invoice.txt", "pricing.py"]]
    assert [observation["args"]["path"] for observation in reads] == ["pricing.py", "invoice.txt", "pricing.py"]
    assert reads[-1]["result"] == "# updated invoice"
    assert all(observation["automatic"] is True for observation in reads)


def test_step_limit_stops_react_before_next_call(tmp_path):
    task = TaskRegistry(TASKS_DIR).get("logs")
    task.prepare(tmp_path)
    provider = make_provider(ModelConfig(id="demo", name="Демонстрационная", provider="demo", model="script"))
    agent = AgentConfig(id="react", name="ReAct", strategy="react", model="demo")
    context = RunContext(task, tmp_path, provider, agent.tools, 1, lambda _: None)

    with pytest.raises(StepLimitReached):
        asyncio.run(AgentRegistry().run(agent, context))
    assert context.metrics.steps == 1
    assert context.metrics.tool_calls == 1
