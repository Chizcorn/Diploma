import asyncio
from collections.abc import Callable
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess

from app.task_tools import Task, task_prompt


@dataclass(frozen=True)
class CliAgent:
    id: str
    name: str
    executable: Path


@dataclass(frozen=True)
class CliResult:
    answer: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    model: str | None = None


class CliAgentError(RuntimeError):
    pass


_AGENTS = {
    "cursor_cli": ("Cursor / Grok Build CLI", "grok", "AGENTBENCH_GROK_CLI"),
    "codex_cli": ("Codex CLI", "codex", "AGENTBENCH_CODEX_CLI"),
}
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,119}")
_OUTPUT_LIMIT = 4 * 1024 * 1024
_ERROR_LIMIT = 64 * 1024
_ANSWER_LIMIT = 65_536


def _executable(path: Path) -> Path | None:
    if not path.is_absolute():
        return None
    try:
        resolved = path.resolve(strict=True)
        if os.name == "nt" and resolved.suffix.lower() != ".exe":
            return None
        if resolved.is_file() and os.access(resolved, os.X_OK):
            return resolved
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def resolve_cli(agent_id: str) -> CliAgent | None:
    if agent_id not in _AGENTS:
        return None
    name, command, override = _AGENTS[agent_id]
    if configured_path := os.environ.get(override):
        executable = _executable(Path(configured_path))
        return CliAgent(agent_id, name, executable) if executable else None

    if os.name == "nt":
        command += ".exe"
    candidates = []
    # Looking up the .exe on Windows avoids launching an IDE helper or npm batch wrapper.
    if installed := shutil.which(command, path=os.environ.get("PATH", "")):
        candidates.append(Path(installed))
    if agent_id == "cursor_cli":
        grok_home = Path(os.environ.get("GROK_HOME") or Path.home() / ".grok")
        candidates.append(grok_home / "bin" / command)
    else:
        if appdata := os.environ.get("APPDATA"):
            candidates.append(Path(appdata) / "npm" / "node_modules" / "@openai" / "codex" /
                              "vendor" / "x86_64-pc-windows-msvc" / "codex" / command)
        candidates.append(Path.home() / ".local" / "bin" / command)

    for candidate in candidates:
        if executable := _executable(candidate):
            return CliAgent(agent_id, name, executable)
    return None


def list_cli_agents() -> list[dict]:
    return [
        {"id": agent_id, "name": name, "available": resolve_cli(agent_id) is not None}
        for agent_id, (name, _, _) in _AGENTS.items()
    ]


def _child_env(agent_id: str) -> dict[str, str]:
    variables = {
        "APPDATA", "LOCALAPPDATA", "USERPROFILE", "HOME", "SYSTEMROOT", "WINDIR", "PATH", "TMP",
        "TEMP", "TMPDIR", "PATHEXT", "COMSPEC", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
        "COMMONPROGRAMFILES", "PROCESSOR_ARCHITECTURE", "LANG", "LC_ALL", "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME", "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
    }
    if agent_id == "codex_cli":
        variables.update({"CODEX_HOME", "CODEX_API_KEY", "OPENAI_API_KEY"})
        if os.name == "nt":
            variables.add("SYSTEMDRIVE")  # The native MXC sandbox needs the host system drive.
    else:
        variables.update({"GROK_HOME", "XAI_API_KEY"})
    return {key: value for key, value in os.environ.items() if key.upper() in variables}


def _command(agent: CliAgent, task: Task, workspace: Path, model: str | None) -> tuple[list[str], bytes | None]:
    if model is not None and not _MODEL.fullmatch(model):
        raise CliAgentError("Некорректный идентификатор модели CLI.")
    executable = _executable(agent.executable)
    if executable is None:
        raise CliAgentError("Исполняемый файл агента недоступен.")
    args = [str(executable)]
    prompt = task_prompt(task)
    write = "write_file" in task.tools

    if agent.id == "codex_cli":
        if os.name == "nt":
            args += ["-c", "features.prefer_mxc=true"]
        args += [
            "--ask-for-approval", "never", "-c", 'web_search="disabled"',
            "--disable", "hooks", "exec", "--sandbox", "workspace-write" if write else "read-only",
            "--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "--no-subagents", "--json",
        ]
        if model:
            args += ["--model", model]
        return [*args, "-"], prompt.encode("utf-8")

    if agent.id == "cursor_cli":
        tools = []
        if "read_file" in task.tools or "parse_json" in task.tools:
            tools.append("read_file")
        if "list_files" in task.tools:
            tools.append("list_dir")
        if "search_text" in task.tools:
            tools.append("grep")
        if write:
            tools.extend(("create_file", "search_replace"))
        if not tools:
            raise CliAgentError("Для этой задачи не настроены файловые инструменты Grok Build.")
        args += [
            "--no-auto-update", "--output-format", "json", "--sandbox", "strict",
            "--permission-mode", "dontAsk", "--no-subagents", "--no-memory", "--disable-web-search",
            "--tools", ",".join(tools), "--deny", "Bash", "--deny", "MCPTool",
        ]
        if write:
            path = workspace.as_posix()
            args += ["--allow", f"Edit({path}/**)", "--allow", f"Write({path}/**)"]
        if model:
            args += ["--model", model]
        return [*args, "-p", prompt], None

    raise CliAgentError("Неизвестный CLI-агент.")


async def _read_limited(stream: asyncio.StreamReader, limit: int) -> bytes:
    data = bytearray()
    while chunk := await stream.read(8192):
        if len(data) + len(chunk) > limit:
            raise CliAgentError("CLI превысил допустимый объём вывода.")
        data.extend(chunk)
    return bytes(data)


async def _send_prompt(writer: asyncio.StreamWriter | None, prompt: bytes | None) -> None:
    if writer is None or prompt is None:
        return
    try:
        writer.write(prompt)
        await writer.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass
    finally:
        writer.close()


async def _stop_tree(process: asyncio.subprocess.Process) -> None:
    if os.name == "nt":
        if process.returncode is None:
            taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "taskkill.exe"
            try:
                killer = await asyncio.create_subprocess_exec(
                    str(taskkill), "/PID", str(process.pid), "/T", "/F", stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                await asyncio.wait_for(killer.wait(), 3)
            except (OSError, TimeoutError):
                pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(process.wait(), 3)
    except TimeoutError:
        pass


async def _capture(args: list[str], prompt: bytes | None, workspace: Path,
                   env: dict[str, str]) -> tuple[int, bytes, bytes]:
    process_group = ({"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
                     if os.name == "nt" else {"start_new_session": True})
    try:
        process = await asyncio.create_subprocess_exec(
            *args, cwd=workspace, env=env, stdin=subprocess.PIPE if prompt is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, **process_group,
        )
    except (OSError, ValueError) as exc:
        raise CliAgentError("Не удалось запустить CLI. Проверьте установку агента.") from exc

    streams = asyncio.gather(
        _read_limited(process.stdout, _OUTPUT_LIMIT),
        _read_limited(process.stderr, _ERROR_LIMIT),
        _send_prompt(process.stdin, prompt),
    )
    try:
        output, error, _ = await streams
        return await process.wait(), output, error
    except (asyncio.CancelledError, Exception):
        streams.cancel()
        await _stop_tree(process)
        raise


def _failure(stdout: bytes, stderr: bytes, agent_id: str) -> CliAgentError:
    diagnostics = (stdout + stderr).lower()
    if any(fragment in diagnostics for fragment in (
        b"not logged in", b"not authenticated", b"authentication required", b"authentication failed",
        b"unauthorized", b"401", b"no credentials", b"run `grok login`", b"run 'grok login'",
    )):
        command = "grok login" if agent_id == "cursor_cli" else "codex login"
        return CliAgentError(f"CLI требует входа в аккаунт. Выполните {command} перед запуском теста.")
    if any(fragment in diagnostics for fragment in (
        b"429", b"rate limit", b"quota exceeded", b"weekly usage limit reached",
    )):
        return CliAgentError("Провайдер CLI сообщил об исчерпании лимита запросов.")
    if b"sandbox" in diagnostics:
        return CliAgentError("CLI завершился с ошибкой песочницы. Проверьте её поддержку в установленной версии.")
    return CliAgentError("CLI завершил работу с ошибкой и не вернул результат задачи.")


def _token(value: object) -> int | None:
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else None


def _final_answer(answer: object, write: bool) -> str:
    if not isinstance(answer, str) or (not write and not answer.strip()):
        raise CliAgentError("CLI не вернул итоговый ответ.")
    if len(answer) > _ANSWER_LIMIT:
        raise CliAgentError("Итоговый ответ CLI превышает допустимую длину.")
    return answer


def _codex_result(output: str, model: str | None, write: bool) -> CliResult:
    answer = ""
    usage = None
    failed = False
    for line in output.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if not isinstance(event, dict):
            raise ValueError("Invalid Codex event")
        kind = event.get("type")
        if kind == "item.completed":
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") == "agent_message":
                if isinstance(item.get("text"), str) and item["text"].strip():
                    answer = item["text"]
        elif kind == "turn.completed":
            usage = event.get("usage", {})
        elif kind == "turn.failed":
            failed = True

    if failed or not isinstance(usage, dict):
        raise CliAgentError("Codex CLI не завершил обработку задачи.")
    return CliResult(_final_answer(answer, write), _token(usage.get("input_tokens")),
                     _token(usage.get("output_tokens")), model)


def _grok_result(output: str, model: str | None, write: bool) -> CliResult:
    result = json.loads(output)
    if not isinstance(result, dict) or result.get("is_error") or result.get("stopReason") != "end_turn":
        raise CliAgentError("Grok Build CLI не завершил обработку задачи.")
    usage = result.get("usage")
    input_tokens = output_tokens = None
    if isinstance(usage, dict) and not result.get("usage_is_incomplete"):
        output_tokens = _token(usage.get("output_tokens"))
        total = _token(usage.get("total_tokens"))
        if total is not None and output_tokens is not None and total >= output_tokens:
            input_tokens = total - output_tokens
    models = result.get("modelUsage")
    if isinstance(models, dict) and len(models) == 1:
        reported_model = next(iter(models))
        if _MODEL.fullmatch(reported_model):
            model = reported_model
    return CliResult(_final_answer(result.get("text"), write), input_tokens, output_tokens, model)


async def run_cli(agent: CliAgent, task: Task, workspace: Path, model: str | None,
                  log: Callable[[str], None]) -> CliResult:
    args, prompt = _command(agent, task, workspace, model)
    log(f"Запущен {agent.name} в отдельной рабочей папке.")
    status, stdout, stderr = await _capture(args, prompt, workspace, _child_env(agent.id))
    if status:
        raise _failure(stdout, stderr, agent.id)
    try:
        output = stdout.decode("utf-8-sig")
        parse = _codex_result if agent.id == "codex_cli" else _grok_result
        result = parse(output, model, "write_file" in task.tools)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise CliAgentError("CLI вернул данные в неподдерживаемом формате.") from exc
    log(f"{agent.name} завершил работу. Результат передан независимой проверке.")
    return result
