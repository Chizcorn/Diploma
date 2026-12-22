"""Reproduce the two Ollama series and the controls for the multi-file task."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from statistics import fmean
import sys

from app.task_tools import TaskRegistry


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "academic" / "evidence"
ARCHIVE = EVIDENCE / "ollama-experiments-02-13.json"
REPORT = EVIDENCE / "ollama-regrade.json"
SERIES = {"initial": range(2, 7), "final": range(9, 14)}
ANSWER_TASKS = {"logs", "json_config", "cross_file"}
STRATEGIES = ("react", "plan_execute", "graph")
CONTROL_IDS = (4, 7, 8, 11)


def json_text(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json_text(value), encoding="utf-8", newline="\n")


def log_runs(messages: list[str]) -> list[list[str]]:
    runs = []
    for message in messages:
        if message.startswith("Повтор "):
            runs.append([])
        if runs:
            runs[-1].append(message)
    return runs


def initial_check(messages: list[str]) -> tuple[bool, str]:
    checks = [
        match for message in messages
        if (match := re.fullmatch(r"Проверка — (успешно|неуспешно)\. (.+)", message))
    ]
    if len(checks) != 1:
        raise ValueError("У прогона эксперимента №8 должен быть один первоначальный вердикт в журнале.")
    status, detail = checks[0].groups()
    return status == "успешно", detail


def experiment_snapshot(row: sqlite3.Row, settings: dict, messages: list[str]) -> dict:
    selections = settings["selections"]
    models = {
        (
            selection["model"]["provider"], selection["model"]["model"],
            selection["model"]["temperature"], selection["model"]["max_tokens"],
            selection["model"]["timeout"], selection["model"]["parameters"].get("seed"),
        )
        for selection in selections
    }
    if settings["demo"] or len(models) != 1:
        raise ValueError(f"В эксперименте №{row['id']} ожидалась одна реальная модель.")
    provider, model, temperature, max_tokens, request_timeout, seed = models.pop()
    snapshot = {
        "id": row["id"],
        "task_id": row["task_id"],
        "task_sha256_at_launch": settings["task"]["sha256"],
        "model": model,
        "provider": provider,
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
        "model_request_timeout_s": request_timeout,
        "run_timeout_s": settings["timeout"],
        "max_steps": settings["max_steps"],
        "repeats": settings["repeats"],
        "seed": seed,
        "strategy_order": [selection["agent"]["strategy"] for selection in selections],
    }
    if row["id"] in CONTROL_IDS:
        snapshot["cross_file_log_counts"] = {
            "invalid_path_errors": sum("Недопустимый путь" in message for message in messages),
            "runs_reaching_step_limit": sum(
                message.startswith("Достигнут предел шагов") for message in messages
            ),
            "runs_observing_operations_text": sum(
                any("Результат " in message and "Инструкция по эксплуатации" in message for message in run)
                for run in log_runs(messages)
            ),
        }
    return snapshot


def read_archive_from_database(path: Path) -> dict:
    # URI mode=ro prevents writes even if the application has the database open.
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        experiments, runs = [], []
        for experiment in db.execute(
            "SELECT id, task_id, status, settings FROM experiments WHERE id BETWEEN 2 AND 13 ORDER BY id"
        ):
            experiment_id = experiment["id"]
            if experiment["status"] != "completed":
                raise ValueError(f"Эксперимент №{experiment_id} не завершён.")
            settings = json.loads(experiment["settings"])
            messages = [
                row["message"] for row in db.execute(
                    "SELECT message FROM logs WHERE experiment_id = ? ORDER BY id", (experiment_id,)
                )
            ]
            snapshot = experiment_snapshot(experiment, settings, messages)
            experiments.append(snapshot)
            strategies = {
                selection["agent"]["id"]: selection["agent"]["strategy"]
                for selection in settings["selections"]
            }
            stored_runs = db.execute(
                """SELECT id, agent_id, repetition, status, success, duration, steps, llm_calls,
                          tool_calls, input_tokens, output_tokens, errors, reason, answer, evaluation
                   FROM runs WHERE experiment_id = ? ORDER BY id""",
                (experiment_id,),
            ).fetchall()
            if len(stored_runs) != len(strategies) * snapshot["repeats"]:
                raise ValueError(f"В эксперименте №{experiment_id} неполная серия прогонов.")
            per_run_messages = log_runs(messages)
            if len(per_run_messages) != len(stored_runs):
                raise ValueError(f"Журнал эксперимента №{experiment_id} не соответствует списку прогонов.")
            for row, run_messages in zip(stored_runs, per_run_messages, strict=True):
                if row["status"] not in {"completed", "failed"} or row["success"] is None:
                    raise ValueError(f"Для прогона №{row['id']} отсутствует окончательный вердикт.")
                run = dict(row)
                run["experiment_id"] = experiment_id
                run["strategy"] = strategies[run.pop("agent_id")]
                run["success"] = bool(run["success"])
                json_error_steps = [
                    int(match[1]) for message in run_messages
                    if (match := re.match(r'^Шаг (\d+)\. Ошибка "Ошибка JSON', message))
                ]
                if json_error_steps:
                    run["json_error_steps"] = json_error_steps
                if experiment_id == 8:
                    original_success, original_evaluation = initial_check(run_messages)
                    run["original_success"] = original_success
                    run["original_evaluation"] = original_evaluation
                runs.append(run)
    if [experiment["id"] for experiment in experiments] != list(range(2, 14)):
        raise ValueError("В архиве отсутствуют эксперименты №2–13.")
    return {"schema_version": 1, "experiments": experiments, "runs": runs}


def aggregate(rows: list[dict]) -> dict:
    count = len(rows)
    durations = [row["duration"] for row in rows if row["duration"] is not None]
    tokens = [
        row["input_tokens"] + row["output_tokens"] for row in rows
        if row["input_tokens"] is not None and row["output_tokens"] is not None
    ]
    return {
        "runs": count,
        "original_success": sum(row["original_success"] for row in rows),
        "stored_success": sum(row["success"] for row in rows),
        "regraded_success": sum(row["regraded_success"] for row in rows),
        "mean_duration_s": round(fmean(durations), 6) if durations else None,
        "duration_samples": len(durations),
        "input_and_output_tokens": sum(tokens) if tokens else None,
        "mean_tokens": round(fmean(tokens), 6) if tokens else None,
        "token_samples": len(tokens),
        "model_calls": sum(row["llm_calls"] for row in rows),
        "rechecked_answers": sum(row["method"] == "rechecked_answer" for row in rows),
        "retained_file_verdicts": sum(row["method"] == "retained_file_verdict" for row in rows),
        "retained_execution_failures": sum(row["method"] == "retained_execution_failure" for row in rows),
    }


def regrade_archive(archive: dict) -> dict:
    tasks = TaskRegistry(ROOT / "tasks")
    answer_tasks = {task_id: tasks.get(task_id) for task_id in sorted(ANSWER_TASKS)}
    for task in answer_tasks.values():
        if task.check.type not in {"answer_fields", "answer_contains"}:
            raise ValueError(f"Задача {task.id} должна оцениваться по тексту ответа.")
    experiments = {item["id"]: item for item in archive["experiments"]}
    graded = []
    for stored in archive["runs"]:
        experiment_id = stored["experiment_id"]
        task_id = experiments[experiment_id]["task_id"]
        original_success = stored.get("original_success", stored["success"])
        detail, success = stored["evaluation"], stored["success"]
        if stored["status"] == "failed":
            method = "retained_execution_failure"
        elif task_id in answer_tasks:
            if stored["answer"] is None:
                raise ValueError(f"Отсутствует сохранённый ответ прогона №{stored['id']}.")
            evaluated = answer_tasks[task_id].evaluate(ROOT, stored["answer"])
            method, detail, success = "rechecked_answer", evaluated.detail, evaluated.success
        else:
            method = "retained_file_verdict"
        graded.append({
            **stored,
            "task_id": task_id,
            "original_success": original_success,
            "regraded_success": success,
            "regraded_evaluation": detail,
            "method": method,
        })

    series = {}
    for name, experiment_ids in SERIES.items():
        rows = [row for row in graded if row["experiment_id"] in experiment_ids]
        series[name] = {
            "experiments": list(experiment_ids),
            "all": aggregate(rows),
            "by_strategy": {
                strategy: aggregate([row for row in rows if row["strategy"] == strategy])
                for strategy in STRATEGIES
            },
            "by_task": {
                task_id: aggregate([row for row in rows if row["task_id"] == task_id])
                for task_id in dict.fromkeys(row["task_id"] for row in rows)
            },
        }

    return {
        "schema_version": 1,
        "archive_sha256": sha256(json_text(archive).encode("utf-8")).hexdigest(),
        "checker_source_sha256": sha256(
            (ROOT / "app" / "task_tools.py").read_text(encoding="utf-8").encode("utf-8")
        ).hexdigest(),
        "answer_rules": {task_id: task.check.model_dump(mode="json") for task_id, task in answer_tasks.items()},
        "series": series,
        "cross_file_controls": {
            str(experiment_id): {
                **aggregate([row for row in graded if row["experiment_id"] == experiment_id]),
                **experiments[experiment_id]["cross_file_log_counts"],
            }
            for experiment_id in CONTROL_IDS
        },
        "run_outcomes": [
            {
                key: row[key] for key in (
                    "id", "experiment_id", "strategy", "method", "original_success",
                    "regraded_success", "regraded_evaluation",
                )
            }
            for row in graded
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, help="read the original SQLite database in read-only mode")
    parser.add_argument("--write-archive", type=Path, help="save the projection extracted from --database")
    parser.add_argument("--write-report", type=Path, help="save the recalculated report")
    parser.add_argument("--verify", action="store_true", help="compare with the bundled data and report")
    args = parser.parse_args()
    if args.write_archive and not args.database:
        parser.error("--write-archive requires --database")
    if args.database and any(
        path and path.resolve() == args.database.resolve()
        for path in (args.write_archive, args.write_report)
    ):
        parser.error("output paths must differ from the input database")

    archive = read_archive_from_database(args.database) if args.database else read_json(ARCHIVE)
    report = regrade_archive(archive)
    if args.verify:
        if archive != read_json(ARCHIVE) or report != read_json(REPORT):
            parser.exit(1, "The archive or recalculated report differs from the bundled evidence.\n")
        print(f"Verified {len(archive['runs'])} archived runs and the recalculated report.")
    if args.write_archive:
        write_json(args.write_archive, archive)
    if args.write_report:
        write_json(args.write_report, report)
    if not any((args.verify, args.write_archive, args.write_report)):
        sys.stdout.buffer.write(json_text(report).encode("utf-8"))


if __name__ == "__main__":
    main()
