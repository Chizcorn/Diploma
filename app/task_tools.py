import ast
from dataclasses import dataclass, field
import hashlib
import json
import math
from os import stat_result
from pathlib import Path
import re
import stat
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.config import ToolName, parse_config


MAX_FILE_BYTES = 256 * 1024
MAX_SEARCH_MATCHES = 50
RESERVED_NAME = re.compile(r"(?:CON|PRN|AUX|NUL|CLOCK\$|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³])", re.I)
FIELD_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
TEXT_FIELD_VALUE = r"""(?:"[^"\r\n]*"|'[^'\r\n]*'|`[^`\r\n]*`|[^\s,;'"`(){}\[\]]+)"""
ANSWER_FENCE = re.compile(
    r"^[ \t]*```(?P<language>[\w-]*)[ \t]*\r?\n(?P<body>.*?)^[ \t]*```[ \t]*(?=\r?$)",
    re.MULTILINE | re.DOTALL,
)
MARKDOWN_INLINE = re.compile(
    r"""`[^`\r\n]*`|"[^"\r\n]*"|'[^'\r\n]*'|"""
    r"(?<![\w*])(?P<marks>\*{1,3})(?=\S)(?P<body>[^\r\n]+?)(?<=\S)(?P=marks)(?![\w*])"
)
INLINE_ASSIGNMENT = re.compile(rf"`({FIELD_NAME.pattern}[ \t]*[:=][^`\r\n]*)`")
MARKDOWN_LIST_ITEM = r"^[ \t]*(?:[-+*]|\d{1,9}[.)])[ \t]+"
MARKDOWN_CITED_ASSIGNMENT = re.compile(
    rf"{MARKDOWN_LIST_ITEM}`({FIELD_NAME.pattern}[ \t]*[:=][^`\r\n]*)`"
    r"[ \t]+[–—-][ \t]+\[[^\]\r\n]+\]\([^\s)]+\)[.!]?[ \t]*(?=\r?$)",
    re.MULTILINE,
)
MARKDOWN_CAPTION = re.compile(
    rf"{MARKDOWN_LIST_ITEM}(?P<label>[^`:–—\r\n]+?)(?:[ \t]*:[ \t]*|[ \t]+[–—-][ \t]+)"
    r"(?P<value>`[^`\r\n]+`)[.!]?[ \t]*(?=\r?$)",
    re.MULTILINE,
)


class TaskError(ValueError):
    pass


class InvalidWorkspacePath(TaskError):
    pass


def _parts(path: str) -> list[str]:
    if not isinstance(path, str) or not path or len(path) > 240:
        raise InvalidWorkspacePath("Укажите относительный путь длиной до 240 символов.")
    parts = path.replace("\\", "/").split("/")
    for part in parts:
        if (
            not part
            or part.endswith((".", " "))
            or any(ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF or char in '<>:"|?*' for char in part)
            or RESERVED_NAME.fullmatch(part.split(".")[0].rstrip())
        ):
            raise InvalidWorkspacePath(f"Недопустимый путь «{path}».")
    return parts


def _entry(path: Path) -> stat_result | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise InvalidWorkspacePath("Переход по ссылкам запрещён.")
    if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
        raise InvalidWorkspacePath("Использование жёстких ссылок запрещено.")
    return info


def _workspace_path(root: Path, path: str) -> Path:
    parts = _parts(path)
    root_info = _entry(root)
    if root_info is None or not stat.S_ISDIR(root_info.st_mode):
        raise TaskError("Рабочий каталог недоступен.")
    current = root
    for part in parts:
        current = current / part
        _entry(current)
    return current


def _read_bytes(path: Path) -> bytes:
    info = _entry(path)
    if info is None or not stat.S_ISREG(info.st_mode):
        raise TaskError(f"Файл «{path.name}» не найден.")
    with path.open("rb") as stream:
        content = stream.read(MAX_FILE_BYTES + 1)
    if len(content) > MAX_FILE_BYTES:
        raise TaskError(f"Файл «{path.name}» превышает допустимый размер 256 КиБ.")
    return content


def _decode(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeError as exc:
        raise TaskError("Файл должен иметь кодировку UTF-8.") from exc


def _invalid_constant(value: str) -> None:
    raise TaskError(f"Значение {value} недопустимо в JSON.")


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise TaskError("В JSON повторяется ключ объекта.")
        result[key] = value
    return result


def _json_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise TaskError("Число в JSON выходит за поддерживаемый диапазон.")
    return value


def _read_json(text: str) -> Any:
    try:
        return json.loads(text, parse_constant=_invalid_constant, parse_float=_json_float,
                          object_pairs_hook=_json_object)
    except json.JSONDecodeError as exc:
        raise TaskError(f"Ошибка JSON в строке {exc.lineno}, столбце {exc.colno}.") from exc
    except RecursionError as exc:
        raise TaskError("Слишком большая вложенность JSON.") from exc
    except TaskError:
        raise
    except ValueError as exc:
        raise TaskError("Число в JSON выходит за поддерживаемый диапазон.") from exc


class FileTools:
    def __init__(self, workspace: Path, allowed_tools: list[str]):
        self.workspace = workspace
        operations = {
            "list_files": self.list_files,
            "read_file": self.read_file,
            "search_text": self.search_text,
            "write_file": self.write_file,
            "parse_json": self.parse_json,
        }
        self.operations = {name: action for name, action in operations.items() if name in allowed_tools}

    def call(self, name: str, args: dict[str, Any]) -> Any:
        action = self.operations.get(name)
        if action is None:
            raise TaskError(f"Инструмент «{name}» не разрешён.")
        try:
            return action(**args)
        except TypeError as exc:
            raise TaskError(f"Неверные аргументы инструмента «{name}».") from exc
        except OSError as exc:
            raise TaskError("Не удалось выполнить операцию с файлом.") from exc

    def list_files(self) -> list[str]:
        root_info = _entry(self.workspace)
        if root_info is None or not stat.S_ISDIR(root_info.st_mode):
            raise TaskError("Рабочий каталог недоступен.")

        def walk(directory: Path):
            for entry in sorted(directory.iterdir(), key=lambda path: path.name):
                try:
                    info = _entry(entry)
                except TaskError:
                    continue
                if info and stat.S_ISDIR(info.st_mode):
                    yield from walk(entry)
                elif info and stat.S_ISREG(info.st_mode):
                    yield entry.relative_to(self.workspace).as_posix()

        return list(walk(self.workspace))

    def read_file(self, path: str) -> str:
        return _decode(_read_bytes(_workspace_path(self.workspace, path)))

    def search_text(self, query: str, path: str | None = None) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not 1 <= len(query) <= 500:
            raise TaskError("Укажите строку поиска длиной от 1 до 500 символов.")
        folded_query = query.casefold()
        matches = []
        for filename in [path] if path is not None else self.list_files():
            try:
                content = self.read_file(filename)
            except TaskError:
                if path is not None:
                    raise
                continue
            for line_number, line in enumerate(content.splitlines(), start=1):
                if folded_query in line.casefold():
                    matches.append({"path": filename, "line": line_number, "text": line[:500]})
                    if len(matches) == MAX_SEARCH_MATCHES:
                        return matches
        return matches

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        target = _workspace_path(self.workspace, path)
        if not isinstance(content, str):
            raise TaskError("Содержимое файла должно быть строкой.")
        try:
            data = content.encode("utf-8")
        except UnicodeError as exc:
            raise TaskError("Содержимое файла должно кодироваться в UTF-8.") from exc
        if len(data) > MAX_FILE_BYTES:
            raise TaskError("Записываемый файл превышает допустимый размер 256 КиБ.")
        info = _entry(target)
        if info and not stat.S_ISREG(info.st_mode):
            raise TaskError(f"Путь «{path}» занят каталогом или специальным файлом.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return {"path": path, "bytes": len(data)}

    def parse_json(self, path: str) -> Any:
        return _read_json(self.read_file(path))


class CheckConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["answer_contains", "answer_fields", "file_text", "file_json", "file_python_ast"]
    path: str | None = None
    expected: Any
    allow_unkeyed: list[str] = Field(default_factory=list)
    text_aliases: dict[str, list[str]] = Field(default_factory=dict)
    text_prefixes: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_expected(self) -> "CheckConfig":
        if self.type == "answer_fields":
            if self.path is not None:
                raise ValueError("Для проверки полей ответа путь не указывается.")
            if not isinstance(self.expected, dict) or not self.expected or any(
                not isinstance(name, str) or not FIELD_NAME.fullmatch(name)
                or not (type(value) is int or isinstance(value, str) and value.strip())
                for name, value in self.expected.items()
            ):
                raise ValueError("Задайте поля ответа с непустыми строковыми или целочисленными значениями.")
            if any(not isinstance(self.expected.get(name), str) for name in self.allow_unkeyed):
                raise ValueError("Без имени поля можно проверять только заданные строковые значения.")
            aliases = [
                alias.casefold()
                for names in (*self.text_aliases.values(), *self.text_prefixes.values())
                for alias in names
            ]
            if (
                (self.text_aliases.keys() | self.text_prefixes.keys()) - self.expected.keys()
                or any(not alias.strip() or alias != alias.strip() for alias in aliases)
                or len(set(aliases)) != len(aliases)
            ):
                raise ValueError("Задайте неповторяющиеся текстовые названия ожидаемых полей.")
            return self
        if self.allow_unkeyed or self.text_aliases or self.text_prefixes:
            raise ValueError("Текстовые варианты полей применяются только при проверке полей ответа.")
        if self.type == "answer_contains":
            if self.path is not None:
                raise ValueError("Для проверки ответа путь не указывается.")
            if not isinstance(self.expected, list) or not self.expected or any(
                not isinstance(item, str) or not item.strip() for item in self.expected
            ):
                raise ValueError("Задайте непустой список проверяемых фрагментов ответа.")
            return self
        if self.path is None:
            raise ValueError("Для проверки файла нужен относительный путь.")
        _parts(self.path)
        if self.type == "file_json":
            try:
                json.dumps(self.expected, sort_keys=True, allow_nan=False)
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError("Эталон должен содержать только допустимые значения JSON.") from exc
        elif not isinstance(self.expected, str):
            raise ValueError("Ожидаемое содержимое файла должно быть строкой.")
        elif self.type == "file_python_ast":
            try:
                ast.parse(self.expected)
            except (SyntaxError, ValueError, RecursionError) as exc:
                raise ValueError("Некорректный эталонный код Python.") from exc
        return self


class TaskManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=6000)
    constraints: list[str] = Field(default_factory=list, max_length=20)
    tools: list[ToolName] = Field(max_length=5)
    inputs: list[str] = Field(default_factory=list, max_length=40)
    check: CheckConfig

    @model_validator(mode="after")
    def validate_inputs(self) -> "TaskManifest":
        normalized = ["/".join(_parts(path)).casefold() for path in self.inputs]
        if len(set(normalized)) != len(normalized):
            raise ValueError("Входные файлы задачи повторяются.")
        if len(set(self.tools)) != len(self.tools):
            raise ValueError("Названия инструментов должны быть уникальными.")
        if not self.name.strip() or not self.description.strip():
            raise ValueError("Название и описание задачи должны быть непустыми.")
        return self


@dataclass(frozen=True)
class Evaluation:
    success: bool
    detail: str


def _markdown_caption_values(answer: str, name: str, check: CheckConfig) -> list[str]:
    values = []
    for item in MARKDOWN_CAPTION.finditer(answer):
        label = " ".join(item["label"].casefold().split())
        short_label = len(label.split()) >= 2
        fields = {
            field
            for field, aliases in check.text_aliases.items()
            if any(label == alias or (short_label and f" {label} " in f" {alias} ")
                   for alias in (" ".join(value.casefold().split()) for value in aliases))
        }
        if fields == {name}:
            values.append(item["value"])
    return values


def _matches_text_field(answer: str, name: str, expected: str | int, check: CheckConfig,
                        *, only_assignments: bool = False) -> bool:
    key = re.escape(name)
    # A caption can identify a value by its explicit field name inside a parenthetical.
    labels = [rf"`?{key}`?", rf"\([^()\r\n]*`{key}`[^()\r\n]*\)", *(
        rf"(?i:{re.escape(alias)})" for alias in check.text_aliases.get(name, [])
    )]
    value = rf"(?P<parenthesis>\()?(?P<value>{TEXT_FIELD_VALUE})(?(parenthesis)\))"
    # Keep a malformed assignment in the matches so a second correct assignment cannot override it.
    field_end = r"(?=[ \t]*(?:[,;\r\n]|[.!?](?:\s|$)|$))"
    assignment = rf"(?<![\w.-])(?:{'|'.join(labels)})[ \t]*[:=][ \t]*(?:{value}{field_end})?"
    matches = [match["value"] for match in re.finditer(assignment, answer)]
    prefixes = check.text_prefixes.get(name, [])
    if prefixes and not only_assignments:
        label = "|".join(re.escape(prefix) for prefix in prefixes)
        phrase = rf"(?<![\w.-])(?:{label})[ \t]+(?:{value})?"
        matches.extend(match["value"] for match in re.finditer(phrase, answer))
    if name in check.allow_unkeyed:
        matches.extend(_markdown_caption_values(answer, name, check))
    expected_text = str(expected)
    quoted = {f"{quote}{expected_text}{quote}" for quote in ('"', "'", "`")}
    allowed = {expected_text, f"{expected_text}.", *quoted}
    if matches or only_assignments:
        return all(match in allowed for match in matches)
    if name in check.allow_unkeyed:
        # A bare value can occupy a whole segment, but an incidental mention does not count.
        return any(part.strip() in allowed for part in re.split(r"[,;\r\n]", answer))
    return False


def _answer_sections(text: str) -> tuple[str, list[str]]:
    fence = ANSWER_FENCE.match(text)
    if fence and fence.end() == len(text):
        body = fence["body"].strip()
        if fence["language"].casefold() == "json" or body.startswith(("{", "[")):
            return "", [body]
        return body, []
    if text.startswith(("{", "[")):
        return "", [text]

    plain_sections = []
    json_sections = []
    start = 0
    for fence in ANSWER_FENCE.finditer(text):
        body = fence["body"].strip()
        language = fence["language"].casefold()
        if language != "json" and (language or not body.startswith(("{", "["))):
            continue
        plain_sections.append(text[start:fence.start()])
        json_sections.append(body)
        start = fence.end()
    plain_sections.append(text[start:])
    return "\n".join(plain_sections), json_sections


def _evaluate_answer_fields(answer: str, check: CheckConfig) -> Evaluation:
    text, json_sections = _answer_sections(answer.strip())
    text = MARKDOWN_INLINE.sub(lambda match: match["body"] or match[0], text)
    text = MARKDOWN_CITED_ASSIGNMENT.sub(r"\1", text)
    text = INLINE_ASSIGNMENT.sub(r"\1", text)
    objects = []
    for section in json_sections:
        try:
            fields = _read_json(section)
        except TaskError:
            fields = None
        if not isinstance(fields, dict):
            return Evaluation(False, "Ответ должен содержать корректный объект JSON.")
        objects.append(fields)

    missing = [
        f"{name}={value}" for name, value in check.expected.items()
        if any(type(fields.get(name)) is not type(value) or fields[name] != value for fields in objects)
        or not _matches_text_field(text, name, value, check, only_assignments=bool(objects))
    ]
    if missing:
        return Evaluation(False, "В ответе отсутствуют или неверны поля: " + ", ".join(missing))
    return Evaluation(True, "В ответе найдены все ожидаемые значения.")


@dataclass
class Task:
    id: str
    name: str
    description: str
    constraints: list[str]
    tools: list[str]
    inputs: list[str]
    check: CheckConfig
    fingerprint: str
    _input_bytes: dict[str, bytes] = field(repr=False)

    def prepare(self, workspace: Path) -> None:
        for filename, content in self._input_bytes.items():
            try:
                destination = _workspace_path(workspace, filename)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as stream:
                    stream.write(content)
            except OSError as exc:
                raise TaskError(f"Не удалось скопировать входной файл «{filename}».") from exc

    def evaluate(self, workspace: Path, answer: str) -> Evaluation:
        check = self.check
        if check.type == "answer_fields":
            return _evaluate_answer_fields(answer, check)
        if check.type == "answer_contains":
            normalized = " ".join(answer.casefold().split())
            missing = [
                phrase for phrase in check.expected if " ".join(phrase.casefold().split()) not in normalized
            ]
            return (
                Evaluation(False, "В ответе отсутствуют фрагменты: " + ", ".join(missing))
                if missing else Evaluation(True, "В ответе найдены все ожидаемые фрагменты.")
            )

        try:
            content = _decode(_read_bytes(_workspace_path(workspace, check.path)))
            if check.type == "file_json":
                actual = json.dumps(_read_json(content), sort_keys=True, allow_nan=False)
                expected = json.dumps(check.expected, sort_keys=True, allow_nan=False)
                matches = actual == expected
            elif check.type == "file_python_ast":
                matches = ast.dump(ast.parse(content)) == ast.dump(ast.parse(check.expected))
            else:
                matches = content.replace("\r\n", "\n") == check.expected.replace("\r\n", "\n")
        except (ValueError, OSError, SyntaxError, RecursionError) as exc:
            detail = str(exc) if isinstance(exc, TaskError) else "некорректное содержимое файла"
            return Evaluation(False, f"Файл «{check.path}» не прошёл проверку: {detail}.")
        return Evaluation(
            matches,
            f"Файл «{check.path}» соответствует ожидаемому результату."
            if matches else f"Файл «{check.path}» отличается от ожидаемого результата.",
        )


def task_prompt(task: Task) -> str:
    prompt = f"{task.name}\n\n{task.description}"
    if task.constraints:
        prompt += "\n\nОграничения\n" + "\n".join(f"- {item}" for item in task.constraints)
    return prompt + "\n\nРаботайте с файлами открытой рабочей папки."


class TaskRegistry:
    def __init__(self, root: Path):
        self._tasks: dict[str, Task] = {}
        self.warnings: list[str] = []
        try:
            root_info = _entry(root)
            if root_info is None or not stat.S_ISDIR(root_info.st_mode):
                raise TaskError("Каталог задач отсутствует.")
            folders = sorted(root.iterdir(), key=lambda path: path.name)
        except (TaskError, OSError) as exc:
            self.warnings.append(str(exc))
            return
        for folder in folders:
            try:
                info = _entry(folder)
                if info is None or not stat.S_ISDIR(info.st_mode):
                    continue
                candidates = [
                    folder / name for name in ("task.yaml", "task.yml", "task.json")
                    if (folder / name).exists() or (folder / name).is_symlink()
                ]
                if not candidates:
                    continue
                if len(candidates) != 1:
                    raise TaskError("В каталоге должно быть одно описание task.yaml, task.yml или task.json.")
                manifest_bytes = _read_bytes(candidates[0])
                manifest = parse_config(manifest_bytes, candidates[0].name, TaskManifest)
                if manifest.id in self._tasks:
                    raise TaskError(f"Повторяющийся ID задачи «{manifest.id}».")
                input_bytes = {
                    filename: _read_bytes(_workspace_path(folder / "input", filename))
                    for filename in manifest.inputs
                }
                digest = hashlib.sha256()
                for content in (manifest_bytes, *input_bytes.values()):
                    digest.update(len(content).to_bytes(8, "big"))
                    digest.update(content)
                self._tasks[manifest.id] = Task(
                    **manifest.model_dump(exclude={"check"}),
                    check=manifest.check,
                    fingerprint=digest.hexdigest(),
                    _input_bytes=input_bytes,
                )
            except (ValueError, OSError, TypeError, RecursionError) as exc:
                self.warnings.append(f"Задача «{folder.name}»: {exc}")

    def list(self) -> list[Task]:
        return list(self._tasks.values())

    def get(self, task_id: str) -> Task:
        try:
            return self._tasks[task_id]
        except KeyError as exc:
            raise TaskError(f"Задача «{task_id}» не найдена.") from exc
