import { api, byId, element, emptyRow, jsonRequest, showMessage, showWarnings, strategies, toolNames } from "./common.js";

const form = byId("experiment-form");
const modeSelect = byId("experiment-mode");
const taskSelect = byId("task-select");
const historySelect = byId("history-select");
const selectionRows = byId("selection-rows");
const cliOptions = byId("cli-options");
const cliSelectionRows = byId("cli-selection-rows");
const resultRows = byId("result-rows");
const comparisonRows = byId("comparison-rows");
const log = byId("log-content");
const message = byId("test-message");
const startButton = byId("start-run");
const stopButton = byId("stop-run");
const ideRunSelect = byId("ide-run-select");
const idePrompt = byId("ide-prompt");
const ideWorkspace = byId("ide-workspace");
const ideResultForm = byId("ide-result-form");
const ideMessage = byId("ide-message");
const prepareIdeButton = byId("prepare-ide-run");
const saveIdeButton = byId("save-ide-result");

const statusNames = {
    queued: "В очереди",
    running: "Выполняется",
    awaiting_manual: "Ожидает ручных запусков",
    awaiting_workspace: "Ожидает подготовки папки",
    awaiting_result: "Ожидает результата",
    completed: "Завершён",
    cancelled: "Остановлен",
    failed: "Ошибка выполнения",
};
const modeNames = { ide: "Cursor и Codex", cli: "Cursor и Codex CLI" };
const experimentEndpoints = { builtin: "/experiments", ide: "/ide-comparisons", cli: "/cli-comparisons" };
const timeFormat = new Intl.DateTimeFormat("ru-RU", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const dateFormat = new Intl.DateTimeFormat("ru-RU", { day: "2-digit", month: "2-digit", year: "numeric" });
const numberFormat = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });
const percentFormat = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 1 });

let tasks = [];
let models = [];
let loadingCliAgents = false;
let loadedCliAgents = false;
let selectedId = "";
let activeIds = new Set();
let pollingIds = new Set();
let renderedHistory = "";
let renderedExperimentId = "";
let pollTimer;
let starting = false;
let stopping = false;
let viewRequest = 0;
let renderedResults = "";
let renderedComparison = "";
let ideExperiment = null;
let ideBusy = false;
const expandedRuns = new Set();

function dateText(value, formatter) {
    const date = new Date(value);
    return value && Number.isFinite(date.getTime()) ? formatter.format(date) : "";
}

function formatted(value) {
    return typeof value === "number" ? numberFormat.format(value) : "н/д";
}

function addDetail(list, label, value, preformatted = false) {
    const definition = element("dd");
    if (preformatted) definition.append(element("pre", value));
    else definition.textContent = value;
    list.append(element("dt", label), definition);
}

function previewTask() {
    const task = tasks.find((item) => item.id === taskSelect.value);
    const details = byId("task-details");
    const list = byId("task-details-list");
    list.replaceChildren();
    byId("task-info").hidden = !task;
    if (!task) return;
    byId("task-description").textContent = task.description;
    if (task.inputs?.length) addDetail(list, "Входные файлы", task.inputs.join(", "));
    if (task.constraints?.length) addDetail(list, "Ограничения", task.constraints.join("\n"));
    if (task.tools?.length) addDetail(list, "Инструменты", task.tools.map((tool) => toolNames[tool] ?? tool).join(", "));
    details.hidden = !list.hasChildNodes();
}

function selectedAgents() {
    return [...selectionRows.querySelectorAll("input:checked")].map((checkbox) => {
        const select = checkbox.closest("tr").querySelector("select");
        return { agent_id: checkbox.value, model_id: select.value || null, defaultModel: select.dataset.defaultModel };
    });
}

function selectedCliAgents() {
    return [...cliSelectionRows.querySelectorAll("input[type=checkbox]:checked")].map((checkbox) => ({
        agent_id: checkbox.value,
        model: checkbox.closest("tr").querySelector("input[type=text]").value.trim() || null,
    }));
}

function updateButtons() {
    const mode = modeSelect.value;
    const selections = selectedAgents();
    const hasAgents = mode === "ide" || (mode === "cli" ? selectedCliAgents().length : selections.length);
    startButton.disabled = starting || !taskSelect.value || !hasAgents;
    startButton.textContent = mode === "ide" ? "Создать сравнение" : "Запустить тестирование";
    stopButton.disabled = stopping || !activeIds.has(selectedId);
    byId("demo-note").hidden = mode !== "builtin" || !selections.some((selection) => {
        const id = selection.model_id || selection.defaultModel;
        return models.some((model) => model.id === id && model.provider === "demo");
    });
}

function renderAgentSelection(agents) {
    const available = agents.filter((agent) => agent.type === "builtin" && agent.available !== false);
    if (!available.length) {
        emptyRow(selectionRows, 4, "Добавьте агента с моделью на странице «Конфигурация».");
        return;
    }
    const rows = available.map((agent) => {
        const row = element("tr");
        const checkbox = element("input");
        checkbox.type = "checkbox";
        checkbox.value = agent.id;
        checkbox.setAttribute("aria-label", `Выбрать агента «${agent.name}»`);
        const select = element("select");
        select.disabled = true;
        select.dataset.defaultModel = agent.model;
        select.setAttribute("aria-label", `Модель для агента «${agent.name}»`);
        const defaultName = models.find((model) => model.id === agent.model)?.name ?? agent.model;
        select.add(new Option(`По умолчанию (${defaultName})`, ""));
        for (const model of models) select.add(new Option(model.name, model.id));
        checkbox.addEventListener("change", () => {
            select.disabled = !checkbox.checked;
            updateButtons();
        });
        select.addEventListener("change", updateButtons);
        const checkboxCell = element("td");
        const modelCell = element("td");
        checkboxCell.append(checkbox);
        modelCell.append(select);
        row.append(checkboxCell, element("td", agent.name), element("td", strategies[agent.strategy] ?? agent.strategy), modelCell);
        return row;
    });
    selectionRows.replaceChildren(...rows);
}

async function loadCliAgents() {
    if (loadedCliAgents || loadingCliAgents) return;
    loadingCliAgents = true;
    emptyRow(cliSelectionRows, 4, "Загрузка…");
    try {
        const { items } = await api("/cli-agents");
        const rows = items.map((agent) => {
            const checkbox = element("input");
            checkbox.type = "checkbox";
            checkbox.value = agent.id;
            checkbox.disabled = !agent.available;
            checkbox.setAttribute("aria-label", `Выбрать агента «${agent.name}»`);
            const model = element("input");
            model.type = "text";
            model.disabled = true;
            model.maxLength = 120;
            model.placeholder = "По умолчанию у CLI";
            model.setAttribute("aria-label", `ID модели для агента «${agent.name}»`);
            checkbox.addEventListener("change", () => {
                model.disabled = !checkbox.checked;
                updateButtons();
            });
            const row = element("tr");
            const checkboxCell = element("td");
            const modelCell = element("td");
            checkboxCell.append(checkbox);
            modelCell.append(model);
            row.append(checkboxCell, element("td", agent.name), element("td", agent.available ? "Обнаружен" : "CLI не найден"), modelCell);
            return row;
        });
        if (rows.length) cliSelectionRows.replaceChildren(...rows);
        else emptyRow(cliSelectionRows, 4, "Доступных агентов командной строки пока нет.");
        loadedCliAgents = true;
    } catch (error) {
        emptyRow(cliSelectionRows, 4, error.message);
    } finally {
        loadingCliAgents = false;
        updateButtons();
    }
}

function experimentLabel(experiment) {
    const time = dateText(experiment.created_at, timeFormat);
    const day = dateText(experiment.created_at, dateFormat);
    const status = statusNames[experiment.status] ?? experiment.status;
    const mode = modeNames[experiment.mode];
    return `№${experiment.id} · ${experiment.task_name}${mode ? ` · ${mode}` : ""} · ${status}${day ? ` · ${day} ${time}` : ""}`;
}

function isActive(experiment) {
    return experiment && ["running", "queued", "awaiting_manual"].includes(experiment.status);
}

async function loadHistory() {
    const { items } = await api("/experiments");
    activeIds = new Set(items.filter(isActive).map((experiment) => String(experiment.id)));
    pollingIds = new Set(items.filter((experiment) => isActive(experiment) && experiment.mode !== "ide")
        .map((experiment) => String(experiment.id)));
    if (!selectedId) selectedId = activeIds.values().next().value || (items[0] ? String(items[0].id) : "");
    const options = items.length
        ? items.map((experiment) => new Option(experimentLabel(experiment), String(experiment.id)))
        : [new Option("История пуста", "")];
    const content = options.map((option) => option.textContent).join("\n");
    if (renderedHistory !== content) {
        renderedHistory = content;
        historySelect.replaceChildren(...options);
    }
    historySelect.value = selectedId;
    updateButtons();
}

function runDetail(run) {
    const button = element("button", "Открыть");
    const row = element("tr");
    const cell = element("td");
    const list = element("dl");
    row.className = "detail-row run-detail";
    row.id = `run-detail-${run.id}`;
    cell.colSpan = 10;
    cell.append(list);
    row.append(cell);
    addDetail(list, "Повторение", formatted(run.repetition));
    addDetail(list, "Входные токены", formatted(run.input_tokens));
    addDetail(list, "Выходные токены", formatted(run.output_tokens));
    addDetail(list, "Ошибки", formatted(run.errors));
    addDetail(list, "Причина завершения", run.reason || statusNames[run.status] || "—");
    addDetail(list, "Проверка результата", run.evaluation || "—", true);
    addDetail(list, "Итоговый ответ", run.answer || "—", true);
    button.type = "button";
    button.setAttribute("aria-controls", row.id);
    const update = () => {
        const open = expandedRuns.has(run.id);
        row.hidden = !open;
        button.textContent = open ? "Скрыть" : "Открыть";
        button.setAttribute("aria-expanded", open);
        button.setAttribute("aria-label", `${button.textContent} подробности запуска ${run.agent_name}, повторение ${run.repetition}`);
    };
    button.addEventListener("click", () => {
        if (expandedRuns.has(run.id)) expandedRuns.delete(run.id);
        else expandedRuns.add(run.id);
        update();
    });
    update();
    return { button, row };
}

function appendNumbers(row, numbers) {
    for (const number of numbers) {
        const cell = element("td", number);
        cell.className = "num";
        row.append(cell);
    }
}

function renderResults(runs) {
    const content = JSON.stringify(runs);
    if (content === renderedResults) return;
    renderedResults = content;
    if (!runs.length) {
        emptyRow(resultRows, 10, "Результатов пока нет.");
        return;
    }
    const rows = [];
    for (const run of runs) {
        const row = element("tr");
        const detail = runDetail(run);
        const tokens = run.input_tokens == null || run.output_tokens == null ? null : run.input_tokens + run.output_tokens;
        const success = run.success == null ? "—" : run.success ? "Да" : "Нет";
        row.append(element("td", run.agent_name), element("td", run.model_name), element("td", run.task_name), element("td", success));
        appendNumbers(row, [run.duration, run.steps, run.llm_calls, run.tool_calls, tokens].map(formatted));
        const actionCell = element("td");
        actionCell.append(detail.button);
        row.append(actionCell);
        rows.push(row, detail.row);
    }
    resultRows.replaceChildren(...rows);
}

function renderComparison(comparison) {
    const content = JSON.stringify(comparison);
    if (content === renderedComparison) return;
    renderedComparison = content;
    if (!comparison.length) {
        emptyRow(comparisonRows, 8, "Данных для сравнения пока нет.");
        return;
    }
    const rows = comparison.map((item) => {
        const row = element("tr");
        row.append(element("td", item.agent_name), element("td", item.model_name));
        appendNumbers(row, [
            formatted(item.runs),
            item.success_rate == null ? "н/д" : percentFormat.format(item.success_rate),
            ...[item.average_duration, item.average_steps, item.average_tool_calls, item.average_tokens].map(formatted),
        ]);
        return row;
    });
    comparisonRows.replaceChildren(...rows);
}

function updateMode() {
    const mode = modeSelect.value;
    const manual = mode === "ide";
    const cli = mode === "cli";
    form.classList.toggle("ide-mode", manual);
    form.classList.toggle("cli-mode", cli);
    for (const option of form.querySelectorAll("[data-builtin-option]")) {
        option.hidden = mode !== "builtin";
        const input = option.querySelector('input[type="number"]');
        if (input) input.disabled = option.hidden;
    }
    form.querySelector("[data-automatic-option]").hidden = manual;
    form.elements.timeout.disabled = manual;
    form.elements.timeout.placeholder = cli ? "300" : "Из настроек агента";
    cliOptions.hidden = !cli;
    cliOptions.disabled = !cli;
    byId("ide-options").hidden = !manual;
    updateButtons();
    if (cli) loadCliAgents();
}

function selectedIdeRun() {
    return ideExperiment?.runs.find((run) => String(run.id) === ideRunSelect.value);
}

function renderIdeRun() {
    const run = selectedIdeRun();
    const active = isActive(ideExperiment);
    const workspace = run?.workspace ?? "";
    ideWorkspace.value = workspace;
    byId("ide-workspace-label").hidden = !workspace;
    byId("copy-ide-workspace").hidden = !workspace;
    prepareIdeButton.hidden = !active || run?.status !== "awaiting_workspace";
    prepareIdeButton.disabled = ideBusy;
    ideResultForm.hidden = !active || run?.status !== "awaiting_result";
    saveIdeButton.disabled = ideBusy;
    const { answer, no_result, failure_reason } = ideResultForm.elements;
    byId("ide-answer-field").hidden = no_result.checked;
    byId("ide-failure-field").hidden = !no_result.checked;
    answer.required = !no_result.checked && Boolean(ideExperiment?.settings?.answer_required);
    answer.disabled = no_result.checked;
    failure_reason.required = no_result.checked;
    failure_reason.disabled = !no_result.checked;
    saveIdeButton.textContent = no_result.checked ? "Зафиксировать неуспех" : "Проверить и сохранить результат";
    answer.placeholder = answer.required ? "Вставьте ответ агента" : "Для задачи с проверкой файлов можно оставить пустым";
    byId("ide-run-status").textContent = run ? statusNames[run.status] ?? run.status : "";
}

function renderIdeExperiment(experiment) {
    const section = byId("ide-experiment");
    section.hidden = experiment?.mode !== "ide";
    if (section.hidden) {
        ideExperiment = null;
        return;
    }
    const switched = ideExperiment?.id !== experiment.id;
    const previous = switched ? "" : ideRunSelect.value;
    ideExperiment = experiment;
    idePrompt.value = experiment.settings?.prompt ?? "";
    ideRunSelect.replaceChildren(...experiment.runs.map((run) => new Option(
        `${run.agent_name} · повтор ${run.repetition} · ${statusNames[run.status] ?? run.status}`, String(run.id),
    )));
    const firstPending = experiment.runs.find((run) =>
        ["awaiting_workspace", "awaiting_result"].includes(run.status));
    ideRunSelect.value = previous || String((firstPending ?? experiment.runs[0])?.id ?? "");
    if (switched) {
        ideResultForm.reset();
        showMessage(ideMessage, "");
    }
    renderIdeRun();
}

async function copyField(field, successMessage) {
    try {
        await navigator.clipboard.writeText(field.value);
        showMessage(ideMessage, successMessage);
    } catch {
        field.focus();
        field.select();
        showMessage(ideMessage, "Текст выделен. Нажмите Ctrl+C, чтобы скопировать.");
    }
}

async function submitIdeRun(action, options, successMessage) {
    const run = selectedIdeRun();
    if (!run || ideBusy) return;
    const experimentId = String(ideExperiment.id);
    const endpoint = `/ide-comparisons/${experimentId}/runs/${run.id}/${action}`;
    ideBusy = true;
    renderIdeRun();
    showMessage(ideMessage, "");
    try {
        await api(endpoint, options);
        if (selectedId === experimentId && selectedIdeRun()?.id === run.id && action === "finish") {
            ideResultForm.reset();
            ideRunSelect.value = "";
        }
        await loadHistory();
        await loadView();
        if (selectedId === experimentId) {
            showMessage(ideMessage, successMessage);
        }
    } catch (error) {
        if (selectedId === experimentId) showMessage(ideMessage, error.message, true);
    } finally {
        ideBusy = false;
        renderIdeRun();
    }
}

function renderExperiment(experiment) {
    const experimentId = experiment ? String(experiment.id) : "";
    const switched = experimentId !== renderedExperimentId;
    renderedExperimentId = experimentId;
    const stickToEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 25;
    const logLines = (experiment?.logs ?? []).map(({ time, message: line }) => {
        const clock = dateText(time, timeFormat) || time;
        return clock ? `[${clock}] ${line}` : line;
    });
    const logText = logLines.join("\n") || (experiment ? "Записей пока нет." : "Выберите эксперимент из истории или запустите новый.");
    if (log.textContent !== logText) {
        log.textContent = logText;
        if (switched) log.scrollTop = isActive(experiment) ? log.scrollHeight : 0;
        else if (stickToEnd) log.scrollTop = log.scrollHeight;
    }
    const status = byId("experiment-status");
    const demo = experiment?.demo || experiment?.settings?.demo ? " · Демонстрационный режим" : "";
    const statusText = experiment ? `${experimentLabel(experiment)}${demo}` : "";
    if (status.textContent !== statusText) status.textContent = statusText;
    status.hidden = !experiment;
    const exports = byId("experiment-exports");
    exports.hidden = !experiment;
    if (experiment) {
        const exportPath = `/api/experiments/${encodeURIComponent(experiment.id)}/export`;
        byId("csv-export").href = `${exportPath}?format=csv`;
        byId("json-export").href = `${exportPath}?format=json`;
    }
    renderIdeExperiment(experiment);
    renderResults(experiment?.runs ?? []);
    renderComparison(experiment?.comparison ?? []);
}

async function loadView() {
    const currentRequest = ++viewRequest;
    if (!selectedId) {
        renderExperiment(null);
        return;
    }
    const experiment = await api(`/experiments/${encodeURIComponent(selectedId)}`);
    if (currentRequest !== viewRequest) return;
    if (isActive(experiment)) activeIds.add(selectedId);
    else activeIds.delete(selectedId);
    if (isActive(experiment) && experiment.mode !== "ide") pollingIds.add(selectedId);
    else pollingIds.delete(selectedId);
    const currentOption = historySelect.selectedOptions[0];
    if (currentOption?.value === selectedId) currentOption.textContent = experimentLabel(experiment);
    updateButtons();
    renderExperiment(experiment);
}

function schedulePoll() {
    clearTimeout(pollTimer);
    if (pollingIds.size) pollTimer = setTimeout(poll, 800);
}

async function poll() {
    const viewedActive = pollingIds.has(selectedId);
    try {
        await loadHistory();
        if (viewedActive || pollingIds.has(selectedId)) await loadView();
    } catch (error) {
        showMessage(message, error.message, true);
    } finally {
        schedulePoll();
    }
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const mode = modeSelect.value;
    if (startButton.disabled) return;
    const values = form.elements;
    const options = {
        task_id: taskSelect.value,
        repeats: values.repeats.valueAsNumber,
    };
    if (mode === "ide") {
        options.cursor_model = values.cursor_model.value.trim() || null;
        options.codex_model = values.codex_model.value.trim() || null;
    } else {
        options.timeout = values.timeout.value ? values.timeout.valueAsNumber : null;
        if (mode === "cli") {
            options.selections = selectedCliAgents();
        } else {
            options.selections = selectedAgents().map(({ agent_id, model_id }) => ({ agent_id, model_id }));
            options.max_steps = values.max_steps.value ? values.max_steps.valueAsNumber : null;
        }
    }
    starting = true;
    updateButtons();
    showMessage(message, "");
    try {
        const experiment = await api(experimentEndpoints[mode], jsonRequest("POST", options));
        selectedId = String(experiment.id);
        activeIds.add(selectedId);
        expandedRuns.clear();
        await loadHistory();
        await loadView();
        if (mode === "ide") ideRunSelect.focus();
    } catch (error) {
        showMessage(message, error.message, true);
    } finally {
        starting = false;
        updateButtons();
        schedulePoll();
    }
});

modeSelect.addEventListener("change", updateMode);

ideRunSelect.addEventListener("change", () => {
    ideResultForm.reset();
    showMessage(ideMessage, "");
    renderIdeRun();
});

byId("copy-ide-prompt").addEventListener("click", () => copyField(idePrompt, "Задание скопировано."));
byId("copy-ide-workspace").addEventListener("click", () => copyField(ideWorkspace, "Путь скопирован."));
prepareIdeButton.addEventListener("click", () => submitIdeRun("prepare", { method: "POST" }, "Папка подготовлена."));
ideResultForm.elements.no_result.addEventListener("change", renderIdeRun);

ideResultForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const { answer, duration, no_result, failure_reason } = ideResultForm.elements;
    submitIdeRun("finish", jsonRequest("POST", {
        answer: no_result.checked ? "" : answer.value,
        failure_reason: no_result.checked ? failure_reason.value : null,
        duration: duration.value ? duration.valueAsNumber : null,
    }), no_result.checked ? "Неуспех сохранён." : "Результат проверен и сохранён.");
});

stopButton.addEventListener("click", async () => {
    const id = selectedId;
    if (!activeIds.has(id)) return;
    stopping = true;
    updateButtons();
    showMessage(message, "");
    try {
        await api(`/experiments/${encodeURIComponent(id)}/stop`, { method: "POST" });
        await loadHistory();
        await loadView();
    } catch (error) {
        showMessage(message, error.message, true);
    } finally {
        stopping = false;
        updateButtons();
        schedulePoll();
    }
});

taskSelect.addEventListener("change", () => {
    previewTask();
    updateButtons();
});

historySelect.addEventListener("change", async () => {
    selectedId = historySelect.value;
    expandedRuns.clear();
    updateButtons();
    try {
        await loadView();
    } catch (error) {
        showMessage(message, error.message, true);
    }
});

async function loadSetup() {
    const [taskResponse, agentResponse, modelResponse, historyResponse] = await Promise.allSettled([
        api("/tasks"), api("/agents"), api("/models"), loadHistory(),
    ]);
    if (taskResponse.status === "fulfilled") {
        tasks = taskResponse.value.items;
        taskSelect.replaceChildren(new Option(tasks.length ? "Выберите задачу" : "Заданий пока нет", ""));
        for (const task of tasks) taskSelect.add(new Option(task.name, task.id));
        showWarnings(byId("task-warnings"), taskResponse.value.warnings);
    } else {
        taskSelect.replaceChildren(new Option("Не удалось загрузить задания", ""));
        showMessage(message, taskResponse.reason.message, true);
    }
    if (agentResponse.status === "fulfilled" && modelResponse.status === "fulfilled") {
        models = modelResponse.value.items;
        renderAgentSelection(agentResponse.value.items);
    } else {
        emptyRow(selectionRows, 4, "Не удалось загрузить конфигурации агентов и моделей.");
    }
    if (historyResponse.status === "rejected") {
        historySelect.replaceChildren(new Option("Не удалось загрузить историю", ""));
        showMessage(message, historyResponse.reason.message, true);
    }
    updateMode();
    try {
        await loadView();
    } catch (error) {
        showMessage(message, error.message, true);
    } finally {
        schedulePoll();
    }
}

loadSetup();
