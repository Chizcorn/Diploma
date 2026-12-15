import { api, byId, element, emptyRow, jsonRequest, showMessage, showWarnings, strategies, toolNames } from "./common.js";

const form = byId("experiment-form");
const taskSelect = byId("task-select");
const historySelect = byId("history-select");
const selectionRows = byId("selection-rows");
const resultRows = byId("result-rows");
const comparisonRows = byId("comparison-rows");
const log = byId("log-content");
const message = byId("test-message");
const startButton = byId("start-run");
const stopButton = byId("stop-run");

const statusNames = {
    queued: "В очереди",
    running: "Выполняется",
    completed: "Завершён",
    cancelled: "Остановлен",
    failed: "Ошибка выполнения",
};
const timeFormat = new Intl.DateTimeFormat("ru-RU", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const dateFormat = new Intl.DateTimeFormat("ru-RU", { day: "2-digit", month: "2-digit", year: "numeric" });
const numberFormat = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });
const percentFormat = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 1 });

let tasks = [];
let models = [];
let selectedId = "";
let activeIds = new Set();
let renderedHistory = "";
let renderedExperimentId = "";
let pollTimer;
let starting = false;
let stopping = false;
let viewRequest = 0;
let renderedResults = "";
let renderedComparison = "";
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

function updateButtons() {
    const selections = selectedAgents();
    startButton.disabled = starting || !taskSelect.value || selections.length === 0;
    stopButton.disabled = stopping || !activeIds.has(selectedId);
    byId("demo-note").hidden = !selections.some((selection) => {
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

function experimentLabel(experiment) {
    const time = dateText(experiment.created_at, timeFormat);
    const day = dateText(experiment.created_at, dateFormat);
    const status = statusNames[experiment.status] ?? experiment.status;
    return `№${experiment.id} · ${experiment.task_name} · ${status}${day ? ` · ${day} ${time}` : ""}`;
}

function isActive(experiment) {
    return experiment && ["running", "queued"].includes(experiment.status);
}

async function loadHistory() {
    const { items } = await api("/experiments");
    activeIds = new Set(items.filter(isActive).map((experiment) => String(experiment.id)));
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
    const currentOption = historySelect.selectedOptions[0];
    if (currentOption?.value === selectedId) currentOption.textContent = experimentLabel(experiment);
    updateButtons();
    renderExperiment(experiment);
}

function schedulePoll() {
    clearTimeout(pollTimer);
    if (activeIds.size) pollTimer = setTimeout(poll, 800);
}

async function poll() {
    const viewedActive = activeIds.has(selectedId);
    try {
        await loadHistory();
        if (viewedActive || activeIds.has(selectedId)) await loadView();
    } catch (error) {
        showMessage(message, error.message, true);
    } finally {
        schedulePoll();
    }
}

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const selections = selectedAgents().map(({ agent_id, model_id }) => ({ agent_id, model_id }));
    if (!selections.length || starting) return;
    const values = form.elements;
    const options = {
        task_id: taskSelect.value,
        selections,
        repeats: values.repeats.valueAsNumber,
        max_steps: values.max_steps.value ? values.max_steps.valueAsNumber : null,
        timeout: values.timeout.value ? values.timeout.valueAsNumber : null,
    };
    starting = true;
    updateButtons();
    showMessage(message, "");
    try {
        const experiment = await api("/experiments", jsonRequest("POST", options));
        selectedId = String(experiment.id);
        activeIds.add(selectedId);
        expandedRuns.clear();
        await loadHistory();
        await loadView();
    } catch (error) {
        showMessage(message, error.message, true);
    } finally {
        starting = false;
        updateButtons();
        schedulePoll();
    }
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
    updateButtons();
    try {
        await loadView();
    } catch (error) {
        showMessage(message, error.message, true);
    } finally {
        schedulePoll();
    }
}

loadSetup();
