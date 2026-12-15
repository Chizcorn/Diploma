import {
    api, byId, element, emptyRow, jsonRequest, providers, showMessage, showWarnings, strategies, toolNames,
} from "./common.js";

const modelForm = byId("model-form");
const agentForm = byId("agent-form");
const modelFields = modelForm.elements;
const agentFields = agentForm.elements;
const modelRows = byId("model-rows");
const agentRows = byId("agent-rows");
const modelUrls = { ollama: "http://127.0.0.1:11434", openai: "https://api.openai.com/v1", anthropic: "https://api.anthropic.com/v1" };
const keyNames = { openai: "OPENAI_API_KEY", anthropic: "ANTHROPIC_API_KEY" };
const modelStatus = { unchecked: "Не проверена", available: "Доступна", unavailable: "Недоступна" };

let models = [];
let agents = [];
let editingModel = null;
let editingAgent = null;

function updateProviderFields() {
    const provider = modelFields.provider.value;
    const demo = provider === "demo";
    modelFields.base_url.placeholder = modelUrls[provider] ?? "";
    modelFields.base_url.required = provider === "openai_compatible";
    modelFields.api_key_env.placeholder = keyNames[provider] ?? "Имя переменной";
    modelFields.temperature.max = provider === "anthropic" ? 1 : 2;
    for (const name of ["base_url", "api_key_env", "parameters"]) modelFields.namedItem(name).disabled = demo;
}

function modelOptions() {
    const select = agentFields.model;
    const selected = select.value;
    select.replaceChildren(new Option("Выберите модель", ""));
    for (const model of models) select.add(new Option(model.name, model.id));
    select.value = models.some((model) => model.id === selected) ? selected : "";
}

function resetModel() {
    editingModel = null;
    modelForm.reset();
    byId("model-options").open = false;
    byId("model-save").textContent = "Добавить модель";
    byId("model-cancel").hidden = true;
    updateProviderFields();
}

function editModel(model) {
    editingModel = model.id;
    for (const field of ["name", "provider", "model", "base_url", "api_key_env", "temperature", "max_tokens", "timeout"]) {
        modelFields.namedItem(field).value = model[field] ?? "";
    }
    const hasParameters = Object.keys(model.parameters ?? {}).length > 0;
    modelFields.parameters.value = hasParameters ? JSON.stringify(model.parameters, null, 2) : "";
    byId("model-options").open = hasParameters;
    byId("model-save").textContent = "Сохранить изменения";
    byId("model-cancel").hidden = false;
    showMessage(byId("model-message"), "");
    updateProviderFields();
    modelFields.namedItem("name").focus();
}

function resetAgent() {
    editingAgent = null;
    agentForm.reset();
    byId("agent-save").textContent = "Добавить агента";
    byId("agent-cancel").hidden = true;
}

function editAgent(agent) {
    editingAgent = agent.id;
    for (const field of ["name", "strategy", "model"]) {
        agentFields.namedItem(field).value = agent[field] ?? "";
    }
    agentFields.max_steps.value = agent.settings.max_steps;
    agentFields.timeout.value = agent.settings.timeout;
    for (const checkbox of agentFields.tools) checkbox.checked = agent.tools.includes(checkbox.value);
    byId("agent-save").textContent = "Сохранить изменения";
    byId("agent-cancel").hidden = false;
    showMessage(byId("agent-message"), "");
    agentFields.namedItem("name").focus();
}

function rowButton(label, callback) {
    const button = element("button", label);
    button.type = "button";
    button.addEventListener("click", callback);
    return button;
}

function resourcePath(resource, id) {
    return `/${resource}/${encodeURIComponent(id)}`;
}

function exportLinks(resource, item) {
    const details = element("details");
    const links = element("div");
    links.className = "export-links";
    for (const format of ["yaml", "json"]) {
        const link = element("a", format.toUpperCase());
        link.href = `/api${resourcePath(resource, item.id)}/export?format=${format}`;
        link.setAttribute("aria-label", `Экспортировать конфигурацию «${item.name}» в ${format.toUpperCase()}`);
        links.append(link);
    }
    details.append(element("summary", "Экспорт конфигурации"), links);
    return details;
}

function updateStatus(cell, model) {
    cell.textContent = modelStatus[model.status] ?? modelStatus.unchecked;
    if (model.status_message) {
        const description = element("span", model.status_message);
        description.className = "hint cell-hint";
        cell.append(description);
    }
}

async function checkModel(model, button, statusCell) {
    const message = byId("model-message");
    button.disabled = true;
    button.textContent = "Проверяем…";
    showMessage(message, "");
    try {
        const status = await api(`${resourcePath("models", model.id)}/check`, { method: "POST" });
        Object.assign(model, status);
        updateStatus(statusCell, model);
    } catch (error) {
        showMessage(message, error.message, true);
    } finally {
        button.disabled = false;
        button.textContent = "Проверить подключение";
    }
}

async function removeConfig(resource, item) {
    const isModel = resource === "models";
    const message = byId(isModel ? "model-message" : "agent-message");
    if (!window.confirm(`Удалить конфигурацию «${item.name}»?`)) return;
    showMessage(message, "");
    try {
        await api(resourcePath(resource, item.id), { method: "DELETE" });
        if (isModel && editingModel === item.id) resetModel();
        if (!isModel && editingAgent === item.id) resetAgent();
        await loadConfigs();
        showMessage(message, `Конфигурация «${item.name}» удалена.`);
    } catch (error) {
        showMessage(message, error.message, true);
    }
}

function rowActions(resource, item, edit, check) {
    const cell = element("td");
    cell.className = "row-actions";
    const controls = element("div");
    controls.className = "actions";
    if (edit) controls.append(rowButton("Изменить", edit));
    controls.append(rowButton("Удалить", () => removeConfig(resource, item)));
    if (check) controls.append(rowButton("Проверить подключение", (event) => check(event.currentTarget)));
    cell.append(controls, exportLinks(resource, item));
    return cell;
}

function renderModels() {
    if (!models.length) {
        emptyRow(modelRows, 6, "Моделей пока нет.");
        return;
    }
    const rows = models.map((model) => {
        const row = element("tr");
        const statusCell = element("td");
        updateStatus(statusCell, model);
        row.append(
            element("td", model.name), element("td", providers[model.provider] ?? model.provider),
            element("td", model.model), element("td", model.base_url || modelUrls[model.provider] || "—"),
            statusCell,
            rowActions("models", model, () => editModel(model), (button) => checkModel(model, button, statusCell)),
        );
        return row;
    });
    modelRows.replaceChildren(...rows);
}

function renderAgents() {
    if (!agents.length) {
        emptyRow(agentRows, 6, "Агентов пока нет.");
        return;
    }
    const rows = agents.map((agent) => {
        const builtin = agent.type === "builtin";
        const type = element("td", builtin ? "Встроенный" : "Внешний");
        if (!builtin || agent.available === false) {
            const status = element("span", agent.status_message || "Недоступен для запуска");
            status.className = "hint cell-hint";
            type.append(status);
        }
        const configuredModel = models.find((model) => model.id === agent.model);
        const row = element("tr");
        row.append(
            element("td", agent.name), type, element("td", strategies[agent.strategy] ?? agent.strategy),
            element("td", configuredModel?.name ?? agent.model ?? "—"),
            element("td", agent.tools.map((tool) => toolNames[tool] ?? tool).join(", ") || "—"),
            rowActions("agents", agent, builtin ? () => editAgent(agent) : null),
        );
        return row;
    });
    agentRows.replaceChildren(...rows);
}

async function loadConfigs() {
    const [modelResponse, agentResponse] = await Promise.allSettled([api("/models"), api("/agents")]);
    if (modelResponse.status === "fulfilled") {
        models = modelResponse.value.items;
        showWarnings(byId("model-warnings"), modelResponse.value.warnings);
        renderModels();
    } else {
        emptyRow(modelRows, 6, modelResponse.reason.message);
    }
    modelOptions();
    if (agentResponse.status === "fulfilled") {
        agents = agentResponse.value.items;
        showWarnings(byId("agent-warnings"), agentResponse.value.warnings);
        renderAgents();
    } else {
        emptyRow(agentRows, 6, agentResponse.reason.message);
    }
}

function modelPayload() {
    const provider = modelFields.provider.value;
    const demo = provider === "demo";
    let parameters;
    try {
        parameters = demo ? {} : JSON.parse(modelFields.parameters.value.trim() || "{}");
        if (!parameters || typeof parameters !== "object" || Array.isArray(parameters)) throw new Error();
    } catch {
        byId("model-options").open = true;
        modelFields.parameters.focus();
        throw new Error("Дополнительные параметры должны быть объектом JSON.");
    }
    return {
        name: modelFields.namedItem("name").value.trim(),
        provider,
        model: modelFields.model.value.trim(),
        base_url: demo ? null : modelFields.base_url.value.trim() || null,
        api_key_env: demo ? null : modelFields.api_key_env.value.trim() || null,
        temperature: modelFields.temperature.value === "" ? null : modelFields.temperature.valueAsNumber,
        max_tokens: modelFields.max_tokens.valueAsNumber,
        timeout: modelFields.timeout.valueAsNumber,
        parameters,
    };
}

function agentPayload() {
    return {
        name: agentFields.namedItem("name").value.trim(),
        type: "builtin",
        strategy: agentFields.strategy.value,
        model: agentFields.model.value,
        settings: { max_steps: agentFields.max_steps.valueAsNumber, timeout: agentFields.timeout.valueAsNumber },
        tools: Array.from(agentFields.tools).filter((checkbox) => checkbox.checked).map((checkbox) => checkbox.value),
    };
}

function bindForm(kind, resource, buildPayload, editedId, resetForm) {
    const form = byId(`${kind}-form`);
    const formButton = byId(`${kind}-save`);
    const importForm = byId(`${kind}-import`);
    const importButton = importForm.querySelector("button");
    const file = byId(`${kind}-file`);
    const fileName = byId(`${kind}-file-name`);
    const message = byId(`${kind}-message`);
    const showFileName = () => { fileName.textContent = file.files[0]?.name || "Файл не выбран"; };
    file.addEventListener("change", showFileName);
    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        const id = editedId();
        formButton.disabled = true;
        showMessage(message, "");
        try {
            const payload = buildPayload();
            if (id) payload.id = id;
            await api(id ? resourcePath(resource, id) : `/${resource}`, jsonRequest(id ? "PUT" : "POST", payload));
            resetForm();
            await loadConfigs();
            showMessage(message, id ? "Изменения сохранены." : `Конфигурация «${payload.name}» добавлена.`);
        } catch (error) {
            showMessage(message, error.message, true);
        } finally {
            formButton.disabled = false;
        }
    });
    importForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (!file.files.length) {
            showMessage(message, "Выберите файл конфигурации в формате JSON или YAML.", true);
            file.focus();
            return;
        }
        showMessage(message, "");
        importButton.disabled = true;
        try {
            await api(`/${resource}/import`, { method: "POST", body: new FormData(importForm) });
            importForm.reset();
            showFileName();
            await loadConfigs();
            showMessage(message, "Конфигурация импортирована.");
        } catch (error) {
            showMessage(message, error.message, true);
        } finally {
            importButton.disabled = false;
        }
    });
    byId(`${kind}-cancel`).addEventListener("click", resetForm);
}

modelFields.provider.addEventListener("change", updateProviderFields);
bindForm("model", "models", modelPayload, () => editingModel, resetModel);
bindForm("agent", "agents", agentPayload, () => editingAgent, resetAgent);
updateProviderFields();
loadConfigs();
