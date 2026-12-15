export const byId = (id) => document.getElementById(id);

export const providers = {
    ollama: "Ollama",
    openai: "OpenAI",
    openai_compatible: "OpenAI-совместимый API",
    anthropic: "Anthropic",
    demo: "Демонстрационный провайдер",
};

export const strategies = { react: "ReAct", plan_execute: "Plan-and-Execute", graph: "Graph-based" };

export const toolNames = {
    list_files: "Список файлов",
    read_file: "Чтение файла",
    search_text: "Поиск текста",
    write_file: "Запись файла",
    parse_json: "Разбор JSON",
};

export function element(tag, value) {
    const node = document.createElement(tag);
    if (value !== undefined) node.textContent = value;
    return node;
}

export function emptyRow(tbody, columns, message) {
    const cell = element("td", message);
    cell.colSpan = columns;
    tbody.replaceChildren(element("tr"));
    tbody.firstChild.append(cell);
}

export function showMessage(node, message, error = false) {
    node.textContent = message;
    node.dataset.error = error;
    node.hidden = !message;
}

export function showWarnings(node, warnings) {
    node.replaceChildren(...warnings.map((warning) => element("li", warning)));
    node.hidden = warnings.length === 0;
}

export async function api(path, options) {
    let response;
    try {
        response = await fetch(`/api${path}`, options);
    } catch (error) {
        if (error.name === "AbortError") throw error;
        throw new Error("Стенд не отвечает. Проверьте, запущен ли сервер.");
    }
    if (response.status === 204) return null;
    const data = await response.json().catch(() => null);
    if (!response.ok) {
        const detail = data?.detail;
        if (typeof detail === "string") throw new Error(detail);
        if (Array.isArray(detail)) {
            const fields = detail.map((entry) => entry.loc?.slice(1).join(".")).filter(Boolean).join(", ");
            throw new Error(fields ? `Проверьте поля ${fields}.` : "Проверьте данные формы.");
        }
        throw new Error(`Ошибка запроса (${response.status}).`);
    }
    return data;
}

export function jsonRequest(method, body) {
    return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}
