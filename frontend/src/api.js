/** Thin fetch wrapper around the FastAPI backend. */

const params = new URLSearchParams(location.search);
export const API_BASE =
  params.get("api") ||
  localStorage.getItem("summ.api") ||
  (location.port === "5173" ? "http://127.0.0.1:8000/api/v1" : "/api/v1");

export class ApiError extends Error {
  constructor(message, { status = 0, code = "request_failed", details = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function parse(response) {
  const text = await response.text();
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

function errorMessage(payload, status) {
  if (!payload) return `Request failed with HTTP ${status}`;
  if (payload.error) {
    const { message, details } = payload.error;
    if (details && typeof details === "string") return `${message} ${details}`;
    if (Array.isArray(details) && details.length) return `${message} ${details.join("; ")}`;
    return message || `Request failed with HTTP ${status}`;
  }
  if (Array.isArray(payload.detail)) {
    return payload.detail.map((item) => `${item.loc?.join(".") ?? ""}: ${item.msg}`).join("; ");
  }
  if (typeof payload.detail === "string") return payload.detail;
  return `Request failed with HTTP ${status}`;
}

async function request(path, { method = "GET", body, signal } = {}) {
  const headers = {};
  if (body !== undefined) headers["Content-Type"] = "application/json";
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError(
      `Cannot reach the API at ${API_BASE}. Is the backend running?`,
      { code: "network_error" },
    );
  }
  const payload = await parse(response);
  if (!response.ok) {
    throw new ApiError(errorMessage(payload, response.status), {
      status: response.status,
      code: payload?.error?.code || "request_failed",
      details: payload?.error?.details ?? payload,
    });
  }
  return payload;
}

export const api = {
  base: API_BASE,
  health: (options) => request("/health", options),
  meta: (options) => request("/meta", options),
  languages: (options) => request("/languages", options),
  models: (options) => request("/models", options),
  modelStatus: (options) => request("/models/status", options),

  summarize: (body, options) => request("/summarize", { ...options, method: "POST", body }),
  compare: (body, options) => request("/summarize/compare", { ...options, method: "POST", body }),

  evaluate: (body, options) => request("/evaluate", { ...options, method: "POST", body }),
  evaluateDataset: (body, options) =>
    request("/evaluate/dataset", { ...options, method: "POST", body }),
  evaluations: (options) => request("/evaluations", options),
  evaluation: (id, options) => request(`/evaluations/${encodeURIComponent(id)}`, options),
  evaluationMarkdownUrl: (id) =>
    `${API_BASE}/evaluations/${encodeURIComponent(id)}/markdown`,

  datasets: (options) => request("/datasets", options),
  preview: (id, { language = "hi", split = "test", limit = 5 } = {}, options) =>
    request(
      `/datasets/${encodeURIComponent(id)}/preview?language=${encodeURIComponent(language)}` +
        `&split=${encodeURIComponent(split)}&limit=${limit}`,
      options,
    ),

  vocabLatest: (options) => request("/experiments/vocab-sharing", options),
  vocabAnalyze: (body, options) =>
    request("/experiments/vocab-sharing/analyze", { ...options, method: "POST", body }),
  vocabMarkdownUrl: () => `${API_BASE}/experiments/vocab-sharing/markdown`,

  trainingStatus: (options) => request("/training/status", options),
  trainingJobs: (options) => request("/training/jobs", options),
  trainingJob: (id, options) => request(`/training/jobs/${encodeURIComponent(id)}`, options),
  createTrainingJob: (body, options) =>
    request("/training/jobs", { ...options, method: "POST", body }),
  cancelTrainingJob: (id, options) =>
    request(`/training/jobs/${encodeURIComponent(id)}/cancel`, { ...options, method: "POST" }),
};
