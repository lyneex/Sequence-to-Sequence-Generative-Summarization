/** Small DOM + formatting helpers shared by every page. */

export function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class" || key === "className") node.className = value;
    else if (key === "html") node.innerHTML = value;
    else if (key === "text") node.textContent = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key === "style" && typeof value === "object") Object.assign(node.style, value);
    else if (key.startsWith("on") && typeof value === "function") {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (key === "value") node.value = value;
    else if (key === "checked" || key === "disabled" || key === "selected" || key === "open") {
      node[key] = Boolean(value);
    } else node.setAttribute(key, value);
  }
  append(node, children);
  return node;
}

export function append(parent, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    parent.appendChild(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return parent;
}

export function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
  return node;
}

export function svg(path, { size = 18, stroke = 1.9, viewBox = "0 0 24 24" } = {}) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  node.setAttribute("viewBox", viewBox);
  node.setAttribute("width", size);
  node.setAttribute("height", size);
  node.setAttribute("fill", "none");
  node.setAttribute("stroke", "currentColor");
  node.setAttribute("stroke-width", stroke);
  node.setAttribute("stroke-linecap", "round");
  node.setAttribute("stroke-linejoin", "round");
  node.innerHTML = path;
  return node;
}

export const icons = {
  play: '<path d="M7 4.5v15l12-7.5-12-7.5Z"/>',
  spark: '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M5.6 5.6l2.8 2.8M15.6 15.6l2.8 2.8M18.4 5.6l-2.8 2.8M8.4 15.6l-2.8 2.8"/>',
  chart: '<path d="M4 19V5M4 19h16"/><path d="M8 15v-3M12 15V8M16 15v-5"/>',
  flask: '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4a2 2 0 0 0 1.8-3l-5-9V3"/><path d="M7.5 15h9"/>',
  cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 3v3M15 3v3M9 18v3M15 18v3M3 9h3M3 15h3M18 9h3M18 15h3"/>',
  layers: '<path d="m12 3 8 4.5-8 4.5-8-4.5L12 3Z"/><path d="m4 12 8 4.5 8-4.5"/><path d="m4 16.5 8 4.5 8-4.5"/>',
  book: '<path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v15H6.5A2.5 2.5 0 0 0 4 20.5V5.5Z"/><path d="M4 20.5A2.5 2.5 0 0 1 6.5 18H20"/>',
  copy: '<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h8"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  check: '<path d="m5 13 4 4L19 7"/>',
  alert: '<path d="M12 3 2.5 20h19L12 3Z"/><path d="M12 9v5M12 17.2v.1"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 7.8v.1"/>',
  download: '<path d="M12 3v12M7 10l5 5 5-5M4 20h16"/>',
  refresh: '<path d="M20 11a8 8 0 1 0-2.3 6.3"/><path d="M20 4v7h-7"/>',
  trash: '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>',
  external: '<path d="M14 4h6v6"/><path d="M20 4 11 13"/><path d="M18 14v5a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h5"/>',
  arrow: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  shield: '<path d="M12 3 5 6v5c0 4.5 3 8.3 7 10 4-1.7 7-5.5 7-10V6l-7-3Z"/><path d="m9 12 2 2 4-4"/>',
  bolt: '<path d="M13 2 4 14h6l-1 8 9-12h-6l1-8Z"/>',
  upload: '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 20h16"/>',
};

export function icon(name, opts) {
  return svg(icons[name] || icons.info, opts);
}

/* ------------------------------------------------------------------ numbers */
export function pct(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return `${(Number(value) * 100).toFixed(digits)}%`;
}

export function pctRaw(value, digits = 1) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return `${Number(value).toFixed(digits)}%`;
}

export function num(value, digits = 0) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
  return Number(value).toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function ms(value) {
  if (value === null || value === undefined) return "—";
  return value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${Math.round(value)} ms`;
}

export function truncate(text, length = 160) {
  if (!text) return "";
  return text.length > length ? `${text.slice(0, length - 1).trimEnd()}…` : text;
}

export function titleCase(text) {
  return String(text || "")
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (char) => char.toUpperCase());
}

export function timeAgo(iso) {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const seconds = Math.round((Date.now() - date.getTime()) / 1000);
  if (seconds < 45) return "just now";
  if (seconds < 90) return "1 min ago";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric" }) +
    " " + date.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}

/* --------------------------------------------------------------------- ui */
export function scoreTone(value) {
  if (value === null || value === undefined) return "";
  if (value >= 0.7) return "good";
  if (value >= 0.45) return "warn";
  return "bad";
}

export function metricCard({ label, value, meta, tone = "" }) {
  return h(
    "div",
    { class: `metric ${tone}` },
    h("span", { class: "label" }, label),
    h("span", { class: "value" }, value),
    meta ? h("span", { class: "meta" }, meta) : null,
  );
}

export function scoreRow(label, value, { format = pct, tone } = {}) {
  const safe = Number(value ?? 0);
  return h(
    "div",
    { class: "score-row" },
    h("span", { class: "score-label" }, label),
    h(
      "div",
      { class: `bar ${tone || scoreTone(safe)}` },
      h("span", { style: { width: `${Math.max(0, Math.min(100, safe * 100))}%` } }),
    ),
    h("span", { class: "score-value" }, format(value)),
  );
}

export function alertBox(kind, title, body) {
  return h(
    "div",
    { class: `alert ${kind}` },
    icon(kind === "warn" || kind === "bad" ? "alert" : kind === "good" ? "check" : "info", {
      size: 17,
    }),
    h("div", {}, title ? h("strong", { style: { color: "inherit" } }, title) : null, body ? h("div", {}, body) : null),
  );
}

export function emptyState({ title, body, action }) {
  return h(
    "div",
    { class: "empty" },
    icon("spark", { size: 40, stroke: 1.4 }),
    h("h3", {}, title),
    body ? h("p", {}, body) : null,
    action || null,
  );
}

/* ------------------------------------------------------------------ toast */
export function toast(title, { body = "", kind = "info", timeout = 5200 } = {}) {
  const stack = document.getElementById("toasts");
  if (!stack) return;
  const node = h(
    "div",
    { class: `toast ${kind}`, role: "status" },
    h(
      "div",
      { style: { minWidth: "0" } },
      h("strong", {}, title),
      body ? h("div", { style: { color: "var(--muted)" } }, body) : null,
    ),
    h(
      "button",
      {
        class: "close",
        type: "button",
        "aria-label": "Dismiss",
        onclick: () => node.remove(),
      },
      "×",
    ),
  );
  stack.appendChild(node);
  if (timeout) setTimeout(() => node.remove(), timeout);
}

/* ---------------------------------------------------------------- clipboard */
export async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast("Copied to clipboard", { kind: "good", timeout: 2200 });
  } catch {
    toast("Copy failed", { body: "Your browser blocked clipboard access.", kind: "bad" });
  }
}

/* --------------------------------------------------------------- builders */
export function field(label, control, hint) {
  return h(
    "div",
    { class: "field" },
    h("label", {}, label),
    control,
    hint ? h("span", { class: "hint" }, hint) : null,
  );
}

export function select(options, value, onChange, attrs = {}) {
  const node = h("select", { class: "select", ...attrs });
  for (const option of options) {
    const normalized = typeof option === "string" ? { value: option, label: option } : option;
    node.appendChild(
      h(
        "option",
        { value: normalized.value, selected: normalized.value === value },
        normalized.label,
      ),
    );
  }
  if (onChange) node.addEventListener("change", () => onChange(node.value));
  return node;
}

export function toggle(label, checked, onChange) {
  const input = h("input", { type: "checkbox", checked });
  input.addEventListener("change", () => onChange(input.checked));
  return h("label", { class: "toggle" }, input, h("span", {}, label));
}

export function slider({ label, min, max, step = 1, value, format = (v) => v, onInput }) {
  const output = h("output", {}, format(value));
  const input = h("input", {
    type: "range",
    min,
    max,
    step,
    value,
    oninput: () => {
      output.textContent = format(input.value);
      onInput?.(Number(input.value));
    },
  });
  return h(
    "div",
    { class: "slider-field" },
    h("div", { class: "slider-head" }, h("span", {}, label), output),
    input,
  );
}

export function loadingRow(label = "Working…") {
  return h(
    "div",
    { class: "row", style: { color: "var(--muted)", fontSize: "12.5px" } },
    h("span", { class: "spinner", style: { width: "18px", height: "18px" } }),
    h("span", {}, label),
  );
}

export function statusPill(status) {
  const map = {
    completed: "pill-good",
    running: "pill-accent",
    queued: "pill-cyan",
    failed: "pill-bad",
    cancelled: "pill-warn",
    faithful: "pill-good",
    mostly_faithful: "pill-cyan",
    risky: "pill-warn",
    unsupported: "pill-bad",
  };
  return h("span", { class: `pill ${map[status] || "pill-soft"}` }, titleCase(status || "unknown"));
}
