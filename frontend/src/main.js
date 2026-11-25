/** Application shell: navigation, status, routing. */

import { api } from "./api.js";
import { currentRoute, navigate, routes } from "./router.js";
import { clear, h, icon, toast } from "./utils.js";

const nav = document.getElementById("nav");
const view = document.getElementById("view");
const titleNode = document.getElementById("page-title");
const subtitleNode = document.getElementById("page-subtitle");
const sidebar = document.getElementById("sidebar");
const statusCard = document.getElementById("runtime-status");
const backendPill = document.getElementById("backend-pill");

let cleanup = null;
let mountToken = 0;

function groupRoutes() {
  const groups = new Map();
  for (const route of routes) {
    if (!groups.has(route.group)) groups.set(route.group, []);
    groups.get(route.group).push(route);
  }
  return groups;
}

function renderNav(activeId) {
  clear(nav);
  for (const [group, items] of groupRoutes()) {
    nav.appendChild(h("div", { class: "nav-section" }, group));
    for (const route of items) {
      nav.appendChild(
        h(
          "a",
          {
            class: `nav-link ${route.id === activeId ? "active" : ""}`,
            href: `#${route.path}`,
            "aria-current": route.id === activeId ? "page" : null,
          },
          icon(route.icon, { size: 18 }),
          h("span", {}, route.title),
          route.id === "experiments" ? h("span", { class: "nav-badge" }, "OBJ 2") : null,
          route.id === "evaluation" ? h("span", { class: "nav-badge" }, "OBJ 3") : null,
        ),
      );
    }
  }
}

async function mountRoute() {
  const route = currentRoute();
  const token = ++mountToken;

  if (typeof cleanup === "function") {
    try {
      cleanup();
    } catch (error) {
      console.error("cleanup failed", error);
    }
    cleanup = null;
  }

  renderNav(route.id);
  titleNode.textContent = route.title;
  subtitleNode.textContent = route.subtitle;
  document.title = `${route.title} · Indic Summarization Studio`;
  sidebar.classList.remove("open");

  clear(view);
  view.appendChild(
    h(
      "div",
      { class: "page-loading" },
      h("span", { class: "spinner" }),
      h("p", {}, `Loading ${route.title.toLowerCase()}…`),
    ),
  );

  try {
    const module = await route.load();
    if (token !== mountToken) return;
    clear(view);
    const result = await module.default(view, { navigate });
    if (token !== mountToken) {
      if (result && typeof result.destroy === "function") result.destroy();
      return;
    }
    cleanup = result && typeof result.destroy === "function" ? result.destroy : null;
  } catch (error) {
    if (token !== mountToken) return;
    console.error(error);
    clear(view);
    view.appendChild(
      h(
        "div",
        { class: "card card-pad" },
        h(
          "div",
          { class: "alert bad" },
          icon("alert", { size: 17 }),
          h(
            "div",
            {},
            h("strong", {}, "This page failed to load"),
            h("div", {}, error.message || String(error)),
          ),
        ),
        h(
          "div",
          { class: "row", style: { marginTop: "16px" } },
          h(
            "button",
            { class: "btn btn-primary", type: "button", onclick: () => mountRoute() },
            "Retry",
          ),
        ),
      ),
    );
  }
}

async function loadHealth() {
  const dot = h("span", { class: "status-dot loading" });
  try {
    const health = await api.health();
    clear(statusCard);
    statusCard.appendChild(dot);
    dot.className = "status-dot";
    statusCard.appendChild(
      h(
        "div",
        {},
        h("strong", {}, health.model_backend === "hf" ? "Neural backend ready" : "Demo backend active"),
        h(
          "small",
          {},
          `v${health.version} · ${health.torch_available ? "torch" : "no torch"} · ${
            health.bertscore_available ? "BERTScore" : "ROUGE only"
          }`,
        ),
      ),
    );
    backendPill.hidden = false;
    backendPill.className = `pill ${health.model_backend === "hf" ? "pill-good" : "pill-warn"}`;
    backendPill.textContent =
      health.model_backend === "hf" ? "IndicBART · HF backend" : "Demo / extractive backend";
    backendPill.title =
      health.model_backend === "hf"
        ? "A Hugging Face checkpoint is serving inference."
        : "torch/transformers are absent, so inference falls back to the extractive demo.";
  } catch (error) {
    clear(statusCard);
    statusCard.appendChild(dot);
    dot.className = "status-dot bad";
    statusCard.appendChild(
      h("div", {}, h("strong", {}, "API unreachable"), h("small", {}, error.message)),
    );
    toast("Backend unreachable", { body: "Start uvicorn and reload this page.", kind: "bad" });
  }
}

/* mobile nav */
document.getElementById("menu-btn").addEventListener("click", () => {
  sidebar.classList.toggle("open");
});
document.addEventListener("click", (event) => {
  if (
    window.innerWidth <= 860 &&
    sidebar.classList.contains("open") &&
    !sidebar.contains(event.target) &&
    !event.target.closest("#menu-btn")
  ) {
    sidebar.classList.remove("open");
  }
});

window.addEventListener("hashchange", mountRoute);
window.addEventListener("unhandledrejection", (event) => {
  console.error(event.reason);
});

if (!location.hash) navigate("/playground");
renderNav(currentRoute().id);
loadHealth();
mountRoute();
