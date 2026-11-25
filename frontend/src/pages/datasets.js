/** Dataset catalog and preview. */

import { api } from "../api.js";
import {
  alertBox,
  clear,
  field,
  h,
  icon,
  num,
  select,
  toast,
} from "../utils.js";

export default async function mount(view) {
  const state = { datasets: [], selected: null, preview: null };

  const cardsArea = h("div", { class: "grid-2" });
  const previewArea = h("div", { class: "stack" });

  const datasetSelect = select([], "", async (value) => {
    state.selected = state.datasets.find((item) => item.id === value) || null;
    await loadPreview();
  });
  const languageSelect = select([], "hi", () => loadPreview());
  const splitSelect = select(
    [
      { value: "test", label: "test" },
      { value: "validation", label: "validation" },
      { value: "train", label: "train" },
    ],
    "test",
    () => loadPreview(),
  );
  const limitInput = h("input", {
    class: "input",
    type: "number",
    min: 1,
    max: 50,
    value: 5,
    onchange: () => loadPreview(),
  });

  async function loadPreview() {
    if (!state.selected) return;
    clear(previewArea);
    previewArea.appendChild(
      h(
        "div",
        { class: "card card-pad row" },
        h("span", { class: "spinner", style: { width: "16px", height: "16px" } }),
        "Loading rows…",
      ),
    );
    try {
      const preview = await api.preview(state.selected.id, {
        language: languageSelect.value,
        split: splitSelect.value,
        limit: Math.max(1, Math.min(50, Number(limitInput.value) || 5)),
      });
      state.preview = preview;
      renderPreview();
    } catch (error) {
      clear(previewArea);
      previewArea.appendChild(
        alertBox(
          "warn",
          `No preview for ${state.selected.id}`,
          h(
            "div",
            {},
            h("p", {}, error.message),
            h(
              "p",
              { style: { marginTop: "8px" } },
              "For indicnlg run ",
              h("code", {}, "python scripts/download_data.py --dataset indicnlg"),
              "; for CNN/DailyMail place the Kaggle CSVs under ",
              h("code", {}, "data/raw/cnn_dailymail"),
              ".",
            ),
          ),
        ),
      );
    }
  }

  function renderPreview() {
    clear(previewArea);
    const preview = state.preview;
    if (!preview) return;
    previewArea.appendChild(
      h(
        "div",
        { class: "card" },
        h(
          "div",
          { class: "card-head" },
          h(
            "div",
            {},
            h("h3", {}, `${preview.dataset} · ${preview.language.toUpperCase()} · ${preview.split}`),
            h("p", {}, `${num(preview.total)} rows in this split · showing ${preview.rows.length}`),
          ),
          h("span", { class: "pill pill-accent" }, "Source → Target"),
        ),
        h(
          "div",
          { class: "card-body stack" },
          ...preview.rows.map((row, index) =>
            h(
              "div",
              { class: "card card-pad stack", style: { gap: "10px", background: "rgba(2, 6, 23, 0.4)" } },
              h(
                "div",
                { class: "row-between" },
                h("span", { class: "pill pill-soft" }, `Row ${index + 1}`),
                h("span", { class: "hint" }, `${num(row.input.length)} chars → ${num(row.target.length)} chars`),
              ),
              h(
                "div",
                {},
                h("div", { class: "field-label", style: { marginBottom: "4px" } }, "Source"),
                h("p", { class: "source-text" }, row.input),
              ),
              h(
                "div",
                {},
                h("div", { class: "field-label", style: { marginBottom: "4px" } }, "Reference summary"),
                h("p", { style: { fontSize: "13px", color: "var(--text-soft)" } }, row.target),
              ),
              h(
                "div",
                { class: "row" },
                h(
                  "button",
                  {
                    class: "btn btn-sm btn-ghost",
                    type: "button",
                    onclick: () => {
                      navigator.clipboard?.writeText(row.input);
                      toast("Source copied", { kind: "good", timeout: 1800 });
                    },
                  },
                  icon("copy", { size: 13 }),
                  "Copy source",
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  function selectDataset(dataset) {
    state.selected = dataset;
    datasetSelect.value = dataset.id;
    clear(languageSelect);
    const languages = dataset.languages?.length ? dataset.languages : ["hi"];
    const preferred = languages.includes("hi") ? "hi" : languages[0];
    for (const code of languages) {
      languageSelect.appendChild(
        h("option", { value: code, selected: code === preferred }, code.toUpperCase()),
      );
    }
    languageSelect.value = preferred;
    const splits = dataset.splits?.length ? dataset.splits : ["test"];
    clear(splitSelect);
    for (const split of splits) {
      splitSelect.appendChild(h("option", { value: split }, split));
    }
    splitSelect.value = splits.includes("test") ? "test" : splits[0];
    loadPreview();
  }

  function renderCards() {
    clear(cardsArea);
    for (const dataset of state.datasets) {
      cardsArea.appendChild(
        h(
          "div",
          {
            class: `card card-pad stack ${state.selected?.id === dataset.id ? "" : ""}`,
            style: {
              gap: "12px",
              borderColor:
                state.selected?.id === dataset.id ? "rgba(129, 140, 248, 0.5)" : undefined,
              cursor: "pointer",
            },
            onclick: () => {
              selectDataset(dataset);
              renderCards();
            },
          },
          h(
            "div",
            { class: "row-between" },
            h("strong", { style: { fontSize: "14px" } }, dataset.name || dataset.id),
            h(
              "span",
              { class: `pill ${dataset.local ? "pill-good" : "pill-warn"}` },
              dataset.local ? "Bundled" : "On demand",
            ),
          ),
          h("span", { class: "chip code" }, dataset.id),
          h("p", { class: "hint", style: { minHeight: "48px" } }, dataset.description),
          h(
            "div",
            { class: "chip-row" },
            ...(dataset.languages || []).slice(0, 8).map((code) => h("span", { class: "chip" }, code)),
            (dataset.languages || []).length > 8
              ? h("span", { class: "chip" }, `+${dataset.languages.length - 8}`)
              : null,
          ),
          h(
            "div",
            { class: "row" },
            h("span", { class: "hint" }, `${dataset.task} · ${dataset.splits?.join(" / ")}`),
            h("span", { class: "spacer" }),
            h("span", { class: "hint" }, "Open →"),
          ),
        ),
      );
    }
  }

  view.appendChild(
    h(
      "div",
      { class: "stack" },
      h(
        "div",
        { class: "hero" },
        h("div", { class: "eyebrow" }, "Data"),
        h("h2", {}, "Corpora behind the ", h("em", {}, "summaries")),
        h(
          "p",
          {},
          "The studio ships small synthetic samples per language so every endpoint works offline, and it can read the real MultiIndicSentenceSummarizationSS corpus and CNN/DailyMail when you download them.",
        ),
      ),
      cardsArea,
      h(
        "div",
        { class: "card" },
        h(
          "div",
          { class: "card-head" },
          h(
            "div",
            {},
            h("h3", {}, "Preview rows"),
            h("p", {}, "Inspect the source → reference pairing used for training and evaluation."),
          ),
        ),
        h(
          "div",
          { class: "card-body stack" },
          h(
            "div",
            { class: "field-row" },
            field("Dataset", datasetSelect),
            field("Language", languageSelect),
            field("Split", splitSelect),
            field("Rows", limitInput),
          ),
          previewArea,
        ),
      ),
    ),
  );

  try {
    state.datasets = await api.datasets();
    clear(datasetSelect);
    for (const dataset of state.datasets) {
      datasetSelect.appendChild(h("option", { value: dataset.id }, dataset.id));
    }
    renderCards();
    const initial =
      state.datasets.find((item) => item.id === "indic_sample") || state.datasets[0] || null;
    if (initial) {
      state.selected = initial;
      datasetSelect.value = initial.id;
      selectDataset(initial);
      renderCards();
    }
  } catch (error) {
    cardsArea.appendChild(alertBox("bad", "Could not load datasets", error.message));
  }

  return {};
}
