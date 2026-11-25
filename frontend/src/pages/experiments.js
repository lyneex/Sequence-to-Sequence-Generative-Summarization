/** Vocabulary-sharing experiments (Objective 2). */

import { api } from "../api.js";
import {
  alertBox,
  clear,
  emptyState,
  field,
  h,
  icon,
  metricCard,
  num,
  pctRaw,
  select,
  statusPill,
  timeAgo,
  toast,
} from "../utils.js";

const LANGUAGES = [
  ["hi", "Hindi"],
  ["bn", "Bengali"],
  ["ta", "Tamil"],
  ["te", "Telugu"],
  ["mr", "Marathi"],
  ["gu", "Gujarati"],
  ["kn", "Kannada"],
  ["ml", "Malayalam"],
  ["pa", "Punjabi"],
  ["or", "Odia"],
  ["as", "Assamese"],
  ["en", "English"],
];

export default async function mount(view) {
  const state = {
    languages: ["hi", "bn", "ta", "en"],
    busy: false,
    latest: null,
  };

  const results = h("div", { class: "stack" });
  const runButton = h(
    "button",
    { class: "btn btn-primary", type: "button" },
    icon("flask", { size: 16 }),
    "Run tokenizer analysis",
  );

  const modelInput = h("input", {
    class: "input",
    value: "ai4bharat/IndicBARTSS",
    placeholder: "ai4bharat/IndicBARTSS",
  });
  const compareInput = h("input", {
    class: "input",
    value: "t5-small",
    placeholder: "t5-small",
  });

  const languageChecks = h(
    "div",
    { class: "check-grid" },
    ...LANGUAGES.map(([code, name]) => {
      const input = h("input", {
        type: "checkbox",
        checked: state.languages.includes(code),
        onchange: () => {
          if (input.checked) {
            if (!state.languages.includes(code)) state.languages.push(code);
          } else {
            state.languages = state.languages.filter((item) => item !== code);
          }
        },
      });
      return h("label", { class: "check" }, input, `${name} · ${code}`);
    }),
  );

  async function run() {
    if (state.busy) return;
    if (!state.languages.length) {
      toast("Pick at least one language", { kind: "warn" });
      return;
    }
    state.busy = true;
    runButton.disabled = true;
    clear(runButton);
    runButton.appendChild(h("span", { class: "spinner", style: { width: "15px", height: "15px" } }));
    runButton.appendChild(h("span", {}, "Analyzing…"));
    clear(results);
    results.appendChild(
      h(
        "div",
        { class: "card card-pad row" },
        h("span", { class: "spinner" }),
        "Loading tokenizers and measuring fertility…",
      ),
    );
    try {
      const report = await api.vocabAnalyze({
        model: modelInput.value.trim(),
        compare_model: compareInput.value.trim(),
        languages: state.languages,
      });
      if (report.status === "unavailable") {
        clear(results);
        results.appendChild(
          alertBox(
            "warn",
            "Tokenizer analysis unavailable",
            h(
              "div",
              {},
              h("p", {}, report.reason || "The tokenizers could not be loaded."),
              report.install ? h("p", { style: { marginTop: "8px" } }, h("code", {}, report.install)) : null,
              h("p", { style: { marginTop: "8px" } }, report.note || ""),
            ),
          ),
        );
        toast("Analysis unavailable", { body: report.reason, kind: "warn" });
        return;
      }
      await refresh();
      toast("Tokenizer analysis complete", {
        body: report.status === "partial" ? "Some tokenizers could not be loaded." : undefined,
        kind: report.status === "partial" ? "warn" : "good",
      });
    } catch (error) {
      clear(results);
      results.appendChild(alertBox("bad", "Analysis failed", error.message));
    } finally {
      state.busy = false;
      runButton.disabled = false;
      clear(runButton);
      runButton.appendChild(icon("flask", { size: 16 }));
      runButton.appendChild(h("span", {}, "Run tokenizer analysis"));
    }
  }

  runButton.addEventListener("click", run);

  async function refresh() {
    try {
      state.latest = await api.vocabLatest();
    } catch (error) {
      state.latest = null;
      clear(results);
      results.appendChild(alertBox("bad", "Could not load experiment results", error.message));
      return;
    }
    renderLatest();
  }

  function renderLatest() {
    clear(results);
    const latest = state.latest;
    if (!latest || !latest.available) {
      results.appendChild(
        h(
          "div",
          { class: "card" },
          emptyState({
            title: "No experiment recorded yet",
            body:
              latest?.hint ||
              "Run the tokenizer analysis to compare subword fertility and cross-language vocabulary overlap, or launch the tied-vs-untied fine-tuning experiment from the CLI.",
          }),
        ),
      );
      return;
    }
    if (latest.analysis) results.appendChild(analysisCard(latest.analysis));
    if (latest.training) results.appendChild(trainingCard(latest.training));
  }

  function analysisCard(analysis) {
    const models = (analysis.models || []).filter((model) => !model.error);
    const failed = (analysis.models || []).filter((model) => model.error);
    const card = h(
      "div",
      { class: "card" },
      h(
        "div",
        { class: "card-head" },
        h(
          "div",
          {},
          h("div", { class: "row" }, statusPill(analysis.status === "completed" ? "completed" : "queued")),
          h("h3", { style: { marginTop: "6px" } }, "Tokenizer-level analysis"),
          h("p", {}, `Generated ${timeAgo(analysis.generated_at)} · ${models.length} tokenizers`),
        ),
        h(
          "a",
          {
            class: "btn btn-sm btn-ghost",
            href: api.vocabMarkdownUrl(),
            target: "_blank",
            rel: "noreferrer",
          },
          icon("download", { size: 13 }),
          "Markdown",
        ),
      ),
      h(
        "div",
        { class: "card-body stack" },
        models.length
          ? h(
              "div",
              { class: "table-wrap" },
              h(
                "table",
                {},
                h(
                  "thead",
                  {},
                  h(
                    "tr",
                    {},
                    h("th", {}, "Checkpoint"),
                    h("th", {}, "Vocabulary"),
                    h("th", { class: "num" }, "Size"),
                    h("th", { class: "num" }, "Fertility"),
                    h("th", { class: "num" }, "Shared index"),
                  ),
                ),
                h(
                  "tbody",
                  {},
                  ...models.map((model) =>
                    h(
                      "tr",
                      {},
                      h("td", {}, h("span", { class: "chip code" }, model.checkpoint)),
                      h("td", {}, model.vocabulary_type),
                      h("td", { class: "num" }, num(model.vocab_size)),
                      h("td", { class: "num" }, model.mean_fertility ?? "—"),
                      h("td", { class: "num" }, model.shared_vocab_index ?? "—"),
                    ),
                  ),
                ),
              ),
            )
          : null,
        models.length
          ? h(
              "div",
              { class: "grid-2" },
              ...models.map((model) => languageTable(model)),
            )
          : null,
        models.length
          ? h(
              "details",
              { class: "panel" },
              h(
                "summary",
                {},
                h("span", { class: "chev" }, "›"),
                "Cross-language vocabulary overlap (Jaccard on token ids)",
              ),
              h(
                "div",
                { class: "details-body stack" },
                ...models.map((model) =>
                  h(
                    "div",
                    {},
                    h("div", { class: "field-label" }, model.checkpoint),
                    overlapMatrix(model, analysis.pairwise_overlap?.[model.role] || {}),
                  ),
                ),
              ),
            )
          : null,
        ...failed.map((model) =>
          alertBox("warn", `Tokenizer failed: ${model.checkpoint}`, model.error),
        ),
        ...(analysis.notes || []).map((note) => h("p", { class: "hint" }, note)),
      ),
    );
    return card;
  }

  function languageTable(model) {
    return h(
      "div",
      {},
      h(
        "div",
        { class: "field-label", style: { marginBottom: "8px" } },
        model.checkpoint,
        h("span", { class: "chip" }, model.tokenizer || "tokenizer"),
      ),
      h(
        "div",
        { class: "table-wrap" },
        h(
          "table",
          {},
          h(
            "thead",
            {},
            h(
              "tr",
              {},
              h("th", {}, "Lang"),
              h("th", { class: "num" }, "Words"),
              h("th", { class: "num" }, "Tokens"),
              h("th", { class: "num" }, "Fertility"),
              h("th", { class: "num" }, "UNK"),
            ),
          ),
          h(
            "tbody",
            {},
            ...(model.languages || []).map((row) =>
              h(
                "tr",
                {},
                h("td", {}, h("span", { class: "chip" }, row.language.toUpperCase())),
                h("td", { class: "num" }, num(row.words)),
                h("td", { class: "num" }, num(row.tokens)),
                h(
                  "td",
                  { class: "num" },
                  h("div", { class: "row", style: { justifyContent: "flex-end", gap: "7px" } }, [
                    h(
                      "div",
                      { class: "bar", style: { width: "42px" } },
                      h("span", { style: { width: `${Math.min(100, row.fertility * 35)}%` } }),
                    ),
                    row.fertility,
                  ]),
                ),
                h("td", { class: "num" }, pctRaw(row.unk_rate * 100, 1)),
              ),
            ),
          ),
        ),
      ),
    );
  }

  function overlapMatrix(model, pairwise) {
    const codes = (model.languages || []).map((row) => row.language);
    if (!codes.length) return h("p", { class: "hint" }, "No per-language data.");
    return h(
      "div",
      { class: "table-wrap", style: { marginTop: "8px" } },
      h(
        "table",
        {},
        h(
          "thead",
          {},
          h("tr", {}, h("th", {}, ""), ...codes.map((code) => h("th", { class: "num" }, code.toUpperCase()))),
        ),
        h(
          "tbody",
          {},
          ...codes.map((left) =>
            h(
              "tr",
              {},
              h("th", { class: "num" }, left.toUpperCase()),
              ...codes.map((right) => {
                const keyA = `${left}-${right}`;
                const keyB = `${right}-${left}`;
                const value = left === right ? 1 : pairwise[keyA] ?? pairwise[keyB] ?? null;
                if (value === null) return h("td", { class: "num" }, "—");
                const alpha = 0.06 + value * 0.7;
                return h(
                  "td",
                  {},
                  h(
                    "div",
                    {
                      class: "heat-cell",
                      style: { background: `rgba(99, 102, 241, ${alpha})`, color: value > 0.5 ? "#eef2ff" : "#c7d2fe" },
                      title: `${left} ↔ ${right}: ${value}`,
                    },
                    value.toFixed(3),
                  ),
                );
              }),
            ),
          ),
        ),
      ),
    );
  }

  function trainingCard(training) {
    const variants = training.variants || [];
    const comparison = training.comparison;
    const card = h(
      "div",
      { class: "card" },
      h(
        "div",
        { class: "card-head" },
        h(
          "div",
          {},
          h("div", { class: "row" }, statusPill(training.status)),
          h("h3", { style: { marginTop: "6px" } }, "Tied vs untied embeddings"),
          h(
            "p",
            {},
            `${training.base_model} · ${training.dataset}/${training.language}${
              training.run_dir ? ` · ${training.run_dir}` : ""
            }`,
          ),
        ),
      ),
      h(
        "div",
        { class: "card-body stack" },
        variants.length
          ? h(
              "div",
              { class: "grid-2" },
              ...variants.map((variant) => {
                const metrics = variant.metrics || {};
                return h(
                  "div",
                  { class: "card card-pad stack", style: { gap: "12px" } },
                  h(
                    "div",
                    { class: "row-between" },
                    h("strong", { style: { fontSize: "13.5px" } }, variant.name === "tied" ? "Tied embeddings" : "Untied embeddings"),
                    statusPill(variant.status),
                  ),
                  h(
                    "div",
                    { class: "metric-grid" },
                    metricCard({ label: "ROUGE-1", value: metrics.rouge1 ?? "—" }),
                    metricCard({ label: "ROUGE-2", value: metrics.rouge2 ?? "—" }),
                    metricCard({ label: "ROUGE-L", value: metrics.rougeL ?? "—" }),
                    metricCard({ label: "BERTScore", value: metrics.bertscore_f1 ?? "—" }),
                  ),
                  h(
                    "div",
                    { class: "chip-row" },
                    h("span", { class: "chip" }, `examples ${metrics.examples ?? "—"}`),
                    h("span", { class: "chip" }, `runtime ${variant.runtime_seconds ?? "—"}s`),
                    h("span", { class: "chip" }, variant.tie_word_embeddings ? "shared weights" : "separate weights"),
                  ),
                  variant.log_tail?.length
                    ? h(
                        "details",
                        { class: "panel" },
                        h("summary", {}, h("span", { class: "chev" }, "›"), "Log tail"),
                        h(
                          "div",
                          { class: "details-body" },
                          h("pre", { class: "log-view" }, variant.log_tail.join("\n")),
                        ),
                      )
                    : null,
                );
              }),
            )
          : h(
              "div",
              { class: "stack" },
              h(
                "p",
                { class: "hint" },
                training.status === "skipped"
                  ? training.reason || "The training stage was skipped."
                  : "No fine-tuning variants have been recorded yet.",
              ),
              training.install
                ? h("p", {}, h("code", { class: "chip code" }, training.install))
                : null,
              h(
                "pre",
                { class: "log-view" },
                "python -m backend.app.ml.vocab_experiment \\\n  --config configs/indicbart_ss.yaml \\\n  --variants tied,untied --limit-train 2000 --limit-eval 100",
              ),
            ),
        comparison
          ? alertBox(
              comparison.rougeL_delta_tied_minus_untied >= 0 ? "good" : "warn",
              "Tied minus untied",
              `ROUGE-L Δ ${comparison.rougeL_delta_tied_minus_untied > 0 ? "+" : ""}${
                comparison.rougeL_delta_tied_minus_untied
              } points${
                comparison.bertscore_delta_tied_minus_untied !== null
                  ? ` · BERTScore Δ ${comparison.bertscore_delta_tied_minus_untied > 0 ? "+" : ""}${
                      comparison.bertscore_delta_tied_minus_untied
                    }`
                  : ""
              }`,
            )
          : null,
        ...(training.notes || []).map((note) => h("p", { class: "hint" }, note)),
      ),
    );
    return card;
  }

  /* ----------------------------------------------------------------- layout */
  view.appendChild(
    h(
      "div",
      { class: "stack" },
      h(
        "div",
        { class: "hero" },
        h("div", { class: "eyebrow" }, "Objective 2"),
        h(
          "h2",
          {},
          "Does a ",
          h("em", {}, "shared vocabulary"),
          " help or hurt generation?",
        ),
        h(
          "p",
          {},
          "IndicBART uses one SentencePiece vocabulary for eleven Indic languages, while English-centric T5 tokenises the same scripts into many more pieces. This page measures subword fertility, unknown-token rate and cross-language overlap, then compares tied and untied input/output embeddings fine-tuned under identical data and hyper-parameters.",
        ),
      ),
      h(
        "div",
        { class: "card" },
        h(
          "div",
          { class: "card-head" },
          h(
            "div",
            {},
            h("h3", {}, "Measurement configuration"),
            h("p", {}, "Tokenizer statistics need transformers; the fine-tuning comparison needs the full ML stack."),
          ),
        ),
        h(
          "div",
          { class: "card-body stack" },
          h(
            "div",
            { class: "field-row" },
            field("Primary tokenizer", modelInput, "Shared multilingual vocabulary"),
            field("Comparison tokenizer", compareInput, "English-centric vocabulary"),
          ),
          h(
            "div",
            {},
            h("div", { class: "field-label", style: { marginBottom: "8px" } }, "Probe languages"),
            languageChecks,
          ),
          h(
            "div",
            { class: "row" },
            runButton,
            h(
              "a",
              {
                class: "btn",
                href: api.vocabMarkdownUrl(),
                target: "_blank",
                rel: "noreferrer",
              },
              icon("external", { size: 15 }),
              "Latest markdown",
            ),
          ),
        ),
      ),
      results,
    ),
  );

  await refresh();
  return {};
}
