/** Evaluation: dataset runs, paired scoring and saved reports. */

import { api } from "../api.js";
import {
  alertBox,
  clear,
  emptyState,
  field,
  h,
  icon,
  metricCard,
  ms,
  num,
  pct,
  select,
  statusPill,
  timeAgo,
  toast,
  toggle,
} from "../utils.js";

const LANGUAGE_OPTIONS = [
  { value: "hi", label: "Hindi (hi)" },
  { value: "bn", label: "Bengali (bn)" },
  { value: "ta", label: "Tamil (ta)" },
  { value: "te", label: "Telugu (te)" },
  { value: "mr", label: "Marathi (mr)" },
  { value: "gu", label: "Gujarati (gu)" },
  { value: "kn", label: "Kannada (kn)" },
  { value: "ml", label: "Malayalam (ml)" },
  { value: "pa", label: "Punjabi (pa)" },
  { value: "or", label: "Odia (or)" },
  { value: "as", label: "Assamese (as)" },
  { value: "en", label: "English (en)" },
];

const EXAMPLE_PAIR = {
  source:
    "ISRO said on Friday that all Chandrayaan-3 systems were operating normally and that the mission was ready for a landing next week near the Moon's south pole.",
  reference: "ISRO says Chandrayaan-3 is ready to land next week.",
  hypothesis: "ISRO says all Chandrayaan-3 systems are normal and the landing is scheduled for next week.",
};

export default async function mount(view) {
  const state = {
    tab: "dataset",
    datasets: [],
    datasetsError: null,
    report: null,
    reports: [],
    pairs: [{ ...EXAMPLE_PAIR }],
    busy: false,
  };

  const reportArea = h("div", { class: "stack" });
  const reportsArea = h("div", { class: "stack" });

  /* ------------------------------------------------------------- dataset tab */
  const datasetSelect = select(
    [{ value: "indic_sample", label: "indic_sample (bundled)" }],
    "indic_sample",
    (value) => syncDataset(value),
  );
  const languageSelect = select(LANGUAGE_OPTIONS, "hi", () => {});
  const splitSelect = select(
    [
      { value: "test", label: "test" },
      { value: "validation", label: "validation" },
      { value: "train", label: "train" },
    ],
    "test",
    () => {},
    { id: "split" },
  );
  const limitInput = h("input", { class: "input", type: "number", min: 1, max: 500, value: 10 });
  const modelSelect = select(
    [
      { value: "auto", label: "Auto" },
      { value: "indicbart", label: "IndicBART" },
      { value: "t5", label: "T5" },
      { value: "extractive", label: "Extractive" },
      { value: "mock", label: "Demo" },
    ],
    "auto",
    () => {},
  );
  let datasetBertscore = true;
  let datasetFaithfulness = true;

  const runDatasetButton = h(
    "button",
    { class: "btn btn-primary", type: "button" },
    icon("play", { size: 16 }),
    "Run evaluation",
  );

  function syncDataset(datasetId) {
    const dataset = state.datasets.find((item) => item.id === datasetId);
    if (!dataset || !dataset.languages?.length) return;
    const preferred = dataset.languages.includes(languageSelect.value)
      ? languageSelect.value
      : dataset.languages.includes("hi")
        ? "hi"
        : dataset.languages[0];
    clear(languageSelect);
    for (const code of dataset.languages) {
      languageSelect.appendChild(
        h("option", { value: code, selected: code === preferred }, `${code.toUpperCase()} · ${code}`),
      );
    }
    languageSelect.value = preferred;
    const splits = dataset.splits?.length ? dataset.splits : ["test", "validation", "train"];
    clear(splitSelect);
    for (const split of splits) {
      splitSelect.appendChild(h("option", { value: split }, split));
    }
    splitSelect.value = splits.includes("test") ? "test" : splits[0];
  }

  function datasetForm() {
    return h(
      "div",
      { class: "card stack" },
      h(
        "div",
        { class: "card-head" },
        h(
          "div",
          {},
          h("h3", {}, "Evaluate a dataset split"),
          h("p", {}, "Generate summaries for each row and score them against the gold targets."),
        ),
        h("span", { class: "pill pill-accent" }, "ROUGE + BERTScore"),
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
        ),
        h(
          "div",
          { class: "field-row" },
          field("Examples", limitInput),
          field("Model", modelSelect),
          field(
            "Scoring",
            h(
              "div",
              { class: "row", style: { paddingTop: "5px" } },
              toggle("BERTScore", datasetBertscore, (value) => (datasetBertscore = value)),
              toggle("Faithfulness", datasetFaithfulness, (value) => (datasetFaithfulness = value)),
            ),
          ),
        ),
        alertBox(
          "info",
          "Live dataset access",
          "indicsample works offline. indicnlg downloads ai4bharat/IndicSentenceSummarization on demand; cnn_dailymail needs the CSVs under data/raw.",
        ),
        h(
          "div",
          { class: "row" },
          runDatasetButton,
          h("span", { class: "spacer" }),
          h("span", { class: "hint" }, "Reports are persisted under artifacts/evaluations."),
        ),
      ),
    );
  }

  runDatasetButton.addEventListener("click", async () => {
    if (state.busy) return;
    state.busy = true;
    runDatasetButton.disabled = true;
    clear(reportArea);
    reportArea.appendChild(
      h("div", { class: "card card-pad row" }, h("span", { class: "spinner" }), "Generating and scoring…"),
    );
    try {
      const report = await api.evaluateDataset({
        dataset: datasetSelect.value,
        language: languageSelect.value,
        split: splitSelect.value,
        limit: Math.max(1, Math.min(500, Number(limitInput.value) || 10)),
        model: modelSelect.value,
        bertscore: datasetBertscore,
        faithfulness: datasetFaithfulness,
      });
      state.report = report;
      renderReport(report, reportArea);
      await refreshReports();
      toast("Evaluation complete", {
        body: `${report.aggregate.count} examples · ROUGE-L ${pct(report.aggregate.rougeL)}`,
        kind: "good",
      });
    } catch (error) {
      clear(reportArea);
      reportArea.appendChild(alertBox("bad", "Evaluation failed", error.message));
    } finally {
      state.busy = false;
      runDatasetButton.disabled = false;
    }
  });

  /* --------------------------------------------------------------- pair tab */
  const pairsArea = h("div", { class: "stack" });
  let pairLanguage = "auto";
  let pairBertscore = true;
  let pairFaithfulness = true;
  const pairLanguageSelect = select(
    [{ value: "auto", label: "Auto-detect" }, ...LANGUAGE_OPTIONS],
    "auto",
    (value) => (pairLanguage = value),
  );

  function renderPairs() {
    clear(pairsArea);
    state.pairs.forEach((pair, index) => {
      const row = h(
        "div",
        { class: "card stack" },
        h(
          "div",
          { class: "card-head" },
          h("h3", {}, `Pair ${index + 1}`),
          state.pairs.length > 1
            ? h(
                "button",
                {
                  class: "btn btn-sm btn-ghost",
                  type: "button",
                  onclick: () => {
                    state.pairs.splice(index, 1);
                    renderPairs();
                  },
                },
                icon("trash", { size: 13 }),
                "Remove",
              )
            : null,
        ),
        h(
          "div",
          { class: "card-body stack", style: { gap: "12px" } },
          field(
            "Source",
            h("textarea", {
              class: "textarea",
              rows: 2,
              style: { minHeight: "70px" },
              value: pair.source,
              oninput: (event) => (pair.source = event.target.value),
            }),
          ),
          field(
            "Reference",
            h("textarea", {
              class: "textarea",
              rows: 2,
              style: { minHeight: "64px" },
              value: pair.reference,
              oninput: (event) => (pair.reference = event.target.value),
            }),
          ),
          field(
            "Hypothesis",
            h("textarea", {
              class: "textarea",
              rows: 2,
              style: { minHeight: "64px" },
              value: pair.hypothesis,
              oninput: (event) => (pair.hypothesis = event.target.value),
            }),
            "Leave blank to generate it from the source.",
          ),
        ),
      );
      pairsArea.appendChild(row);
    });
  }

  const runPairsButton = h(
    "button",
    { class: "btn btn-primary", type: "button" },
    icon("play", { size: 16 }),
    "Score pairs",
  );

  runPairsButton.addEventListener("click", async () => {
    if (state.busy) return;
    const pairs = state.pairs
      .filter((pair) => pair.reference && pair.reference.trim())
      .map((pair) => ({
        source: pair.source?.trim() || null,
        reference: pair.reference.trim(),
        hypothesis: pair.hypothesis?.trim() || null,
      }));
    if (!pairs.length) {
      toast("No pairs", { body: "Every row needs a reference summary.", kind: "warn" });
      return;
    }
    state.busy = true;
    runPairsButton.disabled = true;
    clear(reportArea);
    reportArea.appendChild(
      h("div", { class: "card card-pad row" }, h("span", { class: "spinner" }), "Scoring…"),
    );
    try {
      const report = await api.evaluate({
        pairs,
        language: pairLanguage,
        bertscore: pairBertscore,
        faithfulness: pairFaithfulness,
      });
      state.report = report;
      renderReport(report, reportArea);
      await refreshReports();
      toast("Pairs scored", { kind: "good" });
    } catch (error) {
      clear(reportArea);
      reportArea.appendChild(alertBox("bad", "Scoring failed", error.message));
    } finally {
      state.busy = false;
      runPairsButton.disabled = false;
    }
  });

  function pairForm() {
    renderPairs();
    return h(
      "div",
      { class: "card stack" },
      h(
        "div",
        { class: "card-head" },
        h(
          "div",
          {},
          h("h3", {}, "Score reference / hypothesis pairs"),
          h("p", {}, "Unlike dataset runs, BERTScore and ROUGE are computed on existing summaries."),
        ),
      ),
      h(
        "div",
        { class: "card-body stack" },
        h(
          "div",
          { class: "field-row" },
          field("Language", pairLanguageSelect),
          field(
            "Scoring",
            h(
              "div",
              { class: "row", style: { paddingTop: "8px" } },
              toggle("BERTScore", pairBertscore, (value) => (pairBertscore = value)),
              toggle("Faithfulness", pairFaithfulness, (value) => (pairFaithfulness = value)),
            ),
          ),
        ),
        pairsArea,
        h(
          "div",
          { class: "row" },
          h(
            "button",
            {
              class: "btn",
              type: "button",
              onclick: () => {
                state.pairs.push({ source: "", reference: "", hypothesis: "" });
                renderPairs();
              },
            },
            icon("plus", { size: 15 }),
            "Add pair",
          ),
          runPairsButton,
        ),
      ),
    );
  }

  /* ----------------------------------------------------------- report render */
  function renderReport(report, target) {
    clear(target);
    const aggregate = report.aggregate;
    const head = h(
      "div",
      { class: "card" },
      h(
        "div",
        { class: "card-head" },
        h(
          "div",
          {},
          h("div", { class: "row" }, statusPill("completed"), h("span", { class: "pill pill-soft" }, report.id)),
          h("h3", { style: { marginTop: "6px" } }, "Evaluation report"),
          h(
            "p",
            {},
            `${report.dataset ? `${report.dataset} · ` : ""}${(report.language || "auto").toUpperCase()} · ${
              aggregate.count
            } examples${report.split ? ` · ${report.split}` : ""}`,
          ),
        ),
        h(
          "div",
          { class: "row" },
          h("span", { class: "hint" }, timeAgo(report.created_at)),
          h(
            "a",
            {
              class: "btn btn-sm btn-ghost",
              href: api.evaluationMarkdownUrl(report.id),
              target: "_blank",
              rel: "noreferrer",
            },
            icon("download", { size: 13 }),
            "Markdown",
          ),
        ),
      ),
      h(
        "div",
        { class: "card-body stack" },
        h(
          "div",
          { class: "metric-grid" },
          metricCard({ label: "ROUGE-1", value: pct(aggregate.rouge1), meta: `n=${aggregate.count}` }),
          metricCard({ label: "ROUGE-2", value: pct(aggregate.rouge2), meta: "bigram overlap" }),
          metricCard({ label: "ROUGE-L", value: pct(aggregate.rougeL), meta: "LCS overlap" }),
          aggregate.bertscore_f1 !== null
            ? metricCard({
                label: "BERTScore F1",
                value: pct(aggregate.bertscore_f1),
                meta: aggregate.bertscore_backend || "",
                tone: "good",
              })
            : metricCard({ label: "BERTScore", value: "—", meta: "disabled" }),
          aggregate.faithfulness_score !== null
            ? metricCard({
                label: "Faithfulness",
                value: pct(aggregate.faithfulness_score),
                meta: "factual audit",
              })
            : metricCard({ label: "Faithfulness", value: "—", meta: "disabled" }),
          aggregate.avg_latency_ms !== null
            ? metricCard({ label: "Latency", value: ms(aggregate.avg_latency_ms), meta: "avg / example" })
            : null,
        ),
        report.examples.length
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
                    h("th", {}, "#"),
                    h("th", {}, "Reference"),
                    h("th", {}, "Hypothesis"),
                    h("th", { class: "num" }, "R-1"),
                    h("th", { class: "num" }, "R-2"),
                    h("th", { class: "num" }, "R-L"),
                    h("th", { class: "num" }, "BERT"),
                    h("th", { class: "num" }, "Faith"),
                  ),
                ),
                h(
                  "tbody",
                  {},
                  ...report.examples.map((example, index) =>
                    h(
                      "tr",
                      {},
                      h("td", { class: "num" }, index + 1),
                      h(
                        "td",
                        {},
                        h(
                          "div",
                          { class: "cell-clip", title: referenceText(example.reference) },
                          referenceText(example.reference),
                        ),
                      ),
                      h("td", {}, h("div", { class: "cell-clip", title: example.hypothesis }, example.hypothesis)),
                      h("td", { class: "num" }, pct(example.metrics.rouge1.fmeasure, 1)),
                      h("td", { class: "num" }, pct(example.metrics.rouge2.fmeasure, 1)),
                      h("td", { class: "num" }, pct(example.metrics.rougeL.fmeasure, 1)),
                      h(
                        "td",
                        { class: "num" },
                        example.metrics.bertscore?.f1 !== null && example.metrics.bertscore?.f1 !== undefined
                          ? pct(example.metrics.bertscore.f1, 1)
                          : "—",
                      ),
                      h(
                        "td",
                        { class: "num" },
                        example.faithfulness ? pct(example.faithfulness.score, 0) : "—",
                      ),
                    ),
                  ),
                ),
              ),
            )
          : null,
      ),
    );
    target.appendChild(head);
  }

  function referenceText(reference) {
    return Array.isArray(reference) ? reference.join(" | ") : reference;
  }

  /* ---------------------------------------------------------------- reports */
  async function refreshReports() {
    try {
      state.reports = await api.evaluations();
    } catch {
      state.reports = [];
    }
    clear(reportsArea);
    if (!state.reports.length) {
      reportsArea.appendChild(
        h("p", { class: "hint" }, "No reports yet. Run an evaluation to create one."),
      );
      return;
    }
    state.reports.slice(0, 8).forEach((report) => {
      const count = report.count ?? report.aggregate?.count ?? "?";
      const rouge1 = report.rouge1 ?? report.aggregate?.rouge1;
      reportsArea.appendChild(
        h(
          "div",
          { class: "list-item" },
          h(
            "div",
            { class: "grow" },
            h("strong", {}, `${report.dataset || "pairs"} · ${(report.language || "auto").toUpperCase()}`),
            h(
              "small",
              {},
              `${count} examples · R-1 ${pct(rouge1)} · ${timeAgo(
                report.created_at,
              )}`,
            ),
          ),
          h(
            "button",
            {
              class: "btn btn-sm btn-ghost",
              type: "button",
              onclick: async () => {
                try {
                  const full = await api.evaluation(report.id);
                  renderReport(full, reportArea);
                  reportArea.scrollIntoView({ behavior: "smooth", block: "start" });
                } catch (error) {
                  toast("Could not load report", { body: error.message, kind: "bad" });
                }
              },
            },
            "Open",
          ),
        ),
      );
    });
  }

  /* ------------------------------------------------------------------ tabs */
  const tabs = h("div", { class: "tabs" }, [
    ["dataset", "Dataset split"],
    ["pairs", "Paired scoring"],
  ].map(([id, label]) =>
    h(
      "button",
      {
        class: `tab ${state.tab === id ? "active" : ""}`,
        type: "button",
        onclick: () => {
          state.tab = id;
          [...tabs.children].forEach((tab) => tab.classList.remove("active"));
          tabs.children[id === "dataset" ? 0 : 1].classList.add("active");
          clear(workspace);
          workspace.appendChild(id === "dataset" ? datasetForm() : pairForm());
        },
      },
      label,
    ),
  ));

  const workspace = h("div", {}, datasetForm());

  view.appendChild(
    h(
      "div",
      { class: "stack" },
      h(
        "div",
        { class: "row-between" },
        h(
          "div",
          {},
          h("div", { class: "eyebrow" }, "Empirical validation"),
          h("h2", { style: { fontSize: "22px", letterSpacing: "-0.02em" } }, "Measure what the model actually wrote"),
        ),
        tabs,
      ),
      workspace,
      reportArea,
      h(
        "div",
        { class: "split" },
        h(
          "div",
          { class: "card" },
          h(
            "div",
            { class: "card-head" },
            h(
              "div",
              {},
              h("h3", {}, "Recent reports"),
              h("p", {}, "Persisted under artifacts/evaluations."),
            ),
            h(
              "button",
              { class: "btn btn-sm btn-ghost", type: "button", onclick: refreshReports },
              icon("refresh", { size: 13 }),
              "Refresh",
            ),
          ),
          h("div", { class: "card-body stack", id: "reports" }, reportsArea),
        ),
        h(
          "div",
          { class: "card" },
          h(
            "div",
            { class: "card-head" },
            h("div", {}, h("h3", {}, "How scoring works"), h("p", {}, "Metric definitions")),
          ),
          h(
            "div",
            { class: "card-body stack", style: { gap: "12px" } },
            metricNote("ROUGE-1 / 2", "Unigram and bigram overlap F-measure with a Unicode-aware tokenizer, so Devanagari, Bengali and Tamil are scored as words rather than stripped to ASCII."),
            metricNote("ROUGE-L", "Longest common subsequence between hypothesis and reference; captures sentence-level structure without requiring contiguous n-grams."),
            metricNote("BERTScore", "Contextual embedding cosine similarity. When the optional model is absent the API returns an explicitly labelled surface proxy instead of a fake neural score."),
            metricNote("Faithfulness", "Numbers, entities, content-word coverage and negation are audited against the source; an optional NLI entailment model can be enabled."),
          ),
        ),
      ),
    ),
  );

  function metricNote(title, body) {
    return h(
      "div",
      {},
      h("div", { class: "field-label", style: { marginBottom: "4px" } }, title),
      h("p", { class: "hint" }, body),
    );
  }

  try {
    const datasets = await api.datasets();
    state.datasets = datasets;
    clear(datasetSelect);
    for (const dataset of datasets) {
      datasetSelect.appendChild(
        h(
          "option",
          { value: dataset.id, selected: dataset.id === "indic_sample" },
          `${dataset.id}${dataset.local ? "" : " (remote)"}`,
        ),
      );
    }
    datasetSelect.value = datasets.some((item) => item.id === "indic_sample")
      ? "indic_sample"
      : datasets[0]?.id || "indic_sample";
    syncDataset(datasetSelect.value);
  } catch (error) {
    state.datasetsError = error;
    datasetSelect.appendChild(h("option", { value: "indic_sample" }, "indic_sample"));
  }

  await refreshReports();

  return {};
}
