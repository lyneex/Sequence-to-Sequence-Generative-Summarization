/** Playground: generate, compare and audit summaries. */

import { api } from "../api.js";
import {
  alertBox,
  clear,
  copyText,
  emptyState,
  field,
  h,
  icon,
  loadingRow,
  metricCard,
  ms,
  num,
  pct,
  scoreRow,
  select,
  slider,
  statusPill,
  toast,
  toggle,
  truncate,
} from "../utils.js";

const FALLBACK_SAMPLES = {
  hi: {
    text:
      "भारतीय अंतरिक्ष अनुसंधान संगठन (इसरो) ने शुक्रवार को कहा कि चंद्रयान-3 मिशन की सभी प्रणालियाँ सामान्य रूप से काम कर रही हैं और अगले सप्ताह नियोजित लैंडिंग के लिए सभी तैयारियाँ पूरी कर ली गई हैं। इसरो के अनुसार लैंडर विक्रम की स्थिति स्थिर है और उसे चंद्रमा के दक्षिणी ध्रुव के पास उतरने के लिए निर्धारित किया गया है। मिशन के तहत रोवर प्रज्ञान चंद्र मिट्टी का अध्ययन करेगा।",
    reference: "इसरो ने कहा कि चंद्रयान-3 की सभी प्रणालियाँ सामान्य हैं और लैंडिंग की तैयारी पूरी हो गई है।",
  },
  bn: {
    text:
      "ভারতীয় মহাকাশ গবেষণা সংস্থা (ইসরো) শুক্রবার জানিয়েছে যে চন্দ্রযান-৩ মিশনের সমস্ত সিস্টেম স্বাভাবিকভাবে কাজ করছে এবং আগামী সপ্তাহে পরিকল্পিত অবতরণের জন্য সমস্ত প্রস্তুতি সম্পন্ন হয়েছে। ল্যান্ডার বিক্রমের অবস্থা স্থিতিশীল এবং চাঁদের দক্ষিণ মেরুর কাছে অবতরণের জন্য এটি নির্ধারিত হয়েছে।",
    reference: "ইসরো জানিয়েছে চন্দ্রযান-৩ মিশনের সমস্ত সিস্টেম স্বাভাবিক এবং অবতরণের প্রস্তুতি সম্পূর্ণ।",
  },
  ta: {
    text:
      "இந்திய விண்வெளி ஆய்வு நிறுவனம் (இஸ்ரோ) வெள்ளிக்கிழமை தெரிவித்ததாவது, சந்திரயான்-3 திட்டத்தின் அனைத்து அமைப்புகளும் இயல்பாக செயல்படுகின்றன, அடுத்த வாரம் திட்டமிடப்பட்ட தரையிறக்கத்திற்கான அனைத்து ஏற்பாடுகளும் முடிக்கப்பட்டுள்ளன. விக்ரம் தரையிறங்கி நிலையான நிலையில் உள்ளது.",
    reference: "சந்திரயான்-3 திட்டத்தின் அனைத்து அமைப்புகளும் இயல்பாக உள்ளன மற்றும் தரையிறக்கத்திற்கான ஏற்பாடுகள் முடிந்துள்ளன.",
  },
  en: {
    text:
      "The Indian Space Research Organisation said on Friday that all systems on the Chandrayaan-3 mission were operating normally and that final preparations for a landing scheduled for next week had been completed. According to ISRO, the Vikram lander is stable and is targeting a touchdown near the Moon's south pole. The Pragyan rover will study lunar soil during the mission, which aims to improve understanding of water ice in the region.",
    reference:
      "ISRO said the Chandrayaan-3 mission is on schedule for a lunar landing next week and all systems are normal.",
  },
};

const DEFAULT_DECODING = {
  num_beams: 4,
  length_penalty: 1.0,
  no_repeat_ngram_size: 3,
  min_length: 8,
  max_length: 128,
};

export default function mount(view) {
  const state = {
    language: "hi",
    model: "auto",
    reference: "",
    returnAttention: true,
    returnFaithfulness: true,
    decoding: { ...DEFAULT_DECODING },
    busy: false,
    result: null,
    comparison: null,
    controller: null,
  };

  const output = h("div", { class: "stack" });
  const analysis = h("div", { class: "stack" });
  const runButton = h(
    "button",
    { class: "btn btn-primary", type: "submit" },
    icon("spark", { size: 16 }),
    "Summarize",
  );
  const compareButton = h(
    "button",
    { class: "btn", type: "button" },
    icon("layers", { size: 16 }),
    "Compare extractive",
  );
  const counter = h("span", { class: "hint" }, "0 characters");

  const textarea = h("textarea", {
    class: "textarea",
    name: "text",
    placeholder:
      "Paste a Hindi, Bengali, Tamil, … or English document. The demo backend compresses it; with the ML extra installed, IndicBART generates a novel abstract.",
    rows: 8,
    oninput: () => {
      counter.textContent = `${num(textarea.value.length)} characters · ~${num(
        textarea.value.trim().split(/\s+/).filter(Boolean).length,
      )} words`;
    },
  });

  const referenceInput = h("input", {
    class: "input",
    placeholder: "Optional gold summary — enables ROUGE / BERTScore",
    oninput: () => (state.reference = referenceInput.value),
  });

  const languageSelect = select(
    [
      { value: "hi", label: "Hindi · हिन्दी" },
      { value: "bn", label: "Bengali · বাংলা" },
      { value: "ta", label: "Tamil · தமிழ்" },
      { value: "te", label: "Telugu · తెలుగు" },
      { value: "mr", label: "Marathi · मराठी" },
      { value: "gu", label: "Gujarati · ગુજરાતી" },
      { value: "kn", label: "Kannada · ಕನ್ನಡ" },
      { value: "ml", label: "Malayalam · മലയാളം" },
      { value: "pa", label: "Punjabi · ਪੰਜਾਬੀ" },
      { value: "or", label: "Odia · ଓଡ଼ିଆ" },
      { value: "as", label: "Assamese · অসমীয়া" },
      { value: "en", label: "English" },
      { value: "auto", label: "Auto-detect" },
    ],
    state.language,
    (value) => {
      state.language = value;
    },
  );

  const modelSelect = select(
    [
      { value: "auto", label: "Auto (IndicBART / T5)" },
      { value: "indicbart", label: "IndicBART (Indic)" },
      { value: "t5", label: "T5 (English)" },
      { value: "extractive", label: "Extractive baseline" },
      { value: "mock", label: "Demo backend" },
    ],
    state.model,
    (value) => {
      state.model = value;
    },
  );

  async function loadSample(language = state.language === "auto" ? "hi" : state.language) {
    const sample = FALLBACK_SAMPLES[language] || FALLBACK_SAMPLES.hi;
    try {
      const dataset = language === "en" ? "english_sample" : "indic_sample";
      const preview = await api.preview(dataset, { language, split: "train", limit: 1 });
      const row = preview.rows?.[0];
      textarea.value = row?.input || sample.text;
      referenceInput.value = row?.target || sample.reference;
    } catch {
      textarea.value = sample.text;
      referenceInput.value = sample.reference;
    }
    state.reference = referenceInput.value;
    textarea.dispatchEvent(new Event("input"));
    toast("Sample loaded", {
      body: `${language.toUpperCase()} example with reference summary.`,
      kind: "good",
      timeout: 2400,
    });
  }

  function setBusy(busy, label) {
    state.busy = busy;
    runButton.disabled = busy;
    compareButton.disabled = busy;
    clear(runButton);
    runButton.appendChild(
      busy
        ? h("span", { class: "spinner", style: { width: "15px", height: "15px" } })
        : icon("spark", { size: 16 }),
    );
    runButton.appendChild(h("span", {}, busy ? label || "Generating…" : "Summarize"));
  }

  function payload() {
    return {
      text: textarea.value.trim(),
      language: state.language,
      model: state.model,
      decoding: { ...state.decoding },
      reference: referenceInput.value.trim() || null,
      return_attention: state.returnAttention,
      return_faithfulness: state.returnFaithfulness,
    };
  }

  async function submit(event) {
    event?.preventDefault();
    if (!textarea.value.trim()) {
      toast("Nothing to summarize", { body: "Paste or load a document first.", kind: "warn" });
      textarea.focus();
      return;
    }
    setBusy(true, "Summarizing…");
    state.controller?.abort();
    state.controller = new AbortController();
    try {
      const result = await api.summarize(payload(), { signal: state.controller.signal });
      state.result = result;
      state.comparison = null;
      renderResult(result);
    } catch (error) {
      if (error.name === "AbortError") return;
      toast("Summarization failed", { body: error.message, kind: "bad" });
      clear(output);
      output.appendChild(alertBox("bad", "Could not generate a summary", error.message));
    } finally {
      setBusy(false);
    }
  }

  async function compare() {
    if (!textarea.value.trim()) {
      toast("Nothing to compare", { body: "Paste or load a document first.", kind: "warn" });
      return;
    }
    setBusy(true, "Comparing…");
    try {
      const result = await api.compare(payload());
      state.comparison = result;
      state.result = result.abstractive;
      renderComparison(result);
    } catch (error) {
      toast("Comparison failed", { body: error.message, kind: "bad" });
    } finally {
      setBusy(false);
    }
  }

  function renderComparison(result) {
    clear(output);
    const rows = [
      ["Abstractive (seq2seq / demo)", result.abstractive, "accent"],
      ["Extractive baseline", result.extractive, "cyan"],
    ];
    const grid = h("div", { class: "grid-2" });
    for (const [label, item, tone] of rows) {
      grid.appendChild(
        h(
          "div",
          { class: "card card-pad stack", style: { gap: "12px" } },
          h("div", { class: "row" }, h("span", { class: `pill pill-${tone}` }, label)),
          h("div", { class: "summary-text", style: { fontSize: "14px" } }, item.summary),
          h(
            "div",
            { class: "chip-row" },
            item.metrics
              ? h("span", { class: "chip" }, `R-1 ${pct(item.metrics.rouge1.fmeasure)}`)
              : h("span", { class: "chip" }, "no reference"),
            h("span", { class: "chip" }, `${num(item.stats.summary_tokens)} tokens`),
            h("span", { class: "chip" }, pct(item.stats.compression_ratio) + " compression"),
            h("span", { class: "chip" }, ms(item.stats.latency_ms)),
          ),
          h(
            "button",
            {
              class: "btn btn-sm btn-ghost",
              type: "button",
              onclick: () => copyText(item.summary),
            },
            icon("copy", { size: 13 }),
            "Copy",
          ),
        ),
      );
    }
    output.appendChild(
      h(
        "div",
        { class: "row-between" },
        h("div", { class: "section-title", style: { margin: 0, flex: 1 } }, "Extractive vs abstractive"),
        h(
          "button",
          {
            class: "btn btn-sm btn-ghost",
            type: "button",
            onclick: () => {
              state.comparison = null;
              renderResult(state.result);
            },
          },
          "Close comparison",
        ),
      ),
    );
    output.appendChild(grid);
  }

  function renderResult(result) {
    clear(output);
    output.appendChild(
      h(
        "div",
        { class: "card", style: { overflow: "visible" } },
        h(
          "div",
          { class: "card-head" },
          h(
            "div",
            {},
            h("div", { class: "row" }, statusPill(result.model.is_proxy ? "demo" : "completed")),
            h("h3", { style: { marginTop: "8px" } }, "Generated summary"),
            h(
              "p",
              {},
              `${result.language.toUpperCase()} · ${result.model.backend}${
                result.model.device ? ` · ${result.model.device}` : ""
              }`,
            ),
          ),
          h(
            "button",
            {
              class: "btn btn-sm btn-ghost",
              type: "button",
              onclick: () => copyText(result.summary),
            },
            icon("copy", { size: 13 }),
            "Copy",
          ),
        ),
        h(
          "div",
          { class: "card-body stack" },
          h("div", { class: "quote-block" }, h("p", { class: "summary-text" }, result.summary)),
          h(
            "div",
            { class: "metric-grid" },
            metricCard({
              label: "Compression",
              value: pct(result.stats.compression_ratio, 0),
              meta: `${num(result.stats.input_chars)} → ${num(result.stats.summary_chars)} chars`,
            }),
            metricCard({
              label: "Tokens",
              value: num(result.stats.summary_tokens),
              meta: `from ${num(result.stats.input_tokens)} input`,
            }),
            metricCard({ label: "Latency", value: ms(result.stats.latency_ms), meta: "end-to-end" }),
            metricCard({
              label: "Beams",
              value: num(result.stats.decoding.num_beams),
              meta: `lp ${result.stats.decoding.length_penalty}`,
            }),
          ),
          result.model.checkpoint
            ? h(
                "div",
                { class: "chip-row" },
                h("span", { class: "chip code" }, result.model.checkpoint),
                h("span", { class: "chip" }, `model: ${result.model.id}`),
                h("span", { class: "chip" }, `tokens: ${result.stats.input_tokens}`),
              )
            : null,
          ...result.warnings.map((warning) => alertBox("warn", "Runtime notice", warning)),
        ),
      ),
    );

    renderMetrics(result);
    renderFaithfulness(result);
    renderAttention(result);

    output.appendChild(
      h(
        "details",
        { class: "panel" },
        h(
          "summary",
          {},
          h("span", { class: "chev" }, "›"),
          "Source text",
          h("span", { class: "spacer" }),
          h("span", { class: "chip" }, `${num(textarea.value.length)} chars`),
        ),
        h("div", { class: "details-body" }, h("p", { class: "source-text" }, textarea.value)),
      ),
    );
  }

  function renderMetrics(result) {
    if (!result.metrics) {
      output.appendChild(
        alertBox(
          "info",
          "No reference summary supplied",
          "Add a gold summary to compute ROUGE and BERTScore. In automatic evaluation the reference comes from the dataset row.",
        ),
      );
      return;
    }
    const metrics = result.metrics;
    const bert = metrics.bertscore;
    const card = h(
      "div",
      { class: "card" },
      h(
        "div",
        { class: "card-head" },
        h(
          "div",
          {},
          h("h3", {}, "Automatic metrics"),
          h("p", {}, `Against ${metrics.references} reference(s) · scale ${metrics.scale}`),
        ),
        bert
          ? h(
              "span",
              { class: `pill ${bert.is_proxy ? "pill-warn" : "pill-good"}` },
              bert.is_proxy ? "Surface proxy" : "BERTScore",
            )
          : null,
      ),
      h(
        "div",
        { class: "card-body stack" },
        h(
          "div",
          { class: "metric-grid" },
          metricCard({
            label: "ROUGE-1",
            value: pct(metrics.rouge1.fmeasure),
            meta: `P ${pct(metrics.rouge1.precision, 0)} · R ${pct(metrics.rouge1.recall, 0)}`,
            tone: metrics.rouge1.fmeasure >= 0.4 ? "good" : "",
          }),
          metricCard({
            label: "ROUGE-2",
            value: pct(metrics.rouge2.fmeasure),
            meta: `P ${pct(metrics.rouge2.precision, 0)} · R ${pct(metrics.rouge2.recall, 0)}`,
          }),
          metricCard({
            label: "ROUGE-L",
            value: pct(metrics.rougeL.fmeasure),
            meta: "longest common subsequence",
          }),
          bert
            ? metricCard({
                label: "BERTScore F1",
                value: bert.f1 === null ? "—" : pct(bert.f1),
                meta: bert.is_proxy ? "proxy (no neural model)" : bert.model || "bert-score",
                tone: bert.is_proxy ? "warn" : "good",
              })
            : null,
        ),
        h(
          "div",
          { class: "range-list" },
          scoreRow("ROUGE-1", metrics.rouge1.fmeasure),
          scoreRow("ROUGE-2", metrics.rouge2.fmeasure),
          scoreRow("ROUGE-L", metrics.rougeL.fmeasure),
          bert && bert.f1 !== null ? scoreRow("BERTScore", bert.f1) : null,
        ),
        bert?.note ? h("p", { class: "hint" }, bert.note) : null,
      ),
    );
    output.appendChild(card);
  }

  function renderFaithfulness(result) {
    if (!result.faithfulness) return;
    const report = result.faithfulness;
    const tone = { faithful: "good", mostly_faithful: "cyan", risky: "warn", unsupported: "bad" }[
      report.verdict
    ];
    const components = Object.entries(report.components || {});
    output.appendChild(
      h(
        "div",
        { class: "card" },
        h(
          "div",
          { class: "card-head" },
          h(
            "div",
            {},
            h("h3", {}, "Factual consistency audit"),
            h("p", {}, "Objective 3 — is every claim supported by the source?"),
          ),
          h("span", { class: `pill pill-${tone}` }, report.verdict.replace(/_/g, " ")),
        ),
        h(
          "div",
          { class: "card-body stack" },
          h(
            "div",
            { class: "row-between" },
            h(
              "div",
              { class: "row", style: { gap: "14px" } },
              h("span", { class: "metric value", style: { fontSize: "32px" } }, pct(report.score)),
              h(
                "div",
                {},
                h("strong", { style: { fontSize: "12.5px" } }, "Faithfulness score"),
                h(
                  "small",
                  { style: { color: "var(--muted)", display: "block" } },
                  report.negation_mismatch ? "Negation mismatch detected" : "Weighted component score",
                ),
              ),
            ),
            h(
              "div",
              { class: "bar " + (report.score >= 0.7 ? "good" : report.score >= 0.45 ? "warn" : "bad"), style: { width: "160px" } },
              h("span", { style: { width: `${report.score * 100}%` } }),
            ),
          ),
          h(
            "div",
            { class: "range-list" },
            ...components.map(([name, component]) =>
              scoreRow(
                name.replace(/_/g, " "),
                component.score,
                { tone: component.score >= 0.7 ? "good" : component.score >= 0.4 ? "warn" : "bad" },
              ),
            ),
          ),
          h(
            "div",
            { class: "chip-row" },
            ...components.map(([name, component]) =>
              h("span", { class: "chip", title: component.detail }, `w=${component.weight}`),
            ),
          ),
          report.unsupported_numbers.length
            ? alertBox(
                "bad",
                "Numbers not found in the source",
                h(
                  "div",
                  { class: "chip-row", style: { marginTop: "6px" } },
                  ...report.unsupported_numbers.map((value) => h("span", { class: "chip code" }, value)),
                ),
              )
            : null,
          report.unsupported_entities.length
            ? alertBox(
                "warn",
                "Unsupported entities",
                h(
                  "div",
                  { class: "chip-row", style: { marginTop: "6px" } },
                  ...report.unsupported_entities.map((value) => h("span", { class: "chip" }, value)),
                ),
              )
            : null,
          report.sentence_support.length
            ? h(
                "details",
                { class: "panel" },
                h(
                  "summary",
                  {},
                  h("span", { class: "chev" }, "›"),
                  `Sentence-level support (${report.sentence_support.length})`,
                ),
                h(
                  "div",
                  { class: "details-body stack", style: { gap: "10px" } },
                  ...report.sentence_support.map((item) =>
                    h(
                      "div",
                      { class: "list-item" },
                      h("div", { class: "grow" }, h("strong", {}, truncate(item.sentence, 140))),
                      h(
                        "span",
                        { class: `pill ${item.score >= 0.6 ? "pill-good" : item.score >= 0.35 ? "pill-warn" : "pill-bad"}` },
                        pct(item.score, 0),
                      ),
                    ),
                  ),
                ),
              )
            : null,
          ...(report.notes || []).map((note) => h("p", { class: "hint" }, note)),
          report.nli
            ? h(
                "div",
                { class: "chip-row" },
                h("span", { class: "chip" }, `NLI: ${report.nli.label || "n/a"}`),
                h("span", { class: "chip" }, `p=${report.nli.score ?? "—"}`),
              )
            : null,
        ),
      ),
    );
  }

  function renderAttention(result) {
    const attention = result.attention;
    if (!attention) return;
    if (!attention.available) {
      output.appendChild(
        alertBox("info", "Attention map unavailable", attention.note || "No attention returned."),
      );
      return;
    }
    const tokens = attention.tokens || [];
    const max = Math.max(...tokens.map((token) => token.weight), 0.0001);
    output.appendChild(
      h(
        "div",
        { class: "card" },
        h(
          "div",
          { class: "card-head" },
          h(
            "div",
            {},
            h("h3", {}, "Cross-attention salience"),
            h("p", {}, `${attention.method} · darker = more attended`),
          ),
          attention.top_spans.length
            ? h("span", { class: "pill pill-soft" }, `${attention.top_spans.length} top spans`)
            : null,
        ),
        h(
          "div",
          { class: "card-body stack" },
          h(
            "div",
            { class: "attn-stream" },
            ...tokens.slice(0, 120).map((token) => {
              const ratio = token.weight / max;
              return h(
                "span",
                {
                  class: "attn-token",
                  style: {
                    background: `rgba(99, 102, 241, ${0.08 + ratio * 0.62})`,
                    borderColor: `rgba(129, 140, 248, ${0.15 + ratio * 0.55})`,
                  },
                  title: `weight ${token.weight}`,
                },
                token.token,
              );
            }),
          ),
          attention.top_spans.length
            ? h(
                "div",
                {},
                h("div", { class: "field-label" }, "Most attended spans"),
                h(
                  "div",
                  { class: "chip-row" },
                  ...attention.top_spans.map((span) => h("span", { class: "chip" }, span)),
                ),
              )
            : null,
          attention.note ? h("p", { class: "hint" }, attention.note) : null,
        ),
      ),
    );
  }

  /* --------------------------------------------------------------- layout */
  const decodingPanel = h(
    "details",
    { class: "panel", open: true },
    h(
      "summary",
      {},
      h("span", { class: "chev" }, "›"),
      "Beam search & length control",
      h("span", { class: "spacer" }),
      h("span", { class: "chip" }, `${state.decoding.num_beams} beams`),
    ),
    h(
      "div",
      { class: "details-body stack", style: { gap: "16px" } },
      h(
        "div",
        { class: "field-row" },
        slider({
          label: "Beam width",
          min: 1,
          max: 10,
          value: state.decoding.num_beams,
          onInput: (value) => (state.decoding.num_beams = value),
        }),
        slider({
          label: "Length penalty α",
          min: 0,
          max: 4,
          step: 0.1,
          value: state.decoding.length_penalty,
          format: (value) => Number(value).toFixed(1),
          onInput: (value) => (state.decoding.length_penalty = value),
        }),
      ),
      h(
        "div",
        { class: "field-row" },
        field(
          "No-repeat n-gram",
          h("input", {
            class: "input",
            type: "number",
            min: 0,
            max: 10,
            value: state.decoding.no_repeat_ngram_size,
            oninput: (event) => (state.decoding.no_repeat_ngram_size = Number(event.target.value)),
          }),
        ),
        field(
          "Min tokens",
          h("input", {
            class: "input",
            type: "number",
            min: 1,
            max: 256,
            value: state.decoding.min_length,
            oninput: (event) => (state.decoding.min_length = Number(event.target.value)),
          }),
        ),
        field(
          "Max tokens",
          h("input", {
            class: "input",
            type: "number",
            min: 8,
            max: 512,
            value: state.decoding.max_length,
            oninput: (event) => (state.decoding.max_length = Number(event.target.value)),
          }),
        ),
      ),
      h(
        "p",
        { class: "hint" },
        "Beam search keeps the k highest-scoring prefixes and reranks completed hypotheses by ",
        h("code", {}, "log P(y) / ((5+|y|)/6)^α"),
        ". α > 1 favours longer summaries.",
      ),
    ),
  );

  const form = h(
    "form",
    { class: "card stack", onsubmit: submit },
    h(
      "div",
      { class: "card-head" },
      h(
        "div",
        {},
        h("h3", {}, "Source document"),
        h("p", {}, "Sentence-level IndicNLG input or a longer English document."),
      ),
      h(
        "button",
        { class: "btn btn-sm btn-ghost", type: "button", onclick: () => loadSample() },
        icon("refresh", { size: 13 }),
        "Load sample",
      ),
    ),
    h(
      "div",
      { class: "card-body stack" },
      h(
        "div",
        { class: "field-row" },
        field("Language", languageSelect),
        field("Model", modelSelect),
      ),
      field("Document", textarea),
      h(
        "div",
        { class: "row-between" },
        counter,
        h(
          "div",
          { class: "chip-row" },
          h(
            "button",
            { class: "chip", type: "button", onclick: () => loadSample("hi") },
            "हिन्दी",
          ),
          h(
            "button",
            { class: "chip", type: "button", onclick: () => loadSample("bn") },
            "বাংলা",
          ),
          h(
            "button",
            { class: "chip", type: "button", onclick: () => loadSample("en") },
            "English",
          ),
        ),
      ),
      field("Reference summary", referenceInput, "Used for ROUGE/BERTScore and the factual audit."),
      decodingPanel,
      h(
        "div",
        { class: "row" },
        toggle("Factual audit", state.returnFaithfulness, (value) => (state.returnFaithfulness = value)),
        toggle("Attention map", state.returnAttention, (value) => (state.returnAttention = value)),
      ),
      h(
        "div",
        { class: "row", style: { marginTop: "4px" } },
        runButton,
        compareButton,
        h("span", { class: "spacer" }),
        h("span", { class: "hint" }, "Ctrl + Enter"),
      ),
    ),
  );

  textarea.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") submit(event);
  });

  textarea.value = FALLBACK_SAMPLES.hi.text;
  referenceInput.value = FALLBACK_SAMPLES.hi.reference;
  state.reference = referenceInput.value;
  textarea.dispatchEvent(new Event("input"));

  output.appendChild(
    h(
      "div",
      { class: "card" },
      emptyState({
        title: "Your summary will appear here",
        body:
          "Run the model to see the generated abstract, compression statistics, ROUGE/BERTScore (when a reference is provided), the factual-consistency audit and the cross-attention salience map.",
      }),
    ),
  );

  view.appendChild(
    h(
      "div",
      { class: "split" },
      h("div", { class: "stack" }, form),
      h("div", { class: "stack" }, output, analysis),
    ),
  );

  return {
    destroy() {
      state.controller?.abort();
    },
  };
}
