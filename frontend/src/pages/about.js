/** About: project objectives, architecture and metric definitions. */

import { api } from "../api.js";
import { alertBox, h, icon, num } from "../utils.js";

const FLOW = [
  ["Tokenise", "IndicBART SentencePiece", "shared 11-language vocab"],
  ["Encode", "6+6 transformer layers", "bidirectional self-attention"],
  ["Cross-attend", "decoder → encoder heads", "source alignment"],
  ["Decode", "beam search + length penalty", "GNMT α reranking"],
  ["Score", "ROUGE-1/2/L + BERTScore", "Unicode-aware tokens"],
  ["Audit", "numbers · entities · negation", "hallucination check"],
];

const GLOSSARY = [
  ["ROUGE-1", "Unigram overlap F-measure between summary and reference."],
  ["ROUGE-2", "Bigram overlap; rewards local fluency and phrase reuse."],
  ["ROUGE-L", "Longest common subsequence; captures sentence-level ordering."],
  ["BERTScore", "Cosine similarity of contextual embeddings, averaged over tokens."],
  ["Fertility", "Subword tokens produced per whitespace word; lower is more efficient."],
  ["Length penalty", "GNMT α that divides log-probability by ((5+|y|)/6)^α."],
  ["Faithfulness", "Weighted support for numbers, entities, content words and negation."],
  ["Hallucination", "A fluent summary claim that the source does not support."],
];

export default async function mount(view) {
  let meta = null;
  try {
    meta = await api.meta();
  } catch (error) {
    view.appendChild(alertBox("warn", "Metadata unavailable", error.message));
  }

  const hero = h(
    "div",
    { class: "hero" },
    h("div", { class: "eyebrow" }, "Project 19 · Sequence-to-sequence summarization"),
    h(
      "h2",
      {},
      "From a notebook to a ",
      h("em", {}, "reproducible summarization system"),
    ),
    h(
      "p",
      {},
      meta?.description ||
        "IndicBART/IndicNLG abstractive summarization with beam search, Unicode-aware ROUGE, BERTScore, factual-consistency auditing and vocabulary-sharing experiments.",
    ),
    h(
      "div",
      { class: "hero-actions" },
      h("a", { class: "btn btn-primary", href: "#/playground" }, icon("play", { size: 16 }), "Open playground"),
      h(
        "a",
        { class: "btn", href: "/api/docs", target: "_blank", rel: "noreferrer" },
        icon("external", { size: 15 }),
        "OpenAPI",
      ),
      h(
        "a",
        { class: "btn", href: "./docs/report.md", target: "_blank", rel: "noreferrer" },
        icon("book", { size: 15 }),
        "Academic report",
      ),
    ),
  );

  const objectives = h(
    "div",
    { class: "grid-2" },
    ...(meta?.objectives || []).map((objective) =>
      h(
        "div",
        { class: "obj-card" },
        h("span", { class: "num" }, objective.id),
        h("h4", {}, objective.title),
        h("p", {}, objective.implementation),
      ),
    ),
  );

  const pipeline = h(
    "div",
    { class: "flow", style: { marginTop: "4px" } },
    ...FLOW.flatMap(([title, detail, sub], index) => {
      const step = h(
        "div",
        { class: "flow-step" },
        h("b", {}, title),
        h("span", {}, detail),
        h("small", {}, sub),
      );
      return index === FLOW.length - 1
        ? [step]
        : [step, h("span", { class: "flow-arrow" }, "→")];
    }),
  );

  const languagesTable = h(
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
          h("th", {}, "Code"),
          h("th", {}, "Language"),
          h("th", {}, "Native"),
          h("th", {}, "Script"),
          h("th", {}, "Family"),
        ),
      ),
      h(
        "tbody",
        {},
        ...(meta?.languages || []).map((language) =>
          h(
            "tr",
            {},
            h("td", {}, h("span", { class: "chip code" }, language.code)),
            h("td", {}, language.name),
            h("td", { style: { fontSize: "14px" } }, language.native_name),
            h("td", {}, language.script),
            h("td", {}, language.family || "—"),
          ),
        ),
      ),
    ),
  );

  view.appendChild(
    h(
      "div",
      { class: "stack" },
      hero,
      h("div", {}, h("div", { class: "section-title" }, "Objectives"), objectives),
      h(
        "div",
        { class: "grid-2" },
        h(
          "div",
          { class: "card" },
          h(
            "div",
            { class: "card-head" },
            h(
              "div",
              {},
              h("h3", {}, "Model pipeline"),
              h("p", {}, "Encoder–decoder path implemented by the API."),
            ),
          ),
          h("div", { class: "card-body stack" }, pipeline, h(
            "div",
            { class: "chip-row" },
            ...(meta?.features || []).map((feature) => h("span", { class: "chip" }, feature)),
          )),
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
              h("h3", {}, "Hallucination risk"),
              h("p", {}, "Why a fluent summary can still be wrong."),
            ),
          ),
          h(
            "div",
            { class: "card-body stack", style: { gap: "12px" } },
            h(
              "p",
              { class: "hint" },
              "Abstractive decoders are trained to maximise likelihood, not truth. On low-resource Indic data a model can copy a number from the wrong sentence, swap an entity, or invent a cause that never appeared in the source. ROUGE cannot see this: a hallucinated sentence can still share n-grams with the reference.",
            ),
            h(
              "p",
              { class: "hint" },
              "This project therefore treats factual consistency as a first-class objective. Every response includes a deterministic audit that extracts numerals (including Devanagari digits), proper nouns and content words, checks negation polarity and reports sentence-level support. An optional multilingual NLI model adds entailment checks when SUMM_NLI_ENABLED=true.",
            ),
            alertBox(
              "info",
              "Scores are surfaced, not hidden",
              "The demo backend is labelled is_proxy=true, the BERTScore fallback is labelled as a surface proxy, and unsupported claims are listed explicitly. No metric is silently fabricated.",
            ),
          ),
        ),
      ),
      h(
        "div",
        { class: "split" },
        h(
          "div",
          { class: "card" },
          h(
            "div",
            { class: "card-head" },
            h("div", {}, h("h3", {}, "Metric glossary"), h("p", {}, "What each number means.")),
          ),
          h(
            "div",
            { class: "table-wrap" },
            h(
              "table",
              {},
              h("thead", {}, h("tr", {}, h("th", {}, "Metric"), h("th", {}, "Definition"))),
              h(
                "tbody",
                {},
                ...GLOSSARY.map(([name, body]) =>
                  h("tr", {}, h("td", {}, h("span", { class: "chip" }, name)), h("td", {}, body)),
                ),
              ),
            ),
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
              h("h3", {}, "Vocabulary sharing"),
              h("p", {}, "Objective 2 in one paragraph."),
            ),
          ),
          h(
            "div",
            { class: "card-body stack", style: { gap: "12px" } },
            h(
              "p",
              { class: "hint" },
              "A shared multilingual vocabulary lets one embedding matrix cover eleven languages, shrinking the parameter count and enabling transfer between related scripts. The trade-off is a larger softmax and potential interference when one subword is reused for unrelated meanings.",
            ),
            h(
              "p",
              { class: "hint" },
              "The studio reports tokenizer fertility and Jaccard overlap across languages, and the CLI fine-tunes a tied-embedding and an untied-embedding model on identical data and seeds so the ROUGE/BERTScore delta isolates weight sharing.",
            ),
            h(
              "div",
              { class: "chip-row" },
              h("span", { class: "chip code" }, "python -m backend.app.ml.vocab_experiment"),
              h("span", { class: "chip" }, "tied vs untied"),
              h("span", { class: "chip" }, "ROUGE + BERTScore"),
            ),
          ),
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
            h("h3", {}, "Languages"),
            h("p", {}, "IndicBART covers eleven Indic languages plus English through <2xx> tags."),
          ),
          h("span", { class: "pill pill-accent" }, `${num(meta?.languages?.length || 12)} languages`),
        ),
        h("div", { class: "card-body" }, languagesTable),
      ),
      h(
        "div",
        { class: "card card-pad stack", style: { gap: "10px" } },
        h("h3", { style: { fontSize: "14px" } }, "Citations & links"),
        h(
          "p",
          { class: "hint" },
          "Dabre et al. (2022), IndicBART: A Pre-trained Model for Natural Language Generation of Indic Languages. arXiv:2109.02903 · ",
          h(
            "a",
            { href: "https://arxiv.org/abs/2203.05437", target: "_blank", rel: "noreferrer" },
            "MultiIndicSentenceSummarizationSS model card",
          ),
        ),
        h(
          "div",
          { class: "chip-row" },
          h(
            "a",
            {
              class: "chip",
              href: "https://huggingface.co/ai4bharat/MultiIndicSentenceSummarizationSS",
              target: "_blank",
              rel: "noreferrer",
            },
            "checkpoint",
          ),
          h(
            "a",
            {
              class: "chip",
              href: "https://huggingface.co/datasets/ai4bharat/IndicSentenceSummarization",
              target: "_blank",
              rel: "noreferrer",
            },
            "dataset",
          ),
          h(
            "a",
            {
              class: "chip",
              href: "https://github.com/Mohamed-Kenawy/Text_Summarization_pipeline",
              target: "_blank",
              rel: "noreferrer",
            },
            "original notebook",
          ),
        ),
      ),
    ),
  );

  return {};
}
