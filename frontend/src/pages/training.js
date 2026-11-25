/** Training: launch and monitor fine-tuning jobs. */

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
  select,
  statusPill,
  timeAgo,
  toast,
  toggle,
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
    status: null,
    jobs: [],
    busy: false,
    error: null,
  };
  let poll = null;
  let disposed = false;

  const statusArea = h("div", { class: "stack" });
  const jobsArea = h("div", { class: "stack" });
  const launchButton = h(
    "button",
    { class: "btn btn-primary", type: "button" },
    icon("play", { size: 16 }),
    "Launch fine-tuning job",
  );

  const modelInput = h("input", { class: "input", value: "ai4bharat/IndicBARTSS" });
  const datasetSelect = select(
    [
      { value: "indicnlg", label: "indicnlg — IndicSentenceSummarization" },
      { value: "indic_sample", label: "indic_sample — bundled demo" },
      { value: "english_sample", label: "english_sample — bundled English" },
      { value: "cnn_dailymail", label: "cnn_dailymail — local CSVs" },
    ],
    "indicnlg",
    () => {},
  );
  const languageSelect = select(
    LANGUAGES.map(([code, name]) => ({ value: code, label: `${name} (${code})` })),
    "hi",
    () => {},
  );
  const outputInput = h("input", {
    class: "input",
    placeholder: "artifacts/training/indicbart-ss-hi",
  });
  const epochsInput = h("input", { class: "input", type: "number", min: 0.1, max: 50, step: 0.1, value: 1 });
  const batchInput = h("input", { class: "input", type: "number", min: 1, max: 64, value: 4 });
  const evalBatchInput = h("input", { class: "input", type: "number", min: 1, max: 64, value: 4 });
  const lrInput = h("input", { class: "input", type: "number", min: 0.000001, max: 0.01, step: 0.00001, value: 0.00003 });
  const trainSamplesInput = h("input", { class: "input", type: "number", min: 1, placeholder: "all (empty = full corpus)" });
  const evalSamplesInput = h("input", { class: "input", type: "number", min: 1, placeholder: "all (empty = full split)" });
  const beamsInput = h("input", { class: "input", type: "number", min: 1, max: 10, value: 4 });
  const lengthPenaltyInput = h("input", { class: "input", type: "number", min: 0, max: 4, step: 0.1, value: 1 });
  const maxInputInput = h("input", { class: "input", type: "number", min: 32, max: 2048, value: 512 });
  const maxTargetInput = h("input", { class: "input", type: "number", min: 8, max: 512, value: 128 });
  let tieEmbeddings = true;

  function requestBody() {
    const optional = (input) => (input.value.trim() === "" ? null : Math.max(1, Number(input.value)));
    return {
      model_name: modelInput.value.trim(),
      dataset: datasetSelect.value,
      language: languageSelect.value,
      output_dir: outputInput.value.trim() || null,
      num_train_epochs: Number(epochsInput.value) || 1,
      per_device_train_batch_size: Number(batchInput.value) || 4,
      per_device_eval_batch_size: Number(evalBatchInput.value) || 4,
      learning_rate: Number(lrInput.value) || 0.00003,
      max_train_samples: optional(trainSamplesInput),
      max_eval_samples: optional(evalSamplesInput),
      num_beams: Number(beamsInput.value) || 4,
      length_penalty: Number(lengthPenaltyInput.value) || 1,
      max_input_length: Number(maxInputInput.value) || 512,
      max_target_length: Number(maxTargetInput.value) || 128,
      tie_word_embeddings: tieEmbeddings,
    };
  }

  async function refresh(silent = false) {
    try {
      const status = await api.trainingStatus();
      state.status = status;
      state.jobs = status.jobs || [];
      state.error = null;
      renderStatus();
      renderJobs();
    } catch (error) {
      state.error = error;
      clear(statusArea);
      statusArea.appendChild(alertBox("bad", "Could not reach the training API", error.message));
      if (!silent) toast("Training API unavailable", { body: error.message, kind: "bad" });
    }
  }

  function renderStatus() {
    clear(statusArea);
    if (!state.status) return;
    const { enabled, ml_stack_available: ml } = state.status;
    if (!enabled) {
      statusArea.appendChild(
        alertBox(
          "warn",
          "Training API disabled",
          "Set SUMM_ENABLE_TRAINING_API=true and restart the server to launch jobs from the UI.",
        ),
      );
      return;
    }
    if (!ml) {
      statusArea.appendChild(
        alertBox(
          "warn",
          "ML stack not installed",
          h(
            "div",
            {},
            h(
              "p",
              {},
              "torch and transformers are required to fine-tune. The rest of the studio still works with the demo backend.",
            ),
            h("pre", { class: "log-view", style: { marginTop: "8px" } }, "pip install -r requirements-ml.txt"),
          ),
        ),
      );
      return;
    }
    statusArea.appendChild(
      alertBox("good", "Training ready", "torch and transformers are available. Jobs run as isolated subprocesses and stream their log tail here."),
    );
  }

  launchButton.addEventListener("click", async () => {
    if (state.busy) return;
    if (!state.status?.ml_stack_available || !state.status?.enabled) {
      toast("Training is unavailable", {
        body: "Install the ML extras and enable the training API.",
        kind: "warn",
      });
      return;
    }
    state.busy = true;
    launchButton.disabled = true;
    try {
      const job = await api.createTrainingJob(requestBody());
      toast("Training job started", { body: job.id, kind: "good" });
      await refresh(true);
    } catch (error) {
      toast("Could not start training", { body: error.message, kind: "bad" });
    } finally {
      state.busy = false;
      launchButton.disabled = false;
    }
  });

  function renderJobs() {
    clear(jobsArea);
    if (!state.jobs.length) {
      jobsArea.appendChild(
        h(
          "div",
          { class: "card" },
          emptyState({
            title: "No training jobs yet",
            body: "Configure the run above and launch it. The job manager tracks status, live log tail and evaluation metrics.",
          }),
        ),
      );
      return;
    }
    for (const job of state.jobs) {
      const metrics = job.metrics || {};
      const evalMetrics = metrics.eval_metrics || {};
      jobsArea.appendChild(
        h(
          "div",
          { class: "card" },
          h(
            "div",
            { class: "card-head" },
            h(
              "div",
              {},
              h(
                "div",
                { class: "row" },
                statusPill(job.status),
                h("span", { class: "chip code" }, job.id),
              ),
              h(
                "p",
                { style: { marginTop: "6px" } },
                `${job.config?.model_name || "model"} · ${job.config?.dataset_name || job.config?.dataset || ""}/${
                  job.config?.language || ""
                } · started ${timeAgo(job.started_at || job.created_at)}`,
              ),
            ),
            h(
              "div",
              { class: "row" },
              job.status === "running" || job.status === "queued"
                ? h(
                    "button",
                    {
                      class: "btn btn-sm btn-danger",
                      type: "button",
                      onclick: async () => {
                        try {
                          await api.cancelTrainingJob(job.id);
                          toast("Job cancelled", { kind: "warn" });
                          await refresh(true);
                        } catch (error) {
                          toast("Cancel failed", { body: error.message, kind: "bad" });
                        }
                      },
                    },
                    "Cancel",
                  )
                : null,
            ),
          ),
          h(
            "div",
            { class: "card-body stack" },
            h(
              "div",
              { class: "chip-row" },
              h("span", { class: "chip" }, `${job.config?.num_train_epochs ?? "?"} epochs`),
              h("span", { class: "chip" }, `bs ${job.config?.per_device_train_batch_size ?? "?"}`),
              h("span", { class: "chip" }, `lr ${job.config?.learning_rate ?? "?"}`),
              h("span", { class: "chip" }, `${job.config?.tie_word_embeddings === false ? "untied" : "tied"} embeddings`),
              job.output_dir ? h("span", { class: "chip code" }, job.output_dir) : null,
            ),
            evalMetrics && Object.keys(evalMetrics).length
              ? h(
                  "div",
                  { class: "metric-grid" },
                  metricCard({
                    label: "ROUGE-1",
                    value: evalMetrics.rouge1?.toFixed?.(2) ?? evalMetrics.rouge1 ?? "—",
                    meta: "eval split",
                  }),
                  metricCard({
                    label: "ROUGE-2",
                    value: evalMetrics.rouge2?.toFixed?.(2) ?? evalMetrics.rouge2 ?? "—",
                    meta: "eval split",
                  }),
                  metricCard({
                    label: "ROUGE-L",
                    value: evalMetrics.rougeL?.toFixed?.(2) ?? evalMetrics.rougeL ?? "—",
                    meta: "eval split",
                  }),
                  metricCard({
                    label: "Runtime",
                    value: `${num(metrics.runtime_seconds)}s`,
                    meta: `${num(metrics.parameter_count)} params`,
                  }),
                )
              : null,
            job.log_tail?.length
              ? h(
                  "details",
                  { class: "panel" },
                  h(
                    "summary",
                    {},
                    h("span", { class: "chev" }, "›"),
                    "Log tail",
                    h("span", { class: "spacer" }),
                    h("span", { class: "hint" }, `${job.log_tail.length} lines`),
                  ),
                  h("div", { class: "details-body" }, h("pre", { class: "log-view" }, job.log_tail.join("\n"))),
                )
              : null,
            job.status === "failed"
              ? alertBox("bad", "Job failed", `Exit code ${job.returncode ?? "unknown"}. Inspect the log tail for details.`)
              : null,
          ),
        ),
      );
    }
  }

  /* ----------------------------------------------------------------- layout */
  view.appendChild(
    h(
      "div",
      { class: "stack" },
      statusArea,
      h(
        "div",
        { class: "hero" },
        h("div", { class: "eyebrow" }, "Objective 1"),
        h("h2", {}, "Fine-tune the ", h("em", {}, "encoder–decoder"), " on your corpus"),
        h(
          "p",
          {},
          "The backend wraps Hugging Face Seq2SeqTrainer. Every run uses the IndicBART input format — source text followed by </s> and a <2xx> language tag, decoder start token set to the same tag — plus beam search, a GNMT length penalty and epoch-level ROUGE-L model selection.",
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
            h("h3", {}, "Run configuration"),
            h("p", {}, "Values map onto backend/app/ml/config.py and are written to a per-job YAML."),
          ),
          h("span", { class: "pill pill-soft" }, "Subprocess job"),
        ),
        h(
          "div",
          { class: "card-body stack", style: { gap: "16px" } },
          h(
            "div",
            { class: "field-row" },
            field("Base checkpoint", modelInput),
            field("Dataset", datasetSelect),
            field("Language", languageSelect),
            field("Output directory", outputInput),
          ),
          h(
            "div",
            { class: "field-row" },
            field("Epochs", epochsInput),
            field("Train batch", batchInput),
            field("Eval batch", evalBatchInput),
            field("Learning rate", lrInput),
          ),
          h(
            "div",
            { class: "field-row" },
            field("Max train examples", trainSamplesInput, "Empty = full corpus"),
            field("Max eval examples", evalSamplesInput, "Empty = full split"),
            field("Beam width", beamsInput),
            field("Length penalty", lengthPenaltyInput),
            field("Max input tokens", maxInputInput),
            field("Max target tokens", maxTargetInput),
          ),
          h(
            "div",
            { class: "row" },
            toggle("Tie input/output embeddings", tieEmbeddings, (value) => (tieEmbeddings = value)),
            h("span", { class: "spacer" }),
            launchButton,
          ),
          h(
            "p",
            { class: "hint" },
            "Tying embeddings halves the vocabulary parameters and is the default configuration. Untie it to test the vocabulary-sharing hypothesis from Objective 2.",
          ),
        ),
      ),
      h("div", {}, h("div", { class: "section-title" }, "Jobs"), jobsArea),
    ),
  );

  await refresh();

  poll = setInterval(() => {
    if (disposed) return;
    if (document.visibilityState === "visible") refresh(true);
  }, 5000);

  return {
    destroy() {
      disposed = true;
      if (poll) clearInterval(poll);
    },
  };
}
