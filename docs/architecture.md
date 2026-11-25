# Architecture

Indic Summarization Studio is a single-process FastAPI application that serves both the
JSON API and a static single-page frontend. The ML stack is optional: the service starts and
all endpoints work without `torch`, `transformers` or `datasets`.

---

## 1. Repository layout

```
NLP/
├── backend/
│   ├── app/
│   │   ├── main.py                 FastAPI factory, middleware, routers, static mount
│   │   ├── api/
│   │   │   ├── deps.py             dependency wiring (settings, services)
│   │   │   └── routes/             health, summarize, evaluate, experiments, training,
│   │   │                           datasets, system
│   │   ├── core/
│   │   │   ├── config.py           SUMM_* settings, paths, lru_cache
│   │   │   ├── languages.py        language registry (code, native name, script, family)
│   │   │   ├── logging.py          UTF-8-safe console logging
│   │   │   ├── runtime.py          optional-dependency detection (torch, bert-score, ...)
│   │   │   └── errors.py           shared exception types
│   │   ├── schemas/                Pydantic v2 request/response contracts
│   │   ├── services/
│   │   │   ├── summarizer.py       model selection, HF and mock generation, orchestration
│   │   │   ├── extractive.py       extractive baseline + deterministic mock
│   │   │   ├── metrics.py          Unicode ROUGE, BERTScore, surface proxy
│   │   │   ├── faithfulness.py     number/entity/content/negation audit
│   │   │   ├── nli.py              optional entailment model
│   │   │   ├── attention.py        cross-attention aggregation and lexical fallback
│   │   │   ├── datasets.py         JSONL/CSV loaders, IndicNLG and CNN/DM adapters
│   │   │   ├── evaluation.py       dataset evaluation, report persistence, Markdown
│   │   │   ├── vocab_experiment.py  tokenizer fertility/overlap analysis
│   │   │   ├── jobs.py             training subprocess manager and log tail
│   │   │   ├── stopwords.py        small per-language stop-word lists
│   │   │   └── text_utils.py       Unicode normalisation, sentence splitting, cleaning
│   │   └── ml/
│   │       ├── config.py           YAML config loading with dotted overrides
│   │       ├── data.py             dataset loading/tokenisation for training
│   │       ├── train.py            Seq2SeqTrainer fine-tuning CLI
│   │       ├── evaluate.py         batch evaluation CLI
│   │       └── vocab_experiment.py tied-vs-untied fine-tuning and comparison
│   └── tests/                      pytest suite (48 tests)
├── frontend/
│   ├── index.html                  shell, nav, mount point
│   └── src/
│       ├── main.js                 health badge, nav, route mounting
│       ├── router.js               hash routes with cleanup
│       ├── api.js                  fetch wrapper and endpoint helpers
│       ├── utils.js                DOM helpers, formatting, icons, toasts
│       ├── styles.css              design system (dark, responsive)
│       └── pages/                  playground, evaluation, experiments, training,
│                                   datasets, about
├── configs/                        YAML for training, evaluation and demo runs
├── data/
│   ├── samples/                    bundled synthetic CSVs + manifest (committed)
│   └── raw/                        downloaded corpora (ignored)
├── artifacts/                      reports, checkpoints, job logs (ignored)
├── docs/                           report, architecture, API, objectives, results
├── scripts/                        thin CLIs around the ML modules
├── notebooks/                      the original notebook, kept for provenance
├── Dockerfile / docker-compose.yml
├── Makefile
└── pyproject.toml
```

---

## 2. Request lifecycle

### 2.1 `POST /api/v1/summarize`

```
client
  │  SummarizeRequest (text, language, model, decoding, reference, flags)
  ▼
route handler ──► SummarizerService.summarize()
                    │ 1. normalise text, resolve language code
                    │ 2. choose model:
                    │      explicit model → use it
                    │      "auto" + Indic → indic checkpoint
                    │      "auto" + English → t5 checkpoint
                    │      backend=mock → mock
                    │ 3. generate:
                    │      HFSummarizer.generate()  (beam search, length penalty)
                    │      or mock/extractive fallback
                    │ 4. optional cross-attention extraction
                    │ 5. optional ROUGE/BERTScore (only if reference supplied)
                    │ 6. faithfulness audit (default on)
                    ▼
                  SummarizeResponse
```

`SummarizeResponse` always carries the model identity:

```json
{
  "model": {"id": "indicbart", "backend": "hf", "checkpoint": "ai4bharat/...", "is_proxy": false},
  "warnings": []
}
```

If a fallback was used, `model.backend` becomes `mock`/`extractive` and `warnings`
explains why. Nothing is silently substituted.

### 2.2 `POST /api/v1/evaluate/dataset`

```
EvaluationService.run_dataset()
  ├─ DatasetService.load(dataset, language, split, limit)
  ├─ for each row: SummarizerService.summarize(text, reference)
  ├─ aggregate ROUGE-1/2/L, BERTScore, faithfulness, latency, compression
  ├─ persist artifacts/evaluations/<id>.json and latest.json
  └─ return EvaluationResponse (+ to_markdown())
```

Reports are immutable once written; `latest.json` is a convenience pointer. A report can be
fetched as JSON or Markdown through the API and is rendered as a table in the UI.

### 2.3 `POST /api/v1/experiments/vocab-sharing/analyze`

```
VocabExperimentService.analyze()
  ├─ resolve candidate tokenizers (IndicBARTSS, T5, optional custom)
  ├─ tokenise the same multilingual sample per model
  ├─ per language: words, tokens, fertility, UNK rate, coverage
  ├─ pairwise Jaccard of non-UNK token-id sets
  ├─ persist artifacts/experiments/vocab_tokenizer_analysis.json
  └─ return analysis (+ to_markdown())
```

This endpoint only needs a tokenizer, not model weights, so it runs on CPU without
`torch`. The tied-vs-untied training experiment is a separate CLI because it requires
`torch`, a GPU and hours of compute.

### 2.4 Training jobs

```
POST /api/v1/training/jobs
  ├─ reject if SUMM_ENABLE_TRAINING_API=false or ML stack absent
  ├─ build command: python -m backend.app.ml.train --config <cfg> --set ...
  ├─ Popen with stdout/stderr redirected to artifacts/jobs/<job_id>.log
  └─ JobManager tracks pid, status, timestamps, exit code

GET /api/v1/training/jobs/{id}        status + last N log lines
POST /api/v1/training/jobs/{id}/cancel terminate process tree
```

Stale jobs (process gone, status still `running`) are reconciled on read, so a server
restart does not leave jobs stuck forever.

---

## 3. Services and responsibilities

| Service | Responsibility | External deps |
|---|---|---|
| `SummarizerService` | model selection, generation, response assembly | optional torch/transformers |
| `ExtractiveSummarizer` | lexical baseline and deterministic fallback | none |
| `MetricsService` | ROUGE-1/2/L, BERTScore or labelled proxy | rouge-score; optional bert-score |
| `FaithfulnessService` | numbers, entities, content words, negation | none; optional NLI |
| `DatasetService` | load bundled/IndicNLG/CNN-DM data, previews | optional datasets |
| `EvaluationService` | run evaluations, persist JSON/Markdown | none |
| `VocabExperimentService` | tokenizer-level vocabulary analysis | optional transformers |
| `JobManager` | training subprocess lifecycle and log tail | none |

Services are constructed once per process and injected through `api/deps.py`. Tests call
`reset_summarizer()` and `reset_settings_cache()` to isolate state.

---

## 4. Configuration

All settings use the `SUMM_` prefix and can be set in `.env` or the environment.

| Variable | Default | Effect |
|---|---|---|
| `SUMM_MODEL_BACKEND` | `auto` | `auto`, `hf` or `mock` |
| `SUMM_ALLOW_MOCK_FALLBACK` | `true` | fall back when HF loading fails |
| `SUMM_STRICT_MODEL_LOADING` | `false` | fail hard instead of falling back |
| `SUMM_HF_LOCAL_FILES_ONLY` | `false` | offline inference from cache |
| `SUMM_INDIC_MODEL` | `ai4bharat/MultiIndicSentenceSummarizationSS` | inference checkpoint |
| `SUMM_INDIC_BASE_MODEL` | `ai4bharat/IndicBARTSS` | fine-tuning base |
| `SUMM_ENGLISH_MODEL` | `t5-small` | English document path |
| `SUMM_DEVICE` | `auto` | `cpu`, `cuda`, `mps` or `auto` |
| `SUMM_DEFAULT_NUM_BEAMS` | `4` | default beam width |
| `SUMM_DEFAULT_LENGTH_PENALTY` | `1.0` | GNMT α |
| `SUMM_BERTSCORE_ENABLED` | `true` | attempt BERTScore |
| `SUMM_BERTSCORE_MODEL` | `bert-base-multilingual-cased` | embedding model |
| `SUMM_NLI_ENABLED` | `false` | enable entailment check |
| `SUMM_NLI_MODEL` | `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` | NLI checkpoint |
| `SUMM_ENABLE_TRAINING_API` | `true` | expose job launch endpoints |
| `SUMM_ENABLE_EXPERIMENTS_API` | `true` | expose vocabulary experiment |
| `SUMM_CORS_ORIGINS` | localhost dev origins | allowed browser origins |
| `SUMM_ENVIRONMENT` | `development` | `development`, `production`, `test` |

Directories (`data`, `artifacts`, `frontend`, `configs`) are configurable but default to
the repository root resolved from `config.py`, so the app works from any working directory.

---

## 5. Persistence

```
artifacts/
├── evaluations/
│   ├── eval-<timestamp>-<rand>.json
│   ├── eval-<timestamp>-<rand>.md
│   └── latest.json
├── experiments/
│   └── vocab_tokenizer_analysis.json
└── jobs/
    ├── <job_id>.json
    └── <job_id>.log
```

- Evaluation JSON is the source of truth; Markdown is a projection regenerated on demand.
- Writes are atomic enough for a single-process server: the payload is serialised before
  the file is opened, and reports are content-immutable.
- `artifacts/` is git-ignored. Curated evidence lives in `docs/results/` instead.

---

## 6. Frontend

The frontend is intentionally build-free: native ES modules, a hash router and small DOM
helpers. There is no `node_modules`, no bundler and no transpile step.

| Route | Page | Purpose |
|---|---|---|
| `#/playground` | `playground.js` | summarize, decode controls, metrics, faithfulness, attention |
| `#/evaluation` | `evaluation.js` | evaluate pairs or a dataset, browse saved reports |
| `#/experiments` | `experiments.js` | vocabulary analysis, overlap matrix, tied/untied results |
| `#/training` | `training.js` | launch and monitor fine-tuning jobs |
| `#/datasets` | `datasets.js` | dataset cards and source/reference previews |
| `#/about` | `about.js` | objectives, pipeline, languages, metric glossary |

`router.js` registers each route with an async `mount(view)` function and a `cleanup`
callback. `main.js` renders the shell, polls `/api/v1/health` for the runtime badge, and
mounts pages into `#view`. API calls go through `api.js`, which normalises errors into
messages the UI can display.

Static files are mounted after the API routes, so `/api/*` always wins. Unknown non-API
paths fall back to `index.html`, which makes hash links work when the app is served under a
subpath.

---

## 7. Failure modes and degradation

| Failure | Detection | Behaviour |
|---|---|---|
| No `torch` / `transformers` | `core/runtime.py` | mock/extractive backend, warning |
| HF download fails | exception during load | cache error once, fall back if allowed |
| GPU OOM | CUDA exception | propagate a clear 503-style error; user can switch to CPU |
| `bert-score` missing | import check | labelled surface proxy, `is_proxy=true` |
| NLI enabled but missing | lazy load failure | heuristic-only report, note added |
| Dataset not downloaded | loader error | 404 with download instructions |
| Malformed CSV/JSONL | schema validation | per-row skip with counted warning |
| Training API disabled | settings flag | 403 with explanation |
| Server restart during job | pid/status reconciliation | job marked `unknown`/`failed` |

A rule enforced across the codebase: **never present a fallback as the real thing**. Every
degraded result carries a flag (`is_proxy`, `backend`, `warnings`, `notes`).

---

## 8. Testing

```
backend/tests/
├── conftest.py             mock backend, temp dirs, cache resets
├── test_api.py             endpoint contracts, validation, static serving
├── test_summarizer.py      selection, formatting, fallbacks, batch/compare
├── test_metrics.py         Unicode ROUGE, proxy labelling, edge cases
├── test_faithfulness.py    numbers (incl. Devanagari), entities, negation
├── test_vocab_experiment.py fertility, overlap, report generation
├── test_datasets.py        loaders, previews, missing-data errors
├── test_jobs.py            job lifecycle, cancellation, stale recovery
└── test_config.py          settings defaults and env overrides
```

CI runs `pytest` with `SUMM_MODEL_BACKEND=mock` and `ruff check backend scripts` on a
CPU-only Python image. No network access is required.

---

## 9. Deployment

- **Local:** `python -m uvicorn backend.app.main:app --port 8000`, or `make serve`.
- **Docker:** multi-stage-free `python:3.11-slim` image; `INSTALL_ML=true` adds torch and
  transformers at build time.
- **Compose:** mounts `data/`, `artifacts/` and a persistent Hugging Face cache volume.
- **Health:** `GET /api/v1/health` (also `/health`) returns backend, dependency and uptime
  information; the Docker healthcheck uses it.
- **Docs:** OpenAPI at `/api/docs`, ReDoc at `/api/redoc`, written docs at `/docs/<name>.md`.
