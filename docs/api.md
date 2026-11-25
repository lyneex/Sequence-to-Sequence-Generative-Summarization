# API reference

Base URL: `/api/v1` (configurable with `SUMM_API_PREFIX`).

Interactive documentation:

- Swagger UI — <http://127.0.0.1:8000/api/docs>
- ReDoc — <http://127.0.0.1:8000/api/redoc>
- OpenAPI JSON — <http://127.0.0.1:8000/api/openapi.json>

Every response includes `X-Request-ID` and `X-Process-Time-ms`. The service is synchronous:
generation and evaluation block the worker for the duration of the call. For heavy use,
run multiple Uvicorn workers or put the service behind a queue.

---

## Error format

Validation errors use FastAPI's default 422 shape. Application errors use:

```json
{"detail": "Dataset 'indicnlg' is not available. Run: python scripts/download_data.py --dataset indicnlg"}
```

| Status | Meaning |
|---:|---|
| 400 | malformed request that passed schema validation |
| 403 | feature disabled (e.g. training API in production) |
| 404 | unknown dataset, report or model |
| 422 | Pydantic validation error |
| 500 | unexpected failure (message is sanitised in production) |
| 503 | model unavailable and fallback disabled |

---

## Health

### `GET /health`

Alias outside the versioned prefix, used by Docker.

### `GET /api/v1/health`

```json
{
  "status": "ok",
  "app": "Indic Summarization Studio",
  "version": "1.0.0",
  "environment": "development",
  "model_backend": "mock",
  "torch_available": false,
  "transformers_available": false,
  "bertscore_available": false,
  "training_api_enabled": true,
  "uptime_seconds": 12.4
}
```

`status` is `ok` when the process is serving, `degraded` when a configured dependency is
missing. Missing ML dependencies are normal in demo mode and do not make the service
unhealthy.

---

## System

### `GET /api/v1/meta`

Project metadata used by the About page: objectives, language registry, feature list,
default model and backend.

### `GET /api/v1/languages`

```json
[
  {"code": "hi", "name": "Hindi", "native_name": "हिन्दी", "script": "Devanagari", "family": "Indo-Aryan"}
]
```

### `GET /api/v1/models`

Catalog of selectable models with checkpoint, backend and availability flags.

### `GET /api/v1/models/status`

Runtime diagnostics: resolved backend, device, loaded checkpoints, load errors and whether
the HF stack is importable.

---

## Summarization

### `POST /api/v1/summarize`

| Field | Type | Default | Notes |
|---|---|---|---|
| `text` | string | required | 1–60,000 characters |
| `language` | string | `hi` | ISO code or language name; `auto` triggers detection |
| `model` | enum | `auto` | `auto`, `indicbart`, `t5`, `extractive`, `mock` |
| `decoding` | object | see below | beam/length controls |
| `reference` | string? | `null` | when supplied, ROUGE and BERTScore are computed |
| `return_attention` | bool | `false` | include cross-attention summary |
| `return_faithfulness` | bool | `true` | include the factual audit |

`decoding`:

```json
{
  "num_beams": 4,
  "length_penalty": 1.0,
  "no_repeat_ngram_size": 3,
  "repetition_penalty": 1.0,
  "min_length": 8,
  "max_length": 128,
  "early_stopping": true,
  "do_sample": false,
  "temperature": 1.0,
  "top_p": 0.95,
  "top_k": 50
}
```

`min_length` must be smaller than `max_length`. `length_penalty` is the GNMT α:
`score = log P(y|x) / ((5 + |y|) / 6)^α`.

Example:

```bash
curl -s http://127.0.0.1:8000/api/v1/summarize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "जम्मू एवं कश्मीर के अनंतनाग जिले में शनिवार को सुरक्षाबलों के साथ मुठभेड़ में दो आतंकवादियों को मार गिराया गया।",
    "language": "hi",
    "reference": "जम्मू-कश्मीर : सुरक्षाबलों के साथ मुठभेड़ में 2 आतंकवादी ढेर",
    "decoding": {"num_beams": 4, "length_penalty": 0.8, "max_length": 32}
  }'
```

Response (abridged):

```json
{
  "id": "sum-20261125-153000-ab12c",
  "summary": "...",
  "language": "hi",
  "model": {"id": "indicbart", "backend": "hf", "checkpoint": "ai4bharat/MultiIndicSentenceSummarizationSS", "device": "cpu", "is_proxy": false},
  "stats": {
    "latency_ms": 842.1,
    "input_chars": 98,
    "summary_chars": 61,
    "input_tokens": 34,
    "summary_tokens": 17,
    "compression_ratio": 0.62,
    "decoding": {"num_beams": 4, "length_penalty": 0.8, "...": "..."}
  },
  "metrics": {
    "rouge1": {"precision": 0.5, "recall": 0.5, "fmeasure": 0.5},
    "rouge2": {"precision": 0.3, "recall": 0.3, "fmeasure": 0.3},
    "rougeL": {"precision": 0.5, "recall": 0.5, "fmeasure": 0.5},
    "bertscore": {"f1": 0.87, "backend": "bert-score", "model": "bert-base-multilingual-cased", "is_proxy": false},
    "references": 1,
    "scale": "0-1"
  },
  "faithfulness": {
    "score": 0.97,
    "verdict": "faithful",
    "components": {"numbers": {"score": 1.0, "weight": 0.35, "detail": "..."}, "...": {}},
    "unsupported_numbers": [],
    "unsupported_entities": [],
    "unsupported_terms": [],
    "negation_mismatch": false,
    "sentence_support": [],
    "nli": null
  },
  "attention": null,
  "warnings": []
}
```

Notes:

- `metrics.scale` is `0-1`; the UI multiplies by 100.
- A BERTScore fallback has `is_proxy: true` and a `note`.
- `warnings` is non-empty whenever a fallback or truncation occurred.

### `POST /api/v1/summarize/batch`

```json
{"items": [ {"text": "...", "language": "hi"}, {"text": "...", "language": "ta"} ]}
```

1–16 items (`SUMM_MAX_BATCH_ITEMS`). Returns `{"results": [...], "count": n, "latency_ms": ms}`.

### `POST /api/v1/summarize/compare`

Runs the extractive baseline and the selected abstractive model on the same input and
returns `{"extractive": {...}, "abstractive": {...}}`, each a full `SummarizeResponse`.
This is the endpoint behind the "compare" toggle in the playground.

---

## Evaluation

### `POST /api/v1/evaluate`

Score pre-computed or generated summary pairs.

```json
{
  "pairs": [
    {"reference": "gold summary", "hypothesis": "system summary", "source": "optional source"},
    {"reference": ["gold A", "gold B"], "source": "source text"}
  ],
  "language": "hi",
  "bertscore": true,
  "faithfulness": true
}
```

If `hypothesis` is omitted the service generates it from `source`. Multiple references are
supported; ROUGE is computed against each and averaged. The response is an
`EvaluationResponse` with `aggregate` and per-example metrics, and is persisted.

### `POST /api/v1/evaluate/dataset`

```json
{
  "dataset": "indic_sample",
  "language": "hi",
  "split": "test",
  "limit": 50,
  "model": "auto",
  "decoding": {"num_beams": 4, "length_penalty": 1.0},
  "bertscore": true,
  "faithfulness": true
}
```

Loads the split, summarizes each row, scores it against the reference, and writes a report.
`limit` is capped at 500. Long runs block the request; keep `limit` modest (10–50) in the UI.

### `GET /api/v1/evaluations`

Recent reports, newest first:

```json
[{"id": "eval-...", "created_at": "...", "dataset": "indic_sample", "language": "hi", "split": "test", "count": 6, "rouge1": 36.05, "rouge2": 18.24, "rougeL": 31.75}]
```

### `GET /api/v1/evaluations/latest`

Full latest `EvaluationResponse`, or 404.

### `GET /api/v1/evaluations/{id}`

Full report by id.

### `GET /api/v1/evaluations/{id}/markdown`

`text/markdown` rendering with an aggregate table and per-example rows, suitable for pasting
into a report. Example output: `docs/results/demo_eval_indic_sample.md`.

---

## Datasets

### `GET /api/v1/datasets`

```json
[{
  "id": "indic_sample",
  "name": "Bundled Indic samples",
  "description": "...",
  "task": "sentence summarization",
  "source": "synthetic",
  "languages": ["hi", "bn", "ta", "mr", "te", "en"],
  "splits": ["train", "validation", "test"],
  "local": true,
  "requires_ml": false
}]
```

### `GET /api/v1/datasets/{id}`

Single dataset record.

### `GET /api/v1/datasets/{id}/preview?language=hi&split=test&limit=5`

```json
{
  "dataset": "indic_sample",
  "language": "hi",
  "split": "test",
  "total": 12,
  "rows": [{"input": "...", "target": "..."}]
}
```

`limit` is 1–50. Unknown datasets return 404 with a hint about
`scripts/download_data.py`.

---

## Vocabulary-sharing experiment (Objective 2)

### `GET /api/v1/experiments/vocab-sharing`

Latest tokenizer analysis, or `{"status": "not_run"}`.

### `POST /api/v1/experiments/vocab-sharing/analyze`

```json
{
  "model": "ai4bharat/IndicBARTSS",
  "compare_model": "t5-small",
  "languages": ["hi", "bn", "ta", "en"],
  "texts": null,
  "train_sentencepiece": false,
  "sp_vocab_size": 8000
}
```

Runs tokenizer-level analysis only; no model weights required. Response includes per-model
`vocab_size`, `mean_fertility`, `shared_vocab_index`, per-language rows and
`pairwise_overlap`. Results are persisted to
`artifacts/experiments/vocab_tokenizer_analysis.json`.

`train_sentencepiece: true` additionally trains a small SentencePiece model on the supplied
or bundled text for a vocabulary-size ablation.

### `GET /api/v1/experiments/vocab-sharing/markdown`

The latest analysis rendered as Markdown (the tables in
`docs/results/vocab_tokenizer_analysis.md`).

### Tied vs untied training

Not an HTTP endpoint. Run:

```bash
python -m backend.app.ml.vocab_experiment --config configs/indicbart_ss.yaml --variants tied,untied
```

Results are written to `artifacts/experiments/vocab_experiment.json` and surfaced by the
Experiments page when present.

---

## Training

Requires `torch`, `transformers`, `datasets` and `SUMM_ENABLE_TRAINING_API=true`.

### `GET /api/v1/training/status`

```json
{"enabled": true, "ml_stack_available": false, "jobs": []}
```

### `POST /api/v1/training/jobs`

Body is `TrainingRequest`:

```json
{
  "model_name": "ai4bharat/IndicBARTSS",
  "dataset": "indicnlg",
  "language": "hi",
  "split": "train",
  "validation_split": "validation",
  "num_train_epochs": 1,
  "per_device_train_batch_size": 4,
  "learning_rate": 0.00003,
  "max_train_samples": 2000,
  "max_eval_samples": 200,
  "num_beams": 4,
  "length_penalty": 1.0,
  "tie_word_embeddings": true,
  "fp16": false,
  "seed": 42
}
```

Returns a `TrainingJob`:

```json
{
  "id": "job-20261125-153500-9f2a",
  "status": "running",
  "created_at": "...",
  "started_at": "...",
  "ended_at": null,
  "config": {"...": "..."},
  "returncode": null,
  "log_tail": ["..."],
  "metrics": null,
  "output_dir": "artifacts/training/indicbart-ss"
}
```

`status` is one of `queued`, `running`, `completed`, `failed`, `cancelled`.

### `GET /api/v1/training/jobs`

All jobs for this process, newest first.

### `GET /api/v1/training/jobs/{id}`

Current status plus the tail of the log. Poll every few seconds; the log tail is bounded.

### `POST /api/v1/training/jobs/{id}/cancel`

Terminates the process tree and marks the job `cancelled`. Returns the updated job.

---

## Client examples

Python:

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8000/api/v1", timeout=60) as client:
    health = client.get("/health").json()
    result = client.post("/summarize", json={
        "text": "भारतीय क्रिकेट टीम ने तीसरा एकदिवसीय मैच जीत लिया।",
        "language": "hi",
        "decoding": {"num_beams": 4, "length_penalty": 1.0},
    }).json()
    print(result["summary"], result["model"]["backend"])
```

JavaScript:

```js
const res = await fetch("/api/v1/summarize", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ text, language: "hi", decoding: { num_beams: 4 } }),
});
const data = await res.json();
```

The bundled frontend wraps these calls in `frontend/src/api.js`.
