# Indic Summarization Studio

**Project 19 — Sequence-to-sequence generative summarization for Indic languages**

IndicBART/IndicNLG abstractive summarization with beam search, GNMT length penalty,
Unicode-aware ROUGE, BERTScore, cross-attention inspection, a factual-consistency audit and
a vocabulary-sharing experiment — packaged as a FastAPI backend with a build-free web
frontend, CLIs, Docker and an academic report.

```
Playground ──► FastAPI ──► IndicBART / T5 / extractive
   ▲              │
   │              ├── Unicode ROUGE-1/2/L + BERTScore
   └── JSON       ├── Faithfulness audit (numbers, entities, negation)
                  ├── Vocabulary-sharing analysis
                  └── Training job manager
```

---

## Quick start (no GPU, no model download)

```bash
python -m pip install -r requirements-dev.txt
python -m uvicorn backend.app.main:app --port 8000
```

Open <http://127.0.0.1:8000>.

Without `torch`/`transformers` the service runs a **deterministic extractive demo backend**
and labels every response as such. The UI, evaluation harness, reports and tokenizer
experiments are fully functional in this mode. Nothing pretends to be a neural score.

### With the neural model

```bash
python -m pip install -r requirements-ml.txt
export SUMM_MODEL_BACKEND=auto      # PowerShell: $env:SUMM_MODEL_BACKEND="auto"
python -m uvicorn backend.app.main:app --port 8000
```

The first Indic request downloads `ai4bharat/MultiIndicSentenceSummarizationSS`
(~1 GB). Set `SUMM_HF_LOCAL_FILES_ONLY=true` for fully offline inference from cache.

### Demo walkthrough and screenshots

Run the server, then open the studio at <http://127.0.0.1:8123/#/playground>.

1. **Playground** — press *Load sample*, keep language `Hindi`, press *Summarize*. The
   result panel shows the summary, the backend actually used, ROUGE/BERTScore, the
   faithfulness verdict and the cross-attention tokens. Capture this page as
   `docs/figures/playground.png`.
2. **Evaluation** — open `#/evaluation`, choose dataset `indic_sample`, language `hi`,
   split `test`, limit `6`, press *Run evaluation*. The page lists ROUGE-1/2/L, latency and
   compression, plus a per-example table. Open the persisted Markdown report and capture
   the page as `docs/figures/evaluation.png`.
3. **Vocabulary Sharing** — open `#/experiments` and press *Run tokenizer analysis*. The
   fertility/UNK tables are the measured evidence for Objective 2.
4. **Datasets** — open `#/datasets` to show the corpora, languages and a preview.

The same results are available as JSON:

```bash
curl -s http://127.0.0.1:8123/api/v1/summarize \
  -H "Content-Type: application/json" \
  -d '{"text":"भारतीय क्रिकेट टीम ने तीसरा एकदिवसीय मैच जीत लिया।","language":"hi"}'
```

Screenshots are optional for the report: `docs/report.tex` prints a labelled placeholder
if an image is missing. Build the PDF from `docs/` with pdfLaTeX:

```powershell
cd docs
pdflatex report.tex
pdflatex report.tex
```

### Docker

```bash
docker compose up --build
# CPU-only by default; bake the ML stack with:
#   docker compose build --build-arg INSTALL_ML=true
```

---

## What it does

### 1. Summarize

- IndicBART for 11 Indic languages (`as bn gu hi kn ml mr or pa ta te`) and English.
- T5 path for longer English documents (`configs/t5_cnn.yaml`).
- Extractive baseline and a compare endpoint for side-by-side evaluation.
- Beam search (`num_beams`), GNMT length penalty α, no-repeat n-grams, optional sampling.
- Input formatted exactly as IndicBART expects: `<text> </s> <2xx>`, decoding seeded with
  the `<2yy>` language tag.

### 2. Evaluate

- ROUGE-1/2/L with a **Unicode tokenizer** — required, because `rouge-score`'s default
  tokenizer keeps only `[a-z0-9]` and silently zeroes every Indic summary.
- BERTScore with a multilingual encoder; if unavailable, an explicitly labelled surface
  proxy (`is_proxy=true`), never a fake neural score.
- Dataset evaluation with persisted JSON and Markdown reports, browsable in the UI and via
  the API.

### 3. Audit factual consistency

Every response carries a faithfulness report:

| Check | What it catches |
|---|---|
| Numbers (Arabic + Devanagari digits) | "1,200 cases" when the source says 1,100 |
| Entities | swapped names, places, organisations |
| Content words | unsupported claims |
| Negation | polarity reversal |
| NLI (optional) | entailment, when `SUMM_NLI_ENABLED=true` |

Outputs include a verdict, per-component scores and the exact unsupported spans, so the
audit is actionable rather than a single opaque number.

### 4. Study vocabulary sharing (Objective 2)

- Tokenizer-level: fertility, unknown-token rate and cross-lingual subword overlap for
  IndicBART vs T5, measured on the bundled samples.
- Training-level: tied vs untied embeddings under identical data, seeds and schedule, scored
  with ROUGE and BERTScore.

### 5. Train

`Seq2SeqTrainer` fine-tuning of IndicBARTSS with a YAML config, a CLI, and a web job
manager with live log tail and cancellation.

---

## Project layout

```
backend/app/
  api/routes/        health, system, summarize, evaluate, datasets, experiments, training
  core/              settings, languages, logging, runtime detection
  schemas/           Pydantic v2 contracts
  services/          summarizer, metrics, faithfulness, evaluation, vocab, jobs, datasets
  ml/                training, evaluation and vocab-experiment CLIs
frontend/
  index.html         app shell
  src/               router, api client, utils, styles, six pages
configs/             indicbart_ss, t5_cnn, eval_indic, quickstart_demo
data/samples/        bundled synthetic corpora (committed)
docs/                report, architecture, API, objectives, results
scripts/             download_data, train, evaluate, vocab_experiment, make_sample_data
backend/tests/       50 pytest tests
```

Full detail: [docs/architecture.md](docs/architecture.md).

---

## API at a glance

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/health` | liveness + dependency status |
| GET | `/api/v1/meta` | objectives, languages, features |
| POST | `/api/v1/summarize` | summarize text |
| POST | `/api/v1/summarize/batch` | up to 16 inputs |
| POST | `/api/v1/summarize/compare` | extractive vs abstractive |
| POST | `/api/v1/evaluate` | score summary pairs |
| POST | `/api/v1/evaluate/dataset` | generate + score a split |
| GET | `/api/v1/evaluations/{id}` | report JSON |
| GET | `/api/v1/evaluations/{id}/markdown` | report Markdown |
| GET | `/api/v1/datasets` | dataset catalog |
| GET | `/api/v1/datasets/{id}/preview` | source/reference rows |
| POST | `/api/v1/experiments/vocab-sharing/analyze` | tokenizer analysis |
| POST | `/api/v1/training/jobs` | launch fine-tuning |
| GET | `/api/v1/training/jobs/{id}` | job status + log tail |

Swagger UI at `/api/docs`. Full reference: [docs/api.md](docs/api.md).

```bash
curl -s http://127.0.0.1:8000/api/v1/summarize \
  -H "Content-Type: application/json" \
  -d '{"text":"भारतीय क्रिकेट टीम ने तीसरा एकदिवसीय मैच जीत लिया।","language":"hi"}'
```

---

## Training and experiments

```bash
# Fine-tune on the bundled synthetic data (pipeline smoke test)
python -m backend.app.ml.train --config configs/quickstart_demo.yaml

# Fine-tune on real IndicNLG Hindi data (download first)
python scripts/download_data.py --dataset indicnlg --language hi
python -m backend.app.ml.train --config configs/indicbart_ss.yaml

# Evaluate the real checkpoint
python -m backend.app.ml.evaluate --config configs/eval_indic.yaml --backend indicbart

# Tied vs untied embeddings
python -m backend.app.ml.vocab_experiment --config configs/indicbart_ss.yaml --variants tied,untied
```

Override any config key from the CLI:

```bash
python -m backend.app.ml.train --config configs/indicbart_ss.yaml \
  --set num_train_epochs=3 --set language=ta --set fp16=true
```

---

## Evidence and honest reporting

| Claim | Source |
|---|---|
| Per-language ROUGE of the released checkpoint | Model card, cited in [report §7.1](docs/report.md#71-published-benchmark-scores) |
| Tokenizer fertility / UNK / overlap | Measured locally, [results](docs/results/vocab_tokenizer_analysis.md) |
| Demo evaluation (ROUGE 36.05 / 18.24 / 31.75) | Mock backend smoke test, **not** IndicBART quality |
| Tied-vs-untied ROUGE delta | Harness ready; requires a GPU run — not fabricated |
| Neural BERTScore, neural attention | Require `requirements-ml.txt` |

The API enforces the same discipline: fallbacks set `is_proxy`, `backend` and `warnings`,
and the UI renders them in a warning style.

---

## Tests and quality

```bash
python -m pytest            # 48 passed
python -m ruff check backend scripts
```

Tests cover the API contract, model selection and fallbacks, Unicode ROUGE, faithfulness
(including Devanagari numerals), dataset loaders, job lifecycle and vocabulary analysis.
CI runs on a CPU-only runner with `SUMM_MODEL_BACKEND=mock`.

---

## Documentation

- [docs/report.md](docs/report.md) — academic report: extractive vs abstractive, attention
  and cross-attention, beam search and length penalty, ROUGE/BERTScore, results tables,
  vocabulary sharing, hallucination risk, limitations, references.
- [docs/architecture.md](docs/architecture.md) — internals, request flows, configuration,
  persistence, failure modes, deployment.
- [docs/api.md](docs/api.md) — endpoint reference with examples.
- [docs/objectives.md](docs/objectives.md) — requirement traceability and verification.
- `docs/results/` — measured tokenizer analysis and a reproducible demo evaluation.

---

## Limitations

- IndicSentenceSummarization is sentence-level news headline data; long documents exceed the
  released checkpoint's training distribution (use the T5 path).
- ROUGE is a similarity metric, not a truth metric. See the faithfulness audit.
- Entity/negation checks are lexical heuristics; code-mixed and transliterated text can
  evade them.
- No human evaluation was conducted.
- Dataset licence is **CC BY-NC 4.0** (non-commercial research); the model is MIT.

---

## Provenance

This project began from
[Mohamed-Kenawy/Text_Summarization_pipeline](https://github.com/Mohamed-Kenawy/Text_Summarization_pipeline),
a notebook that fine-tuned `t5-small` on CNN/DailyMail. The original notebook is preserved
in [`notebooks/Text Summarization.ipynb`](notebooks/Text%20Summarization.ipynb) for
provenance; its T5/CNN-DailyMail path is retained as the English document backend.

## Citation

```bibtex
@inproceedings{Kumar2022IndicNLGSM,
  title={IndicNLG Suite: Multilingual Datasets for Diverse NLG Tasks in Indic Languages},
  author={Aman Kumar and Himani Shrotriya and Prachi Sahu and Raj Dabre and Ratish Puduppully
          and Anoop Kunchukuttan and Amogh Mishra and Mitesh M. Khapra and Pratyush Kumar},
  year={2022},
  url={https://arxiv.org/abs/2203.05437}
}

@inproceedings{dabre2022indicbart,
  title={IndicBART: A Pre-trained Model for Indic Natural Language Generation},
  author={Dabre, Raj and Shrotriya, Himani and Kunchukuttan, Anoop and Puduppully, Ratish
          and Khapra, Mitesh M. and Kumar, Pratyush},
  booktitle={Findings of ACL 2022},
  year={2022}
}
```
