# Objectives and requirements traceability

This document maps every requirement of Project 19 to a concrete implementation, a way to
verify it, and the place where it is discussed academically. Use it as a review checklist.

Legend: **✅ implemented** · **🧪 verified in this environment** · **⏳ requires the ML stack
or GPU to produce numbers**

---

## 1. Original notebook → full project

| Requirement | Status | Where |
|---|---|---|
| Clone the reference repository | ✅ | original notebook preserved in `notebooks/Text Summarization.ipynb`; provenance in `README.md` |
| Convert the notebook into a project | ✅ | `backend/`, `frontend/`, `configs/`, `scripts/`, `docs/`, Docker, CI |
| Frontend/backend separation | ✅ | FastAPI JSON API + static SPA in `frontend/` |
| Reproducible setup | 🧪 | `requirements*.txt`, `pyproject.toml`, `Makefile`, `Dockerfile`, CI workflow |
| Tests and lint | 🧪 | 48 pytest tests pass; `ruff check backend scripts` passes |

Verification:

```bash
python -m pytest
python -m ruff check backend scripts
python -m uvicorn backend.app.main:app --port 8000
```

---

## 2. Objective 1 — sequence-to-sequence model

**Requirement:** fine-tune a seq2seq model for abstractive summarization.

| Item | Implementation |
|---|---|
| Base model | `ai4bharat/IndicBARTSS` (`SUMM_INDIC_BASE_MODEL`) |
| Fine-tuned checkpoint | `ai4bharat/MultiIndicSentenceSummarizationSS` (`SUMM_INDIC_MODEL`) |
| Dataset | `ai4bharat/IndicSentenceSummarization`, 11 languages, `input`/`target` |
| Training loop | `backend/app/ml/train.py` with `Seq2SeqTrainer` |
| Config | `configs/indicbart_ss.yaml` |
| API | `POST /api/v1/training/jobs` |
| UI | `#/training` |
| CLI | `python -m backend.app.ml.train --config configs/indicbart_ss.yaml` |

Implementation details that matter:

- Source format `<text> </s> <2xx>`, `add_special_tokens=False`.
- `decoder_start_token_id` is the target language tag `<2yy>`.
- Native-script `SS` variant, so no Devanagari transliteration round-trip.
- Tied embeddings by default; untied variant available for the Objective 2 experiment.
- Best checkpoint selected on validation loss with early stopping.
- Training jobs run as subprocesses with logs streamed to the UI.

**Status:** ✅ code complete · ⏳ fine-tuning numbers require `requirements-ml.txt` and a GPU
(or a long CPU run).

---

## 3. Encoder–decoder attention and cross-attention

**Requirement:** explain and expose attention, especially encoder–decoder cross-attention.

| Item | Implementation |
|---|---|
| Theory | `docs/report.md` §2.2, with equations for self-, masked self- and cross-attention |
| Attention extraction | `backend/app/services/attention.py` |
| Model integration | `HFSummarizer.generate(..., return_attention=True)`; decoder attentions aggregated across layers/heads |
| API | `return_attention: true` on `POST /api/v1/summarize` |
| UI | attention bars + top source spans in the playground |
| Fallback | lexical attention when running the mock backend, clearly labelled |

`AttentionReport` contains `available`, `method`, per-token weights and `top_spans`.
The UI shows which source tokens received the most cross-attention mass for the generated
summary. This makes the "the model looked at the wrong sentence" failure mode visible.

**Status:** ✅ code complete · 🧪 lexical fallback verified · ⏳ neural attention requires
the HF stack.

---

## 4. Beam search and length penalty

**Requirement:** implement beam search with a length penalty.

| Item | Implementation |
|---|---|
| Beam search | `num_beams` (default 4, range 1–10) forwarded to `generate` |
| Length penalty | GNMT α, default 1.0, range 0–4 |
| Repetition control | `no_repeat_ngram_size` (default 3), `repetition_penalty` |
| Sampling | optional `do_sample`, `temperature`, `top_p`, `top_k` |
| API/UI | `DecodingParams` schema; sliders in the playground |
| Theory | `docs/report.md` §5, with the scoring equation |

Behaviour:

- `num_beams=1` degenerates to greedy decoding.
- `α > 1` favours longer summaries, `α < 1` shorter ones.
- `do_sample=true` is for exploration only; evaluation uses deterministic beam search.

**Status:** ✅ implemented and exposed end to end · ⏳ real beam-search output needs the
neural checkpoint (the mock backend does not decode).

---

## 5. Objective 2 — vocabulary sharing

**Requirement:** measure the impact of vocabulary sharing on generation quality.

Two levels of evidence:

### 5.1 Tokenizer level (runs on CPU, verified)

| Item | Implementation |
|---|---|
| Fertility, UNK rate, coverage | `backend/app/services/vocab_experiment.py` |
| Cross-language overlap | pairwise Jaccard of non-UNK token-id sets |
| API | `POST /api/v1/experiments/vocab-sharing/analyze` |
| UI | `#/experiments` — model cards, per-language table, overlap matrix |
| Report | `docs/results/vocab_tokenizer_analysis.md` |

Measured result: IndicBART has 0% UNK and fertility 1.17–1.73 on hi/bn/ta/en; `t5-small`
has 45–50% UNK on the Indic languages and fertility 2.01–2.11.

### 5.2 Training level (requires GPU)

| Item | Implementation |
|---|---|
| Tied vs untied runs | `backend/app/ml/vocab_experiment.py` |
| Identical seeds/data/schedule | enforced by the CLI config |
| Metrics | ROUGE-1/2/L + BERTScore on the same test split |
| Output | `artifacts/experiments/vocab_experiment.json` |
| UI | tied/untied comparison cards |

```bash
python -m backend.app.ml.vocab_experiment \
  --config configs/indicbart_ss.yaml --variants tied,untied
```

**Status:** ✅ harness complete · ⏳ deltas must be produced by an actual run; none are
fabricated.

**Academic discussion:** `docs/report.md` §8 — parameter sharing, transfer, negative
interference, why surface Jaccard is a weak proxy for semantic sharing, and what the
experiment can and cannot show.

---

## 6. Objective 3 — factual consistency

**Requirement:** ensure the summary is faithful to the source.

| Check | Implementation | Weight |
|---|---|---:|
| Numbers (Arabic + Devanagari digits) | `faithfulness.py` | 0.35 |
| Entities / proper nouns | `faithfulness.py` | 0.25 |
| Content-word support | `faithfulness.py` + stop-word lists | 0.25 |
| Negation polarity | `faithfulness.py` | 0.15 |
| NLI entailment (optional) | `services/nli.py`, `SUMM_NLI_ENABLED` | blended |

Outputs per request:

- scalar `score` and `verdict` (`faithful`, `mostly_faithful`, `risky`, `unsupported`);
- `unsupported_numbers`, `unsupported_entities`, `unsupported_terms`;
- `negation_mismatch`;
- per-sentence `sentence_support` with the specific unsupported items;
- `notes` explaining limitations.

UI: the playground renders the verdict, component bars and highlighted unsupported spans.
The evaluation report aggregates the faithfulness score per example.

**Status:** ✅ implemented · 🧪 unit-tested including Devanagari numerals · ⏳ NLI variant
requires the model download.

**Academic discussion:** `docs/report.md` §9 — hallucination taxonomy, why ROUGE misses it,
metric design, thresholds and limitations.

---

## 7. ROUGE and BERTScore evaluation

**Requirement:** ROUGE-1/2/L and BERTScore, with comprehensive tables.

| Item | Implementation |
|---|---|
| ROUGE | `backend/app/services/metrics.py`, Unicode-aware tokenizer |
| BERTScore | optional `bert-score`; labelled surface proxy otherwise |
| Multi-reference | supported |
| Dataset evaluation | `POST /api/v1/evaluate/dataset` |
| Pair evaluation | `POST /api/v1/evaluate` |
| Persistence | JSON + Markdown in `artifacts/evaluations/` |
| UI | `#/evaluation` — aggregate cards, per-example table, report browser |
| Published table | `docs/report.md` §7.1 (11 languages, cited) |
| Demo table | `docs/results/demo_eval_indic_sample.md` (mock backend, labelled) |

**Status:** ✅ implemented · 🧪 Unicode ROUGE and proxy labelling verified · ⏳ neural
BERTScore requires `bert-score` + `torch`.

**Academic discussion:** `docs/report.md` §6 — ROUGE equations, the ASCII-tokenizer bug,
BERTScore equations and its limitations.

---

## 8. Academic report

| Required topic | Section |
|---|---|
| Extractive vs abstractive | §2.1, with comparison table |
| Attention and cross-attention | §2.2, with equations |
| Beam search and length penalty | §5.1–5.2, with equations |
| ROUGE-1/2/L | §6.1, with precision/recall/F definitions |
| BERTScore | §6.3 |
| Comprehensive ROUGE tables | §7.1 (published, 11 languages), §7.2 (demo), §7.3 (comparison) |
| Vocabulary sharing | §8 |
| Factual consistency / hallucination risk | §9 |
| Limitations and ethics | §11 |
| References | 12 entries |

File: `docs/report.md`. Also served at `/docs/report.md` when the app is running.

---

## 9. Frontend and backend

| Requirement | Status | Evidence |
|---|---|---|
| Separate frontend | ✅ | `frontend/` — no build step, ES modules |
| Separate backend | ✅ | `backend/app/` — FastAPI |
| Summarization playground | ✅ | `#/playground` |
| Decoding controls | ✅ | beam width, α, n-gram blocking, lengths |
| Metrics display | ✅ | ROUGE/BERTScore cards |
| Faithfulness display | ✅ | verdict, components, unsupported spans |
| Attention display | ✅ | token bars, top spans |
| Dataset browser | ✅ | `#/datasets` |
| Evaluation runner + reports | ✅ | `#/evaluation` |
| Vocabulary experiments | ✅ | `#/experiments` |
| Training monitor | ✅ | `#/training` |
| Project/objectives page | ✅ | `#/about` |
| Health/runtime badge | ✅ | sidebar footer |
| Responsive layout | ✅ | breakpoints at 1080/840/560 px |
| Graceful fallbacks surfaced | ✅ | warnings, `is_proxy`, backend labels |

---

## 10. Operations

| Requirement | Status | Where |
|---|---|---|
| Environment configuration | ✅ | `.env.example`, `SUMM_*` |
| Docker image | ✅ | `Dockerfile` (`INSTALL_ML` build arg) |
| Compose stack | ✅ | `docker-compose.yml` |
| CI | ✅ | `.github/workflows/ci.yml` |
| Make targets | ✅ | `Makefile` |
| Logging | ✅ | UTF-8-safe structured console logs |
| Data download | ✅ | `scripts/download_data.py` |
| Sample data | ✅ | `data/samples/` (synthetic, labelled) |
| Documentation | ✅ | `README.md`, `docs/*` |

---

## 11. What is not done (and why)

1. **Neural fine-tuning was not executed here.** No GPU and no `torch` in the target
   environment. The training code, config, API, job manager and UI are complete; running
   them produces the numbers.
2. **Tied-vs-untied ROUGE deltas are not reported.** Fabricating them would invalidate the
   experiment. The harness and UI are ready.
3. **No human evaluation.** Automatic metrics cannot substitute for adequacy/fluency
   judgements; this is stated as future work.
4. **NLI factual checking is off by default.** It needs a multi-GB model download; the
   deterministic audit always runs.
5. **Document-level Indic summarization is out of scope.** The released checkpoint is
   sentence-level; English documents use the T5 path.

Being explicit about these boundaries is part of the deliverable: the project reports what
it measured, labels what it estimated, and does not present a fallback as a neural result.
