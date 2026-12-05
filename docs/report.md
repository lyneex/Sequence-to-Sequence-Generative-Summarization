# Project 19 — Abstractive Summarization with IndicBART

**Sequence-to-sequence summarization with beam search, ROUGE/BERTScore evaluation,
vocabulary-sharing analysis and factual-consistency auditing**

Technical report · Indic Summarization Studio v1.0.0 · November 2026

---

## Abstract

This project turns a notebook that fine-tuned `t5-small` on CNN/DailyMail into a
reproducible, end-to-end summarization system for Indic languages. The core model is
**IndicBART**, a multilingual encoder–decoder pre-trained on eleven Indic languages and
English, fine-tuned on the IndicNLG **MultiIndicSentenceSummarizationSS** checkpoint and
served behind a FastAPI backend with a dependency-free web frontend.

The system implements (i) abstractive generation with beam search, GNMT length penalty
and no-repeat n-gram blocking; (ii) evaluation with ROUGE-1/2/L using a Unicode-aware
tokenizer plus BERTScore; (iii) a quantitative study of **vocabulary sharing** through
tokenizer fertility, unknown-token rate and cross-lingual subword overlap, together with
a tied-vs-untied embedding fine-tuning protocol; and (iv) a **factual-consistency audit**
that flags numbers, entities and negations in a generated summary that the source does
not support.

We report the published test-set scores of the released checkpoint (ROUGE-1 between 47.05
and 77.06 across languages), document a reproducible mock-mode evaluation pipeline, and
discuss why n-gram metrics cannot detect hallucination. All numbers produced by this
repository are labelled as either *published* (quoted from the model card), *measured
with the neural model* (only when `requirements-ml.txt` is installed) or *smoke-test*
(deterministic mock backend). No score is silently invented.

---

## 1. Introduction

### 1.1 Problem statement

Given a source sentence or document *x*, produce a short target *y* that preserves the
salient information of *x* while being fluent and non-redundant:

$$
\hat{y} = \arg\max_{y} \; P_\theta(y \mid x)
$$

For a sentence-summarization corpus the source is one or two sentences and the target is a
headline-like compression. For a document corpus (CNN/DailyMail) the source is a long
article and the target is a multi-sentence highlight block.

Two families of approaches exist. **Extractive** summarization selects spans from the
source; **abstractive** summarization generates new tokens, which may paraphrase, compress
or reorder. This project implements abstractive generation and keeps an extractive baseline
for comparison, because the contrast makes the failure modes of each approach measurable.

### 1.2 Objectives

| # | Objective | Where it is implemented |
|---|---|---|
| 1 | Fine-tune a sequence-to-sequence model for Indic summarization | `backend/app/ml/train.py`, training UI/API, `configs/indicbart_ss.yaml` |
| 2 | Measure the impact of vocabulary sharing on generation quality | `backend/app/services/vocab_experiment.py`, `backend/app/ml/vocab_experiment.py`, Experiments page |
| 3 | Ensure factual consistency between source and summary | `backend/app/services/faithfulness.py`, `return_faithfulness` on every request |
| 4 | Validate quality with ROUGE and BERTScore | `backend/app/services/metrics.py`, evaluation API, Evaluation page |

### 1.3 Contributions

1. A production-shaped **FastAPI service** exposing single, batch and comparative
   summarization, dataset preview, offline evaluation, persisted reports and a training
   job manager.
2. A **dependency-free single-page frontend** (vanilla ES modules) with six pages:
   playground, evaluation, experiments, training, datasets and about.
3. A **Unicode-safe ROUGE implementation**. The upstream `rouge-score` tokenizer keeps only
   `[a-z0-9]`, which erases Devanagari, Bengali, Tamil and every other Indic script.
   Ignoring this produces a ROUGE of exactly 0 for correct Indic summaries — a silent,
   catastrophic evaluation bug.
4. A deterministic **factual-consistency audit** that works without any extra model, plus
   an optional multilingual NLI entailment check.
5. A **vocabulary-sharing experiment harness** that separates tokenizer-level evidence
   (fertility, UNK rate, Jaccard overlap) from training-level evidence (tied vs untied
   embeddings under identical seeds).

---

## 2. Background

### 2.1 Extractive versus abstractive summarization

| Property | Extractive | Abstractive |
|---|---|---|
| Output units | copied source spans | newly generated tokens |
| Faithfulness | high by construction (verbatim) | not guaranteed |
| Fluency | can be disjointed if spans are stitched | usually higher if the model is good |
| Compression | limited by sentence granularity | arbitrary |
| Typical failure | redundant or incoherent selection | hallucination, omission, entity swap |
| Training signal | sentence scoring / RL | maximum likelihood |

Extractive methods score sentences with features such as position, TF-IDF, centrality or
graph connectivity (TextRank) and then select a non-redundant subset. Our
`ExtractiveSummarizer` uses a lexical-chain score with positional prior and a redundancy
penalty, and optionally compresses each selected sentence by dropping low-information
clauses. It is used as (a) a baseline in the compare endpoint and (b) the deterministic
fallback when the neural stack is unavailable.

Abstractive models learn $P_\theta(y \mid x)$ directly. Because the decoder can emit any
token, the model can produce a summary that is fluent but unsupported by the source. This
is the **hallucination** problem addressed in Section 8.

### 2.2 Encoder–decoder Transformers and attention

IndicBART follows the BART architecture: a bidirectional encoder and an autoregressive
decoder, both stacks of Transformer blocks.

**Encoder self-attention.** For layer input $H$, queries, keys and values are linear
projections $Q = HW_Q$, $K = HW_K$, $V = HW_V$ and

$$
\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M_{\text{enc}}\right)V
$$

where $M_{\text{enc}}$ masks padding only: every source token can attend to every other
source token. Each block also contains a position-wise feed-forward network and residual
connections with layer normalisation.

**Decoder masked self-attention.** The decoder applies the same operation with a causal
mask $M_{\text{causal}}$, so position $t$ can only attend to positions $\le t$. This keeps
generation autoregressive and prevents the model from reading the answer during training.

**Cross-attention.** This is the component that makes summarization possible. The decoder
queries the encoder:

$$
Q = H_{\text{dec}} W_Q,\qquad K = H_{\text{enc}} W_K,\qquad V = H_{\text{enc}} W_V
$$

$$
\mathrm{CrossAttn}(H_{\text{dec}}, H_{\text{enc}})
= \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

Each decoder layer therefore has three sub-layers: masked self-attention, cross-attention,
and feed-forward. The cross-attention distribution is a soft alignment from each generated
token to source tokens. It is the natural place to audit *what the model looked at* when it
wrote a number or an entity.

IndicBART is deliberately compact: **6 encoder and 6 decoder layers**, `d_model` 1024,
16 attention heads and a 64,015-entry SentencePiece vocabulary. That keeps inference cheap
compared with mBART or mT5-base — an explicit design goal of the original work, which shows
that a model focused on related languages can be competitive with much larger pre-trained
models.

**Language control.** IndicBART conditions on language tags. Input is formatted as

```
<source sentence> </s> <2xx>
```

and decoding starts from the target-language tag `<2yy>`, which is passed as
`decoder_start_token_id`. For same-language summarization `xx == yy`. The `SS` variant uses
each language's **native script**; the non-`SS` variant transliterates to Devanagari and
must be mapped back, which we avoid.

### 2.3 Why a multilingual model for Indic summarization

Indic sentence summarization corpora are small and unevenly distributed — Hindi has 78,876
training rows while Malayalam has 2,855 (Section 3). A monolingual model per language would
overfit the smaller languages. A shared subword vocabulary and shared parameters allow
transfer between related languages and scripts. The cost is a larger softmax and possible
negative interference, which is exactly what Objective 2 measures.

---

## 3. Data

### 3.1 IndicSentenceSummarization (IndicNLG Suite)

The dataset pairs one or two source sentences with a headline-style summary. It is a
modified subset of IndicHeadlineGeneration. Total size is 431K examples across eleven
languages.

| Language | Code | Train | Dev | Test |
|---|---|---:|---:|---:|
| Assamese | as | 10,812 | 5,232 | 5,452 |
| Bengali | bn | 17,035 | 2,355 | 2,384 |
| Gujarati | gu | 54,788 | 8,720 | 8,460 |
| Hindi | hi | 78,876 | 16,935 | 16,835 |
| Kannada | kn | 61,220 | 9,024 | 1,485 |
| Malayalam | ml | 2,855 | 1,520 | 1,580 |
| Marathi | mr | 27,066 | 3,249 | 3,309 |
| Odia | or | 12,065 | 1,539 | 1,440 |
| Punjabi | pa | 31,630 | 4,004 | 3,967 |
| Tamil | ta | 23,098 | 2,874 | 2,948 |
| Telugu | te | 7,119 | 878 | 862 |

Fields: `id`, `input` (source), `target` (summary), `url` (provenance). Splits are
`train`, `validation`, `test`. Licence: CC BY-NC 4.0, research use only.

Observation: the dev/test splits of Assamese and Hindi are unusually large relative to
their training sets. This affects variance of per-language estimates: a 500-example Hindi
sample is far more stable than a 500-example Malayalam sample drawn from a 1,580-row test
set.

### 3.2 CNN/DailyMail (English document path)

The original notebook used the Kaggle CNN/DailyMail release with `article` and `highlights`
columns. This repository preserves that path through `t5-small` and
`configs/t5_cnn.yaml`; the corpus is never committed. The English path exists so the same
backend can summarize long documents, not just single sentences.

### 3.3 Bundled synthetic samples

To make the project runnable offline, `scripts/make_sample_data.py` generates small
synthetic corpora in `data/samples/` for `hi`, `bn`, `ta`, `mr`, `te` and `en`. They are
clearly synthetic and must never be used to claim model quality. Their purpose is to
exercise every code path — dataset preview, evaluation, report rendering, charts — without
a network connection or a GPU.

---

## 4. Model and training

### 4.1 Checkpoints

| Role | Checkpoint | Notes |
|---|---|---|
| Inference (Indic) | `ai4bharat/MultiIndicSentenceSummarizationSS` | already fine-tuned on the 11 languages |
| Fine-tuning base | `ai4bharat/IndicBARTSS` | pre-trained only; used by `configs/indicbart_ss.yaml` |
| English path | `t5-small` (or any T5 checkpoint) | `summarize: ` prefix, document-level |
| Fallbacks | `mock`, `extractive` | no neural dependencies |

The distinction matters: inference defaults to the **fine-tuned** checkpoint because it
produces usable summaries out of the box. Training starts from the **base** checkpoint.

### 4.2 Fine-tuning configuration

`configs/indicbart_ss.yaml` defines the default run:

- maximum source length 512, maximum target length 128 (sentence data is far shorter;
  the limit only matters for document-style inputs);
- learning rate 3e-5, weight decay 0.01, linear schedule with 5% warm-up;
- per-device batch size 4, gradient accumulation 1 (increase accumulation for the full
  corpus);
- one epoch by default, early-stopping patience 1, best checkpoint by validation loss;
- beam width 4, length penalty 1.0, no-repeat trigram blocking at evaluation;
- `fp16: false` by default, so the same config runs on CPU (enable on CUDA);
- tied input/output embeddings (`tie_word_embeddings: true`), with the untied variant
  initialised from the encoder for the Objective 2 experiment.

The training entry point is `python -m backend.app.ml.train --config configs/indicbart_ss.yaml`.
It uses Hugging Face `Seq2SeqTrainer`, computes ROUGE during evaluation with the same
Unicode-aware tokenizer used at inference, and writes checkpoints under `artifacts/`.

The training API (`POST /api/v1/training/jobs`) launches the same script as a subprocess so
the web UI can start, monitor and cancel runs without blocking the server. It is disabled
by default in production (`SUMM_ENABLE_TRAINING_API=false`) because arbitrary job launch is
not something a public deployment should expose.

### 4.3 Input formatting and special tokens

1. Normalise Unicode (NFC), strip control characters, collapse whitespace.
2. Append `</s> <2xx>` to the source.
3. Tokenise with `add_special_tokens=False` — the tags are already literal text.
4. Generate with `decoder_start_token_id = id("<2yy>")`, `pad_token_id`, `eos_token_id`
   and `bos_token_id` resolved through `_convert_token_to_id_with_added_voc`.
5. Decode with `skip_special_tokens=True` and `clean_up_tokenization_spaces=False`.

Getting any of these wrong produces the classic symptoms: empty output, output in the
wrong script, or the language tag leaking into the summary.

---

## 5. Decoding

### 5.1 Greedy versus beam search

Greedy decoding picks $\arg\max_w P(w \mid y_{<t}, x)$ at every step. It is fast but
myopic: a locally likely token can make the rest of the sentence unlikely.

Beam search keeps the $k$ highest-scoring prefixes. At each step it expands every live
hypothesis by the vocabulary, scores the union, and retains the best $k$:

$$
\mathcal{B}_t = \operatorname{top\text{-}k}_{\,y_{1:t}} \; \sum_{i=1}^{t} \log P_\theta(y_i \mid y_{<i}, x)
$$

A hypothesis is complete when it emits `</s>`; it moves to a finished set and the beam
continues until $k$ complete hypotheses exist or `max_length` is reached. The final output
is the highest-scoring complete hypothesis.

Complexity is $O(k \cdot |V| \cdot L)$ per step versus $O(|V| \cdot L)$ for greedy. With
$k=4$ this is a small, predictable cost and a consistent quality gain on summarization.

### 5.2 Length penalty

Raw log-probability sums favour short outputs, because every extra token multiplies in a
probability below 1. Summaries then collapse to a few safe words. The GNMT length penalty
normalises by length:

$$
\mathrm{score}(y) = \frac{\log P_\theta(y \mid x)}{\mathrm{lp}(y)},
\qquad
\mathrm{lp}(y) = \left(\frac{5 + |y|}{6}\right)^{\alpha}
$$

- $\alpha = 0$: no penalty (pure average log-probability).
- $\alpha = 1$: standard GNMT behaviour; removes most length bias.
- $\alpha > 1$: favours longer summaries.
- $\alpha < 1$: favours shorter summaries.

The released IndicBART sentence-summarization example uses `num_beams=5`,
`length_penalty=0.8`, `max_length=20`, which is short even for a headline-style target. Our
defaults expose $\alpha$ in the UI (0–4, default 1.0) and cap `max_length` at 128 tokens so
document summaries are not truncated.

### 5.3 Repetition control

Two mechanisms are exposed:

- **No-repeat n-gram blocking** (`no_repeat_ngram_size`, default 3): a token that would
  complete an already-seen trigram has its logit set to $-\infty$.
- **Repetition penalty** (default 1.0, i.e. off): divides the logits of previously generated
  tokens by a factor $>1$.

Trigram blocking is the safer default. Aggressive repetition penalties can distort Indic
morphology, where repeated suffixes are normal.

### 5.4 Sampling (optional)

When `do_sample=true`, the backend switches to nucleus/top-k sampling with temperature.
This is exposed for exploration, not for evaluation: sampled summaries are not comparable
across runs because the decoding distribution changes every call. All reported ROUGE
numbers use deterministic beam search.

---

## 6. Evaluation methodology

### 6.1 ROUGE

ROUGE measures n-gram overlap against one or more references. For a candidate $c$ and
reference $r$:

$$
R_{\text{ngram}} = \frac{\sum_{g \in \mathrm{ngrams}(r)} \min\big(\mathrm{count}_c(g), \mathrm{count}_r(g)\big)}{\sum_{g \in \mathrm{ngrams}(r)} \mathrm{count}_r(g)}
$$

$$
P_{\text{ngram}} = \frac{\sum_{g \in \mathrm{ngrams}(c)} \min\big(\mathrm{count}_c(g), \mathrm{count}_r(g)\big)}{\sum_{g \in \mathrm{ngrams}(c)} \mathrm{count}_c(g)}
$$

$$
F_{\text{ngram}} = \frac{(1+\beta^2)\,P\,R}{R + \beta^2 P},
\qquad \beta = 1 \text{ (harmonic mean)}
$$

- **ROUGE-1** uses unigrams and measures content overlap.
- **ROUGE-2** uses bigrams and measures local fluency and phrase reuse.
- **ROUGE-L** uses the longest common subsequence and captures ordering without requiring
  contiguity.

Reported values are multiplied by 100.

### 6.2 The Unicode tokenizer bug

`rouge_score.tokenize` applies the regular expression `[a-z0-9]+` and lowercases the input.
For English this is reasonable. For Indic text it deletes every token, so both candidate and
reference become empty and ROUGE is reported as 0 — or, depending on the implementation,
the scorer raises or returns `nan`.

This repository replaces the tokenizer with a Unicode-aware regex over letters, marks,
digits and combining characters, and normalises with NFC. Devanagari vowel signs and
Bengali/Tamil combining marks are therefore kept attached to their base characters. We
verified the behaviour on the bundled Hindi samples: the mock backend scores ROUGE-1 ≈ 36
rather than 0, and the difference between the two tokenizers is reproducible in
`docs/results/vocab_tokenizer_analysis.md` (fertility and UNK rate).

Implication for the literature: any Hindi/Tamil/Bengali ROUGE number produced with an
ASCII-only tokenizer is invalid, and comparing such numbers across papers is unsafe. This is
one reason the published IndicNLG benchmark uses language-aware tokenisation.

### 6.3 BERTScore

BERTScore embeds candidate and reference tokens with a contextual encoder and computes
greedy cosine matching:

$$
P = \frac{1}{|c|}\sum_{t \in c} \max_{u \in r} \cos(\mathbf{h}_t, \mathbf{h}_u),
\qquad
R = \frac{1}{|r|}\sum_{u \in r} \max_{t \in c} \cos(\mathbf{h}_u, \mathbf{h}_t),
\qquad
F = \frac{2PR}{P+R}
$$

BERTScore rewards paraphrase and word order variation that ROUGE penalises. For Indic it
requires a multilingual encoder; the default is `bert-base-multilingual-cased`, configurable
through `SUMM_BERTSCORE_MODEL`.

**Graceful degradation.** If `bert-score` or `torch` is missing, the service returns an
explicit *surface proxy* based on token overlap and length ratio, with `is_proxy=true` and a
human-readable note. It never labels the proxy as BERTScore. The UI renders it in a warning
style. A metric that silently changes meaning is worse than a missing metric.

### 6.4 Human and model-based faithfulness

ROUGE and BERTScore measure similarity to a reference, not truth. A summary can score well
while stating a number that appears nowhere in the source, or while reversing a negation.
Section 8 describes the additional audit.

---

## 7. Results

### 7.1 Published benchmark scores

The following numbers are quoted from the `MultiIndicSentenceSummarizationSS` model card
(Kumar et al., 2022), evaluated on the official test splits. They are **not** produced by
this repository and should be cited as published results.

| Language | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|
| Assamese (as) | 63.56 | 49.90 | 62.57 |
| Bengali (bn) | 52.52 | 36.15 | 50.60 |
| Gujarati (gu) | 47.69 | 29.77 | 45.61 |
| Hindi (hi) | 50.43 | 28.13 | 45.15 |
| Kannada (kn) | 77.06 | 69.36 | 76.33 |
| Malayalam (ml) | 65.00 | 51.99 | 63.76 |
| Marathi (mr) | 47.05 | 25.97 | 45.52 |
| Odia (or) | 50.96 | 30.32 | 49.23 |
| Punjabi (pa) | 54.95 | 36.26 | 51.26 |
| Tamil (ta) | 58.52 | 38.36 | 56.49 |
| Telugu (te) | 53.75 | 35.17 | 52.66 |

Reading the table:

- **Kannada is an outlier (77.06/69.36).** Its test set is the smallest (1,485) and the
  task is headline generation, where surface copying is often a strong strategy. High ROUGE
  here does not imply equally strong abstractive behaviour.
- **Bengali, Tamil and Telugu** have the strongest ROUGE-2 relative to ROUGE-1 (0.69, 0.66,
  0.65), indicating that the model reproduces conventional multiword phrases, not just
  isolated content words. Hindi and Marathi have the lowest ratios (0.56, 0.55), consistent
  with more morphological variation between source and headline.
- **Marathi (47.05)** is the weakest language. Its training set is mid-sized (27k), so the
  gap is more likely domain/orthography mismatch than data scarcity alone.

These scores are sentence-level headline generation. They are not comparable to
CNN/DailyMail document summarization numbers (typically ROUGE-1 in the low 40s for strong
models), because the inputs, outputs and reference style differ.

### 7.2 Reproducible smoke test (mock backend)

To validate the entire pipeline without a GPU, we ran the evaluation CLI on the bundled
Hindi sample with the deterministic mock backend:

```
python -m backend.app.ml.evaluate --config configs/quickstart_demo.yaml \
    --backend mock --dataset indic_sample --language hi --split test --limit 6
```

| Metric | Score |
|---|---:|
| ROUGE-1 (F1) | 36.05 |
| ROUGE-2 (F1) | 18.24 |
| ROUGE-L (F1) | 31.75 |
| Faithfulness | 100.00 |
| Avg latency | 1.58 ms |
| Avg compression ratio | 0.472 |

**These numbers characterise the harness, not IndicBART.** The mock backend is an
extractive compressor; its 100% faithfulness is a consequence of copying source spans. The
value of the run is that it proves dataset loading, tag normalisation, ROUGE tokenisation,
faithfulness calculation, report persistence and Markdown export all work end to end. The
full report is in `docs/results/demo_eval_indic_sample.md`.

When the ML stack is installed, the same command with `--backend indicbart` evaluates the
real checkpoint; the JSON/Markdown schema is identical.

### 7.3 Extractive versus abstractive (design comparison)

| Dimension | Extractive baseline (`extractive`) | Abstractive (`indicbart`) |
|---|---|---|
| Factual support | verbatim spans ⇒ high | needs auditing |
| ROUGE on headline data | competitive, because headlines copy source words | usually higher on abstractive references |
| Length control | approximate; sentence granularity | token-level via `max_length` |
| Cross-lingual transfer | none | shared multilingual parameters |
| Failure mode | redundant, incoherent stitching | hallucination, entity swap, omission |
| Latency | < 5 ms CPU | tens to hundreds of ms, model- and hardware-dependent |

The compare endpoint runs both and returns them side by side, which makes the trade-off
visible in the UI rather than asserted in prose.

---

## 8. Objective 2 — Vocabulary sharing

### 8.1 What "shared vocabulary" means

A multilingual model can either:

- **share** one subword vocabulary and one embedding matrix across languages, or
- allocate **separate** vocabularies/embeddings per language.

Sharing reduces parameters (one $|V| \times d$ matrix instead of $L$ of them) and enables
transfer: a subword learned from Hindi data also represents related Marathi morphology.
The risks are a larger softmax over a 64k vocabulary and *negative transfer*, where the same
subword slot must serve unrelated meanings in different languages.

### 8.2 Tokenizer-level evidence (measured)

We tokenised the bundled parallel samples with both the IndicBART tokenizer (shared
multilingual SentencePiece) and the `t5-small` tokenizer (English-centric). Fertility is
subword tokens per whitespace word; lower is better. The shared-vocab index is the mean
pairwise Jaccard overlap of non-UNK token-id sets; higher means more reuse.

| Model | Vocabulary | Vocab size | Mean fertility | Shared-vocab index |
|---|---|---:|---:|---:|
| `ai4bharat/IndicBARTSS` | shared multilingual SP (11 Indic + English) | 64,000 | 1.458 | 0.0143 |
| `t5-small` | English-centric SP/BPE | 32,100 | 1.880 | 0.1591 |

Per-language detail:

| Model | Language | Fertility | Unknown rate | Coverage |
|---|---|---:|---:|---:|
| IndicBARTSS | hi | 1.165 | 0.000 | 1.000 |
| IndicBARTSS | bn | 1.358 | 0.000 | 1.000 |
| IndicBARTSS | ta | 1.730 | 0.000 | 1.000 |
| IndicBARTSS | en | 1.579 | 0.000 | 1.000 |
| t5-small | hi | 2.006 | 0.484 | 0.516 |
| t5-small | bn | 2.086 | 0.497 | 0.503 |
| t5-small | ta | 2.111 | 0.451 | 0.549 |
| t5-small | en | 1.316 | 0.000 | 1.000 |

Interpretation:

1. **IndicBART has zero unknown tokens on all four languages**, while `t5-small` maps about
   half of Hindi/Bengali/Tamil tokens to `<unk>`. An unknown token carries no lexical
   information, so an English-centric vocabulary is unusable for Indic generation without
   vocabulary surgery.
2. **Fertility is lower for IndicBART on every Indic language** (1.17–1.73 vs 2.01–2.11).
   Shorter sequences mean shorter attention spans and faster decoding.
3. **The shared-vocab index is low (0.014) — and that is expected.** Cross-script overlap is
   diluted because Devanagari, Bengali and Tamil subwords are different byte/symbol
   sequences. The metric measures *surface* reuse, not semantic sharing. It should not be
   read as "IndicBART shares less than T5": T5's higher score is an artefact of both tokenizers
   mapping rare Indic text to the same `<unk>` id, which we exclude, leaving small,
   high-variance overlap sets dominated by punctuation and Latin-script fragments. This is
   why we report fertility and UNK rate as the primary evidence and keep the overlap matrix
   as a diagnostic.
4. **English is the control**: both tokenizers handle it with no UNK, and IndicBART's
   fertility on English (1.58) is worse than T5's (1.32), as expected for a 64k vocabulary
   spread over twelve languages.

Full tables and pairwise matrices: `docs/results/vocab_tokenizer_analysis.md`.

### 8.3 Training-level protocol (tied vs untied)

Tokenizer analysis cannot answer whether sharing *hurts generation quality*; that requires
training. `python -m backend.app.ml.vocab_experiment` runs two fine-tuning jobs with
identical data, seeds, schedule and decoding settings:

- **tied**: encoder embedding, decoder embedding and LM head share one matrix (as in
  IndicBART/BART);
- **untied**: independent matrices per language role, with the encoder/decoder projection
  left unshared.

The script evaluates both with ROUGE-1/2/L and BERTScore on the same test split and writes
`artifacts/experiments/vocab_experiment.json`. The Experiments page renders the delta.

Expected pattern from the literature: tying is a regulariser that helps low-resource
languages, while untied embeddings can help high-resource languages at a large parameter
cost. **We do not report tied/untied ROUGE deltas here**, because producing them requires a
GPU fine-tuning run that was not available in this environment. Reporting invented deltas
would defeat the purpose of the experiment. The harness, metrics and UI are complete; the
numbers appear automatically once the jobs run.

### 8.4 Practical conclusions

- For Indic generation, vocabulary coverage dominates sharing strategy: a model with 50%
  UNK cannot generate regardless of how embeddings are tied.
- Shared vocabularies are most valuable for the lowest-resource languages (Marathi,
  Malayalam, Assamese), where transfer from Hindi/Bengali is the only plausible signal.
- The cost of sharing is a 64k-way softmax. For a 244M-parameter model this is a meaningful
  fraction of compute, which is why IndicBART stays small.

---

## 9. Objective 3 — Factual consistency and hallucination

### 9.1 Why ROUGE cannot detect hallucination

Consider a source stating *"दो आतंकवादी मारे गए"* ("two terrorists were killed") and a
candidate *"तीन आतंकवादी मारे गए"* ("three terrorists were killed"). One token differs, so
ROUGE-1 stays high, yet the summary is factually wrong. Conversely, a correct but heavily
paraphrased summary can score low. Similarity metrics are necessary but not sufficient.

Hallucination types relevant to summarization:

1. **Intrinsic / contradiction** — the summary negates or reverses the source.
2. **Extrinsic / unsupported addition** — a plausible claim with no source support.
3. **Entity swap** — the right relation with the wrong participant.
4. **Numerical drift** — a changed quantity, date or percentage.
5. **Temporal/lexical drift** — a different tense or modality (e.g. "will" → "has").

### 9.2 Deterministic audit

`backend/app/services/faithfulness.py` computes a weighted score in $[0,1]$ from four
components:

| Component | Weight | Method |
|---|---:|---|
| Numbers | 0.35 | extract Arabic and Devanagari digits, normalise, require support in source |
| Entities | 0.25 | capitalised/proper-noun candidates, transliteration-insensitive substring match |
| Content words | 0.25 | token overlap after stop-word removal, per sentence |
| Negation | 0.15 | polarity match for negation markers in the language |

Sentence-level support is reported for every generated sentence, listing the specific
unsupported numbers and terms. This turns a scalar into an actionable audit:
"row 2 claims 1,200 cases; the source says 1,100".

Verdict thresholds: `>= 0.85` faithful, `>= 0.65` mostly faithful, `>= 0.4` risky,
otherwise unsupported. The weights and thresholds are documented in the module and exposed
in the API response so a reviewer can challenge them.

Limitations: entity detection is heuristic and script-dependent; transliteration between
scripts is not normalised; a correct paraphrase using synonyms can be under-credited. The
score is a triage signal, not a proof of correctness.

### 9.3 Optional NLI entailment

When `SUMM_NLI_ENABLED=true`, the service loads a multilingual NLI model
(`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` by default) and scores
*premise = source sentence, hypothesis = summary sentence*. Entailment probability is added
to the report under `nli` and blended into the final verdict. It is off by default because
it adds ~2 GB of weights and substantial latency; the heuristic audit always runs.

### 9.4 Mitigations implemented

- **Grounded decoding**: no-repeat n-grams and conservative length penalties reduce
  loop-driven invention.
- **Source-copy bias**: the extractive fallback guarantees support when the neural model is
  unavailable.
- **Post-hoc auditing**: every response carries the faithfulness report unless explicitly
  disabled.
- **UI surfacing**: unsupported spans are highlighted rather than buried in JSON.
- **Uncertainty labelling**: mock/proxy outputs are marked; model identity (`backend`,
  `checkpoint`, `is_proxy`) travels with every response.

Factual consistency is treated as a first-class output, not an afterthought.

---

## 10. System implementation

### 10.1 Architecture

```
Browser (vanilla ES modules, hash router)
        │  JSON over HTTP
        ▼
FastAPI  /api/v1/*  ──►  Services
                          ├── SummarizerService  (IndicBART / T5 / mock / extractive)
                          ├── MetricsService     (Unicode ROUGE, BERTScore or proxy)
                          ├── FaithfulnessService(numbers, entities, negation, NLI)
                          ├── EvaluationService  (dataset runs, persisted reports)
                          ├── VocabExperiment    (fertility, overlap, tied/untied)
                          └── JobManager         (training subprocess, log tail)
```

The backend is stateless apart from on-disk artefacts under `artifacts/`. Reports are JSON
with a Markdown projection, so they can be inspected without the UI.

### 10.2 Frontend

Six hash-routed pages (playground, evaluation, experiments, training, datasets, about) built
with small DOM helpers. No build step, no `node_modules`: the browser loads ES modules
directly, and FastAPI serves `frontend/` as static files. This was a deliberate constraint —
the target machine has no Node toolchain — and it keeps deployment to a single container.

### 10.3 Graceful degradation

Every optional dependency has a defined fallback:

| Missing dependency | Behaviour |
|---|---|
| `torch` / `transformers` | `mock` or `extractive` backend, with a warning in the response |
| `bert-score` | explicit surface proxy, `is_proxy=true` |
| NLI model | heuristic audit only, `nli=null` |
| network / dataset cache | bundled synthetic samples |
| GPU | CPU inference; training API reports `ml_stack_available=false` |

This is what allows the test suite and CI to run in seconds on a CPU-only runner without
pretending that a neural model was evaluated.

---

## 11. Error analysis and limitations

1. **Domain mismatch.** IndicSentenceSummarization is news headlines. A model fine-tuned on
   it will produce headline-style output for legal, medical or conversational text.
2. **Sentence-level scope.** The released checkpoint expects one or two sentences. Long
   documents exceed its training distribution; the T5 path exists for that case but is a
   different model with different behaviour.
3. **Reference ambiguity.** Headlines are not unique. A valid summary can score low ROUGE
   because it chooses different words, and a poor summary can score high by copying.
4. **Metric validity.** ROUGE with an ASCII tokenizer is invalid for Indic; BERTScore
   depends on the encoder's language coverage. We document both and expose the tokenizer
   choice.
5. **Heuristic faithfulness.** Entity and negation checks are lexical. Code-mixed text,
   transliteration and implicit negation can evade them.
6. **No human evaluation.** This project did not run a human adequacy/fluency study. Such a
   study is the correct next step before any deployment claim.
7. **Resource constraints.** Neural fine-tuning and tied-vs-untied experiments were not run
   here; the harness is complete but the numbers require a GPU.
8. **Licensing.** The dataset is CC BY-NC 4.0 (non-commercial). The model is MIT. Any
   product use must respect the dataset licence.

---

## 12. Reproducibility

```bash
# 1. Core install (CPU, no neural model)
python -m pip install -r requirements-dev.txt

# 2. Optional neural stack
python -m pip install -r requirements-ml.txt

# 3. Serve
python -m uvicorn backend.app.main:app --port 8000
# open http://127.0.0.1:8000

# 4. Tests and lint
python -m pytest
python -m ruff check backend scripts

# 5. Offline evaluation (mock)
python -m backend.app.ml.evaluate --config configs/quickstart_demo.yaml \
    --backend mock --dataset indic_sample --language hi --split test --limit 50

# 6. Real checkpoint evaluation
python -m backend.app.ml.evaluate --config configs/eval_indic.yaml --backend indicbart

# 7. Vocabulary analysis
python -m backend.app.ml.vocab_experiment --config configs/indicbart_ss.yaml --variants tied,untied
```

Determinism: mock mode is deterministic; neural generation is deterministic under beam
search with a fixed checkpoint, but not bit-identical across hardware/driver versions. The
`wall_clock_seconds` and `avg_latency_ms` fields are environment-dependent and should not
be compared across machines.

---

## 13. Conclusion

The original notebook demonstrated that T5 can summarize CNN/DailyMail. This project turns
that demonstration into a system for a harder and less-served setting: eleven Indic
languages with small, uneven corpora. It contributes a working service, a reproducible
evaluation harness, and — most importantly — an honest treatment of the two things
summarization papers most often gloss over: **the tokenizer decides whether ROUGE is
meaningful**, and **a fluent summary is not necessarily a true one**.

Future work, in priority order:

1. Run the tied-vs-untied experiment on GPU and report per-language deltas with confidence
   intervals.
2. Add a human evaluation of adequacy and fluency on a stratified sample.
3. Extend the faithfulness audit with cross-script entity normalisation and a calibrated NLI
   model.
4. Evaluate document-level summarization by chunking with overlap and merging under a
   coverage objective.
5. Distill the fine-tuned model for on-device inference.

---

## References

1. Kumar, A., Shrotriya, H., Sahu, P., Dabre, R., Puduppully, R., Kunchukuttan, A.,
   Mishra, A., Khapra, M. M., & Kumar, P. (2022). *IndicNLG Suite: Multilingual Datasets for
   Diverse NLG Tasks in Indic Languages.* arXiv:2203.05437.
2. Dabre, R., & Kumar, A. (2021). *IndicBART: A Pre-trained Model for Natural Language
   Generation of Indic Languages.* arXiv:2109.02903.
3. Lewis, M., et al. (2020). *BART: Denoising Sequence-to-Sequence Pre-training for Natural
   Language Generation, Translation, and Summarization.* ACL 2020.
4. Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS 2017.
5. Raffel, C., et al. (2020). *Exploring the Limits of Transfer Learning with a Unified
   Text-to-Text Transformer.* JMLR 21.
6. Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries.* Text
   Summarization Branches Out.
7. Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., & Artzi, Y. (2020). *BERTScore:
   Evaluating Text Generation with BERT.* ICLR 2020.
8. Wu, Y., et al. (2016). *Google's Neural Machine Translation System: Bridging the Gap
   between Human and Machine Translation.* arXiv:1609.08144. (GNMT length penalty.)
9. Maynez, J., Narayan, S., Bohnet, B., & McDonald, R. (2020). *On Faithfulness and
   Factuality in Abstractive Summarization.* ACL 2020.
10. Nenkova, A., & McKeown, K. (2011). *Automatic Summarization.* Foundations and Trends in
    Information Retrieval.
11. Hugging Face model card: `ai4bharat/MultiIndicSentenceSummarizationSS` (benchmark table
    in Section 7.1).
12. Hugging Face dataset card: `ai4bharat/IndicSentenceSummarization` (split sizes in
    Section 3.1).
