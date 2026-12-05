# Documentation

| Document | What it covers |
|---|---|
| [report.md](report.md) | Academic report: theory, data, model, decoding, metrics, results, vocabulary sharing, hallucination, limitations, references |
| [report.tex](report.tex) | LaTeX version of the academic report (XeLaTeX/LuaLaTeX, Times New Roman, 1.5 spacing, chapter headers) |
| [architecture.md](architecture.md) | Repository layout, request lifecycle, services, configuration, persistence, frontend, failure modes, testing, deployment |
| [api.md](api.md) | Every endpoint with request/response examples and client snippets |
| [objectives.md](objectives.md) | Requirement traceability: what is implemented, how it was verified, what needs a GPU |
| [results/vocab_tokenizer_analysis.md](results/vocab_tokenizer_analysis.md) | Measured tokenizer fertility, UNK rate and overlap matrices |
| [results/demo_eval_indic_sample.md](results/demo_eval_indic_sample.md) | Reproducible mock-backend evaluation run (harness validation, not model quality) |

When the service is running, these Markdown files are also served at:

```
http://127.0.0.1:8000/docs/report.md
http://127.0.0.1:8000/docs/architecture.md
http://127.0.0.1:8000/docs/api.md
http://127.0.0.1:8000/docs/objectives.md
```

## Reading order

1. **Reviewer in a hurry** — [objectives.md](objectives.md), then the results tables in
   [report.md §7](report.md#7-results).
2. **Engineer running the project** — root `README.md`, then
   [architecture.md](architecture.md), then [api.md](api.md).
3. **Academic evaluation** — [report.md](report.md) in full.

## Evidence policy

Every quantitative claim is tagged by origin:

- **Published** — quoted from the IndicBART/IndicNLG model and dataset cards, with citation.
- **Measured** — produced by a command in this repository with the neural stack installed.
- **Smoke test** — produced by the deterministic mock backend to validate the pipeline. It
  never represents IndicBART quality.
- **Pending** — a harness exists but the run requires a GPU; no number is invented.

The API enforces the same policy: fallbacks carry `is_proxy`, `backend` and `warnings`
fields, and the UI renders them distinctly.
