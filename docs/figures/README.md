# Report figures

`docs/report.tex` includes two optional screenshots:

| File | Page | What to capture |
|---|---|---|
| `playground.png` | Section 5.4 | The Playground with a generated summary, the metric cards and the faithfulness panel visible |
| `evaluation.png` | Section 5.4 | The Evaluation page after a dataset run, showing aggregate metrics and the per-example table |

Capture them at a desktop width (about 1440 x 900) and save them here with exactly those
names. If a file is missing, the LaTeX build prints a labelled placeholder box instead of
failing, so the report always compiles.

## Building the PDF

The report is configured for pdfLaTeX:

```powershell
cd docs
pdflatex report.tex
pdflatex report.tex
```

The body font is Times (newtxtext/newtxmath). Devanagari spans use the `\dev{...}` macro,
which wraps them in CJKutf8; that package targets CJK scripts, so native Devanagari
rendering is approximate.
