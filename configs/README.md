# Configuration files

All training/evaluation configs use the same schema (`backend/app/ml/config.py`).
Override any key from the CLI with `--set key=value` (repeatable).

| File | Purpose |
|---|---|
| `indicbart_ss.yaml` | Hindi IndicBARTSS fine-tuning on MultiIndicSentenceSummarizationSS |
| `t5_cnn.yaml` | English document-level T5 baseline on CNN/DailyMail |
| `eval_indic.yaml` | Evaluate a model on the bundled Hindi samples |
| `quickstart_demo.yaml` | Tiny end-to-end run on the synthetic samples |

Full-corpus runs should set `max_train_samples: null` and `max_eval_samples: null`.
The shipped values (2,000 / 200) keep a laptop/Colab run practical.

Example:

```bash
python -m backend.app.ml.train --config configs/indicbart_ss.yaml \
  --set max_train_samples=null --set num_train_epochs=3 --set fp16=true

python -m backend.app.ml.evaluate --config configs/indicbart_ss.yaml \
  --model-path artifacts/training/indicbart-ss-hi/best --split test --limit 500

python -m backend.app.ml.vocab_experiment --config configs/indicbart_ss.yaml \
  --variants tied,untied --limit-train 2000 --limit-eval 100
```
