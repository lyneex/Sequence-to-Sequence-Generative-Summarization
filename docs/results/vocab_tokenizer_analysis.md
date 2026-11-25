# Vocabulary-sharing analysis

Generated: 2026-11-25T15:35:28.344183+00:00

| Model | Vocabulary type | Vocab size | Mean fertility | Shared-vocab index |
|---|---|---:|---:|---:|
| `ai4bharat/IndicBARTSS` | shared multilingual SentencePiece (11 Indic languages + English) | 64,000 | 1.458 | 0.0143 |
| `t5-small` | English-centric SentencePiece/BPE (not shared with Indic) | 32,100 | 1.88 | 0.1591 |

## Per-language tokenization

| Model | Language | Words | Tokens | Fertility | Unknown rate | Coverage |
|---|---|---:|---:|---:|---:|---:|
| `ai4bharat/IndicBARTSS` | hi | 170 | 198 | 1.1647 | 0.0 | 1.0000 |
| `ai4bharat/IndicBARTSS` | bn | 81 | 110 | 1.358 | 0.0 | 1.0000 |
| `ai4bharat/IndicBARTSS` | ta | 63 | 109 | 1.7302 | 0.0 | 1.0000 |
| `ai4bharat/IndicBARTSS` | en | 354 | 559 | 1.5791 | 0.0 | 1.0000 |
| `t5-small` | hi | 170 | 341 | 2.0059 | 0.483871 | 0.5161 |
| `t5-small` | bn | 81 | 169 | 2.0864 | 0.497041 | 0.5030 |
| `t5-small` | ta | 63 | 133 | 2.1111 | 0.451128 | 0.5489 |
| `t5-small` | en | 354 | 466 | 1.3164 | 0.0 | 1.0000 |

### Pairwise overlap — primary

Jaccard similarity of non-UNK token-id sets (diagonal = 1).

| | BN | EN | HI | TA |
|---|---:|---:|---:|---:|
| **BN** | 1.0000 | 0.0068 | 0.0129 | 0.0107 |
| **EN** | 0.0068 | 1.0000 | 0.0104 | 0.0092 |
| **HI** | 0.0129 | 0.0104 | 1.0000 | 0.0356 |
| **TA** | 0.0107 | 0.0092 | 0.0356 | 1.0000 |

### Pairwise overlap — compare

Jaccard similarity of non-UNK token-id sets (diagonal = 1).

| | BN | EN | HI | TA |
|---|---:|---:|---:|---:|
| **BN** | 1.0000 | 0.0102 | 0.1538 | 0.2222 |
| **EN** | 0.0102 | 1.0000 | 0.0166 | 0.0134 |
| **HI** | 0.1538 | 0.0166 | 1.0000 | 0.5385 |
| **TA** | 0.2222 | 0.0134 | 0.5385 | 1.0000 |
