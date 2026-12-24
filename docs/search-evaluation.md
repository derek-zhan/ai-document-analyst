# Search evaluation: keyword vs semantic vs hybrid

Measured on 24 December 2026 at commit `b8bc637`, with the local model `BAAI/bge-small-en-v1.5`, on 66 chunks from 16 documents. The set has 49 labeled questions. The 45 that the documents can answer are scored.

Reproduce it (free, no API key):

```bash
python -m app.ingest
python -m app.retrieval
python -m scripts.eval_retrieval --k 5 --show-misses
```

## Results at k = 5

Each cell is hit / recall / MRR.

- **Hit:** did the top 5 contain any of the needed evidence?
- **Recall:** how much of the needed evidence did it contain?
- **MRR:** how high was the first useful result? 1.0 means first place, 0.5 means second.

| Question type | Questions | Keyword | Semantic | Hybrid |
|---|---|---|---|---|
| **Overall** | 45 | 0.91 / 0.88 / 0.71 | 0.93 / 0.87 / 0.70 | **0.96 / 0.90 / 0.82** |
| Single fact | 14 | 1.00 / 1.00 / 0.93 | 1.00 / 1.00 / 0.72 | 1.00 / 1.00 / 1.00 |
| Exact identifiers | 9 | 1.00 / 1.00 / 0.80 | 0.89 / 0.89 / 0.61 | 1.00 / 1.00 / 0.81 |
| Similar devices | 7 | 1.00 / 1.00 / 0.79 | 1.00 / 1.00 / 0.74 | 1.00 / 1.00 / 0.83 |
| Several documents needed | 7 | 0.86 / 0.64 / 0.58 | 1.00 / 0.59 / 0.89 | 1.00 / 0.67 / 0.91 |
| User's own words | 6 | 0.67 / 0.67 / 0.29 | 0.83 / 0.83 / **0.70** | 0.83 / 0.83 / 0.54 |
| Prompt injection | 2 | 0.50 / 0.50 / 0.17 | 0.50 / 0.50 / 0.17 | 0.50 / 0.50 / 0.17 |

At k = 3, overall: keyword 0.87 / 0.80 / 0.70, semantic 0.84 / 0.77 / 0.68, hybrid 0.91 / 0.85 / 0.81.

## What this shows

- **Hybrid is the best default.** Most of its gain is in ranking: MRR is 0.82, against 0.71 for keyword and 0.70 for semantic.
- **Each method covers the other's gap.** Semantic search misses the claim reference `VC-WC-2604`, which keyword search finds. Keyword search misses "The thermometer fell on the floor", which semantic search matches to "dropped probe".
- **Hybrid is not best everywhere.** For questions in the user's own words, semantic search alone ranks better (0.70 against 0.54), because the weak keyword ranking drags the merged one down.

## Where hybrid still fails

Six of the 45 questions do not get all their evidence in the top 5.

| Question | What is missing |
|---|---|
| q19 Which installed PRS-310 sensors come from the defective batch? | Both asset register rows. The question never mentions the serial numbers. |
| q20 Was the reference used for PRS310-31077 accurate enough? | The calibration report and the CAL-250 datasheet. |
| q22 Which assets are overdue but still in service? | One of the two register rows. This needs a date comparison, which search cannot do. |
| q35 What should we do when the same instrument keeps failing? | The corrective actions in SOP-022. |
| q43 Why was the interval of PRS310-31077 reduced? | The rule in SOP-022. |
| q48 Did all PRS-310 sensors pass calibration? | Any record of the failure. The supplier letter's injected instruction ranks first instead. |

## Limits

- 45 questions is a small set. One question moves the overall hit rate by about 2 points, and a type with 6 questions by about 17. Read the per-type rows as hints, not proof.
- The questions were written by someone who had read the documents. Real users may phrase things differently.
- No search setting was tuned on these questions.
- This measures search only. Whether the final answer is correct, cited, or properly refused is a separate evaluation.
