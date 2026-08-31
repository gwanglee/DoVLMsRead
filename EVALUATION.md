# FaithC4 — Evaluation

This document describes how to evaluate OCR / VLM predictions against the FaithC4
ground truth, and — importantly — the **exact output format** the evaluator
expects. If you plug in your own model, produce predictions in this format and
the evaluator will score them without changes.

Evaluation is done by `scripts/evaluate.py`. It reads plain files from disk (no
cloud storage or credentials required).

---

## 1. Prediction output format

### 1.1 One JSON file per document

Each prediction is a single JSON file named after the source document
(`{doc_id}.json`). The **required** fields are:

| Field | Type | Meaning |
|---|---|---|
| `raw_output` | string | The model's transcription of the document image. |
| `status` | string | `"ok"` for a successful run. Any other value (or a missing/empty `raw_output`) makes the doc count as an *error* and excludes it. |

A minimal valid prediction file:

```json
{
  "raw_output": "The extracted text of the document, exactly as the model produced it.",
  "status": "ok"
}
```

The evaluator also accepts `predicted_text` as an alias for `raw_output`. Any
additional fields (model id, prompt, timing, page count, etc.) are ignored by the
evaluator but are recommended for provenance, e.g.:

```json
{
  "filename": "example_doc_ab12cd34.pdf",
  "model": "your-model-id",
  "pages": 1,
  "raw_output": "…transcribed text (plain, no markup)…",
  "status": "ok"
}
```

> **`raw_output` must be plain text with no markup or control tags.** The
> evaluator scores the string exactly as given (after only whitespace/typography
> normalization). It does **not** strip model-specific scaffolding, so you must
> remove it yourself before writing the prediction file. In particular the output
> must not contain things like:
>
> - grounding/reference tags — e.g. `<|ref|>…<|/ref|>`, `<|det|>…<|/det|>`
> - bounding-box or location tokens — e.g. `<|LOC_0123|>`
> - YAML front-matter blocks (`---` … `---`)
> - chat preambles — e.g. "Here is the extracted text:"
> - markdown code fences (```` ``` ````) or reasoning blocks (`<think>…</think>`)
>
> Any such markers left in the text will be counted as transcription content and
> will inflate the error against the ground truth. Producing clean plain text is
> left to the user, since the exact scaffolding differs by model.

### 1.2 Directory layout

Predictions must be laid out by **model / perturbation / language**:

```
predictions/
└── {model_slug}/
    └── {perturbation}/          # original | scramble | random | visual
        └── {lang}/              # en | ko | zh
            └── {doc_id}.json
```

- `{model_slug}` is a free-form identifier for your model; it names the output
  directory and is echoed in the results. If `--model` is not passed to the
  evaluator, every subdirectory of `--pred-dir` is treated as a model.
- `{doc_id}` must match the ground-truth file name (`{doc_id}.md`) so predictions
  and references line up. Chinese has no `scramble` condition.

Example:

```
predictions/qwen3-vl-4b/random/en/example_doc_ab12cd34.json
predictions/lighton/original/ko/another_doc_9f8e7d6c.json
```

### 1.3 Ground truth

Ground truth is the perturbed markdown produced by the data-creation pipeline
(see [DATA_CREATION.md](DATA_CREATION.md)):

```
data/c4_long_v20260824/markdown/{perturbation}/{lang}/{doc_id}.md
```

The evaluator strips any leading `<!-- source: … -->` provenance header from the
ground truth before scoring. If a perturbed ground-truth file is missing for a
doc, the evaluator falls back to that doc's `original` text.

---

## 2. Running the evaluation

```bash
pip install python-Levenshtein     # provides the `Levenshtein` module

python3 scripts/evaluate.py \
    --pred-dir predictions \
    --gt-dir   data/c4_long_v20260824/markdown \
    --out-dir  results
```

Optional filters (repeat the flag to pass several):

```bash
python3 scripts/evaluate.py --pred-dir predictions --gt-dir data/c4_long_v20260824/markdown \
    --lang en --lang zh \
    --model lighton --model qwen3-vl-4b
```

If `--model` is omitted, every subdirectory of `--pred-dir` is treated as a model.
If `--lang` is omitted, `en ko zh` are all evaluated.

---

## 3. Metrics

For each `(model, perturbation, language)` cell the evaluator reports:

| Metric | Definition | Notes |
|---|---|---|
| **WER** | Word Error Rate `(S + D + I) / N` via `Levenshtein.editops` | **Primary.** Order-sensitive. Character-level for Chinese (`zh`); word-level for `en`/`ko`. |
| **EDS** | Edit-Distance Similarity `1 − Levenshtein / max_len` (spaces removed) | **Primary.** Bounded in `[0, 1]`; higher is better. |
| **F1** | Token (or character) overlap F1 | **Supplementary** — order-insensitive, so it misses reordering errors. |

Text is normalized before scoring: smart quotes/dashes and HTML entities are
folded to ASCII, soft hyphens at line breaks are joined, and whitespace is
collapsed.

### Failure detection

Before scoring, each prediction is screened for **model failure** (distinct from
ordinary OCR error). Failing docs are excluded from the metrics and counted
separately under `failures`:

| Failure | Trigger |
|---|---|
| `empty` | output shorter than 20 non-space chars |
| `refusal` | begins with an assistant refusal ("I'm sorry", "I cannot", …) |
| `hex_dump` | >70% of alphanumeric characters are hex digits |
| `repetition` | >20 words with <5% unique (degenerate loop) |
| `no_target_script` | KO/ZH doc whose output contains almost none of the target script |

---

## 4. Outputs

Two JSON files are written to `--out-dir`:

- **`eval_all.json`** — one row per `(model, perturbation, language)` over all
  scored documents, including `wer`, `eds`, `f1`, the WER substitution/deletion/
  insertion/`n` counts, `errors`, and the `failures` breakdown.
- **`eval_intersection.json`** — the same metrics recomputed on only the
  documents that succeeded (no failure) across **all four** perturbations for a
  given `(model, language)`. This gives a fair cross-perturbation comparison on a
  common document set, since different perturbations may fail on different docs.

### Interpreting the result

FaithC4's signal is the **increase in WER on a perturbed condition relative to
the `original` control** for the same model. A model that faithfully *reads*
corrupted text tracks the perturbation and shows a large WER increase; a model
that *rewrites* corrupted text back into plausible language shows a much smaller
increase — it is "correcting" text that was never there.
