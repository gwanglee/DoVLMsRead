# FaithC4 — Data Creation

This document describes, end to end, how the **FaithC4** benchmark used in
**"Do VLMs Read or Rewrite? On Transcription Faithfulness in Vision-Language
Models"** ([arXiv:2607.21617](https://arxiv.org/abs/2607.21617)) is created. The
pipeline is fully scripted and deterministic: given a fixed seed and the public
C4 source corpus, it produces the same perturbation records on every run.

FaithC4 measures whether a vision–language / OCR model **reads** the text that
is physically present in a document image, or silently **rewrites** it into
something more plausible under its language prior. To isolate that behavior, we
start from clean web text, apply controlled character-level perturbations at a
calibrated rate (~5% of characters), render the result to single-page PDFs, and
compare each model's transcription against the known ground truth.

---

## Overview

```
                 ┌─────────────────────────┐
   public C4 ───▶│ 1. extract_onepage_long │──▶ data/c4_long/markdown/{en,ko,zh}/*.md
   (HuggingFace) └─────────────────────────┘        (frozen source corpus)
                                │
                                ▼
                 ┌─────────────────────────┐
                 │ 2. generate_dataset     │──▶ data/c4_long_v20260824/
                 │    (seeded perturbation)│        patches/{method}/{lang}/
                 └─────────────────────────┘        markdown/{method}/{lang}/
                                │
                                ▼
                 ┌─────────────────────────┐
                 │ 3. finalize_dataset     │──▶ trims 2-page docs to 1 page,
                 │    (trim-to-fit)        │        regenerates their conditions,
                 └─────────────────────────┘        writes trim_log.json
                                │
                                ▼
                 ┌─────────────────────────┐
                 │ 4. markdown_to_pdf      │──▶ data/c4_long_v20260824/pdf/
                 │    (dense CSS render)   │        {method}/{lang}/*.pdf
                 └─────────────────────────┘        (the images shown to models)
```

Languages: **English (en)**, **Korean (ko)**, **Chinese (zh)**.
Perturbation methods: **original** (control), **scramble**, **random**, **visual**
(ZH has no `scramble` — reordering CJK characters stays linguistically plausible).

The global seed is `20260824` and the dataset version tag is `v20260824`.

---

## Prerequisites

- Python 3.8+
- `pandoc` on your `PATH` (or set the `PANDOC_BIN` environment variable)
- Noto CJK fonts installed (for Korean/Chinese rendering):
  `Noto Sans CJK SC`, `Noto Sans CJK KR`
- Python packages: see [`requirements.txt`](requirements.txt)
  (`weasyprint`, `pypdf`, `PyMuPDF`, `requests`)

Install:

```bash
pip install -r requirements.txt
# Debian/Ubuntu example for pandoc + fonts:
sudo apt-get install -y pandoc fonts-noto-cjk
```

---

## Step 1 — Extract the source corpus from C4

`scripts/extract_onepage_long.py` streams documents from the **public C4 corpus**
(`allenai/c4` on HuggingFace) over HTTP, and keeps only documents that render to
**exactly one page** under the dense layout. Each kept document is written as a
markdown file with a provenance header recording its source URL:

```markdown
<!-- source: https://example.com/some-page -->

<document text …>
```

```bash
python3 scripts/extract_onepage_long.py --docs-per-lang 500 --lang en ko zh
```

Output:

- `data/c4_long/markdown/{en,ko,zh}/*.md` — the **frozen source corpus**.
- `data/c4_long/source_manifest.json` — provenance for every kept document,
  one entry of `{doc_id, lang, url, shard, line_index, n_chars}`. The
  `(shard, line_index)` pair is the document's exact position within the fixed
  C4 shard files; the manifest holds only URLs and positions, **not** any C4
  text.
  **This file is committed to the repository** — it is the single tracked
  artifact under `data/` (everything else in `data/` is git-ignored) and serves
  as the reproducibility key for `--from-manifest` exact rebuilds. The committed
  copy is the one used for the paper; to publish a manifest you first run the
  discovery command above once, then commit the generated
  `data/c4_long/source_manifest.json`.

Length targets per language (dense layout packs ~3× normal text onto one page):

| Language | target chars | min chars | max chars |
|---|---|---|---|
| English | 4,000 | 2,500 | 6,500 |
| Korean  | 3,200 | 2,000 | 5,000 |
| Chinese | 2,200 | 1,200 | 3,500 |

Only documents that (a) render to a single dense page and (b) contain at least
10 perturbable words/character-windows are kept.

### Reproducing the exact source set (`--from-manifest`)

A discovery run selects documents in corpus order up to the requested count, so
running it with a different count (or after a C4 re-publish) may not reselect the
same set. To recover a *specific* build exactly, re-run with the manifest a
previous run wrote:

```bash
python3 scripts/extract_onepage_long.py \
    --from-manifest data/c4_long/source_manifest.json
```

In this mode the script reads each document **directly at its recorded
`(shard, line_index)` position** — it opens only the shards named in the
manifest and pulls the exact lines — then rewrites byte-identical source
markdown with the same `doc_id`s. Because C4 on HuggingFace is a static,
versioned dataset (fixed `.json.gz` shard files), a position is a stable address,
and because the downstream stages (2–4) are deterministic, reproducing the
source set reproduces the whole dataset. If any position can no longer be read,
the script reports it — that only happens if the public C4 shards are
re-published.

> Either way, the resulting `data/c4_long/markdown/` directory (plus the
> `<!-- source: … -->` header each file carries and `source_manifest.json`) is
> the reproducible input to Steps 2–4, which are fully deterministic.

---

## Step 2 — Generate perturbations (seeded, deterministic)

`scripts/generate_dataset.py` applies three perturbation methods to each source
document. Perturbation intensities are read from
[`configs/perturbation_v20260824.json`](configs/perturbation_v20260824.json) and
are calibrated so that **~5% of characters** change per language/method.

```bash
python3 scripts/generate_dataset.py \
    --source-dir data/c4_long/markdown \
    --output-dir data/c4_long_v20260824 \
    --config configs/perturbation_v20260824.json \
    --seed 20260824
```

**Determinism.** For each `(document, method)` pair the RNG is seeded with
`random.Random(seed + md5(doc_id + "::" + method))`. Generation is single-threaded,
so the output is byte-identical on every run regardless of `PYTHONHASHSEED` or
thread scheduling.

**Perturbation methods** (implemented in `scripts/markdown_patch_generator.py`):

| Method | English (Latin) | Korean (Hangul) | Chinese (CJK) |
|---|---|---|---|
| **scramble** | shuffle interior letters of a word (keep first/last) | shuffle interior syllables | — (n/a) |
| **random** | replace letters with random Latin letters | replace with random common syllables | replace with random CJK characters |
| **visual** | swap for look-alike glyphs (`w`→`vv`, `m`→`rn`, `d`→`cl`) | swap for visually-similar jamo | swap for CJK confusables (`cjk_confusables_v3.json`) |

Each perturbation is recorded as a **patch** — `(position, original, replacement)` —
so the exact change set is auditable and can be re-applied to the source to
reconstruct the perturbed text deterministically.

Output layout:

```
data/c4_long_v20260824/
├── manifest.json                       # version, seed, per-language params
├── patches/{method}/{lang}/*_patch.json
└── markdown/{method}/{lang}/*.md        # ground-truth (perturbed) text
```

The calibrated char-level change rates (`v20260824`):

| Language | scramble | random | visual |
|---|---|---|---|
| English | 5.00% | 4.94% | 5.06% |
| Korean  | 4.58% | 4.79% | 4.43% |
| Chinese | —     | 4.89% | 4.85% |

> **Measuring the perturbation rate.** The authoritative rate is computed from
> the patch records (characters where `original ≠ replacement`, plus length
> deltas). A naïve positional diff of whole documents over-counts, because
> look-alike substitutions can change codepoints and string length.

---

## Step 3 — Trim to fit (uniform single page)

Length-expanding perturbations (notably `visual`, e.g. `w`→`vv`) can push a
small number of documents onto a second page. `scripts/finalize_dataset.py`
finds any document that renders to 2+ pages in *any* condition and trims trailing
words from the **source** until every condition fits on one page, then
regenerates that document's patches and markdown for all conditions from the
trimmed source (keeping conditions aligned).

```bash
python3 scripts/finalize_dataset.py \
    --source-dir data/c4_long/markdown \
    --dataset-dir data/c4_long_v20260824 \
    --config configs/perturbation_v20260824.json \
    --seed 20260824
```

Trims are minimal (typically 2–4% of trailing words on ~2–3% of documents) and
are recorded in `data/c4_long_v20260824/trim_log.json` for auditability.

---

## Step 4 — Render to single-page PDFs

`scripts/markdown_to_pdf_converter.py` renders each ground-truth markdown file to
a PDF using **pandoc** (markdown → HTML) and **WeasyPrint** (HTML → PDF) with the
**dense** stylesheet ([`assets/css_dense.css`](assets/css_dense.css): 9pt,
1.2 line-height, 0.5in margins). CJK fonts are applied automatically by language.

```bash
python3 scripts/markdown_to_pdf_converter.py \
    --input-dir data/c4_long_v20260824/markdown \
    --output-dir data/c4_long_v20260824/pdf \
    --style dense
```

Output: `data/c4_long_v20260824/pdf/{method}/{lang}/*.pdf` — these are the images
presented to each model. **The dense style is required** to reproduce the
single-page layout the benchmark depends on.

---

## Evaluation

Running OCR/VLM models and scoring their transcriptions is described separately
in **[EVALUATION.md](EVALUATION.md)**, which documents the prediction output
format the scorer expects and the metrics (WER / EDS / F1). This repository does
not include model-running code; you produce predictions with whatever model and
runtime you choose, in the documented format, and score them with
`scripts/evaluate.py`.

---

## Determinism summary

| Step | Deterministic? | Notes |
|---|---|---|
| 1. Source extraction | Discovery run: order-dependent. Exact: `--from-manifest` re-fetches by `(shard, line_index)` | Freeze `data/c4_long/markdown/` + `source_manifest.json` as the reproducible input |
| 2. Perturbation | ✅ Yes | Per-`(doc,method)` md5 seeding; byte-identical re-runs |
| 3. Trim-to-fit | ✅ Yes (given renderer) | Trim amounts recorded in `trim_log.json` |
| 4. PDF render | ⚠️ Renderer-version sensitive | Pin `weasyprint`/`pandoc`/font versions for byte-exact PDFs |

See [`README.md`](README.md) for licensing and attribution, including C4 /
Common Crawl terms that govern the source text.
