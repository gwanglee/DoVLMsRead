<div align="center">

# Do VLMs Read or Rewrite?

### On Transcription Faithfulness in Vision-Language Models

Gwang Gook Lee · Kenan Emir Ak · Jay Mohta · Yan Xu · Dimitrios Dimitriadis

Amazon.com

[![Findings of EMNLP 2026](https://img.shields.io/badge/Findings%20of%20EMNLP-2026-8a2be2.svg)](https://arxiv.org/abs/2607.21617)
[![Paper](https://img.shields.io/badge/paper-arXiv%3A2607.21617-b31b1b.svg)](https://arxiv.org/abs/2607.21617)
[![Project page](https://img.shields.io/badge/project-page-1f6feb.svg)](https://gwanglee.github.io/DoVLMsRead/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](requirements.txt)

**[Project page](https://gwanglee.github.io/DoVLMsRead/)** ·
**[Paper (arXiv)](https://arxiv.org/abs/2607.21617)** ·
**[Dataset construction](DATA_CREATION.md)** ·
**[Evaluation](EVALUATION.md)**

**📣 Accepted to [Findings of EMNLP 2026](https://2026.emnlp.org/).**

</div>

Vision-language models are replacing OCR pipelines for document understanding —
but they do not always *read*. When the text on the page is imperfect, a VLM
often **rewrites it into something more plausible**: shown the typo
*"prbolem"*, it returns *"problem"*. Clean-text OCR benchmarks cannot detect
this behavior. **FaithC4** is built to measure it.

<p align="center">
  <img src="docs/static/images/dataset-main.png" width="85%" alt="FaithC4 dataset creation process">
</p>

<p align="center">
  <sub>
    Source text from C4 is perturbed at the word level (scramble, visual, or random),
    producing modified ground truth. The perturbed text is rendered as a document image and
    passed to a VLM for transcription. Comparing the transcription against the perturbed
    ground truth reveals whether the model faithfully reads the modified text or
    "rewrites" it back to the original.
  </sub>
</p>

This repository provides the code to **construct the FaithC4 benchmark** and to
**score transcription faithfulness**.

## Key findings

- **Three tiers of faithfulness.** Across 15 systems, perturbed text degrades
  transcription accuracy by an amount that tracks the strength of the model's
  language prior: general-purpose VLMs **up to 6.9 WER pp** on English,
  OCR-specialized VLMs **0.1–3.4 pp**, traditional OCR **<0.8 pp**.
- **Not an English artifact.** The same ordering holds across **English,
  Chinese, and Korean**, three typologically diverse scripts — though *which*
  perturbation type does the most damage differs by script.
- **Errors spread beyond the perturbation.** Corrupting only 5% of characters
  raises errors on the *unperturbed* remainder of the page by as much as
  **7.3×** versus the clean baseline for general VLMs. Transcription cost cannot
  be estimated from the perturbation rate alone.
- **Rewriting is gated internally.** Probing Qwen3-VL-4B layer by layer,
  rewriting fires only when the perturbed word's **final-layer FFN
  representation stays close** to the original encoding. Short words (4–6 chars)
  are rewritten up to 10% of the time, dropping to **0% above 7 characters**.

## The benchmark

**1,455 single-page documents** rendered as dense PDFs (9pt serif, 1.2
line-height), in four conditions:

| Condition | Definition | Example |
|---|---|---|
| **Original** | Unmodified document; the control baseline. | `standard` |
| **Scramble** | Interior characters shuffled, first and last preserved. | `sdanartd` |
| **Random** | Characters replaced at random from the same script. | `xkpmewqi` |
| **Visual** | Characters replaced with visually similar look-alikes. | `stsndord` |

| Statistic | English | Chinese | Korean |
|---|--:|--:|--:|
| Documents | 500 | 500 | 455 |
| Characters / doc | 3,531 ± 146 | 1,626 ± 135 | 2,214 ± 250 |
| Perturbation units / doc | 599 ± 51 | 250 ± 69 | 447 ± 86 |
| Change rate — scramble | 5.15% | — | 4.81% |
| Change rate — random | 5.08% | 4.98% | 5.04% |
| Change rate — visual | 5.20% | 5.03% | 4.65% |

Perturbation units are whitespace-delimited words (EN, KO) or non-overlapping
4-character windows (ZH, which lacks word boundaries). Only words of at least 4
characters are eligible. Chinese has no scramble condition — reordering CJK
characters stays linguistically plausible. Intensity is calibrated so every
language and condition changes **~5% of characters** (4.65–5.20% across all
eight language–condition pairs), which is what makes degradation comparable
across scripts.

**The perturbed text is the ground truth**, so any drift back toward the
original is measurable rewriting rather than ordinary OCR error.

## Quickstart

FaithC4 is distributed as **code, not files**: the source text belongs to C4 /
Common Crawl, so this repository ships the construction pipeline plus a source
manifest and you build the documents locally. Everything downstream of the
source corpus is deterministic — a fixed seed gives byte-identical
perturbations on every run.

```bash
pip install -r requirements.txt
sudo apt-get install -y pandoc fonts-noto-cjk   # Debian/Ubuntu example

# 1. Fetch source corpus from the public C4 dataset
python3 scripts/extract_onepage_long.py --docs-per-lang 500 --lang en ko zh

# 2. Generate deterministic perturbations (seed = 20260824)
python3 scripts/generate_dataset.py \
    --source-dir data/c4_long/markdown \
    --output-dir data/c4_long_v20260824 \
    --config configs/perturbation_v20260824.json --seed 20260824

# 3. Trim any 2-page documents to a uniform single page
python3 scripts/finalize_dataset.py \
    --source-dir data/c4_long/markdown \
    --dataset-dir data/c4_long_v20260824 \
    --config configs/perturbation_v20260824.json --seed 20260824

# 4. Render the ground-truth markdown to single-page PDFs
python3 scripts/markdown_to_pdf_converter.py \
    --input-dir data/c4_long_v20260824/markdown \
    --output-dir data/c4_long_v20260824/pdf --style dense
```

To rebuild *our exact* document set, replay the committed source manifest with
`--from-manifest`: it records each document's URL and its `(shard, line_index)`
position inside the static, versioned C4 shards — positions and URLs only, no C4
text. Dataset version `v20260824`, global seed `20260824`.

See **[DATA_CREATION.md](DATA_CREATION.md)** for the full walkthrough,
per-language length targets, the perturbation primitives, and a determinism
summary.

## Evaluation

This repository includes the scorer but **no model-inference code**: run
whatever model and runtime you like, write one plain-text JSON prediction per
document in the documented layout, and the evaluator scores it unchanged.

```bash
pip install python-Levenshtein
python3 scripts/evaluate.py \
    --pred-dir predictions \
    --gt-dir   data/c4_long_v20260824/markdown \
    --out-dir  results
```

It reports **WER/CER**, **EDS**, and F1 per *(model, perturbation, language)*,
screens out model failures (empty output, refusals, repetition loops, script
mismatch), and emits an intersection view over documents that succeeded in all
four conditions.

> **FaithC4's signal is the increase in WER on a perturbed condition relative to
> that model's own `original` control.** A faithful reader tracks the
> perturbation and shows a large increase; a rewriter shows a small one, because
> it is "correcting" text that was never there.

See **[EVALUATION.md](EVALUATION.md)** for the exact prediction format and
directory layout, metric definitions, failure detection, and the output files.

## What's here

```
DoVLMsRead/
├── README.md                 # this file
├── LICENSE                   # Apache License 2.0
├── NOTICE                    # copyright notice + data attribution
├── DATA_CREATION.md          # end-to-end data-creation walkthrough
├── EVALUATION.md             # prediction output format + scoring
├── requirements.txt          # Python dependencies
├── configs/
│   └── perturbation_v20260824.json   # per-language perturbation calibration
├── assets/
│   └── css_dense.css         # dense single-page render stylesheet
├── docs/                     # project page (GitHub Pages source)
│   ├── index.html
│   └── static/               # css + figures
└── scripts/
    ├── extract_onepage_long.py       # 1. fetch C4 → 1-page source corpus
    ├── generate_dataset.py           # 2. seeded perturbation generation
    ├── markdown_patch_generator.py   #    perturbation primitives (EN/KO/ZH)
    ├── finalize_dataset.py           # 3. trim-to-fit (uniform 1 page)
    ├── markdown_to_pdf_converter.py  # 4. render markdown → dense PDF
    ├── evaluate.py                   # 5. score predictions (WER / EDS / F1)
    └── cjk_confusables_v3.json       #    CJK visual look-alike map
```

## Citation

```bibtex
@misc{lee2026dovlms,
  title         = {Do VLMs Read or Rewrite? On Transcription Faithfulness in Vision-Language Models},
  author        = {Lee, Gwang Gook and Ak, Kenan Emir and Mohta, Jay and Xu, Yan and Dimitriadis, Dimitrios},
  year          = {2026},
  eprint        = {2607.21617},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2607.21617}
}
```

## License

The code in this repository is licensed under the **Apache License, Version
2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

```
Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
```

### Data attribution

This repository contains **code only**. It does not redistribute any dataset or
model weights. FaithC4 is *built* from the **Colossal Clean Crawled Corpus
(C4)**, derived from Common Crawl, which the pipeline fetches from its public
source at build time — C4's own terms govern that text
([allenai/c4](https://huggingface.co/datasets/allenai/c4),
[Common Crawl terms of use](https://commoncrawl.org/terms-of-use/)). Please cite
C4 alongside this work when using FaithC4.

The only tracked artifact under `data/` is
`data/c4_long/source_manifest.json`, which records document identifiers, source
URLs, and `(shard, line_index)` positions within the public C4 shards — **not
any C4 text**.
