# DoVLMsRead — FaithC4 benchmark construction

**Project page: https://gwanglee.github.io/DoVLMsRead/** &nbsp;|&nbsp;
[Paper (arXiv)](https://arxiv.org/abs/2607.21617) &nbsp;|&nbsp;
[Data creation](DATA_CREATION.md) &nbsp;|&nbsp;
[Evaluation](EVALUATION.md)

Reproducible code for building **FaithC4**, the benchmark from the paper
**"Do VLMs Read or Rewrite? On Transcription Faithfulness in Vision-Language
Models"** ([arXiv:2607.21617](https://arxiv.org/abs/2607.21617)). FaithC4 tests
whether vision–language and OCR models faithfully **read** the text present in a
document image, or silently **rewrite** it into more plausible text using their
language prior.

The benchmark is built by taking clean public web text (C4), applying controlled,
calibrated character-level perturbations (scramble / random / visual look-alikes),
rendering the result to single-page PDFs, and measuring how much each model's
transcription drifts from the known ground truth on perturbed vs. clean text.

## Paper summary

Vision-Language Models (VLMs) are increasingly used in place of traditional OCR
pipelines for document understanding. The paper shows they do not always act as
faithful transcribers: **when text is imperfect, VLMs often rewrite it into a
more plausible form** — a behavior that clean-text OCR benchmarks cannot detect.

To measure this, the paper introduces **FaithC4**, a multilingual perturbation
benchmark of **1,455 single-page documents** (English, Chinese, Korean) with
three perturbation families: **scramble**, **random substitution**, and
**visually similar substitution**. It is used to evaluate **15 systems** spanning
general-purpose VLMs, OCR-specialized VLMs, and traditional OCR pipelines.

**Key findings:**

- The three system categories differ in WER degradation under perturbation (on
  English): general-purpose VLMs degrade by **up to 6.9 points**, OCR-specialized
  VLMs by **0.1–3.4 points**, and traditional OCR by **less than 0.8 points**.
- Probing Qwen3-VL-4B layer by layer reveals a consistent mechanism: rewriting
  fires only when a perturbed word's **final-layer FFN representation stays close
  to the original encoding**; when the representation diverges enough, the model
  transcribes faithfully.
- **Word length** affects the rewriting rate: short words (4–6 characters) are
  rewritten up to **10%** of the time, with a sharp cutoff at **8 characters**,
  above which rewriting drops to ~0%.

This repository provides the code to **construct the FaithC4 benchmark** and
**evaluate** transcription faithfulness (see [DATA_CREATION.md](DATA_CREATION.md)
and [EVALUATION.md](EVALUATION.md)).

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

## Quickstart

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

See **[DATA_CREATION.md](DATA_CREATION.md)** for the full walkthrough and a
determinism summary.

To score model predictions against the ground truth, see
**[EVALUATION.md](EVALUATION.md)** — it documents the required prediction output
format and the metrics (WER / EDS / F1):

```bash
pip install python-Levenshtein
python3 scripts/evaluate.py \
    --pred-dir predictions \
    --gt-dir   data/c4_long_v20260824/markdown \
    --out-dir  results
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

