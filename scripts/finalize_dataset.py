# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Stage 3: Trim-to-fit finalizer.

For any source document whose rendered PDF spills onto a second page in ANY
condition (original / scramble / random / visual), trim trailing words from the
SOURCE text until every condition fits on a single page, then regenerate the
patches + perturbed markdown for all conditions from the trimmed source.

This keeps all conditions of a document aligned (they all derive from the same
trimmed source) and the whole dataset uniformly single-page. The trim amounts
are recorded to trim_log.json inside the dataset directory so the finalization
is auditable and can be replayed independently of the WeasyPrint version.

Deterministic: uses the same per-(doc, method) md5 seeding as generate_dataset.py.

Usage:
  python3 scripts/finalize_dataset.py \
      --source-dir data/c4_long/markdown \
      --dataset-dir data/c4_long_v20260824 \
      --config configs/perturbation_v20260824.json \
      --seed 20260824
"""
import argparse
import hashlib
import importlib.util
import json
import logging
import random
import tempfile
from pathlib import Path

import fitz  # PyMuPDF — for page counting

REPO = Path(__file__).resolve().parent.parent

# perturbation primitives
_spec = importlib.util.spec_from_file_location("mpg", str(REPO / "scripts/markdown_patch_generator.py"))
_mpg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mpg)

# renderer
_rspec = importlib.util.spec_from_file_location("mpdf", str(REPO / "scripts/markdown_to_pdf_converter.py"))
_mpdf = importlib.util.module_from_spec(_rspec)
_rspec.loader.exec_module(_mpdf)

TRIM_STEP = 0.02   # trim 2% of words per iteration
MAX_TRIM = 0.30    # never trim more than 30% of the document

# module-level current seed, set immediately before each primitive call
_current_seed = 0


def stable_seed(doc_id, method, base_seed):
    return (base_seed + int(hashlib.md5(f"{doc_id}::{method}".encode()).hexdigest(), 16)) % (2 ** 31)


def split_header(text):
    """Separate the leading provenance/comment header from the body."""
    lines = text.splitlines()
    hdr, i = [], 0
    for i, l in enumerate(lines):
        if l.strip().startswith("<!--") and "-->" in l:
            hdr.append(l)
        elif l.strip() == "":
            hdr.append(l)
        else:
            break
    return "\n".join(hdr), "\n".join(lines[i:])


def apply_patches(text, patches):
    for p in sorted(patches, key=lambda x: x["position"][0], reverse=True):
        s, e = p["position"]
        if text[s:e] == p["original"]:
            text = text[:s] + p["replacement"] + text[e:]
    return text


def gen_patches(full_text, method, script, lang, config, cjk_map):
    params = config["languages"][lang]["params"][method]
    cjk = cjk_map if lang == "zh" else {}
    rng = random.Random(_current_seed)
    random.setstate(rng.getstate())
    return _mpg.generate_patches_for_doc(
        full_text, method, script,
        params["change_ratio"], params["char_change_ratio"],
        params["min_word_length"], cjk,
    )


def render_pagecount(md_text, lang):
    """Render md to a temp PDF with dense style and return its page count."""
    logger = logging.getLogger("finalize")
    logger.addHandler(logging.NullHandler())
    with tempfile.TemporaryDirectory() as td:
        mdp = Path(td) / "doc.md"
        mdp.write_text(md_text, encoding="utf-8")
        ok = _mpdf.convert_file(mdp, Path(td), "dense", lang, None, logger)
        out = Path(td) / "doc.pdf"
        if not ok or not out.exists():
            return 99
        doc = fitz.open(str(out))
        n = len(doc)
        doc.close()
        return n


def main():
    global _current_seed
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", default="data/c4_long/markdown")
    ap.add_argument("--dataset-dir", default="data/c4_long_v20260824")
    ap.add_argument("--config", default="configs/perturbation_v20260824.json")
    ap.add_argument("--seed", type=int, default=20260824)
    args = ap.parse_args()

    config = json.loads((REPO / args.config).read_text())
    cjk_map = json.loads((REPO / "scripts/cjk_confusables_v3.json").read_text())
    src = REPO / args.source_dir
    gen = REPO / args.dataset_dir

    trims = []
    for lang_dir in sorted(d for d in src.iterdir() if d.is_dir()):
        lang = lang_dir.name
        lang_cfg = config["languages"].get(lang)
        if not lang_cfg:
            continue
        methods = lang_cfg["methods"]

        for src_path in sorted(lang_dir.glob("*.md")):
            stem = src_path.stem
            full = src_path.read_text(encoding="utf-8")
            hdr, body = split_header(full)
            words = body.split()
            n0 = len(words)
            script = _mpg.detect_script(full)

            # First check: does this doc already fit on one page in every condition?
            def max_pages_for(keep):
                trimmed_body = " ".join(words[:keep])
                trimmed_full = (hdr + "\n" + trimmed_body) if hdr else trimmed_body
                mp = 1
                for method in methods:
                    if method == "original":
                        md = trimmed_full
                    else:
                        globals()["_current_seed"] = stable_seed(stem, method, args.seed)
                        patches = gen_patches(trimmed_full, method, script, lang, config, cjk_map)
                        md = apply_patches(trimmed_full, patches)
                    pg = render_pagecount(md, lang)
                    if pg > mp:
                        mp = pg
                return mp, trimmed_full

            keep = n0
            mp, trimmed_full = max_pages_for(keep)
            if mp <= 1:
                continue  # no trim needed

            # Iterate: trim until all conditions fit one page (or we hit MAX_TRIM)
            while mp > 1 and keep > int(n0 * (1 - MAX_TRIM)):
                keep = int(keep * (1 - TRIM_STEP))
                mp, trimmed_full = max_pages_for(keep)

            trims.append({"lang": lang, "stem": stem, "orig_words": n0,
                          "kept_words": keep, "final_max_pages": mp})
            print(f"  {lang}/{stem[:40]}: {n0}->{keep} words, max_pages={mp}", flush=True)

            # Rewrite the trimmed source's patches + markdown for all conditions
            for method in methods:
                if method == "original":
                    md = trimmed_full
                    patches = []
                else:
                    globals()["_current_seed"] = stable_seed(stem, method, args.seed)
                    patches = gen_patches(trimmed_full, method, script, lang, config, cjk_map)
                    md = apply_patches(trimmed_full, patches)

                pdir = gen / "patches" / method / lang
                pdir.mkdir(parents=True, exist_ok=True)
                (pdir / f"{stem}_patch.json").write_text(json.dumps({
                    "document_id": stem, "method": method, "script": script,
                    "seed": args.seed,
                    "trimmed_from_words": n0, "kept_words": keep,
                    "params": lang_cfg["params"][method] if method != "original" else None,
                    "confusables_map": ("cjk_confusables_v3.json" if (lang == "zh" and method == "visual") else None),
                    "replacements_made": len(patches), "patches": patches,
                }, ensure_ascii=False), encoding="utf-8")

                mdir = gen / "markdown" / method / lang
                mdir.mkdir(parents=True, exist_ok=True)
                (mdir / f"{stem}.md").write_text(md, encoding="utf-8")

    (gen).mkdir(parents=True, exist_ok=True)
    (gen / "trim_log.json").write_text(json.dumps(trims, indent=2), encoding="utf-8")
    print(f"\nTrimmed {len(trims)} docs. Log: {gen / 'trim_log.json'}")
    print("Next: render PDFs for the whole dataset with markdown_to_pdf_converter.py --style dense.")


if __name__ == "__main__":
    main()
