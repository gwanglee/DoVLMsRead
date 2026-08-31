# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""FaithOCR reproducible dataset generator (release version v20260824).

Deterministic perturbation generation for the FaithOCR benchmark.
Given a fixed --seed and the source markdown corpus, this produces byte-identical
patches on every run, independent of thread scheduling (per-document RNG).

Perturbation methods:
  - scramble: shuffle interior chars of words (EN/KO only; CJK reordering stays plausible)
  - random:   replace with random chars of the same script
  - visual:   replace with visually-similar chars (Latin map / Hangul jamo / CJK confusables v3)

Rates are calibrated at CHAR-LEVEL (fraction of characters actually changed), targeting ~5%
per language. Per-language change_ratio comes from configs/perturbation_v20260824.json.

Usage:
  python3 scripts/generate_dataset.py \
      --source-dir data/c4_long/markdown \
      --output-dir data/c4_long_v20260824 \
      --config configs/perturbation_v20260824.json \
      --seed 20260824 [--dry-run]

Reproducibility: random.Random(seed + md5(doc_id + method)) per (doc, method).
md5 is used because Python's built-in hash() is salted per process (PYTHONHASHSEED).
"""
import argparse
import hashlib
import importlib.util
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATASET_VERSION = "v20260824"

# Load perturbation primitives from the original generator (algorithm unchanged)
_spec = importlib.util.spec_from_file_location(
    "mpg", str(REPO / "scripts" / "markdown_patch_generator.py"))
_mpg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mpg)


def stable_seed(doc_id: str, method: str, base_seed: int) -> int:
    """Deterministic per-(doc, method) seed, independent of PYTHONHASHSEED."""
    h = hashlib.md5(f"{doc_id}::{method}".encode("utf-8")).hexdigest()
    return (base_seed + int(h, 16)) % (2**31)


def strip_header(text: str):
    """Return (header, body). Header = leading comment/blank lines; body = rest.
    Patch positions from generate_patches_for_doc are relative to the text passed in,
    which here is the FULL text (matching original V1 behaviour for CJK files with no
    '---' marker). We patch the full text directly."""
    return text


def generate_for_doc(text, method, script, rng, params, cjk_map):
    """Deterministic wrapper: seed the module's global RNG, then call the primitive.
    Since the primitives use the global `random` module, we set its state from `rng`
    immediately before the call. Single-threaded execution guarantees no interleaving."""
    random.setstate(rng.getstate())
    patches = _mpg.generate_patches_for_doc(
        text, method, script,
        params["change_ratio"], params["char_change_ratio"],
        params["min_word_length"], cjk_map,
    )
    return patches


def apply_patches(text, patches):
    for p in sorted(patches, key=lambda x: x["position"][0], reverse=True):
        s, e = p["position"]
        if text[s:e] == p["original"]:
            text = text[:s] + p["replacement"] + text[e:]
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", default="data/c4_long/markdown")
    ap.add_argument("--output-dir", default="data/c4_long_v20260824")
    ap.add_argument("--config", default="configs/perturbation_v20260824.json")
    ap.add_argument("--seed", type=int, default=20260824)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = json.loads((REPO / args.config).read_text())
    src = REPO / args.source_dir
    out = REPO / args.output_dir

    # Confusables maps
    cjk_v3 = json.loads((REPO / "scripts" / "cjk_confusables_v3.json").read_text())

    lang_dirs = sorted([d for d in src.iterdir() if d.is_dir()])
    print(f"FaithOCR generator {DATASET_VERSION}  seed={args.seed}")
    print(f"Source: {src}  Output: {out}")

    manifest = {"dataset_version": DATASET_VERSION, "seed": args.seed, "languages": {}}

    for lang_dir in lang_dirs:
        lang = lang_dir.name
        lang_cfg = cfg["languages"].get(lang)
        if not lang_cfg:
            print(f"  [skip] {lang}: no config entry")
            continue
        methods = lang_cfg["methods"]
        docs = sorted(lang_dir.glob("*.md"))
        print(f"\n{lang}: {len(docs)} docs, methods={methods}")

        # per-method char-rate accounting
        rate_acc = {m: [0, 0] for m in methods}  # [changed, total]
        manifest["languages"][lang] = {"n_docs": len(docs), "methods": methods, "params": {}}

        for method in methods:
            params = lang_cfg["params"][method]
            manifest["languages"][lang]["params"][method] = params
            cjk_map = cjk_v3 if (lang == "zh" and method == "visual") else \
                      json.loads((REPO / "scripts" / "cjk_confusables_v3.json").read_text()) if lang == "zh" else {}

            for doc in docs:
                text = doc.read_text(encoding="utf-8")
                script = _mpg.detect_script(text)
                doc_id = doc.stem

                if method == "original":
                    patches = []
                else:
                    rng = random.Random(stable_seed(doc_id, method, args.seed))
                    patches = generate_for_doc(text, method, script, rng, params, cjk_map)

                # accounting (char-level)
                for p in patches:
                    for a, b in zip(p["original"], p["replacement"]):
                        if a != b:
                            rate_acc[method][0] += 1
                rate_acc[method][1] += sum(1 for c in text if c.strip())

                if args.dry_run:
                    continue

                # write patch
                patch_dir = out / "patches" / method / lang
                patch_dir.mkdir(parents=True, exist_ok=True)
                (patch_dir / f"{doc_id}_patch.json").write_text(json.dumps({
                    "document_id": doc_id, "method": method, "script": script,
                    "dataset_version": DATASET_VERSION, "seed": args.seed,
                    "seed_used": stable_seed(doc_id, method, args.seed) if method != "original" else None,
                    "params": params if method != "original" else None,
                    "confusables_map": ("cjk_confusables_v3.json" if (lang == "zh" and method == "visual") else None),
                    "replacements_made": len(patches),
                    "patches": patches,
                }, ensure_ascii=False), encoding="utf-8")

                # write perturbed markdown
                md_dir = out / "markdown" / method / lang
                md_dir.mkdir(parents=True, exist_ok=True)
                new_text = apply_patches(text, patches) if patches else text
                (md_dir / f"{doc_id}.md").write_text(new_text, encoding="utf-8")

        for method in methods:
            ch, tot = rate_acc[method]
            rate = 100 * ch / tot if tot else 0
            print(f"  {method:10s}: {rate:.2f}% char-level ({ch}/{tot})")

    if not args.dry_run:
        (out).mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"\nManifest: {out / 'manifest.json'}")
    else:
        print("\nDRY RUN — no files written.")


if __name__ == "__main__":
    main()
