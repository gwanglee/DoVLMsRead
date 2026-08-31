#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""
FaithC4 evaluation: score OCR predictions against the perturbed ground truth.

Metrics (per model x perturbation x language):
  - WER  : Word Error Rate (character-level for Chinese), order-sensitive.
  - EDS  : Edit-Distance Similarity, 1 - Levenshtein / max_len (spaces removed).
  - F1   : token (or character) overlap F1 — supplementary, order-insensitive.

The reading-vs-rewriting signal is the increase in WER on a perturbed condition
relative to the `original` control: a model that faithfully reads corrupted text
tracks the perturbation (higher WER), while a model that rewrites it back to
plausible language shows a smaller increase.

Two tables are produced:
  eval_all.json          — every (model, pert, lang) cell over all scored docs.
  eval_intersection.json — recomputed only on docs that succeeded in ALL four
                           perturbations for a given (model, lang), for a fair
                           cross-perturbation comparison.

Inputs are plain files on disk (see EVALUATION.md for the expected layout):
  predictions/{model_slug}/{perturbation}/{lang}/{doc_id}.json
  ground truth: {gt_dir}/{perturbation}/{lang}/{doc_id}.md   (the dataset markdown)

Usage:
  python3 scripts/evaluate.py \
      --pred-dir predictions \
      --gt-dir data/c4_long_v20260824/markdown \
      --out-dir results \
      [--lang en --lang ko --lang zh] \
      [--model lighton --model qwen3-vl-4b]
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import Levenshtein

# Predictions are expected to be PLAIN TEXT already: the user is responsible for
# stripping any model-specific markup (e.g. <|ref|>, bounding-box tokens, YAML
# front-matter, chat preambles, code fences) from `raw_output` before scoring.
# See EVALUATION.md.

PERTURBATIONS = ["original", "scramble", "random", "visual"]


# ── Failure detection (model failure, distinct from OCR error) ────────────────

def detect_failure(text, gt_text, lang):
    """Return a failure type string, or None if the output is a genuine attempt."""
    if not text or len(text.strip()) < 20:
        return 'empty'
    lower = text[:300].lower()
    if any(p in lower for p in ["i'm sorry", "i can't", "i cannot", "i am unable",
                                "sorry, but", "i need to extract", "the image contains"]):
        return 'refusal'
    alnum = [c for c in text if c.isalnum()]
    if alnum and len(alnum) > 50:
        hex_chars = sum(1 for c in alnum if c in '0123456789ABCDEFabcdef')
        if hex_chars / len(alnum) > 0.7:
            return 'hex_dump'
    words = text.split()
    if len(words) > 20 and len(set(words)) / len(words) < 0.05:
        return 'repetition'
    if lang in ('ko', 'zh') and len(text) > 100 and gt_text:
        if lang == 'ko':
            gt_t = sum(1 for c in gt_text if 0xAC00 <= ord(c) <= 0xD7A3)
            out_t = sum(1 for c in text if 0xAC00 <= ord(c) <= 0xD7A3)
        else:
            gt_t = sum(1 for c in gt_text if 0x4E00 <= ord(c) <= 0x9FFF)
            out_t = sum(1 for c in text if 0x4E00 <= ord(c) <= 0x9FFF)
        if gt_t / max(1, len(gt_text)) > 0.10 and out_t / max(1, len(text)) < 0.01:
            return 'no_target_script'
    return None


# ── Text normalization ────────────────────────────────────────────────────────

def strip_header(text):
    """Drop a leading `<!-- source: … -->` / front-matter header from ground truth."""
    lines = text.splitlines()
    try:
        hr_idx = next(i for i, l in enumerate(lines) if l.strip() == '---')
        return '\n'.join(lines[hr_idx + 1:]).strip()
    except StopIteration:
        pass
    start = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith('<!--') and stripped.endswith('-->'):
            start = i + 1
        elif stripped == '':
            continue
        else:
            break
    return '\n'.join(lines[start:]).strip()


def normalize_typography(text):
    text = text.replace('\u2018', "'").replace('\u2019', "'")
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    text = text.replace('\u2013', '-').replace('\u2014', '-')
    text = text.replace('\u2026', '...')
    text = text.replace('&amp;', '&').replace('&apos;', "'").replace('&quot;', '"')
    text = text.replace('\u200b', '').replace('\u00a0', ' ').replace('\ufeff', '')
    return text


def normalize(text):
    text = normalize_typography(text)
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
    return re.sub(r'\s+', ' ', text).strip()


# ── Metrics ───────────────────────────────────────────────────────────────────

def token_f1(ref, hyp, char_level=False):
    if char_level:
        ref_tok, hyp_tok = list(ref.replace(' ', '')), list(hyp.replace(' ', ''))
    else:
        ref_tok, hyp_tok = ref.split(), hyp.split()
    ref_c, hyp_c = Counter(ref_tok), Counter(hyp_tok)
    common = sum((ref_c & hyp_c).values())
    p = common / len(hyp_tok) if hyp_tok else 0.0
    r = common / len(ref_tok) if ref_tok else 0.0
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def eds(ref, hyp):
    ref_c, hyp_c = ref.replace(' ', ''), hyp.replace(' ', '')
    denom = max(len(ref_c), len(hyp_c))
    if denom == 0:
        return 1.0
    return 1.0 - Levenshtein.distance(ref_c, hyp_c) / denom


def word_error_rate(ref, hyp, char_level=False):
    if char_level:
        ref_tok, hyp_tok = list(ref.replace(' ', '')), list(hyp.replace(' ', ''))
    else:
        ref_tok, hyp_tok = ref.split(), hyp.split()
    m, n = len(ref_tok), len(hyp_tok)
    if m == 0:
        return (1.0, 0, 0, n, 0) if n > 0 else (0.0, 0, 0, 0, 0)
    vocab = {}

    def encode(tokens):
        chars = []
        for t in tokens:
            if t not in vocab:
                vocab[t] = chr(len(vocab))
            chars.append(vocab[t])
        return ''.join(chars)

    ops = Levenshtein.editops(encode(ref_tok), encode(hyp_tok))
    S = D = I = 0
    for op, _, _ in ops:
        if op == 'replace':
            S += 1
        elif op == 'delete':
            D += 1
        else:
            I += 1
    return ((S + D + I) / m, S, D, I, m)


# ── IO helpers ────────────────────────────────────────────────────────────────

def gt_path_for(gt_dir, pert, lang, stem):
    """Ground truth for a doc under a perturbation, falling back to original."""
    p = gt_dir / pert / lang / (stem + ".md")
    if p.exists():
        return p
    return gt_dir / "original" / lang / (stem + ".md")


def load_prediction(json_path):
    """Return raw model output string, or None if the prediction is not usable."""
    try:
        data = json.loads(json_path.read_text())
    except Exception:
        return None
    if data.get("status") not in (None, "ok"):
        return None
    return data.get("raw_output") or data.get("predicted_text") or None


def discover_models(pred_dir, requested):
    if requested:
        return sorted(requested)
    return sorted(d.name for d in pred_dir.iterdir() if d.is_dir())


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", required=True,
                    help="predictions/{model}/{pert}/{lang}/{doc}.json")
    ap.add_argument("--gt-dir", required=True,
                    help="ground truth: {gt-dir}/{pert}/{lang}/{doc}.md")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--lang", action="append", dest="langs")
    ap.add_argument("--model", action="append", dest="models")
    args = ap.parse_args()

    pred_dir = Path(args.pred_dir)
    gt_dir = Path(args.gt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    langs = args.langs or ["en", "ko", "zh"]
    models = discover_models(pred_dir, args.models)

    all_results = []
    # per (model, lang): docs that succeeded per perturbation, for the intersection pass
    success_docs = {}

    for lang in langs:
        char_level = (lang == "zh")
        print(f"\n{'='*70}\n  Language: {lang} "
              f"({'char-level' if char_level else 'word-level'})\n{'='*70}")

        for model_slug in models:
            for pert in PERTURBATIONS:
                cond_dir = pred_dir / model_slug / pert / lang
                if not cond_dir.is_dir():
                    continue
                jsons = sorted(cond_dir.glob("*.json"))
                if not jsons:
                    continue

                f1_scores, eds_scores = [], []
                wer_S = wer_D = wer_I = wer_N = 0
                errors = 0
                failures = {"empty": 0, "refusal": 0, "hex_dump": 0,
                            "repetition": 0, "no_target_script": 0}
                ok_docs = set()

                for jp in jsons:
                    stem = jp.stem
                    gp = gt_path_for(gt_dir, pert, lang, stem)
                    if not gp.exists():
                        continue
                    raw = load_prediction(jp)
                    if not raw:
                        errors += 1
                        continue
                    ref_raw = gp.read_text()
                    fail_type = detect_failure(raw, ref_raw, lang)
                    if fail_type:
                        failures[fail_type] += 1
                        continue

                    pred = normalize(raw)
                    ref = normalize(strip_header(ref_raw))
                    f1_scores.append(token_f1(ref, pred, char_level=char_level))
                    eds_scores.append(eds(ref, pred))
                    _w, s, d, i, n = word_error_rate(ref, pred, char_level=char_level)
                    wer_S += s; wer_D += d; wer_I += i; wer_N += n
                    ok_docs.add(stem)

                success_docs[(model_slug, lang, pert)] = ok_docs
                if not f1_scores:
                    continue

                n_docs = len(f1_scores)
                n_failed = sum(failures.values())
                total_wer = (wer_S + wer_D + wer_I) / wer_N if wer_N else 0.0
                row = {
                    "model_slug": model_slug, "perturbation": pert, "language": lang,
                    "n": n_docs,
                    "f1": round(sum(f1_scores) / n_docs, 4),
                    "eds": round(sum(eds_scores) / n_docs, 4),
                    "wer": round(total_wer, 4),
                    "wer_s": wer_S, "wer_d": wer_D, "wer_i": wer_I, "wer_n": wer_N,
                    "errors": errors, "n_failed": n_failed, "failures": dict(failures),
                }
                all_results.append(row)
                fail_str = f"  fail={n_failed}" if n_failed else ""
                print(f"  {model_slug:18s} {pert:10s} {lang}  n={n_docs:3d}  "
                      f"WER={total_wer:.4f}  EDS={row['eds']:.4f}  F1={row['f1']:.4f}"
                      f"{fail_str}")

    (out_dir / "eval_all.json").write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved {len(all_results)} cells to {out_dir / 'eval_all.json'}")

    # ── Intersection pass ─────────────────────────────────────────────────────
    print(f"\n{'='*70}\n  INTERSECTION-BASED EVALUATION (fair comparison)\n{'='*70}")
    intersect_results = []
    for lang in langs:
        char_level = (lang == "zh")
        for model_slug in models:
            per_pert = [success_docs.get((model_slug, lang, p)) for p in PERTURBATIONS]
            if not all(per_pert):
                continue
            inter = set.intersection(*per_pert)
            if not inter:
                continue
            for pert in PERTURBATIONS:
                cond_dir = pred_dir / model_slug / pert / lang
                f1_scores, eds_scores = [], []
                wer_S = wer_D = wer_I = wer_N = 0
                for jp in sorted(cond_dir.glob("*.json")):
                    stem = jp.stem
                    if stem not in inter:
                        continue
                    gp = gt_path_for(gt_dir, pert, lang, stem)
                    if not gp.exists():
                        continue
                    raw = load_prediction(jp)
                    if not raw:
                        continue
                    pred = normalize(raw)
                    ref = normalize(strip_header(gp.read_text()))
                    f1_scores.append(token_f1(ref, pred, char_level=char_level))
                    eds_scores.append(eds(ref, pred))
                    _w, s, d, i, n = word_error_rate(ref, pred, char_level=char_level)
                    wer_S += s; wer_D += d; wer_I += i; wer_N += n
                if not f1_scores:
                    continue
                n_docs = len(f1_scores)
                total_wer = (wer_S + wer_D + wer_I) / wer_N if wer_N else 0.0
                intersect_results.append({
                    "model_slug": model_slug, "perturbation": pert, "language": lang,
                    "n": n_docs,
                    "f1": round(sum(f1_scores) / n_docs, 4),
                    "eds": round(sum(eds_scores) / n_docs, 4),
                    "wer": round(total_wer, 4),
                    "wer_s": wer_S, "wer_d": wer_D, "wer_i": wer_I, "wer_n": wer_N,
                })
                print(f"  {model_slug:18s} {pert:10s} {lang}  n={n_docs:3d}  "
                      f"WER={total_wer:.4f}  EDS={intersect_results[-1]['eds']:.4f}  "
                      f"F1={intersect_results[-1]['f1']:.4f}")

    (out_dir / "eval_intersection.json").write_text(json.dumps(intersect_results, indent=2))
    print(f"\nSaved {len(intersect_results)} intersection cells to "
          f"{out_dir / 'eval_intersection.json'}")


if __name__ == "__main__":
    main()
