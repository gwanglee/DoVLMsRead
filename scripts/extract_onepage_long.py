# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Stage 1: Extract 1-page LONG documents from the C4 dataset using dense CSS.

Streams documents from the public C4 corpus (allenai/c4 on HuggingFace),
keeps only those that render to exactly one page under the dense layout, and
writes the source markdown (with a `<!-- source: URL -->` provenance header).

Output:
  data/c4_long/markdown/{en,ko,zh}/*.md   the frozen source corpus
  data/c4_long/source_manifest.json        provenance for every kept document

Reproducibility
---------------
The default (discovery) mode selects documents dynamically: it scans C4 shards
from the top, filters by length/quality, and keeps the first N that render to a
single page. Which exact documents you get therefore depends on how many you
ask for — it is not framed as an exact rebuild.

To reproduce an EXACT source set, use the manifest written by a previous run:

  # discovery mode — selects documents and writes source_manifest.json
  python3 scripts/extract_onepage_long.py --docs-per-lang 500 --lang en ko zh

  # exact re-fetch — re-reads exactly the documents in the manifest, by position
  python3 scripts/extract_onepage_long.py --from-manifest data/c4_long/source_manifest.json

The manifest records, per document: doc_id, lang, url, shard, line_index,
n_chars. C4 on HuggingFace is a static, versioned dataset whose shards are fixed
`.json.gz` files, so a document is addressed exactly by its (shard, line_index)
position. Re-fetch mode reads that position directly and rewrites byte-identical
source markdown, so the downstream (deterministic) stages reproduce the same
dataset. The manifest holds only URLs and positions — it does not redistribute
any C4 text.

Requires: pandoc on PATH (or $PANDOC_BIN), weasyprint, pypdf, requests.
"""
import argparse
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import zlib
from pathlib import Path

from markdown_patch_generator import (
    extract_latin_words, extract_cjk_windows, extract_hangul_words, detect_script,
)


def _resolve_pandoc() -> str:
    env = os.environ.get("PANDOC_BIN")
    if env and Path(env).exists():
        return env
    found = shutil.which("pandoc")
    if found:
        return found
    raise FileNotFoundError(
        "pandoc not found. Install pandoc and ensure it is on PATH, "
        "or set the PANDOC_BIN environment variable to its location."
    )


PANDOC = _resolve_pandoc()
CSS_DIR = Path(__file__).parent.parent / 'assets'
_CJK_FONTS = {
    'zh': '"Noto Sans CJK SC", sans-serif',
    'ko': '"Noto Sans CJK KR", sans-serif',
}

# Higher targets for dense layout (~3× more than a normal 1-page doc)
TARGETS = {
    'en': (4000, 6500, 2500),
    'ko': (3200, 5000, 2000),
    'zh': (2200, 3500, 1200),
}

C4_SUBSET = {'English': 'en', 'Korean': 'ko', 'Chinese': 'zh'}
STYLE = 'dense'
DATA_ROOT = Path(__file__).parent.parent / 'data' / 'c4_long'
MANIFEST_DEFAULT = DATA_ROOT / 'source_manifest.json'
MIN_WORD_LENGTH = 4
MIN_ELIGIBLE = 10


def slugify(text, max_len=60):
    text = re.sub(r'[^\w\s-]', '', text).strip()
    text = re.sub(r'[\s_-]+', '_', text)
    return text[:max_len] if text else 'doc'


def make_doc_id(url, shard, line_index):
    """Stable, human-readable id from the URL slug plus the (shard, line) position."""
    return f"{slugify(re.sub(r'https?://', '', url))}_{shard:05d}_{line_index:06d}"


def count_eligible_words(text, min_word_length):
    script = detect_script(text)
    if script == 'latin':
        return len(list(extract_latin_words(text, min_word_length)))
    elif script == 'cjk':
        return len(list(extract_cjk_windows(text, window=max(4, min_word_length))))
    else:
        return len(list(extract_hangul_words(text, min_word_length)))


def build_css(lang_code):
    css_file = CSS_DIR / f'css_{STYLE}.css'
    base = css_file.read_text() if css_file.exists() else 'body { font-size: 9pt; line-height: 1.2; margin: 0.5in; }'
    if lang_code in _CJK_FONTS:
        base += f'\nbody {{ font-family: {_CJK_FONTS[lang_code]}; }}'
    return base


def render_pdf_and_count_pages(md_text, pdf_path, lang_code):
    from weasyprint import HTML, CSS
    from pypdf import PdfReader

    with tempfile.NamedTemporaryFile(suffix='.md', mode='w', encoding='utf-8', delete=False) as tmp:
        tmp.write(md_text)
        tmp_path = Path(tmp.name)
    try:
        r = subprocess.run(
            [str(PANDOC), str(tmp_path), '-t', 'html', '--standalone',
             '--metadata', f'lang={lang_code}'],
            capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            return 0
    except subprocess.TimeoutExpired:
        return 0
    finally:
        tmp_path.unlink(missing_ok=True)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    css = build_css(lang_code)
    try:
        HTML(string=r.stdout).write_pdf(str(pdf_path), stylesheets=[CSS(string=css)])
        return PdfReader(str(pdf_path)).get_num_pages()
    except Exception:
        return 0


def _shard_url(lang_code, shard):
    base_url = "https://huggingface.co/datasets/allenai/c4/resolve/main"
    if lang_code == 'en':
        return f"{base_url}/en/c4-train.{shard:05d}-of-01024.json.gz"
    return f"{base_url}/multilingual/c4-{lang_code}.tfrecord-{shard:05d}-of-01024.json.gz"


def _iter_shard_docs(lang_code, shard):
    """Yield (line_index, text, url) for each document in one C4 shard.

    `line_index` is the 0-based position of the document within the shard's
    decompressed JSON-lines stream. Since C4 shards are fixed published files,
    (shard, line_index) is a stable address for a document. Yields nothing on
    a fetch/decompress failure.
    """
    import requests
    url = _shard_url(lang_code, shard)
    try:
        r = requests.get(url, stream=True, timeout=60)
        if r.status_code != 200:
            return
        buf = io.BytesIO()
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            buf.write(chunk)
            if buf.tell() > 50_000_000:  # 50MB per shard max
                break
        r.close()
        buf.seek(0)
        d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        text_data = d.decompress(buf.read()).decode('utf-8', errors='ignore')
    except Exception as e:
        print(f"    shard {shard} error: {e}")
        return
    # Enumerate ALL lines so line_index is an absolute, stable position within
    # the shard (do not skip blank/invalid lines before counting).
    for line_index, line in enumerate(text_data.split('\n')):
        try:
            doc = json.loads(line)
        except Exception:
            continue
        text = (doc.get('text') or '').strip()
        if not text:
            continue
        yield line_index, text, doc.get('url', '')


def stream_c4_docs(lang_code, max_candidates, min_chars, safe_max):
    """Discovery mode: scan shards from the top, collect length/quality-filtered docs.
    Returns list of (n_chars, url, text, shard, line_index)."""
    candidates, seen_pos, shard = [], set(), 0
    while len(candidates) < max_candidates and shard < 1024:
        for line_index, text, doc_url in _iter_shard_docs(lang_code, shard):
            if len(candidates) >= max_candidates:
                break
            n = len(text)
            if n < min_chars or n > safe_max:
                continue
            if text.count('\ufffd') > n * 0.05:
                continue
            pos = (shard, line_index)
            if pos in seen_pos:
                continue
            seen_pos.add(pos)
            candidates.append((n, doc_url, text, shard, line_index))
        print(f"    shard {shard}: {len(candidates)} candidates so far")
        shard += 1
    return candidates


def fetch_by_manifest(entries):
    """Exact re-fetch: recover each manifest entry's document by (shard, line_index).

    entries: list of dicts with keys lang, shard, line_index (and url/doc_id).
    Returns dict (lang, shard, line_index) -> text for documents recovered.
    """
    # Group wanted (shard, line_index) positions by language.
    by_lang = {}
    for e in entries:
        by_lang.setdefault(e["lang"], set()).add((e["shard"], e["line_index"]))

    recovered = {}
    for lang_code, wanted in by_lang.items():
        remaining = set(wanted)
        shards_needed = sorted({s for s, _ in wanted})
        for shard in shards_needed:
            want_lines = {li for s, li in remaining if s == shard}
            if not want_lines:
                continue
            for line_index, text, _url in _iter_shard_docs(lang_code, shard):
                if line_index in want_lines:
                    recovered[(lang_code, shard, line_index)] = text
                    remaining.discard((shard, line_index))
                    want_lines.discard(line_index)
                    if not want_lines:
                        break
            found = len(wanted) - len(remaining)
            print(f"    [{lang_code}] shard {shard}: recovered {found}/{len(wanted)}")
        if remaining:
            sample = sorted(remaining)[:3]
            print(f"    [{lang_code}] WARNING: {len(remaining)} document(s) not found "
                  f"(C4 shards may have been re-published): positions {sample}...")
    return recovered


def _write_doc(md_dir, pdf_dir, doc_id, url, text, lang_code, check_page=True):
    """Write source markdown (and optionally verify single-page). Returns True if kept."""
    md_text = f"<!-- source: {url} -->\n\n{text}"
    if check_page:
        pdf_path = pdf_dir / f"{doc_id}.pdf"
        pages = render_pdf_and_count_pages(md_text, pdf_path, lang_code)
        if pages != 1 or count_eligible_words(text, MIN_WORD_LENGTH) < MIN_ELIGIBLE:
            pdf_path.unlink(missing_ok=True)
            return False
    md_dir.mkdir(parents=True, exist_ok=True)
    (md_dir / f"{doc_id}.md").write_text(md_text, encoding='utf-8')
    return True


def extract(docs_per_lang=500, max_candidates=2000, langs=None):
    """Discovery mode: select docs dynamically and write a source manifest."""
    base_md = DATA_ROOT / 'markdown'
    base_pdf = DATA_ROOT / 'pdf' / 'original'
    manifest = []

    subset = {k: v for k, v in C4_SUBSET.items() if langs is None or v in langs}
    for lang_name, lang_code in subset.items():
        target, safe_max, min_chars = TARGETS[lang_code]
        print(f"\n=== {lang_name} ({lang_code}) target={target} max={safe_max} min={min_chars} ===")
        print(f"  Streaming candidates (max {max_candidates})...")
        raw_candidates = stream_c4_docs(lang_code, max_candidates, min_chars, safe_max)

        # Sort by closeness to target length
        candidates = []
        for n, url, text, shard, line_index in raw_candidates:
            doc_id = make_doc_id(url, shard, line_index)
            candidates.append((abs(n - target), n, doc_id, url, text, shard, line_index))
        candidates.sort(key=lambda x: x[0])
        print(f"  {len(candidates)} candidates collected")

        md_dir = base_md / lang_code
        pdf_dir = base_pdf / lang_code
        kept = skipped = 0
        for _dist, n_chars, doc_id, url, text, shard, line_index in candidates:
            if kept >= docs_per_lang:
                break
            if _write_doc(md_dir, pdf_dir, doc_id, url, text, lang_code, check_page=True):
                manifest.append({"doc_id": doc_id, "lang": lang_code, "url": url,
                                 "shard": shard, "line_index": line_index,
                                 "n_chars": n_chars})
                kept += 1
                if kept % 50 == 0:
                    print(f"  kept {kept}/{docs_per_lang} (skipped {skipped})")
            else:
                skipped += 1
        print(f"  {lang_code}: {kept} docs saved ({skipped} skipped)")

    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_DEFAULT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                encoding='utf-8')
    print(f"\nWrote manifest ({len(manifest)} docs): {MANIFEST_DEFAULT}")
    print("Done. Statistics:")
    print_stats(base_md, base_pdf)


def reproduce_from_manifest(manifest_path, langs=None):
    """Exact re-fetch mode: recover documents by (shard, line_index)."""
    entries = json.loads(Path(manifest_path).read_text())
    if langs:
        entries = [e for e in entries if e["lang"] in langs]
    print(f"Reproducing {len(entries)} documents from {manifest_path}")

    recovered = fetch_by_manifest(entries)

    base_md = DATA_ROOT / 'markdown'
    base_pdf = DATA_ROOT / 'pdf' / 'original'
    written = missing = 0
    for e in entries:
        text = recovered.get((e["lang"], e["shard"], e["line_index"]))
        if text is None:
            missing += 1
            continue
        md_dir = base_md / e["lang"]
        pdf_dir = base_pdf / e["lang"]
        # Trust the manifest selection; skip the page-count re-check for speed.
        _write_doc(md_dir, pdf_dir, e["doc_id"], e["url"], text, e["lang"], check_page=False)
        written += 1
    print(f"\nReproduced {written} documents; {missing} not recovered.")
    if missing:
        print("Missing documents indicate the public C4 shards have been re-published "
              "since the manifest was created.")
    print_stats(base_md, base_pdf)


def print_stats(md_dir, pdf_dir):
    import statistics
    print(f"\n{'='*70}\n{'C4-LONG DATASET STATISTICS':^70}\n{'='*70}")
    for lang_code in ['en', 'ko', 'zh']:
        mds = sorted((md_dir / lang_code).glob('*.md'))
        if not mds:
            print(f"  {lang_code.upper()}: no docs")
            continue
        chars, words = [], []
        for md in mds:
            body = re.sub(r'<!--.*?-->\s*', '', md.read_text(), flags=re.DOTALL)
            chars.append(len(body))
            words.append(len(body.split()))
        print(f"\n  {lang_code.upper()} ({len(mds)} docs):")
        print(f"    chars : min={min(chars):,} max={max(chars):,} "
              f"mean={statistics.mean(chars):,.0f} median={statistics.median(chars):,.0f}")
        print(f"    words : min={min(words):,} max={max(words):,} "
              f"mean={statistics.mean(words):,.0f} median={statistics.median(words):,.0f}")
    print(f"{'='*70}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--docs-per-lang', type=int, default=500)
    p.add_argument('--max-candidates', type=int, default=2000)
    p.add_argument('--lang', nargs='*', help='Languages to process (default: all)')
    p.add_argument('--from-manifest', metavar='PATH',
                   help='Exact re-fetch: recover the documents listed in this manifest '
                        'by (shard, line_index) instead of discovering new ones.')
    args = p.parse_args()

    if args.from_manifest:
        reproduce_from_manifest(args.from_manifest, args.lang)
    else:
        extract(args.docs_per_lang, args.max_candidates, args.lang)
