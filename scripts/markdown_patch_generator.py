# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Stage 2: Generate perturbation patches for markdown documents.
Supports English (Latin), Chinese (CJK character-window), Korean (jamo decomposition).
No external dependencies required.
"""
import json
import os
import re
import random
import argparse
import unicodedata
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


# ---------------------------------------------------------------------------
# Language detection helpers
# ---------------------------------------------------------------------------

def detect_script(text: str) -> str:
    """Detect dominant script: 'cjk', 'hangul', or 'latin'."""
    counts = {'cjk': 0, 'hangul': 0, 'latin': 0}
    for ch in text[:500]:
        cp = ord(ch)
        if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
            counts['cjk'] += 1
        elif 0xAC00 <= cp <= 0xD7A3:
            counts['hangul'] += 1
        elif ch.isalpha():
            counts['latin'] += 1
    return max(counts, key=counts.get)


# ---------------------------------------------------------------------------
# Visual mapping tables
# ---------------------------------------------------------------------------

# Latin visual confusion map (v1.0 — alphabet only, case-sensitive)
LATIN_VISUAL_MAP = {
    'a': ['e', 'o', 'c'], 'b': ['h', 'd'], 'c': ['e', 'o'],
    'd': ['o', 'cl', 'b'], 'e': ['a', 'c', 'o'], 'f': ['l'],
    'g': ['q', 'c', 'o'], 'h': ['n', 'b', 'li'], 'i': ['l', 'j'],
    'j': ['i', 'l'], 'k': ['lc', 'l', 'x'], 'l': ['I', 'i', 'j', 'f'],
    'm': ['n', 'rn'], 'n': ['h', 'm'], 'o': ['a', 'e', 'c'],
    'p': ['q', 'o'], 'q': ['g', 'p'], 'r': ['n', 'c'],
    's': ['a', 'e', 'z'], 't': ['i', 'l'], 'u': ['v', 'n'],
    'v': ['u'], 'w': ['vv', 'u', 'm'], 'x': ['k'],
    'y': ['j'], 'z': ['s', 'e'],
    'A': ['H', 'N'], 'B': ['S', 'R', 'D', 'E'], 'C': ['G', 'O'],
    'D': ['O', 'B'], 'E': ['F', 'B'], 'F': ['E'],
    'G': ['C', 'O', 'Q'], 'H': ['A', 'N'], 'I': ['l', 'J', 'T'],
    'J': ['I', 'T'], 'K': ['X', 'Y'], 'L': ['I', 'N'],
    'M': ['N', 'H'], 'N': ['M', 'H'], 'O': ['C', 'D', 'G', 'Q'],
    'P': ['R', 'B'], 'Q': ['O', 'G', 'C'], 'R': ['P', 'B'],
    'S': ['B'], 'T': ['I', 'J'], 'U': ['V'],
    'V': ['U', 'N'], 'W': ['V', 'U', 'M', 'VV'],
    'X': ['K'], 'Y': ['I', 'K'], 'Z': ['S'],
}

# Hangul jamo confusion map (visually similar jamo)
JAMO_CONFUSION = {
    # Consonants
    'ㄱ': 'ㄴ', 'ㄴ': 'ㄱ', 'ㄷ': 'ㄹ', 'ㄹ': 'ㄷ',
    'ㅁ': 'ㅂ', 'ㅂ': 'ㅁ', 'ㅅ': 'ㅈ', 'ㅈ': 'ㅅ',
    'ㅇ': 'ㅎ', 'ㅎ': 'ㅇ', 'ㅋ': 'ㄱ', 'ㅌ': 'ㄷ',
    'ㅍ': 'ㅁ', 'ㅊ': 'ㅈ', 'ㄲ': 'ㄱ', 'ㄸ': 'ㄷ',
    'ㅃ': 'ㅂ', 'ㅆ': 'ㅅ', 'ㅉ': 'ㅈ',
    # Vowels
    'ㅏ': 'ㅓ', 'ㅓ': 'ㅏ', 'ㅗ': 'ㅜ', 'ㅜ': 'ㅗ',
    'ㅡ': 'ㅣ', 'ㅣ': 'ㅡ', 'ㅐ': 'ㅔ', 'ㅔ': 'ㅐ',
    'ㅑ': 'ㅕ', 'ㅕ': 'ㅑ', 'ㅛ': 'ㅠ', 'ㅠ': 'ㅛ',
}

# Hangul syllable block decomposition constants
HANGUL_BASE = 0xAC00
JAMO_INITIALS = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
JAMO_VOWELS  = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
JAMO_FINALS  = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']

def decompose_hangul(ch: str):
    cp = ord(ch) - HANGUL_BASE
    if cp < 0 or cp > 11171:
        return None
    ini = cp // (21 * 28)
    vow = (cp % (21 * 28)) // 28
    fin = cp % 28
    return JAMO_INITIALS[ini], JAMO_VOWELS[vow], JAMO_FINALS[fin]

def compose_hangul(ini: str, vow: str, fin: str) -> str:
    try:
        i = JAMO_INITIALS.index(ini)
        v = JAMO_VOWELS.index(vow)
        f = JAMO_FINALS.index(fin)
        return chr(HANGUL_BASE + (i * 21 + v) * 28 + f)
    except ValueError:
        return ini  # fallback


# ---------------------------------------------------------------------------
# Word / unit extraction
# ---------------------------------------------------------------------------

# Regex for special contexts to skip (code blocks, inline code, LaTeX, URLs)
_SKIP_RE = re.compile(
    r'```.*?```|`[^`]+`|\$\$.*?\$\$|\$[^$]+\$|\\[a-zA-Z]+\{[^}]*\}|https?://\S+',
    re.DOTALL
)

def _mask_special(text: str):
    """Return text with special regions replaced by spaces, plus list of (start,end) masks."""
    masks = []
    result = list(text)
    for m in _SKIP_RE.finditer(text):
        masks.append((m.start(), m.end()))
        for i in range(m.start(), m.end()):
            result[i] = '\x00'
    return ''.join(result), masks

def _in_mask(pos: int, masks) -> bool:
    for s, e in masks:
        if s <= pos < e:
            return True
    return False


# Latin word pattern (extended to include accented chars for French/German/Spanish)
_LATIN_WORD_RE = re.compile(r'[a-zA-ZÀ-öø-ÿ]{4,}')

def extract_latin_words(text: str, min_len: int):
    masked, masks = _mask_special(text)
    for m in _LATIN_WORD_RE.finditer(masked):
        if '\x00' not in m.group() and not _in_mask(m.start(), masks):
            if len(m.group()) >= min_len:
                yield m.start(), m.end(), m.group()

def extract_cjk_windows(text: str, window: int = 4):
    """Yield (start, end, chars) for CJK character windows."""
    masked, masks = _mask_special(text)
    i = 0
    while i < len(masked):
        ch = masked[i]
        cp = ord(ch)
        if (0x4E00 <= cp <= 0x9FFF) and not _in_mask(i, masks):
            # collect a window of CJK chars
            j = i
            while j < len(masked) and j - i < window:
                c = ord(masked[j])
                if not (0x4E00 <= c <= 0x9FFF):
                    break
                j += 1
            if j - i >= 2:  # at least 2 chars to scramble
                yield i, j, text[i:j]
            i = j
        else:
            i += 1

def extract_hangul_words(text: str, min_len: int):
    """Yield (start, end, word) for Hangul syllable sequences."""
    masked, masks = _mask_special(text)
    i = 0
    while i < len(masked):
        cp = ord(masked[i])
        if 0xAC00 <= cp <= 0xD7A3 and not _in_mask(i, masks):
            j = i
            while j < len(masked) and 0xAC00 <= ord(masked[j]) <= 0xD7A3:
                j += 1
            if j - i >= min_len:
                yield i, j, text[i:j]
            i = j
        else:
            i += 1


# ---------------------------------------------------------------------------
# Perturbation methods
# ---------------------------------------------------------------------------

def perturb_scramble_latin(word: str) -> str:
    if len(word) <= 3:
        return word
    for _ in range(10):
        mid = list(word[1:-1])
        random.shuffle(mid)
        result = word[0] + ''.join(mid) + word[-1]
        if result != word:
            return result
    return word[0] + ''.join(reversed(word[1:-1])) + word[-1]

def perturb_scramble_cjk(chars: str) -> str:
    for _ in range(10):
        lst = list(chars)
        random.shuffle(lst)
        result = ''.join(lst)
        if result != chars:
            return result
    return chars[::-1]

def perturb_scramble_hangul(word: str) -> str:
    if len(word) <= 3:
        return word
    for _ in range(10):
        mid = list(word[1:-1])
        random.shuffle(mid)
        result = word[0] + ''.join(mid) + word[-1]
        if result != word:
            return result
    return word[0] + ''.join(reversed(word[1:-1])) + word[-1]

def perturb_random_latin(word: str) -> str:
    import string
    return ''.join(random.choice(string.ascii_lowercase) for _ in word)

def perturb_random_cjk(chars: str) -> str:
    # Replace each char with a random CJK character
    return ''.join(chr(random.randint(0x4E00, 0x9FFF)) for _ in chars)

def _build_common_hangul_pool():
    """
    Build pool from the most frequent jamo combinations in Korean.
    Uses top 10 initials × top 10 vowels × top 5 finals = ~500 common syllables.
    """
    # Most frequent initials in Korean text (excludes rare tensed/aspirated)
    top_ini = ['ㅇ','ㄱ','ㄴ','ㄷ','ㅅ','ㅈ','ㅎ','ㄹ','ㅁ','ㅂ']
    # Most frequent vowels
    top_vow = ['ㅏ','ㅣ','ㅡ','ㅓ','ㅗ','ㅜ','ㅐ','ㅔ','ㅑ','ㅕ']
    # Most frequent finals (empty = most common by far)
    top_fin = ['','ㄴ','ㄹ','ㅇ','ㄱ']
    pool = []
    for ini in top_ini:
        for vow in top_vow:
            for fin in top_fin:
                ch = compose_hangul(ini, vow, fin)
                if ch != ini:
                    pool.append(ch)
    return pool

_HANGUL_POOL = _build_common_hangul_pool()

def perturb_random_hangul(word: str) -> str:
    return ''.join(random.choice(_HANGUL_POOL) for _ in word)

def perturb_visual_latin(word: str, char_change_ratio: float) -> str:
    result = list(word)
    changed = False
    for i, ch in enumerate(word):
        if random.random() < char_change_ratio and ch in LATIN_VISUAL_MAP:
            result[i] = random.choice(LATIN_VISUAL_MAP[ch])
            changed = True
    if not changed:
        candidates = [i for i, ch in enumerate(word) if ch in LATIN_VISUAL_MAP]
        if candidates:
            i = random.choice(candidates)
            result[i] = random.choice(LATIN_VISUAL_MAP[word[i]])
    return ''.join(result)

def perturb_visual_cjk(chars: str, cjk_map: dict, char_change_ratio: float) -> str:
    result = list(chars)
    changed = False
    for i, ch in enumerate(chars):
        if random.random() < char_change_ratio and ch in cjk_map:
            result[i] = cjk_map[ch]
            changed = True
    if not changed:
        candidates = [i for i, ch in enumerate(chars) if ch in cjk_map]
        if candidates:
            i = random.choice(candidates)
            result[i] = cjk_map[chars[i]]
    return ''.join(result)

def perturb_visual_hangul(word: str, char_change_ratio: float) -> str:
    result = list(word)
    changed = False
    for i, ch in enumerate(word):
        parts = decompose_hangul(ch)
        if parts is None or random.random() >= char_change_ratio:
            continue
        ini, vow, fin = parts
        component = random.choice(['ini', 'vow'])
        if component == 'ini':
            new_ini = JAMO_CONFUSION.get(ini, ini)
            new_ch = compose_hangul(new_ini, vow, fin)
        else:
            new_vow = JAMO_CONFUSION.get(vow, vow)
            new_ch = compose_hangul(ini, new_vow, fin)
        if new_ch != ch:
            result[i] = new_ch
            changed = True
    if not changed:
        candidates = []
        for i, ch in enumerate(word):
            parts = decompose_hangul(ch)
            if parts is None:
                continue
            ini, vow, fin = parts
            if JAMO_CONFUSION.get(ini, ini) != ini or JAMO_CONFUSION.get(vow, vow) != vow:
                candidates.append((i, parts))
        if candidates:
            i, (ini, vow, fin) = random.choice(candidates)
            new_ini = JAMO_CONFUSION.get(ini, ini)
            if new_ini != ini:
                result[i] = compose_hangul(new_ini, vow, fin)
            else:
                result[i] = compose_hangul(ini, JAMO_CONFUSION.get(vow, vow), fin)
    return ''.join(result)


def preserve_case(original: str, replacement: str) -> str:
    if original.isupper():
        return replacement.upper()
    if original[0].isupper() and len(replacement) > 0:
        return replacement[0].upper() + replacement[1:]
    return replacement


# ---------------------------------------------------------------------------
# Per-document patch generation
# ---------------------------------------------------------------------------

def generate_patches_for_doc(text: str, method: str, script: str,
                              change_ratio: float, char_change_ratio: float,
                              min_word_length: int, cjk_map: dict) -> list:
    patches = []

    if script == 'latin':
        units = list(extract_latin_words(text, min_word_length))
    elif script == 'cjk':
        units = list(extract_cjk_windows(text, window=max(4, min_word_length)))
    else:  # hangul
        units = list(extract_hangul_words(text, min_word_length))

    # Pre-scan: collect all eligible words, then sample exactly the target count
    n_to_change = max(1, round(len(units) * change_ratio))
    selected = random.sample(units, min(n_to_change, len(units))) if units else []

    for start, end, original in selected:
        replacement = original
        for _attempt in range(5):
            if method == 'scramble':
                if script == 'latin':
                    replacement = perturb_scramble_latin(original)
                elif script == 'cjk':
                    replacement = perturb_scramble_cjk(original)
                else:
                    replacement = perturb_scramble_hangul(original)
            elif method == 'random':
                if script == 'latin':
                    replacement = perturb_random_latin(original)
                elif script == 'cjk':
                    replacement = perturb_random_cjk(original)
                else:
                    replacement = perturb_random_hangul(original)
            else:  # visual
                if script == 'latin':
                    replacement = perturb_visual_latin(original, char_change_ratio)
                elif script == 'cjk':
                    replacement = perturb_visual_cjk(original, cjk_map, char_change_ratio)
                else:
                    replacement = perturb_visual_hangul(original, char_change_ratio)

            if script == 'latin':
                replacement = preserve_case(original, replacement)
            if replacement != original:
                break

        if replacement != original:
            patches.append({
                'position': [start, end],
                'original': original,
                'replacement': replacement,
            })

    return patches


def process_file(md_path: Path, input_dir: Path, output_base: Path, methods: list,
                 change_ratio: float, char_change_ratio: float,
                 min_word_length: int, cjk_map: dict) -> dict:
    text = md_path.read_text(encoding='utf-8')
    script = detect_script(text)
    doc_id = md_path.stem
    rel_dir = md_path.parent.relative_to(input_dir)  # e.g. "en", "ko", "zh"
    results = []

    for method in methods:
        patches = generate_patches_for_doc(
            text, method, script, change_ratio, char_change_ratio,
            min_word_length, cjk_map
        )
        replaceable = len(list(
            extract_latin_words(text, min_word_length) if script == 'latin'
            else extract_cjk_windows(text) if script == 'cjk'
            else extract_hangul_words(text, min_word_length)
        ))
        patch_data = {
            'document_id': doc_id,
            'method': method,
            'script': script,
            'change_ratio': change_ratio,
            'char_change_ratio': char_change_ratio,
            'min_word_length': min_word_length,
            'total_words': len(text.split()),
            'replaceable_words': replaceable,
            'replacements_made': len(patches),
            'unique_words_affected': len({p['original'] for p in patches}),
            'patches': patches,
        }
        method_dir = output_base / method / rel_dir
        method_dir.mkdir(parents=True, exist_ok=True)
        (method_dir / f"{doc_id}_patch.json").write_text(
            json.dumps(patch_data, ensure_ascii=False, indent=2), encoding='utf-8'
        )
        results.append(patch_data)

    return {'doc_id': doc_id, 'results': results}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.json')
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--methods', nargs='+', default=None)
    parser.add_argument('--change-ratio', type=float, default=None)
    parser.add_argument('--char-change-ratio', type=float, default=None)
    parser.add_argument('--min-word-length', type=int, default=None)
    parser.add_argument('--max-workers', type=int, default=4)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    pcfg = cfg['perturbation']

    methods = args.methods or pcfg['methods']
    change_ratio = args.change_ratio or pcfg['change_ratio']
    char_change_ratio = args.char_change_ratio or pcfg['char_change_ratio']
    min_word_length = args.min_word_length or pcfg['min_word_length']

    # Load CJK confusables map
    cjk_map_path = Path(args.config).parent / 'scripts' / 'cjk_confusables.json'
    cjk_map = {}
    if cjk_map_path.exists():
        with open(cjk_map_path, encoding='utf-8') as f:
            cjk_map = json.load(f)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    md_files = list(input_dir.glob('**/*.md'))
    print(f"Processing {len(md_files)} files with methods {methods} ...")

    summary_docs = {m: [] for m in methods}

    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futures = {
            ex.submit(process_file, p, input_dir, output_dir, methods,
                      change_ratio, char_change_ratio, min_word_length, cjk_map): p
            for p in md_files
        }
        for fut in as_completed(futures):
            res = fut.result()
            for r in res['results']:
                summary_docs[r['method']].append({
                    'document_id': r['document_id'],
                    'replacements_made': r['replacements_made'],
                })
            print(f"  done: {res['doc_id']}")

    for method in methods:
        summary = {
            'method': method,
            'change_ratio': change_ratio,
            'char_change_ratio': char_change_ratio,
            'min_word_length': min_word_length,
            'total_documents': len(summary_docs[method]),
            'total_replacements': sum(d['replacements_made'] for d in summary_docs[method]),
            'documents': summary_docs[method],
        }
        (output_dir / method).mkdir(parents=True, exist_ok=True)
        (output_dir / method / 'patch_summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
        )

    print("Done.")


if __name__ == '__main__':
    main()
