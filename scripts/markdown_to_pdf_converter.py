# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Stage 4: Render markdown files to PDF using Pandoc (HTML) + WeasyPrint.
Requires: pandoc binary on PATH (or set PANDOC_BIN), pip install weasyprint
WeasyPrint handles CJK and Unicode natively without LaTeX.
"""
import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path


def _resolve_pandoc() -> str:
    """Resolve the pandoc binary from $PANDOC_BIN or PATH."""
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


def detect_lang_code(input_dir: Path = None, text: str = None) -> str:
    """Detect language from directory path or text content."""
    if input_dir:
        for part in input_dir.parts:
            if part in ('zh', 'ko', 'ja', 'ar'):
                return part
    if text:
        sample = text[:2000]
        ko = sum(1 for c in sample if '\uAC00' <= c <= '\uD7A3')
        zh = sum(1 for c in sample if '\u4E00' <= c <= '\u9FFF')
        if ko > 10:
            return 'ko'
        if zh > 10:
            return 'zh'
    return 'en'


CSS_DIR = Path(__file__).parent.parent / 'assets'

# Minimal inline CSS for CJK (Noto fonts required, not in external files)
_CJK_FONTS = {
    'zh': '"Noto Sans CJK SC", sans-serif',
    'ko': '"Noto Sans CJK KR", sans-serif',
    'ja': '"Noto Sans CJK JP", sans-serif',
}


def build_css(style: str, lang_code: str) -> str:
    """Load CSS from assets/css_{style}.css, with CJK font override appended."""
    css_file = CSS_DIR / f'css_{style}.css'
    if css_file.exists():
        base = css_file.read_text()
    else:
        # Bare fallback — WeasyPrint defaults
        base = 'body { font-family: serif; font-size: 12pt; line-height: 1.5; }'

    if lang_code in _CJK_FONTS:
        # Append CJK font override so layout from the CSS file is preserved
        base += f'\nbody {{ font-family: {_CJK_FONTS[lang_code]}; }}'

    return base


def convert_file(md_path: Path, output_dir: Path, style: str,
                 lang_code, num_char, logger: logging.Logger) -> bool:
    from weasyprint import HTML, CSS

    text = md_path.read_text(encoding='utf-8')
    if num_char:
        text = text[:num_char]

    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{md_path.stem}.pdf"

    # Pandoc: markdown → HTML
    with tempfile.NamedTemporaryFile(suffix='.md', mode='w', encoding='utf-8', delete=False) as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)

    try:
        result = subprocess.run(
            [str(PANDOC), str(tmp_path), '-t', 'html', '--standalone',
             '--metadata', f'lang={lang_code}'],
            capture_output=True, text=True, timeout=30
        )
        if result.returncode != 0:
            logger.error(f"{datetime.now().isoformat()} | {md_path} | pandoc rc={result.returncode} | {result.stderr[:200]}")
            return False
        html = result.stdout
    except subprocess.TimeoutExpired:
        logger.error(f"{datetime.now().isoformat()} | {md_path} | pandoc TIMEOUT")
        return False
    finally:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass

    # WeasyPrint: HTML → PDF
    try:
        css = CSS(string=build_css(style, lang_code))
        HTML(string=html).write_pdf(str(pdf_path), stylesheets=[css])
        return True
    except Exception as e:
        logger.error(f"{datetime.now().isoformat()} | {md_path} | weasyprint error: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--style', default='dense',
                        help='CSS style name; loads assets/css_{style}.css (default: dense)')
    parser.add_argument('--num-char', type=int, default=None)
    args = parser.parse_args()

    style = args.style
    num_char = args.num_char

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / 'conversion_errors.log'
    logging.basicConfig(filename=str(log_path), level=logging.ERROR)
    logger = logging.getLogger('pdf_converter')

    md_files = list(input_dir.glob('**/*.md'))
    print(f"Converting {len(md_files)} files (style={style}) ...")

    ok = fail = 0
    for md_path in md_files:
        text = md_path.read_text(encoding='utf-8')
        lang_code = detect_lang_code(md_path.parent, text)
        # Preserve subdirectory structure (e.g., original/, scramble/)
        rel = md_path.parent.relative_to(input_dir)
        out_sub = output_dir / rel
        success = convert_file(md_path, out_sub, style,
                               lang_code, num_char, logger)
        if success:
            ok += 1
            print(f"  OK: {md_path.name} ({lang_code})")
        else:
            fail += 1
            print(f"  FAIL: {md_path.name} ({lang_code})")

    print(f"Done. {ok} succeeded, {fail} failed.")


if __name__ == '__main__':
    main()
