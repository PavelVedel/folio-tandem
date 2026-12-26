"""Read a text PDF and turn it into ordered segments.

A PDF does not store paragraphs. It stores glyphs with positions, fonts and
sizes. PyMuPDF groups those glyphs into blocks, lines and spans. This module
walks that tree, rebuilds readable text, and labels each block with a simple
rule that you can check by eye.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import pymupdf

from folio.progress import Progress
from folio.store import BookExtract, Segment


WHITESPACE = re.compile(r"\s+")
HEADER_BAND = 0.08
FOOTER_BAND = 0.92
SHORT_EDGE_TEXT = 80
HEADING_RATIO = 1.2


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def slugify(name: str) -> str:
    stem = Path(name).stem
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower()
    return (slug[:80] or "book")


def collapse_ws(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()


def join_lines(lines: list[str]) -> str:
    """Join visual lines into one paragraph and repair hyphenation."""
    cleaned = [collapse_ws(line) for line in lines if collapse_ws(line)]
    if not cleaned:
        return ""

    out = cleaned[0]
    for line in cleaned[1:]:
        if out.endswith("-") and line[:1].islower():
            out = out[:-1] + line
        else:
            out = f"{out} {line}"
    return collapse_ws(out)


def block_lines(block: dict) -> list[str]:
    lines: list[str] = []
    for line in block.get("lines", []):
        spans = [span.get("text", "") for span in line.get("spans", [])]
        lines.append("".join(spans))
    return lines


def block_font_size(block: dict) -> float | None:
    sizes: list[float] = []
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            size = span.get("size")
            text = span.get("text") or ""
            if size and text.strip():
                sizes.extend([float(size)] * max(len(text.strip()), 1))
    if not sizes:
        return None
    sizes.sort()
    return sizes[len(sizes) // 2]


def median_body_size(page_dict: dict) -> float | None:
    sizes: list[float] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        size = block_font_size(block)
        text = join_lines(block_lines(block))
        if size and text:
            sizes.extend([size] * max(len(text), 1))
    if not sizes:
        return None
    sizes.sort()
    return sizes[len(sizes) // 2]


def classify_block(
    text: str,
    bbox: tuple[float, float, float, float],
    page_height: float,
    font_size: float | None,
    body_size: float | None,
) -> str:
    y0, y1 = bbox[1], bbox[3]
    near_top = y1 <= page_height * HEADER_BAND
    near_bottom = y0 >= page_height * FOOTER_BAND
    short = len(text) <= SHORT_EDGE_TEXT
    is_heading = bool(font_size and body_size and font_size >= body_size * HEADING_RATIO)

    # A chapter title can sit near the top; keep it as a heading, not a running head.
    if is_heading:
        return "heading"
    if short and near_top:
        return "header"
    if short and near_bottom:
        return "footer"
    return "paragraph"


def sanitize_page_dict(page_dict: dict) -> dict:
    """Keep positions, fonts and text. Drop image bytes so the dump stays readable."""
    blocks = []
    for block in page_dict.get("blocks", []):
        item = {
            "type": block.get("type"),
            "bbox": list(block.get("bbox", [])),
        }
        if block.get("type") == 0:
            lines = []
            for line in block.get("lines", []):
                spans = []
                for span in line.get("spans", []):
                    spans.append(
                        {
                            "text": span.get("text", ""),
                            "font": span.get("font"),
                            "size": span.get("size"),
                            "bbox": list(span.get("bbox", [])),
                        }
                    )
                lines.append({"bbox": list(line.get("bbox", [])), "spans": spans})
            item["lines"] = lines
        blocks.append(item)
    return {
        "width": page_dict.get("width"),
        "height": page_dict.get("height"),
        "blocks": blocks,
    }


def extract_pdf(pdf_path: Path) -> tuple[BookExtract, dict]:
    pdf_path = pdf_path.resolve()
    source_hash = file_sha256(pdf_path)
    segments: list[Segment] = []
    empty_pages: list[int] = []
    raw_pages: list[dict] = []

    with pymupdf.open(pdf_path) as doc:
        page_count = doc.page_count
        title = (doc.metadata or {}).get("title") or pdf_path.stem

        progress = Progress(page_count, page_to=page_count)
        print(f"Reading PDF pages: {page_count}, pages left {page_count}")
        for page_index, page in enumerate(doc, start=1):
            page_started = time.perf_counter()
            # sort=True asks PyMuPDF for top-to-bottom, left-to-right order.
            page_dict = page.get_text("dict", sort=True)
            raw_pages.append(
                {
                    "page": page_index,
                    "extract": sanitize_page_dict(page_dict),
                }
            )
            body_size = median_body_size(page_dict)
            page_height = float(page.rect.height)
            seq = 0
            page_had_text = False

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                text = join_lines(block_lines(block))
                if not text:
                    continue

                page_had_text = True
                seq += 1
                bbox = tuple(float(v) for v in block["bbox"])
                font_size = block_font_size(block)
                kind = classify_block(text, bbox, page_height, font_size, body_size)
                segments.append(
                    Segment(
                        id=f"p{page_index:04d}_s{seq:03d}",
                        page=page_index,
                        seq=seq,
                        kind=kind,
                        source_text=text,
                        source_hash=text_sha256(text),
                        font_size=font_size,
                        bbox=bbox,  # type: ignore[arg-type]
                    )
                )

            if not page_had_text:
                empty_pages.append(page_index)
                segments.append(
                    Segment(
                        id=f"p{page_index:04d}_s001",
                        page=page_index,
                        seq=1,
                        kind="empty_page",
                        source_text="",
                        source_hash=text_sha256(""),
                        font_size=None,
                        bbox=None,
                    )
                )
            progress.mark(time.perf_counter() - page_started)
            if page_index == 1 or page_index == page_count or page_index % 25 == 0:
                print(
                    f"  ingest page {page_index}/{page_count} | {progress.line(page=page_index)}"
                )

    extract = BookExtract(
        title=title,
        source_path=str(pdf_path),
        source_hash=source_hash,
        page_count=page_count,
        segments=segments,
        empty_pages=empty_pages,
    )
    raw_dump = {
        "source_path": str(pdf_path),
        "source_hash": source_hash,
        "page_count": page_count,
        "pages": raw_pages,
    }
    return extract, raw_dump


def write_raw_dump(dump_path: Path, raw_dump: dict) -> None:
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    dump_path.write_text(
        json.dumps(raw_dump, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def ingest_pdf(pdf_path: Path, data_dir: Path, *, replace: bool = False):
    from folio.store import save_extract

    extract, raw_dump = extract_pdf(pdf_path)
    slug = slugify(pdf_path.name)
    db_path = data_dir / f"{slug}.sqlite"
    dump_path = data_dir / f"{slug}.extract.json"
    result = save_extract(db_path, extract, replace=replace)
    if not result.skipped:
        write_raw_dump(dump_path, raw_dump)
    return extract, result, dump_path
