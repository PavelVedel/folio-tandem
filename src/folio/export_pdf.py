"""Rebuild the original PDF with translated text in the same boxes."""

from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path

import pymupdf

from folio.progress import Progress
from folio.store import connect, init_schema


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
FONT_DIR = Path(r"C:\Windows\Fonts")
TRANSLATABLE = {"paragraph", "heading"}

FONT_FALLBACKS = {
    "bolditalic": FONT_DIR / "georgiaz.ttf",
    "bold": FONT_DIR / "georgiab.ttf",
    "italic": FONT_DIR / "georgiai.ttf",
    "regular": FONT_DIR / "georgia.ttf",
}


def font_style(font_name: str) -> str:
    name = font_name.lower()
    bold = "bold" in name or "semibold" in name or "medium" in name
    italic = "italic" in name or "oblique" in name or "ital" in name
    if bold and italic:
        return "bolditalic"
    if bold:
        return "bold"
    if italic:
        return "italic"
    return "regular"


def load_run_translations(db_path: Path, run_id: int) -> dict[str, str]:
    conn = connect(db_path)
    try:
        init_schema(conn)
        return {
            row["segment_id"]: row["translated_text"] or ""
            for row in conn.execute(
                """
                SELECT segment_id, translated_text
                FROM translations
                WHERE run_id = ? AND status != 'failed'
                """,
                (run_id,),
            )
        }
    finally:
        conn.close()


def load_export_segments(db_path: Path) -> list[dict]:
    conn = connect(db_path)
    try:
        init_schema(conn)
        rows = []
        for row in conn.execute(
            """
            SELECT id, page, kind, source_text, font_size, bbox_json
            FROM segments
            WHERE kind IN ('paragraph', 'heading')
              AND bbox_json IS NOT NULL
            ORDER BY page, seq
            """
        ):
            item = dict(row)
            item["bbox"] = json.loads(item["bbox_json"])
            rows.append(item)
        return rows
    finally:
        conn.close()


def int_to_rgb(color: int | None) -> tuple[float, float, float]:
    value = int(color or 0)
    return (
        ((value >> 16) & 255) / 255,
        ((value >> 8) & 255) / 255,
        (value & 255) / 255,
    )


def rgb_to_css(color: tuple[float, float, float]) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        int(round(color[0] * 255)),
        int(round(color[1] * 255)),
        int(round(color[2] * 255)),
    )


def span_is_bold(span: dict) -> bool:
    font = str(span.get("font") or "").lower()
    flags = int(span.get("flags") or 0)
    return bool(flags & 16) or "bold" in font or "semibold" in font or "medium" in font


def block_style(page: pymupdf.Page, bbox: list[float]) -> dict:
    target = pymupdf.Rect(bbox)
    best = {
        "font_name": "",
        "color": (0.0, 0.0, 0.0),
        "leading_bold_text": "",
        "mixed_bold": False,
    }
    best_overlap = 0.0
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        rect = pymupdf.Rect(block["bbox"])
        overlap = abs(target & rect)
        if overlap <= best_overlap:
            continue
        spans = []
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if (span.get("text") or "").strip():
                    spans.append(span)
        if not spans:
            continue
        leading = []
        saw_regular = False
        for span in spans:
            if span_is_bold(span) and not saw_regular:
                leading.append(span.get("text") or "")
            else:
                saw_regular = True
        best = {
            "font_name": str(spans[0].get("font") or ""),
            "color": int_to_rgb(spans[0].get("color")),
            "leading_bold_text": "".join(leading).strip(),
            "mixed_bold": bool(leading) and saw_regular,
        }
        best_overlap = overlap
    return best


def block_font_name(page: pymupdf.Page, bbox: list[float]) -> str:
    return str(block_style(page, bbox)["font_name"])


def sample_background(rect: pymupdf.Rect, pixmap: pymupdf.Pixmap) -> tuple[float, float, float]:
    points = [
        (rect.x0 - 1.5, rect.y0 - 1.5),
        (rect.x1 + 1.5, rect.y0 - 1.5),
        (rect.x0 - 1.5, rect.y1 + 1.5),
        (rect.x1 + 1.5, rect.y1 + 1.5),
        ((rect.x0 + rect.x1) / 2, rect.y0 - 1.5),
        ((rect.x0 + rect.x1) / 2, rect.y1 + 1.5),
    ]
    colors = []
    for x, y in points:
        px = min(max(int(x), 0), pixmap.width - 1)
        py = min(max(int(y), 0), pixmap.height - 1)
        colors.append(pixmap.pixel(px, py))
    mid = []
    for channel in range(3):
        values = sorted(color[channel] for color in colors)
        mid.append(values[len(values) // 2] / 255)
    return (mid[0], mid[1], mid[2])


def leading_bold_sentence_count(style: dict) -> int:
    if not style.get("mixed_bold"):
        return 0
    return max(1, len(sentence_chunks(str(style.get("leading_bold_text") or ""))))


def sentence_chunks(text: str) -> list[str]:
    parts = re.findall(r".+?(?:[.!?]+(?=\s|$)|$)", text.strip(), flags=re.S)
    return [part for part in parts if part]


def split_leading_sentences(text: str, count: int) -> tuple[str, str]:
    if count <= 0:
        return "", text
    chunks = sentence_chunks(text)
    if not chunks:
        return text, ""
    head = "".join(chunks[:count]).strip()
    tail = "".join(chunks[count:]).strip()
    return head, tail


def fallback_fontfile(font_name: str) -> Path:
    return FONT_FALLBACKS[font_style(font_name)]


def wrapped_height(text: str, font: pymupdf.Font, fontsize: float, width: float) -> float:
    if width <= 0:
        return 10**6
    lines = 1
    current = 0.0
    for word in text.split():
        word_width = font.text_length(word + " ", fontsize)
        if current and current + word_width > width:
            lines += 1
            current = word_width
        else:
            current += word_width
    return lines * fontsize * 1.25


def fit_fontsize(
    text: str,
    fontfile: Path,
    start_size: float,
    rect: pymupdf.Rect,
) -> float:
    font = pymupdf.Font(fontfile=str(fontfile))
    size = start_size
    while size >= 6:
        if wrapped_height(text, font, size, rect.width) <= rect.height + 1:
            return size
        size -= 0.25
    return 6.0


def content_right(page: pymupdf.Page) -> float:
    right = 0.0
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") != 0:
            continue
        right = max(right, float(block["bbox"][2]))
    return right or (page.rect.width - 72)


def expand_insert_rect(
    rect: pymupdf.Rect,
    *,
    right_limit: float,
    next_top: float | None,
) -> pymupdf.Rect:
    bottom = rect.y1 + 2
    if next_top is not None:
        bottom = min(bottom, next_top - 1)
        bottom = max(bottom, rect.y1)
    return pymupdf.Rect(rect.x0, rect.y0, rect.x1, bottom)


MIN_FONT_SIZE = 6.0


def insert_textbox_keep(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    *,
    fontname: str,
    fontsize: float,
    color: tuple[float, float, float],
) -> None:
    rc = page.insert_textbox(
        rect,
        text,
        fontname=fontname,
        fontsize=fontsize,
        color=color,
        align=pymupdf.TEXT_ALIGN_LEFT,
    )
    if rc >= 0:
        return
    grown = pymupdf.Rect(rect)
    line = max(fontsize * 1.25, 8.0)
    for _ in range(24):
        grown.y1 += line
        rc = page.insert_textbox(
            grown,
            text,
            fontname=fontname,
            fontsize=fontsize,
            color=color,
            align=pymupdf.TEXT_ALIGN_LEFT,
        )
        if rc >= 0:
            return
    for _ in range(24):
        grown.x1 += 6
        rc = page.insert_textbox(
            grown,
            text,
            fontname=fontname,
            fontsize=fontsize,
            color=color,
            align=pymupdf.TEXT_ALIGN_LEFT,
        )
        if rc >= 0:
            return
    grown.x1 = max(grown.x1, grown.x0 + 220)
    grown.y1 = max(grown.y1, grown.y0 + 90)
    page.insert_textbox(
        grown,
        text,
        fontname=fontname,
        fontsize=fontsize,
        color=color,
        align=pymupdf.TEXT_ALIGN_LEFT,
    )


def insert_fitted_text(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    *,
    fontname: str,
    fontfile: Path,
    start_size: float,
    color: tuple[float, float, float] = (0.0, 0.0, 0.0),
    bold_fontname: str | None = None,
    bold_fontfile: Path | None = None,
    leading_bold_sentences: int = 0,
) -> None:
    size = start_size
    if leading_bold_sentences > 0 and bold_fontname and bold_fontfile:
        head, tail = split_leading_sentences(text, leading_bold_sentences)
        html_text = f"<p><b>{html.escape(head)}</b>"
        if tail:
            html_text += f" {html.escape(tail)}"
        html_text += "</p>"
        css = (
            f"@font-face {{font-family: body; src: url({fontfile.as_posix()});}}"
            f"@font-face {{font-family: bodyb; src: url({bold_fontfile.as_posix()});}}"
            f"p {{font-family: body; color: {rgb_to_css(color)}; margin: 0;}}"
            f"b {{font-family: bodyb; font-weight: bold;}}"
        )
        while size >= MIN_FONT_SIZE:
            spare = page.insert_htmlbox(rect, html_text, css=css + f"p {{font-size: {size}px;}}")
            if spare[0] >= 0:
                return
            size -= 0.25
        grown = pymupdf.Rect(rect)
        for _ in range(24):
            spare = page.insert_htmlbox(grown, html_text, css=css + f"p {{font-size: {MIN_FONT_SIZE}px;}}")
            if spare[0] >= 0:
                return
            grown.y1 += MIN_FONT_SIZE * 1.25
            grown.x1 += 4
        page.insert_htmlbox(grown, html_text, css=css + f"p {{font-size: {MIN_FONT_SIZE}px;}}")
        return

    while size >= MIN_FONT_SIZE:
        rc = page.insert_textbox(
            rect,
            text,
            fontname=fontname,
            fontsize=size,
            color=color,
            align=pymupdf.TEXT_ALIGN_LEFT,
        )
        if rc >= 0:
            return
        size -= 0.25
    insert_textbox_keep(
        page,
        rect,
        text,
        fontname=fontname,
        fontsize=MIN_FONT_SIZE,
        color=color,
    )


def export_translated_pdf(
    pdf_path: Path,
    db_path: Path,
    output_path: Path,
    *,
    run_id: int,
    page_from: int | None = None,
    page_to: int | None = None,
) -> Path:
    translations = load_run_translations(db_path, run_id)
    segments = load_export_segments(db_path)
    by_page: dict[int, list[dict]] = {}
    for segment in segments:
        if segment["id"] not in translations:
            continue
        page = int(segment["page"])
        if page_from is not None and page < page_from:
            continue
        if page_to is not None and page > page_to:
            continue
        by_page.setdefault(page, []).append(segment)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_page = page_to or max(by_page, default=1)
    progress = Progress(len(by_page), page_to=last_page)
    print(f"Exporting PDF pages: {len(by_page)}, pages left {len(by_page)}")
    with pymupdf.open(pdf_path) as doc:
        for page_number, page_segments in by_page.items():
            page_started = time.perf_counter()
            page = doc[page_number - 1]
            right_limit = content_right(page)
            background = page.get_pixmap(alpha=False)
            jobs = []
            for segment in page_segments:
                translated = translations.get(segment["id"], "").strip()
                if not translated:
                    continue
                bbox = segment["bbox"]
                style = block_style(page, bbox)
                jobs.append((segment, translated, style))
                fill = sample_background(pymupdf.Rect(bbox), background)
                page.add_redact_annot(pymupdf.Rect(bbox), fill=fill)
            if jobs:
                page.apply_redactions(images=0)
            registered: set[str] = set()
            for index, (segment, translated, style) in enumerate(jobs):
                rect = pymupdf.Rect(segment["bbox"])
                next_top = None
                if index + 1 < len(jobs):
                    next_top = float(jobs[index + 1][0]["bbox"][1])
                rect = expand_insert_rect(rect, right_limit=0, next_top=next_top)
                font_name = str(style["font_name"])
                mixed = leading_bold_sentence_count(style) > 0
                base_style = "italic" if "ital" in font_name.lower() else "regular"
                fontfile = FONT_FALLBACKS[base_style] if mixed else fallback_fontfile(font_name)
                fontname = f"ru_{base_style if mixed else font_style(font_name)}"
                if fontname not in registered:
                    page.insert_font(fontname=fontname, fontfile=str(fontfile))
                    registered.add(fontname)
                start_size = float(segment["font_size"] or 10.75)
                insert_fitted_text(
                    page,
                    rect,
                    translated,
                    fontname=fontname,
                    fontfile=fontfile,
                    start_size=start_size,
                    color=style["color"],
                    bold_fontname="ru_bold",
                    bold_fontfile=FONT_FALLBACKS["bold"],
                    leading_bold_sentences=leading_bold_sentence_count(style),
                )
            progress.mark(time.perf_counter() - page_started)
            print(
                f"  export page {page_number}/{last_page} | {progress.line(page=page_number)}"
            )
        if page_from is None and page_to is None:
            doc.save(output_path, garbage=4, deflate=True)
        else:
            first = (page_from or 1) - 1
            last = (page_to or doc.page_count) - 1
            doc.select(list(range(first, last + 1)))
            doc.save(output_path, garbage=4, deflate=True)
    return output_path


def union_bbox(boxes: list[list[float]]) -> list[float]:
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def export_combined_pdf(
    pdf_path: Path,
    db_path: Path,
    output_path: Path,
    *,
    run_id: int,
    combine_run_id: int,
    page_from: int | None = None,
    page_to: int | None = None,
) -> Path:
    from folio.combine import load_groups

    translations = load_run_translations(db_path, run_id)
    segments = {item["id"]: item for item in load_export_segments(db_path)}
    groups = load_groups(db_path, combine_run_id)
    by_page: dict[int, list[dict]] = {}
    for group in groups:
        page = int(group["page"])
        if page_from is not None and page < page_from:
            continue
        if page_to is not None and page > page_to:
            continue
        members = [segments[segment_id] for segment_id in group["segment_ids"] if segment_id in segments]
        if not members:
            continue
        translated = translations.get(group["id"], "").strip()
        if not translated:
            continue
        by_page.setdefault(page, []).append(
            {
                "members": members,
                "translated": translated,
                "bbox": union_bbox([member["bbox"] for member in members]),
                "font_size": members[0]["font_size"],
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_page = page_to or max(by_page, default=1)
    progress = Progress(len(by_page), page_to=last_page)
    print(f"Exporting combined PDF pages: {len(by_page)}, pages left {len(by_page)}")
    with pymupdf.open(pdf_path) as doc:
        for page_number, page_groups in by_page.items():
            page_started = time.perf_counter()
            page = doc[page_number - 1]
            right_limit = content_right(page)
            background = page.get_pixmap(alpha=False)
            jobs = []
            for group in page_groups:
                style = block_style(page, group["members"][0]["bbox"])
                jobs.append((group, style))
                for member in group["members"]:
                    fill = sample_background(pymupdf.Rect(member["bbox"]), background)
                    page.add_redact_annot(pymupdf.Rect(member["bbox"]), fill=fill)
            if jobs:
                page.apply_redactions(images=0)
            registered: set[str] = set()
            for index, (group, style) in enumerate(jobs):
                rect = pymupdf.Rect(group["bbox"])
                next_top = None
                if index + 1 < len(jobs):
                    next_top = float(jobs[index + 1][0]["bbox"][1])
                rect = expand_insert_rect(rect, right_limit=0, next_top=next_top)
                font_name = str(style["font_name"])
                mixed = leading_bold_sentence_count(style) > 0
                base_style = "italic" if "ital" in font_name.lower() else "regular"
                fontfile = FONT_FALLBACKS[base_style] if mixed else fallback_fontfile(font_name)
                fontname = f"ru_{base_style if mixed else font_style(font_name)}"
                if fontname not in registered:
                    page.insert_font(fontname=fontname, fontfile=str(fontfile))
                    registered.add(fontname)
                insert_fitted_text(
                    page,
                    rect,
                    group["translated"],
                    fontname=fontname,
                    fontfile=fontfile,
                    start_size=float(group["font_size"] or 10.75),
                    color=style["color"],
                    bold_fontname="ru_bold",
                    bold_fontfile=FONT_FALLBACKS["bold"],
                    leading_bold_sentences=leading_bold_sentence_count(style),
                )
            progress.mark(time.perf_counter() - page_started)
            print(
                f"  export page {page_number}/{last_page} | {progress.line(page=page_number)}"
            )
        if page_from is None and page_to is None:
            doc.save(output_path, garbage=4, deflate=True)
        else:
            first = (page_from or 1) - 1
            last = (page_to or doc.page_count) - 1
            doc.select(list(range(first, last + 1)))
            doc.save(output_path, garbage=4, deflate=True)
    return output_path


def latest_plain_run_id(db_path: Path) -> int | None:
    conn = connect(db_path)
    try:
        init_schema(conn)
        row = conn.execute(
            """
            SELECT id FROM runs
            WHERE use_glossary = 0 AND finished_at IS NOT NULL
            ORDER BY id DESC LIMIT 1
            """
        ).fetchone()
        return int(row["id"]) if row else None
    finally:
        conn.close()
