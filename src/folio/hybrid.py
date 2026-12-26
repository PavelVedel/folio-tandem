"""Hybrid layout experiment: Docling finds blocks, PyMuPDF restores text and style."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pymupdf

from folio.config import AppConfig, load_config
from folio.export_pdf import (
    FONT_FALLBACKS,
    MIN_FONT_SIZE,
    block_style,
    content_right,
    expand_insert_rect,
    fallback_fontfile,
    font_style,
    insert_fitted_text,
    int_to_rgb,
    leading_bold_sentence_count,
    sample_background,
)
from folio.glossary import load_book_title
from folio.ingest import join_lines
from folio.layout_preview import DATA_DIR, docling_bbox, draw_boxes
from folio.combine import (
    constrain_groups,
    join_group_text,
    parse_groups,
    recover_groups,
    singleton_groups,
)
from folio.llm import chat, ensure_model_loaded, ensure_named_model, ping_and_test
from folio.prompts import combine_page_prompt
from folio.progress import Progress, print_stage_times
from folio.prompts import context_sections_translate_prompt
from folio.store import connect, init_schema
from folio.translate import previous_overlap_sections, selected_prompt_file
from folio.validate import validate_translation


ROOT = Path(__file__).resolve().parents[2]
HEADER_LABELS = {"page_header", "page_footer"}
BOX_COLOR = (1, 0, 0)


def union_bbox(boxes: list[list[float]]) -> list[float]:
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def box_area(bbox: list[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def center_inside(span_bbox: list[float], box: list[float], pad: float = 1.5) -> bool:
    cx = (span_bbox[0] + span_bbox[2]) / 2
    cy = (span_bbox[1] + span_bbox[3]) / 2
    return box[0] - pad <= cx <= box[2] + pad and box[1] - pad <= cy <= box[3] + pad


def load_page_spans(pdf_path: Path, page: int) -> list[dict]:
    spans = []
    with pymupdf.open(pdf_path) as doc:
        page_dict = doc[page - 1].get_text("dict", sort=True)
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text") or ""
                    if not text.strip():
                        continue
                    direction = line.get("dir") or (1.0, 0.0)
                    spans.append(
                        {
                            "text": text,
                            "bbox": [float(v) for v in span["bbox"]],
                            "font": str(span.get("font") or ""),
                            "size": float(span.get("size") or 0),
                            "color": span.get("color"),
                            "dir": (float(direction[0]), float(direction[1])),
                        }
                    )
    return spans


def load_page_rules(pdf_path: Path, page: int) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    horizontal = []
    vertical = []
    with pymupdf.open(pdf_path) as doc:
        for drawing in doc[page - 1].get_drawings():
            rect = drawing.get("rect")
            if rect is None:
                continue
            if rect.height <= 2.5 and rect.width >= 20:
                horizontal.append((float(rect.x0), float((rect.y0 + rect.y1) / 2), float(rect.x1)))
            elif rect.width <= 2.5 and rect.height >= 20:
                vertical.append((float((rect.x0 + rect.x1) / 2), float(rect.y0), float(rect.y1)))
    return horizontal, vertical


def split_spans_by_rules(
    spans: list[dict],
    horizontal: list[tuple[float, float, float]],
    vertical: list[tuple[float, float, float]],
) -> list[list[dict]]:
    groups = [spans]
    for x0, y, x1 in horizontal:
        next_groups = []
        for group in groups:
            bbox = union_bbox([span["bbox"] for span in group])
            overlap = min(bbox[2], x1) - max(bbox[0], x0)
            if overlap < 12 or not (bbox[1] + 2 < y < bbox[3] - 2):
                next_groups.append(group)
                continue
            above = [span for span in group if (span["bbox"][1] + span["bbox"][3]) / 2 < y]
            below = [span for span in group if (span["bbox"][1] + span["bbox"][3]) / 2 >= y]
            if above and below:
                next_groups.extend([above, below])
            else:
                next_groups.append(group)
        groups = next_groups
    for x, y0, y1 in vertical:
        next_groups = []
        for group in groups:
            bbox = union_bbox([span["bbox"] for span in group])
            overlap = min(bbox[3], y1) - max(bbox[1], y0)
            if overlap < 12 or not (bbox[0] + 2 < x < bbox[2] - 2):
                next_groups.append(group)
                continue
            left = [span for span in group if (span["bbox"][0] + span["bbox"][2]) / 2 < x]
            right = [span for span in group if (span["bbox"][0] + span["bbox"][2]) / 2 >= x]
            if left and right:
                next_groups.extend([left, right])
            else:
                next_groups.append(group)
        groups = next_groups
    return groups


def block_color(spans: list[dict]):
    weights: dict = {}
    for span in spans:
        color = span.get("color")
        weights[color] = weights.get(color, 0) + len((span.get("text") or "").strip())
    if not weights:
        return 0
    return max(weights, key=lambda color: weights[color])


def block_rotate(spans: list[dict]) -> int:
    dx = sum(span.get("dir", (1.0, 0.0))[0] for span in spans)
    dy = sum(span.get("dir", (1.0, 0.0))[1] for span in spans)
    if abs(dy) > abs(dx):
        return 90 if dy < 0 else 270
    if dx < 0:
        return 180
    return 0


def make_docling_converter():
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_ocr = False
    options.do_table_structure = True
    options.accelerator_options = AcceleratorOptions(num_threads=4, device=AcceleratorDevice.CPU)
    print("Loading Docling once on CPU, OCR off …")
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def load_docling_items(
    pdf_path: Path,
    pages: list[int],
    converter=None,
) -> dict[int, list[dict]]:
    from docling_core.types.doc.common.content_layer import ContentLayer

    if converter is None:
        converter = make_docling_converter()

    found: dict[int, list[dict]] = {}
    with pymupdf.open(pdf_path) as doc:
        page_heights = {page: float(doc[page - 1].rect.height) for page in pages}

    for page in pages:
        print(f"Docling: converting page {page} on CPU, OCR off …")
        document = converter.convert(str(pdf_path), page_range=(page, page)).document
        page_info = document.pages.get(page)
        page_height = (
            float(page_info.size.height)
            if page_info and page_info.size
            else page_heights[page]
        )
        items = []
        index = 1
        for item, _level in document.iterate_items(
            page_no=page,
            included_content_layers=set(ContentLayer),
            traverse_pictures=True,
        ):
            cells = getattr(getattr(item, "data", None), "table_cells", None)
            if cells:
                for cell in cells:
                    text = (getattr(cell, "text", "") or "").strip()
                    cell_bbox = getattr(cell, "bbox", None)
                    if not text or cell_bbox is None:
                        continue
                    items.append(
                        {
                            "id": f"p{page:04d}_h{index:03d}",
                            "label": "table_cell",
                            "bbox": docling_bbox(cell_bbox, page_height),
                            "docling_text": text,
                        }
                    )
                    index += 1
                continue
            text = (getattr(item, "orig", None) or getattr(item, "text", "") or "").strip()
            prov = item.prov[0] if getattr(item, "prov", None) else None
            if not text or prov is None:
                continue
            items.append(
                {
                    "id": f"p{page:04d}_h{index:03d}",
                    "label": str(getattr(item, "label", "text")),
                    "bbox": docling_bbox(prov.bbox, page_height),
                    "docling_text": text,
                }
            )
            index += 1
        found[page] = items
    return found


def spans_to_text(members: list[dict]) -> str:
    members = sorted(members, key=lambda span: (round(span["bbox"][1], 1), span["bbox"][0]))
    lines: list[list[dict]] = []
    for span in members:
        if lines and abs(span["bbox"][1] - lines[-1][0]["bbox"][1]) <= 2.0:
            lines[-1].append(span)
        else:
            lines.append([span])
    line_texts = []
    for line in lines:
        line.sort(key=lambda span: span["bbox"][0])
        parts = [line[0]["text"]]
        for prev, span in zip(line, line[1:]):
            gap = span["bbox"][0] - prev["bbox"][2]
            if gap > 1.0 and not parts[-1].endswith(" ") and not span["text"].startswith(" "):
                parts.append(" ")
            parts.append(span["text"])
        line_texts.append("".join(parts))
    return join_lines(line_texts)


def assign_spans(
    items: list[dict],
    spans: list[dict],
    horizontal: list[tuple[float, float, float]] | None = None,
    vertical: list[tuple[float, float, float]] | None = None,
) -> tuple[list[dict], list[dict]]:
    assigned: list[list[dict]] = [[] for _ in items]
    leftovers = []
    for span in spans:
        candidates = [
            index
            for index, item in enumerate(items)
            if center_inside(span["bbox"], item["bbox"])
        ]
        if not candidates:
            leftovers.append(span)
            continue
        best = min(candidates, key=lambda index: box_area(items[index]["bbox"]))
        assigned[best].append(span)

    blocks = []
    horizontal = horizontal or []
    vertical = vertical or []
    for item, members in zip(items, assigned):
        if not members:
            continue
        groups = [members]
        if item["label"] not in HEADER_LABELS:
            groups = split_spans_by_rules(members, horizontal, vertical)
        for group_index, group in enumerate(groups, start=1):
            text = spans_to_text(group)
            if not text:
                continue
            bbox = union_bbox([span["bbox"] for span in group])
            sizes = [span["size"] for span in group if span["size"]]
            sizes.sort()
            block_id = item["id"] if len(groups) == 1 else f"{item['id']}{chr(96 + group_index)}"
            blocks.append(
                {
                    "id": block_id,
                    "label": item["label"],
                    "bbox": bbox,
                    "docling_bbox": item["bbox"],
                    "docling_text": item["docling_text"],
                    "source_text": text,
                    "font_size": sizes[len(sizes) // 2] if sizes else None,
                    "font": group[0]["font"],
                    "color": block_color(group),
                    "rotate": block_rotate(group),
                }
            )
    return blocks, leftovers


def extract_hybrid_page(pdf_path: Path, page: int, items: list[dict]) -> dict:
    spans = load_page_spans(pdf_path, page)
    horizontal, vertical = load_page_rules(pdf_path, page)
    blocks, leftovers = assign_spans(items, spans, horizontal, vertical)
    return {
        "page": page,
        "blocks": blocks,
        "leftover_spans": [
            {"text": span["text"], "bbox": span["bbox"]} for span in leftovers
        ],
    }


def translatable(block: dict) -> bool:
    return block["label"] not in HEADER_LABELS and bool(block["source_text"].strip())


def translate_hybrid_blocks(
    blocks: list[dict],
    config: AppConfig,
    *,
    book_title: str,
) -> list[dict]:
    model_key = ensure_model_loaded(config)
    translations: dict[str, str] = {}
    done = []
    todo = [block for block in blocks if translatable(block)]
    print(f"Translating {len(todo)} hybrid blocks without combiner …")
    for index, block in enumerate(todo):
        previous_original, previous_translation = previous_overlap_sections(
            todo,
            index,
            config.context_overlap,
            translations,
        )
        prompt = context_sections_translate_prompt(
            block["source_text"],
            config.target_language,
            book_title=book_title,
            previous_original=previous_original,
            previous_translation=previous_translation,
            template_path=selected_prompt_file(config, use_glossary=False),
        )
        result = chat(config, prompt, model_key=model_key)
        translated = (result.text or "").strip()
        checks = validate_translation(
            block["source_text"],
            translated,
            finish_reason=result.finish_reason,
        )
        translations[block["id"]] = translated
        item = dict(block)
        item["translated_text"] = translated
        item["checks"] = checks
        done.append(item)
        preview = translated.replace("\n", " ")[:80]
        print(f"  {block['id']} {preview}")
    return done


def insert_rotated_text(
    page: pymupdf.Page,
    rect: pymupdf.Rect,
    text: str,
    *,
    fontname: str,
    fontfile: Path,
    start_size: float,
    color: tuple[float, float, float],
    rotate: int,
) -> None:
    font = pymupdf.Font(fontfile=str(fontfile))
    long_side = rect.height if rotate in {90, 270} else rect.width
    short_side = rect.width if rotate in {90, 270} else rect.height
    size = min(start_size, max(MIN_FONT_SIZE, short_side - 1.0))
    while size >= MIN_FONT_SIZE:
        if font.text_length(text, size) <= long_side - 2:
            break
        size -= 0.25
    size = max(size, MIN_FONT_SIZE)
    grown = pymupdf.Rect(rect)
    needed = font.text_length(text, size) + 2.0
    if rotate in {90, 270}:
        extra = max(0.0, needed - grown.height)
        if extra:
            grown.y0 -= extra / 2
            grown.y1 += extra / 2
    else:
        extra = max(0.0, needed - grown.width)
        if extra:
            grown.x0 -= extra / 2
            grown.x1 += extra / 2
    rc = page.insert_textbox(
        grown,
        text,
        fontname=fontname,
        fontsize=size,
        color=color,
        align=pymupdf.TEXT_ALIGN_CENTER,
        rotate=rotate,
    )
    if rc >= 0:
        return
    for _ in range(12):
        if rotate in {90, 270}:
            grown.y0 -= 2
            grown.y1 += 2
        else:
            grown.x0 -= 2
            grown.x1 += 2
        rc = page.insert_textbox(
            grown,
            text,
            fontname=fontname,
            fontsize=size,
            color=color,
            align=pymupdf.TEXT_ALIGN_CENTER,
            rotate=rotate,
        )
        if rc >= 0:
            return


def apply_hybrid_translations(
    page_obj: pymupdf.Page,
    blocks: list[dict],
    *,
    show_boxes: bool = False,
) -> None:
    right_limit = content_right(page_obj)
    background = page_obj.get_pixmap(alpha=False)
    jobs = []
    for block in blocks:
        translated = (block.get("translated_text") or "").strip()
        if not translated:
            continue
        bbox = block["bbox"]
        style = block_style(page_obj, bbox)
        if block.get("color") is not None:
            style = dict(style)
            style["color"] = int_to_rgb(block["color"])
        jobs.append((block, translated, style))
        fill = sample_background(pymupdf.Rect(bbox), background)
        page_obj.add_redact_annot(pymupdf.Rect(bbox), fill=fill)
    if jobs:
        page_obj.apply_redactions(images=0)
    registered: set[str] = set()
    for index, (block, translated, style) in enumerate(jobs):
        rect = pymupdf.Rect(block["bbox"])
        rotate = int(block.get("rotate") or 0)
        next_top = None
        if rotate == 0 and index + 1 < len(jobs):
            next_top = float(jobs[index + 1][0]["bbox"][1])
        if rotate == 0:
            rect = expand_insert_rect(rect, right_limit=right_limit, next_top=next_top)
        font_name = str(style["font_name"])
        mixed = rotate == 0 and leading_bold_sentence_count(style) > 0
        base_style = "italic" if "ital" in font_name.lower() else "regular"
        fontfile = FONT_FALLBACKS[base_style] if mixed else fallback_fontfile(font_name)
        fontname = f"ru_{base_style if mixed else font_style(font_name)}"
        if fontname not in registered:
            page_obj.insert_font(fontname=fontname, fontfile=str(fontfile))
            registered.add(fontname)
        if mixed and "ru_bold" not in registered:
            page_obj.insert_font(fontname="ru_bold", fontfile=str(FONT_FALLBACKS["bold"]))
            registered.add("ru_bold")
        if rotate:
            insert_rotated_text(
                page_obj,
                rect,
                translated,
                fontname=fontname,
                fontfile=fontfile,
                start_size=float(block.get("font_size") or 10.75),
                color=style["color"],
                rotate=rotate,
            )
            continue
        insert_fitted_text(
            page_obj,
            rect,
            translated,
            fontname=fontname,
            fontfile=fontfile,
            start_size=float(block.get("font_size") or 10.75),
            color=style["color"],
            bold_fontname="ru_bold",
            bold_fontfile=FONT_FALLBACKS["bold"],
            leading_bold_sentences=leading_bold_sentence_count(style),
        )
    if not show_boxes:
        return
    for block in blocks:
        rect = pymupdf.Rect(block["bbox"])
        page_obj.draw_rect(rect, color=BOX_COLOR, width=0.9)
        page_obj.insert_text(
            (rect.x0, max(8, rect.y0 - 1)),
            block["id"][-4:],
            fontsize=6,
            color=BOX_COLOR,
        )


def export_hybrid_pdf(
    pdf_path: Path,
    page: int,
    blocks: list[dict],
    output_path: Path,
    *,
    show_boxes: bool = True,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as doc:
        apply_hybrid_translations(doc[page - 1], blocks, show_boxes=show_boxes)
        doc.select([page - 1])
        doc.save(output_path, garbage=4, deflate=True)
    return output_path


def export_hybrid_book_pdf(
    pdf_path: Path,
    pages: dict[int, list[dict]],
    output_path: Path,
    *,
    total_started: float | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    progress = Progress(len(pages), page_to=max(pages) if pages else None)
    print(f"Exporting hybrid PDF pages: {len(pages)}, pages left {len(pages)}")
    with pymupdf.open(pdf_path) as doc:
        for page, blocks in pages.items():
            started = time.perf_counter()
            apply_hybrid_translations(doc[page - 1], blocks, show_boxes=False)
            progress.mark(time.perf_counter() - started)
            print(f"  export page {page} | {progress.line(page=page, total_started=total_started)}")
        doc.save(output_path, garbage=4, deflate=True)
    return output_path


def page_stem(page: int) -> str:
    return f"p{page:04d}"


def write_folder_index(output_dir: Path, pages: list[int]) -> Path:
    rows = []
    for page in pages:
        stem = page_stem(page)
        rows.append(
            "<tr>"
            f"<td>{page}</td>"
            f"<td><a href='{stem}_source_boxes.pdf'>source boxes</a></td>"
            f"<td><a href='{stem}_translated.pdf'>translated</a></td>"
            f"<td><a href='{stem}_blocks.json'>blocks json</a></td>"
            "</tr>"
        )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Hybrid every 20th page</title>
  <style>
    body {{ font-family: Segoe UI, sans-serif; margin: 24px; }}
    table {{ border-collapse: collapse; }}
    td, th {{ border: 1px solid #ccc; padding: 6px 10px; }}
  </style>
</head>
<body>
  <h1>Hybrid sample: every 20th page</h1>
  <p>Docling finds the blocks. PyMuPDF restores the original text and style.
     Translation runs without the combiner. Red boxes mark the blocks used for export.</p>
  <ul>
    <li><code>*_source_boxes.pdf</code> — original page with red boxes around hybrid blocks</li>
    <li><code>*_translated.pdf</code> — Russian text in those boxes, with red boxes for checking</li>
    <li><code>*_blocks.json</code> — source text, translation, labels, and leftover spans</li>
  </ul>
  <table>
    <tr><th>Page</th><th>Original</th><th>Translation</th><th>Data</th></tr>
    {''.join(rows)}
  </table>
</body>
</html>
"""
    path = output_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    about = output_dir / "about.txt"
    about.write_text(
        "\n".join(
            [
                "Hybrid layout sample for every 20th page of the book.",
                "",
                "Pages: " + ", ".join(str(page) for page in pages),
                "",
                "Files:",
                "  pXXXX_source_boxes.pdf  original page, red boxes around hybrid blocks",
                "  pXXXX_translated.pdf    translated page, red boxes for validation",
                "  pXXXX_blocks.json       source text, translation, labels, leftovers",
                "  index.html              list of all pages in this folder",
                "",
                "Hybrid means: Docling chooses the block boxes, PyMuPDF restores",
                "the original text, font, size, and color. Combiner is not used.",
                "Page headers stay in English.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def run_hybrid_experiment(
    pdf_path: Path,
    db_path: Path,
    pages: list[int],
    *,
    translate: bool = True,
    output_dir: Path | None = None,
    resume: bool = True,
) -> list[Path]:
    config = load_config()
    conn = connect(db_path)
    try:
        init_schema(conn)
        book_title = load_book_title(conn)
    finally:
        conn.close()

    out_dir = output_dir or DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if translate:
        print("Checking LM Studio and the model …")
        model_key, test = ping_and_test(config)
        print(f"Model: {model_key}")
        print(f"Test translation: {test.text}")

    pending = []
    for page in pages:
        translated_pdf = out_dir / f"{page_stem(page)}_translated.pdf"
        if resume and translate and translated_pdf.exists():
            print(f"Skip page {page}: {translated_pdf.name} already exists")
            continue
        pending.append(page)

    outputs = []
    progress = Progress(len(pending), page_to=pages[-1] if pages else None)
    print(f"Hybrid pages: {len(pending)} of {len(pages)}, pages left {len(pending)}")
    converter = make_docling_converter() if pending else None
    for page in pending:
        page_started = time.perf_counter()
        docling_pages = load_docling_items(pdf_path, [page], converter=converter)
        extracted = extract_hybrid_page(pdf_path, page, docling_pages[page])
        print(f"\n=== page {page}: {len(extracted['blocks'])} hybrid blocks ===")
        for block in extracted["blocks"]:
            print(f"{block['id']} [{block['label']}] {block['source_text'][:110]}")
        if extracted["leftover_spans"]:
            print("leftover spans:")
            for span in extracted["leftover_spans"]:
                print(f"  {span['text'][:80]}")

        preview_boxes = [
            {"label": block["id"][-4:], "bbox": block["bbox"]}
            for block in extracted["blocks"]
        ]
        preview_pdf = out_dir / f"{page_stem(page)}_source_boxes.pdf"
        draw_boxes(pdf_path, page, preview_boxes, preview_pdf)

        translated_blocks = extracted["blocks"]
        if translate:
            translated_only = translate_hybrid_blocks(
                extracted["blocks"],
                config,
                book_title=book_title,
            )
            by_id = {item["id"]: item for item in translated_only}
            translated_blocks = []
            for block in extracted["blocks"]:
                item = dict(block)
                if block["id"] in by_id:
                    item["translated_text"] = by_id[block["id"]]["translated_text"]
                    item["checks"] = by_id[block["id"]]["checks"]
                translated_blocks.append(item)

        dump_path = out_dir / f"{page_stem(page)}_blocks.json"
        dump_path.write_text(
            json.dumps(
                {
                    "page": page,
                    "blocks": translated_blocks,
                    "leftover_spans": extracted["leftover_spans"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        outputs.append(preview_pdf)
        outputs.append(dump_path)
        if translate:
            pdf_out = out_dir / f"{page_stem(page)}_translated.pdf"
            export_hybrid_pdf(pdf_path, page, translated_blocks, pdf_out)
            print(f"wrote {pdf_out}")
            outputs.append(pdf_out)
        progress.mark(time.perf_counter() - page_started)
        print(f"  hybrid page {page} | {progress.line()}")

    index_path = write_folder_index(out_dir, pages)
    outputs.append(index_path)
    print(f"Index: {index_path}")
    return outputs


def hybrid_work_dir(pdf_path: Path) -> Path:
    from folio.ingest import slugify

    return DATA_DIR / f"{slugify(pdf_path.name)}_hybrid"


def page_state_path(work_dir: Path, page: int) -> Path:
    return work_dir / f"{page_stem(page)}.json"


def load_page_state(work_dir: Path, page: int) -> dict | None:
    path = page_state_path(work_dir, page)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_page_state(work_dir: Path, page: int, state: dict) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    page_state_path(work_dir, page).write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def hybrid_block_as_segment(block: dict) -> dict:
    font = str(block.get("font") or "")
    lower = font.lower()
    return {
        "id": block["id"],
        "kind": block.get("label") or "text",
        "font": font,
        "font_size": block.get("font_size"),
        "color": block.get("color"),
        "italic": "italic" in lower or "ital" in lower,
        "bold": "bold" in lower or "semibold" in lower or "medium" in lower,
        "bbox": block["bbox"],
        "source_text": block["source_text"],
    }


def merge_hybrid_groups(blocks: list[dict], groups: list[list[str]]) -> list[dict]:
    by_id = {block["id"]: block for block in blocks}
    merged = []
    for ids in groups:
        members = [by_id[item_id] for item_id in ids]
        item = dict(members[0])
        item["member_ids"] = ids
        if len(members) > 1:
            item["id"] = "+".join(ids)
            item["bbox"] = union_bbox([member["bbox"] for member in members])
            item["source_text"] = join_group_text(
                {member["id"]: {"source_text": member["source_text"]} for member in members},
                ids,
            )
            item["docling_text"] = item["source_text"]
            item["rotate"] = 0 if any(int(member.get("rotate") or 0) == 0 for member in members) else int(members[0].get("rotate") or 0)
        merged.append(item)
    return merged


def combine_hybrid_blocks(
    blocks: list[dict],
    config: AppConfig,
    *,
    book_title: str,
    page: int,
    model_key: str,
) -> tuple[list[list[str]], str]:
    from folio.combine import segments_payload

    segments = [hybrid_block_as_segment(block) for block in blocks]
    if not segments:
        return [], "ok"
    prompt = combine_page_prompt(
        book_title=book_title,
        page=page,
        segments_json=segments_payload(segments),
    )
    groups = singleton_groups(segments)
    status = "fallback: no reply"
    last_error = None
    raw = ""
    for attempt in range(1, 3):
        try:
            result = chat(
                config,
                prompt,
                model_key=model_key,
                temperature=config.glossary_review_temperature,
                max_tokens=2048,
            )
            raw = result.text or ""
            try:
                parsed = parse_groups(raw, segments)
            except Exception:
                parsed = recover_groups(raw, segments)
            groups = constrain_groups(parsed, {item["id"]: item for item in segments})
            status = "ok" if attempt == 1 else "ok after retry"
            last_error = None
            break
        except Exception as exc:
            last_error = exc
            groups = singleton_groups(segments)
            status = f"fallback: {exc}"
    if last_error is not None:
        status = f"fallback: {last_error}"
        print(f"    raw: {raw[:1200]}")
    return groups, status


def run_hybrid_book(
    pdf_path: Path,
    db_path: Path,
    *,
    page_from: int,
    page_to: int,
    rewrite: bool = False,
    output_path: Path | None = None,
    total_started: float | None = None,
    extra_stages: list[tuple[str, float]] | None = None,
) -> Path:
    from folio.ingest import slugify

    book_started = total_started if total_started is not None else time.perf_counter()
    stages: list[tuple[str, float]] = []
    config = load_config()
    conn = connect(db_path)
    try:
        init_schema(conn)
        book_title = load_book_title(conn)
        page_count = int(
            conn.execute("SELECT page_count FROM books ORDER BY id DESC LIMIT 1").fetchone()["page_count"]
        )
    finally:
        conn.close()

    start = max(1, page_from)
    end = min(page_count, page_to)
    pages = list(range(start, end + 1))
    work_dir = hybrid_work_dir(pdf_path)
    if rewrite:
        for page in pages:
            path = page_state_path(work_dir, page)
            if path.exists():
                path.unlink()
        print(f"Cleared old hybrid results for pages {start}-{end}")
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"1/4 Hybrid layout: pages {start}-{end}")
    stage_started = time.perf_counter()
    pending_extract = [
        page
        for page in pages
        if rewrite or "blocks" not in (load_page_state(work_dir, page) or {})
    ]
    if pending_extract:
        progress = Progress(len(pending_extract), page_to=end)
        print(f"Extracting {len(pending_extract)} pages, pages left {len(pending_extract)}")
        converter = make_docling_converter()
        for page in pending_extract:
            started = time.perf_counter()
            docling_pages = load_docling_items(pdf_path, [page], converter=converter)
            extracted = extract_hybrid_page(pdf_path, page, docling_pages[page])
            save_page_state(
                work_dir,
                page,
                {
                    "page": page,
                    "blocks": extracted["blocks"],
                    "leftover_spans": extracted["leftover_spans"],
                },
            )
            progress.mark(time.perf_counter() - started)
            print(
                f"  layout page {page}: {len(extracted['blocks'])} blocks | "
                f"{progress.line(page=page, total_started=book_started)}"
            )
    else:
        print("Hybrid layout already saved. Skipping extract.")
    stages.append(("layout", time.perf_counter() - stage_started))

    print("2/4 Qwen combiner …")
    stage_started = time.perf_counter()
    pending_combine = []
    for page in pages:
        state = load_page_state(work_dir, page) or {}
        if rewrite or "groups" not in state:
            pending_combine.append(page)
    if pending_combine:
        model_key = ensure_named_model(
            config,
            config.glossary_review_model,
            context_length=config.combiner_context_length,
        )
        print(f"Qwen combiner: {model_key}, context {config.combiner_context_length}")
        progress = Progress(len(pending_combine), page_to=end)
        for page in pending_combine:
            started = time.perf_counter()
            state = load_page_state(work_dir, page) or {"page": page, "blocks": []}
            groups, status = combine_hybrid_blocks(
                state.get("blocks") or [],
                config,
                book_title=book_title,
                page=page,
                model_key=model_key,
            )
            state["groups"] = groups
            state["combine_status"] = status
            state.pop("translations", None)
            save_page_state(work_dir, page, state)
            merged = sum(1 for ids in groups if len(ids) > 1)
            progress.mark(time.perf_counter() - started)
            print(
                f"  combine page {page}: {len(state.get('blocks') or [])} -> {len(groups)} groups, "
                f"merged {merged} ({status}) | {progress.line(page=page, total_started=book_started)}"
            )
    else:
        print("Combiner groups already saved. Skipping combine.")
    stages.append(("combiner", time.perf_counter() - stage_started))

    print("3/4 Translation …")
    stage_started = time.perf_counter()
    print("Checking LM Studio and the translation model …")
    model_key, test = ping_and_test(config)
    print(f"Model: {model_key}")
    print(f"Test translation: {test.text}")
    jobs = []
    for page in pages:
        state = load_page_state(work_dir, page) or {}
        blocks = state.get("blocks") or []
        groups = state.get("groups") or singleton_groups(blocks)
        merged_blocks = merge_hybrid_groups(blocks, groups)
        translations = dict(state.get("translations") or {})
        for block in merged_blocks:
            if not translatable(block):
                continue
            jobs.append((page, block, translations.get(block["id"])))
    pending_translate = [job for job in jobs if not job[2]]
    print(
        f"Translating {len(pending_translate)} of {len(jobs)} groups on pages {start}-{end}, "
        f"pages left {end - start + 1}"
    )
    if pending_translate:
        model_key = ensure_model_loaded(config)
        progress = Progress(len(pending_translate), page_to=end)
        done_translations: dict[int, dict[str, str]] = {}
        overlap_items = []
        saved_map: dict[str, str] = {}
        for page, block, saved in jobs:
            overlap_items.append({"id": block["id"], "source_text": block["source_text"], "page": page})
            if saved:
                saved_map[block["id"]] = saved
        for index, item in enumerate(overlap_items):
            page = int(item["page"])
            if item["id"] in saved_map:
                continue
            previous_original, previous_translation = previous_overlap_sections(
                overlap_items,
                index,
                config.context_overlap,
                saved_map,
            )
            prompt = context_sections_translate_prompt(
                item["source_text"],
                config.target_language,
                book_title=book_title,
                previous_original=previous_original,
                previous_translation=previous_translation,
                template_path=selected_prompt_file(config, use_glossary=False),
            )
            started = time.perf_counter()
            result = chat(config, prompt, model_key=model_key)
            translated = (result.text or "").strip()
            saved_map[item["id"]] = translated
            done_translations.setdefault(page, {})[item["id"]] = translated
            state = load_page_state(work_dir, page) or {"page": page}
            page_translations = dict(state.get("translations") or {})
            page_translations[item["id"]] = translated
            state["translations"] = page_translations
            save_page_state(work_dir, page, state)
            progress.mark(time.perf_counter() - started)
            preview = translated.replace("\n", " ")[:80]
            print(f"  {item['id']} {preview} | {progress.line(page=page, total_started=book_started)}")
    stages.append(("translation", time.perf_counter() - stage_started))

    print("4/4 Building PDF …")
    stage_started = time.perf_counter()
    export_pages: dict[int, list[dict]] = {}
    for page in pages:
        state = load_page_state(work_dir, page) or {}
        blocks = state.get("blocks") or []
        groups = state.get("groups") or singleton_groups(blocks)
        merged_blocks = merge_hybrid_groups(blocks, groups)
        translations = state.get("translations") or {}
        export_blocks = []
        for block in merged_blocks:
            item = dict(block)
            if item["id"] in translations:
                item["translated_text"] = translations[item["id"]]
            export_blocks.append(item)
        export_pages[page] = export_blocks
    if output_path is None:
        output_path = DATA_DIR / f"{slugify(pdf_path.name)}_ru.pdf"
    export_hybrid_book_pdf(pdf_path, export_pages, output_path, total_started=book_started)
    stages.append(("pdf", time.perf_counter() - stage_started))
    print(f"PDF: {output_path}")
    print_stage_times((extra_stages or []) + stages, book_started)
    return output_path


def every_nth_pages(page_count: int, step: int = 20) -> list[int]:
    return list(range(step, page_count + 1, step))


def main() -> int:
    db = next(DATA_DIR.glob("*.sqlite"))
    conn = connect(db)
    init_schema(conn)
    row = conn.execute(
        "SELECT source_path, page_count FROM books ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    pdf = Path(row["source_path"])
    pages = every_nth_pages(int(row["page_count"]), 20)
    output_dir = DATA_DIR / "hybrid_every20"
    run_hybrid_experiment(
        pdf,
        db,
        pages,
        translate=True,
        output_dir=output_dir,
        resume=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
