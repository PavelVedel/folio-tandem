"""Draw red boxes around text blocks found by different split methods."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf

from folio.combine import latest_combine_run_id, load_groups
from folio.store import connect, init_schema


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
BOX_COLOR = (1, 0, 0)
PDFPLUMBER_GAP = 12.0


def union_bbox(boxes: list[list[float]]) -> list[float]:
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def load_ingest_boxes(db_path: Path, page: int) -> list[dict]:
    conn = connect(db_path)
    try:
        init_schema(conn)
        rows = []
        for row in conn.execute(
            """
            SELECT id, kind, source_text, bbox_json
            FROM segments
            WHERE page = ?
              AND kind IN ('paragraph', 'heading', 'header', 'footer')
              AND bbox_json IS NOT NULL
            ORDER BY seq
            """,
            (page,),
        ):
            item = dict(row)
            item["bbox"] = json.loads(item["bbox_json"])
            item["label"] = item["id"]
            rows.append(item)
        return rows
    finally:
        conn.close()


def load_combine_boxes(db_path: Path, page: int) -> list[dict]:
    conn = connect(db_path)
    try:
        init_schema(conn)
        book = conn.execute("SELECT id, page_count FROM books ORDER BY id DESC LIMIT 1").fetchone()
        if book is None:
            return []
        combine_run_id = latest_combine_run_id(conn, int(book["id"]), 1, int(book["page_count"]))
        if combine_run_id is None:
            combine_run_id = latest_combine_run_id(conn, int(book["id"]), page, page)
    finally:
        conn.close()
    if combine_run_id is None:
        return []

    ingest = {item["id"]: item for item in load_ingest_boxes(db_path, page)}
    boxes = []
    for group in load_groups(db_path, combine_run_id):
        if int(group["page"]) != page:
            continue
        members = [ingest[segment_id] for segment_id in group["segment_ids"] if segment_id in ingest]
        if not members:
            continue
        boxes.append(
            {
                "label": "+".join(group["segment_ids"]),
                "bbox": union_bbox([member["bbox"] for member in members]),
                "source_text": group["source_text"],
            }
        )
    return boxes


def load_pymupdf_boxes(pdf_path: Path, page: int, *, mode: str) -> list[dict]:
    boxes = []
    with pymupdf.open(pdf_path) as doc:
        page_dict = doc[page - 1].get_text("dict", sort=True)
        index = 1
        for block in page_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            if mode == "blocks":
                text = " ".join(
                    "".join(span.get("text", "") for span in line.get("spans", []))
                    for line in block.get("lines", [])
                ).strip()
                if not text:
                    continue
                boxes.append(
                    {
                        "label": f"b{index:02d}",
                        "bbox": list(block["bbox"]),
                        "source_text": text,
                    }
                )
                index += 1
                continue
            for line in block.get("lines", []):
                text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
                if not text:
                    continue
                boxes.append(
                    {
                        "label": f"l{index:02d}",
                        "bbox": list(line["bbox"]),
                        "source_text": text,
                    }
                )
                index += 1
    return boxes


def plumber_bbox(item: dict) -> list[float]:
    return [float(item["x0"]), float(item["top"]), float(item["x1"]), float(item["bottom"])]


def load_pdfplumber_boxes(pdf_path: Path, page: int, *, split_gaps: bool) -> list[dict]:
    import pdfplumber

    boxes = []
    with pdfplumber.open(pdf_path) as doc:
        plumber_page = doc.pages[page - 1]
        if not split_gaps:
            for index, line in enumerate(plumber_page.extract_text_lines(), start=1):
                text = (line.get("text") or "").strip()
                if not text:
                    continue
                boxes.append(
                    {
                        "label": f"p{index:02d}",
                        "bbox": plumber_bbox(line),
                        "source_text": text,
                    }
                )
            return boxes

        words = plumber_page.extract_words()
        words.sort(key=lambda word: (round(float(word["top"]), 1), float(word["x0"])))
        lines: list[list[dict]] = []
        for word in words:
            if lines and abs(float(word["top"]) - float(lines[-1][0]["top"])) <= 2.0:
                lines[-1].append(word)
            else:
                lines.append([word])

        index = 1
        for line_words in lines:
            line_words.sort(key=lambda word: float(word["x0"]))
            group = [line_words[0]]
            groups = [group]
            for word in line_words[1:]:
                gap = float(word["x0"]) - float(group[-1]["x1"])
                if gap > PDFPLUMBER_GAP:
                    group = [word]
                    groups.append(group)
                else:
                    group.append(word)
            for group in groups:
                text = " ".join(word["text"] for word in group).strip()
                if not text:
                    continue
                boxes.append(
                    {
                        "label": f"g{index:02d}",
                        "bbox": [
                            min(float(word["x0"]) for word in group),
                            min(float(word["top"]) for word in group),
                            max(float(word["x1"]) for word in group),
                            max(float(word["bottom"]) for word in group),
                        ],
                        "source_text": text,
                    }
                )
                index += 1
    return boxes


def docling_bbox(bbox, page_height: float) -> list[float]:
    top_left = bbox.to_top_left_origin(page_height=page_height)
    return [
        float(min(top_left.l, top_left.r)),
        float(min(top_left.t, top_left.b)),
        float(max(top_left.l, top_left.r)),
        float(max(top_left.t, top_left.b)),
    ]


def load_docling_boxes(pdf_path: Path, page: int) -> list[dict]:
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.doc.common.content_layer import ContentLayer

    options = PdfPipelineOptions()
    options.do_ocr = False
    options.do_table_structure = True
    options.accelerator_options = AcceleratorOptions(num_threads=4, device=AcceleratorDevice.CPU)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    print(f"Docling: converting page {page} on CPU, OCR off …")
    document = converter.convert(str(pdf_path), page_range=(page, page)).document
    page_info = document.pages.get(page)
    page_height = float(page_info.size.height) if page_info and page_info.size else 0.0
    if page_height <= 0:
        with pymupdf.open(pdf_path) as doc:
            page_height = float(doc[page - 1].rect.height)

    boxes = []
    index = 1
    for item, _level in document.iterate_items(
        page_no=page,
        included_content_layers=set(ContentLayer),
    ):
        cells = getattr(getattr(item, "data", None), "table_cells", None)
        if cells:
            for cell in cells:
                text = (getattr(cell, "text", "") or "").strip()
                cell_bbox = getattr(cell, "bbox", None)
                if not text or cell_bbox is None:
                    continue
                boxes.append(
                    {
                        "label": f"d{index:02d}",
                        "bbox": docling_bbox(cell_bbox, page_height),
                        "source_text": text,
                    }
                )
                index += 1
            continue

        text = (getattr(item, "text", "") or "").strip()
        prov = item.prov[0] if getattr(item, "prov", None) else None
        if not text or prov is None:
            continue
        boxes.append(
            {
                "label": f"d{index:02d}",
                "bbox": docling_bbox(prov.bbox, page_height),
                "source_text": text,
            }
        )
        index += 1
    return boxes


def draw_boxes(pdf_path: Path, page_number: int, boxes: list[dict], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_number - 1]
        for item in boxes:
            rect = pymupdf.Rect(item["bbox"])
            page.draw_rect(rect, color=BOX_COLOR, width=0.9)
            label_y = max(8, rect.y0 - 1)
            page.insert_text(
                (rect.x0, label_y),
                str(item["label"])[:40],
                fontsize=6,
                color=BOX_COLOR,
            )
        doc.select([page_number - 1])
        doc.save(output_path, garbage=4, deflate=True)
    return output_path


def build_layout_previews(
    pdf_path: Path,
    db_path: Path,
    page: int,
) -> list[Path]:
    methods = {
        "ingest": load_ingest_boxes(db_path, page),
        "combine": load_combine_boxes(db_path, page),
        "blocks": load_pymupdf_boxes(pdf_path, page, mode="blocks"),
        "lines": load_pymupdf_boxes(pdf_path, page, mode="lines"),
        "pdfplumber": load_pdfplumber_boxes(pdf_path, page, split_gaps=False),
        "pdfplumber_gap": load_pdfplumber_boxes(pdf_path, page, split_gaps=True),
        "docling": load_docling_boxes(pdf_path, page),
    }
    outputs = []
    for name, boxes in methods.items():
        output = DATA_DIR / f"layout_p{page:04d}_{name}.pdf"
        draw_boxes(pdf_path, page, boxes, output)
        print(f"{name}: {len(boxes)} boxes -> {output}")
        outputs.append(output)
    return outputs
