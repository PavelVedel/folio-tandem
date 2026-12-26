"""Ask Qwen which neighboring PDF segments belong to one translation unit."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

from folio.config import AppConfig
from folio.glossary import load_book_title
from folio.llm import chat, ensure_named_model
from folio.prompts import combine_page_prompt
from folio.store import connect, init_schema


JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def load_page_segments(conn, page: int) -> list[dict]:
    rows = conn.execute(
        """
        SELECT id, page, seq, kind, source_text, font_size, bbox_json
        FROM segments
        WHERE page = ?
          AND kind IN ('paragraph', 'heading')
          AND LENGTH(source_text) > 0
        ORDER BY seq
        """,
        (page,),
    ).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        item["bbox"] = json.loads(item["bbox_json"]) if item.get("bbox_json") else None
        items.append(item)
    return items


def segments_payload(segments: list[dict]) -> str:
    payload = []
    for item in segments:
        payload.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "font": item.get("font"),
                "font_size": item.get("font_size"),
                "color": item.get("color"),
                "italic": item.get("italic"),
                "bold": item.get("bold"),
                "bbox": [round(float(v), 1) for v in item["bbox"]] if item.get("bbox") else None,
                "text": item["source_text"],
            }
        )
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def attach_text_style(pdf_path: Path, page_number: int, segments: list[dict]) -> None:
    with pymupdf.open(pdf_path) as doc:
        page = doc[page_number - 1]
        blocks = [block for block in page.get_text("dict").get("blocks", []) if block.get("type") == 0]
        for item in segments:
            bbox = item.get("bbox")
            if not bbox:
                continue
            target = pymupdf.Rect(bbox)
            best = None
            best_overlap = 0.0
            for block in blocks:
                overlap = abs(target & pymupdf.Rect(block["bbox"]))
                if overlap > best_overlap:
                    best = block
                    best_overlap = overlap
            if not best:
                continue
            for line in best.get("lines", []):
                for span in line.get("spans", []):
                    text = (span.get("text") or "").strip()
                    if not text:
                        continue
                    font = str(span.get("font") or "")
                    lower = font.lower()
                    item["font"] = font
                    item["color"] = span.get("color")
                    item["italic"] = "italic" in lower or "oblique" in lower or "ital" in lower
                    item["bold"] = "bold" in lower or "semibold" in lower or "medium" in lower
                    break
                if item.get("font"):
                    break


def singleton_groups(segments: list[dict]) -> list[list[str]]:
    return [[item["id"]] for item in segments]


def parse_groups(text: str, segments: list[dict]) -> list[list[str]]:
    match = JSON_BLOCK.search(text)
    if not match:
        raise ValueError("Qwen did not return JSON.")
    data = json.loads(match.group(0))
    raw_groups = data.get("groups")
    if not isinstance(raw_groups, list) or not raw_groups:
        raise ValueError("JSON has no groups.")

    expected = [item["id"] for item in segments]
    seen: list[str] = []
    groups: list[list[str]] = []
    for raw in raw_groups:
        ids = raw.get("ids") if isinstance(raw, dict) else raw
        if not isinstance(ids, list) or not ids:
            raise ValueError("A group has no ids.")
        clean = [str(item) for item in ids]
        groups.append(clean)
        seen.extend(clean)

    if seen != expected:
        raise ValueError("Grouped ids do not match the page segments in order.")
    return groups


def join_group_text(segments_by_id: dict[str, dict], ids: list[str]) -> str:
    return " ".join(segments_by_id[segment_id]["source_text"].strip() for segment_id in ids)


def stacked_neighbors(first: dict, second: dict) -> bool:
    if not first.get("bbox") or not second.get("bbox"):
        return False
    ax0, ay0, ax1, ay1 = [float(v) for v in first["bbox"]]
    bx0, by0, bx1, by1 = [float(v) for v in second["bbox"]]
    left_close = abs(ax0 - bx0) <= 18
    stacked = by0 >= ay0 - 2 and (by0 - ay1) <= 6
    overlap = min(ax1, bx1) - max(ax0, bx0)
    min_width = min(ax1 - ax0, bx1 - bx0)
    return left_close and stacked and min_width > 0 and overlap >= 0.5 * min_width


def constrain_groups(groups: list[list[str]], segments_by_id: dict[str, dict]) -> list[list[str]]:
    constrained: list[list[str]] = []
    for ids in groups:
        current = [ids[0]]
        for previous, nxt in zip(ids, ids[1:]):
            if stacked_neighbors(segments_by_id[previous], segments_by_id[nxt]):
                current.append(nxt)
            else:
                constrained.append(current)
                current = [nxt]
        constrained.append(current)
    return constrained


def latest_combine_run_id(conn, book_id: int, page_from: int, page_to: int) -> int | None:
    row = conn.execute(
        """
        SELECT id FROM combine_runs
        WHERE book_id = ? AND page_from = ? AND page_to = ?
        ORDER BY id DESC LIMIT 1
        """,
        (book_id, page_from, page_to),
    ).fetchone()
    return int(row["id"]) if row else None


def combined_pages_done(conn, combine_run_id: int) -> set[int]:
    return {
        int(row["page"])
        for row in conn.execute(
            "SELECT DISTINCT page FROM segment_groups WHERE combine_run_id = ?",
            (combine_run_id,),
        )
    }


def combine_pages(
    db_path: Path,
    config: AppConfig,
    *,
    page_from: int,
    page_to: int,
    resume: bool = False,
) -> int:
    conn = connect(db_path)
    try:
        init_schema(conn)
        book = conn.execute("SELECT id FROM books ORDER BY id DESC LIMIT 1").fetchone()
        if book is None:
            raise RuntimeError("No book found in the database. Run ingest first.")
        book_title = load_book_title(conn)
        source_path = Path(
            conn.execute("SELECT source_path FROM books ORDER BY id DESC LIMIT 1").fetchone()["source_path"]
        )
        pages = {
            page: load_page_segments(conn, page)
            for page in range(page_from, page_to + 1)
        }
        for page, segments in pages.items():
            attach_text_style(source_path, page, segments)
        combine_run_id = latest_combine_run_id(conn, int(book["id"]), page_from, page_to) if resume else None
        done_pages = combined_pages_done(conn, combine_run_id) if combine_run_id else set()
    finally:
        conn.close()

    pending_pages = [
        page
        for page, segments in pages.items()
        if segments and page not in done_pages
    ]
    if combine_run_id and not pending_pages:
        print(f"Combiner already finished: combine run #{combine_run_id}")
        return combine_run_id

    model_key = ensure_named_model(config, config.glossary_review_model)
    print(f"Qwen combiner: {model_key}")

    if combine_run_id is None:
        conn = connect(db_path)
        try:
            init_schema(conn)
            cursor = conn.execute(
                """
                INSERT INTO combine_runs (
                    book_id, page_from, page_to, model_id, settings_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(book["id"]),
                    page_from,
                    page_to,
                    model_key,
                    json.dumps(
                        {
                            "review_temperature": config.glossary_review_temperature,
                            "review_max_tokens": 1024,
                        },
                        ensure_ascii=False,
                    ),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            combine_run_id = int(cursor.lastrowid)
            conn.commit()
        finally:
            conn.close()
    else:
        print(f"Resuming combine run #{combine_run_id}, pages left: {len(pending_pages)}")

    for page, segments in pages.items():
        if page in done_pages:
            continue
        if not segments:
            print(f"  page {page}: no text segments")
            continue
        prompt = combine_page_prompt(
            book_title=book_title,
            page=page,
            segments_json=segments_payload(segments),
        )
        raw = ""
        try:
            result = chat(
                config,
                prompt,
                model_key=model_key,
                temperature=config.glossary_review_temperature,
                max_tokens=1024,
            )
            raw = result.text
            groups = constrain_groups(parse_groups(raw, segments), {item["id"]: item for item in segments})
            status = "ok"
        except Exception as exc:
            groups = singleton_groups(segments)
            status = f"fallback: {exc}"
        by_id = {item["id"]: item for item in segments}
        conn = connect(db_path)
        try:
            for index, ids in enumerate(groups, start=1):
                conn.execute(
                    """
                    INSERT INTO segment_groups (
                        combine_run_id, page, group_index, segment_ids_json, source_text
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        combine_run_id,
                        page,
                        index,
                        json.dumps(ids, ensure_ascii=False),
                        join_group_text(by_id, ids),
                    ),
                )
            conn.commit()
        finally:
            conn.close()
        merged = sum(1 for ids in groups if len(ids) > 1)
        print(f"  page {page}: {len(segments)} segments -> {len(groups)} groups, merged {merged} ({status})")
        for ids in groups:
            if len(ids) > 1:
                print(f"    {' + '.join(ids)}")
        if status != "ok":
            print(f"    raw: {raw[:300]}")
    return combine_run_id


def load_groups(db_path: Path, combine_run_id: int) -> list[dict]:
    conn = connect(db_path)
    try:
        init_schema(conn)
        rows = []
        for row in conn.execute(
            """
            SELECT page, group_index, segment_ids_json, source_text
            FROM segment_groups
            WHERE combine_run_id = ?
            ORDER BY page, group_index
            """,
            (combine_run_id,),
        ):
            item = dict(row)
            item["segment_ids"] = json.loads(item["segment_ids_json"])
            item["id"] = item["segment_ids"][0]
            rows.append(item)
        return rows
    finally:
        conn.close()
