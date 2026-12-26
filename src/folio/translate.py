"""Translate stored segments through Hy-MT3 and save each run."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from folio.config import AppConfig
from folio.glossary import (
    latest_glossary_run_id,
    load_book_title,
    load_glossary_terms,
    load_source_segments,
)
from folio.llm import chat, ensure_model_loaded
from folio.progress import Progress
from folio.prompts import (
    CONTEXT_SUMMARY_PROMPT_FILE,
    PROMPT_VERSION,
    ROOT as PROJECT_ROOT,
    context_sections_translate_prompt,
    context_summary_translate_prompt,
    context_translate_prompt,
    default_translate_prompt,
    delimiter_translate_prompt,
    glossary_translate_prompt,
    prompt_file_for,
    read_template,
)
from folio.store import connect, init_schema
from folio.validate import status_from_checks, validate_translation


TRANSLATABLE = {"paragraph", "heading"}


def term_occurs(term: str, source: str) -> bool:
    flags = 0 if term.isupper() else re.IGNORECASE
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", source, flags=flags) is not None


def applicable_terms(source: str, glossary: list[dict]) -> list[tuple[str, str]]:
    pairs = []
    for item in glossary:
        term_en = item["term_en"]
        term_ru = item.get("term_ru")
        if term_ru and term_occurs(term_en, source):
            pairs.append((term_en, term_ru))
    return pairs


def selected_prompt_file(
    config: AppConfig,
    *,
    use_glossary: bool,
    context_summary: str | None = None,
) -> Path:
    if context_summary:
        return CONTEXT_SUMMARY_PROMPT_FILE
    if use_glossary or "1.8b" in config.model_id.lower():
        return prompt_file_for(
            use_glossary=use_glossary,
            model_id=config.model_id,
            sectioned_overlap_prompt=config.sectioned_overlap_prompt,
        )
    path = Path(config.prompt_file)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def build_prompt(
    source: str,
    config: AppConfig,
    *,
    glossary_pairs: list[tuple[str, str]],
    background: str,
    book_title: str = "",
    use_glossary: bool = False,
) -> str:
    if use_glossary:
        return glossary_translate_prompt(
            source,
            config.target_language,
            glossary_pairs,
            book_title=book_title,
            overlap_text=background,
        )
    # 1.8B is sensitive to extra instructions; 7B uses labeled sections.
    if "1.8b" in config.model_id.lower():
        return default_translate_prompt(source, config.target_language)
    previous_original, previous_translation = "", ""
    if background:
        previous_original = background
    return context_sections_translate_prompt(
        source,
        config.target_language,
        book_title=book_title,
        previous_original=previous_original,
        previous_translation=previous_translation,
        next_original="",
        template_path=selected_prompt_file(config, use_glossary=False),
    )


def previous_background(
    segments: list[dict],
    index: int,
    overlap: int,
    translations: dict[str, str] | None = None,
) -> str:
    if overlap <= 0 or index <= 0:
        return ""
    start = max(0, index - overlap)
    parts = []
    for i in range(start, index):
        source = segments[i]["source_text"]
        if translations is None:
            parts.append(source)
            continue
        translated = translations.get(segments[i]["id"], "")
        parts.append(
            "Original:\n"
            f"{source}\n"
            "Translation:\n"
            f"{translated or '(none)'}"
        )
    return "\n\n".join(parts)


def previous_overlap_sections(
    segments: list[dict],
    index: int,
    overlap: int,
    translations: dict[str, str],
) -> tuple[str, str]:
    if overlap <= 0 or index <= 0:
        return "", ""
    start = max(0, index - overlap)
    originals = []
    translated_parts = []
    for i in range(start, index):
        originals.append(segments[i]["source_text"])
        translated_parts.append(translations.get(segments[i]["id"], "") or "(none)")
    return "\n\n".join(originals), "\n\n".join(translated_parts)


DELIMITER = "|||"


def delimiter_window_source(
    segments: list[dict],
    index: int,
    window: int,
) -> tuple[list[str], str]:
    end = min(len(segments), index + max(window, 1))
    parts = [segments[i]["source_text"] for i in range(index, end)]
    return parts, f" {DELIMITER} ".join(parts)


def extract_first_delimited(translated: str, expected_parts: int) -> str | None:
    pieces = [part.strip() for part in re.split(r"\s*\|\|\|\s*", translated.strip())]
    if expected_parts <= 1:
        return translated.strip() or None
    if len(pieces) != expected_parts or not pieces[0]:
        return None
    return pieces[0]


def next_overlap_text(
    segments: list[dict],
    index: int,
    overlap: int,
    *,
    include_current: bool = False,
) -> str:
    if index < 0 or index >= len(segments):
        return ""
    start = index if include_current else index + 1
    if overlap <= 0:
        return segments[index]["source_text"] if include_current else ""
    if start >= len(segments):
        return ""
    end = min(len(segments), index + 1 + overlap)
    return "\n\n".join(segments[i]["source_text"] for i in range(start, end))


def create_run(
    conn,
    *,
    book_id: int,
    name: str,
    model_id: str,
    use_glossary: bool,
    glossary_run_id: int | None,
    page_from: int,
    page_to: int,
    settings: dict,
) -> int:
    cursor = conn.execute(
        """
        INSERT INTO runs (
            book_id, name, model_id, use_glossary, glossary_run_id,
            page_from, page_to, settings_json, started_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            book_id,
            name,
            model_id,
            1 if use_glossary else 0,
            glossary_run_id,
            page_from,
            page_to,
            json.dumps(settings, ensure_ascii=False),
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    return int(cursor.lastrowid)


def retry_failed(db_path: Path, config: AppConfig, run_id: int) -> int:
    """Translate again only the failed segments of an existing run."""
    conn = connect(db_path)
    try:
        init_schema(conn)
        run = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if run is None:
            raise RuntimeError(f"Run {run_id} not found")
        glossary = []
        book_title = load_book_title(conn)
        if run["use_glossary"] and run["glossary_run_id"]:
            glossary = load_glossary_terms(conn, int(run["glossary_run_id"]))
        failed = [
            dict(row)
            for row in conn.execute(
                """
                SELECT s.id, s.page, s.source_text
                FROM translations t
                JOIN segments s ON s.id = t.segment_id
                WHERE t.run_id = ? AND t.status = 'failed'
                ORDER BY s.page, s.seq
                """,
                (run_id,),
            )
        ]
        use_glossary = bool(run["use_glossary"])
    finally:
        conn.close()

    if not failed:
        print("There are no failed segments to retry.")
        return 0

    model_key = ensure_model_loaded(config)
    repaired = 0
    progress = Progress(len(failed))
    print(f"Retrying failed segments: {len(failed)}")
    for index, segment in enumerate(failed, start=1):
        item_started = time.perf_counter()
        source = segment["source_text"]
        pairs = applicable_terms(source, glossary) if use_glossary else []
        prompt = build_prompt(
            source,
            config,
            glossary_pairs=pairs,
            background="",
            book_title=book_title,
            use_glossary=use_glossary,
        )
        error = None
        translated = ""
        finish_reason = ""
        latency_ms = None
        prompt_tokens = None
        completion_tokens = None
        try:
            result = chat(config, prompt, model_key=model_key)
            translated = result.text
            finish_reason = result.finish_reason
            latency_ms = result.latency_ms
            prompt_tokens = result.prompt_tokens
            completion_tokens = result.completion_tokens
        except Exception as exc:
            error = str(exc)
        checks = validate_translation(
            source,
            translated,
            finish_reason=finish_reason,
            glossary_pairs=pairs if use_glossary else None,
        )
        status = "failed" if error else status_from_checks(checks)
        conn = connect(db_path)
        try:
            conn.execute(
                """
                UPDATE translations
                SET translated_text = ?, status = ?, finish_reason = ?,
                    latency_ms = ?, prompt_tokens = ?, completion_tokens = ?, error = ?
                WHERE run_id = ? AND segment_id = ?
                """,
                (
                    translated,
                    status,
                    finish_reason,
                    latency_ms,
                    prompt_tokens,
                    completion_tokens,
                    error,
                    run_id,
                    segment["id"],
                ),
            )
            conn.execute(
                "DELETE FROM qa_results WHERE run_id = ? AND segment_id = ?",
                (run_id, segment["id"]),
            )
            conn.executemany(
                """
                INSERT INTO qa_results (run_id, segment_id, check_name, result, detail)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (run_id, segment["id"], item["check_name"], item["result"], item["detail"])
                    for item in checks
                ],
            )
            conn.commit()
        finally:
            conn.close()
        progress.mark(time.perf_counter() - item_started)
        print(
            f"  retry {index}/{len(failed)} {segment['id']} {status}"
            f" | {progress.line(page=int(segment['page']) if segment.get('page') is not None else None)}"
        )
        if status != "failed":
            repaired += 1
    return repaired


def translate_pages(
    db_path: Path,
    config: AppConfig,
    *,
    page_from: int,
    page_to: int,
    use_glossary: bool,
    run_name: str | None = None,
    context_summary: str | None = None,
) -> int:
    conn = connect(db_path)
    try:
        init_schema(conn)
        book = conn.execute("SELECT id FROM books ORDER BY id DESC LIMIT 1").fetchone()
        if book is None:
            raise RuntimeError("No book found in the database. Run ingest first.")
        glossary_run_id = latest_glossary_run_id(conn) if use_glossary else None
        if use_glossary and glossary_run_id is None:
            raise RuntimeError("Glossary is empty. Build the glossary first.")
        glossary = load_glossary_terms(conn, glossary_run_id) if glossary_run_id else []
        book_title = load_book_title(conn)
        lookbehind_from = max(1, page_from - 1) if config.context_overlap > 0 else page_from
        lookahead_to = page_to + 2 if config.delimiter_window > 1 else page_to
        context_segments = load_source_segments(conn, lookbehind_from, lookahead_to)
        segments = [
            segment
            for segment in context_segments
            if page_from <= int(segment["page"]) <= page_to
        ]
        book_id = int(book["id"])
        unfinished = conn.execute(
            """
            SELECT id FROM runs
            WHERE book_id = ? AND use_glossary = ? AND page_from = ? AND page_to = ?
              AND finished_at IS NULL
            ORDER BY id DESC LIMIT 1
            """,
            (book_id, 1 if use_glossary else 0, page_from, page_to),
        ).fetchone()
        done_ids = set()
        saved_translations: dict[str, str] = {}
        if unfinished:
            for row in conn.execute(
                "SELECT segment_id, translated_text FROM translations WHERE run_id = ?",
                (unfinished["id"],),
            ):
                done_ids.add(row["segment_id"])
                saved_translations[row["segment_id"]] = row["translated_text"] or ""
    finally:
        conn.close()

    model_key = ensure_model_loaded(config)
    name = run_name or (
        f"p{page_from}-{page_to}-{'glossary' if use_glossary else 'plain'}"
    )

    if unfinished:
        run_id = int(unfinished["id"])
        print(f"Resuming unfinished run #{run_id}, {len(done_ids)} segments already done.")
    else:
        conn = connect(db_path)
        try:
            init_schema(conn)
            run_id = create_run(
                conn,
                book_id=book_id,
                name=name,
                model_id=model_key,
                use_glossary=use_glossary,
                glossary_run_id=glossary_run_id,
                page_from=page_from,
                page_to=page_to,
                settings={
                    "temperature": config.temperature,
                    "top_p": config.top_p,
                    "top_k": config.top_k,
                    "repeat_penalty": config.repeat_penalty,
                    "max_tokens": config.max_tokens,
                    "batch_size": config.batch_size,
                    "context_overlap": config.context_overlap,
                    "delimiter_window": config.delimiter_window,
                    "overlap_with_translation": config.overlap_with_translation,
                    "book_title": book_title,
                    "prompt_version": PROMPT_VERSION,
                    "sectioned_overlap_prompt": config.sectioned_overlap_prompt,
                    "context_summary": context_summary or "",
                    "prompt_file": str(
                        selected_prompt_file(
                            config,
                            use_glossary=use_glossary,
                            context_summary=context_summary,
                        )
                    ),
                    "prompt_template": read_template(
                        selected_prompt_file(
                            config,
                            use_glossary=use_glossary,
                            context_summary=context_summary,
                        )
                    ),
                },
            )
        finally:
            conn.close()

    total = len(segments)
    context_index = {segment["id"]: index for index, segment in enumerate(context_segments)}
    run_translations = dict(saved_translations)
    remaining = [segment for segment in segments if segment["id"] not in done_ids]
    progress = Progress(len(remaining), page_to=page_to)
    print(
        f"Translating {len(remaining)} of {total} segments on pages {page_from}-{page_to}, "
        f"pages left {page_to - page_from + 1}"
    )
    for index, segment in enumerate(segments):
        if segment["id"] in done_ids:
            continue
        segment_started = time.perf_counter()
        source = segment["source_text"]
        pairs = applicable_terms(source, glossary) if use_glossary else []
        delimiter_parts = [source]
        if config.delimiter_window > 1 and not use_glossary and "1.8b" not in config.model_id.lower():
            delimiter_parts, window_source = delimiter_window_source(
                context_segments,
                context_index[segment["id"]],
                config.delimiter_window,
            )
            prompt = delimiter_translate_prompt(
                window_source,
                config.target_language,
                book_title=book_title,
                template_path=selected_prompt_file(config, use_glossary=False),
            )
        elif not use_glossary and "1.8b" not in config.model_id.lower():
            previous_original, previous_translation = previous_overlap_sections(
                context_segments,
                context_index[segment["id"]],
                config.context_overlap,
                run_translations,
            )
            if context_summary:
                prompt = context_summary_translate_prompt(
                    source,
                    config.target_language,
                    book_title=book_title,
                    previous_original=previous_original,
                    previous_translation=previous_translation,
                    context_summary=context_summary,
                )
            else:
                prompt = context_sections_translate_prompt(
                    source,
                    config.target_language,
                    book_title=book_title,
                    previous_original=previous_original,
                    previous_translation=previous_translation,
                    template_path=selected_prompt_file(config, use_glossary=False),
                )
        else:
            background = previous_background(
                context_segments,
                context_index[segment["id"]],
                config.context_overlap,
                translations=run_translations if config.overlap_with_translation else None,
            )
            prompt = build_prompt(
                source,
                config,
                glossary_pairs=pairs,
                background=background,
                book_title=book_title,
                use_glossary=use_glossary,
            )
        error = None
        translated = ""
        finish_reason = ""
        latency_ms = None
        prompt_tokens = None
        completion_tokens = None
        try:
            result = chat(config, prompt, model_key=model_key)
            translated = result.text
            finish_reason = result.finish_reason
            latency_ms = result.latency_ms
            prompt_tokens = result.prompt_tokens
            completion_tokens = result.completion_tokens
        except Exception as exc:  # keep the run going and record the failure
            error = str(exc)

        if not error and config.delimiter_window > 1 and len(delimiter_parts) > 1:
            extracted = extract_first_delimited(translated, len(delimiter_parts))
            if extracted is None:
                error = (
                    f"Delimiter split failed: expected {len(delimiter_parts)} parts, "
                    f"got {translated!r}"
                )
            else:
                translated = extracted

        checks = validate_translation(
            source,
            translated,
            finish_reason=finish_reason,
            glossary_pairs=pairs if use_glossary else None,
        )
        status = "failed" if error else status_from_checks(checks)

        conn = connect(db_path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO translations (
                    run_id, segment_id, translated_text, status, finish_reason,
                    latency_ms, prompt_tokens, completion_tokens, error, prompt_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    segment["id"],
                    translated,
                    status,
                    finish_reason,
                    latency_ms,
                    prompt_tokens,
                    completion_tokens,
                    error,
                    PROMPT_VERSION,
                ),
            )
            conn.executemany(
                """
                INSERT INTO qa_results (run_id, segment_id, check_name, result, detail)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (run_id, segment["id"], item["check_name"], item["result"], item["detail"])
                    for item in checks
                ],
            )
            conn.commit()
        finally:
            conn.close()
        run_translations[segment["id"]] = translated

        progress.mark(time.perf_counter() - segment_started)
        print(
            f"  {index + 1}/{total} {segment['id']} {status}"
            + (f" ({latency_ms} ms)" if latency_ms is not None else "")
            + f" | {progress.line(page=int(segment['page']))}"
        )

    conn = connect(db_path)
    try:
        conn.execute(
            "UPDATE runs SET finished_at = ? WHERE id = ?",
            (datetime.now(timezone.utc).isoformat(), run_id),
        )
        conn.commit()
    finally:
        conn.close()
    return run_id


def translate_combined_pages(
    db_path: Path,
    config: AppConfig,
    *,
    combine_run_id: int,
    page_from: int,
    page_to: int,
    run_name: str | None = None,
    resume: bool = False,
) -> int:
    from folio.combine import load_groups

    groups = [
        group
        for group in load_groups(db_path, combine_run_id)
        if page_from <= int(group["page"]) <= page_to
    ]
    if not groups:
        raise RuntimeError(f"Combine run #{combine_run_id} has no groups.")

    conn = connect(db_path)
    try:
        init_schema(conn)
        book = conn.execute("SELECT id FROM books ORDER BY id DESC LIMIT 1").fetchone()
        if book is None:
            raise RuntimeError("No book found in the database. Run ingest first.")
        book_title = load_book_title(conn)
        book_id = int(book["id"])
        unfinished = None
        saved_translations: dict[str, str] = {}
        if resume:
            for row in conn.execute(
                """
                SELECT id, settings_json FROM runs
                WHERE book_id = ? AND use_glossary = 0 AND page_from = ? AND page_to = ?
                  AND finished_at IS NULL
                ORDER BY id DESC
                """,
                (book_id, page_from, page_to),
            ):
                settings = json.loads(row["settings_json"] or "{}")
                if int(settings.get("combine_run_id") or 0) == combine_run_id:
                    unfinished = row
                    break
            if unfinished:
                for row in conn.execute(
                    """
                    SELECT segment_id, translated_text, status
                    FROM translations
                    WHERE run_id = ?
                    """,
                    (unfinished["id"],),
                ):
                    text = row["translated_text"] or ""
                    if text and row["status"] != "failed":
                        saved_translations[row["segment_id"]] = text
    finally:
        conn.close()

    model_key = ensure_model_loaded(config)
    if unfinished:
        run_id = int(unfinished["id"])
        print(f"Resuming unfinished run #{run_id}, {len(saved_translations)} segments already done.")
    else:
        conn = connect(db_path)
        try:
            init_schema(conn)
            run_id = create_run(
                conn,
                book_id=book_id,
                name=run_name or f"p{page_from}-{page_to}-combined",
                model_id=model_key,
                use_glossary=False,
                glossary_run_id=None,
                page_from=page_from,
                page_to=page_to,
                settings={
                    "temperature": config.temperature,
                    "top_p": config.top_p,
                    "top_k": config.top_k,
                    "repeat_penalty": config.repeat_penalty,
                    "max_tokens": config.max_tokens,
                    "context_overlap": config.context_overlap,
                    "overlap_with_translation": config.overlap_with_translation,
                    "book_title": book_title,
                    "prompt_version": PROMPT_VERSION,
                    "combine_run_id": combine_run_id,
                    "prompt_file": str(selected_prompt_file(config, use_glossary=False)),
                    "prompt_template": read_template(selected_prompt_file(config, use_glossary=False)),
                },
            )
        finally:
            conn.close()

    context_segments = [
        {"id": group["id"], "source_text": group["source_text"], "page": group["page"]}
        for group in groups
    ]
    run_translations: dict[str, str] = dict(saved_translations)
    total = len(groups)
    remaining = sum(1 for group in groups if group["id"] not in saved_translations)
    progress = Progress(remaining, page_to=page_to)
    print(
        f"Translating {remaining} of {total} groups on pages {page_from}-{page_to}, "
        f"pages left {page_to - page_from + 1}"
    )
    for index, group in enumerate(groups):
        source = group["source_text"]
        if group["id"] in saved_translations:
            print(
                f"  {index + 1}/{total} {group['id']} skip"
                f" | {progress.line(page=int(group['page']))}"
            )
            continue
        item_started = time.perf_counter()
        previous_original, previous_translation = previous_overlap_sections(
            context_segments,
            index,
            config.context_overlap,
            run_translations,
        )
        prompt = context_sections_translate_prompt(
            source,
            config.target_language,
            book_title=book_title,
            previous_original=previous_original,
            previous_translation=previous_translation,
            template_path=selected_prompt_file(config, use_glossary=False),
        )
        error = None
        translated = ""
        finish_reason = ""
        latency_ms = None
        prompt_tokens = None
        completion_tokens = None
        try:
            result = chat(config, prompt, model_key=model_key)
            translated = result.text
            finish_reason = result.finish_reason
            latency_ms = result.latency_ms
            prompt_tokens = result.prompt_tokens
            completion_tokens = result.completion_tokens
        except Exception as exc:
            error = str(exc)
        checks = validate_translation(source, translated, finish_reason=finish_reason)
        status = "failed" if error else status_from_checks(checks)
        conn = connect(db_path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO translations (
                    run_id, segment_id, translated_text, status, finish_reason,
                    latency_ms, prompt_tokens, completion_tokens, error, prompt_version
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    group["id"],
                    translated,
                    status,
                    finish_reason,
                    latency_ms,
                    prompt_tokens,
                    completion_tokens,
                    error,
                    PROMPT_VERSION,
                ),
            )
            conn.commit()
        finally:
            conn.close()
        run_translations[group["id"]] = translated
        progress.mark(time.perf_counter() - item_started)
        print(
            f"  {index + 1}/{total} {group['id']} {status}"
            + (f" ({latency_ms} ms)" if latency_ms is not None else "")
            + f" | {progress.line(page=int(group['page']))}"
        )
        print(f"    {source[:90]}")
        print(f"    {translated[:90]}")

    conn = connect(db_path)
    try:
        conn.execute(
            "UPDATE runs SET finished_at = ? WHERE id = ?",
            (datetime.now(timezone.utc).isoformat(), run_id),
        )
        conn.commit()
    finally:
        conn.close()
    return run_id


def run_summary(db_path: Path, run_id: int) -> dict:
    conn = connect(db_path)
    try:
        init_schema(conn)
        run = dict(conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone())
        statuses = {
            row["status"]: row["n"]
            for row in conn.execute(
                """
                SELECT status, COUNT(*) AS n
                FROM translations
                WHERE run_id = ?
                GROUP BY status
                """,
                (run_id,),
            )
        }
        fails = [
            dict(row)
            for row in conn.execute(
                """
                SELECT segment_id, check_name, detail
                FROM qa_results
                WHERE run_id = ? AND result = 'fail'
                ORDER BY segment_id, check_name
                LIMIT 20
                """,
                (run_id,),
            )
        ]
        return {"run": run, "statuses": statuses, "fails": fails}
    finally:
        conn.close()
