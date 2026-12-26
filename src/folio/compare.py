"""Build an HTML page that shows original text next to two translation runs."""

from __future__ import annotations

import html
import json
from dataclasses import replace
from difflib import SequenceMatcher
from pathlib import Path

from folio.config import load_config
from folio.glossary import load_glossary_terms, load_source_segments
from folio.prompts import (
    context_sections_translate_prompt,
    context_summary_translate_prompt,
    delimiter_translate_prompt,
)
from folio.store import connect, init_schema
from folio.translate import (
    applicable_terms,
    build_prompt,
    delimiter_window_source,
    next_overlap_text,
    previous_background,
    previous_overlap_sections,
)


def list_runs(db_path: Path) -> list[dict]:
    conn = connect(db_path)
    try:
        init_schema(conn)
        return [
            dict(row)
            for row in conn.execute(
                """
                SELECT id, name, model_id, use_glossary, page_from, page_to,
                       settings_json, started_at, finished_at
                FROM runs
                ORDER BY id
                """
            )
        ]
    finally:
        conn.close()


def _words(text: str) -> list[str]:
    return text.split()


def highlight_against(base: str, other: str) -> str:
    """Mark words in `other` that differ from `base`."""
    left = _words(base)
    right = _words(other)
    matcher = SequenceMatcher(a=left, b=right)
    parts: list[str] = []
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        chunk = html.escape(" ".join(right[j1:j2]))
        if not chunk:
            continue
        if tag == "equal":
            parts.append(chunk)
        else:
            parts.append(f'<mark>{chunk}</mark>')
    return " ".join(parts) if parts else html.escape(other)


def highlight_across(texts: list[str]) -> list[str]:
    """Highlight each translation against the first variant."""
    if not texts:
        return []
    if all(text == texts[0] for text in texts):
        return [html.escape(text) for text in texts]
    first = texts[0]
    other = next((text for text in texts[1:] if text != first), first)
    highlighted = [
        highlight_against(other, first) if other != first else html.escape(first)
    ]
    for text in texts[1:]:
        highlighted.append(
            highlight_against(first, text) if text != first else html.escape(text)
        )
    return highlighted


def load_page_rows(db_path: Path, page: int, run_a: int, run_b: int | None) -> list[dict]:
    conn = connect(db_path)
    try:
        init_schema(conn)
        segments = [
            dict(row)
            for row in conn.execute(
                """
                SELECT id, seq, kind, source_text
                FROM segments
                WHERE page = ?
                ORDER BY seq
                """,
                (page,),
            )
        ]
        trans_a = {
            row["segment_id"]: dict(row)
            for row in conn.execute(
                """
                SELECT segment_id, translated_text, status, latency_ms,
                       prompt_tokens, completion_tokens
                FROM translations WHERE run_id = ?
                """,
                (run_a,),
            )
        }
        trans_b = {}
        if run_b is not None:
            trans_b = {
                row["segment_id"]: dict(row)
                for row in conn.execute(
                    """
                    SELECT segment_id, translated_text, status, latency_ms,
                           prompt_tokens, completion_tokens
                    FROM translations WHERE run_id = ?
                    """,
                    (run_b,),
                )
            }
    finally:
        conn.close()

    rows = []
    for segment in segments:
        a = trans_a.get(segment["id"], {})
        b = trans_b.get(segment["id"], {}) if run_b is not None else {}
        rows.append(
            {
                "id": segment["id"],
                "kind": segment["kind"],
                "source": segment["source_text"],
                "a": a.get("translated_text") or "",
                "a_status": a.get("status") or "",
                "a_latency_ms": a.get("latency_ms"),
                "a_prompt_tokens": a.get("prompt_tokens"),
                "a_completion_tokens": a.get("completion_tokens"),
                "b": b.get("translated_text") or "",
                "b_status": b.get("status") or "",
                "b_latency_ms": b.get("latency_ms"),
                "b_prompt_tokens": b.get("prompt_tokens"),
                "b_completion_tokens": b.get("completion_tokens"),
            }
        )
    return rows


def prompt_info_for(run: dict) -> tuple[str, str]:
    import json

    settings = {}
    raw = run.get("settings_json") or "{}"
    try:
        settings = json.loads(raw)
    except json.JSONDecodeError:
        settings = {}

    prompt_file = settings.get("prompt_file")
    prompt_template = settings.get("prompt_template")
    if prompt_file and prompt_template:
        return str(prompt_file), str(prompt_template)

    from folio.prompts import prompt_file_for, read_template

    path = prompt_file_for(use_glossary=bool(run.get("use_glossary")))
    return str(path), read_template(path)


def settings_block(run: dict) -> str:
    settings = run.get("settings_json") or "{}"
    prompt_file, prompt_template = prompt_info_for(run)
    return (
        f"<p><b>Run:</b> {html.escape(str(run.get('name', '')))} "
        f"| model: {html.escape(str(run.get('model_id', '')))} "
        f"| glossary: {'yes' if run.get('use_glossary') else 'no'}</p>"
        f"<pre>{html.escape(settings)}</pre>"
        f"<p><b>Prompt file:</b> <code>{html.escape(prompt_file)}</code></p>"
        f"<pre>{html.escape(prompt_template)}</pre>"
    )


def prompt_dropdown(
    prompt: str,
    latency_ms: int | None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> str:
    if not prompt and latency_ms is None:
        return ""
    parts = [f"{latency_ms} ms" if latency_ms is not None else "time unknown"]
    if prompt_tokens is not None:
        parts.append(f"in {prompt_tokens}")
    if completion_tokens is not None:
        parts.append(f"out {completion_tokens}")
    if completion_tokens and latency_ms:
        parts.append(f"{completion_tokens / (latency_ms / 1000):.1f} tok/s")
    return (
        "<details class='prompt'>"
        f"<summary>{html.escape(' · '.join(parts))}</summary>"
        f"<pre>{html.escape(prompt)}</pre>"
        "</details>"
    )


def reconstruct_run_prompts(db_path: Path, run: dict) -> dict[str, str]:
    settings = {}
    try:
        settings = json.loads(run.get("settings_json") or "{}")
    except json.JSONDecodeError:
        settings = {}

    config = replace(
        load_config(),
        model_id=str(run.get("model_id") or load_config().model_id),
        context_overlap=int(settings.get("context_overlap") or 0),
        overlap_with_translation=bool(settings.get("overlap_with_translation", False)),
        sectioned_overlap_prompt=bool(settings.get("sectioned_overlap_prompt", False)),
    )
    page_from = int(run["page_from"])
    page_to = int(run["page_to"])
    lookbehind_from = max(1, page_from - 1) if config.context_overlap > 0 else page_from
    future_overlap = int(settings.get("future_overlap") or 0)
    delimiter_window = int(settings.get("delimiter_window") or 0)
    lookahead_to = page_to + 2 if future_overlap > 0 or delimiter_window > 1 else page_to
    use_glossary = bool(run.get("use_glossary"))
    book_title = str(settings.get("book_title") or "")

    conn = connect(db_path)
    try:
        init_schema(conn)
        context_segments = load_source_segments(conn, lookbehind_from, lookahead_to)
        translations = {
            row["segment_id"]: row["translated_text"] or ""
            for row in conn.execute(
                "SELECT segment_id, translated_text FROM translations WHERE run_id = ?",
                (run["id"],),
            )
        }
        glossary = []
        glossary_run_id = conn.execute(
            "SELECT glossary_run_id FROM runs WHERE id = ?",
            (run["id"],),
        ).fetchone()
        if use_glossary and glossary_run_id and glossary_run_id["glossary_run_id"]:
            glossary = load_glossary_terms(conn, int(glossary_run_id["glossary_run_id"]))
    finally:
        conn.close()

    context_index = {segment["id"]: index for index, segment in enumerate(context_segments)}
    prompts: dict[str, str] = {}
    seen_translations: dict[str, str] = {}
    for segment in context_segments:
        if not (page_from <= int(segment["page"]) <= page_to):
            continue
        source = segment["source_text"]
        pairs = applicable_terms(source, glossary) if use_glossary else []
        saved_template = str(settings.get("prompt_template") or "")
        saved_summary = str(settings.get("context_summary") or "")
        if delimiter_window > 1 and not use_glossary and "1.8b" not in config.model_id.lower():
            _parts, window_source = delimiter_window_source(
                context_segments,
                context_index[segment["id"]],
                delimiter_window,
            )
            if saved_template:
                prompt = saved_template.format(
                    book_title=book_title or "Unknown book",
                    target_language=config.target_language,
                    source_text=window_source,
                )
            else:
                prompt = delimiter_translate_prompt(
                    window_source,
                    config.target_language,
                    book_title=book_title,
                )
        elif not use_glossary and "1.8b" not in config.model_id.lower():
            previous_original, previous_translation = previous_overlap_sections(
                context_segments,
                context_index[segment["id"]],
                config.context_overlap,
                seen_translations,
            )
            next_original = next_overlap_text(
                context_segments,
                context_index[segment["id"]],
                future_overlap,
                include_current=bool(settings.get("future_includes_current")),
            )
            if saved_summary:
                if saved_template and "{previous_original}" in saved_template:
                    prompt = saved_template.format(
                        book_title=book_title or "Unknown book",
                        context_summary=saved_summary,
                        previous_original=previous_original or "(none)",
                        previous_translation=previous_translation or "(none)",
                        next_original=next_original or "(none)",
                        target_language=config.target_language,
                        source_text=source,
                    )
                else:
                    prompt = context_summary_translate_prompt(
                        source,
                        config.target_language,
                        book_title=book_title,
                        previous_original=previous_original,
                        previous_translation=previous_translation,
                        context_summary=saved_summary,
                    )
            elif saved_template and "{previous_original}" in saved_template:
                prompt = saved_template.format(
                    book_title=book_title or "Unknown book",
                    previous_original=previous_original or "(none)",
                    previous_translation=previous_translation or "(none)",
                    next_original=next_original or "(none)",
                    target_language=config.target_language,
                    source_text=source,
                )
            else:
                prompt = context_sections_translate_prompt(
                    source,
                    config.target_language,
                    book_title=book_title,
                    previous_original=previous_original,
                    previous_translation=previous_translation,
                    next_original=next_original,
                )
        else:
            background = previous_background(
                context_segments,
                context_index[segment["id"]],
                config.context_overlap,
                translations=seen_translations if config.overlap_with_translation else None,
            )
            prompt = build_prompt(
                source,
                config,
                glossary_pairs=pairs,
                background=background,
                book_title=book_title,
                use_glossary=use_glossary,
            )
        prompts[segment["id"]] = prompt
        if segment["id"] in translations:
            seen_translations[segment["id"]] = translations[segment["id"]]
    return prompts


def attach_run_prompts(db_path: Path, run: dict, rows: list[dict], prefix: str) -> None:
    prompts = reconstruct_run_prompts(db_path, run)
    for row in rows:
        row[f"{prefix}_prompt"] = prompts.get(row["id"], "")


def page_text(rows: list[dict], field: str) -> str:
    parts = []
    for row in rows:
        text = row.get(field) or ""
        if row["kind"] in {"header", "footer", "empty_page"} and field != "source":
            continue
        if text:
            parts.append(html.escape(text))
    return "<br><br>".join(parts) if parts else "—"


def render_compare_html(
    *,
    page: int,
    run_a: dict,
    run_b: dict | None,
    rows: list[dict],
) -> str:
    variant_b = ""
    if run_b:
        variant_b = (
            "<h2>Translation variant 2</h2>"
            f"{settings_block(run_b)}"
            f"<div class='block'>{page_text(rows, 'b')}</div>"
        )

    body_rows = []
    for row in rows:
        source = html.escape(row["source"])
        a_html = highlight_against(row["b"], row["a"]) if run_b and row["b"] else html.escape(row["a"])
        b_html = highlight_against(row["a"], row["b"]) if run_b and row["a"] else html.escape(row["b"])
        body_rows.append(
            "<tr>"
            f"<td><code>{html.escape(row['id'])}</code><br>{html.escape(row['kind'])}</td>"
            f"<td>{source}</td>"
            f"<td>{a_html}<div class='status'>{html.escape(row['a_status'])}</div>"
            f"{prompt_dropdown(row.get('a_prompt', ''), row.get('a_latency_ms'), row.get('a_prompt_tokens'), row.get('a_completion_tokens'))}</td>"
            f"<td>{b_html}<div class='status'>{html.escape(row['b_status'])}</div>"
            f"{prompt_dropdown(row.get('b_prompt', ''), row.get('b_latency_ms'), row.get('b_prompt_tokens'), row.get('b_completion_tokens'))}</td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Compare page {page}</title>
  <style>
    body {{ font-family: Segoe UI, sans-serif; margin: 24px; max-width: 1100px; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #ccc; vertical-align: top; padding: 8px; }}
    th {{ background: #f3f3f3; }}
    mark {{ background: #ffe08a; }}
    .status {{ color: #666; font-size: 12px; margin-top: 6px; }}
    .block {{ white-space: normal; line-height: 1.45; margin: 12px 0 28px; }}
    pre {{ background: #f6f6f6; padding: 10px; overflow: auto; white-space: pre-wrap; }}
    details.prompt {{ margin-top: 8px; }}
    details.prompt summary {{ cursor: pointer; color: #333; }}
  </style>
</head>
<body>
  <h1>Page {page}</h1>
  <h2>Original</h2>
  <div class="block">{page_text(rows, "source")}</div>

  <h2>Translation variant 1</h2>
  {settings_block(run_a)}
  <div class="block">{page_text(rows, "a")}</div>

  {variant_b}

  <h2>Line-by-line comparison</h2>
  <p>Yellow marks words that differ between the two translations.</p>
  <table>
    <thead>
      <tr>
        <th>ID</th>
        <th>Original</th>
        <th>{html.escape(run_a['name'])}<br>{html.escape(str(run_a.get('model_id', '')))}</th>
        <th>{html.escape(run_b['name']) if run_b else "—"}<br>{html.escape(str(run_b.get('model_id', ''))) if run_b else ""}</th>
      </tr>
    </thead>
    <tbody>
      {''.join(body_rows)}
    </tbody>
  </table>
</body>
</html>
"""


def write_compare_page(
    db_path: Path,
    output_path: Path,
    *,
    page: int,
    run_a_id: int,
    run_b_id: int | None,
) -> Path:
    runs = {run["id"]: run for run in list_runs(db_path)}
    if run_a_id not in runs:
        raise RuntimeError(f"Run {run_a_id} not found")
    run_b = runs.get(run_b_id) if run_b_id is not None else None
    rows = load_page_rows(db_path, page, run_a_id, run_b_id)
    attach_run_prompts(db_path, runs[run_a_id], rows, "a")
    if run_b is not None:
        attach_run_prompts(db_path, run_b, rows, "b")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        render_compare_html(page=page, run_a=runs[run_a_id], run_b=run_b, rows=rows),
        encoding="utf-8",
    )
    return output_path


def load_page_rows_multi(db_path: Path, page: int, run_ids: list[int]) -> list[dict]:
    conn = connect(db_path)
    try:
        init_schema(conn)
        segments = [
            dict(row)
            for row in conn.execute(
                """
                SELECT id, seq, kind, source_text
                FROM segments
                WHERE page = ?
                ORDER BY seq
                """,
                (page,),
            )
        ]
        translations = []
        for run_id in run_ids:
            translations.append(
                {
                    row["segment_id"]: dict(row)
                    for row in conn.execute(
                        """
                        SELECT segment_id, translated_text, status, latency_ms,
                               prompt_tokens, completion_tokens
                        FROM translations WHERE run_id = ?
                        """,
                        (run_id,),
                    )
                }
            )
    finally:
        conn.close()

    rows = []
    for segment in segments:
        row = {
            "id": segment["id"],
            "kind": segment["kind"],
            "source": segment["source_text"],
        }
        for index, trans in enumerate(translations):
            item = trans.get(segment["id"], {})
            row[f"t{index}"] = item.get("translated_text") or ""
            row[f"t{index}_status"] = item.get("status") or ""
            row[f"t{index}_latency_ms"] = item.get("latency_ms")
            row[f"t{index}_prompt_tokens"] = item.get("prompt_tokens")
            row[f"t{index}_completion_tokens"] = item.get("completion_tokens")
        rows.append(row)
    return rows


def render_multi_compare_html(
    *,
    page: int,
    runs: list[dict],
    rows: list[dict],
    title: str,
    note: str,
) -> str:
    headers = "".join(
        f"<th>{html.escape(run['name'])}<br>{html.escape(str(run.get('model_id', '')))}"
        f"<br>run {run['id']}</th>"
        for run in runs
    )
    body_rows = []
    for row in rows:
        texts = [row.get(f"t{index}", "") for index in range(len(runs))]
        highlighted = highlight_across(texts)
        cells = []
        for index, cell in enumerate(highlighted):
            status = html.escape(row.get(f"t{index}_status", ""))
            cells.append(
                f"<td>{cell}<div class='status'>{status}</div>"
                f"{prompt_dropdown(row.get(f't{index}_prompt', ''), row.get(f't{index}_latency_ms'), row.get(f't{index}_prompt_tokens'), row.get(f't{index}_completion_tokens'))}</td>"
            )
        body_rows.append(
            "<tr>"
            f"<td><code>{html.escape(row['id'])}</code><br>{html.escape(row['kind'])}</td>"
            f"<td>{html.escape(row['source'])}</td>"
            f"{''.join(cells)}"
            "</tr>"
        )

    settings = "".join(
        f"<h2>{html.escape(run['name'])}</h2>{settings_block(run)}"
        for run in runs
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{html.escape(title)}</title>
  <style>
    body {{ font-family: Segoe UI, sans-serif; margin: 24px; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #ccc; vertical-align: top; padding: 8px; }}
    th {{ background: #f3f3f3; }}
    mark {{ background: #ffe08a; }}
    .status {{ color: #666; font-size: 12px; margin-top: 6px; }}
    .block {{ white-space: normal; line-height: 1.45; margin: 12px 0 28px; }}
    pre {{ background: #f6f6f6; padding: 10px; overflow: auto; white-space: pre-wrap; }}
    details.prompt {{ margin-top: 8px; }}
    details.prompt summary {{ cursor: pointer; color: #333; }}
  </style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <p>{html.escape(note)}</p>
  <p>Yellow marks words that differ from the first translation variant.</p>
  {settings}
  <h2>Line-by-line comparison</h2>
  <table>
    <thead>
      <tr>
        <th>ID</th>
        <th>Original</th>
        {headers}
      </tr>
    </thead>
    <tbody>
      {''.join(body_rows)}
    </tbody>
  </table>
</body>
</html>
"""


def write_multi_compare_page(
    db_path: Path,
    output_path: Path,
    *,
    page: int,
    run_ids: list[int],
    title: str,
    note: str,
) -> Path:
    all_runs = {run["id"]: run for run in list_runs(db_path)}
    missing = [run_id for run_id in run_ids if run_id not in all_runs]
    if missing:
        raise RuntimeError(f"Runs not found: {missing}")
    runs = [all_runs[run_id] for run_id in run_ids]
    rows = load_page_rows_multi(db_path, page, run_ids)
    for index, run in enumerate(runs):
        attach_run_prompts(db_path, run, rows, f"t{index}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        render_multi_compare_html(
            page=page,
            runs=runs,
            rows=rows,
            title=title,
            note=note,
        ),
        encoding="utf-8",
    )
    return output_path
