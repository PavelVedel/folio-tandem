"""Small benchmark: how large a token window Qwen can summarize on an 8 GB GPU."""

from __future__ import annotations

import html
import json
import os
import subprocess
import sys
import time
import webbrowser
from dataclasses import replace
from pathlib import Path

from folio.compare import highlight_across
from folio.config import load_config
from folio.glossary import load_book_title, load_source_segments
from folio.llm import chat, ensure_named_model, unload_loaded_llms
from folio.progress import Progress
from folio.store import connect, init_schema


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
WINDOWS = (512, 1024, 2048, 3072, 4096)
CENTER_SEGMENT = "p0024_s006"
MAX_OUTPUT_TOKENS = 384
CONTEXT_LENGTH = 8192
JSON_FIELDS = (
    "genre",
    "domain",
    "audience",
    "tone",
    "style",
    "summary",
    "key_concepts",
    "translation_guidelines",
)

PROMPT = """You describe a local window of a book so a translator can keep genre, tone, and terms stable.

Book title: {book_title}
Center segment: {center_id}

The window contains about 50% tokens before the center and 50% after it:
{window_text}

Return ONLY JSON with this shape:
{{
  "genre": "short genre",
  "domain": "short domain",
  "audience": "short audience",
  "tone": "short tone",
  "style": "short style",
  "summary": "2-4 sentences about this window",
  "key_concepts": ["concept", "concept"],
  "translation_guidelines": ["guideline", "guideline"]
}}

Keep the whole JSON around 250-300 tokens. Do not copy long passages from the window.
"""


def gpu_mem() -> dict[str, int]:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    used, total, free = [int(part.strip()) for part in raw.split(",")]
    return {"used_mib": used, "total_mib": total, "free_mib": free}


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.35))


def window_around(segments: list[dict], center_id: str, target_tokens: int) -> dict:
    index = next(i for i, segment in enumerate(segments) if segment["id"] == center_id)
    half = max(1, target_tokens // 2)
    left: list[dict] = []
    right: list[dict] = []
    left_tokens = 0
    right_tokens = 0

    cursor = index - 1
    while cursor >= 0 and left_tokens < half:
        left.append(segments[cursor])
        left_tokens += estimate_tokens(segments[cursor]["source_text"])
        cursor -= 1
    left.reverse()

    cursor = index + 1
    while cursor < len(segments) and right_tokens < half:
        right.append(segments[cursor])
        right_tokens += estimate_tokens(segments[cursor]["source_text"])
        cursor += 1

    chosen = left + [segments[index]] + right
    text = "\n\n".join(
        f"{segment['id']} [{segment['kind']}]\n{segment['source_text']}"
        for segment in chosen
    )
    return {
        "segment_ids": [segment["id"] for segment in chosen],
        "segment_count": len(chosen),
        "left_tokens_est": left_tokens,
        "right_tokens_est": right_tokens,
        "center_tokens_est": estimate_tokens(segments[index]["source_text"]),
        "window_tokens_est": estimate_tokens(text),
        "text": text,
        "pages": sorted({int(segment["page"]) for segment in chosen}),
    }


def parse_json_object(text: str) -> dict | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json", "", 1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def field_text(parsed: dict | None, field: str) -> str:
    if not parsed:
        return ""
    value = parsed.get(field)
    if isinstance(value, list):
        return "; ".join(str(item) for item in value)
    if value is None:
        return ""
    return str(value)


def prompt_dropdown(prompt: str, raw: str, latency_ms: int | None, prompt_tokens: int | None, completion_tokens: int | None) -> str:
    parts = [f"{latency_ms} ms" if latency_ms is not None else "time unknown"]
    if prompt_tokens is not None:
        parts.append(f"in {prompt_tokens}")
    if completion_tokens is not None:
        parts.append(f"out {completion_tokens}")
    if completion_tokens and latency_ms:
        parts.append(f"{completion_tokens / (latency_ms / 1000):.1f} tok/s")
    body = prompt
    if raw:
        body = f"{prompt}\n\n--- output ---\n{raw}"
    return (
        "<details class='prompt'>"
        f"<summary>{html.escape(' · '.join(parts))}</summary>"
        f"<pre>{html.escape(body)}</pre>"
        "</details>"
    )


def open_report(path: Path) -> None:
    resolved = path.resolve()
    if sys.platform == "win32":
        os.startfile(resolved)  # type: ignore[attr-defined]
        return
    webbrowser.open(resolved.as_uri())


def write_context_html(payload: dict, output_path: Path) -> Path:
    results = payload.get("results") or []
    param_rows = []
    for row in results:
        pages = row.get("pages") or []
        page_label = f"{pages[0]}-{pages[-1]}" if pages else "—"
        vram = (row.get("vram_after") or {}).get("used_mib", "—")
        param_rows.append(
            "<tr>"
            f"<td>{html.escape(str(row.get('window_target', '')))}"
            f"{prompt_dropdown(row.get('prompt') or '', row.get('raw') or '', row.get('latency_ms'), row.get('prompt_tokens'), row.get('completion_tokens'))}</td>"
            f"<td>{html.escape(str(row.get('segment_count', '')))}</td>"
            f"<td>{html.escape(page_label)}</td>"
            f"<td>{html.escape(str(row.get('window_tokens_est', '')))}</td>"
            f"<td>{html.escape(str(row.get('prompt_tokens', '—')))}</td>"
            f"<td>{html.escape(str(row.get('completion_tokens', '—')))}</td>"
            f"<td>{html.escape(str(row.get('latency_ms', '—')))}</td>"
            f"<td>{html.escape(str(row.get('tok_per_sec', '—')))}</td>"
            f"<td>{'yes' if row.get('json_ok') else 'no'}</td>"
            f"<td>{html.escape(str(vram))}</td>"
            "</tr>"
        )

    headers = "".join(
        f"<th>window {html.escape(str(row.get('window_target', '')))}</th>"
        for row in results
    )
    field_rows = []
    for field in JSON_FIELDS:
        texts = [field_text(row.get("parsed"), field) or (row.get("error") or "—") for row in results]
        highlighted = highlight_across(texts)
        cells = [f"<td>{cell}</td>" for cell in highlighted]
        field_rows.append(
            "<tr>"
            f"<td><code>{html.escape(field)}</code></td>"
            f"{''.join(cells)}"
            "</tr>"
        )

    vram_load = payload.get("vram_after_load") or {}
    html_text = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Context window compare</title>
  <style>
    body {{ font-family: Segoe UI, sans-serif; margin: 24px; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 28px; }}
    th, td {{ border: 1px solid #ccc; vertical-align: top; padding: 8px; }}
    th {{ background: #f3f3f3; }}
    mark {{ background: #ffe08a; }}
    pre {{ background: #f6f6f6; padding: 10px; overflow: auto; white-space: pre-wrap; }}
    details.prompt {{ margin-top: 8px; }}
    details.prompt summary {{ cursor: pointer; color: #333; }}
  </style>
</head>
<body>
  <h1>Context window comparison</h1>
  <p>Model: {html.escape(str(payload.get('model', '')))}
     | center: {html.escape(str(payload.get('center_segment', '')))}
     | context: {html.escape(str(payload.get('context_length', '')))}
     | VRAM after load: {html.escape(str(vram_load.get('used_mib', '—')))} MiB</p>
  <p>Yellow marks words that differ from the first window.</p>
  <h2>Parameters</h2>
  <table>
    <thead>
      <tr>
        <th>Window</th>
        <th>Segments</th>
        <th>Pages</th>
        <th>Window token estimate</th>
        <th>In</th>
        <th>Out</th>
        <th>ms</th>
        <th>tok/s</th>
        <th>JSON</th>
        <th>VRAM MiB</th>
      </tr>
    </thead>
    <tbody>
      {''.join(param_rows)}
    </tbody>
  </table>
  <h2>Model output</h2>
  <table>
    <thead>
      <tr>
        <th>Field</th>
        {headers}
      </tr>
    </thead>
    <tbody>
      {''.join(field_rows)}
    </tbody>
  </table>
</body>
</html>
"""
    output_path.write_text(html_text, encoding="utf-8")
    return output_path


def run_benchmark() -> Path:
    config = replace(
        load_config(),
        context_length=CONTEXT_LENGTH,
        eval_batch_size=512,
    )
    db_path = next(DATA_DIR.glob("*.sqlite"))
    conn = connect(db_path)
    try:
        init_schema(conn)
        book_title = load_book_title(conn)
        segments = load_source_segments(conn, 1, 40)
    finally:
        conn.close()

    print("Unloading current LLMs and loading Qwen …")
    unload_loaded_llms(config)
    print("VRAM after unload:", gpu_mem())
    model_key = ensure_named_model(
        config,
        config.glossary_review_model,
        context_length=config.combiner_context_length,
    )
    after_load = gpu_mem()
    print(f"Qwen: {model_key}")
    print("VRAM after load:", after_load)

    results = []
    progress = Progress(len(WINDOWS))
    print(f"Context windows to run: {len(WINDOWS)}")
    for window in WINDOWS:
        item_started = time.perf_counter()
        packed = window_around(segments, CENTER_SEGMENT, window)
        prompt = PROMPT.format(
            book_title=book_title,
            center_id=CENTER_SEGMENT,
            window_text=packed["text"],
        )
        print(
            f"\n=== window {window} | segments {packed['segment_count']} | "
            f"pages {packed['pages'][0]}-{packed['pages'][-1]} | "
            f"est {packed['window_tokens_est']} tok ==="
        )
        before = gpu_mem()
        error = None
        parsed = None
        result = None
        try:
            result = chat(
                config,
                prompt,
                model_key=model_key,
                temperature=0.2,
                max_tokens=MAX_OUTPUT_TOKENS,
                system_prompt="Return only valid JSON. Do not add commentary.",
            )
            parsed = parse_json_object(result.text)
        except Exception as exc:
            error = str(exc)
        after = gpu_mem()
        row = {
            "window_target": window,
            "segment_count": packed["segment_count"],
            "pages": packed["pages"],
            "segment_ids": packed["segment_ids"],
            "window_tokens_est": packed["window_tokens_est"],
            "left_tokens_est": packed["left_tokens_est"],
            "right_tokens_est": packed["right_tokens_est"],
            "prompt_tokens": None if result is None else result.prompt_tokens,
            "completion_tokens": None if result is None else result.completion_tokens,
            "latency_ms": None if result is None else result.latency_ms,
            "tok_per_sec": None,
            "json_ok": parsed is not None,
            "output_in_250_300": False,
            "summary": None if parsed is None else parsed.get("summary"),
            "parsed": parsed,
            "raw": None if result is None else result.text,
            "prompt": prompt,
            "error": error,
            "vram_before": before,
            "vram_after": after,
        }
        if result and result.completion_tokens and result.latency_ms:
            row["tok_per_sec"] = round(
                result.completion_tokens / (result.latency_ms / 1000),
                1,
            )
        if result and result.completion_tokens:
            row["output_in_250_300"] = 250 <= result.completion_tokens <= 300
        results.append(row)
        print(
            f"in {row['prompt_tokens']} | out {row['completion_tokens']} | "
            f"{row['latency_ms']} ms | {row['tok_per_sec']} tok/s | "
            f"json {row['json_ok']} | VRAM {after['used_mib']} MiB"
        )
        if parsed:
            print(parsed.get("summary"))
        elif error:
            print("ERROR", error)
        else:
            print((result.text if result else "")[:400])
        progress.mark(time.perf_counter() - item_started)
        print(progress.line())

    output = DATA_DIR / "context_bench_qwen_p0024.json"
    payload = {
        "model": model_key,
        "center_segment": CENTER_SEGMENT,
        "context_length": config.context_length,
        "vram_after_load": after_load,
        "results": results,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path = write_context_html(payload, DATA_DIR / "compare_context_windows.html")
    print(f"\nSaved {output}")
    print(f"Report: {html_path}")
    open_report(html_path)
    return html_path


if __name__ == "__main__":
    run_benchmark()
