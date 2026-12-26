"""Automatic glossary: find repeated terms, keep rich context, then translate."""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from folio.config import AppConfig
from folio.llm import chat, ensure_named_model
from folio.progress import Progress
from folio.prompts import qwen_glossary_prompt
from folio.store import connect, init_schema


WORD = re.compile(r"[A-Za-z][A-Za-z0-9+&/-]*")
ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")
CAP_PHRASE = re.compile(r"\b(?:[A-Z][A-Za-z0-9+&/-]+(?:\s+|&\s+)){1,4}[A-Z][A-Za-z0-9+&/-]+\b")
BODY_KINDS = {"paragraph", "heading"}
WEAK_KINDS = {"header", "footer"}
EVIDENCE_EXAMPLES = 6

STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "your", "you", "are",
    "was", "were", "have", "has", "had", "not", "but", "they", "their", "them",
    "its", "into", "about", "than", "then", "when", "what", "which", "who",
    "will", "can", "all", "any", "our", "out", "how", "why", "also", "more",
    "most", "such", "only", "over", "after", "before", "between", "through",
    "because", "while", "where", "there", "here", "been", "being", "other",
    "some", "these", "those", "each", "both", "many", "much", "very", "just",
    "like", "make", "made", "using", "used", "use", "one", "two", "new",
    "first", "second", "into", "onto", "per", "via", "able", "across",
}


def keep_original(term: str) -> bool:
    compact = term.replace(" ", "")
    if ACRONYM.fullmatch(term):
        return True
    if any(char.isdigit() for char in term):
        return True
    if compact.isupper() and len(compact) >= 2:
        return True
    return False


def load_source_segments(conn, page_from: int, page_to: int) -> list[dict]:
    rows = conn.execute(
        """
        SELECT id, page, seq, kind, source_text
        FROM segments
        WHERE page BETWEEN ? AND ?
          AND kind IN ('paragraph', 'heading')
          AND LENGTH(source_text) > 0
        ORDER BY page, seq
        """,
        (page_from, page_to),
    ).fetchall()
    return [dict(row) for row in rows]


def load_context_segments(conn, page_from: int, page_to: int) -> list[dict]:
    rows = conn.execute(
        """
        SELECT id, page, seq, kind, source_text
        FROM segments
        WHERE page BETWEEN ? AND ?
          AND kind != 'empty_page'
          AND LENGTH(source_text) > 0
        ORDER BY page, seq
        """,
        (page_from, page_to),
    ).fetchall()
    return [dict(row) for row in rows]


def load_book_title(conn) -> str:
    row = conn.execute("SELECT title FROM books ORDER BY id DESC LIMIT 1").fetchone()
    return str(row["title"]) if row else "Unknown book"


def segment_kind(segment: dict) -> str:
    return str(segment.get("kind") or "paragraph")


def neighbor_text(segments: list[dict], index: int, neighbor_segments: int) -> tuple[str, str]:
    before_parts: list[str] = []
    after_parts: list[str] = []
    if neighbor_segments <= 0:
        return "", ""

    cursor = index - 1
    while cursor >= 0 and len(before_parts) < neighbor_segments:
        if segment_kind(segments[cursor]) in BODY_KINDS:
            before_parts.append(segments[cursor]["source_text"])
        cursor -= 1
    before_parts.reverse()

    cursor = index + 1
    while cursor < len(segments) and len(after_parts) < neighbor_segments:
        if segment_kind(segments[cursor]) in BODY_KINDS:
            after_parts.append(segments[cursor]["source_text"])
        cursor += 1
    return " ".join(before_parts), " ".join(after_parts)


def make_evidence(
    segments: list[dict],
    index: int,
    neighbor_segments: int,
    book_title: str,
) -> dict:
    segment = segments[index]
    before, after = neighbor_text(segments, index, neighbor_segments)
    kind = segment_kind(segment)
    return {
        "segment_id": segment["id"],
        "page": segment["page"],
        "seq": segment.get("seq"),
        "kind": kind,
        "where": f"page {segment['page']}, {kind}, {segment['id']}",
        "snippet": segment["source_text"][:240],
        "before": before[:240],
        "after": after[:240],
        "book_title": book_title,
        "weak_context": kind in WEAK_KINDS,
    }


def format_contexts(evidence: list[dict]) -> str:
    blocks = []
    for index, item in enumerate(evidence, start=1):
        lines = [
            f"{index}. {item.get('where', item.get('segment_id'))}",
            f"Book: {item.get('book_title', '')}",
            f"Text type: {item.get('kind', 'paragraph')}",
        ]
        if item.get("before"):
            lines.append(f"Before: {item['before']}")
        lines.append(f"Text: {item.get('snippet', '')}")
        if item.get("after"):
            lines.append(f"After: {item['after']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def extract_candidates(
    segments: list[dict],
    min_frequency: int,
    max_terms: int,
    *,
    neighbor_segments: int = 1,
    book_title: str = "",
) -> list[dict]:
    body_counts: Counter[str] = Counter()
    weak_counts: Counter[str] = Counter()
    body_hits: dict[str, list[int]] = defaultdict(list)
    weak_hits: dict[str, list[int]] = defaultdict(list)
    cap_counts: Counter[str] = Counter()
    raw_counts: Counter[str] = Counter()

    def add(term: str, index: int) -> None:
        key = " ".join(term.split())
        if len(key) < 2:
            return
        kind = segment_kind(segments[index])
        if kind in BODY_KINDS:
            body_counts[key] += 1
            if index not in body_hits[key]:
                body_hits[key].append(index)
        else:
            weak_counts[key] += 1
            if index not in weak_hits[key]:
                weak_hits[key].append(index)

    for index, segment in enumerate(segments):
        text = segment["source_text"]
        for match in ACRONYM.findall(text):
            add(match, index)
        for match in CAP_PHRASE.findall(text):
            add(match, index)

        raw_words = WORD.findall(text)
        words = [word.lower() for word in raw_words]
        content_mask = [
            word not in STOPWORDS and len(word) > 3
            for word in words
        ]
        for raw, word, is_content in zip(raw_words, words, content_mask):
            if is_content:
                raw_counts[word] += 1
                if raw[:1].isupper():
                    cap_counts[word] += 1
                add(word, index)
        # Bigrams only from words that are adjacent in the source.
        # "need to build" must not become "need build".
        for index_word in range(len(words) - 1):
            if content_mask[index_word] and content_mask[index_word + 1]:
                add(f"{words[index_word]} {words[index_word + 1]}", index)

    ranked = []
    for term, freq in body_counts.items():
        if freq >= min_frequency:
            ranked.append(term)
    # Header-only repeats such as "Rewired" are kept only if body text also uses them
    # or if we can attach neighboring paragraphs. Pure running heads stay out.
    for term, freq in weak_counts.items():
        if term in body_counts:
            continue
        if freq >= min_frequency and body_hits[term]:
            ranked.append(term)

    ranked.sort(
        key=lambda term: (
            (" " not in term and not term.isupper()),
            -body_counts[term],
            term.lower(),
        )
    )
    selected = ranked if max_terms <= 0 else ranked[:max_terms]

    result = []
    for term in selected:
        indexes = body_hits[term][:EVIDENCE_EXAMPLES]
        if len(indexes) < EVIDENCE_EXAMPLES:
            for index in weak_hits[term]:
                if index not in indexes:
                    indexes.append(index)
                if len(indexes) >= EVIDENCE_EXAMPLES:
                    break
        evidence = [
            make_evidence(segments, index, neighbor_segments, book_title)
            for index in indexes[:EVIDENCE_EXAMPLES]
        ]
        total_raw = raw_counts[term]
        capitalized_ratio = (cap_counts[term] / total_raw) if total_raw else 0.0
        result.append(
            {
                "term_en": term,
                "frequency": body_counts[term] or weak_counts[term],
                "keep_original": keep_original(term),
                "looks_like_name": capitalized_ratio >= 0.7 and cap_counts[term] >= 3,
                "evidence": evidence,
            }
        )
    return result


def candidate_kind(term: str) -> str:
    if " " in term:
        return "multiword"
    if term.isupper():
        return "acronym"
    return "single"


def looks_like_name(evidence: list[dict], term: str) -> bool:
    pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
    mid_sentence_hits = 0
    for item in evidence:
        snippet = item.get("snippet") or ""
        for match in pattern.finditer(snippet):
            found = match.group(0)
            if not found[:1].isupper():
                continue
            prefix = snippet[: match.start()].rstrip()
            if prefix and prefix[-1] not in ".!?":
                mid_sentence_hits += 1
    return mid_sentence_hits >= 2


def term_group_key(term: str) -> str:
    parts = term.lower().split()
    if not parts:
        return term.lower()
    last = parts[-1]
    if last.endswith("ies") and len(last) > 4:
        last = last[:-3] + "y"
    elif last.endswith(("ses", "xes", "zes", "ches", "shes")) and len(last) > 4:
        last = last[:-2]
    elif last.endswith("s") and not last.endswith("ss") and len(last) > 3:
        last = last[:-1]
    parts[-1] = last
    return " ".join(parts)


def should_review_with_qwen(item: dict) -> bool:
    kind = candidate_kind(item["term_en"])
    if kind in {"multiword", "acronym"}:
        return True
    if "looks_like_name" in item:
        return bool(item["looks_like_name"])
    return looks_like_name(item["evidence"], item["term_en"])


def latest_glossary_run_id(conn) -> int | None:
    row = conn.execute("SELECT id FROM glossary_runs ORDER BY id DESC LIMIT 1").fetchone()
    return int(row["id"]) if row else None


def load_glossary_terms(conn, glossary_run_id: int) -> list[dict]:
    rows = conn.execute(
        """
        SELECT term_en, term_ru, keep_original, frequency, evidence_json
        FROM glossary
        WHERE glossary_run_id = ?
        ORDER BY frequency DESC, term_en
        """,
        (glossary_run_id,),
    ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["evidence"] = json.loads(item.pop("evidence_json"))
        result.append(item)
    return result


def parse_qwen_decision(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"Qwen did not return JSON: {text[:200]}")
    data = json.loads(text[start : end + 1])
    return {
        "is_term": bool(data.get("is_term")),
        "keep_original": bool(data.get("keep_original")),
        "term_ru": str(data.get("term_ru") or "").strip(),
        "reason": str(data.get("reason") or "").strip(),
    }


def prepare_candidates(
    db_path: Path,
    config: AppConfig,
    *,
    page_from: int,
    page_to: int,
) -> int:
    conn = connect(db_path)
    try:
        init_schema(conn)
        book = conn.execute("SELECT id, title FROM books ORDER BY id DESC LIMIT 1").fetchone()
        if book is None:
            raise RuntimeError("No book found in the database. Run ingest first.")

        segments = load_context_segments(conn, page_from, page_to)
        book_title = str(book["title"])
        candidates = extract_candidates(
            segments,
            min_frequency=config.glossary_min_frequency,
            max_terms=config.glossary_max_terms,
            neighbor_segments=config.glossary_neighbor_segments,
            book_title=book_title,
        )
        version_row = conn.execute(
            "SELECT COALESCE(MAX(version), 0) FROM glossary_runs WHERE book_id = ?",
            (book["id"],),
        ).fetchone()
        version = int(version_row[0]) + 1
        cursor = conn.execute(
            """
            INSERT INTO glossary_runs (book_id, version, page_from, page_to, settings_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                book["id"],
                version,
                page_from,
                page_to,
                json.dumps(
                    {
                        "min_frequency": config.glossary_min_frequency,
                        "max_terms": config.glossary_max_terms,
                        "neighbor_segments": config.glossary_neighbor_segments,
                        "review_model": config.glossary_review_model,
                    }
                ),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        glossary_run_id = int(cursor.lastrowid)
        for item in candidates:
            review_status = "pending" if should_review_with_qwen(item) else "skipped_single"
            conn.execute(
                """
                INSERT INTO glossary_candidates (
                    glossary_run_id, term_en, frequency, kind, evidence_json, review_status
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    glossary_run_id,
                    item["term_en"],
                    item["frequency"],
                    candidate_kind(item["term_en"]),
                    json.dumps(item["evidence"], ensure_ascii=False),
                    review_status,
                ),
            )
        conn.commit()
        pending = sum(1 for item in candidates if should_review_with_qwen(item))
        print(f"Mechanical candidates: {len(candidates)}")
        print(f"Sent to Qwen review: {pending}")
        print(f"Single ordinary words deferred: {len(candidates) - pending}")
        return glossary_run_id
    finally:
        conn.close()


def review_candidates_with_qwen(db_path: Path, config: AppConfig, glossary_run_id: int) -> int:
    conn = connect(db_path)
    try:
        init_schema(conn)
        book_title = load_book_title(conn)
        pending = [
            dict(row)
            for row in conn.execute(
                """
                SELECT id, term_en, frequency, evidence_json
                FROM glossary_candidates
                WHERE glossary_run_id = ? AND review_status = 'pending'
                ORDER BY frequency DESC, term_en
                """,
                (glossary_run_id,),
            )
        ]
    finally:
        conn.close()

    if not pending:
        print("There are no candidates for Qwen review.")
        return 0

    groups: dict[str, list[dict]] = {}
    for item in pending:
        groups.setdefault(term_group_key(item["term_en"]), []).append(item)
    grouped = sorted(
        groups.values(),
        key=lambda items: (-max(int(item["frequency"]) for item in items), items[0]["term_en"]),
    )

    model_key = ensure_named_model(
        config,
        config.glossary_review_model,
        context_length=config.combiner_context_length,
    )
    print(f"Qwen: {model_key}")
    print(f"Groups to review: {len(grouped)}")
    reviewed = 0
    progress = Progress(len(grouped))
    for index, items in enumerate(grouped, start=1):
        item_started = time.perf_counter()
        items = sorted(items, key=lambda item: (-int(item["frequency"]), item["term_en"]))
        item = items[0]
        evidence = json.loads(item["evidence_json"])
        variants = ", ".join(entry["term_en"] for entry in items)
        prompt = qwen_glossary_prompt(
            book_title=book_title,
            term_en=variants,
            frequency=sum(int(entry["frequency"]) for entry in items),
            contexts=format_contexts(evidence),
        )
        status = "reviewed"
        decision = {
            "is_term": False,
            "keep_original": False,
            "term_ru": "",
            "reason": "",
        }
        try:
            result = chat(
                config,
                prompt,
                model_key=model_key,
                temperature=config.glossary_review_temperature,
                max_tokens=config.glossary_review_max_tokens,
                system_prompt="Return only valid JSON. Do not add commentary.",
            )
            decision = parse_qwen_decision(result.text)
            if any(keep_original(entry["term_en"]) for entry in items):
                decision["keep_original"] = True
            if decision["is_term"] and not decision["term_ru"] and not decision["keep_original"]:
                decision["term_ru"] = item["term_en"]
        except Exception as exc:
            status = "failed"
            decision["reason"] = str(exc)

        conn = connect(db_path)
        try:
            for entry in items:
                term_ru = entry["term_en"] if decision["keep_original"] else decision["term_ru"]
                conn.execute(
                    """
                    UPDATE glossary_candidates
                    SET review_status = ?, is_term = ?, keep_original = ?, term_ru = ?, reason = ?
                    WHERE id = ?
                    """,
                    (
                        status,
                        1 if decision["is_term"] else 0,
                        1 if decision["keep_original"] else 0,
                        term_ru,
                        decision["reason"],
                        entry["id"],
                    ),
                )
                reviewed += 1
                mark = "TERM" if decision["is_term"] else "skip"
                print(
                    f"  qwen {index}/{len(grouped)}: {entry['term_en']} -> "
                    f"{term_ru or '-'} [{mark}]"
                )
            conn.commit()
        finally:
            conn.close()
        progress.mark(time.perf_counter() - item_started)
        print(f"    {progress.line()}")
    return reviewed


def promote_reviewed_terms(db_path: Path, glossary_run_id: int) -> int:
    conn = connect(db_path)
    try:
        init_schema(conn)
        conn.execute("DELETE FROM glossary WHERE glossary_run_id = ?", (glossary_run_id,))
        rows = conn.execute(
            """
            SELECT term_en, term_ru, keep_original, frequency, evidence_json
            FROM glossary_candidates
            WHERE glossary_run_id = ? AND review_status = 'reviewed' AND is_term = 1
            ORDER BY frequency DESC, term_en
            """,
            (glossary_run_id,),
        ).fetchall()
        for row in rows:
            conn.execute(
                """
                INSERT INTO glossary (
                    glossary_run_id, term_en, term_ru, keep_original, frequency, evidence_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    glossary_run_id,
                    row["term_en"],
                    row["term_ru"],
                    row["keep_original"],
                    row["frequency"],
                    row["evidence_json"],
                ),
            )
        conn.commit()
        return len(rows)
    finally:
        conn.close()


def latest_pending_glossary_run(db_path: Path) -> int | None:
    conn = connect(db_path)
    try:
        init_schema(conn)
        row = conn.execute(
            """
            SELECT glossary_run_id
            FROM glossary_candidates
            WHERE review_status = 'pending'
            ORDER BY glossary_run_id DESC
            LIMIT 1
            """
        ).fetchone()
        return int(row["glossary_run_id"]) if row else None
    finally:
        conn.close()


def build_glossary(
    db_path: Path,
    config: AppConfig,
    *,
    page_from: int,
    page_to: int,
    translate_terms: bool = True,
) -> int:
    glossary_run_id = latest_pending_glossary_run(db_path)
    if glossary_run_id is None:
        glossary_run_id = prepare_candidates(
            db_path,
            config,
            page_from=page_from,
            page_to=page_to,
        )
    else:
        print(f"Resuming Qwen review for glossary #{glossary_run_id}")

    if translate_terms:
        review_candidates_with_qwen(db_path, config, glossary_run_id)
        accepted = promote_reviewed_terms(db_path, glossary_run_id)
        print(f"Qwen kept terms: {accepted}")
    return glossary_run_id
