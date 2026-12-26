"""Small live check: does Qwen handle the glossary cases we already discussed?"""

from __future__ import annotations

import json
import time
from pathlib import Path

from folio.config import AppConfig
from folio.glossary import (
    format_contexts,
    keep_original,
    latest_glossary_run_id,
    load_book_title,
    parse_qwen_decision,
    term_group_key,
)
from folio.llm import chat, ensure_named_model
from folio.progress import Progress
from folio.prompts import qwen_glossary_prompt
from folio.store import connect, init_schema


# Expectations come from earlier review of this book, not from a book-specific prompt.
CASES = [
    {
        "name": "book title stays English",
        "terms": ["rewired"],
        "is_term": True,
        "keep_original": True,
    },
    {
        "name": "Talent Bench is a named program, not a table",
        "terms": ["talent bench"],
        "is_term": True,
        "keep_original": True,
        "forbid_ru": ["стол", "скамья", "скамейка"],
    },
    {
        "name": "operating model is a stable book term",
        "terms": ["operating model", "operating models"],
        "is_term": True,
    },
    {
        "name": "Agentic AI stays a technical term",
        "terms": ["Agentic AI"],
        "is_term": True,
        "keep_original": True,
    },
    {
        "name": "singular and plural data product stay one form",
        "terms": ["data product", "data products"],
        "is_term": True,
        "same_keep_original": True,
    },
    {
        "name": "abbreviation AI stays English",
        "terms": ["AI"],
        "is_term": True,
        "keep_original": True,
    },
    {
        "name": "CHAPTER label is not a term",
        "terms": ["chapter"],
        "is_term": False,
    },
    {
        "name": "exhibit label is not a term",
        "terms": ["exhibit"],
        "is_term": False,
    },
    {
        "name": "CASE STUDY label is not a term",
        "terms": ["CASE STUDY", "case study"],
        "is_term": False,
    },
    {
        "name": "accidental pair help answer is not a term",
        "terms": ["help answer"],
        "is_term": False,
        "absent_ok": True,
    },
    {
        "name": "accidental pair need build is not a term",
        "terms": ["need build"],
        "is_term": False,
        "absent_ok": True,
    },
    {
        "name": "section label is not a term",
        "terms": ["section five", "Section Five"],
        "is_term": False,
    },
]


def latest_candidate_map(conn, glossary_run_id: int) -> dict[str, dict]:
    rows = conn.execute(
        """
        SELECT term_en, frequency, evidence_json, kind
        FROM glossary_candidates
        WHERE glossary_run_id = ?
        """,
        (glossary_run_id,),
    ).fetchall()
    return {str(row["term_en"]): dict(row) for row in rows}


def context_problems(candidates: dict[str, dict]) -> list[str]:
    problems = []
    rewired = candidates.get("rewired")
    if rewired is None:
        problems.append("rewired: candidate is missing from the latest run")
    else:
        evidence = json.loads(rewired["evidence_json"])
        body = [
            item
            for item in evidence
            if item.get("kind") == "paragraph" and len(item.get("snippet") or "") > 40
        ]
        if not body:
            problems.append(
                "rewired: examples have no ordinary paragraph, only a title or short heading"
            )

    talent = candidates.get("talent bench")
    if talent is None:
        problems.append("talent bench: candidate is missing from the latest run")
    else:
        evidence = json.loads(talent["evidence_json"])
        if not any(item.get("kind") == "paragraph" for item in evidence):
            problems.append("talent bench: examples have no paragraph from the book text")
        if not any(item.get("before") or item.get("after") for item in evidence):
            problems.append("talent bench: neighboring context is missing")
    return problems


def review_case(
    config: AppConfig,
    model_key: str,
    book_title: str,
    candidates: dict[str, dict],
    case: dict,
) -> dict:
    items = []
    missing = []
    for term in case["terms"]:
        row = candidates.get(term)
        if row is None:
            missing.append(term)
        else:
            items.append(row)
    if missing and case.get("absent_ok") and len(missing) == len(case["terms"]):
        return {
            "ok": True,
            "detail": "mechanics already dropped the glued form",
            "decision": {"is_term": False, "keep_original": False, "term_ru": ""},
            "variants": ", ".join(case["terms"]),
        }
    if missing:
        return {
            "ok": False,
            "detail": f"missing candidates: {', '.join(missing)}",
            "decision": None,
        }

    items = sorted(items, key=lambda item: (-int(item["frequency"]), item["term_en"]))
    primary = items[0]
    evidence = json.loads(primary["evidence_json"])
    variants = ", ".join(item["term_en"] for item in items)
    prompt = qwen_glossary_prompt(
        book_title=book_title,
        term_en=variants,
        frequency=sum(int(item["frequency"]) for item in items),
        contexts=format_contexts(evidence),
    )
    result = chat(
        config,
        prompt,
        model_key=model_key,
        temperature=config.glossary_review_temperature,
        max_tokens=config.glossary_review_max_tokens,
        system_prompt="Return only valid JSON. Do not add commentary.",
    )
    decision = parse_qwen_decision(result.text)
    if any(keep_original(item["term_en"]) for item in items):
        decision["keep_original"] = True
    if decision["keep_original"]:
        decision["term_ru"] = primary["term_en"]

    errors = []
    if decision["is_term"] != case["is_term"]:
        errors.append(f"is_term={decision['is_term']}, expected {case['is_term']}")
    if "keep_original" in case and decision["keep_original"] != case["keep_original"]:
        errors.append(
            f"keep_original={decision['keep_original']}, expected {case['keep_original']}"
        )
    forbidden = [word for word in case.get("forbid_ru", []) if word in (decision["term_ru"] or "").lower()]
    if forbidden:
        errors.append(f"forbidden translation: {decision['term_ru']}")
    if case.get("same_keep_original") and len({term_group_key(item['term_en']) for item in items}) != 1:
        errors.append("variants did not land in the same group")

    return {
        "ok": not errors,
        "detail": "; ".join(errors) if errors else "ok",
        "decision": decision,
        "variants": variants,
        "latency_ms": result.latency_ms,
        "raw": result.text,
    }


def run_glossary_check(db_path: Path, config: AppConfig) -> int:
    conn = connect(db_path)
    try:
        init_schema(conn)
        glossary_run_id = latest_glossary_run_id(conn)
        if glossary_run_id is None:
            print("Mechanical candidates are required first. Skipping the full Qwen run.")
            return 1
        book_title = load_book_title(conn)
        candidates = latest_candidate_map(conn, glossary_run_id)
    finally:
        conn.close()

    print(f"Checking problem terms on glossary #{glossary_run_id}")
    print(f"Book: {book_title}")
    context_errors = context_problems(candidates)
    if context_errors:
        print("Context:")
        for item in context_errors:
            print(f"  FAIL  {item}")
    else:
        print("Context: rewired and talent bench have paragraphs and neighboring text")

    model_key = ensure_named_model(
        config,
        config.glossary_review_model,
        context_length=config.combiner_context_length,
    )
    print(f"Qwen: {model_key}")
    failed = len(context_errors)
    progress = Progress(len(CASES))
    print(f"Glossary cases to check: {len(CASES)}")
    for case in CASES:
        item_started = time.perf_counter()
        result = review_case(config, model_key, book_title, candidates, case)
        mark = "PASS" if result["ok"] else "FAIL"
        decision = result["decision"] or {}
        print(
            f"  {mark}  {case['name']}: "
            f"{result.get('variants', ', '.join(case['terms']))} -> "
            f"{decision.get('term_ru') or '-'} "
            f"[term={decision.get('is_term')}, keep={decision.get('keep_original')}]"
        )
        if not result["ok"]:
            failed += 1
            print(f"       {result['detail']}")
            if decision.get("reason"):
                print(f"       reason: {decision['reason']}")
        progress.mark(time.perf_counter() - item_started)
        print(f"       {progress.line()}")
    print(f"Result: {len(CASES) - (failed - len(context_errors))}/{len(CASES)} terms, context errors: {len(context_errors)}")
    return 1 if failed else 0
