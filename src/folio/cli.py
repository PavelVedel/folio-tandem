"""Console entry: pick a PDF from input/ and run one pipeline step."""

from __future__ import annotations

import argparse
import os
import sys
import webbrowser
from pathlib import Path

from folio.combine import combine_pages
from folio.compare import list_runs, load_page_rows, write_compare_page
from folio.config import load_config
from folio.export_pdf import export_combined_pdf, export_translated_pdf
from folio.glossary import build_glossary, latest_glossary_run_id, load_glossary_terms
from folio.glossary_check import run_glossary_check
from folio.ingest import file_sha256, ingest_pdf, slugify
from folio.llm import LmStudioError, ping_and_test
from folio.store import connect, find_book_by_hash, init_schema, load_summary
from folio.translate import run_summary, translate_combined_pages, translate_pages


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "input"
DATA_DIR = ROOT / "data"


def db_path_for(pdf_path: Path) -> Path:
    return DATA_DIR / f"{slugify(pdf_path.name)}.sqlite"


def list_pdfs(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []
    return sorted(
        path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"
    )


def ask_number(prompt: str, maximum: int, *, allow_zero: bool = False) -> int | None:
    try:
        raw = input(prompt).strip()
    except EOFError:
        return None
    if not raw:
        return None
    if not raw.isdigit():
        print("Enter a number from the list.")
        return None
    value = int(raw)
    minimum = 0 if allow_zero else 1
    if value < minimum or value > maximum:
        print("That number is not in the list.")
        return None
    return value


def ask_text(prompt: str, default: str) -> str:
    try:
        raw = input(f"{prompt} [{default}]: ").strip()
    except EOFError:
        return default
    return raw or default


def print_books(pdfs: list[Path]) -> None:
    print("Books in the input folder:")
    for index, path in enumerate(pdfs, start=1):
        print(f"  {index}. {path.name}")


def print_steps() -> None:
    print()
    print("Steps:")
    print("  1. Read the PDF into SQLite")
    print("  2. Build the glossary")
    print("  3. Translate pages")
    print("  4. Compare translations of one page")
    print("  5. Rebuild the document  [not ready yet]")
    print("  0. Exit")


def preview_text(text: str, width: int = 88) -> str:
    compact = " ".join(text.split())
    if len(compact) <= width:
        return compact
    return compact[: width - 1] + "…"


def print_summary(db_path: Path, dump_path: Path | None, extract_empty: list[int] | None) -> None:
    summary = load_summary(db_path)
    book = summary["book"]
    print()
    print(f"Database: {db_path}")
    if dump_path and dump_path.exists():
        print(f"Raw JSON: {dump_path}")
    if not book:
        print("The database has no book yet.")
        return

    print(f"Book: {book['title']}")
    print(f"Pages: {book['page_count']}")
    print(f"Segments: {summary['segment_count']}")
    print(f"Kinds: {summary['kinds']}")
    empty_pages = extract_empty if extract_empty is not None else summary["empty_pages"]
    if empty_pages:
        shown = ", ".join(str(page) for page in empty_pages[:20])
        extra = "" if len(empty_pages) <= 20 else f" … (+{len(empty_pages) - 20})"
        print(f"Empty pages: {shown}{extra}")
    else:
        print("Empty pages: none")

    print("First segments:")
    for row in summary.get("preview", []):
        print(f"  {row['id']}  p.{row['page']}  {row['kind']}: {preview_text(row['source_text'])}")


def already_ingested(pdf_path: Path) -> Path | None:
    db_path = db_path_for(pdf_path)
    if not db_path.exists():
        return None
    conn = connect(db_path)
    try:
        init_schema(conn)
        existing = find_book_by_hash(conn, file_sha256(pdf_path))
        return db_path if existing else None
    finally:
        conn.close()


def run_ingest(pdf_path: Path, *, replace: bool | None = None) -> int:
    db_path = db_path_for(pdf_path)
    dump_path = DATA_DIR / f"{slugify(pdf_path.name)}.extract.json"
    do_replace = bool(replace)

    if replace is None and already_ingested(pdf_path):
        try:
            answer = input(
                f"This book is already in {db_path.name}. Overwrite? [y/N]: "
            ).strip().lower()
        except EOFError:
            answer = ""
        if answer not in {"y", "yes"}:
            print("Skipping the second read and keeping the current database.")
            print_summary(db_path, dump_path if dump_path.exists() else None, None)
            return 0
        do_replace = True

    print(f"Reading {pdf_path.name} …")
    extract, result, dump_path = ingest_pdf(pdf_path, DATA_DIR, replace=do_replace)
    if result.skipped:
        print("The file did not change. The database was left as is.")
    elif result.replaced:
        print("Old segments were replaced with the new parse.")
    else:
        print("The book was written to SQLite.")
    print_summary(result.db_path, dump_path, extract.empty_pages)
    return 0


def require_db(pdf_path: Path) -> Path | None:
    db_path = db_path_for(pdf_path)
    if not db_path.exists():
        print("Run step 1 first: read the PDF into SQLite.")
        return None
    conn = connect(db_path)
    try:
        init_schema(conn)
    finally:
        conn.close()
    return db_path


def run_glossary_probe(pdf_path: Path) -> int:
    db_path = require_db(pdf_path)
    if db_path is None:
        return 1
    config = load_config()
    print("Checking whether Qwen understands the discussed terms and context.")
    return run_glossary_check(db_path, config)


def run_glossary(pdf_path: Path) -> int:
    db_path = require_db(pdf_path)
    if db_path is None:
        return 1
    config = load_config()
    print(
        f"Collecting candidates from pages "
        f"{config.glossary_page_from}-{config.glossary_page_to}, "
        f"then reviewing them with {config.glossary_review_model} …"
    )
    glossary_run_id = build_glossary(
        db_path,
        config,
        page_from=config.glossary_page_from,
        page_to=config.glossary_page_to,
    )
    conn = connect(db_path)
    try:
        terms = load_glossary_terms(conn, glossary_run_id)
    finally:
        conn.close()
    print(f"Glossary #{glossary_run_id}: {len(terms)} terms")
    for item in terms[:15]:
        print(f"  {item['term_en']} -> {item['term_ru']}  ({item['frequency']})")
        for evidence in item["evidence"][:2]:
            print(f"    {evidence.get('where', evidence.get('segment_id'))}: {evidence.get('snippet', '')[:90]}")
    return 0


def run_translate(
    pdf_path: Path,
    *,
    use_glossary: bool | None = None,
    page_from: int | None = None,
    page_to: int | None = None,
) -> int:
    db_path = require_db(pdf_path)
    if db_path is None:
        return 1
    config = load_config()
    start = page_from if page_from is not None else config.page_from
    end = page_to if page_to is not None else config.page_to

    if use_glossary is None:
        answer = ask_text("Use glossary? y/N", "N").lower()
        use_glossary = answer in {"y", "yes"}

    if use_glossary:
        conn = connect(db_path)
        try:
            if latest_glossary_run_id(conn) is None:
                print("The glossary is not built yet. Run step 2 first.")
                return 1
        finally:
            conn.close()

    combine_run_id = None
    if config.combine_before_translate and not use_glossary:
        print(f"First joining split segments on pages {start}-{end} …")
        combine_run_id = combine_pages(db_path, config, page_from=start, page_to=end)
        print(f"Groups saved in combine run #{combine_run_id}")

    print("Checking LM Studio and the model …")
    try:
        model_key, test = ping_and_test(config)
    except LmStudioError as exc:
        print(exc)
        return 1
    print(f"Model: {model_key}")
    print(f"Test translation: {test.text}")

    print(
        f"Translating pages {start}-{end} "
        f"{'with glossary' if use_glossary else 'without glossary'} …"
    )
    if combine_run_id is not None:
        run_id = translate_combined_pages(
            db_path,
            config,
            combine_run_id=combine_run_id,
            page_from=start,
            page_to=end,
            run_name=f"p{start}-{end}-combined",
        )
    else:
        run_id = translate_pages(
            db_path,
            config,
            page_from=start,
            page_to=end,
            use_glossary=use_glossary,
            run_name=f"p{start}-{end}-{'glossary' if use_glossary else 'plain'}",
        )
    summary = run_summary(db_path, run_id)
    print(f"Done. Run #{run_id}: {summary['run']['name']}")
    print(f"Statuses: {summary['statuses']}")
    if summary["fails"]:
        print("First validation notes:")
        for item in summary["fails"][:10]:
            print(f"  {item['segment_id']} {item['check_name']}: {item['detail']}")
    return 0


def run_book(
    pdf_path: Path,
    *,
    page_from: int | None = None,
    page_to: int | None = None,
) -> int:
    config = load_config()
    start = page_from if page_from is not None else config.page_from
    end = page_to if page_to is not None else config.page_to

    if already_ingested(pdf_path) is None:
        print(f"Reading {pdf_path.name} …")
        extract, result, dump_path = ingest_pdf(pdf_path, DATA_DIR, replace=False)
        print_summary(result.db_path, dump_path, extract.empty_pages)
    else:
        print("The book is already in the database. Skipping the PDF read.")

    db_path = require_db(pdf_path)
    if db_path is None:
        return 1

    print(f"Building PDF: pages {start}-{end}")
    print("1/3 Combiner …")
    combine_run_id = combine_pages(
        db_path,
        config,
        page_from=start,
        page_to=end,
        resume=True,
    )
    print(f"Groups: combine run #{combine_run_id}")

    print("Checking LM Studio and the translation model …")
    try:
        model_key, test = ping_and_test(config)
    except LmStudioError as exc:
        print(exc)
        return 1
    print(f"Model: {model_key}")
    print(f"Test translation: {test.text}")

    print("2/3 Translation …")
    run_id = translate_combined_pages(
        db_path,
        config,
        combine_run_id=combine_run_id,
        page_from=start,
        page_to=end,
        run_name=f"p{start}-{end}-combined",
        resume=True,
    )
    summary = run_summary(db_path, run_id)
    print(f"Done. Run #{run_id}: {summary['run']['name']}")
    print(f"Statuses: {summary['statuses']}")

    print("3/3 Building PDF …")
    output_path = DATA_DIR / f"{slugify(pdf_path.name)}_ru.pdf"
    export_combined_pdf(
        pdf_path,
        db_path,
        output_path,
        run_id=run_id,
        combine_run_id=combine_run_id,
        page_from=start,
        page_to=end,
    )
    print(f"PDF: {output_path}")
    open_report(output_path)
    return 0


def open_report(path: Path) -> None:
    resolved = path.resolve()
    if sys.platform == "win32":
        os.startfile(resolved)  # type: ignore[attr-defined]
        return
    webbrowser.open(resolved.as_uri())


def print_compare(db_path: Path, page: int, run_a: int, run_b: int) -> None:
    runs = {run["id"]: run for run in list_runs(db_path)}
    rows = load_page_rows(db_path, page, run_a, run_b)
    print()
    print(f"=== Page {page}: original ===")
    for row in rows:
        if row["source"]:
            print(row["source"])
            print()
    for label, run_id, field in (
        ("variant 1", run_a, "a"),
        ("variant 2", run_b, "b"),
    ):
        run = runs[run_id]
        print(f"=== {label}: {run['name']} ===")
        print(f"model: {run.get('model_id')}")
        print(f"glossary: {'yes' if run.get('use_glossary') else 'no'}")
        print(f"settings: {run.get('settings_json')}")
        from folio.compare import prompt_info_for
        prompt_file, prompt_template = prompt_info_for(run)
        print(f"prompt file: {prompt_file}")
        print(prompt_template)
        print()
        for row in rows:
            text = row[field]
            if text:
                print(text)
                print()


def run_compare_combine(pdf_path: Path, *, page_from: int, page_to: int) -> int:
    db_path = require_db(pdf_path)
    if db_path is None:
        return 1
    config = load_config()
    print(f"Comparing translation without combining and with combining: pages {page_from}-{page_to}")
    combine_run_id = combine_pages(db_path, config, page_from=page_from, page_to=page_to)
    try:
        model_key, test = ping_and_test(config)
    except LmStudioError as exc:
        print(exc)
        return 1
    print(f"Model: {model_key}")
    print(f"Test translation: {test.text}")

    old_run = translate_pages(
        db_path,
        config,
        page_from=page_from,
        page_to=page_to,
        use_glossary=False,
        run_name=f"p{page_from}-{page_to}-plain",
    )
    new_run = translate_combined_pages(
        db_path,
        config,
        combine_run_id=combine_run_id,
        page_from=page_from,
        page_to=page_to,
        run_name=f"p{page_from}-{page_to}-combined",
    )
    old_pdf = DATA_DIR / f"rewired_p{page_from}_{page_to}_old.pdf"
    new_pdf = DATA_DIR / f"rewired_p{page_from}_{page_to}_combined.pdf"
    export_translated_pdf(pdf_path, db_path, old_pdf, run_id=old_run, page_from=page_from, page_to=page_to)
    export_combined_pdf(
        pdf_path,
        db_path,
        new_pdf,
        run_id=new_run,
        combine_run_id=combine_run_id,
        page_from=page_from,
        page_to=page_to,
    )
    print(f"Without combining: {old_pdf}")
    print(f"With combining: {new_pdf}")
    open_report(old_pdf)
    open_report(new_pdf)
    return 0


def run_compare(pdf_path: Path) -> int:
    db_path = require_db(pdf_path)
    if db_path is None:
        return 1
    runs = list_runs(db_path)
    if not runs:
        print("There are no translations yet.")
        return 1
    print("Available runs:")
    for run in runs:
        mode = "glossary" if run["use_glossary"] else "plain"
        print(f"  {run['id']}. {run['name']} [{mode}] pages {run['page_from']}-{run['page_to']}")

    page = int(ask_text("Page to compare", "16"))
    run_a = int(ask_text("First run id", str(runs[0]["id"])))
    default_b = str(runs[1]["id"]) if len(runs) > 1 else str(runs[0]["id"])
    run_b = int(ask_text("Second run id", default_b))
    output = DATA_DIR / f"compare_p{page:04d}_r{run_a}_r{run_b}.html"
    write_compare_page(db_path, output, page=page, run_a_id=run_a, run_b_id=run_b)
    print_compare(db_path, page, run_a, run_b)
    print(f"Report: {output}")
    open_report(output)
    return 0


def interactive() -> int:
    pdfs = list_pdfs(INPUT_DIR)
    if not pdfs:
        print(f"There is no PDF in {INPUT_DIR}. Put a file there and run again.")
        return 1

    print_books(pdfs)
    choice = ask_number("Book number: ", len(pdfs))
    if choice is None:
        return 1
    pdf_path = pdfs[choice - 1]

    while True:
        print_steps()
        step = ask_number("Step number: ", 5, allow_zero=True)
        if step is None:
            continue
        if step == 0:
            return 0
        if step == 1:
            return run_ingest(pdf_path)
        if step == 2:
            return run_glossary(pdf_path)
        if step == 3:
            return run_translate(pdf_path)
        if step == 4:
            return run_compare(pdf_path)
        print("This step is not ready yet.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="folio-tandem pipeline")
    parser.add_argument("--pdf", type=Path, help="PDF path; skips the numbered picker")
    parser.add_argument("--replace", action="store_true", help="Overwrite an existing ingest")
    parser.add_argument("--list", action="store_true", help="List PDFs in input/ and exit")
    parser.add_argument("--step", choices=["ingest", "glossary", "glossary-check", "translate", "compare", "compare-combine", "book"])
    parser.add_argument("--glossary", action="store_true", help="Use glossary during translate")
    parser.add_argument("--page", type=int, default=16, help="Page for compare")
    parser.add_argument("--page-from", type=int, help="First page to translate")
    parser.add_argument("--page-to", type=int, help="Last page to translate")
    parser.add_argument("--run-a", type=int, help="First run id for compare")
    parser.add_argument("--run-b", type=int, help="Second run id for compare")
    return parser


def resolve_pdf(args: argparse.Namespace) -> Path | None:
    if args.pdf:
        pdf_path = args.pdf if args.pdf.is_absolute() else (ROOT / args.pdf)
        if not pdf_path.exists():
            print(f"File not found: {pdf_path}")
            return None
        return pdf_path
    pdfs = list_pdfs(INPUT_DIR)
    return pdfs[0] if len(pdfs) == 1 else None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.list:
        pdfs = list_pdfs(INPUT_DIR)
        print_books(pdfs)
        return 0 if pdfs else 1

    if args.step:
        pdf_path = resolve_pdf(args)
        if pdf_path is None:
            print("Pass --pdf, or keep exactly one book in input/.")
            return 1
        if args.step == "ingest":
            return run_ingest(pdf_path, replace=True if args.replace else None)
        if args.step == "glossary":
            return run_glossary(pdf_path)
        if args.step == "glossary-check":
            return run_glossary_probe(pdf_path)
        if args.step == "translate":
            return run_translate(
                pdf_path,
                use_glossary=args.glossary,
                page_from=args.page_from,
                page_to=args.page_to,
            )
        if args.step == "book":
            return run_book(
                pdf_path,
                page_from=args.page_from,
                page_to=args.page_to,
            )
        if args.step == "compare-combine":
            return run_compare_combine(
                pdf_path,
                page_from=args.page_from or 292,
                page_to=args.page_to or 293,
            )
        if args.step == "compare":
            db_path = require_db(pdf_path)
            if db_path is None:
                return 1
            runs = list_runs(db_path)
            if len(runs) < 1:
                print("There are no translations yet.")
                return 1
            run_a = args.run_a or (runs[-2]["id"] if len(runs) > 1 else runs[0]["id"])
            run_b = args.run_b or runs[-1]["id"]
            output = DATA_DIR / f"compare_p{args.page:04d}_r{run_a}_r{run_b}.html"
            write_compare_page(db_path, output, page=args.page, run_a_id=run_a, run_b_id=run_b)
            print_compare(db_path, args.page, run_a, run_b)
            print(f"Report: {output}")
            open_report(output)
            return 0

    if args.pdf:
        pdf_path = args.pdf if args.pdf.is_absolute() else (ROOT / args.pdf)
        if not pdf_path.exists():
            print(f"File not found: {pdf_path}")
            return 1
        return run_ingest(pdf_path, replace=True if args.replace else None)

    return interactive()


if __name__ == "__main__":
    sys.exit(main())
