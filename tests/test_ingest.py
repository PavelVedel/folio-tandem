from pathlib import Path

import pymupdf

from folio.ingest import extract_pdf, ingest_pdf, join_lines
from folio.store import connect, load_summary


def make_sample_pdf(path: Path) -> None:
    doc = pymupdf.open()

    page = doc.new_page()
    page.insert_text((72, 36), "Running head", fontsize=9)
    page.insert_text((72, 120), "Chapter One", fontsize=22)
    page.insert_text((72, 170), "First paragraph of the sample book.", fontsize=11)
    page.insert_text((72, 200), "Second paragraph continues the story.", fontsize=11)
    page.insert_text((72, 820), "12", fontsize=9)

    doc.new_page()  # empty page: no text layer content

    page = doc.new_page()
    page.insert_text((72, 120), "Chapter Two", fontsize=22)
    page.insert_text((72, 170), "A third paragraph on a later page.", fontsize=11)

    doc.save(path)
    doc.close()


def test_join_lines_repairs_hyphenation():
    assert join_lines(["trans-", "lation of a book"]) == "translation of a book"
    assert join_lines(["Hello", "world"]) == "Hello world"


def test_extract_keeps_order_kinds_and_empty_page(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"
    make_sample_pdf(pdf_path)

    extract, raw_dump = extract_pdf(pdf_path)

    assert extract.page_count == 3
    assert extract.empty_pages == [2]
    assert raw_dump["page_count"] == 3

    kinds_by_page = {}
    for segment in extract.segments:
        kinds_by_page.setdefault(segment.page, []).append(segment.kind)

    assert "heading" in kinds_by_page[1]
    assert "paragraph" in kinds_by_page[1]
    assert kinds_by_page[2] == ["empty_page"]

    texts = [segment.source_text for segment in extract.segments if segment.page == 1]
    assert "Chapter One" in texts
    assert "First paragraph of the sample book." in texts
    assert "Second paragraph continues the story." in texts

    ids = [segment.id for segment in extract.segments]
    assert ids == sorted(ids)
    assert extract.segments[0].id.startswith("p0001_s")


def test_ingest_writes_sqlite_and_is_idempotent(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"
    data_dir = tmp_path / "data"
    make_sample_pdf(pdf_path)

    extract, first, dump_path = ingest_pdf(pdf_path, data_dir)
    assert first.skipped is False
    assert first.segment_count == len(extract.segments)
    assert dump_path.exists()

    _, second, _ = ingest_pdf(pdf_path, data_dir)
    assert second.skipped is True
    assert second.segment_count == first.segment_count

    conn = connect(first.db_path)
    try:
        books = conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
        segments = conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
        pages = [
            row[0]
            for row in conn.execute("SELECT page FROM segments ORDER BY page, seq")
        ]
    finally:
        conn.close()

    assert books == 1
    assert segments == first.segment_count
    assert pages == sorted(pages)

    summary = load_summary(first.db_path)
    assert summary["empty_pages"] == [2]
    assert summary["kinds"]["empty_page"] == 1


def test_replace_rewrites_same_hash(tmp_path: Path):
    pdf_path = tmp_path / "sample.pdf"
    data_dir = tmp_path / "data"
    make_sample_pdf(pdf_path)

    _, first, _ = ingest_pdf(pdf_path, data_dir)
    _, replaced, _ = ingest_pdf(pdf_path, data_dir, replace=True)

    assert replaced.skipped is False
    assert replaced.replaced is True
    assert replaced.segment_count == first.segment_count

    conn = connect(first.db_path)
    try:
        books = conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
    finally:
        conn.close()
    assert books == 1
