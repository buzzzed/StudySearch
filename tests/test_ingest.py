"""Ingestion: slide order, page numbers, headings, speaker notes, long-page splitting, failure messages."""
import io
import json
import zipfile
from pathlib import Path

import pytest
from docx import Document
from pptx import Presentation

from studysearch import ingest, retrieval, studytool
from conftest import signup, upload

CORPUS = Path(__file__).parents[1] / "eval" / "corpus" / "notebook_a"


def pptx_bytes(slides, notes=None, move_last_to=None):
    prs = Presentation()
    for i, (title, bullets) in enumerate(slides, 1):
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = title
        tf = s.placeholders[1].text_frame
        tf.text = bullets[0]
        for b in bullets[1:]:
            tf.add_paragraph().text = b
        if notes and i in notes:
            s.notes_slide.notes_text_frame.text = notes[i]
    if move_last_to:
        lst = prs.slides._sldIdLst
        items = list(lst)
        last = items[-1]
        lst.remove(last)
        lst.insert(move_last_to - 1, last)
    b = io.BytesIO()
    prs.save(b)
    return b.getvalue()


def test_pptx_follows_presentation_order_not_file_names():
    data = pptx_bytes([("One", ["a first"]), ("Two", ["b second"]), ("Three", ["c third"])], move_last_to=1)
    units = ingest.parse_pptx(data).units
    assert [(u.number, u.heading) for u in units] == [(1, "Three"), (2, "One"), (3, "Two")]
    assert [u.label for u in units] == ["Slide 1", "Slide 2", "Slide 3"]


def test_pptx_title_notes_and_runs():
    data = pptx_bytes([("Makeup Exam", ["The makeup exam begins at 4:15 p.m. in Room 218."])], notes={1: "Remind students about ID."})
    u = ingest.parse_pptx(data).units[0]
    assert u.heading == "Makeup Exam"
    assert "4:15 p.m. in Room 218." in u.text
    assert "Speaker notes: Remind students about ID." in u.text


def test_pdf_pages_headings_and_blank_pages():
    data = (CORPUS / "cell_biology_lecture.pdf").read_bytes()
    parsed = ingest.parse_pdf(data)
    assert [u.number for u in parsed.units] == [1, 2, 3, 4, 5, 6]
    assert parsed.units[0].heading == "Chapter 1: The Cell Membrane" and parsed.units[2].label == "Page 3"
    from reportlab.pdfgen import canvas
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 700, "Page one has text about ribosomes and protein synthesis in cells.")
    c.showPage(); c.showPage()                    # page 2 blank
    c.drawString(72, 700, "Page three also has text about the Golgi apparatus and vesicles.")
    c.showPage(); c.save()
    parsed = ingest.parse_pdf(buf.getvalue())
    assert [u.number for u in parsed.units] == [1, 3]
    assert "page(s) 2" in parsed.warnings[0]


def test_pdf_without_text_gives_actionable_error():
    from reportlab.pdfgen import canvas
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.rect(10, 10, 100, 100)
    c.showPage(); c.save()
    with pytest.raises(ingest.IngestError, match="OCR"):
        ingest.parse_pdf(buf.getvalue())


def test_corrupt_and_empty_files():
    with pytest.raises(ingest.IngestError, match="could not be read"):
        ingest.parse_pdf(b"%PDF-1.4 not really a pdf")
    with pytest.raises(ingest.IngestError, match="valid .pptx"):
        ingest.parse_pptx(b"this is not a zip")
    with pytest.raises(ingest.IngestError, match="valid .docx"):
        ingest.parse_docx(b"nope")
    with pytest.raises(ingest.IngestError, match="empty"):
        ingest.parse_document("x.txt", b"")
    with pytest.raises(ingest.IngestError, match="Unsupported"):
        ingest.parse_document("x.xlsx", b"zzz")
    with pytest.raises(ingest.IngestError, match=".ppt files"):
        ingest.parse_document("old.ppt", b"zzz")


def test_docx_headings_tables_sections():
    d = Document()
    d.add_heading("Lab Safety", 1)
    d.add_paragraph("Wear goggles.")
    d.add_heading("Stain Steps", 1)
    t = d.add_table(rows=1, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "Crystal violet", "1 minute"
    buf = io.BytesIO(); d.save(buf)
    units = ingest.parse_docx(buf.getvalue()).units
    assert [u.heading for u in units] == ["Lab Safety", "Stain Steps"]
    assert "Crystal violet | 1 minute" in units[1].text


def test_markdown_sections_and_plain_text():
    md = b"# Title\n\n## Glycolysis\nHappens in cytoplasm.\n\n## Krebs\nIn the matrix.\n"
    units = ingest.parse_text(md, markdown=True).units
    assert [u.heading for u in units] == ["Glycolysis", "Krebs"]
    txt = ("Paragraph one about cells. " * 30 + "\n\n" + "Paragraph two about tissues. " * 30).encode()
    units = ingest.parse_text(txt).units
    assert len(units) >= 2 and units[0].label == "Section 1"


def test_long_page_is_split_with_overlap_so_boundary_facts_survive():
    filler = " ".join(f"Filler sentence number {i} talks about nothing in particular." for i in range(40))
    fact = "The enzyme hexokinase phosphorylates glucose. This traps glucose inside the cell."
    text = filler + " " + fact + " " + filler
    chunks = ingest.split_text(text)
    assert len(chunks) > 2 and all(len(c.split()) <= ingest.MAX_CHUNK_WORDS for c in chunks)
    assert any("hexokinase phosphorylates glucose. This traps glucose inside the cell." in c for c in chunks)
    # every sentence boundary is preserved: no chunk starts or ends mid-sentence
    assert all(c.rstrip().endswith(".") for c in chunks)
    # overlap: consecutive chunks share text
    assert any(set(a.split()[-5:]) & set(b.split()[:30]) for a, b in zip(chunks, chunks[1:]))


def test_short_pages_stay_whole():
    assert ingest.split_text("A short slide. With two sentences.") == ["A short slide. With two sentences."]


def test_stable_passage_ids_and_locations(client):
    u = signup(client)
    r = upload(client, u["headers"], u["sid"], "cell_biology_lecture.pdf", (CORPUS / "cell_biology_lecture.pdf").read_bytes())
    assert r.status_code == 200
    doc_id = r.json()["doc_id"]
    d = client.get(f"/api/sessions/{u['sid']}/documents/{doc_id}", headers=u["headers"]).json()
    ids = [p["id"] for p in d["passages"]]
    assert ids == sorted(ids, key=lambda i: (int(i.split(":")[1]), int(i.split(":")[2])))
    assert all(i.startswith(doc_id + ":") for i in ids)
    p5 = [p for p in d["passages"] if p["slide_num"] == 5]
    assert len(p5) >= 2 and all(p["location"] == "Page 5" for p in p5)
    # the sentence that straddled a 200-word boundary in the old chunker is whole in one passage
    assert any("Colchicine blocks tubulin polymerization, so cells treated with colchicine arrest in metaphase." in p["text"] for p in p5)


def test_upload_failure_leaves_no_document(client, monkeypatch):
    u = signup(client)
    def boom(*a, **k):
        raise RuntimeError("disk full")
    with monkeypatch.context() as m:
        m.setattr(retrieval, "index_tokens", boom)
        r = upload(client, u["headers"], u["sid"], "n.txt", b"Some perfectly good lecture notes about cells and organelles.", "text/plain")
    assert r.status_code == 500
    docs = client.get(f"/api/sessions/{u['sid']}", headers=u["headers"]).json()["documents"]
    assert docs == []


@pytest.mark.parametrize("name,data,msg", [
    ("empty.txt", b"", "empty"),
    ("blank.pdf", b"%PDF-1.4 junk", "corrupted"),
    ("deck.pptx", b"not a zip", "valid .pptx"),
    ("notes.exe", b"MZ", "Unsupported"),
])
def test_upload_errors_are_actionable_and_leave_nothing_behind(client, name, data, msg):
    u = signup(client)
    r = upload(client, u["headers"], u["sid"], name, data)
    assert r.status_code == 400 and msg in r.json()["detail"]
    assert client.get(f"/api/sessions/{u['sid']}", headers=u["headers"]).json()["documents"] == []


def test_duplicate_upload_is_not_indexed_twice(client):
    u = signup(client)
    data = b"Ribosomes translate mRNA into protein inside the cytoplasm of every cell."
    a = upload(client, u["headers"], u["sid"], "r.txt", data).json()
    b = upload(client, u["headers"], u["sid"], "r (1).txt", data).json()
    assert b["duplicate"] is True and b["doc_id"] == a["doc_id"]
    assert len(client.get(f"/api/sessions/{u['sid']}", headers=u["headers"]).json()["documents"]) == 1


def test_every_advertised_type_is_searchable_with_location(client):
    u = signup(client)
    for f in sorted(CORPUS.iterdir()):
        assert upload(client, u["headers"], u["sid"], f.name, f.read_bytes()).status_code == 200, f.name
    def top(q):
        return client.post(f"/api/sessions/{u['sid']}/search", headers=u["headers"], json={"query": q}).json()["results"][0]
    assert (top("makeup exam 4:15")["doc_name"], top("makeup exam 4:15")["location"]) == ("syllabus_deck.pptx", "Slide 7")
    assert top("Singer Nicolson fluid mosaic")["location"] == "Page 1"
    assert top("crystal violet gram stain")["doc_name"] == "lab_manual.docx"
    assert top("PFK-1 phosphofructokinase")["doc_name"] == "metabolism_notes.md"
    assert top("Turner syndrome monosomy")["location"] == "Slide 3"        # reordered deck: position, not file number
    assert top("dihybrid cross exam tip")["location"] == "Slide 6"        # found via speaker notes
