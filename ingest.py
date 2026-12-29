"""
StudySearch ingestion: turn an uploaded file into ordered, human-addressable passages.

Every parser returns a list of ``Unit`` objects (one per slide / PDF page / document section) and every
unit is then split into ``ChunkSpec`` passages that carry:

  * ``unit``     - the 1-based slide / page / section number a student would use to find it
  * ``label``    - the human-readable location, e.g. "Slide 7", "Page 5", "Section 3"
  * ``heading``  - the slide title / page heading / document heading (kept out of the body text)
  * ``sub``      - index of the passage inside its unit (0 unless a long unit had to be split)

Parsers raise ``IngestError`` with a student-actionable message instead of returning an empty list.
"""
import io
import re
import zipfile
from dataclasses import dataclass, field
from typing import List, Optional
from xml.etree import ElementTree as ET

import pypdf

# chunking parameters (words). Units at or below MAX_CHUNK_WORDS stay whole.
TARGET_CHUNK_WORDS = 120
MAX_CHUNK_WORDS = 170
OVERLAP_WORDS = 28
TXT_UNIT_WORDS = 110          # plain-text paragraphs are packed into sections of about this size

NS_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
NS_P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
NS_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
NS_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
NS_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


class IngestError(Exception):
    """A problem with the uploaded file that the student can act on."""


@dataclass
class Unit:
    number: int
    label: str
    heading: str
    text: str
    warnings: List[str] = field(default_factory=list)


@dataclass
class ChunkSpec:
    unit: int
    sub: int
    label: str
    heading: str
    text: str


@dataclass
class ParsedDocument:
    units: List[Unit]
    warnings: List[str] = field(default_factory=list)


def _clean(s: str) -> str:
    return re.sub(r"[ \t ]+", " ", s or "").strip()


# ─────────────────────────────── PPTX ───────────────────────────────────────
def _para_text(p) -> str:
    parts = []
    for node in p.iter():
        if node.tag == f"{NS_A}t":
            parts.append(node.text or "")
        elif node.tag in (f"{NS_A}br", f"{NS_A}tab"):
            parts.append(" ")
    return _clean("".join(parts))


def _shape_paragraphs(shape) -> List[str]:
    tx = shape.find(f"{NS_P}txBody")
    if tx is None:
        return []
    return [t for t in (_para_text(p) for p in tx.findall(f"{NS_A}p")) if t]


def _placeholder_type(shape) -> Optional[str]:
    ph = shape.find(f"{NS_P}nvSpPr/{NS_P}nvPr/{NS_P}ph")
    if ph is None:
        return None
    return ph.get("type") or "body"


def _walk_shapes(parent, title_parts, body_parts):
    for child in parent:
        if child.tag == f"{NS_P}sp":
            ph = _placeholder_type(child)
            paras = _shape_paragraphs(child)
            if not paras:
                continue
            if ph in ("title", "ctrTitle"):
                title_parts.append(" ".join(paras))
            elif ph in ("sldNum", "dt", "ftr"):
                continue
            else:
                body_parts.extend(paras)
        elif child.tag == f"{NS_P}graphicFrame":
            for tr in child.iter(f"{NS_A}tr"):
                cells = []
                for tc in tr.findall(f"{NS_A}tc"):
                    cell = " ".join(t for t in (_para_text(p) for p in tc.iter(f"{NS_A}p")) if t)
                    cells.append(cell)
                row = " | ".join(c for c in cells if c)
                if row:
                    body_parts.append(row)
        elif child.tag == f"{NS_P}grpSp":
            _walk_shapes(child, title_parts, body_parts)


def _rels(z: zipfile.ZipFile, path: str) -> dict:
    try:
        root = ET.fromstring(z.read(path))
    except (KeyError, ET.ParseError):
        return {}
    return {r.get("Id"): (r.get("Type", ""), r.get("Target", "")) for r in root.findall(f"{NS_REL}Relationship")}


def _resolve(base_dir: str, target: str) -> str:
    parts = (base_dir + "/" + target).split("/") if not target.startswith("/") else target.lstrip("/").split("/")
    out = []
    for p in parts:
        if p == "..":
            if out:
                out.pop()
        elif p and p != ".":
            out.append(p)
    return "/".join(out)


def _ordered_slide_paths(z: zipfile.ZipFile) -> List[str]:
    """Slide files in PRESENTATION order (file names do not reflect reordering in PowerPoint)."""
    names = set(z.namelist())
    ordered: List[str] = []
    try:
        pres = ET.fromstring(z.read("ppt/presentation.xml"))
        rels = _rels(z, "ppt/_rels/presentation.xml.rels")
        for sld in pres.iter(f"{NS_P}sldId"):
            rid = sld.get(f"{NS_R}id")
            if rid in rels:
                path = _resolve("ppt", rels[rid][1])
                if path in names:
                    ordered.append(path)
    except (KeyError, ET.ParseError):
        ordered = []
    if not ordered:
        ordered = sorted((n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                         key=lambda n: int(re.search(r"(\d+)\.xml$", n).group(1)))
    return ordered


def _notes_text(z: zipfile.ZipFile, slide_path: str) -> str:
    base = slide_path.rsplit("/", 1)
    rels = _rels(z, f"{base[0]}/_rels/{base[1]}.rels")
    for typ, target in rels.values():
        if typ.endswith("/notesSlide"):
            path = _resolve(base[0], target)
            try:
                root = ET.fromstring(z.read(path))
            except (KeyError, ET.ParseError):
                return ""
            out = []
            for sp in root.iter(f"{NS_P}sp"):
                if _placeholder_type(sp) in ("body",):
                    out.extend(_shape_paragraphs(sp))
            return " ".join(out)
    return ""


def parse_pptx(data: bytes) -> ParsedDocument:
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise IngestError("This doesn't look like a valid .pptx file (it could not be opened). "
                          "Re-save it from PowerPoint as .pptx, or export it to PDF.")
    units: List[Unit] = []
    with z:
        paths = _ordered_slide_paths(z)
        if not paths:
            raise IngestError("No slides were found in this file. Is it a PowerPoint (.pptx) presentation?")
        empty = 0
        for i, path in enumerate(paths, 1):
            try:
                root = ET.fromstring(z.read(path))
            except (KeyError, ET.ParseError):
                empty += 1
                continue
            tree = root.find(f"{NS_P}cSld/{NS_P}spTree")
            title_parts, body_parts = [], []
            if tree is not None:
                _walk_shapes(tree, title_parts, body_parts)
            title = _clean(" ".join(title_parts))
            body = "\n".join(body_parts)
            notes = _notes_text(z, path)
            pieces = []
            if title:
                pieces.append(title)
            if body:
                pieces.append(body)
            if notes:
                pieces.append("Speaker notes: " + notes)
            text = "\n".join(pieces).strip()
            if not text:
                empty += 1
                continue
            units.append(Unit(i, f"Slide {i}", title, text))
    if not units:
        raise IngestError("These slides contain no text (they may be images only). "
                          "Add speaker notes or export the deck to PDF with selectable text.")
    warnings = []
    if empty:
        warnings.append(f"{empty} slide(s) had no readable text and were skipped (images only?).")
    return ParsedDocument(units, warnings)


# ─────────────────────────────── PDF ────────────────────────────────────────
def _pdf_heading(text: str) -> str:
    first = text.split("\n", 1)[0].strip()
    if 3 <= len(first) <= 90 and not first.endswith((".", ",", ";")) and len(first.split()) <= 14:
        return first
    return ""


def parse_pdf(data: bytes) -> ParsedDocument:
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                ok = reader.decrypt("")
            except Exception:
                ok = 0
            if not ok:
                raise IngestError("This PDF is password-protected. Remove the password (or print it to a new PDF) and upload again.")
        n_pages = len(reader.pages)
    except IngestError:
        raise
    except Exception:
        raise IngestError("This PDF could not be read — it may be corrupted. Try re-exporting it and uploading again.")
    units: List[Unit] = []
    blank_pages: List[int] = []
    for i in range(n_pages):
        try:
            raw = reader.pages[i].extract_text() or ""
        except Exception:
            raw = ""
        lines = [l.strip() for l in raw.replace("\r", "").split("\n")]
        text_nl = "\n".join(l for l in lines if l).strip()
        if not text_nl:
            blank_pages.append(i + 1)
            continue
        heading = _pdf_heading(text_nl)
        flat = re.sub(r"\s*\n\s*", " ", text_nl)
        units.append(Unit(i + 1, f"Page {i + 1}", heading, flat))
    if not units:
        raise IngestError("No selectable text was found in this PDF. It looks like a scan or image-only PDF — "
                          "run it through OCR (or export a text version) and upload again.")
    warnings = []
    if blank_pages:
        shown = ", ".join(map(str, blank_pages[:8])) + ("…" if len(blank_pages) > 8 else "")
        warnings.append(f"No text found on page(s) {shown} (scanned or image-only); those pages are not searchable.")
    return ParsedDocument(units, warnings)


# ─────────────────────────────── DOCX ───────────────────────────────────────
def _w_para_text(p) -> str:
    parts = []
    for node in p.iter():
        if node.tag == f"{NS_W}t":
            parts.append(node.text or "")
        elif node.tag in (f"{NS_W}tab", f"{NS_W}br"):
            parts.append(" ")
    return _clean("".join(parts))


def _heading_level(p) -> int:
    ps = p.find(f"{NS_W}pPr/{NS_W}pStyle")
    if ps is None:
        return 0
    val = (ps.get(f"{NS_W}val") or "").lower().replace(" ", "")
    if val == "title":
        return 1
    m = re.fullmatch(r"heading([1-9])", val)
    return int(m.group(1)) if m else 0


def parse_docx(data: bytes) -> ParsedDocument:
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        xml = z.read("word/document.xml")
        root = ET.fromstring(xml)
    except (zipfile.BadZipFile, KeyError, ET.ParseError):
        raise IngestError("This doesn't look like a valid .docx file. Re-save it from Word as .docx, or export to PDF.")
    body = root.find(f"{NS_W}body")
    if body is None:
        raise IngestError("This Word document has no readable body text.")
    sections: List[dict] = []
    cur = {"heading": "", "lines": []}

    def flush():
        nonlocal cur
        if cur["lines"] or cur["heading"]:
            sections.append(cur)
        cur = {"heading": "", "lines": []}

    for el in body:
        if el.tag == f"{NS_W}p":
            txt = _w_para_text(el)
            if not txt:
                continue
            lvl = _heading_level(el)
            if lvl and lvl <= 2:
                flush()
                cur["heading"] = txt
            else:
                cur["lines"].append(txt)
        elif el.tag == f"{NS_W}tbl":
            for tr in el.iter(f"{NS_W}tr"):
                cells = [" ".join(t for t in (_w_para_text(p) for p in tc.iter(f"{NS_W}p")) if t)
                         for tc in tr.findall(f"{NS_W}tc")]
                row = " | ".join(c for c in cells if c)
                if row:
                    cur["lines"].append(row)
    flush()
    # a heading-only section (e.g. the document title) is merged into the next one
    merged: List[dict] = []
    pending = ""
    for s in sections:
        if not s["lines"]:
            pending = (pending + " — " if pending else "") + s["heading"]
            continue
        if pending:
            s = {"heading": (pending + " — " + s["heading"]) if s["heading"] else pending, "lines": s["lines"]}
            pending = ""
        merged.append(s)
    if pending and merged:
        merged[-1]["lines"].append(pending)
    units = []
    for n, s in enumerate(merged, 1):
        text = "\n".join(([s["heading"]] if s["heading"] else []) + s["lines"]).strip()
        if text:
            units.append(Unit(n, f"Section {n}", s["heading"], text))
    if not units:
        raise IngestError("No text was found in this Word document.")
    return ParsedDocument(units)


# ─────────────────────────────── TXT / MD ───────────────────────────────────
def parse_text(data: bytes, markdown: bool = False) -> ParsedDocument:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1", errors="ignore")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise IngestError("The file contains no text.")
    units: List[Unit] = []
    heading_re = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
    if markdown and any(heading_re.match(l) for l in text.split("\n")):
        sec = {"heading": "", "lines": []}
        sections = []
        title_pending = ""
        for line in text.split("\n"):
            m = heading_re.match(line)
            if m and len(m.group(1)) <= 2:
                if sec["lines"]:
                    sections.append(sec)
                elif sec["heading"]:
                    title_pending = sec["heading"]
                sec = {"heading": m.group(2).strip(), "lines": []}
                if title_pending and len(m.group(1)) == 2:
                    title_pending = title_pending  # keep for context
            elif m:  # deeper headings stay inside the section as bold-ish lines
                sec["lines"].append(m.group(2).strip())
            elif line.strip():
                sec["lines"].append(line.strip())
        if sec["lines"] or sec["heading"]:
            sections.append(sec)
        for n, s in enumerate([s for s in sections if s["lines"]], 1):
            body = " ".join(s["lines"])
            full = (s["heading"] + "\n" if s["heading"] else "") + body
            units.append(Unit(n, f"Section {n}", s["heading"], full))
    else:
        paras = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
        paras = [p for p in paras if p]
        buf, words, n = [], 0, 1
        for p in paras:
            buf.append(p)
            words += len(p.split())
            if words >= TXT_UNIT_WORDS:
                units.append(Unit(n, f"Section {n}", "", "\n".join(buf)))
                buf, words, n = [], 0, n + 1
        if buf:
            units.append(Unit(n, f"Section {n}", "", "\n".join(buf)))
    if not units:
        raise IngestError("The file contains no text.")
    return ParsedDocument(units)


def parse_document(filename: str, data: bytes) -> ParsedDocument:
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if not data:
        raise IngestError("The file is empty (0 bytes). Check that the upload finished and the file isn't blank.")
    if ext == "pptx":
        return parse_pptx(data)
    if ext == "pdf":
        return parse_pdf(data)
    if ext == "docx":
        return parse_docx(data)
    if ext in ("txt", "md"):
        return parse_text(data, markdown=(ext == "md"))
    if ext == "ppt":
        raise IngestError("Old .ppt files aren't supported. Save the deck as .pptx (or PDF) and upload again.")
    if ext == "doc":
        raise IngestError("Old .doc files aren't supported. Save the document as .docx (or PDF) and upload again.")
    raise IngestError(f"Unsupported file type '.{ext}'. Upload PPTX, PDF, DOCX, TXT or MD files.")


# ─────────────────────────────── chunking ───────────────────────────────────
_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])|\n+")


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]


def split_text(text: str, max_words: int = MAX_CHUNK_WORDS, target: int = TARGET_CHUNK_WORDS,
               overlap: int = OVERLAP_WORDS) -> List[str]:
    """Sentence-aware splitting with word overlap so a fact near a boundary is whole in at least one chunk."""
    if len(text.split()) <= max_words:
        return [text.strip()]
    sents = []
    for s in _sentences(text):
        w = s.split()
        while len(w) > max_words:                       # pathological sentence: hard split
            sents.append(" ".join(w[:target]))
            w = w[target:]
        if w:
            sents.append(" ".join(w))
    chunks: List[List[str]] = []
    cur: List[str] = []
    cur_words = 0
    for s in sents:
        n = len(s.split())
        if cur and cur_words + n > target:
            chunks.append(cur)
            # carry the tail of the previous chunk (whole sentences, up to `overlap` words)
            carry, cw = [], 0
            for prev in reversed(cur):
                pw = len(prev.split())
                if cw + pw > overlap:
                    break
                carry.insert(0, prev)
                cw += pw
            cur, cur_words = carry, cw
        cur.append(s)
        cur_words += n
    if cur and (not chunks or cur != chunks[-1][-len(cur):]):
        chunks.append(cur)
    out = [" ".join(c) for c in chunks]
    # avoid a tiny trailing chunk that is entirely overlap
    if len(out) > 1 and len(out[-1].split()) < 8:
        out = out[:-1]
    return out


def chunk_units(units: List[Unit], max_words: int = MAX_CHUNK_WORDS, target: int = TARGET_CHUNK_WORDS,
                overlap: int = OVERLAP_WORDS) -> List[ChunkSpec]:
    out: List[ChunkSpec] = []
    for u in units:
        for sub, t in enumerate(split_text(u.text, max_words, target, overlap)):
            out.append(ChunkSpec(u.number, sub, u.label, u.heading, t))
    return out


def chunk_id(doc_id: str, unit: int, sub: int) -> str:
    """Stable passage id: unchanged by re-indexing."""
    return f"{doc_id}:{unit}:{sub}"
