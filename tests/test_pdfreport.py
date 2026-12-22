import zlib

from pheasant_nmr import pdfreport


def test_pdf_text_table_pages():
    rows = [[i, "Ala%d HB - Leu%d HD1" % (i, i + 3), "%.2f" % (i * 0.1)] for i in range(200)]
    pdf = pdfreport.build("Report α", [dict(kind="text", title="Summary", lines=["φ/ψ ≥ 0.8 Å"]), dict(kind="table", title="T", head=["#", "NOE", "max"], rows=rows)])
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    n = pdf.count(b"/Type /Page ")
    assert n >= 3                                                         # 200 rows over several pages
    streams = [zlib.decompress(pdf[pdf.index(b"stream\n", i) + 7:pdf.index(b"\nendstream", i)]) for i in [k for k in range(len(pdf)) if pdf.startswith(b"/FlateDecode", k)]]
    text = b"".join(streams)
    assert b"(phi/psi >= 0.8 A)" in text and text.count(b"(#    NOE") == n - 0 or text.count(b"NOE") >= n   # the header repeated on every table page


def _text(pdf):
    import re
    out = []
    for k in [m.start() for m in re.finditer(rb"/FlateDecode", pdf)]:
        out.append(zlib.decompress(pdf[pdf.index(b"stream\n", k) + 7:pdf.index(b"\nendstream", k)]))
    return b"\n".join(out)


def test_fold_header():
    assert pdfreport._fold("best_fit_posterior", 4) == ["best_fit_", "posterior"]
    assert pdfreport._fold("resnum", 3) == ["resnum"]                   # nothing to break at
    assert pdfreport._fold("p", 5) == ["p"]


def test_mono_lines_wrap_nothing_lost():
    long = "  peak lists: " + ", ".join("HNCA (job %d, %d peaks)" % (i, 100 + i) for i in range(20))
    lines = ["short line %d" % i for i in range(30)] + [long]
    out = pdfreport._mono_lines(lines)
    sizes = {s for s, _ in out}
    assert len(sizes) == 1 and 6.5 <= sizes.pop() <= 8.5
    room = int((pdfreport.PAGE_W - 2 * pdfreport.MARGIN) / (0.6 * out[0][0]))
    assert all(len(t) <= room for _, t in out)
    assert " ".join(t.strip() for _, t in out[30:]).split() == long.split()   # the long line is broken, every word kept, in order


def test_wide_table_in_blocks_every_cell_kept():
    head = ["res"] + ["column_%02d_name" % i for i in range(30)]
    rows = [[str(r)] + ["%8.3f" % (r + i / 1000) for i in range(30)] for r in range(5)]
    pdf = pdfreport.build("t", [dict(kind="table", title="wide", head=head, rows=rows)])
    t = _text(pdf)
    assert b"(continued: columns" in t
    for r in rows:
        for c in r[1:]:
            assert c.strip().encode() in t                                 # every value is printed (no column cut off by the page edge)


def test_mono_text_section():
    pdf = pdfreport.build("t", [dict(kind="text", title="Report", mono=True, lines=["a    b", "x" * 300])])
    t = _text(pdf)
    assert b"/F3" in t and t.count(b"x") >= 300
