"""A multi-page PDF report without extra packages (author; "for text, we can export text one").

Sections, in order: ``text`` (a heading and lines, Helvetica; ``mono``: Courier, for text with aligned columns), ``boxes`` (number boxes, three to a row, the value colored good / warn / bad), ``table`` (a heading, a header row and rows in Courier, broken over pages with the header repeated, the
columns as wide as their longest cell, the font made smaller for wide tables) and ``image`` (a heading and a JPEG figure scaled to the page width). The text is real
text (it can be searched and copied); the PDF standard fonts are used, so characters outside WinAnsi are replaced (Å -> A, ± kept, Greek letters spelled out)."""
from __future__ import annotations

import zlib
from typing import List

PAGE_W, PAGE_H = 595.0, 842.0          # A4 in points
MARGIN = 42.0
_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "φ": "phi", "ψ": "psi", "χ": "chi", "ω": "omega", "κ": "kappa", "σ": "sigma", "μ": "u",
          "Å": "A", "≥": ">=", "≤": "<=", "→": "->", "←": "<-", "–": "-", "—": "-", "−": "-", "’": "'", "‘": "'", "“": '"', "”": '"', "×": "x", "…": "..."}


def _enc(s: str) -> bytes:
    """a string for a PDF text object (WinAnsi; parentheses and backslashes escaped)"""
    s = "".join(_GREEK.get(c, c) for c in str(s))
    b = s.encode("cp1252", errors="replace")
    return b.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _width(s: str, size: float, mono: bool) -> float:
    return len(str(s)) * size * (0.6 if mono else 0.5)               # Courier is 0.6 em; Helvetica about 0.5 em on average


def _wrap(s: str, size: float, width: float) -> List[str]:
    out = []
    for para in str(s).split("\n"):
        words, line = para.split(" "), ""
        for w in words:
            t = (line + " " + w).strip()
            if _width(t, size, False) > width and line:
                out.append(line)
                line = w
            else:
                line = t
        out.append(line)
    return out


class _Doc:
    def __init__(self, title: str):
        self.title = title
        self.pages: List[dict] = []
        self.images: List[tuple] = []
        self._new()

    def _new(self):
        self.ops: List[bytes] = []
        self.imgs: List[int] = []
        self.pages.append(dict(ops=self.ops, imgs=self.imgs))
        self.y = PAGE_H - MARGIN
        self._footer()

    def _footer(self):
        n = len(self.pages)
        self.ops.append(b"BT /F1 8 Tf %.1f %.1f Td (%s) Tj ET" % (MARGIN, 22.0, _enc("%s - page %d" % (self.title, n))))

    def need(self, h: float):
        if self.y - h < MARGIN:
            self._new()

    def text(self, s: str, size: float = 10, bold: bool = False, mono: bool = False, gap: float = 0.0):
        font = b"/F3" if mono else (b"/F2" if bold else b"/F1")
        for line in ([s] if mono else _wrap(s, size, PAGE_W - 2 * MARGIN)):
            self.need(size * 1.35)
            self.y -= size * 1.35
            self.ops.append(b"BT %s %.1f Tf %.1f %.1f Td (%s) Tj ET" % (font, size, MARGIN, self.y, _enc(line)))
        self.y -= gap

    def table(self, head: List[str], rows: List[list], keep: int = 1):
        """Courier table, broken over pages with its header. a header name longer than its column's values is folded onto two lines (at "_" or a space);
        a table still wider than the page at 5 pt is cut into column blocks, one after the other, each repeating the first ``keep`` columns (nothing is cut off)."""
        cols = len(head)
        data_w = [max([len(str(r[i])) if i < len(r) else 0 for r in rows] + [1]) for i in range(cols)]
        heads = [_fold(str(h), data_w[i]) for i, h in enumerate(head)]
        w = [max(data_w[i], max(len(x) for x in heads[i])) for i in range(cols)]
        room = int((PAGE_W - 2 * MARGIN) / (0.6 * 5.0))
        k = min(keep, cols)
        blocks, cur = [], list(range(k))
        for i in range(k, cols):
            if len(cur) > k and sum(w[j] + 2 for j in cur + [i]) - 2 > room:      # this column would not fit: a new block (with the first k columns again)
                blocks.append(cur)
                cur = list(range(k))
            cur.append(i)
        blocks.append(cur)
        for bi, blk in enumerate(blocks):
            if bi:
                self.need(30)
                self.text("(continued: columns %d-%d of %d)" % (blk[min(k, len(blk) - 1)] + 1, blk[-1] + 1, cols), 8.5)
            chars = sum(w[j] for j in blk) + 2 * (len(blk) - 1)
            size = max(5.0, min(8.5, (PAGE_W - 2 * MARGIN) / (0.6 * max(chars, 1))))
            fmt = lambda r: "  ".join(str(r[j] if j < len(r) else "").ljust(w[j]) for j in blk).rstrip()
            hl = [[(heads[j][k] if k < len(heads[j]) else "") for j in range(cols)] for k in range(max(len(heads[j]) for j in blk))]
            rule = "-" * min(chars, int((PAGE_W - 2 * MARGIN) / (0.6 * size)))
            def header():
                for h in hl:
                    self.text(fmt(h), size, mono=True)
                self.text(rule, size, mono=True)
            self.need(size * 1.35 * (len(hl) + 2))
            header()
            for r in rows:
                if self.y - size * 1.35 < MARGIN:
                    self._new()
                    header()
                self.text(fmt(r), size, mono=True)
            self.y -= 6

    def boxes(self, items: List[dict], per_row: int = 3):
        """number boxes: dict(label, value, sub, color = good | warn | bad | None), ``per_row`` to a row"""
        col = {"good": (0.10, 0.50, 0.22), "warn": (0.63, 0.36, 0.0), "bad": (0.82, 0.14, 0.18)}
        gap, h = 8.0, 80.0                                              # larger, darker small print
        bw = (PAGE_W - 2 * MARGIN - gap * (per_row - 1)) / per_row
        for i0 in range(0, len(items), per_row):
            self.need(h + gap)
            top = self.y
            for j, it in enumerate(items[i0:i0 + per_row]):
                x = MARGIN + j * (bw + gap)
                r, g, b = col.get(it.get("color") or "", (0.55, 0.58, 0.62))
                self.ops.append(b"q %.2f %.2f %.2f RG 1.2 w %.1f %.1f %.1f %.1f re S Q" % (r, g, b, x, top - h, bw, h))
                self.ops.append(b"BT /F2 9.5 Tf 0.13 0.16 0.21 rg %.1f %.1f Td (%s) Tj ET" % (x + 7, top - 15, _enc(it.get("label", ""))))
                vr, vg, vb = col.get(it.get("color") or "", (0.11, 0.14, 0.19))
                self.ops.append(b"BT /F2 18 Tf %.2f %.2f %.2f rg %.1f %.1f Td (%s) Tj ET" % (vr, vg, vb, x + 7, top - 38, _enc(it.get("value", ""))))
                for k, line in enumerate(_wrap(it.get("sub", ""), 9.0, bw - 14)[:3]):
                    self.ops.append(b"BT /F1 9 Tf 0.13 0.16 0.21 rg %.1f %.1f Td (%s) Tj ET" % (x + 7, top - 52 - 10.5 * k, _enc(line)))
            self.y = top - h - gap

    def image(self, jpeg: bytes, wpx: int, hpx: int, frac: float = 1.0):
        aw = (PAGE_W - 2 * MARGIN) * max(0.05, min(1.0, frac))              # frac: the share of the page width (the shorter last piece of a figure along the sequence)
        ah = PAGE_H - 2 * MARGIN - 30
        sc = min(aw / max(wpx, 1), ah / max(hpx, 1))
        w, h = wpx * sc, hpx * sc
        self.need(h + 4)
        self.y -= h
        self.images.append((jpeg, wpx, hpx))
        k = len(self.images)
        self.imgs.append(k)
        self.ops.append(b"q %.2f 0 0 %.2f %.2f %.2f cm /Im%d Do Q" % (w, h, MARGIN, self.y, k))
        self.y -= 8

    def bytes(self) -> bytes:
        objs: List[bytes] = []
        add = lambda b: objs.append(b) or len(objs)
        fonts = [add(b"<< /Type /Font /Subtype /Type1 /BaseFont /%s /Encoding /WinAnsiEncoding >>" % f) for f in (b"Helvetica", b"Helvetica-Bold", b"Courier")]
        imgs = []
        for jp, wpx, hpx in self.images:
            imgs.append(add(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length %d >>\nstream\n"
                            % (wpx, hpx, len(jp)) + jp + b"\nendstream"))
        pages_id = len(objs) + 1 + 2 * len(self.pages)                 # the Pages object comes after every page and content object
        kids = []
        for p in self.pages:
            data = zlib.compress(b"\n".join(p["ops"]))
            c = add(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream")
            xo = b" ".join(b"/Im%d %d 0 R" % (k, imgs[k - 1]) for k in p["imgs"])
            kids.append(add(b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %.0f %.0f] /Contents %d 0 R /Resources << /Font << /F1 %d 0 R /F2 %d 0 R /F3 %d 0 R >>%s >> >>"
                            % (pages_id, PAGE_W, PAGE_H, c, fonts[0], fonts[1], fonts[2], (b" /XObject << " + xo + b" >>") if xo else b"")))
        assert add(b"<< /Type /Pages /Kids [%s] /Count %d >>" % (b" ".join(b"%d 0 R" % k for k in kids), len(kids))) == pages_id
        cat = add(b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id)
        info = add(b"<< /Title (%s) /Producer (Pheasant NMR) >>" % _enc(self.title))
        out, offs = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
        for i, o in enumerate(objs, 1):
            offs.append(len(out))
            out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
        x = len(out)
        out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offs)
        out += b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, cat, info, x)
        return bytes(out)


def _fold(name: str, width: int) -> List[str]:
    """a header name on one line, or on two when it is longer than ``width`` and has a "_" or space to break at (the break nearest the middle)"""
    if len(name) <= max(width, 1):
        return [name]
    cuts = [i for i, c in enumerate(name) if c in "_ " and 0 < i < len(name) - 1]
    if not cuts:
        return [name]
    i = min(cuts, key=lambda k: abs(k - len(name) / 2))
    return [name[:i + 1] if name[i] == "_" else name[:i], name[i + 1:]]


def _mono_lines(lines: List[str], lo: float = 6.5, hi: float = 8.5) -> List[tuple]:
    """[(size, line)]: one size for the block, the one at which 90 % of the lines fit the page width (6.5 to 8.5 pt); a longer line is broken at spaces, the rest indented
    under its first word (nothing is cut off at the page edge)"""
    width = PAGE_W - 2 * MARGIN
    lens = sorted(len(x.rstrip()) for x in lines) or [1]
    size = max(lo, min(hi, width / (0.6 * max(lens[int(0.9 * (len(lens) - 1))], 1))))
    room = max(20, int(width / (0.6 * size)))
    out = []
    for ln in lines:
        ln = ln.rstrip()
        if len(ln) <= room:
            out.append((size, ln))
            continue
        ind = " " * min(len(ln) - len(ln.lstrip()) + 4, room // 3)
        cur = ln
        while len(cur) > room:
            cut = cur.rfind(" ", len(ind) + 1, room)
            cut = cut if cut > len(ind) else room
            out.append((size, cur[:cut]))
            cur = ind + cur[cut:].lstrip()
        out.append((size, cur))
    return out


def build(title: str, sections: List[dict]) -> bytes:
    """``sections``: dict(kind="text", title, lines) | dict(kind="methods", title, sections [dict(title, lines)]; "EQ " lines in Courier) | dict(kind="boxes", title, items [dict(label, value, sub, color)]) | dict(kind="table", title, head, rows, note) | dict(kind="image", title, jpeg (bytes), w, h, note, page); a figure
    follows on the same page when it fits (``page``: start a new page)"""
    D = _Doc(title)
    D.text(title, 15, bold=True, gap=6)
    for s in sections:
        k = s.get("kind")
        if k == "image" and s.get("page"):                              # a figure that should start its own page
            D._new()
        if k == "image" and s.get("jpeg"):                               # the heading, the figure and the start of its note stay together
            aw, ah = PAGE_W - 2 * MARGIN, PAGE_H - 2 * MARGIN - 30
            aw *= max(0.05, min(1.0, float(s.get("frac") or 1.0)))
            D.need(min(ah, float(s["h"]) * min(aw / max(float(s["w"]), 1), ah / max(float(s["h"]), 1))) + 50)
        if s.get("title"):
            D.need(40)
            D.text(s["title"], 12, bold=True, gap=3)
        if k == "text" and s.get("mono"):                                 # a text report with aligned columns (CNNShift / SpinWeave reports) in Courier
            for ln in _mono_lines([str(x) for x in s.get("lines") or []]):
                D.text(ln[1], ln[0], mono=True)
        elif k == "text":
            for ln in s.get("lines") or []:
                D.text(ln, 9.5)
        elif k == "methods":                                            # equations and references: sub-headings, equations ("EQ " lines) in Courier
            for sub in s.get("sections") or []:
                D.need(30)
                D.text(sub.get("title", ""), 10.5, bold=True, gap=1)
                for ln in sub.get("lines") or []:
                    if str(ln).startswith("EQ "):
                        t = "    " + str(ln)[3:]
                        D.text(t, max(6.0, min(8.5, (PAGE_W - 2 * MARGIN) / (0.6 * max(len(t), 1)))), mono=True)
                    else:
                        D.text(ln, 9.5)
                D.y -= 4
        elif k == "table":
            D.table([str(h) for h in s.get("head") or []], [[str(c) for c in r] for r in s.get("rows") or []])
        elif k == "boxes":
            D.boxes(s.get("items") or [], int(s.get("per_row") or 3))
        elif k == "image" and s.get("jpeg"):
            D.image(s["jpeg"], int(s["w"]), int(s["h"]), float(s.get("frac") or 1.0))
        if s.get("note"):
            D.text(s["note"], 9.5)
        D.y -= 8
    return D.bytes()
