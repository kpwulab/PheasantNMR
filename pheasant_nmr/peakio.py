"""Converters between the Pheasant NMR peak table (``peaktable.py``) and the files other programs read and write.

* ``poky``  Sparky / POKY ``.list`` (read and write; 2D, 3D and 4D)
* ``csv``   a CSV table (read and write; the columns are documented in ``write_csv``)
* ``nef``   NEF, the NMR Exchange Format, version 1.1: the molecular system (sequence), the chemical shift list and one spectrum with its peaks
* ``star``  the assigned chemical shift table of BMRB's NMR-STAR (the ``_Atom_chem_shift`` loop; chemical shifts, not peaks)
* ``json``  the Pheasant NMR peak table itself

``read(text, fmt, dims)`` returns ``(table, warnings, fmt)`` and ``write(table, fmt)`` returns ``(text, warnings)``. Every converter says what it could not do
in the warnings; nothing is dropped silently. NEF / NMR-STAR details come from the NEF specification v1.1 (``specification/v1_1`` of github.com/NMRExchangeFormat/NEF)
and BMRB's chemical shift file help; they have been checked against nothing but Pheasant NMR's own reader here.
"""
from __future__ import annotations

import csv
import io
import json
import re
import uuid

from . import peaktable as pt
from . import star
from .peaklist import parse_peaklist

FORMATS = {
    "json": dict(label="Pheasant NMR peak table (JSON)", ext=".json"),
    "poky": dict(label="Sparky / POKY list (.list; 2D, 3D, 4D)", ext=".list"),
    "csv": dict(label="CSV table", ext=".csv"),
    "nef": dict(label="NEF (NMR Exchange Format 1.1)", ext=".nef"),
    "star": dict(label="BMRB NMR-STAR assigned chemical shifts", ext=".str"),
}
DEFAULT_DIMS = [dict(axis="1H"), dict(axis="15N")]


def detect(text: str, name: str = "") -> str:
    head = text.lstrip()[:2000]
    low = name.lower()
    if head.startswith("{") and "pheasant-peaks" in head:
        return "json"
    if re.search(r"^data_nef", text, re.M | re.I) or "_nef_" in text[:20000]:
        return "nef"
    if "_Atom_chem_shift." in text:
        return "star"
    first = next((ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")), "")
    if re.match(r"\s*Assignment\b", first, re.I) and "," not in first and "\t" not in first:
        return "poky"
    if low.endswith((".nef",)):
        return "nef"
    if low.endswith((".str", ".star")):
        return "star"
    return "csv"


def _dims(dims):
    return [dict(axis=d.get("axis"), sf_mhz=d.get("sf_mhz")) for d in (dims or DEFAULT_DIMS)]


def read(text: str, fmt: str = None, dims=None, name: str = "", spectrum: str = None):
    fmt = fmt or detect(text, name)
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}")
    fn = dict(json=read_json, poky=read_poky, csv=read_csv, nef=read_nef, star=read_star)[fmt]
    table, warn = fn(text, _dims(dims), spectrum) if fmt == "nef" else fn(text, _dims(dims))
    table["spectrum"]["name"] = table["spectrum"].get("name") or name
    return table, warn, fmt


def write(table: dict, fmt: str):
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}")
    return dict(json=write_json, poky=write_poky, csv=write_csv, nef=write_nef, star=write_star)[fmt](table)


def convert(text: str, src: str, dst: str, dims=None, name: str = ""):
    """File text in one format to file text in another: (text, warnings, source format)."""
    table, w1, fmt = read(text, src, dims, name)
    out, w2 = write(table, dst)
    return out, w1 + w2, fmt


# ================================================================ json
def read_json(text, dims):
    t = json.loads(text)
    w = pt.validate(t)
    if w:
        raise ValueError("; ".join(w[:3]))
    return t, []


def write_json(table):
    return json.dumps(table, indent=1) + "\n", []


# ================================================================ Sparky / POKY
def _read_poky_nd(text, dims):
    """A Sparky / POKY 3D list: ``Assignment w1 w2 w3 Data Height [Volume]``. The table keeps the direct dimension first, so w1 (the first axis of the spectrum, the slowest) is the last
    position of a peak and w3 (the direct dimension) the first."""
    nd = len(dims)
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    head = next((ln for ln in lines if re.match(r"\s*Assignment\b", ln, re.I)), None)
    if head is None:
        raise ValueError("no header line (Assignment w1 w2 w3 ...) found in the list")
    names = re.split(r"\s{2,}", head.strip())
    need = [f"w{k}" for k in range(1, nd + 1)]
    if not all(n in names for n in need):
        raise ValueError("the list has the columns %s, a %dD table needs %s" % (", ".join(n for n in names if re.fullmatch(r"w\d", n)) or "none of w1, w2, ...", nd, ", ".join(need)))
    w = []
    if "w%d" % (nd + 1) in names:
        w.append("the list has more dimensions than the table: the extra ones are not read")
    t = pt.new_table(dims=dims)
    num = re.compile(r"^[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?$")
    for ln in lines[lines.index(head) + 1:]:
        tok = ln.split()
        if len(tok) < 1 + nd:
            continue
        row = {names[i + 1]: float(v) for i, v in enumerate(tok[1:]) if i + 1 < len(names) and num.match(v)}
        if not all(n in row for n in need):
            continue
        h = next((v for k, v in row.items() if "height" in k.lower()), None)
        vol = next((v for k, v in row.items() if "volume" in k.lower()), None)
        label = None if set(tok[0]) <= set("?-") else tok[0]
        q = pt.new_peak(len(t["peaks"]) + 1, [row[f"w{nd - j}"] for j in range(nd)], height=h, label=label)
        q["volume"] = vol
        t["peaks"].append(q)
    if not t["peaks"]:
        w.append("no peaks found")
    return t, w


def read_poky(text, dims):
    if len(dims) in (3, 4):
        return _read_poky_nd(text, dims)
    if len(dims) != 2:
        raise ValueError("a Sparky / POKY list is read as a 2D, 3D or 4D list (this table has %d dimensions)" % len(dims))
    w = []
    head = next((ln for ln in text.splitlines() if re.match(r"\s*Assignment\b", ln, re.I)), "")
    if re.search(r"\bw3\b", head):
        w.append("the list has a third dimension (w3): only w1 and w2 are read")
    t = pt.new_table(dims=dims)
    for i, p in enumerate(parse_peaklist(text), 1):
        q = pt.new_peak(i, [p["w2"], p["w1"]], height=p.get("height"), label=None if p["assign"] in ("?-?", "?") else p["assign"])
        q["volume"] = p.get("volume")
        t["peaks"].append(q)
    if not t["peaks"]:
        w.append("no peaks found")
    return t, w


def _poky_label(table, p):
    """The assignment as Sparky / POKY writes it: one part for each axis, w1 first (``M1N-H``, ``M1N-M1CA-M1H``); ? where nothing is known."""
    nd = len(table["dims"])
    a = p.get("assignment") or {}
    if nd == 2:
        return pt.label_of(a)
    lab = a.get("label")
    if lab and lab.count("-") == nd - 1:
        return lab
    if not pt.is_assigned(a):
        return "-".join("?" * nd)
    aa = pt.AA1.get(a.get("resname") or "", "")
    atoms = a.get("atoms") or {}
    axes = [table["dims"][nd - 1 - k].get("axis") for k in range(nd)]                     # w1 ... wn
    return "-".join(f"{aa}{a['resn']}{atoms[ax]}" if atoms.get(ax) else "?" for ax in axes)


def write_poky(table):
    nd = len(table["dims"])
    if nd not in (2, 3, 4):
        raise ValueError("a Sparky / POKY list is written for 2D, 3D and 4D tables (this one has %d dimensions)" % nd)
    vol = any(p.get("volume") is not None for p in table["peaks"])
    lines = ["      Assignment" + "".join(f" {'w%d' % k:>10s}" for k in range(1, nd + 1)) + "   Data Height" + ("      Volume" if vol else ""), ""]
    for p in table["peaks"]:
        h = p.get("height") or 0
        pos = "".join(f" {(p['pos'][nd - k].get('ppm') or 0.0):10.3f}" for k in range(1, nd + 1))      # w1 = the last position of the table (the slowest axis), w_nd = the direct dimension
        lines.append(f"{_poky_label(table, p):>16s}{pos} {h:12.4g}" + (f" {p.get('volume') or 0:11.4g}" if vol else ""))
    w = ["axis order: " + ", ".join(f"w{k} = {table['dims'][nd - k].get('axis')}" for k in range(1, nd + 1))]
    return "\n".join(lines) + "\n", w


# ================================================================ CSV
def write_csv(table):
    """Columns: id, label, chain, resn, resname; for every dimension ppm_<axis>, atom_<axis>; height, height_err, volume, notes, lw_hz_<axis>. Only the peaks: what the analyses
    found (rates, J, Kd, CSP, ratios) is in the analysis table (``results.py``)."""
    axes = [d.get("axis") for d in table["dims"]]
    if len(set(axes)) < len(axes):                                         # a 4D NOESY has two 1H (and NN / CC two heavy) axes: F<n> keeps them apart (F1 = the last of the table)
        axes = [f"{a}_F{len(axes) - k}" for k, a in enumerate(axes)]
    head = ["id", "label", "chain", "resn", "resname"] + [f"ppm_{a}" for a in axes] + [f"atom_{a}" for a in axes] + \
           ["height", "height_err", "volume", "notes"] + [f"lw_hz_{a}" for a in axes]
    buf = io.StringIO()
    wr = csv.writer(buf, lineterminator="\n")
    wr.writerow(head)
    for p in table["peaks"]:
        a = p.get("assignment") or {}
        wr.writerow([p["id"], pt.label_of(a) if pt.is_assigned(a) else "", a.get("chain") or "", a.get("resn") if a.get("resn") is not None else "", a.get("resname") or ""]
                    + [("" if x["ppm"] is None else f"{x['ppm']:.5f}") for x in p["pos"]] + [(a.get("atoms") or {}).get(ax, "") for ax in axes]
                    + [p.get("height") if p.get("height") is not None else "", p.get("height_err") if p.get("height_err") is not None else "",
                       p.get("volume") if p.get("volume") is not None else "", p.get("notes") or ""]
                    + [("" if x.get("lw_hz") is None else x["lw_hz"]) for x in p["pos"]])
    return buf.getvalue(), []


def read_csv(text, dims):
    first = next((ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")), "")
    sep = "\t" if "\t" in first else ","
    rows = list(csv.DictReader(io.StringIO("\n".join(ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#"))), delimiter=sep))
    cols = rows[0].keys() if rows else []
    axes = [d["axis"] for d in dims]
    own = all(f"ppm_{a}" in cols for a in axes)
    if not own:                                                       # a plain table: the flexible reader of peak lists (w1 / w2, 15N / 1H, N / H ...)
        t, w = read_poky(text, dims) if len(dims) == 2 else (None, None)
        if t is None:
            raise ValueError("a CSV without ppm_<axis> columns can only be read as a 2D 1H / 15N list")
        return t, w
    t = pt.new_table(dims=dims)
    num = lambda v: float(v) if v not in (None, "") else None
    for i, r in enumerate(rows, 1):
        q = pt.new_peak(int(r["id"]) if str(r.get("id", "")).isdigit() else i, [float(r[f"ppm_{a}"]) for a in axes], height=num(r.get("height")), label=r.get("label") or None)
        a = q["assignment"]
        if r.get("chain"):
            a["chain"] = r["chain"]
        if r.get("resn", "") != "":
            a["resn"] = int(float(r["resn"]))
        if r.get("resname"):
            a["resname"] = pt.resname3(r["resname"])
        for ax in axes:
            if r.get(f"atom_{ax}"):
                a["atoms"][ax] = r[f"atom_{ax}"]
        q.update(height_err=num(r.get("height_err")), volume=num(r.get("volume")), notes=r.get("notes") or "")
        for i, ax in enumerate(axes):
            if num(r.get(f"lw_hz_{ax}")):
                q["pos"][i]["lw_hz"] = num(r[f"lw_hz_{ax}"])
        q["origin"] = dict(kind="imported", format="csv")
        t["peaks"].append(q)
    return t, ["the fit columns of an older CSV (R, T, Kd) are not read: results belong in the analysis table"] if "R_per_s" in cols else []


# ================================================================ NEF
def _safe(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_") or "x"


def _seq_code(r):
    return str(r)


def write_nef(table):
    from . import __version__
    warn = []
    dims = table["dims"]
    nd = len(dims)
    job = _safe(table.get("job") or table.get("spectrum", {}).get("name") or "pheasant")
    seq, w = pt.derive_sequence(table)
    warn += w
    shifts = pt.derive_shifts(table)
    if not seq:
        warn.append("there is no sequence (no assigned residue with a name): NEF needs a molecular system, the file is written without sequence rows and will not be accepted by a strict reader")
    if not shifts:
        warn.append("there are no chemical shifts (no assigned peak): the chemical shift list is empty; NEF accepts that, an archive does not")
    out = [f"data_nef_{job}", ""]
    out += ["save_nef_nmr_meta_data"] + star.tag_lines("_nef_nmr_meta_data.", dict(
        sf_category="nef_nmr_meta_data", sf_framecode="nef_nmr_meta_data", format_name="nmr_exchange_format", format_version="1.1", program_name="PheasantNMR",
        program_version=__version__, creation_date=pt.now(), uuid=str(uuid.uuid4()))) + ["save_", ""]
    out += ["save_nef_molecular_system"] + star.tag_lines("_nef_molecular_system.", dict(sf_category="nef_molecular_system", sf_framecode="nef_molecular_system"))
    rows = []
    for i, r in enumerate(seq, 1):
        same = [x for x in seq if x["chain"] == r["chain"]]
        link = "single" if len(same) == 1 else "start" if r is same[0] else "end" if r is same[-1] else "middle"
        rows.append([i, r["chain"], _seq_code(r["resn"]), r["resname"], link, None, None])
    out += star.loop_lines("_nef_sequence.", ["index", "chain_code", "sequence_code", "residue_name", "linking", "residue_variant", "cis_peptide"], rows) + ["save_", ""]
    out += ["save_nef_chemical_shift_list_1"] + star.tag_lines("_nef_chemical_shift_list.", dict(sf_category="nef_chemical_shift_list", sf_framecode="nef_chemical_shift_list_1"))
    out += star.loop_lines("_nef_chemical_shift.", ["chain_code", "sequence_code", "residue_name", "atom_name", "value", "value_uncertainty", "element", "isotope_number"],
                           [[s["chain"], _seq_code(s["resn"]), s["resname"], s["atom"], round(s["value"], 4), None if s.get("err") is None else round(s["err"], 4), None, None]
                            for s in shifts]) + ["save_", ""]
    sp = f"nef_nmr_spectrum_{job}"
    tags = dict(sf_category="nef_nmr_spectrum", sf_framecode=sp, num_dimensions=nd, chemical_shift_list="nef_chemical_shift_list_1")
    exp = (table.get("spectrum") or {}).get("experiment")
    if exp:
        tags["experiment_type"] = exp
    out += [f"save_{sp}"] + star.tag_lines("_nef_nmr_spectrum.", tags)
    out += star.loop_lines("_nef_spectrum_dimension.", ["dimension_id", "axis_unit", "axis_code", "spectrometer_frequency", "spectral_width", "value_first_point", "folding",
                                                       "absolute_peak_positions", "is_acquisition"],
                           [[i + 1, "ppm", d.get("axis"), d.get("sf_mhz"), None, None, "none", True, (True if i == 0 and nd > 1 else None)] for i, d in enumerate(dims)])
    axes = [d.get("axis") for d in dims]
    if nd == 2 and set(axes) == {"1H", "15N"}:
        out += star.loop_lines("_nef_spectrum_dimension_transfer.", ["dimension_1", "dimension_2", "transfer_type", "is_indirect"], [[1, 2, "onebond", None]])
    cols = ["index", "peak_id", "volume", "volume_uncertainty", "height", "height_uncertainty"]
    for i in range(1, nd + 1):
        cols += [f"position_{i}", f"position_uncertainty_{i}"]
    for i in range(1, nd + 1):
        cols += [f"chain_code_{i}", f"sequence_code_{i}", f"residue_name_{i}", f"atom_name_{i}"]
    prow = []
    for n, p in enumerate(table["peaks"], 1):
        a = p.get("assignment") or {}
        r = [n, p["id"], p.get("volume"), p.get("volume_err"), p.get("height"), p.get("height_err")]
        for x in p["pos"]:
            r += [None if x["ppm"] is None else round(x["ppm"], 5), x.get("err")]
        for ax in axes:
            atom = (a.get("atoms") or {}).get(ax)
            r += [a.get("chain") or "A", _seq_code(a["resn"]), a.get("resname"), atom] if (pt.is_assigned(a) and atom) else [None] * 4
        prow.append(r)
    out += star.loop_lines("_nef_peak.", cols, prow)
    out += ["save_", ""]
    if not prow:
        warn.append("there are no peaks")
    return "\n".join(out) + "\n", warn


def _intish(v):
    m = re.match(r"\s*(\d+)", str(v))
    return int(m.group(1)) if m else None


def read_nef(text, dims, spectrum=None):
    blocks = star.parse(text)
    if not blocks:
        raise ValueError("no data block: this is not a NEF file")
    warn = []
    t = pt.new_table(dims=dims)
    t["job"] = blocks[0]["name"].replace("nef_", "", 1)
    for f in star.frames_of(blocks, "nef_molecular_system"):
        lp = star.loop_of(f, "_nef_sequence.")
        if lp:
            t["sequence"] = [dict(chain=r["chain_code"], resn=_intish(r["sequence_code"]), resname=r["residue_name"]) for r in star.rows_as_dicts(lp)]
        break
    for f in star.frames_of(blocks, "nef_chemical_shift_list"):
        lp = star.loop_of(f, "_nef_chemical_shift.")
        if lp:
            for r in star.rows_as_dicts(lp):
                v = star.num(r.get("value"))
                if v is not None:
                    t["shifts"].append(dict(chain=r["chain_code"], resn=_intish(r["sequence_code"]), resname=r["residue_name"], atom=r["atom_name"], value=v,
                                            err=star.num(r.get("value_uncertainty")), element=None if star.null(r.get("element")) else r["element"], isotope=None, n=1))
        break
    spectra = star.frames_of(blocks, "nef_nmr_spectrum")
    if not spectra:
        warn.append("the file has no spectrum (no peaks); %d chemical shifts were read" % len(t["shifts"]))
        return t, warn
    names = [s["name"] for s in spectra]
    sp = next((s for s in spectra if s["name"] == spectrum), spectra[0])
    if len(spectra) > 1:
        warn.append(f"the file has {len(spectra)} spectra ({', '.join(names)}): {sp['name']} was read")
    dl = star.loop_of(sp, "_nef_spectrum_dimension.")
    drows = star.rows_as_dicts(dl) if dl else []
    t["dims"] = [dict(axis=r.get("axis_code"), sf_mhz=star.num(r.get("spectrometer_frequency"))) for r in drows] or t["dims"]
    units = [str(r.get("axis_unit", "ppm")).lower() for r in drows] or ["ppm"] * len(t["dims"])
    t["spectrum"] = dict(name=sp["name"], experiment=next((v for k, v in sp["tags"].items() if k.endswith(".experiment_type")), "") or "")
    pl = star.loop_of(sp, "_nef_peak.")
    if not pl:
        warn.append("the spectrum has no peak loop")
        return t, warn
    nd = len(t["dims"])
    differ = 0
    for r in star.rows_as_dicts(pl):
        pos, ok = [], True
        for i in range(1, nd + 1):
            v = star.num(r.get(f"position_{i}"))
            if v is not None and units[i - 1] == "hz":
                sf = t["dims"][i - 1].get("sf_mhz")
                v = v / sf if sf else None
            elif v is not None and units[i - 1] != "ppm":
                v = None
            ok = ok and v is not None
            pos.append(v)
        if not ok:
            warn.append(f"peak {r.get('peak_id') or r.get('index')}: a position is not in ppm (or Hz with a spectrometer frequency): left out")
            continue
        q = pt.new_peak(int(r["peak_id"]) if str(r.get("peak_id", "")).isdigit() else len(t["peaks"]) + 1, pos, height=star.num(r.get("height")))
        for i in range(nd):
            q["pos"][i]["err"] = star.num(r.get(f"position_uncertainty_{i + 1}"))
        q.update(height_err=star.num(r.get("height_uncertainty")), volume=star.num(r.get("volume")), volume_err=star.num(r.get("volume_uncertainty")))
        a, first = q["assignment"], None
        for i in range(1, nd + 1):
            if star.null(r.get(f"sequence_code_{i}")):
                continue
            resn, resname, atom = _intish(r[f"sequence_code_{i}"]), r.get(f"residue_name_{i}"), r.get(f"atom_name_{i}")
            if first is None:
                first = (resn, resname)
                a.update(chain=None if star.null(r.get(f"chain_code_{i}")) else r[f"chain_code_{i}"], resn=resn, resname=None if star.null(resname) else resname.upper())
            elif (resn, resname) != first:
                differ += 1
            if not star.null(atom):
                a["atoms"][t["dims"][i - 1].get("axis")] = atom
        q["origin"] = dict(kind="imported", format="nef")
        t["peaks"].append(q)
    if differ:
        warn.append(f"{differ} assignments of dimensions point to a residue other than the first dimension's (NOESY-type peaks): only the first dimension's residue is kept")
    return t, warn


# ================================================================ BMRB NMR-STAR assigned chemical shifts
_STAR_COLS = ["ID", "Entity_assembly_ID", "Comp_index_ID", "Comp_ID", "Atom_ID", "Atom_type", "Atom_isotope_number", "Val", "Val_err", "Assign_fig_of_merit", "Ambiguity_code"]


def _chain_id(c):
    return (ord(str(c).upper()[0]) - 64) if c and str(c)[0].isalpha() else 1


def write_star(table):
    shifts = pt.derive_shifts(table)
    warn = []
    if not shifts:
        warn.append("there are no assigned atoms: the table is empty")
    rows = [[i, _chain_id(s["chain"]), s["resn"], s["resname"], s["atom"], s.get("element") or s["atom"][0], s.get("isotope"), round(s["value"], 3),
             round(s["err"], 3) if s.get("err") is not None else (0.02 if s.get("element") == "H" else 0.3), None, 1] for i, s in enumerate(shifts, 1)]
    ex = table.get("experimental") or {}
    cond = [f"#   {lab}: {ex[k]}" for k, lab in (("sample", "sample"), ("construct", "construct"), ("labelling", "labelling"), ("protein_uM", "protein (uM)"), ("ligand", "ligand"),
                                                 ("ligand_uM", "ligand (uM)"), ("buffer", "buffer"), ("ph", "pH"), ("salt", "salt"), ("temperature_K", "temperature (K)"),
                                                 ("reference", "referencing")) if ex.get(k) not in (None, "")]
    head = ["# NMR-STAR assigned chemical shifts, written by Pheasant NMR (job %s)" % (table.get("job") or "")] + (["# sample and conditions as typed by the user (comments: not part of the loop):"] + cond if cond else []) + [
            "# the chemical shift loop of BMRB's chemical shift file; a BMRB entry needs more (entities, experiments, shift references): use BMRB's deposition tools",
            "# Val_err: the spread over the peaks of the atom, else the BMRB example values (0.02 for 1H, 0.30 for 13C / 15N); Ambiguity_code 1 = unique", ""]
    warn.append("an atom that is on one peak only gets the BMRB example uncertainty (0.02 ppm for 1H, 0.30 for 13C / 15N), not a measured one")
    return "\n".join(head + star.loop_lines("_Atom_chem_shift.", _STAR_COLS, rows, indent="")) + "\n", warn


def read_star(text, dims):
    blocks = star.parse(text)
    t = pt.new_table(dims=dims)
    for b in blocks:
        for f in b["frames"]:
            lp = star.loop_of(f, "_Atom_chem_shift.")
            if not lp:
                continue
            for r in star.rows_as_dicts(lp):
                v = star.num(r.get("Val"))
                if v is None:
                    continue
                cid = r.get("Entity_assembly_ID") or r.get("Entity_ID") or "1"
                chain = chr(64 + int(cid)) if str(cid).isdigit() and 0 < int(cid) < 27 else str(cid)
                t["shifts"].append(dict(chain=chain, resn=_intish(r.get("Comp_index_ID")), resname=r.get("Comp_ID"), atom=r.get("Atom_ID"), value=v, err=star.num(r.get("Val_err")),
                                        element=None if star.null(r.get("Atom_type")) else r["Atom_type"], isotope=_intish(r.get("Atom_isotope_number")) if not star.null(r.get("Atom_isotope_number")) else None, n=1))
    if not t["shifts"]:
        raise ValueError("no _Atom_chem_shift loop with values found: this is not an NMR-STAR assigned chemical shift table")
    return t, ["chemical shifts have no positions of peaks: the table has %d shifts and no peaks (use them to assign peaks)" % len(t["shifts"])]
