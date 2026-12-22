"""15N R1, R2 and {1H}-15N NOE lists of a BMRB entry, for the ModelFree page.

Reads either the JSON of the BMRB API (api.bmrb.io/v2/entry/ID) or an NMR-STAR text (a .str file, through ``star.parse``). Every relaxation list is returned
as it is (field, kind, unit, the values as rates in s-1); nothing is merged or dropped here: when one field has two lists of one kind the caller asks the
person which one . T1rho / R1rho lists are reported and never used as R2 (an R1rho needs
its own analysis: offset and spin-lock field).
"""
import re

from . import star

UNIT_T = {"s": 1.0, "sec": 1.0, "second": 1.0, "seconds": 1.0, "ms": 1e-3, "msec": 1e-3, "millisecond": 1e-3}
RATE_UNITS = ("s-1", "1/s", "s^-1", "hz", "/s", "sec-1", "s**-1")
AA3 = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L", LYS="K", MET="M", PHE="F", PRO="P",
           SER="S", THR="T", TRP="W", TYR="Y", VAL="V")
KINDS = {"heteronucl_T1_relaxation": "R1", "heteronucl_T2_relaxation": "R2", "heteronucl_NOEs": "NOE"}
RHO = ("heteronucl_T1rho_relaxation",)


def _frames_json(d):
    """the saveframes of the API JSON as dict(name, category, tags {short: value}, loops {category: [row dicts]})"""
    if "saveframes" not in d:
        d = d[list(d)[0]]
    out = []
    for sf in d.get("saveframes", []):
        loops = {}
        for L in sf.get("loops", []):
            keys = [t.rsplit(".", 1)[-1] for t in L["tags"]]
            loops[L["category"].lstrip("_")] = [dict(zip(keys, r)) for r in L.get("data", [])]
        out.append(dict(name=sf.get("name", ""), category=sf.get("category", ""), tags={t[0].rsplit(".", 1)[-1]: t[1] for t in sf.get("tags", [])}, loops=loops))
    return out


def _frames_star(text):
    out = []
    for b in star.parse(text):
        for f in b["frames"]:
            tags = {t.rsplit(".", 1)[-1]: v for t, v in f["tags"].items()}
            cat = next((v for t, v in tags.items() if t.lower() == "sf_category"), "")
            loops = {}
            for L in f["loops"]:
                if L["tags"]:
                    loops[L["tags"][0].split(".", 1)[0].lstrip("_")] = star.rows_as_dicts(L)
            out.append(dict(name=f["name"], category=cat, tags=tags, loops=loops))
    return out


def _num(v):
    return star.num(v)


def _field(t):
    f = _num(t.get("Spectrometer_frequency_1H"))
    if f is None:
        return None
    while f > 2000:                                     # given in Hz or kHz
        f /= 1e3
    return round(f, 2)


def _resno(r):
    """author numbering when given (it matches the deposited structure), else the BMRB sequence index"""
    for k in ("Auth_seq_ID", "Seq_ID", "Comp_index_ID"):
        v = r.get(k) or r.get(k + "_1")
        if v not in (None, ".", "?"):
            try:
                return int(v)
            except ValueError:
                pass
    return None


def read(data=None, text=None) -> dict:
    """data: the API JSON (dict) or text: NMR-STAR. Returns dict(entry, title, temp_K, sequence, lists=[dict(kind, field, name, unit, n, rows {res: (rate, err)},
    names {res: one-letter}, details)], rho=[names of R1rho lists], notes=[...])"""
    frames = _frames_json(data) if data is not None else _frames_star(text or "")
    out = dict(entry=None, title="", temp_K=None, sequence="", lists=[], rho=[], notes=[])
    for sf in frames:
        cat, t = sf["category"], sf["tags"]
        if cat == "entry_information":
            out["entry"] = t.get("ID") or t.get("Entry_ID")
            out["title"] = " ".join((t.get("Title") or "").split())
        elif cat == "entity" and not out["sequence"]:
            s = re.sub(r"[^A-Za-z]", "", t.get("Polymer_seq_one_letter_code") or "")
            if s:
                out["sequence"] = s.upper()
        elif cat == "sample_conditions" and out["temp_K"] is None:
            for r in sf["loops"].get("Sample_condition_variable", []):
                if (r.get("Type") or "").lower().startswith("temp") and _num(r.get("Val")) is not None:
                    v = _num(r["Val"])
                    out["temp_K"] = v + 273.15 if (r.get("Val_units") or "").upper().startswith("C") or v < 150 else v
        elif cat in RHO:
            out["rho"].append("%s (%s MHz)" % (sf["name"], _field(t)))
        elif cat in KINDS:
            kind = KINDS[cat]
            f = _field(t)
            if f is None:
                out["notes"].append("%s: no spectrometer frequency, not used" % sf["name"])
                continue
            lp = sf["loops"].get({"R1": "T1", "R2": "T2", "NOE": "Heteronucl_NOE"}[kind], [])
            unit = (t.get("T1_val_units") or t.get("T2_val_units") or "").strip().lower()
            rows, names, bad = {}, {}, 0
            for r in lp:
                at = r.get("Atom_ID") or r.get("Atom_ID_1")
                if at not in ("N", "H", "HN", ".", "?", None):              # backbone amide only (NOE rows give N, H or nothing)
                    continue
                n = _resno(r)
                v = _num(r.get("Val") or r.get("T1_val") or r.get("T2_val") or r.get("Heteronucl_NOE_val"))
                e = _num(r.get("Val_err") or r.get("T1_val_err") or r.get("T2_val_err") or r.get("Heteronucl_NOE_val_err"))
                if n is None or v is None:
                    continue
                if n in rows:
                    bad += 1
                    continue
                comp = (r.get("Comp_ID") or r.get("Comp_ID_1") or "").upper()
                if comp in AA3:
                    names[n] = AA3[comp]
                if kind == "NOE" or unit in RATE_UNITS:
                    rows[n] = (v, e)
                else:
                    sc = UNIT_T.get(unit)
                    if sc is None:
                        out["notes"].append("%s: unit '%s' not known (s or ms expected), not used" % (sf["name"], unit or "none"))
                        rows = {}
                        break
                    T = v * sc
                    rows[n] = (1.0 / T, (e * sc) / T ** 2 if e is not None else None) if T > 0 else (None, None)
            if rows:
                out["lists"].append(dict(kind=kind, field=f, name=sf["name"], unit=unit or ("ratio" if kind == "NOE" else "?"), n=len(rows), rows=rows, names=names,
                                         details=" ".join((t.get("Details") or "").split())[:200] if t.get("Details") not in (None, ".", "?") else "",
                                         coherence=t.get("T1_coherence_type") or t.get("T2_coherence_type") or ""))
                if bad:
                    out["notes"].append("%s: %d residue(s) listed twice, the first value kept" % (sf["name"], bad))
    return out


def by_field(entry: dict) -> dict:
    """{field: {kind: [list, ...]}}: more than one list of a kind at a field has to be chosen by the person"""
    g = {}
    for L in entry["lists"]:
        g.setdefault(round(L["field"]), {}).setdefault(L["kind"], []).append(L)
    return g
