"""What the Pheasant NMR server does for the *Structure > Chemical shift* page: build the shift table from the lists the user gave, run CNNShift in the background, keep the
result in the project, and write the exports. No HTTP here (``phaser.py`` only dispatches), so it can be tested without a server.

The user chooses everything: which lists, in which format, the sequence (required), the structure (optional). Nothing is taken from another experiment by itself, and only
the NAMES of the inputs are stored with the result, never their contents. The result is ``<project>/PheasantNMR/structure/cnnshift.json``.
"""
from __future__ import annotations

import json
import os
import threading
import time

from . import dssp, ramaref, talostab
from .cnnshift import api, bundle, readers, report

FORMATS = dict(readers.FORMATS, talos="NMRPipe / TALOS table (.tab)")
RESULT_NAME = os.path.join("structure", "cnnshift.json")


def status(bundle_path=None):
    """The bundle state for the page. A missing model is not an error: ``ok`` is False and ``searched`` says where it was looked for."""
    s = api.status(bundle_path)
    s["formats"] = FORMATS
    s["install"] = ("put cs_bundle*.npz in ~/.pheasant/models/ or in the folder named by $PHEASANT_MODELS, or give its file in $PHEASANT_CS_BUNDLE, then reload the page")
    return s


def result_path(project):
    from .. import paths
    return os.path.join(paths.out_dir(project), RESULT_NAME)


# ---------------------------------------------------------------------------------------------------------------------------------- inputs
def fasta_records(text):
    """[(header, sequence letters)] of a FASTA text (records without a sequence are left out); None when the text has no ``>`` line."""
    lines = [ln.rstrip() for ln in text.replace("\r", "").split("\n")]
    if not any(ln.lstrip().startswith(">") for ln in lines):
        return None
    recs, cur = [], None
    for ln in lines:
        if ln.lstrip().startswith(">"):
            cur = [ln.lstrip()[1:].strip(), []]
            recs.append(cur)
        elif cur is not None and ln.strip():
            cur[1].append(ln.strip())
    return [(h, "".join(x).replace(" ", "").replace("\t", "").replace("*", "").replace("-", "").upper()) for h, x in recs if x]


def clean_sequence(text):
    """The sequence text without what is not sequence: a FASTA header (``>name``) is dropped, the stop mark ``*`` and the gaps ``-`` of letters-only text are removed. A FASTA text
    with more than one record is not cleaned here (``choose_record`` decides which one is the protein). A sequence file with residue numbers (``GLY 1``) is left as it is."""
    recs = fasta_records(text)
    if recs is not None:
        if len(recs) > 1:
            raise ValueError("the sequence has %d FASTA records: keep only the one of your protein (remove the others and their > lines)" % len(recs))
        text = recs[0][1] if recs else ""
    if text and not any(ch.isdigit() for ch in text):
        text = text.replace("*", "").replace("-", "")
        tok = text.split()
        if tok and all(t.isalpha() for t in tok) and any(len(t) > 3 for t in tok):          # blocks of ten letters on several lines (GenBank style): one string
            text = "".join(tok)
    return text


MATCH_MIN = 0.75                 # a sequence is the one of the shifts when this share of the named residues agrees with it (a mutation or a tag costs a few per cent) ...
MATCH_MARGIN = 0.20              # ... and the best one is better than the next by this much


def agreement(table, first, letters, span=150):
    """(share of the named residues of the shift table that agree with ``letters`` (numbered from ``first``), the numbering offset that gives it, how many residues are named): the shift
    residue number n is the sequence residue n + offset (offsets -span ... +span are tried, as the package does for the numbering)."""
    named = [(n, r["name"]) for n, r in table.residues.items() if r.get("name")]
    if len(named) < 5:
        return None
    seq = {first + i: c for i, c in enumerate(letters)}
    best, off = -1, 0
    for o in range(-span, span + 1):
        a = sum(1 for n, nm in named if seq.get(n + o) == nm)
        if a > best:
            best, off = a, o
    return best / len(named), off, len(named)


def choose_record(body, recs):
    """The FASTA record that belongs to the shifts: each record is compared with the residue names of the shift lists (a quick match, numbering offset included); the best one is used and
    the others are discarded. Stops (ValueError, with the numbers) when no record agrees well enough, when two agree about equally, or when the lists carry no residue names to compare."""
    first = int(body.get("first_residue") or 1)
    tables = []
    for it in body.get("lists") or []:
        text, fmt = it.get("text") or "", it.get("format") or None
        if not text.strip():
            continue
        if fmt in (None, "", "auto") and talostab.is_talos_tab(text):
            fmt = "talos"
        try:
            tables.append(talostab.read(text, it.get("name") or "list")[0] if fmt == "talos" else readers.read(text, fmt=fmt or None, name=it.get("name") or "list"))
        except ValueError:                                                         # a list that needs the sequence to be read (XEASY .prot): it has no residue names anyway
            continue
    names = [h or ("record %d" % (i + 1)) for i, (h, _) in enumerate(recs)]
    if not tables:
        raise ValueError("the sequence has %d FASTA records and the shift lists have no residue names to choose between them: give only the sequence of your protein" % len(recs))
    table = readers.merge(tables, "merged") if len(tables) > 1 else tables[0]
    scores = [agreement(table, first, letters) for _, letters in recs]
    if all(sc is None for sc in scores):
        raise ValueError("the sequence has %d FASTA records and fewer than 5 residues of the shift lists are named: give only the sequence of your protein" % len(recs))
    rows = sorted(((sc[0] if sc else -1.0), i) for i, sc in enumerate(scores))[::-1]
    best, bi = rows[0]
    second = rows[1][0] if len(rows) > 1 else -1.0
    summary = "; ".join("%s: %s" % (names[i][:40], ("%.0f %%" % (100 * scores[i][0])) if scores[i] else "-") for i in range(len(recs)))
    if best < MATCH_MIN:
        raise ValueError("none of the %d sequences matches the shifts (the share of the named residues that agree: %s; at least %.0f %% is needed): the analysis was stopped" % (len(recs), summary, 100 * MATCH_MIN))
    if best - max(second, 0.0) < MATCH_MARGIN:
        raise ValueError("two sequences match the shifts about equally (%s): give only the sequence that was used; the analysis was stopped" % summary)
    share, off, nnamed = scores[bi]
    info = dict(index=bi + 1, of=len(recs), name=names[bi], agreement=round(share, 3), named=nnamed, offset=off, discarded=[names[i] for i in range(len(recs)) if i != bi], summary=summary)
    return recs[bi][1], info


def sequence_of(body):
    """({number: letter}, the text to hand to the package, first residue number) from the request. The sequence is required. A FASTA text with several records is resolved against
    the residue names of the shift lists (``choose_record``); what was decided is put in ``body["_sequence_choice"]``."""
    text = (body.get("sequence") or "").strip()
    if not text:
        raise ValueError("the sequence is required: type or paste it (one-letter codes or FASTA), or load a sequence file")
    first = int(body.get("first_residue") or 1)
    recs = fasta_records(text)
    if recs is not None and len(recs) > 1:
        text, body["_sequence_choice"] = choose_record(body, recs)
    text = clean_sequence(text)
    seq = readers.parse_sequence(text)
    nums = sorted(seq)
    if nums == list(range(1, len(nums) + 1)) and first != 1:             # a plain sequence without its own numbers: number it from the first residue
        seq = {n + first - 1: c for n, c in seq.items()}
    return seq, text, first


def build_table(body, sequence_text):
    """The merged ShiftTable of the lists of the request ([dict(name, text, format)]), and its warnings."""
    lists = body.get("lists") or []
    if not lists:
        raise ValueError("no shift list: add at least one list")
    first = int(body.get("first_residue") or 1)
    tables = []
    for it in lists:
        text, name, fmt = it.get("text") or "", it.get("name") or "list", it.get("format") or None
        if not text.strip():
            raise ValueError("the list %r is empty" % name)
        if fmt in (None, "", "auto") and talostab.is_talos_tab(text):
            fmt = "talos"
        if fmt == "talos":
            t, _, _ = talostab.read(text, name)
        else:
            t = readers.read(text, fmt=fmt or None, sequence=sequence_text, name=name, entry=body.get("entry") or None)
        if t.n_values == 0:
            raise ValueError("the list %r has no backbone shifts that can be used (atoms H / HN, HA, N, C, CA, CB of residues with a number)%s" % (name, (": " + "; ".join(t.warnings)) if t.warnings else ""))
        tables.append(t)
    return readers.merge(tables, "%d list%s" % (len(tables), "" if len(tables) == 1 else "s")) if len(tables) > 1 else tables[0], first


def talos_tab(body):
    """The shifts of the request as a TALOS table: {text, warnings, filename}. Needs the sequence."""
    seq, text, first = sequence_of(body)
    table, _ = build_table(body, text)
    out, warns = talostab.write(table, seq, "Chemical shift table written by Pheasant NMR")
    return dict(text=out, warnings=list(table.warnings) + warns, filename="shifts.tab")


# ---------------------------------------------------------------------------------------------------------------------------------- the run
class _Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.state, self.fraction, self.label, self.error, self.t0, self.t1 = "idle", 0.0, "", "", None, None


_JOB = _Job()


def progress():
    j = _JOB
    with j.lock:
        t = (j.t1 or time.time()) - j.t0 if j.t0 else 0.0
        return dict(state=j.state, fraction=round(j.fraction, 3), label=j.label, error=j.error, seconds=round(t, 1))


def start(project, body, allow_path=False):
    """Check the request and run CNNShift in a thread. Returns at once; ``progress()`` says how it goes and the result is stored in the project."""
    if not project or not os.path.isdir(project):
        raise ValueError("the Structure page needs a project folder")
    seq, seq_text, first = sequence_of(body)
    table, _ = build_table(body, seq_text)
    st = body.get("structure") or None
    structure = None
    if st:
        if st.get("text"):
            structure = st["text"]
        elif st.get("path"):
            if not allow_path:
                raise PermissionError("reading a structure from a path needs a local server")
            structure = os.path.expanduser(st["path"])
        if structure and not st.get("name") and st.get("path"):
            st = dict(st, name=os.path.basename(st["path"]))
    use_plddt = bool(body.get("use_plddt"))
    if use_plddt and not structure:
        raise ValueError("pLDDT needs a structure")
    correct = "13C" if body.get("correct_13c") else ""
    api_status = api.status()
    if not api_status.get("ok"):
        raise bundle.BundleNotFound(api_status.get("error", "no model"))
    with _JOB.lock:
        if _JOB.state == "running":
            raise ValueError("a run is going on: wait for it to finish")
        _JOB.state, _JOB.fraction, _JOB.label, _JOB.error, _JOB.t0, _JOB.t1 = "running", 0.0, "starting", "", time.time(), None
    inputs = dict(lists=[dict(name=x.get("name") or "list", format=x.get("format") or "auto") for x in body.get("lists") or []],
                  structure=(dict(name=(st or {}).get("name") or "structure", chain=body.get("chain") or None) if structure else None),
                  sequence_length=len(seq), first_residue=min(seq), use_plddt=use_plddt, correct_13c=bool(correct))

    def cb(frac, label=""):
        with _JOB.lock:
            _JOB.fraction, _JOB.label = float(frac), str(label)

    def work():
        try:
            res = api.run(table, structure=structure, chain=body.get("chain") or None, use_plddt=use_plddt, correct_offsets=correct, sequence=seq_text,
                          first_residue=first, progress=cb, force=bool(body.get("force")))
            out = dict(format="pheasant-cnnshift-run", version=1, saved=time.strftime("%Y-%m-%dT%H:%M:%S"), inputs=inputs, result=res)
            if body.get("_sequence_choice"):
                out["sequence_choice"] = body["_sequence_choice"]
            if structure:                                                              # the secondary structure of the structure itself (DSSP rules), to compare with the prediction
                try:
                    d = dssp.assign(structure, body.get("chain") or None)
                    out["structure_ss"] = dict(chain=d["chain"], nums=d["nums"], ss3=d["ss3"], dssp=d["dssp"], helix=dssp.segments(d["ss3"], d["nums"], "H"), strand=dssp.segments(d["ss3"], d["nums"], "E"),
                                               method="Kabsch and Sander hydrogen-bond rules (pheasant_nmr.structure.dssp); helix = H, G, I; strand = E, B; segments of 4 residues or more")
                except Exception as e:
                    out["structure_ss_error"] = "%s" % e
            p = result_path(project)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = p + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(out, fh)
            os.replace(tmp, p)
            with _JOB.lock:
                _JOB.state, _JOB.fraction, _JOB.label, _JOB.t1 = "done", 1.0, "done", time.time()
        except Exception as e:                                                      # shown on the page; the message of the package is readable
            with _JOB.lock:
                _JOB.state, _JOB.error, _JOB.t1 = "error", "%s" % e, time.time()
    threading.Thread(target=work, daemon=True).start()
    return dict(started=True, sequence_choice=body.get("_sequence_choice"))


def load_result(project):
    """The stored run of the project (dict) or None."""
    if not project:
        return None
    p = result_path(project)
    if not os.path.isfile(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def export(project, fmt):
    """(text, mime, filename) of the stored result: ``tsv`` (one line per residue, phi / psi prediction and the checks), ``txt`` (the summary), ``json``."""
    run = load_result(project)
    if run is None:
        raise ValueError("there is no result yet: run the check first")
    res = run["result"]
    if fmt == "tsv":
        return report.to_tsv(res), "text/tab-separated-values", "cnnshift.tsv"
    if fmt == "txt":
        return report.to_text(res), "text/plain", "cnnshift.txt"
    if fmt == "ssp":
        return to_ssp(res), "text/tab-separated-values", "cnnshift_ss_propensity.tsv"
    if fmt == "json":
        return json.dumps(res, indent=1), "application/json", "cnnshift.json"
    raise ValueError("format: tsv | txt | json | ssp")


def to_ssp(res):
    """The secondary structure from the shifts, by residue number: the letter H (helix) / E (strand) / L (loop) and the three probabilities, as shown for a residue of the phi / psi plot."""
    out = ["resnum\tresname\tss\tp_helix\tp_strand\tp_loop"]
    for r in res["residues"]:
        out.append("%d\t%s\t%s\t%.3f\t%.3f\t%.3f" % (r["resnum"], r["resname"], r["ss"], r["p_helix"], r["p_strand"], r["p_loop"]))
    return "\n".join(out) + "\n"


def rama():
    """The contours of the Ramachandran plot (ifacekit's reference, see ramaref.py)."""
    return ramaref.reference()


def rama_region(cls, phi, psi):
    """favored / allowed / outlier for (phi, psi) in the residue class ``cls`` of the reference."""
    if cls not in ramaref.CLASSES:
        raise ValueError("class: " + ", ".join(ramaref.CLASSES))
    d, f, a = ramaref.density(cls, float(phi), float(psi))
    return dict(region="favored" if d >= f else ("allowed" if d >= a else "outlier"), cls=cls)


# ---------------------------------------------------------------- shift lists that the project already has (SpinWeave result, assigned peak tables)
_THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR", W="TRP", Y="TYR", V="VAL")


def project_sources(project):
    """The shift lists of the project that can be chosen instead of a file: the last SpinWeave result and every job whose saved peak table has assigned peaks. ``[dict(id, kind, name, n_atoms, note)]``."""
    from .. import peaktable as pt
    from ..autoassign import service as aas
    from ..phaser import list_jobs
    out = []
    if not project:
        return out
    sw = aas.load_result(project)
    if sw:
        try:
            n = project_list(project, "spinweave")["n_atoms"]
        except ValueError:
            n = 0
        out.append(dict(id="spinweave", kind="spinweave", name="SpinWeave result (last run, probability >= 0.5)", n_atoms=n, note="%d residues, sequence from the run" % len(sw["result"]["rows"])))
    for j in list_jobs(project):
        d = os.path.join(project, j["name"])
        try:
            t = pt.load(d)
        except (OSError, ValueError):
            continue
        if not t or not any(pt.is_assigned(p.get("assignment") or {}) for p in t.get("peaks", [])):
            continue
        sh = pt.derive_shifts(t)
        out.append(dict(id="job:" + j["name"], kind="peaks", name="%s: %s (assigned peaks)" % (j["name"], j.get("title", "")), n_atoms=len(sh), note="%d assigned peaks" % sum(1 for p in t["peaks"] if pt.is_assigned(p.get("assignment") or {}))))
    return out


def project_list(project, sid, min_p=0.5):
    """``dict(name, text, format, n_atoms, sequence, first)``: the shifts of a project source as a CSV list (resnum, resname, atom, value); the SpinWeave result brings its sequence."""
    from .. import peaktable as pt
    from ..autoassign import service as aas
    rows, seq, first, name = [], None, None, sid
    if sid == "spinweave":
        sw = aas.load_result(project)
        if not sw:
            raise ValueError("there is no SpinWeave result in this project")
        seq, first, name = sw["inputs"]["sequence"], int(sw["inputs"]["first"]), "SpinWeave result"
        for r in sw["result"]["rows"]:
            three = _THREE.get(r.get("aa"), "")
            for a, atom in (("N", "N"), ("H", "H"), ("CA", "CA"), ("CB", "CB"), ("CO", "C")):
                if r.get(a) is not None and (r.get("pa") or {}).get(a, r.get("p", 1.0)) >= min_p:
                    rows.append((r["residue"], three, atom, r[a]))
        for x in (sw["result"].get("sidechain") or {}).get("rows", []):
            if x.get("carbon") == "CA" and x.get("H") is not None and x.get("p", 0) >= min_p and not x.get("dup"):
                rows.append((x["residue"], x.get("resname", ""), "HA", x["H"]))
    elif sid.startswith("job:"):
        d = aas._expdir(project, sid[4:])
        t = pt.load(d)
        name = sid[4:] + " (assigned peaks)"
        for s_ in pt.derive_shifts(t):
            rows.append((s_["resn"], s_.get("resname") or "", s_["atom"], s_["value"]))
    else:
        raise ValueError("unknown source")
    if not rows:
        raise ValueError("this source has no shifts")
    text = "resnum,resname,atom,value\n" + "\n".join("%d,%s,%s,%.3f" % r for r in sorted(rows, key=lambda r: (r[0], r[2])))
    return dict(name=name + ".csv", text=text, format="csv", n_atoms=len(rows), sequence=seq, first=first)
