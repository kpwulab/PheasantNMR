"""The SpinWeave tab of the page (the AutoAssign tab of earlier versions): the peak tables a project has (``<job>/PheasantNMR/peaks.json``) become the input of ``backbone.run_backbone``, the run and its result are kept in the project.

    list_tables(project)              the jobs that have a saved peak table, with the kind of experiment guessed for each
    run(project, body)                assign: body = sequence, first, predictor, lists [{job, kind}], options
    load_result(project)              the last run of the project
    export(project, fmt, min_p)       the table of the last run as csv or a Sparky / POKY list

The result is ``<project>/PheasantNMR/autoassign.json``. Nothing in a peak table is changed here.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from typing import Dict, List, Optional

import numpy as np

from .. import paths, peakio, peaktable as pt
from .backbone import caveat_regions, classify, overall, report_text, run_backbone
from .model import EXPERIMENTS, PeakList

RESULT_NAME = "autoassign.json"
TENTATIVE_P = 0.5                              # the largest probability shown for a residue that the NOESY rescue placed and no structure calculation confirmed
FORMAT = "pheasant-autoassign-run"

# the kinds the page offers, in the order of the list: the first is the HSQC (the roots), then the backbone experiments, then the evidence from side-chain experiments
KINDS = [("HSQC", "15N-HSQC (the roots)"), ("HNCA", "HNCA"), ("HNcoCA", "HN(CO)CA"), ("CBCANH", "HNCACB"), ("CBCAcoNH", "CBCA(CO)NH"), ("HNCACBi", "intra-HNCACB"), ("HNCO", "HNCO"), ("HNcaCO", "HN(CA)CO"),
         ("HNCANNH", "(H)N(CA)NNH (HNN)"), ("CcoNH", "(H)CCCONH = C(CO)NH"), ("TOCSY", "15N-TOCSY-HSQC"), ("HBHAcoNH", "HBHA(CO)NH"), ("HBHANH", "HBHANH (HA / HB of i and i-1)"), ("HcoNH", "H(CC)CONH = H(CCO)NH"), ("NOESY", "15N-NOESY-HSQC"),
         ("HSQC13C", "13C-HSQC (side-chain CH)"), ("AROHD", "(HB)CB(CGCD)HD (aromatic HD)"), ("AROHE", "(HB)CB(CGCDCE)HE (aromatic HE)"), ("HSQCARO", "aromatic 13C-HSQC / TROSY"), ("NOESY13CARO", "aromatic 13C-NOESY-HSQC (kept apart, not used yet)"), ("HCCHTOCSY", "HCCH-TOCSY"), ("HCCHCOSY", "HCCH-COSY"), ("CCHTOCSY", "(H)CCH-TOCSY"), ("NOESY13C", "13C-NOESY-HSQC")]
BACKBONE = ("HNCA", "HNcoCA", "CBCANH", "CBCAcoNH", "HNCO", "HNcaCO", "HNCACBi")
SIDE_CHAIN = ("CcoNH", "TOCSY", "HBHAcoNH", "HBHANH", "HcoNH", "NOESY")
AROMATIC = ("AROHD", "AROHE", "HSQCARO", "NOESY13CARO")                                                         # the aromatic ring experiments (aromatic.py)
ALIPHATIC_H_MAX = 6.2                                                       # ppm: 13C-HSQC peaks above it (aromatic ring CH) are not side-chain roots
CARBON_SIDE = ("HSQC13C", "HCCHTOCSY", "CCHTOCSY", "NOESY13C", "HCCHCOSY")                         # the 13C-edited ones: used by the side-chain step only
MANY_OK = ("HNCANNH", "HNCA", "HNcoCA", "CBCANH", "CBCAcoNH", "HNCO", "HNcaCO", "HNCACBi")     # several lists of these kinds are all used (a regular and a BEST HNCACB ...)
ONLY_ONCE = tuple(k for k, _ in KINDS if k not in MANY_OK)                          # one list of each of the other kinds (the HSQC roots, the side-chain spectra)

_AXIS = {"H": "1H", "N": "15N", "CALI": "13C", "C2": "13C", "CO": "13C", "HALI": "1H", "N1": "15N", "HNOE": "1H"}
# (pattern on the lower-case label without spaces, kind): the most specific first
_RULES = [(r"\(h\)n\(ca\)nnh|hncannh|hnn\b|hn\(ca\)nnh", "HNCANNH"), (r"cbca\(?co\)?nh", "CBCAcoNH"), (r"hncacb|cbcanh|hn\(ca\)cb", "CBCANH"), (r"hn\(co\)ca\b|hncoca\b", "HNcoCA"),
          (r"hn\(ca\)co\b|hncaco\b", "HNcaCO"), (r"hbha\(?co\)?nh", "HBHAcoNH"), (r"hbhanh", "HBHANH"), (r"h\(?cc\(?o\)?\)?nh|hcc\(co\)nh|h\(cc\)\(?co\)?nh", "HcoNH"), (r"c\(?co\)?nh|cconh|hccconh", "CcoNH"),
          (r"hcch-?tocsy", "HCCHTOCSY"), (r"cch-?tocsy|c13-?tocsy|13c-?tocsy", "CCHTOCSY"), (r"13c-?noesy|noesy.*13c|c13-?noesy|hcch-?noesy", "NOESY13C"),
          (r"15n-?tocsy|tocsy.*15n|n15-?tocsy", "TOCSY"), (r"15n-?noesy|noesy.*15n|n15-?noesy", "NOESY"), (r"hnca\b", "HNCA"), (r"hnco\b", "HNCO")]


# the kind of an experiment from its PULSE PROGRAM and the nuclei of its dimensions (author
# ); the label rules below are the fallback. Before, a NUS label ("3D HNCA NUS" -> "3dhncanus") failed the rules "hnca\b", "hnco\b", "hn(co)ca\b", "hn(ca)co\b",
# so those experiments were never typed. exptype.program_name gives the experiment of the program; where one program serves two experiments the indirect nuclei decide.
PULPROG_KINDS = {"HNCO": "HNCO", "HN(CA)CO": "HNcaCO", "HNCA": "HNCA", "HN(CO)CA": "HNcoCA", "HNCACB": "CBCANH", "CBCANH": "CBCANH", "CBCA(CO)NH": "CBCAcoNH",
                 "HN(CO)CACB": "CBCAcoNH", "intra-HNCACB": "HNCACBi", "HCCH-COSY": "HCCHCOSY", "HBHA(CO)NH": "HBHAcoNH", "HBHANH": "HBHANH", "(HB)CB(CGCD)HD": "AROHD", "(HB)CB(CGCDCE)HE": "AROHE", "13C aromatic TROSY": "HSQCARO", "HNCANNH": "HNCANNH", "15N-TOCSY-HSQC": "TOCSY", "15N-TOCSY-TROSY": "TOCSY"}


def kind_from_pulprog(pulprog: str, indirect: List[str]) -> Optional[str]:
    """``indirect``: the nuclei of the indirect dimensions in Bruker order (acqu2s, acqu3s, ...). None when the program is not one the assignment uses."""
    from ..exptype import program_name
    name = program_name(pulprog) or ""
    ind = [n for n in indirect if n]
    if len(ind) >= 3:                                                    # a 4D (NN / CN / CC NOESY): not one of the 3D kinds; the 4D tables have their own (autonoe.guess_4d)
        return None
    if name in PULPROG_KINDS:
        return PULPROG_KINDS[name]
    if name == "HCCCONH":                                                # one program family: (H)CC(CO)NH = carbons evolve -> C(CO)NH; H(CC)(CO)NH = protons -> H(CCO)NH
        return "CcoNH" if "13C" in ind else "HcoNH"
    if name == "HCCH-TOCSY":                                             # hcchdigp3d (1H x 13C) = HCCH-TOCSY; hcchdigp3d2 (13C x 13C) = (H)CCH-TOCSY
        return "CCHTOCSY" if ind.count("13C") >= 2 else "HCCHTOCSY"
    if name.endswith("NOESY-HSQC") or name.endswith("HSQC-NOESY") or name.endswith("NOESY-TROSY"):      # NOESY-TROSY:
        return "NOESY13C" if "13C" in ind else "NOESY" if "15N" in ind else None
    if "aromatic" in name and ind == ["13C"]:                            # an aromatic 13C-HSQC / TROSY: the ring CH, not the aliphatic roots
        return "HSQCARO"
    if len(ind) == 1 and re.search(r"HSQC|HMQC|TROSY", name) and not re.search(r"T1|T2|hetNOE|IPAP", name):
        return "HSQC" if ind[0] == "15N" else "HSQC13C" if ind[0] == "13C" else None
    return None


def kind_of_job(expdir: str, known: bool = False):
    """the kind of a Bruker job from its pulse program and nuclei (acqus, acqu2s, acqu3s); None when not an assignment list. ``known=True``: (kind, whether the program
    is in the table at all): a known program decides, also when it says "not an assignment list" (a T1 / T2 plane: no fallback to the label)"""
    from ..bruker import read_jcamp
    from ..exptype import program_name
    try:
        a = read_jcamp(os.path.join(expdir, "acqus"))
        pp = str(a.get("PULPROG", "")).strip("<> ")
        ind = [str(read_jcamp(os.path.join(expdir, fn)).get("NUC1", "")).strip("<>") for fn in ("acqu2s", "acqu3s", "acqu4s") if os.path.isfile(os.path.join(expdir, fn))]
        k, kn = kind_from_pulprog(pp, ind), bool(program_name(pp))
        if k is None and not kn:                                         # (pplib.py): the header title of the job's own pulseprogram file when the name rules miss it
            from .. import pplib
            k2 = pplib.title_kind(pp, ind, expdir)
            if k2:
                k, kn = k2, True
        from .. import smnoesy
        if smnoesy.is_sm(expdir):                                       # the whole SM-NOESY cube: its parts <job>C / <job>N are the lists (smnoesy.py)
            k, kn = None, True
        if k == "NOESY13C":                                              # a 13C-NOESY on the aromatic window apart
            from ..folding import acq_window
            w = acq_window(expdir, "13C")
            if w and w[0] - w[1] / 2.0 > 95.0:
                k = "NOESY13CARO"
    except Exception:
        k, kn = None, False
    return (k, kn) if known else k


def guess_kind(label: str, ndim: int) -> Optional[str]:
    """The kind of an experiment from its label (``3D HN(CO)CA``): None when it is not one that the assignment uses."""
    s = re.sub(r"\s+", "", (label or "").lower())
    for rx, kind in _RULES:
        if re.search(rx, s):
            return kind
    if ndim == 2 and "hsqc" in s and ("15n" in s or "n15" in s) and "13c" not in s:
        return "HSQC"
    if ndim == 2 and "hsqc" in s and ("13c" in s or "c13" in s):
        return "HSQC13C"
    return None


# ------------------------------------------------------------------------------------------------------------------------------ what the person has told us: remembered
EXPERIMENT_NAME = "experiment.json"          # <job>/PheasantNMR/experiment.json: the kind of experiment of the job, as chosen by the person
SETUP_NAME = "autoassign-setup.json"         # <project>/PheasantNMR/autoassign-setup.json: which tables are ticked, the sequence, the source of the expected shifts, the options


def _read_json(path: str):
    try:
        with open(path) as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _write_json(path: str, doc: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(doc, fh, indent=1)
    os.replace(tmp, path)


def saved_kind(expdir: str) -> Optional[str]:
    """The kind of experiment that the person chose for this job (None when never chosen)."""
    d = _read_json(os.path.join(paths.out_dir(expdir), EXPERIMENT_NAME))
    k = d.get("kind") if d else None
    return k if k in EXPERIMENTS else None


def save_setup(project: str, body: dict) -> dict:
    """Remember what the page shows: ``jobs`` [{job, kind, use}] (the kind goes to the job itself, ``<job>/PheasantNMR/experiment.json``, so that it stays with the data), and in the project the
    ticks, the sequence, the number of the first residue, the source of the expected shifts (not the structure or NEF text itself) and the options."""
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    use = {}
    for j in body.get("jobs") or []:
        job, kind = str(j.get("job", "")), j.get("kind") or ""
        d = _expdir(project, job)
        if kind and kind not in EXPERIMENTS and kind not in AROMATIC:
            raise ValueError("unknown kind of experiment %r" % kind)
        if kind and kind != saved_kind(d):
            _write_json(os.path.join(paths.out_dir(d), EXPERIMENT_NAME), dict(format="pheasant-experiment", kind=kind, updated=now))
        use[job] = bool(j.get("use"))
    pr = body.get("predictor") or {}
    doc = dict(format="pheasant-autoassign-setup", updated=now, use=use, sequence=body.get("sequence") or "", first=int(body.get("first") or 1),
               predictor=dict(type=pr.get("type") or "random-coil", chain=pr.get("chain"), source=pr.get("source"), name=pr.get("name")), options=body.get("options") or {})
    _write_json(os.path.join(paths.out_dir(project), SETUP_NAME), doc)
    return doc


def load_setup(project: str) -> Optional[dict]:
    return _read_json(os.path.join(paths.out_dir(project), SETUP_NAME)) if project else None


def _expdir(project: str, job: str) -> str:
    d = os.path.join(project, job)
    if os.path.basename(os.path.normpath(d)) != job or not os.path.isdir(d):
        raise ValueError("no job %r in the project" % job)
    return d


def list_tables(project: str) -> dict:
    """``dict(jobs=[dict(job, title, label, kind, ndim, axes, n_peaks, updated, assigned)], kinds)``: the jobs of the project with a saved peak table (and the kind guessed from the experiment type)."""
    from .. import exptype
    from ..phaser import list_jobs
    jobs = []
    for j in list_jobs(project):
        d = os.path.join(project, j["name"])
        try:
            t = pt.load(d)
        except (OSError, ValueError):
            t = None
        if not t or not t.get("peaks"):
            continue
        try:
            label = exptype.classify(d).get("label", "")
        except Exception:
            label = ""
        label = label or j.get("title") or ""
        axes = [x.get("axis") for x in t.get("dims", [])]
        kp, kn = kind_of_job(d, known=True)
        guess = kp if kn else (guess_kind(label, len(axes)) or guess_kind((t.get("spectrum") or {}).get("experiment", ""), len(axes)))
        mine = saved_kind(d)                                                                    # what the person chose before wins over the guess
        jobs.append(dict(job=j["name"], title=j.get("title", ""), label=label, kind=mine or guess, guess=guess, remembered=bool(mine), ndim=len(axes), axes=axes, n_peaks=len(t["peaks"]),
                         updated=t.get("updated", ""), assigned=sum(1 for p in t["peaks"] if pt.is_assigned(p.get("assignment") or {})),
                         prior_assigned=sum(1 for p in t["peaks"] if pt.is_assigned(p.get("assignment") or {}) and (p.get("assignment") or {}).get("source") not in ("spinweave", "autonoe"))))
    return dict(jobs=jobs, kinds=[dict(kind=k, label=l) for k, l in KINDS], setup=load_setup(project))


def table_to_peaklist(table: dict, kind: str, name: Optional[str] = None, source: str = "") -> PeakList:
    """A peak table as the input of the assignment: the columns in the order of the frames of ``kind`` (``EXPERIMENTS``); each frame takes the dimension of its nucleus, the first one of that nucleus
    that is still free (the table keeps the direct dimension first). Heights are kept (the sign of the CB peaks is used)."""
    if kind not in EXPERIMENTS:
        raise ValueError("unknown kind of experiment %r" % kind)
    axes = [d.get("axis") for d in table.get("dims", [])]
    frames = EXPERIMENTS[kind]
    if len(axes) != len(frames):
        raise ValueError("%s needs %d dimensions, the table has %d (%s)" % (kind, len(frames), len(axes), ", ".join(str(a) for a in axes)))
    used, col = set(), {}
    for fr in sorted(frames, key=lambda f: {"H": 0, "N": 1}.get(f, 2)):             # the amide H first, the detected N next, then the rest (HNN: the origin N is the second 15N)
        k = next((i for i, a in enumerate(axes) if a == _AXIS[fr] and i not in used), None)
        if k is None:
            raise ValueError("%s needs a %s dimension, the table has %s" % (kind, _AXIS[fr], ", ".join(str(a) for a in axes)))
        used.add(k)
        col[fr] = k
    rows, hs = [], []
    for p in table.get("peaks", []):
        pos = p.get("pos") or []
        if len(pos) != len(axes) or any(x.get("ppm") is None for x in pos):
            continue
        rows.append([float(pos[col[fr]]["ppm"]) for fr in frames])
        hs.append(float(p["height"]) if p.get("height") is not None else np.nan)
    if not rows:
        raise ValueError("the table has no peaks with positions")
    h = np.array(hs)
    return PeakList(name or kind, kind, np.array(rows), None if np.isnan(h).all() else h, source)


def _predictor(project: str, body: dict, seq: str):
    from . import predictors
    kind = (body.get("predictor") or {}).get("type") or "random-coil"
    if kind == "random-coil":
        mu, sg = predictors.random_coil_predictor(seq)
        return mu, sg, "random coil"
    if kind == "s2cs":
        from ..structure import s2cs_service
        run_ = s2cs_service.load_result(project)
        if not run_:
            raise ValueError("there is no S2CS run in this project: predict in the S2CS tab first, or choose another source of expected shifts")
        res = run_["result"]
        pseq = "".join(r["one"] for r in res["residues"])
        mu, sg = np.full((len(pseq), 3), np.nan), np.full((len(pseq), 3), np.nan)
        for j, r in enumerate(res["residues"]):
            for k, at in enumerate(("CA", "CB", "C")):
                if at in r["shifts"]:
                    mu[j, k], sg[j, k] = r["shifts"][at]
        mu, sg, note = predictors.fit_to_reference(seq, pseq, mu, sg)
        return mu, sg, "S2CS run of the project (%s, chain %s)%s" % (run_["inputs"]["structure"], res["chain"], ("; " + note) if note else "")
    if kind == "structure":
        pr = body.get("predictor") or {}
        try:
            pseq, mu, sg = predictors.from_structure(pr.get("text") or "", pr.get("chain") or None, pr.get("source") or "crystal")
        except FileNotFoundError as e:
            raise ValueError("the S2CS model is not installed (%s): see the S2CS tab" % e)
        mu, sg, note = predictors.fit_to_reference(seq, pseq, mu, sg)
        return mu, sg, "S2CS run on %s%s%s" % (pr.get("name") or "the structure", (", chain " + pr["chain"]) if pr.get("chain") else "", ("; " + note) if note else "")
    if kind == "nef":
        text = (body.get("predictor") or {}).get("text") or ""
        if not text.strip():
            raise ValueError("no NEF text given")
        with tempfile.NamedTemporaryFile("w", suffix=".nef", delete=False) as fh:
            fh.write(text)
            tmp = fh.name
        try:
            pseq, mu, sg = predictors.from_nef(tmp)
        except Exception as e:
            raise ValueError("cannot read the NEF shift list: %s" % e)
        finally:
            os.remove(tmp)
        mu, sg, note = predictors.fit_to_reference(seq, pseq, mu, sg)
        return mu, sg, "NEF shift list" + (("; " + note) if note else "")
    raise ValueError("predictor: random-coil | s2cs | structure | nef")


def clean_sequence(text: str) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if lines and lines[0].startswith(">"):
        out = []
        for ln in lines[1:]:
            if ln.startswith(">"):
                break
            out.append(ln)
        lines = out
    seq = "".join("".join(lines).split()).upper().rstrip("*")
    bad = sorted({c for c in seq if c not in "ACDEFGHIKLMNPQRSTVWY"})
    if not seq or bad:
        raise ValueError("the sequence must be one-letter codes of the 20 amino acids" + (" (not: %s)" % ", ".join(bad) if bad else ""))
    return seq


def side_chain_prior(project: str, body: dict, seq: str, first: int):
    """The S2CS prediction of every aliphatic C and H as ``{(residue number, NEF atom): [(value, uncertainty)]}`` (numbers of the assignment): from the S2CS run of the project (all atoms), the structure
    given, or a NEF shift list; **without any of them the typical shifts of the amino acids** (``typical.py``, wide: the assignment then rests on the measured values: the CA / CB of the backbone,
    the carbons of the C(CO)NH, the TOCSY spin systems). An atom that the S2CS prediction lacks is filled from the typical shifts. Returns ``(prior, source text)``."""
    from . import predictors, typical
    from ..structure import s2cs_service
    pr = body.get("predictor") or {}
    kind = pr.get("type") or "random-coil"
    prior: dict = {}
    if kind in ("s2cs", "structure"):
        if kind == "s2cs":
            run_ = s2cs_service.load_result(project)
            if not run_:
                raise ValueError("there is no S2CS run in this project: predict in the S2CS tab first (all atoms)")
            res = run_["result"]
        else:
            res = s2cs_service.predict(pr.get("text") or "", source=pr.get("source") or "crystal", chain=pr.get("chain") or None, atoms_mode="all", name=pr.get("name") or "")
        d, _ = predictors.place(seq, "".join(r["one"] for r in res["residues"]))          # the structure may lack (or have more at) the ends: the sequence of the assignment is the reference
        for j, r in enumerate(res["residues"]):
            if 0 <= j + d < len(seq):
                for an, v, sg in s2cs_service.nef_atoms(r["name"], r["shifts"]):
                    prior.setdefault((first + j + d, an), []).append((float(v), float(sg)))
    elif kind == "nef":
        from .noeback import read_s2cs
        with tempfile.NamedTemporaryFile("w", suffix=".nef", delete=False) as fh:
            fh.write(pr.get("text") or "")
            tmp = fh.name
        try:
            raw = read_s2cs(tmp, carbons=True)
        finally:
            os.remove(tmp)
        nums = sorted({k[0] for k in raw})
        from .s2cs import read_nef
        with tempfile.NamedTemporaryFile("w", suffix=".nef", delete=False) as fh2:
            fh2.write(pr.get("text") or "")
            tmp2 = fh2.name
        try:
            nseq = read_nef(tmp2)[0]
        finally:
            os.remove(tmp2)
        d, _ = predictors.place(seq, nseq)
        at = {n: first + i + d for i, n in enumerate(nums)}
        for (n, an), v in raw.items():
            if n in at and 0 <= at[n] - first < len(seq):
                prior[(at[n], an)] = v
    base = typical.prior(seq, first)
    if not any(k[1].startswith("H") and k[1] not in ("H", "HN") for k in prior):
        return base, "typical shifts of the amino acids (no structure / S2CS prediction: approximate, wide)"
    for k, v in base.items():
        prior.setdefault(k, v)
    return prior, "S2CS prediction"


def _array(pl: PeakList, frames: tuple) -> np.ndarray:
    """The peaks of a list as the columns ``frames`` (+ the height)."""
    cols = [pl.xyz[:, pl.axis(f)] for f in frames]
    h = pl.height if pl.height is not None else np.ones(len(pl))
    return np.column_stack(cols + [np.abs(h)])


def _unfold_15n(project: str, lists, more) -> List[str]:
    """the 15N of every peak of an HN-based list whose 15N window is narrower than the span of the 15N-HSQC peaks is moved by whole
    spectral widths onto the HSQC root at the same 1H (folding.unfold, as the 13C-NOESY onto the 13C-HSQC). In place, on the lists of this run (the tables keep the
    positions of the spectra). Returns notes for the warnings."""
    from .. import folding as FD
    hs = next((l for l in lists if l.kind == "HSQC"), None)
    if hs is None or not len(hs.xyz):
        return []
    fr = list(EXPERIMENTS["HSQC"])
    ref = np.c_[hs.xyz[:, fr.index("N")], hs.xyz[:, fr.index("H")]]
    span = (float(ref[:, 0].min()), float(ref[:, 0].max()))
    notes = []
    for pl in list(lists) + list(more):
        if pl.kind == "HSQC" or "N" not in pl.frames or "H" not in pl.frames or not len(pl.xyz):
            continue
        try:
            w = FD.proc_window(_expdir(project, str(pl.source)), "15N")
        except Exception:
            w = None
        if not w:
            continue
        iN, iH = pl.frames.index("N"), pl.frames.index("H")
        if not (span[1] <= w[0] + 0.1 and span[0] >= w[0] - w[1] - 0.1):       # the 3D window is narrower than the HSQC peaks: folded in the 3D
            new, moved = FD.unfold(pl.xyz[:, iN], pl.xyz[:, iH], ref, w, span, tol_h=0.03, tol_x=0.3)
            if moved:
                pl.xyz[:, iN] = new
                notes.append("%s (job %s): 15N window %.1f - %.1f ppm, the 15N-HSQC %.1f - %.1f: %d peaks unfolded onto HSQC roots" % (pl.kind, pl.source, w[0] - w[1], w[0], span[0], span[1], moved))
        # a peak folded in the 3D AND in the HSQC, by different widths (XYZ: HSQC 18 ppm, 3D 22 ppm, the same carrier; G38 and V40), is on no root at k = 0; it is moved by
        # whole 3D and HSQC widths onto the root at its 1H (folding.unfold_pair); a peak on a root is not touched, also when the 3D window holds every HSQC root
        wh = FD.proc_window(_expdir(project, str(hs.source)), "15N")
        if wh and not FD.same_window(wh, w):
            new, moved = FD.unfold_pair(pl.xyz[:, iN], pl.xyz[:, iH], ref, w, wh, tol_h=0.03, tol_x=0.3)
            if moved:
                pl.xyz[:, iN] = new
                notes.append("%s (job %s): 15N window %.1f - %.1f ppm, the 15N-HSQC window %.1f - %.1f ppm: %d peaks folded in both moved onto HSQC roots" % (
                    pl.kind, pl.source, w[0] - w[1], w[0], wh[0] - wh[1], wh[0], moved))
    return notes


def run_side_chains(project, body, seq, first, bb, lists, sc_lists, c13) -> dict:
    """The side-chain step on top of the backbone assignment: the CH groups of the 13C-HSQC to the aliphatic C / H atoms of the residues whose root is certain (p >= 0.9)."""
    from . import sidechain13c as S13
    by = {l.kind: l for l in c13}
    if "HSQC13C" in by:                                                     # the 13C-HSQC now keeps the aromatic 1H region when it has signals (autoProcess); the
        pl = by["HSQC13C"]                                                  # aliphatic CH are below 6.2 ppm (the limit of the autoPilot roots, tocsy_pick.roots_13c h_max)
        keep = pl.xyz[:, pl.axis("H")] <= ALIPHATIC_H_MAX
        if not keep.all():
            from .model import PeakList as _PL
            by["HSQC13C"] = _PL(pl.name, pl.kind, pl.xyz[keep], None if pl.height is None else pl.height[keep], pl.source)
    prior, prior_source = side_chain_prior(project, body, seq, first)
    roots = bb.roots
    res_root = {j + first: s for s, (j, p) in bb.decision.items() if p >= 0.9 and seq[j] != "P"}
    _, col, cstrip = S13.prepare_15n(lists, sc_lists, roots)
    hcch_geo, hcch_counts = "F1", None                     # in an HCCH-TOCSY the carbon is on the F1 (indirect) proton, the partners are along F3 (detected); from the data when the cube is there
    if "HCCHTOCSY" in by:
        try:
            from . import tocsy_pick as TP0
            pth = TP0.find_ucsf(_expdir(project, str(by["HCCHTOCSY"].source)))
            if pth:
                from ..ucsf import read_ucsf
                hcch_geo, hcch_counts = TP0.hcch_geometry(read_ucsf(pth), _array(by["HSQC13C"], ("CALI", "H"))[:, :2])
        except Exception:
            pass
    # the list as (the other proton, the carbon, the proton on the carbon): table frames HALI = the indirect 1H, H = the detected 1H
    toc = (_array(by["HCCHTOCSY"], ("H", "CALI", "HALI")) if hcch_geo == "F1" else _array(by["HCCHTOCSY"], ("HALI", "CALI", "H"))) if "HCCHTOCSY" in by else None
    cch = _array(by["CCHTOCSY"], ("CALI", "C2", "H")) if "CCHTOCSY" in by else None
    noe = _array(by["NOESY13C"], ("HNOE", "CALI", "H")) if "NOESY13C" in by else None
    if noe is not None and "HSQC13C" in by:                                 # a 13C-NOESY with a narrower 13C window (SM-NOESY part, SW 40): its carbons back to the true ones
        from .. import folding as FD
        w = FD.proc_window(_expdir(project, str(by["NOESY13C"].source)), "13C")
        ref = _array(by["HSQC13C"], ("CALI", "H"))[:, :2]
        if w and len(ref) and (ref[:, 0].max() > w[0] + 0.3 or ref[:, 0].min() < w[0] - w[1] - 0.3):
            noe = noe.copy()
            noe[:, 1], nmov = FD.unfold(noe[:, 1], noe[:, 2], ref, w, (float(ref[:, 0].min()), float(ref[:, 0].max())))
            if nmov:
                bb.warnings.append("13C-NOESY %s: 13C window %.1f - %.1f ppm; %d peaks unfolded onto the 13C-HSQC groups" % (by["NOESY13C"].source, w[0] - w[1], w[0], nmov))
    pick_info = {}
    soft_rows = {}
    pk_opt = (body.get("options") or {}).get("sidechain_tocsy_pick", ["CCHTOCSY"])     # CCH strips picked; HCCH from its list (its strip picking adds noise for now)
    pick_kinds = ("HCCHTOCSY", "CCHTOCSY") if pk_opt is True else tuple(pk_opt) if isinstance(pk_opt, (list, tuple)) else ()
    if pick_kinds:                                         # the 13C TOCSY read at every 13C-HSQC peak (tocsy_pick.py): the saved lists held a third of the strip peaks
        from . import tocsy_pick as TP
        hs13 = _array(by["HSQC13C"], ("CALI", "H"))[:, :2]
        for key, lab in (("HCCHTOCSY", "HCCH"), ("CCHTOCSY", "CCH")):
            if key not in by or key not in pick_kinds:
                continue
            try:
                path = TP.find_ucsf(_expdir(project, str(by[key].source)))
                if not path:
                    pick_info[key] = dict(error="no spectrum (.ucsf) in the job: the peak list alone is used")
                    continue
                rows, _all, info = TP.from_spectrum(path, lab, hs13)
                soft_rows[lab] = _all[_all[:, 4] >= 0.2] if len(_all) else None
                old = toc if lab == "HCCH" else cch
                new = TP.merge(rows, old, lab)
                info.update(n_list=0 if old is None else int(len(old)), n_used=int(len(new)))
                pick_info[key] = info
                if lab == "HCCH":
                    toc = new
                else:
                    cch = new
            except Exception as e:                                         # the list alone, and the person is told
                pick_info[key] = dict(error=str(e))
    cosy_k = None                                           # the COSY peaks also on their own (one-bond steps of the stair walk, sidechain_v3)
    if "HCCHCOSY" in by:                                    # the HCCH-COSY (one-bond neighbours) brought onto the HCCH-TOCSY by their diagonals, then read with it
        try:
            from .sidechain13c import align_offset
            cosy = _array(by["HCCHCOSY"], ("H", "CALI", "HALI")) if hcch_geo == "F1" else _array(by["HCCHCOSY"], ("HALI", "CALI", "H"))
            info = dict(n=int(len(cosy)), job=str(by["HCCHCOSY"].source))
            if toc is not None and len(toc):
                dg = lambda a: a[np.abs(a[:, 0] - a[:, 2]) <= 0.03][:, 1:3]
                dc, dh, n_, _ = align_offset(dg(cosy), dg(toc), tol=(0.3, 0.03), span=(1.5, 0.08), step=(0.02, 0.002))
                cosy = cosy.copy()
                cosy[:, 1] += dc
                cosy[:, 0] += dh
                cosy[:, 2] += dh
                w = min(toc.shape[1], cosy.shape[1])
                toc = np.vstack([toc[:, :w], cosy[:, :w]])
                cosy_k = cosy
                info.update(offset_to_hcch_tocsy=dict(C=round(float(dc), 3), H=round(float(dh), 4), n=int(n_)))
            else:
                toc = cosy
            pick_info["HCCHCOSY"] = info
        except Exception as e:
            pick_info["HCCHCOSY"] = dict(error=str(e))
    measured = {}
    try:                                                    # folded CA / CB the person accepted (folded.py): the side chains start from the unfolded value
        from . import folded as FO
        yes = FO.accepted(((load_result(project) or {}).get("result", {}).get("folded") or {}).get("decisions") or {})
    except Exception:
        yes = {}
    for row in bb.rows(first):                              # CA and CB measured by the backbone assignment (probability >= 90 %): the scale of the predictor
        d = {k: row[k] for k in ("CA", "CB") if row[k] is not None and (row.get("pa") or {}).get(k, 0) >= 0.9}
        for k in list(d):
            ou = yes.get((row["residue"], k))
            if ou and abs(ou[0] - d[k]) <= 0.05:
                d[k] = ou[1]
        if d:
            measured[row["residue"]] = d
    r = S13.run(seq, res_root, col, cstrip, _array(by["HSQC13C"], ("CALI", "H"))[:, :3], prior, toc, noe, cch, backbone=measured, first=first, link_tol=_link_tol(project, by, hcch_geo),
                method=(body.get("options") or {}).get("sidechain_method", "v3"), noe=_side_noe(project, body, seq, first, bb, lists, sc_lists), sw13_hsqc=_sw13_hsqc(project, by["HSQC13C"]),
                soft=(soft_rows or None) if (body.get("options") or {}).get("sidechain_tocsy_soft", False) else None,
                hn_check=(body.get("options") or {}).get("sidechain_hn_check"), hn_h_tol=_hbha_h_tol(project, sc_lists), cosy=cosy_k)      # soft stairs about equal, off by default
    o = r.offsets
    dG = o.get("HSQC 13C moved", o.get("HSQC vs S2CS 13C", 0.0))       # onto the backbone CA / CB (the data), the prediction only without them
    hc, hh = o.get("13C-HSQC C", 0.0), o.get("13C-HSQC H", 0.0)       # what was added to the HSQC to bring it onto the other 13C-edited spectra (0 if nothing)
    spec = {}                                           # the 13C-edited spectra: C = the offset (ppm) to add to the 13C axis to be on the scale of the S2CS prediction, H = to add to the 1H axis to agree with the 13C-HSQC list
    spec["HSQC13C"] = dict(offsets=dict(CALI=hc - dG, H=0.0), status="used", note=("the reference for the 1H axis; 13C onto the CA / CB of the backbone assignment (one 13C baseline for the run): %+.2f ppm" % (hc - dG)) if o.get("HSQC vs backbone CA/CB 13C") is not None else
                         "the reference for the 1H axis; 13C scale against the S2CS prediction (too few backbone CA / CB): %+.2f ppm as given" % (dG - hc))
    for kind, name in (("HCCHTOCSY", "HCCH-TOCSY"), ("CCHTOCSY", "(H)CCH-TOCSY"), ("NOESY13C", "13C-NOESY")):
        if name + " C" in o:
            sk = r.skipped.get(name)
            spec[kind] = dict(offsets=dict(CALI=o[name + " C"] - dG, H=o[name + " H"] - hh), status="skipped" if sk else "used",
                              note=("NOT used: " + sk) if sk else "aligned on the diagonal peaks of the 13C-HSQC")
    pnotes = []
    if "HCCHTOCSY" in by:
        pnotes.append("HCCH-TOCSY read with the carbon on the %s proton%s" % ("F1 (indirect)" if hcch_geo == "F1" else "F3 (detected)",
                      " (from the cube: strong partners at HSQC protons, carbon on F1 %d vs on F3 %d)" % (hcch_counts["F1"], hcch_counts["F3"]) if hcch_counts else " (no cube: the standard HCCH-TOCSY)"))
    for key, x in pick_info.items():
        if x.get("error"):
            pnotes.append("%s strip picking: %s" % (key, x["error"]))
        elif key == "HCCHCOSY":
            o_ = x.get("offset_to_hcch_tocsy") or {}
            pnotes.append("HCCH-COSY (job %s, %d peaks) read with the HCCH-TOCSY%s" % (x.get("job"), x.get("n", 0), (" after aligning its diagonal on the TOCSY's: %+.2f ppm 13C, %+.3f ppm 1H (%d diagonals)" % (o_["C"], o_["H"], o_["n"])) if o_ else " (no HCCH-TOCSY: in its place)"))
        else:
            pnotes.append("%s read at the 13C-HSQC peaks (%s): spectrum vs 13C-HSQC %+.2f ppm 13C, %+.3f ppm 1H (calibrated first, %d diagonals); %d strip candidates, %d with P(real) >= %.1f + %d list peaks no strip peak explains = %d used (the list had %d)" % (
                key, x["file"], x["dc"], x["dh"], x["n_diag"], x["n_cand"], x["n_rows"], TP.P_KEEP, x["n_used"] - x["n_rows"], x["n_used"], x["n_list"]))
    return dict(rows=r.rows(), summary=r.summary(), notes=pnotes + r.notes, offsets=o, residues_used=len(res_root), tocsy_pick=pick_info, warnings=r.warnings + (["No S2CS prediction: the side chains were assigned with the typical shifts of the amino acids as the prior (approximate and wide). The measured CA / CB and the carbons of the C(CO)NH carry the assignment; a structure (S2CS) gives a better result."] if prior_source.startswith("typical") else []), skipped=r.skipped, spectra=spec, prior_source=prior_source)


def _link_tol(project: str, by: dict, hcch_geo: str):
    """0.7.5: the TOCSY link tolerances (partner carbon, partner proton) from the points of the spectra: 1.5 points of the coarser of the 13C-HSQC axis and the TOCSY partner axis
    (CCH-TOCSY: the indirect partner carbon; HCCH-TOCSY: the detected proton with the carbon on F1, else the indirect one), at least 0.2 / 0.02 ppm; None without the cubes"""
    from . import tocsy_pick as TP0
    from ..ucsf import read_ucsf
    def axes(kind):
        pl = by.get(kind)
        pth = TP0.find_ucsf(_expdir(project, str(pl.source))) if pl is not None else None
        return read_ucsf(pth).axes if pth else None
    try:
        hs = axes("HSQC13C")
        if hs is None:
            return None
        c_hs = next(float(a.dppm) for a in hs if a.label == "13C"); h_hs = next(float(a.dppm) for a in hs if a.label == "1H")
        cc, hc = axes("CCHTOCSY"), axes("HCCHTOCSY")
        lc = max(0.2, 1.5 * max(c_hs, float(cc[0].dppm))) if cc is not None else 0.25
        lh = max(0.02, 1.5 * max(h_hs, float((hc[2] if hcch_geo == "F1" else hc[0]).dppm))) if hc is not None else 0.03
        return (lc, lh)
    except Exception:
        return None


def _hbha_h_tol(project: str, sc_lists) -> float:
    """the precision of the HBHA(CO)NH protons: 1.5 points of its indirect 1H axis, at least 0.03 ppm"""
    try:
        from . import tocsy_pick as TP0
        from ..ucsf import read_ucsf
        pl = next((l for l in sc_lists if l.kind == "HBHAcoNH"), None) or next(l for l in sc_lists if l.kind == "HBHANH")
        pth = TP0.find_ucsf(_expdir(project, str(pl.source)))
        if pth:
            ax = read_ucsf(pth).axes
            return max(0.03, 1.5 * float(ax[0].dppm))
    except Exception:
        pass
    return 0.03


def _sw13_hsqc(project: str, pl) -> Optional[float]:
    """the 13C spectral width (ppm) of the 13C-HSQC (folded CH groups, sidechain13c v3)"""
    from . import folded as FO
    try:
        return FO.sw_13c(_expdir(project, str(getattr(pl, "source", "") or "")))
    except (ValueError, OSError):
        return None


def _side_noe(project, body, seq, first, bb, lists, sc_lists) -> Optional[dict]:
    """The input of the side-chain NOE evidence (``sidechain_noe.py``; option ``sidechain_noe``, default on): the structure of the NOESY rescue, the calibrated 15N-NOESY and the certain amides.
    None without a structure (the 13C-NOESY alone still works with the amides and the confident groups)."""
    if not (body.get("options") or {}).get("sidechain_noe", True):
        return None
    got = rescue_structure(project, body)
    if got is None:
        return None
    from . import template as T, sidechain_noe as SN
    from .calibrate import calibrate
    try:
        text, chain, _ = got
        sites, _ = T.build_sites(text, chain, seq, first)
        R = T.r_eff(T.r6_matrix(sites))
        noe15 = None
        if any(l.kind == "NOESY" for l in sc_lists):
            L = list(lists) + list(sc_lists)
            C = {l.kind: l for l in calibrate(L).apply(L)}
            noe15 = C["NOESY"].xyz[:, [C["NOESY"].axis(f) for f in ("HNOE", "N", "H")]]
        return dict(sites=sites, R=R, noe15=noe15, amides=SN.amide_table(bb.rows(first)), noe4d=_side_noe4d(project, body))
    except Exception:                                      # the evidence is optional: the side chains run without it
        return None


def _side_noe4d(project: str, body: dict) -> Optional[dict]:
    """the saved peak tables of the 4D NOESY of the project (4D tab: Pick peaks -> Save as the peak table), for the side-chain NOE evidence (option ``sidechain_4d``, default off since author):
    CN (13C-H source, amide detected) and CC (13C-H source and detected); non-diagonal peaks as (C, H source; X, H detected). None without such tables."""
    if not (body.get("options") or {}).get("sidechain_4d", False) or not project:
        return None
    from .. import peaktable as pt
    from ..nus4d import service as S4
    out = dict(cn=[], cc=[], jobs=[])
    for e in S4.list_experiments(project):
        d = os.path.join(project, str(e.get("job")))
        t = pt.load(d)
        if not t or len(t.get("dims") or []) != 4:
            continue
        labs = [x.get("axis") for x in t["dims"]]                      # direct first: F4 1H, F3 heavy (detected), F2 1H, F1 heavy (source)
        if labs[0] != "1H" or labs[2] != "1H" or labs[3] != "13C" or labs[1] not in ("15N", "13C"):
            continue
        key = "cn" if labs[1] == "15N" else "cc"
        n0 = len(out[key])
        for q in t["peaks"]:
            v = [x["ppm"] for x in q["pos"]]
            if "diagonal" in (q.get("notes") or "") or (key == "cc" and abs(v[3] - v[1]) < 0.9 and abs(v[2] - v[0]) < 0.05):
                continue
            out[key].append([v[3], v[2], v[1], v[0]])
        out["jobs"].append(dict(job=e.get("job"), kind=key.upper(), peaks=len(out[key]) - n0))
    if not out["cn"] and not out["cc"]:
        return None
    return dict(cn=out["cn"] or None, cc=out["cc"] or None, jobs=out["jobs"])


def _nh2_step(seq, first, rows, side, lists, sc_lists, bb) -> list:
    """the side-chain NH2 of Asn / Gln (``nh2.py``): HSQC pairs with one 15N, confirmed by the geminal cross peak in the 15N-TOCSY / 15N-NOESY, put on the residues by their side-chain shifts"""
    from . import nh2
    from .calibrate import calibrate
    if not any(a in "NQ" for a in seq):
        return []
    try:
        L = list(lists) + list(sc_lists)
        C = {l.kind: l for l in calibrate(L).apply(L)}
        hs = C["HSQC"].nh()
        used = np.zeros(len(hs), bool)
        xy = np.array([[r["N"], r["H"]] for r in rows if r.get("N") is not None and (r.get("p") or 0) >= 0.5])
        if len(xy):
            used = np.array([np.min(np.hypot((xy[:, 0] - n) / 0.15, (xy[:, 1] - h) / 0.01)) <= 1.0 for n, h in hs])
        pairs = nh2.find_pairs(hs, used, C)
        offs = nh2.nh2_offsets(pairs, C, xy if len(xy) else None)          # NH2 off in a spectrum? only the NH2 or the whole spectrum (the backbone amides too)?
        bb.nh2_offsets = offs
        for k, o in offs.items():
            if o.get("applied"):
                bb.warnings.append("NH2 in %s: 15N %+.2f (downfield H) / %+.2f (upfield H) ppm against the HSQC (%d NH2 protons; backbone amides %+.2f ppm 15N): %s" % (
                    k, o.get("dN1", o["dN"]), o.get("dN2", o["dN"]), o["n"], o.get("bb_dN", 0.0), o["note"]))
        return nh2.assign(pairs, seq, first, (side or {}).get("rows", []), rows, C, offs)
    except Exception as e:                                # the NH2 step must not stop the assignment
        return [dict(error="the NH2 step failed: %s" % e)]


def rescue_structure(project: str, body: dict):
    """The structure of the NOESY rescue: the structure given as the source of the expected shifts; the latest structure calculation of the project (its selected ensemble after
    water or Clean, else its template) only when the option ``rescue_use_calculation`` is set (default off). Returns (text, chain, label) or None."""
    import glob
    pr = body.get("predictor") or {}
    if pr.get("type") == "structure" and pr.get("text"):
        return pr["text"], pr.get("chain") or None, "the structure given for the expected shifts (%s)" % (pr.get("name") or "structure")
    if not (body.get("options") or {}).get("rescue_use_calculation", False):          # off by default: the structure must be given, a calculation is not borrowed unasked
        return None
    runs = sorted(glob.glob(os.path.join(paths.out_dir(project), "structure3d", "run-*"))) if project else []
    for d in runs[::-1]:
        for nm, lab in (("water-select_ensemble.pdb", "water ensemble"), ("clean-select_ensemble.pdb", "Clean ensemble")):
            f = os.path.join(d, "downloads", nm)
            if os.path.isfile(f):
                return open(f).read(), None, "the %s of the structure calculation %s" % (lab, os.path.basename(d))
        st = (_read_json(os.path.join(d, "setup.json")) or {}).get("structure") or {}
        if st.get("text"):
            return st["text"], st.get("chain") or None, "the template of the structure calculation %s" % os.path.basename(d)
    return None


def assignment_checks(project: str) -> Optional[dict]:
    """The assignment check of the latest structure calculation of the project that has one (``FINAL/assignment_check.json``, written by the structure run for the residues the NOESY
    rescue placed), or None."""
    import glob
    for d in sorted(glob.glob(os.path.join(paths.out_dir(project), "structure3d", "run-*")))[::-1] if project else []:
        doc = _read_json(os.path.join(d, "FINAL", "assignment_check.json"))
        if doc and doc.get("residues") is not None:
            return doc
    return None


def shown_p(p: float, confirmed: bool) -> float:
    """The probability shown for a residue placed by the NOESY rescue: its own value when a structure calculation confirmed it, else at most ``TENTATIVE_P``."""
    return float(p) if confirmed else min(float(p), TENTATIVE_P)


def _rescue_step(project, body, seq, first, rows, side, lists, sc_lists, c13, bb, nh2_rows) -> Optional[dict]:
    """The NOESY rescue (``rescue.py``): the 15N-NOESY (and the 13C-NOESY) with a structure check the confident placements and place free HSQC peaks on free residues; ``rows`` are updated
    in place. Option ``noesy_rescue`` (default on); nothing happens without a 15N-NOESY list or a structure."""
    from . import rescue as RS, template as T
    from .calibrate import calibrate
    if not (body.get("options") or {}).get("noesy_rescue", True):
        return None
    if not any(l.kind == "NOESY" for l in sc_lists):
        return None
    got = rescue_structure(project, body)
    if got is None:
        return dict(text="NOESY rescue not run: no structure (give a structure as the source of the expected shifts)")
    try:
        text, chain, label = got
        sites, _ = T.build_sites(text, chain, seq, first)
        r6 = T.r6_matrix(sites)
        L = list(lists) + list(sc_lists)
        C = {l.kind: l for l in calibrate(L).apply(L)}
        noe15 = C["NOESY"].xyz[:, [C["NOESY"].axis(f) for f in ("HNOE", "N", "H")]]
        n13 = next((l for l in c13 if l.kind == "NOESY13C"), None)
        noe13 = n13.xyz[:, [n13.axis(f) for f in ("HNOE", "CALI", "H")]] if n13 is not None else None
        from .spinsys import dedupe_roots
        n_h = len(dedupe_roots(next(l for l in lists if l.kind == "HSQC").xyz.copy())[0])
        sure = [dict(residue=r["residue"], N=r["N"], H=r["H"], root=r["root"]) for r in rows if r.get("root") is not None and (r.get("p") or 0) >= RS.P_SURE]
        held = {r["root"] for r in sure}
        nh2_xy = np.array([[x["N"], h] for x in nh2_rows if "error" not in x for h in (x["H1"], x["H2"])]) if nh2_rows else np.zeros((0, 2))
        free = []
        for k in range(min(n_h, len(bb.roots))):
            n, h = float(bb.roots[k, 0]), float(bb.roots[k, 1])
            if k in held or (len(nh2_xy) and np.min(np.hypot((nh2_xy[:, 0] - n) / 0.3, (nh2_xy[:, 1] - h) / 0.02)) <= 1):
                continue
            free.append((k, n, h))
        chk = assignment_checks(project)
        verdict = {}                                                       # (residue, root) -> confirmed / rejected by the latest structure calculation
        for x in (chk or {}).get("residues", []):
            if x.get("N") is None:
                continue
            d_ = np.hypot((bb.roots[:, 0] - x["N"]) / 0.15, (bb.roots[:, 1] - x["H"]) / 0.01)
            k_ = int(np.argmin(d_))
            if d_[k_] <= 1.0:
                verdict[(int(x["residue"]), k_)] = x["verdict"]
        banned = [k for k, v in verdict.items() if v == "rejected"]
        R = RS.Rescue(seq, first, sites, r6, noe15, noe13).run(sure, (side or {}).get("rows", []), free, banned=banned)
    except Exception as e:                                # the rescue must not stop the assignment
        return dict(text="NOESY rescue failed: %s" % e)
    by = {r["residue"]: r for r in rows}
    placed = {x["residue"]: x for x in R["placed"]}
    for x in R["released"]:                                                  # doubted by the NOESY but not placed elsewhere: SpinWeave's placement stays, with a note
        if x["residue"] in placed:
            continue
        by[x["residue"]].update(noe_check="doubtful", note="the NOESY check doubts this placement (score %.1f; another placement scores %.1f); kept, as nothing better was found" % (x["score"], x["better"]))
    for j, x in placed.items():
        for r in rows:                                                      # a residue that held this peak with a low probability lets it go
            if r["residue"] != j and r.get("root") == x["root"]:
                r.update(root=None, N=None, H=None, p=None, cls="not assigned", note="its peak was given to residue %d by the NOESY rescue" % j, CA=None, CB=None, CO=None, pa={})
        r = by[j]
        same = r.get("root") == x["root"]
        ok = verdict.get((j, int(x["root"]))) == "confirmed"
        p_shown = shown_p(x["p"], ok)                                      # a placement that no structure calculation confirmed is never shown as certain
        r.update(root=int(x["root"]), N=x["N"], H=x["H"], p=p_shown, p_rescue=x["p"], cls=classify(p_shown), source="noesy rescue", tentative=not ok,
                 note="placed by the NOESY rescue (score %.1f, round %d, rescue probability %.2f); %s" % (x["score"], x["round"], x["p"], ("confirmed by the structure calculation %s" % chk["run"]) if ok else
                                                                                                         "tentative until a structure calculation confirms it (probability shown capped at %.2f)" % TENTATIVE_P))
        r.setdefault("pa", {}).update(N=p_shown, H=p_shown)
        if not same:
            for k in ("CA", "CB", "CO"):
                r[k] = None
                r["pa"].pop(k, None)
    moved = [x for x in R["released"] if x["residue"] in placed and placed[x["residue"]]["root"] != x["root"]]
    doubt = [x for x in R["released"] if x["residue"] not in placed]
    new = [x for x in R["placed"] if x["residue"] not in {y["residue"] for y in R["released"]}]
    nm = lambda L: ", ".join("%s%d" % (seq[x["residue"] - first], x["residue"]) for x in L) or "none"
    conf = [x for x in R["placed"] if not by[x["residue"]].get("tentative")]
    txt = "NOESY rescue (%s): %d residue(s) newly placed (%s); %d moved to another peak (%s); %d doubted and kept (%s); confirmed by a structure calculation: %s; the others are tentative (not written into the peak tables until confirmed)%s" % (
        label, len(new), nm(new), len(moved), nm(moved), len(doubt), nm(doubt), nm(conf), ("; %d placement(s) rejected by %s not repeated" % (len(banned), chk["run"])) if banned else "")
    return dict(structure=label, placed=R["placed"], released=R["released"], rates=R["rates"], text=txt, check=(chk or {}).get("run"), banned=[list(b_) for b_ in banned])


def prior_roots(table: dict, seq: str, first: int) -> list:
    """The assignments that an HSQC table already has (typed in Poky, imported, made by hand; not the labels of an earlier SpinWeave run): ``[(15N, 1H, position in seq)]``. An assignment whose residue
    letter does not agree with the sequence is not used."""
    axes = [d.get("axis") for d in table.get("dims", [])]
    if "1H" not in axes or "15N" not in axes:
        return []
    ih, inn = axes.index("1H"), axes.index("15N")
    out = []
    for q in table.get("peaks", []):
        a = q.get("assignment") or {}
        if not pt.is_assigned(a) or a.get("source") in ("spinweave", "autonoe"):
            continue
        j = int(a["resn"]) - first
        letter = pt.AA1.get((a.get("resname") or "").upper(), "")
        pos = q.get("pos") or []
        if 0 <= j < len(seq) and (not letter or letter == seq[j]) and len(pos) > max(ih, inn) and pos[ih].get("ppm") is not None and pos[inn].get("ppm") is not None:
            out.append((float(pos[inn]["ppm"]), float(pos[ih]["ppm"]), j))
    return out


def _noesy_step(project, body, seq, first, rows, side, spectra, used) -> Optional[dict]:
    """The NOESY assignment of a SpinWeave run: autoNOE (``pheasant_nmr.autonoe``) is called with the assigned atoms of this run, the offsets of every spectrum and the template structure (the structure
    given as the source of the expected shifts). Its result is kept in ``<project>/PheasantNMR/autonoe.json`` (the autoNOE tab shows it); here only the numbers. None when no NOESY table was ticked."""
    lists = [dict(job=u["job"], kind=u["kind"]) for u in used if u["kind"] in ("NOESY", "NOESY13C")]
    if not lists:
        return None
    pr = body.get("predictor") or {}
    if pr.get("type") != "structure" or not pr.get("text"):
        return dict(error="NOESY tables were ticked, but the NOESY assignment needs the template structure: choose a structure (PDB / mmCIF) as the source of the expected shifts. autoNOE was not run.")
    try:
        from ..autonoe import service as ano
        try:
            prior, psrc = side_chain_prior(project, body, seq, first)
        except Exception as e:
            prior, psrc = None, "typical shifts (%s)" % e
        offs = {x["job"]: x.get("offsets") or {} for x in spectra}
        a = ano.run_with(project, seq=seq, first=first, result_like=dict(rows=rows, sidechain=side), offsets_by_job=offs, lists=lists,
                         structure=dict(text=pr["text"], chain=pr.get("chain") or None, name=pr.get("name") or "", source=pr.get("source") or "crystal"), options=dict(min_p=0.5),
                         source_note="the SpinWeave run just made", prior=prior, prior_source=psrc)
        return dict(summary=a["result"]["summary"], warnings=a["result"]["warnings"], file=ano.RESULT_NAME, structure=a["inputs"]["structure"])
    except Exception as e:
        return dict(error="autoNOE: %s" % e)


def _sw13_backbone(project: str, used: list) -> dict:
    """{CA, CB: the 13C spectral width (ppm) in which the atom may be folded}: CB is seen only in HNCACB / CBCA(CO)NH (the narrowest of them); CA in all CA lists (folded only when
    it is folded in every one: the widest)"""
    from . import folded as FO
    sw = {}
    for u in used:
        if u["kind"] in ("HNCA", "HNcoCA", "CBCANH", "CBCAcoNH"):
            try:
                w = FO.sw_13c(_expdir(project, u["job"]))
            except ValueError:
                w = None
            if w:
                sw[u["kind"]] = w
    out = {}
    cb = [w for k, w in sw.items() if k in ("CBCANH", "CBCAcoNH")]
    if cb:
        out["CB"] = min(cb)
    if sw:
        out["CA"] = max(sw.values())
    return out


def fold_decision(project: str, body: dict) -> dict:
    """The person's answer to a folded-peak question: body {residue, accept, atom (N, CA, CB; default N)}; the saved result is updated (rows and the decisions)."""
    from . import folded as FO
    out = load_result(project)
    if not out:
        raise ValueError("no SpinWeave result in this project")
    F = FO.decide(out, int(body["residue"]), bool(body.get("accept")), atom=str(body.get("atom") or "N"))
    p = result_path(project)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh)
    os.replace(tmp, p)
    return dict(folded=F)


def reference_check(rows: list, seq: str, first: int, predictor_offsets: dict, pname: str) -> dict:
    """0.7.5: the possible drift of the 13C baseline, reported for every run (also when the spectra were referenced to DSS / water); applying it is the
    person's choice (``reference_apply``). ``predictor``: the offsets of the data against the predictor (used only to score); ``lacs``: the LACS-like check of the assigned CA / CB / CO."""
    from . import lacs as LA
    res = [dict(residue=r["residue"], CA=r.get("CA") if (r.get("pa") or {}).get("CA", r.get("p") or 0) >= 0.9 else None,
                CB=r.get("CB") if (r.get("pa") or {}).get("CB", r.get("p") or 0) >= 0.9 else None, CO=r.get("CO") if (r.get("pa") or {}).get("CO", r.get("p") or 0) >= 0.9 else None)
           for r in rows if r.get("N") is not None]
    return dict(predictor=dict(offsets={k: round(float(v), 2) for k, v in (predictor_offsets or {}).items()}, name=pname,
                               note="the data against the predictor (%s): used to score the assignment only, the shifts are reported as measured" % pname),
                lacs=LA.estimate(res, seq, first), applied=None)


def _shift_result(out: dict, cali: float, co: float) -> None:
    """add ``cali`` to every aliphatic carbon (backbone CA / CB, side-chain carbons) and ``co`` to every CO of a saved result, and the same to the 13C offsets of its spectra
    (so that the spectra still map onto the shifts)"""
    R = out["result"]
    for r in R.get("rows", []):
        for k, d in (("CA", cali), ("CB", cali), ("CO", co)):
            if r.get(k) is not None:
                r[k] = float(r[k]) + d
    side = R.get("sidechain") or {}
    for x in side.get("rows", []):
        if x.get("C") is not None:
            x["C"] = float(x["C"]) + cali
    for e in R.get("spectra", []) or []:
        o = e.get("offsets") or {}
        for k, d in (("CALI", cali), ("C2", cali), ("CO", co)):
            if k in o and o[k] is not None:
                o[k] = float(o[k]) + d
    for e in (side.get("spectra") or {}).values():
        o = e.get("offsets") or {}
        if o.get("CALI") is not None:
            o["CALI"] = float(o["CALI"]) + cali


def reference_apply(project: str, body: dict) -> dict:
    """The person's choice about the 13C reference check: body {apply: true, CALI, CO} moves the shifts of the saved result by MINUS the given offsets (default: the suggested ones);
    {apply: false} undoes what was applied. The result keeps what was applied (``reference_check.applied``)."""
    out = load_result(project)
    if not out:
        raise ValueError("no SpinWeave result in this project")
    R = out["result"]
    rc = R.get("reference_check")
    if rc is None:
        I = out["inputs"]
        rc = R["reference_check"] = reference_check(R["rows"], I["sequence"], int(I["first"]), R.get("offsets") or {}, str(I.get("predictor") or ""))
    cur = rc.get("applied") or {}
    if cur:                                                           # first undo what is applied
        _shift_result(out, -float(cur.get("CALI", 0.0)), -float(cur.get("CO", 0.0)))         # ``applied`` holds what was added
        rc["applied"] = None
    if body.get("apply"):
        sug = (rc.get("lacs") or {}).get("suggest") or {}
        cali = float(body["CALI"]) if body.get("CALI") is not None else float(sug.get("CALI", 0.0))
        co = float(body["CO"]) if body.get("CO") is not None else float(sug.get("CO", 0.0))
        if abs(cali) > 5 or abs(co) > 5:
            raise ValueError("an offset of more than 5 ppm: check the processing (13C reference) instead")
        _shift_result(out, -cali, -co)
        rc["applied"] = dict(CALI=-cali, CO=-co, when=time.strftime("%Y-%m-%d %H:%M"), source="LACS-like check" if body.get("CALI") is None else "given")
    p = result_path(project)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh)
    os.replace(tmp, p)
    return dict(reference_check=rc)


def noematch_check(project: str, body: dict) -> dict:
    """can the optional NOEmatch prior be made for this run (the page asks when the box is ticked)? ``dict(ok, missing, notes, inputs, model)``"""
    from ..noematch import prior as NP
    return NP.check(project, body)


def run(project: str, body: dict) -> dict:
    """Assign. ``body``: sequence, first (number of the first residue), predictor {type: random-coil | s2cs | nef, text}, lists [{job, kind}] (exactly one HSQC), options {noe, unfold_hnn, signed}."""
    pr = body.get("predictor") or {}
    if pr.get("type") == "structure" and not (body.get("sequence") or "").strip():          # no sequence typed: the one of the chain of the structure
        from ..structure import s2cs_service
        info = s2cs_service.inspect(pr.get("text") or "", pr.get("name") or "")
        ch = next((c for c in info["chains"] if c["id"] == pr.get("chain")), info["chains"][0] if len(info["chains"]) == 1 else None)
        if ch is None:
            raise ValueError("the structure has %d chains: choose one" % len(info["chains"]))
        body = dict(body, sequence=ch["sequence"], first=ch["first"])
    seq = clean_sequence(body.get("sequence", ""))
    first = int(body.get("first") or 1)
    chosen = body.get("lists") or []
    kinds = [c.get("kind") for c in chosen]
    if kinds.count("HSQC") != 1:
        raise ValueError("choose exactly one 15N-HSQC list (its peaks are the roots of the assignment); %d chosen" % kinds.count("HSQC"))
    if any(k not in EXPERIMENTS and k not in AROMATIC for k in kinds):
        raise ValueError("unknown kind of experiment: %s" % ", ".join(sorted({k for k in kinds if k not in EXPERIMENTS and k not in AROMATIC})))
    if any(k in CARBON_SIDE for k in kinds) and "HSQC13C" not in kinds:
        raise ValueError("the side-chain step needs a 13C-HSQC list (its peaks are the CH groups); HCCH-TOCSY, CCH-TOCSY and 13C-NOESY alone are not enough")
    dup = sorted({k for k in kinds if k in ONLY_ONCE and kinds.count(k) > 1})
    if dup:
        raise ValueError("more than one list of %s: use one of each kind" % ", ".join(dup))
    if not any(k in BACKBONE for k in kinds):
        raise ValueError("choose at least one triple-resonance list (HNCA, HN(CO)CA, HNCACB, CBCA(CO)NH, HNCO or HN(CA)CO)")
    lists, hnn_lists, sc_lists, c13, used = [], [], [], [], []
    aro: Dict[str, dict] = {}
    fixed_xy: list = []
    soft_xy: list = []
    mode_prior = (body.get("options") or {}).get("prior_assignment") or "ignore"          # ignore | consider (strong evidence) | preserve (fixed)
    keep_prior = mode_prior in ("preserve", "consider")
    for c in chosen:
        d = _expdir(project, c["job"])
        t = pt.load(d)
        if not t:
            raise ValueError("job %s has no saved peak table" % c["job"])
        if c["kind"] in AROMATIC:                                           # 2D aromatic tables: read by aromatic.py after the backbone and the side chains
            aro[c["kind"]] = t
            used.append(dict(job=c["job"], kind=c["kind"], n_peaks=len(t.get("peaks") or []), name=c["kind"]))
            continue
        seen_k = [u["kind"] for u in used]
        nm = c["job"] if c["kind"] == "HNCANNH" else c["kind"] if c["kind"] not in seen_k else "%s [%s]" % (c["kind"], c["job"])    # a second list of a kind: named with its job
        pl = table_to_peaklist(t, c["kind"], name=nm, source=c["job"])
        (c13 if c["kind"] in CARBON_SIDE else hnn_lists if c["kind"] == "HNCANNH" else sc_lists if c["kind"] in SIDE_CHAIN else lists).append(pl)
        used.append(dict(job=c["job"], kind=c["kind"], n_peaks=len(pl), name=nm))
        if keep_prior and c["kind"] == "HSQC":
            known = prior_roots(t, seq, first)
            fixed_xy, soft_xy = (known, []) if mode_prior == "preserve" else ([], known)
    n_manual = len(fixed_xy) + len(soft_xy)                              # the assignments the person gave (prior_assignment), before any NOEmatch label
    nm_pack = nm_kept = nm_dropped = None
    if (body.get("options") or {}).get("noematch_prior"):                # optional, off by default: NOEmatch's amide placements as soft labels (noematch/prior.py)
        from ..noematch import prior as NP
        nm_pack = NP.labels(project, body, seq, first, next(c["job"] for c in chosen if c.get("kind") == "HSQC"))
        nm_kept, nm_dropped = NP.without_conflicts(nm_pack["labels"], list(fixed_xy) + list(soft_xy))
        soft_xy = list(soft_xy) + nm_kept
    lists.sort(key=lambda p: 0 if p.kind == "HSQC" else 1)
    fold_notes = _unfold_15n(project, lists, sc_lists + hnn_lists)        # HN 3D with a narrower 15N window than the 15N-HSQC (folded amides) back to the true 15N
    mu, sg, pname = _predictor(project, body, seq)
    o = body.get("options") or {}
    t0 = time.time()
    res = run_backbone(lists, seq, mu, sg, hnn_lists=hnn_lists, sidechain_lists=sc_lists, signed=o.get("signed", True), unfold_hnn=bool(o.get("unfold_hnn")), use_noe=bool(o.get("noe")), fixed_xy=fixed_xy, soft_xy=soft_xy)
    rows = res.rows(first)
    res.warnings.extend(fold_notes)
    side = None
    crossfill = []
    if c13:
        side = run_side_chains(project, body, seq, first, res, lists, sc_lists, c13)
        if side and side.get("rows"):                                       # a CA / CB the HN-based spectra did not give, from the HCCH / CCH-TOCSY and C(CO)NH (crossfill.py)
            from . import crossfill as CF
            crossfill = CF.fill(rows, side["rows"])
            CF.protons(rows, side["rows"])
    if aro:                                                                 # aromatic ring HD / HE (and their carbons) from the CB of the backbone (aromatic.py)
        from . import aromatic as ARO
        if side is None:
            res.warnings.append("aromatic rings: the side-chain step (a 13C-HSQC) is needed to place them; not done")
        else:
            ar = ARO.assign(rows, aro, seq, first)
            side["rows"] = list(side.get("rows") or []) + ar["rows"]
            side["aromatic"] = ar["report"]
            if ARO.text(ar["report"]):
                res.warnings.append(ARO.text(ar["report"]))
    try:                                                                    # is the aromatic ring range in the data at all (aromatic_coverage.py)
        from .. import aromatic_coverage as AC
        cov = AC.check(project, used, seq) if side is not None else None
        if cov:
            side["aromatic_coverage"] = cov
            if not cov["covered"]:
                res.warnings.append(cov["lines"][0] + " - " + cov["lines"][-1].strip())
    except Exception as e:
        res.warnings.append("aromatic ring range not checked (%s)" % e)
    link_rep = None
    try:                                                                    # every sequential link checked by the HNCANNH and the carbons (links.py)
        from . import links as LK
        link_rep = LK.check(rows, res.roots, hnn_lists, unfold=bool(o.get("unfold_hnn")))
        if LK.text(link_rep):
            res.warnings.append(LK.text(link_rep))
    except Exception as e:
        link_rep = dict(error=str(e))
    spectra = []                                        # every spectrum that was used: the offsets added to its axes (calibration against the others, the absolute 13C offset against the predictor)
    for u in used:
        name = u.get("name") or (u["job"] if u["kind"] == "HNCANNH" else u["kind"])
        e = dict(job=u["job"], kind=u["kind"], n_peaks=u["n_peaks"], offsets=dict(res.spectra_offsets.get(name, {})), status="used", note="")
        if side and u["kind"] in (side.get("spectra") or {}):
            x = side["spectra"][u["kind"]]
            e.update(offsets=x["offsets"], status=x.get("status", "used"), note=x["note"])
        spectra.append(e)
    try:                                                                    # a mirrored 15N axis of a saved 3D list is only warned about (listaxis.py)
        from . import listaxis
        for u in used:
            if u["kind"] in ("HSQC", "HSQC13C") or u["kind"] in CARBON_SIDE:
                continue
            ax = listaxis.check(project, u["job"], next(c["job"] for c in chosen if c.get("kind") == "HSQC"))
            if ax and ax["level"] == "mirrored":
                res.warnings.append(ax["text"])
    except Exception:
        pass
    nh2_rows = _nh2_step(seq, first, rows, side, lists, sc_lists, res)
    rescue_info = _rescue_step(project, body, seq, first, rows, side, lists, sc_lists, c13, res, nh2_rows)
    if rescue_info and rescue_info.get("text"):
        res.warnings.append(rescue_info["text"])
    try:                                                                    # the assignment summary (summary.py): completeness by atom, explained peaks by spectrum
        from . import summary as SUM
        asum = dict(atoms=SUM.completeness(rows, (side or {}).get("rows", []), [x for x in (nh2_rows or []) if "error" not in x], seq, first),
                    spectra=SUM.peak_counts(project, used, dict(rows=rows, sidechain=side), {x["job"]: x.get("offsets") or {} for x in spectra}, seq, first,
                                            nh2_rows=[x for x in (nh2_rows or []) if "error" not in x], nh2_offsets=getattr(res, "nh2_offsets", None)), min_p=SUM.MIN_P)
    except Exception as e:
        asum = dict(error=str(e))
    folded_info = None
    try:                                                                    # folded 15N peaks: candidates, the person's earlier answers re-applied (folded.py)
        from . import folded as FO
        hsqc_job = next(u["job"] for u in used if u["kind"] == "HSQC")
        prior_n, _ = side_chain_prior(project, body, seq, first)
        old = (load_result(project) or {}).get("result", {}).get("folded") or {}
        cand = FO.candidates(rows, prior_n, FO.sw_15n(_expdir(project, hsqc_job)))
        sw13 = _sw13_backbone(project, used)                                # CA / CB seen folded in a narrow 13C window (ICV84 jobs 23 / 24: Thr CB at ~20 ppm)
        for atom in ("CA", "CB"):
            cand += FO.candidates(rows, prior_n, sw13.get(atom), atom=atom)
        folded_info = dict(candidates=FO.apply(rows, cand, old.get("decisions") or {}), decisions=old.get("decisions") or {}, sw=FO.sw_15n(_expdir(project, hsqc_job)), sw13=sw13)
    except Exception as e:
        folded_info = dict(error=str(e), candidates=[], decisions={})
    from . import score as sc_
    sc_.apply(rows, seq, side, first)
    ov = overall(rows)
    nums = sc_.numbers(rows, ov, side)
    noesy = _noesy_step(project, body, seq, first, rows, side, spectra, used)
    if noesy and noesy.get("summary"):
        nums["noesy_completeness_pct"] = noesy["summary"]["assigned_pct"]
        nums["noesy_success_pct"] = noesy["summary"]["success_pct"]
    nm_pos = {x[2] for x in (nm_kept or [])}                           # the prior_check of the person's own assignments stays theirs; NOEmatch's labels are reported in result.noematch_prior
    pc_manual = [x for x in (res.prior_check or []) if not (x.get("how") == "considered" and x.get("given") in nm_pos)] if nm_pack is not None else res.prior_check
    out = dict(format=FORMAT, version=1, saved=time.strftime("%Y-%m-%dT%H:%M:%S"),
               inputs=dict(sequence=seq, first=first, predictor=pname, lists=used, options=dict(noe=bool(o.get("noe")), noesy_rescue=bool(o.get("noesy_rescue", True)), unfold_hnn=bool(o.get("unfold_hnn")), signed=o.get("signed", True), prior_assignment=mode_prior if keep_prior else "ignore", prior_given=n_manual, noematch_prior=bool(nm_pack),
                                                                              sidechain_method=o.get("sidechain_method", "v3"), sidechain_noe=o.get("sidechain_noe", True), sidechain_4d=o.get("sidechain_4d", False),
                                                                              sidechain_tocsy_pick=o.get("sidechain_tocsy_pick", ["CCHTOCSY"]))),
               result=dict(rows=rows, summary=res.summary(), prior_check=pc_manual, noesy=noesy, overall=ov, numbers=nums, caveats=caveat_regions(rows), offsets=res.offsets, warnings=res.warnings, calibration=res.calibration, n_roots=int(len(res.roots)), n_assigned=int(len(res.decision)),
                           seconds=round(time.time() - t0, 1), hsqc_job=next(u["job"] for u in used if u["kind"] == "HSQC"), sidechain=side, spectra=spectra, nh2=nh2_rows, nh2_offsets=getattr(res, "nh2_offsets", None), rescue=rescue_info, assignment_summary=asum, folded=folded_info, crossfill=crossfill, links=link_rep))
    if nm_pack is not None:                                              # what happened to NOEmatch's labels (agreed / conflicting / not placed), kept apart from SpinWeave's own confidence
        from ..noematch import prior as NP
        out["result"]["noematch_prior"] = NP.report(nm_pack, nm_kept, nm_dropped, res.prior_check, first)
        c = out["result"]["noematch_prior"]
        res.warnings.append("NOEmatch prior: %d labels used (soft, bonus %g): SpinWeave kept %d, the experiments overruled %d, %d not placed" % (c["labels_used"], c["bonus"], c["agreed"], c["conflicting"], c["not_placed"]))
    try:
        out["result"]["reference_check"] = reference_check(rows, seq, first, res.offsets, pname)
    except Exception as e:                                            # a report: never fails the run
        out["result"]["reference_check"] = dict(error=str(e))
    p = result_path(project)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh)
    os.replace(tmp, p)
    return out


BACKUP_DIR = "before-spinweave"


def writeback(project: str, body: dict) -> dict:
    """Return the assignment of the last run to the peak tables of the experiments that took part: every peak that sits on an assigned atom gets its assignment (see ``writeback.py``).
    ``body``: ``mode`` = ``preserve`` (peaks that already have an assignment of another source are left as they are, the default) or ``ignore`` (they are replaced), ``min_p`` (the least
    probability of an atom that is used, default 0.5), ``jobs`` (default: every experiment of the run). The table of a job is copied to ``<job>/PheasantNMR/before-spinweave/peaks.json`` the first time."""
    import shutil
    from . import writeback as wb
    run_ = load_result(project)
    if run_ is None:
        raise ValueError("there is no result yet: run SpinWeave first")
    mode = body.get("mode") or "preserve"
    if mode not in ("preserve", "ignore"):
        raise ValueError("mode: preserve | ignore")
    min_p = float(body.get("min_p", 0.5))
    I, R = run_["inputs"], run_["result"]
    if not body.get("tentative"):                                       # residues placed by the NOESY rescue and not confirmed by a structure calculation are not written
        R = dict(R, rows=[(dict(r, p=None) if r.get("tentative") else r) for r in R["rows"]])
    A = wb.Assigned(R, I["sequence"], int(I["first"]), min_p)
    offs = {x["job"]: x.get("offsets") or {} for x in R.get("spectra", [])}
    want = set(body.get("jobs") or [u["job"] for u in I["lists"]])
    out = []
    for u in I["lists"]:
        kind, job = u["kind"], u["job"]
        if job not in want:
            continue
        if kind not in wb.EXPECT and kind not in ("HSQC13C", "HCCHTOCSY", "CCHTOCSY", "NOESY13C"):
            out.append(dict(job=job, kind=kind, skipped="this kind of experiment is not labelled (the NOESY assignment is not done yet)"))
            continue
        d = _expdir(project, job)
        t = pt.load(d)
        if not t:
            continue
        bk = os.path.join(paths.out_dir(d), BACKUP_DIR, "peaks.json")
        if not os.path.isfile(bk):
            os.makedirs(os.path.dirname(bk), exist_ok=True)
            shutil.copy2(pt.peaks_path(d), bk)
        n = wb.label_table(t, kind, A, offs.get(job, {}), mode, EXPERIMENTS[kind], _AXIS)
        if kind == "HSQC" and R.get("nh2"):                    # the side-chain NH2 of Asn / Gln on the peaks that no backbone amide took
            n["nh2"] = wb.label_nh2(t, [x for x in R["nh2"] if "error" not in x], A, offs.get(job, {}), mode, EXPERIMENTS[kind], _AXIS, min_p)
        pt.save(d, t)
        out.append(dict(job=job, kind=kind, **n))
    return dict(mode=mode, min_p=min_p, jobs=out, labelled=sum(x.get("labelled", 0) for x in out), preserved=sum(x.get("preserved", 0) for x in out), replaced=sum(x.get("replaced", 0) for x in out))


def result_path(project: str) -> str:
    return os.path.join(paths.out_dir(project), RESULT_NAME)


def load_result(project: str) -> Optional[dict]:
    p = result_path(project)
    if not project or not os.path.isfile(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def recheck_cnnshift(project: str) -> list:
    """the residues the project's CNNShift result marks atypical (or with a CA / CB far outside their type), rechecked (recheck.py: side-chain spectra, then CNNShift's
    residue-type check of each candidate); a resolved residue gets its value in the saved
    SpinWeave result (``rows[i]["recheck"]`` keeps the old one), every record goes to ``result["recheck"]``. Returns the records."""
    from . import recheck as RK
    from ..structure import service as csn
    doc = load_result(project)
    cn = (csn.load_result(project) or {}).get("result") or {}
    if not doc or not cn:
        return []
    rows = doc["result"]["rows"]
    side = (doc["result"].get("sidechain") or {}).get("rows") if doc["result"].get("sidechain") else None
    recs = RK.recheck(rows, RK.flagged_from_cnnshift(cn), side, RK.cnn_judge(rows, side))
    doc["result"]["recheck"] = recs
    p = result_path(project)
    with open(p + ".tmp", "w") as fh:
        json.dump(doc, fh)
    os.replace(p + ".tmp", p)
    return recs


COLUMNS = ["residue", "aa", "N", "H", "p", "class", "consensus", "root"]


def rows_to_csv(rows: list) -> str:
    lines = [",".join(COLUMNS)]
    for r in rows:
        lines.append(",".join([str(r["residue"]), r["aa"], "" if r["N"] is None else "%.3f" % r["N"], "" if r["H"] is None else "%.4f" % r["H"], "" if r["p"] is None else "%.3f" % r["p"],
                               r["cls"], "" if r["consensus"] is None else "%.2f" % r["consensus"], "" if r["root"] is None else str(r["root"])]))
    return "\n".join(lines) + "\n"


def rows_to_shift_stats(rows: list, min_p: float = 0.0) -> str:
    """the assigned backbone shifts with their statistics over every observation: residue, aa, atom, shift (the assignment's value), mean, SD, n, the
    probability behind it and the lists that saw it"""
    lines = ["residue,aa,atom,shift,mean,sd,n,p,lists"]
    for r in rows:
        st = r.get("stats") or {}
        for atom in ("N", "H", "HA", "HA2", "HA3", "CA", "CB", "CO"):
            v = r.get(atom)
            if v is None:
                continue
            pa = (r.get("pa") or {}).get(atom)
            if pa is not None and pa < min_p:
                continue
            x = st.get(atom) or {}
            if not x and (r.get("support") or {}).get(atom):                 # no mean / SD (one value): the spectra that saw it
                x = dict(n=r["support"][atom]["n"], src=r["support"][atom]["lists"])
            lines.append("%d,%s,%s,%.4f,%s,%s,%s,%s,%s" % (r["residue"], r["aa"], "C" if atom == "CO" else atom, v, "%.4f" % x["mean"] if x.get("mean") is not None else "", "%.4f" % x["sd"] if x.get("sd") is not None else "",
                                                         x.get("n", ""), "" if pa is None else "%.3f" % pa, " ".join(x.get("src", []))))
    return "\n".join(lines) + "\n"


_THREE = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR", W="TRP", Y="TYR", V="VAL")


def rows_to_shifts(rows: list, min_p: float = 0.5) -> str:
    """The assigned shifts as a chemical shift table that CNNShift reads: resnum, resname, atom (N, H, CA, CB, C), shift. Every shift has the probability of the root behind it (``pa``): those of at
    least ``min_p`` are written, so the shifts of a proline (from the next residue) are in when that residue is assigned with enough confidence."""
    lines = ["resnum,resname,atom,shift"]
    for r in rows:
        for atom, key in (("N", "N"), ("H", "H"), ("CA", "CA"), ("CB", "CB"), ("C", "CO")):
            pa = (r.get("pa") or {}).get(key)
            if r[key] is not None and pa is not None and pa >= min_p:
                lines.append("%d,%s,%s,%.3f" % (r["residue"], _THREE[r["aa"]], atom, r[key]))
    return "\n".join(lines) + "\n"


def rows_to_table(rows: list, min_p: float = 0.5) -> dict:
    """The assigned HSQC peaks (probability >= ``min_p``) as a Pheasant NMR peak table (dims 1H, 15N; label ``M1N-H``)."""
    t = pt.new_table(dims=[dict(axis="1H"), dict(axis="15N")], name="autoassign")
    for r in rows:
        if r["p"] is None or r["p"] < min_p:
            continue
        q = pt.new_peak(len(t["peaks"]) + 1, [r["H"], r["N"]], label="%s%dN-H" % (r["aa"], r["residue"]))
        q["notes"] = "autoassign p=%.2f (%s)" % (r["p"], classify(r["p"]))
        q["origin"] = dict(kind="autoassign", method="backbone")
        t["peaks"].append(q)
    return t


def rows_to_full_csv(rows: list) -> str:
    """every residue with everything the run knows: residue, aa,
    class, probability, consensus, root, then per atom (N, H, HA, HA2, HA3, CA, CB, CO) the shift, its probability, SD and n over the observations and the lists that saw
    it, and the notes (source such as the NOESY rescue, tentative, the HN(CA)NNH / NOE check, a folded 15N, the note of the run)"""
    import csv as _csv
    import io as _io
    atoms = ("N", "H", "HA", "HA2", "HA3", "CA", "CB", "CO")
    head = ["residue", "aa", "class", "p", "consensus", "root"]
    for a in atoms:
        head += [a, a + "_p", a + "_sd", a + "_n", a + "_lists"]
    head += ["source", "tentative", "noe_check", "N_observed", "note"]
    f = _io.StringIO()
    w = _csv.writer(f, lineterminator="\n")
    w.writerow(head)
    num = lambda v, d: "" if v is None else ("%." + str(d) + "f") % v
    for r in rows:
        st, sup, pa = r.get("stats") or {}, r.get("support") or {}, r.get("pa") or {}
        row = [r["residue"], r.get("aa", ""), r.get("cls", ""), num(r.get("p"), 3), num(r.get("consensus"), 2), "" if r.get("root") is None else r["root"]]
        for a in atoms:
            x = st.get(a) or {}
            s_ = sup.get(a) or {}
            row += [num(r.get(a), 4 if a.startswith("H") else 3), num(pa.get(a), 3), num(x.get("sd"), 4), x.get("n", s_.get("n", "")),
                    " ".join(x.get("src") or s_.get("lists") or [])]
        row += [r.get("source", ""), "yes" if r.get("tentative") else "", r.get("noe_check", "") or "", num(r.get("N_obs"), 3), (r.get("note") or "").replace("\n", " ")]
        w.writerow(row)
    return f.getvalue()


def side_chain_full_csv(rows: list) -> str:
    """every side-chain atom with its probabilities (Pf: the shift is real, Pa: the peak is this atom's, p = min), status, evidence, the expected shifts and the
    atoms it is shared with"""
    import csv as _csv
    import io as _io
    f = _io.StringIO()
    w = _csv.writer(f, lineterminator="\n")
    w.writerow(["residue", "resname", "carbon", "proton", "C", "H", "p", "Pf", "Pa", "status", "C_confirmed", "H_confirmed", "evidence", "expected_C", "expected_H",
                "C_source", "shared_with"])
    num = lambda v, d: "" if v is None else ("%." + str(d) + "f") % v
    for r in rows:
        sup = r.get("supported") or (None, None)
        w.writerow([r["residue"], r.get("resname", ""), r.get("carbon", ""), r.get("tag", ""), num(r.get("C"), 3), num(r.get("H"), 4), num(r.get("p"), 3), num(r.get("pf"), 3),
                    num(r.get("pa"), 3), r.get("status", ""), "" if sup[0] is None else int(sup[0]), "" if sup[1] is None else int(sup[1]), " ".join(r.get("evidence") or []),
                    num(r.get("prior_C"), 2), num(r.get("prior_H"), 3), r.get("C_source", ""), " ".join("%s%s%s" % tuple(x) for x in r.get("shared_with") or [])])
    return f.getvalue()


def side_chain_csv(rows: list, min_p: float = 0.0) -> str:
    """The side-chain atoms: residue, residue name, carbon, x / y (the two protons of a CH2 are not told apart), C and H of the CH group, probability, whether the 15N-edited data of the residue
    confirm the C and the H.  Atoms with a probability below ``min_p`` are left out."""
    lines = ["residue,resname,carbon,proton,C,H,p,C_confirmed,H_confirmed"]
    for r in rows:
        if r["C"] is None or r["p"] < min_p:
            continue
        sup = r.get("supported") or (None, None)
        lines.append("%d,%s,%s,%s,%.3f,%.4f,%.3f,%s,%s" % (r["residue"], r["resname"], r["carbon"], r["tag"], r["C"], r["H"], r["p"], "" if sup[0] is None else int(sup[0]), "" if sup[1] is None else int(sup[1])))
    return "\n".join(lines) + "\n"


def export(project: str, fmt: str, min_p: float = 0.5):
    """``(text, mime, filename)`` of the last run: ``csv`` (every residue) or ``poky`` (the assigned HSQC peaks as a Sparky / POKY list)."""
    run_ = load_result(project)
    if run_ is None:
        raise ValueError("there is no result yet: run the assignment first")
    rows = run_["result"]["rows"]
    if fmt == "csv":
        return rows_to_csv(rows), "text/csv", "autoassign_backbone.csv"
    if fmt == "poky":
        text, _ = peakio.write_poky(rows_to_table(rows, min_p))
        return text, "text/plain", "autoassign_backbone.list"
    if fmt == "report":                                                 # the full report (fullreport.py), every section; the backbone-only text before
        from . import fullreport
        from .. import __version__
        return fullreport.full_report(run_, __version__), "text/plain", "spinweave_report.txt"
    if fmt == "shifts":
        return rows_to_shifts(rows, min_p), "text/csv", "autoassign_backbone_shifts.csv"
    if fmt == "stats":
        return rows_to_shift_stats(rows, 0.0), "text/csv", "autoassign_backbone_shift_stats.csv"
    if fmt == "sidechain":
        sd = run_["result"].get("sidechain")
        if not sd:
            raise ValueError("this run has no side-chain step: add a 13C-HSQC list and run again")
        return side_chain_csv(sd["rows"], min_p), "text/csv", "autoassign_sidechain.csv"
    if fmt == "full":                                                   # everything per residue
        return rows_to_full_csv(rows), "text/csv", "assignment_backbone_full.csv"
    if fmt == "sidechain_full":
        sd = run_["result"].get("sidechain")
        if not sd:
            raise ValueError("this run has no side-chain step: add a 13C-HSQC list and run again")
        return side_chain_full_csv(sd["rows"]), "text/csv", "assignment_sidechain_full.csv"
    raise ValueError("format: csv | full | poky | report | shifts | stats | sidechain | sidechain_full")


def assignment_summary(project: str) -> dict:
    """The assignment summary (``summary.py``) of the saved result: the one stored with the run, else computed now from it (a result of an earlier version)."""
    from . import summary as SUM
    run_ = load_result(project)
    if run_ is None:
        raise ValueError("there is no SpinWeave result yet")
    I, R = run_["inputs"], run_["result"]
    if R.get("assignment_summary") and not R["assignment_summary"].get("error") and all("noise" in x for x in R["assignment_summary"].get("spectra") or [{}]):
        return R["assignment_summary"]                                    # older summaries (without explained / unused / noise) are computed again
    nh2 = [x for x in (R.get("nh2") or []) if "error" not in x]
    return dict(atoms=SUM.completeness(R["rows"], (R.get("sidechain") or {}).get("rows", []), nh2, I["sequence"], int(I["first"])),
                spectra=SUM.peak_counts(project, I["lists"], dict(rows=R["rows"], sidechain=R.get("sidechain")), {x["job"]: x.get("offsets") or {} for x in R.get("spectra", [])},
                                        I["sequence"], int(I["first"]), nh2_rows=nh2, nh2_offsets=R.get("nh2_offsets")), min_p=SUM.MIN_P)
