"""The person's projects (a project setting before every panel, data folders added now
or months later, switch projects).

A project is a folder. Two kinds:
* ``combined`` (new projects): a folder of its own; the chosen experiments of one or more data folders are job folders in it whose raw files are links
  (``multiproject.py``); every result is written into the project, the data folders are only read;
* ``folder`` (a folder that was used before): the data folder itself is the project, as before (its results stay where they are).

The list of projects is ``<config>/pheasant/projects.json`` (``userdirs.config_dir``): name, path, kind, created, last opened. Nothing in a project is changed by
removing it from the list."""
from __future__ import annotations

import json
import os
import re
import time
from typing import List, Optional

from . import userdirs

LIST_NAME = "projects.json"


def _list_path() -> str:
    return os.path.join(userdirs.config_dir(), LIST_NAME)


def _load() -> List[dict]:
    try:
        d = json.load(open(_list_path()))
        return [p for p in d.get("projects", []) if isinstance(p, dict) and p.get("path")]
    except (OSError, ValueError):
        return []


def _save(items: List[dict]) -> None:
    os.makedirs(os.path.dirname(_list_path()), exist_ok=True)
    tmp = _list_path() + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(dict(format="pheasant-projects", projects=items), fh, indent=1)
    os.replace(tmp, _list_path())


def _experiments(path: str) -> int:
    from . import paths
    from .phaser import is_bruker
    try:
        return sum(1 for n in os.listdir(path) if not n.startswith(".") and paths.safe_label(n) and is_bruker(os.path.join(path, n)))
    except OSError:
        return 0


def kind_of(path: str) -> Optional[str]:
    from . import multiproject
    if multiproject.load(path):
        return "combined"
    return "folder" if _experiments(path) else None


def listing() -> List[dict]:
    """the projects, last opened first, each with whether it is still there and how many experiments it holds"""
    out = []
    for p in sorted(_load(), key=lambda x: x.get("opened") or x.get("created") or "", reverse=True):
        ok = os.path.isdir(p["path"])
        out.append(dict(p, exists=ok, experiments=_experiments(p["path"]) if ok else 0))
    return out


def _put(entry: dict) -> dict:
    items = [p for p in _load() if os.path.realpath(p["path"]) != os.path.realpath(entry["path"])]
    items.append(entry)
    _save(items)
    return entry


def touch(path: str) -> Optional[dict]:
    """mark a project as opened now (registered as a ``folder`` project when it is not in the list yet and holds experiments)"""
    path = os.path.realpath(path)
    cur = next((p for p in _load() if os.path.realpath(p["path"]) == path), None)
    if cur is None:
        k = kind_of(path)
        if not k:
            return None
        cur = dict(name=os.path.basename(path), path=path, kind=k, created=time.strftime("%Y-%m-%d %H:%M"))
    cur["opened"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return _put(cur)


def register(path: str, name: Optional[str] = None) -> dict:
    """a folder that was used before (Bruker experiments in it) becomes a project as it is"""
    path = os.path.realpath(os.path.expanduser(path))
    k = kind_of(path)
    if not k:
        raise ValueError("no Bruker experiments in %s: choose the folder that holds the experiment folders (11, 12, ...)" % path)
    return _put(dict(name=name or os.path.basename(path), path=path, kind=k, created=time.strftime("%Y-%m-%d %H:%M"), opened=time.strftime("%Y-%m-%d %H:%M:%S")))


def safe_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._+-]+", "_", (name or "").strip()).strip("._")
    if not s:
        raise ValueError("give the project a name")
    return s


def create(location: str, name: str, members: List[dict], settings: Optional[dict] = None) -> dict:
    """a new project ``<location>/<name>`` with the experiments of the data folders ``members`` (multiproject.create); returns the list entry with the manifest"""
    from . import multiproject
    location = os.path.realpath(os.path.expanduser(location))
    if not os.path.isdir(location):
        raise ValueError("no such folder: %s" % location)
    dest = os.path.join(location, safe_name(name))
    if os.path.exists(dest) and os.listdir(dest):
        raise ValueError("%s exists already: choose another name" % dest)
    man = multiproject.create(dest, members, name)
    if settings:
        set_settings(dest, settings.get("sequence"), settings.get("first"), settings.get("template"))
    e = _put(dict(name=name, path=dest, kind="combined", created=time.strftime("%Y-%m-%d %H:%M"), opened=time.strftime("%Y-%m-%d %H:%M:%S")))
    return dict(e, manifest=man)


def add_folders(path: str, members: List[dict]) -> dict:
    """more data folders (or more experiments of one) into a combined project"""
    from . import multiproject
    if kind_of(path) != "combined":
        raise ValueError("data folders can be added to a project made in Pheasant NMR (a folder used as it is holds its own experiments only)")
    return multiproject.create(path, members)


def forget(path: str) -> None:
    """remove a project from the list (nothing on disk is touched)"""
    _save([p for p in _load() if os.path.realpath(p["path"]) != os.path.realpath(path)])


def rename(path: str, name: str) -> dict:
    items = _load()
    for p in items:
        if os.path.realpath(p["path"]) == os.path.realpath(path):
            p["name"] = name.strip() or p["name"]
            _save(items)
            return p
    raise ValueError("not in the list of projects")


SETTINGS_NAME = "project-settings.json"


def _settings_path(path: str) -> str:
    from . import paths
    return os.path.join(paths.out_dir(path), SETTINGS_NAME)


def get_settings(path: str) -> dict:
    """the project's own settings: sequence, number of the first residue,
    the template structure (a file in the project folder); the pages use them as defaults (SpinWeave, autoNOE, CNNShift / S2CS, quality, RDC)"""
    try:
        d = json.load(open(_settings_path(path)))
    except (OSError, ValueError):
        d = {}
    t = d.get("template")
    out = dict(sequence=d.get("sequence") or "", first=int(d.get("first") or 1), template=t if t and os.path.isfile(os.path.join(path, t)) else None,
               template_chain=d.get("template_chain") or "auto")
    if out["template"]:
        try:
            out["chains"] = chain_choice(open(os.path.join(path, t)).read(), out["sequence"], out["template_chain"])
        except Exception as e:
            out["chains"] = dict(error=str(e))
    return out


CHAIN_SAME, CHAIN_LOW = 0.9, 0.5


def _identity(seq: str, chain_seq: str) -> float:
    """the share of the shorter of the two sequences that the other holds in order (difflib matching blocks): a tag or a fragment does not lower it"""
    import difflib
    if not seq or not chain_seq:
        return 0.0
    m = sum(b.size for b in difflib.SequenceMatcher(None, seq, chain_seq, autojunk=False).get_matching_blocks())
    return m / float(min(len(seq), len(chain_seq)))


def chain_choice(text: str, seq: str, want: str = "auto") -> dict:
    """which chain of a template the project uses:
    one chain -> that one; ``want`` a chain id -> that one (the user's choice in Project settings); else the chain that matches the project's sequence best (identity of
    the shorter sequence held by the other, >= CHAIN_SAME), the first such in file order (identical chains of a homo-oligomer -> the first, usually A); no sequence or
    nothing above CHAIN_LOW -> the first chain with a warning (choose it in Project settings). Returns dict(chain, how, note, chains=[{id, n, identity}])"""
    from .autoassign import template as T
    cs = T.chain_sequences(text)
    info = [dict(id=c, n=len(q), identity=round(_identity(seq, q), 3) if seq else None) for c, q in cs]
    if not cs:
        return dict(chain=None, how="none", note="no amino acid chain in the template", chains=info)
    if len(cs) == 1:
        return dict(chain=cs[0][0], how="single", note="", chains=info)
    if want and want != "auto" and any(c == want for c, _ in cs):
        return dict(chain=want, how="chosen", note="chain %s (chosen in Project settings) of %d chains" % (want, len(cs)), chains=info)
    if seq:
        best = max(x["identity"] for x in info)
        if best >= CHAIN_SAME:
            top = [x for x in info if x["identity"] >= best - 1e-9]
            top = [x for x in info if x["identity"] >= CHAIN_SAME]
            c = max(info, key=lambda x: x["identity"])["id"]
            return dict(chain=c, how="sequence", note="the template has %d chains (%s): chain %s matches the project sequence (%.0f %%)%s; it is used alone (a file of its own)" % (
                len(cs), ", ".join(x["id"] for x in info), c, 100 * best, "; chains %s all match (a homo-oligomer)" % ", ".join(x["id"] for x in top) if len(top) > 1 else ""), chains=info)
        if best >= CHAIN_LOW:
            c = max(info, key=lambda x: x["identity"])["id"]
            return dict(chain=c, how="sequence (partial)", note="the template has %d chains: chain %s matches the project sequence best (%.0f %%, below %.0f %%): check it in Project settings" % (
                len(cs), c, 100 * best, 100 * CHAIN_SAME), chains=info)
    return dict(chain=cs[0][0], how="first", note="the template has %d chains (%s) and none matches the project sequence%s: chain %s is used - choose the chain in Project settings, or give a template of one chain" % (
        len(cs), ", ".join(c for c, _ in cs), "" if seq else " (no sequence in Project settings)", cs[0][0]), chains=info)


def set_settings(path: str, sequence: Optional[str] = None, first: Optional[int] = None, template: Optional[dict] = None, template_chain: Optional[str] = None) -> dict:
    """change the settings; ``template`` = dict(name, text): the structure file is written into the project folder (an existing file of that name is replaced)"""
    from . import paths
    cur = get_settings(path)
    if sequence is not None:
        seq = "".join(ch for ch in "".join(l for l in sequence.splitlines() if not l.startswith(">")) if ch.isalpha()).upper()
        cur["sequence"] = seq
    if first is not None:
        cur["first"] = int(first)
    if template_chain is not None:
        cur["template_chain"] = str(template_chain) or "auto"
    cur.pop("chains", None)
    if template and template.get("text"):
        name = safe_name(os.path.basename(template.get("name") or "template.pdb"))
        if not name.lower().endswith((".pdb", ".ent", ".cif", ".mmcif")):
            name += ".pdb"
        with open(os.path.join(path, name), "w") as fh:
            fh.write(template["text"])
        cur["template"] = name
    os.makedirs(paths.out_dir(path), exist_ok=True)
    with open(_settings_path(path), "w") as fh:
        json.dump(dict(format="pheasant-project-settings", **cur), fh, indent=1)
    return get_settings(path)


PRINT_JOBS_NAME = "print-jobs.json"


def get_print_jobs(path: str) -> list:
    """the figure print jobs of the project (, with the view range):
    each is dict(name, fmt, size, wmm, hmode, hmm, display) - ``display`` (optional) = the 2D view of the spectrum (ppm range, contour level) as ``collectDisplay`` writes it"""
    from . import paths
    try:
        d = json.load(open(os.path.join(paths.out_dir(path), PRINT_JOBS_NAME)))
    except (OSError, ValueError):
        return []
    out = []
    for j in d.get("jobs") or []:
        if isinstance(j, dict) and str(j.get("name") or "").strip():
            out.append(j)
    return out


def set_print_jobs(path: str, jobs: list) -> list:
    """replace the print jobs (the page sends the whole list); only the known fields are kept"""
    from . import paths
    keep = []
    seen = set()
    for j in jobs or []:
        if not isinstance(j, dict):
            continue
        name = str(j.get("name") or "").strip()[:80]
        if not name or name in seen:
            continue
        seen.add(name)
        k = dict(name=name, fmt=j.get("fmt") if j.get("fmt") in ("png", "pdf", "svg") else "png",
                 size=j.get("size") if j.get("size") in ("screen", "single", "onehalf", "double", "slide", "custom") else "single",
                 wmm=float(j.get("wmm") or 85), hmode="custom" if j.get("hmode") == "custom" else "prop", hmm=float(j.get("hmm") or 60))
        f = j.get("fopt")
        if isinstance(f, dict):                                                     # the figure options of the 2D spectrum (empty = as on the screen)
            def _num(v):
                try:
                    v = float(v)
                    return v if v > 0 else None
                except (TypeError, ValueError):
                    return None

            def _col(v):
                return v if isinstance(v, str) and len(v) == 7 and v[0] == "#" and all(c in "0123456789abcdefABCDEF" for c in v[1:]) else None
            k["fopt"] = dict(fs=_num(f.get("fs")), ts=_num(f.get("ts")), thr=_num(f.get("thr")), fac=_num(f.get("fac")), nlev=_num(f.get("nlev")), lw=_num(f.get("lw")),
                             cp=_col(f.get("cp")), cn=_col(f.get("cn")),
                             pos=f.get("pos") if isinstance(f.get("pos"), bool) else None, neg=f.get("neg") if isinstance(f.get("neg"), bool) else None,
                             grid=f.get("grid") if isinstance(f.get("grid"), bool) else None,
                             label=f.get("label") if f.get("label") in ("none", "pje") else None,
                             plab=f.get("plab") if f.get("plab") in ("show", "hide") else None,                        # peak marks: labels, label font (pt), X size (pt), X line (pt), colours
                             pfs=_num(f.get("pfs")), pxs=_num(f.get("pxs")), pxw=_num(f.get("pxw")), pxc=_col(f.get("pxc")), plc=_col(f.get("plc")))
        d = j.get("display")
        if isinstance(d, dict):
            k["display"] = {a: d.get(a) for a in ("thr", "fac", "pos", "neg", "x_hi", "x_lo", "y_hi", "y_lo")}
        keep.append(k)
    os.makedirs(paths.out_dir(path), exist_ok=True)
    with open(os.path.join(paths.out_dir(path), PRINT_JOBS_NAME), "w") as fh:
        json.dump(dict(format="pheasant-print-jobs", jobs=keep), fh, indent=1)
    return keep


def template_text(path: str) -> Optional[dict]:
    """the project's template as the pages and autoPilot use it: with several chains, the text of the chosen chain only (``chain_choice``), so that every program
    sees one chain; ``chain`` / ``note`` say which and why"""
    s = get_settings(path)
    if not s["template"]:
        return None
    text = open(os.path.join(path, s["template"])).read()
    ch = s.get("chains") or {}
    if ch.get("chain") and len(ch.get("chains") or []) > 1:
        from .autoassign import template as T
        root, ext = os.path.splitext(s["template"])
        name = "%s_chain%s%s" % (root, ch["chain"], ext)                  # the chain in a file of its own next to the template (a chain of an oligomer is extracted to a new file, to avoid unwanted interactions)
        one = T.chain_text(text, ch["chain"])
        fp = os.path.join(path, name)
        try:
            if not os.path.isfile(fp) or open(fp).read() != one:
                with open(fp, "w") as fh:
                    fh.write(one)
        except OSError:
            pass
        return dict(name=name, text=one, chain=ch["chain"], note=ch.get("note", ""), source=s["template"])
    return dict(name=s["template"], text=text, chain=ch.get("chain"), note=ch.get("note", ""))


def _delete_targets(path: str) -> List[str]:
    """what *Delete with the files* removes (never raw data): a combined project = its own folder (the job folders hold links to the data folders, the links are removed, not
    what they point to); a data folder used as a project = only the PheasantNMR folders Pheasant NMR wrote (the top one and the one of every experiment)"""
    path = os.path.realpath(path)
    k = kind_of(path) if os.path.isdir(path) else None
    if k == "combined":
        return [path]
    if k == "folder":
        out = [os.path.join(path, "PheasantNMR")] if os.path.isdir(os.path.join(path, "PheasantNMR")) else []
        for n in sorted(os.listdir(path)):
            d = os.path.join(path, n, "PheasantNMR")
            if not n.startswith(".") and os.path.isdir(d) and not os.path.islink(d):
                out.append(d)
        return out
    return []


def delete_survey(path: str) -> dict:
    """what deleting the project with its files would remove: the folders, the number of files and the size (links counted as links, not followed)"""
    tg = _delete_targets(path)
    n = size = links = 0
    for t in tg:
        for root, dirs, files in os.walk(t, followlinks=False):
            for f in files + [d for d in dirs if os.path.islink(os.path.join(root, d))]:
                p = os.path.join(root, f)
                if os.path.islink(p):
                    links += 1
                else:
                    n += 1
                    try:
                        size += os.path.getsize(p)
                    except OSError:
                        pass
    return dict(path=os.path.realpath(path), kind=kind_of(path) if os.path.isdir(path) else None, targets=tg, files=n, links=links, bytes=size,
                note="a project made in Pheasant NMR: its folder is deleted; the data folders it links to are not touched" if (tg and tg[0] == os.path.realpath(path))
                else "a data folder used as a project: only the PheasantNMR folders (results, peak tables, processed spectra) are deleted; the Bruker data stay")


def delete(path: str, mode: str, confirm_name: str = "", open_project: Optional[str] = None) -> dict:
    """``mode`` = ``list`` (the project leaves the list, every file stays) or ``files`` (the project leaves the list and its files are deleted, see ``_delete_targets``; the name
    must be typed to confirm; not the project that is open)"""
    import shutil
    path = os.path.realpath(os.path.expanduser(path))
    entry = next((p for p in _load() if os.path.realpath(p["path"]) == path), None)
    if mode == "list":
        forget(path)
        return dict(mode="list", path=path, deleted=0)
    if mode != "files":
        raise ValueError("mode: list | files")
    if entry is None:
        raise ValueError("%s is not a project of the list: nothing is deleted" % path)
    home = os.path.realpath(os.path.expanduser("~"))
    if path in (os.sep, home) or os.path.dirname(path) in (os.sep,) or home.startswith(path.rstrip(os.sep) + os.sep):
        raise ValueError("%s is a system or home folder, not a project: nothing is deleted" % path)
    if open_project and os.path.realpath(open_project) == path:
        raise ValueError("this project is open: open another one (or the Projects page) first, then delete it")
    name = entry.get("name") or os.path.basename(path)
    if (confirm_name or "").strip() != name:
        raise ValueError("type the name of the project (%s) to confirm" % name)
    sv = delete_survey(path)
    for t in sv["targets"]:
        if os.path.islink(t):
            os.unlink(t)
        elif os.path.isdir(t):
            shutil.rmtree(t)                          # rmtree removes links, it does not follow them
    forget(path)
    return dict(mode="files", path=path, deleted=sv["files"], links=sv["links"], bytes=sv["bytes"], targets=sv["targets"])
