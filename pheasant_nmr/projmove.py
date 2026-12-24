"""Move a project to another folder or another computer.

A combined project (``multiproject.py``) keeps the raw files of every job as links to the data folders, and ``PheasantNMR/project.json`` names the data folders by their full path.
After the project or the data folders are moved, the links point nowhere and the jobs vanish from the list. Three functions:

* ``check``: which data folders are missing, and where they probably are now (the same place relative to the project, a folder ``_raw/`` inside the project, next to the project, or a folder named by the user);
* ``relink``: the links of every job are made again to the data folders' new place; the manifest and every full path written into the project's JSON files are changed to the new places.
  Raw data are only read, never moved or changed;
* ``export`` / ``import_archive``: one ``.tar`` file to move a project, either with its raw data (the experiments of the project only, in ``_raw/`` of the project) or with the results only
  (the data folders are found or chosen after the import). An archive never holds links to places outside the project.

A data folder used as a project (kind ``folder``) holds its raw data and results together: it moves as it is; its export is the whole folder.
"""
from __future__ import annotations

import io
import json
import os
import tarfile
import threading
import time
from typing import Dict, List, Optional

from . import multiproject, paths, procutil

RAW = "_raw"                      # the raw data inside an exported project (export with raw data)
EXPORT_DIR = "export"             # <project>/export/: the archive is written here unless another folder is chosen
ARCHIVE_EXT = ".pheasant.tar"


# ---------------------------------------------------------------- where are the data folders now
def _has_experiments(folder: str, exps: List[str], jobs: Optional[List[dict]] = None) -> bool:
    """the folder holds every experiment of the member (each with its acqus) and, when the manifest's lines of the jobs are given, they are the same
    experiments (pulse program, date, field as recorded when the job was made): a folder with the same experiment numbers from another sample is not taken"""
    if not (folder and os.path.isdir(folder) and all(os.path.isfile(os.path.join(folder, e, "acqus")) for e in exps)):
        return False
    return not _mismatch(folder, jobs or [])


def _mismatch(folder: str, jobs: List[dict]) -> List[str]:
    """the experiments of ``folder`` that differ from the manifest's record (pulse program, date, spectrometer frequency)"""
    bad = []
    for j in jobs:
        now = multiproject._exp_info(os.path.join(folder, j["experiment"]))
        for k in ("pulprog", "date", "bf1_mhz"):
            a, b = j.get(k), now.get(k)
            if a and b and (abs(a - b) > 1e-3 if isinstance(a, float) and isinstance(b, float) else a != b):
                bad.append("%s (%s %s, recorded %s)" % (j["experiment"], k, b, a))
                break
    return bad


def _member_jobs(man: dict, index: int) -> List[dict]:
    return [j for j in man.get("jobs") or [] if j["member"] == index]


def _old_project_path(project: str, man: dict) -> Optional[str]:
    """where the project was when its manifest was last written: ``path`` of the manifest; for older projects the ``project`` of a structure
    run's setup (the only record of it)"""
    if man.get("path"):
        return man["path"]
    sdir = os.path.join(paths.out_dir(project), "structure3d")
    try:
        runs = sorted(os.listdir(sdir))
    except OSError:
        return None
    for r in runs:
        try:
            p = json.load(open(os.path.join(sdir, r, "setup.json"))).get("project")
        except (OSError, ValueError):
            continue
        if isinstance(p, str) and p:
            return p
    return None


def _candidates(project: str, man: dict, m: dict) -> List[str]:
    out = []
    if m.get("rel"):
        out.append(os.path.normpath(os.path.join(project, m["rel"])))
    old = _old_project_path(project, man)
    if old and os.path.normpath(old) != os.path.normpath(project):
        out.append(os.path.normpath(os.path.join(project, os.path.relpath(m["folder"], old))))
    base = os.path.basename(os.path.normpath(m["folder"]))
    out.append(os.path.join(project, RAW, "%s-%s" % (m["tag"], base)))
    up = os.path.dirname(os.path.normpath(project))
    out += [os.path.join(up, base), os.path.join(os.path.dirname(up), base)]
    seen, res = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            res.append(c)
    return res


def _broken_links(project: str, man: dict) -> int:
    n = 0
    for j in man.get("jobs") or []:
        d = os.path.join(project, j["job"])
        try:
            names = os.listdir(d)
        except OSError:
            continue
        n += sum(1 for fn in names if os.path.islink(os.path.join(d, fn)) and not os.path.exists(os.path.join(d, fn)))
        n += 0 if os.path.exists(os.path.join(d, "acqus")) else 1          # a job without its raw files
    n += sum(1 for j in man.get("jobs") or [] if not os.path.isdir(os.path.join(project, j["job"])))     # a job folder not there
    return n


def check(project: str) -> dict:
    """the state of the data folders of a project: kind, ok, and for a combined project every member with found / candidate (the folder where its experiments
    are now, when it is not where the manifest says)"""
    project = os.path.realpath(os.path.expanduser(project))
    man = multiproject.load(project)
    if not man:
        return dict(project=project, kind="folder", ok=True, members=[], broken_links=0)
    mem = []
    for m in man["members"]:
        exps = [str(e) for e in m.get("experiments") or []]
        mj = _member_jobs(man, m["index"])
        found = _has_experiments(m["folder"], exps, mj)
        cand = None
        if not found:
            cand = next((c for c in _candidates(project, man, m) if _has_experiments(c, exps, mj)), None)
        near = os.path.dirname(os.path.normpath(m["folder"]))
        while near and not os.path.isdir(near) and os.path.dirname(near) != near:
            near = os.path.dirname(near)                          # where the folder chooser starts: the nearest folder that is still there
        mem.append(dict(index=m["index"], tag=m["tag"], label=m.get("label", ""), folder=m["folder"], experiments=len(exps), found=found, candidate=cand, near=near))
    broken = _broken_links(project, man)
    moved = bool(man.get("path")) and os.path.normpath(man["path"]) != os.path.normpath(project)
    return dict(project=project, kind="combined", ok=all(x["found"] for x in mem) and broken == 0 and not moved, moved=moved,
                members=mem, broken_links=broken, old_path=_old_project_path(project, man))


# ---------------------------------------------------------------- relink
def _relink_job(src: str, dst: str) -> int:
    """the raw-file links of one job made again to ``src`` (an experiment folder): old links (broken or to another place) replaced; the job's own files kept"""
    n = 0
    os.makedirs(dst, exist_ok=True)
    for fn in os.listdir(src):
        if fn == paths.OUT:
            continue
        p = os.path.join(dst, fn)
        if os.path.islink(p):
            if os.readlink(p) == os.path.join(src, fn):
                continue
            os.unlink(p)
        elif os.path.lexists(p):
            continue                       # a real file of the job (never replaced)
        procutil.link(os.path.join(src, fn), p)
        n += 1
    for fn in os.listdir(dst):             # links to files the experiment no longer has
        p = os.path.join(dst, fn)
        if os.path.islink(p) and not os.path.exists(p):
            os.unlink(p)
            n += 1
    return n


def _rewrite_json(project: str, swaps: List[tuple]) -> int:
    """every full path written into the project's JSON files (records of earlier runs: setup.json, autoprocess.json, autoPilot state ...) changed from the old
    to the new place; files that do not hold an old path are not touched. Links are not followed (the raw data are never written)."""
    swaps = [(o.rstrip("/"), n.rstrip("/")) for o, n in swaps if o and n and o.rstrip("/") != n.rstrip("/")]
    if not swaps:
        return 0
    n = 0
    for root, dirs, files in os.walk(project):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d)) and not (root == project and d in (RAW, EXPORT_DIR))]
        for fn in files:
            if not fn.endswith(".json"):
                continue
            f = os.path.join(root, fn)
            if root == paths.out_dir(project) and fn == multiproject.MANIFEST:
                continue                                       # written by relink itself
            if os.path.islink(f):
                continue
            try:
                txt = open(f, encoding="utf-8").read()
            except (OSError, UnicodeDecodeError):
                continue
            new = txt
            for o, nw in sorted(swaps, key=lambda s: -len(s[0])):       # the longest first (a data folder inside the old project)
                new = new.replace('"%s/' % o, '"%s/' % nw).replace('"%s"' % o, '"%s"' % nw)
            if new != txt:
                tmp = f + ".tmp-relink"
                with open(tmp, "w", encoding="utf-8") as fh:
                    fh.write(new)
                os.replace(tmp, f)
                n += 1
    return n


def relink(project: str, folders: Optional[Dict[int, str]] = None) -> dict:
    """Make the links of a moved combined project again. ``folders``: {member index: its folder now} chosen by the person; members not given use the folder
    ``check`` found (or stay as they are when they were not moved). A chosen folder must hold every experiment of the member. Returns what was done and what is
    still missing."""
    project = os.path.realpath(os.path.expanduser(project))
    man = multiproject.load(project)
    if not man:
        return dict(project=project, kind="folder", relinked=0, missing=[])
    st = {m["index"]: m for m in check(project)["members"]}
    folders = {int(k): os.path.realpath(os.path.expanduser(str(v))) for k, v in (folders or {}).items() if v}
    old_project = _old_project_path(project, man)
    swaps, missing, links = [], [], 0
    for m in man["members"]:
        exps = [str(e) for e in m.get("experiments") or []]
        new = folders.get(m["index"])
        if new is not None and not _has_experiments(new, exps):
            have = [e for e in exps if os.path.isfile(os.path.join(new, e, "acqus"))]
            raise ValueError("%s: %d of the %d experiments of data folder %s (%s) are not there (missing: %s)"
                             % (new, len(exps) - len(have), len(exps), m["tag"], m.get("label", ""), ", ".join(e for e in exps if e not in have)[:200]))
        bad = _mismatch(new, _member_jobs(man, m["index"])) if new is not None else []
        if bad:
            raise ValueError("%s is not data folder %s (%s): its experiments differ from the ones of the project: %s"
                             % (new, m["tag"], m.get("label", ""), "; ".join(bad[:4])))
        if new is None:
            s = st[m["index"]]
            new = m["folder"] if s["found"] else s["candidate"]
        if not new:
            missing.append(dict(index=m["index"], tag=m["tag"], label=m.get("label", ""), folder=m["folder"]))
            continue
        if new != m["folder"]:
            swaps.append((m["folder"], new))
        for j in man.get("jobs") or []:
            if j["member"] == m["index"]:
                links += _relink_job(os.path.join(new, j["experiment"]), os.path.join(project, j["job"]))
                j["folder"] = new
        m["folder"] = new
        m["rel"] = os.path.relpath(new, project)
    if old_project and os.path.normpath(old_project) != os.path.normpath(project):
        swaps.append((old_project, project))
    man["path"] = project
    man["updated"] = time.strftime("%Y-%m-%d %H:%M")
    with open(multiproject.manifest_path(project), "w") as fh:
        json.dump(man, fh, indent=1)
    files = _rewrite_json(project, swaps)
    return dict(project=project, kind="combined", relinked=links, json_files=files, moved=[dict(old=o, new=n) for o, n in swaps], missing=missing)


def auto_relink(project: str) -> Optional[dict]:
    """on opening a project. Every data folder where the manifest says (only the project moved, or a link was lost): the links and paths are made again without
    asking. A data folder that is not where the manifest says (author
    ): nothing is changed; the answer lists the members with the folder found for each (a suggestion only) and ``needs_folders``.
    None when nothing had to be done."""
    try:
        c = check(project)
    except Exception:
        return None
    if c["kind"] != "combined" or c["ok"]:
        return None
    if any(not x["found"] for x in c["members"]):
        return dict(c, needs_folders=True)
    return relink(project)


def remove_member(project: str, index: int) -> dict:
    """Take a data folder out of a combined project (the person chose this instead of giving its new place): its jobs leave the manifest and the SpinWeave /
    autoNOE setups; the job folders (with what Pheasant made of them) are moved to ``PheasantNMR/removed/<date>/`` (not deleted); the raw data are not touched.
    The letters of the other folders stay as they are."""
    import shutil
    project = os.path.realpath(os.path.expanduser(project))
    man = multiproject.load(project)
    if not man:
        raise ValueError("not a combined project")
    m = next((x for x in man["members"] if x["index"] == int(index)), None)
    if not m:
        raise ValueError("no data folder %s in the project" % index)
    if len(man["members"]) == 1:
        raise ValueError("this is the only data folder of the project: give its new place, or delete the project")
    jobs = [j["job"] for j in man.get("jobs") or [] if j["member"] == m["index"]]
    keep = os.path.join(paths.out_dir(project), "removed", time.strftime("%Y%m%d-%H%M%S"))
    for jn in jobs:
        d = os.path.join(project, jn)
        if os.path.lexists(d):
            os.makedirs(keep, exist_ok=True)
            shutil.move(d, os.path.join(keep, jn))
    man["members"] = [x for x in man["members"] if x["index"] != m["index"]]
    man["jobs"] = [j for j in man.get("jobs") or [] if j["member"] != m["index"]]
    man["removed"] = (man.get("removed") or []) + [dict(m, jobs=jobs, time=time.strftime("%Y-%m-%d %H:%M"), kept=os.path.relpath(keep, project))]
    man["warnings"] = multiproject.differences(man["jobs"])
    man["updated"] = time.strftime("%Y-%m-%d %H:%M")
    with open(multiproject.manifest_path(project), "w") as fh:
        json.dump(man, fh, indent=1)
    out = paths.out_dir(project)
    for fn, key in (("autoassign-setup.json", "use"), ("autonoe-setup.json", "jobs")):
        f = os.path.join(out, fn)
        try:
            d = json.load(open(f))
        except (OSError, ValueError):
            continue
        if key == "use" and isinstance(d.get("use"), dict):
            d["use"] = {k: v for k, v in d["use"].items() if k not in jobs}
        elif key == "jobs" and isinstance(d.get("jobs"), list):
            d["jobs"] = [x for x in d["jobs"] if not (isinstance(x, dict) and x.get("job") in jobs)]
        json.dump(d, open(f, "w"), indent=1)
    return dict(project=project, removed=m["tag"], jobs=jobs, kept=keep)


# ---------------------------------------------------------------- export
JOBS: Dict[str, dict] = {}         # export / import in progress (the page asks for the state)
_lock = threading.Lock()


def _walk_files(top: str):
    """(path, is_link) below ``top`` without following links"""
    for root, dirs, files in os.walk(top):
        for d in list(dirs):
            if os.path.islink(os.path.join(root, d)):
                files.append(d)
                dirs.remove(d)
        for fn in files:
            yield os.path.join(root, fn)


def _tree_size(p: str) -> int:
    if os.path.isfile(p):
        return os.path.getsize(p)
    n = 0
    for root, _, files in os.walk(p, followlinks=True):
        for fn in files:
            try:
                n += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return n


def survey(project: str) -> dict:
    """what an export would hold: the size of the results and of the raw data (the experiments of the project only)"""
    project = os.path.realpath(os.path.expanduser(project))
    man = multiproject.load(project)
    res = 0
    for f in _walk_files(project):
        rel = os.path.relpath(f, project)
        if rel.split(os.sep)[0] in (EXPORT_DIR, RAW) or os.path.islink(f):
            continue
        try:
            res += os.path.getsize(f)
        except OSError:
            pass
    raw = 0
    if man:
        for j in man.get("jobs") or []:
            raw += _tree_size(os.path.join(j["folder"], j["experiment"]))
        raw += sum(_tree_size(os.path.join(project, RAW, x)) for x in (os.listdir(os.path.join(project, RAW)) if os.path.isdir(os.path.join(project, RAW)) else []))
    c = check(project)
    return dict(project=project, kind=c["kind"], results_bytes=res, raw_bytes=raw if man else 0, ok=c["ok"], members=c["members"],
                default_folder=os.path.join(project, EXPORT_DIR), name=os.path.basename(project))


def _add_file(tar: tarfile.TarFile, src: str, arc: str, job: dict) -> None:
    tar.add(src, arcname=arc, recursive=False)
    try:
        job["done"] += os.path.getsize(src) if os.path.isfile(src) else 0
    except OSError:
        pass


def _add_tree(tar: tarfile.TarFile, src: str, arc: str, job: dict) -> None:
    """a file or a folder, links followed (raw data reached through the job's links)"""
    if os.path.isdir(src):
        tar.add(src, arcname=arc, recursive=False)
        for fn in sorted(os.listdir(src)):
            _add_tree(tar, os.path.join(src, fn), arc + "/" + fn, job)
    elif os.path.isfile(src):
        tar.addfile(tar.gettarinfo(os.path.realpath(src), arcname=arc), open(src, "rb"))
        job["done"] += os.path.getsize(src)


def _export(project: str, out: str, raw: bool, job: dict) -> None:
    man = multiproject.load(project)
    root = os.path.basename(project)
    skipped = []
    with tarfile.open(out + ".part", "w") as tar:
        if man:
            m2 = json.loads(json.dumps(man))
            m2["path"] = project
            for m in m2["members"]:
                m["rel"] = ("%s/%s-%s" % (RAW, m["tag"], os.path.basename(os.path.normpath(m["folder"])))) if raw else os.path.relpath(m["folder"], project)
            m2["exported"] = dict(time=time.strftime("%Y-%m-%d %H:%M"), raw=raw, from_path=project)
        for f in _walk_files(project):
            rel = os.path.relpath(f, project)
            top = rel.split(os.sep)[0]
            if top == EXPORT_DIR or (top == RAW and man) or f == out or f == out + ".part":
                continue
            if man and rel == os.path.join(paths.OUT, multiproject.MANIFEST):
                data = json.dumps(m2, indent=1).encode()
                ti = tarfile.TarInfo(root + "/" + rel.replace(os.sep, "/"))
                ti.size, ti.mtime = len(data), int(time.time())
                tar.addfile(ti, io.BytesIO(data))
                continue
            arc = root + "/" + rel.replace(os.sep, "/")
            if os.path.islink(f):
                tgt = os.path.realpath(f)
                if man and os.path.dirname(rel) and os.path.dirname(rel).split(os.sep)[0] in {j["job"] for j in man.get("jobs") or []} and os.sep not in os.path.dirname(rel):
                    continue                # a raw-file link of a job: made again on import (relink)
                if tgt == project or tgt.startswith(project + os.sep):
                    ti = tarfile.TarInfo(arc)
                    ti.type, ti.linkname = tarfile.SYMTYPE, os.path.relpath(tgt, os.path.dirname(f))
                    tar.addfile(ti)
                elif raw and os.path.exists(tgt):
                    _add_tree(tar, f, arc, job)          # a link to a file outside the project: its content
                else:
                    skipped.append(rel)
                continue
            _add_file(tar, f, arc, job)
        if man and raw:
            done = set()
            for j in man.get("jobs") or []:
                m = next(x for x in m2["members"] if x["index"] == j["member"])
                key = (j["folder"], j["experiment"])
                if key in done:
                    continue
                done.add(key)
                _add_tree(tar, os.path.join(j["folder"], j["experiment"]), "%s/%s/%s" % (root, m["rel"], j["experiment"]), job)
    os.replace(out + ".part", out)
    job["skipped"] = skipped


def export(project: str, folder: Optional[str] = None, raw: bool = True) -> dict:
    """Start writing ``<folder>/<project>-<date>[-results].pheasant.tar`` (default folder ``<project>/export/``); returns the job (poll ``status``)."""
    project = os.path.realpath(os.path.expanduser(project))
    if not os.path.isdir(project):
        raise ValueError("no such project folder: %s" % project)
    man = multiproject.load(project)
    if man:
        c = check(project)
        if raw and not all(m["found"] for m in c["members"]):
            raise ValueError("data folders not found (%s): relink the project first, or export the results only"
                             % ", ".join(m["tag"] for m in c["members"] if not m["found"]))
    elif not raw:
        raise ValueError("a data folder used as a project holds its raw data and results together: it is exported whole")
    folder = os.path.realpath(os.path.expanduser(folder or os.path.join(project, EXPORT_DIR)))
    if not man and (folder == project or folder.startswith(project + os.sep)) and folder != os.path.join(project, EXPORT_DIR):
        raise ValueError("choose a folder outside the project (or its export/ folder)")
    os.makedirs(folder, exist_ok=True)
    name = "%s-%s%s%s" % (os.path.basename(project), time.strftime("%Y%m%d-%H%M"), "" if raw else "-results", ARCHIVE_EXT)
    out = os.path.join(folder, name)
    s = survey(project)
    job = dict(id="exp-%d" % int(time.time() * 1000), kind="export", file=out, total=s["results_bytes"] + (s["raw_bytes"] if raw else 0), done=0,
               state="running", started=time.time(), error="")
    with _lock:
        JOBS[job["id"]] = job

    def run():
        try:
            _export(project, out, raw, job)
            job["state"] = "done"
            job["bytes"] = os.path.getsize(out)
        except Exception as e:                       # noqa: BLE001 - shown on the page
            job["state"], job["error"] = "error", "%s: %s" % (type(e).__name__, e)
            try:
                os.unlink(out + ".part")
            except OSError:
                pass
        job["elapsed"] = round(time.time() - job["started"], 1)
    threading.Thread(target=run, daemon=True).start()
    return job


def status(job_id: str) -> dict:
    j = JOBS.get(job_id)
    if not j:
        raise ValueError("no such export / import: %s" % job_id)
    return dict(j, elapsed=round(time.time() - j["started"], 1) if j["state"] == "running" else j.get("elapsed"))


# ---------------------------------------------------------------- import
def _safe_members(tar: tarfile.TarFile) -> tuple:
    """the archive's entries, checked: one top folder, no absolute names, no '..', links only to places inside the archive's folder"""
    roots, ok = set(), []
    for ti in tar.getmembers():
        name = ti.name
        parts = name.split("/")
        if name.startswith("/") or ".." in parts or not parts[0]:
            raise ValueError("unsafe name in the archive: %s" % name)
        roots.add(parts[0])
        if ti.issym() or ti.islnk():
            tgt = os.path.normpath(os.path.join(os.path.dirname(name), ti.linkname)) if ti.issym() else os.path.normpath(ti.linkname)
            if ti.linkname.startswith("/") or tgt.split(os.sep)[0] != parts[0]:
                continue                                  # a link out of the project: dropped (raw links are made again by relink)
        elif not (ti.isfile() or ti.isdir()):
            continue                                      # devices, fifos: never
        ok.append(ti)
    if len(roots) != 1:
        raise ValueError("the archive must hold one project folder (it holds %d top folders)" % len(roots))
    return roots.pop(), ok


def import_archive(archive: str, parent: str) -> dict:
    """Unpack a project archive into ``parent`` (a new folder named as the project; refused if it exists), then relink it. Returns the project path and
    the relink result (``missing``: data folders the person must choose)."""
    archive = os.path.realpath(os.path.expanduser(archive))
    parent = os.path.realpath(os.path.expanduser(parent))
    if not os.path.isfile(archive):
        raise ValueError("no such file: %s" % archive)
    if not os.path.isdir(parent):
        raise ValueError("no such folder: %s" % parent)
    with tarfile.open(archive, "r") as tar:
        root, members = _safe_members(tar)
        dest = os.path.join(parent, root)
        if os.path.exists(dest):
            raise ValueError("%s exists already: choose another folder, or rename or remove that one" % dest)
        for ti in members:
            ti.mode = (ti.mode | 0o600) & 0o777 if not ti.isdir() else 0o755
            tar.extract(ti, parent, set_attrs=True, numeric_owner=False) if not hasattr(tarfile, "data_filter") else \
                tar.extract(ti, parent, filter="data")              # checked above (_safe_members), and the "data" filter of tarfile on top (no special files, no modes that run, no links out)
    man = multiproject.load(dest)
    if man and (man.get("exported") or {}).get("raw"):        # the raw data came with the archive (_raw/): those are the data folders now
        folders = {m["index"]: os.path.join(dest, m["rel"]) for m in man["members"] if m.get("rel")}
        return dict(project=dest, relink=relink(dest, folders), check=check(dest))
    return dict(project=dest, check=check(dest))          # results only: the data folders are confirmed (or chosen / removed) by the person on the page
