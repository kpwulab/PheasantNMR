"""A project made of several data folders.

A combined project is an ordinary Pheasant project folder that holds, for every chosen experiment of every member folder, a job folder named
``<folder letter>-<experiment number>`` (its raw files linked, its own ``PheasantNMR/``; ``make_job``; folder 2, experiment 33 -> ``B-33``; at most ten folders, A-J), plus
``PheasantNMR/project.json`` (the manifest: member folders, tags, the original experiment of every link, spectrometer, field, temperature, date). Everything
else in Pheasant works unchanged (``project/job``); every result (processed spectra, peak tables, SpinWeave, autoNOE, structure, POKY export) goes into the
combined folder.

Nothing is written into the member folders; the raw data are only linked. Calibration between spectra of different sessions / spectrometers is done the way
it is done for any two spectra (calibration first); the manifest lists the differences in field, temperature and date so the page can
warn (a different temperature moves amide shifts non-uniformly: a constant offset cannot fully remove it)."""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

from . import procutil

MANIFEST = "project.json"


def manifest_path(project: str) -> str:
    from . import paths
    return os.path.join(paths.out_dir(project), MANIFEST)


def load(project: str) -> Optional[dict]:
    """the manifest of a combined project, or None for an ordinary folder"""
    p = manifest_path(project) if project else ""
    if not p or not os.path.isfile(p):
        return None
    try:
        m = json.load(open(p))
    except (OSError, ValueError):
        return None
    return m if m.get("kind") == "combined" else None


def _exp_info(expdir: str) -> dict:
    from .bruker import read_jcamp
    try:
        a = read_jcamp(os.path.join(expdir, "acqus"))
    except OSError:
        a = {}
    date = a.get("DATE")
    bf1 = a.get("BF1")
    return dict(instrument=str(a.get("INSTRUM", "") or ""), probe=str(a.get("PROBHD", "") or ""), bf1_mhz=float(bf1) if isinstance(bf1, (int, float)) else None,
                temperature_k=float(a["TE"]) if isinstance(a.get("TE"), (int, float)) else None, pulprog=str(a.get("PULPROG", "") or "").strip(),
                date=time.strftime("%Y-%m-%d %H:%M", time.localtime(int(date))) if isinstance(date, (int, float)) and date > 0 else "")


def _experiments(folder: str) -> List[str]:
    from .phaser import is_bruker
    names = [n for n in os.listdir(folder) if not n.startswith(".") and is_bruker(os.path.join(folder, n))]
    return sorted(names, key=lambda s: (0, int(s), "") if s.isdigit() else (1, 0, s.lower()))


def scan(folder: str) -> dict:
    """what a member folder holds (for the page: choose experiments): the experiments with their pulse program, date, field, temperature"""
    folder = os.path.realpath(os.path.expanduser(folder))
    if not os.path.isdir(folder):
        raise ValueError("not a folder: %s" % folder)
    exps = []
    for n in _experiments(folder):
        exps.append(dict(name=n, **_exp_info(os.path.join(folder, n))))
    if not exps:
        raise ValueError("no Bruker experiments in %s" % folder)
    return dict(folder=folder, experiments=exps)


def _width(members: List[dict]) -> int:
    w = 3
    for m in members:
        for e in m["experiments"]:
            if str(e).isdigit():
                w = max(w, len(str(int(e))))
    return w


def make_job(src: str, dst: str, exp: str, job: str) -> None:
    """The job folder of the combined project (the raw data stay read-only, the results go into the project): a real folder whose raw
    files (acqus, ser / fid, pdata, lists ...) are links to the experiment, and its own ``PheasantNMR/``. What Pheasant made of the experiment before (its
    ``PheasantNMR/``) is copied in, the file names and the names inside the JSON files turned to the job's name (``33-PheasantNMR.ucsf`` -> ``B-33-PheasantNMR.ucsf``)."""
    import shutil
    from . import paths
    os.makedirs(dst)
    for fn in os.listdir(src):
        if fn != paths.OUT:
            procutil.link(os.path.join(src, fn), os.path.join(dst, fn))
    old = os.path.join(src, paths.OUT)
    if not os.path.isdir(old):
        return
    new = os.path.join(dst, paths.OUT)
    pre_o, pre_n = "%s-%s" % (exp, paths.SUFFIX), "%s-%s" % (job, paths.SUFFIX)
    for root, dirs, files in os.walk(old):
        rel = os.path.relpath(root, old)
        tgt = os.path.join(new, rel) if rel != "." else new
        os.makedirs(tgt, exist_ok=True)
        for fn in files:
            f = os.path.join(root, fn)
            name = fn.replace(exp + "-", job + "-", 1) if fn.startswith(exp + "-") else fn
            g = os.path.join(tgt, name)
            if fn.endswith(".json") or fn.endswith(".params"):
                try:
                    txt = open(f).read()
                except (OSError, UnicodeDecodeError):
                    shutil.copy2(f, g)
                    continue
                with open(g, "w") as fh:
                    fh.write(txt.replace(pre_o, pre_n))
                shutil.copystat(f, g)
            else:
                shutil.copy2(f, g)


def sync(project: str) -> List[str]:
    """Raw files that appeared in an experiment after its job was made (a job added before its data were collected stayed 'empty' when the ser
    came later): every file of the experiment folder that the job lacks is linked in, and the job's line of the manifest (pulse program, date ...) is read again.
    Returns the jobs that got new files."""
    from . import paths
    man = load(project)
    if not man:
        return []
    changed = []
    for j in man.get("jobs") or []:
        src, dst = os.path.join(j["folder"], j["experiment"]), os.path.join(project, j["job"])
        if not os.path.isdir(src) or not os.path.isdir(dst) or os.path.islink(dst):
            continue
        new = [fn for fn in os.listdir(src) if fn != paths.OUT and not os.path.lexists(os.path.join(dst, fn))]
        for fn in new:
            try:
                procutil.link(os.path.join(src, fn), os.path.join(dst, fn))
            except OSError:
                pass
        if new:
            changed.append(j["job"])
            j.update(_exp_info(src))
    if changed:
        with open(manifest_path(project), "w") as fh:
            json.dump(man, fh, indent=1)
    return changed


LETTERS = "ABCDEFGHIJ"                      # at most ten data folders in one project


def link_name(index: int, exp: str, width: int = 0) -> str:
    """the job name of member ``index`` (1-based), experiment ``exp``: the folder's letter and the experiment's own number (folder 2, experiment 33 -> ``B-33``;
    author: a number like 2033 would be read as an experiment number)"""
    if not str(exp).isdigit():
        raise ValueError("experiment %r of member %d is not numbered" % (exp, index))
    if not 1 <= index <= len(LETTERS):
        raise ValueError("at most %d data folders in one project" % len(LETTERS))
    return "%s-%d" % (LETTERS[index - 1], int(exp))


def create(dest: str, members: List[dict], name: Optional[str] = None) -> dict:
    """Create (or extend) the combined project ``dest``. ``members``: [dict(folder, tag (optional, default A, B, ...), experiments (optional, default all))].
    A member already in the manifest keeps its number; new members are appended. Returns the manifest."""
    from . import paths
    dest = os.path.realpath(os.path.expanduser(dest))
    old = load(dest) if os.path.isdir(dest) else None
    if os.path.isdir(dest) and old is None and any(not n.startswith(".") for n in os.listdir(dest)):
        raise ValueError("%s exists and is not an empty folder or a combined project: choose a new folder" % dest)
    if not members:
        raise ValueError("no member folders")
    mem = list(old["members"]) if old else []
    for m in members:
        folder = os.path.realpath(os.path.expanduser(m["folder"]))
        if folder == dest or folder.startswith(dest + os.sep) or dest.startswith(folder + os.sep):
            raise ValueError("the combined project cannot be inside a member folder or contain one: %s" % folder)
        exps = [str(e) for e in (m.get("experiments") or _experiments(folder))]
        have = next((x for x in mem if x["folder"] == folder), None)
        if have:
            have["experiments"] = sorted(set(have["experiments"]) | set(exps), key=lambda s: (0, int(s), "") if s.isdigit() else (1, 0, s))
            if m.get("tag"):
                have["tag"] = str(m["tag"])
        else:
            idx = max([0] + [x["index"] for x in mem] + [x["index"] for x in (old or {}).get("removed") or []]) + 1   # a removed folder's letter is not used again
            if idx > len(LETTERS):
                raise ValueError("at most %d data folders in one project" % len(LETTERS))
            mem.append(dict(index=idx, folder=folder, tag=LETTERS[idx - 1], label=str(m.get("tag") or os.path.basename(folder)), experiments=exps))
    width = _width(mem)
    os.makedirs(dest, exist_ok=True)
    jobs = []
    for m in mem:
        for e in m["experiments"]:
            src = os.path.join(m["folder"], e)
            if not os.path.isdir(src):
                raise ValueError("no experiment %s in %s" % (e, m["folder"]))
            ln = link_name(m["index"], e, width)
            lp = os.path.join(dest, ln)
            if os.path.islink(lp):                                     # a project made before the whole experiment linked
                if os.path.realpath(lp) != os.path.realpath(src):
                    raise ValueError("%s already links to %s" % (lp, os.path.realpath(lp)))
            elif os.path.isdir(lp):
                acq = os.path.join(lp, "acqus")
                if not (os.path.islink(acq) and os.path.realpath(acq) == os.path.realpath(os.path.join(src, "acqus"))):
                    raise ValueError("%s exists and is not this experiment" % lp)
            elif os.path.exists(lp):
                raise ValueError("%s exists and is not a folder" % lp)
            else:
                make_job(src, lp, e, ln)
            jobs.append(dict(job=ln, member=m["index"], tag=m["tag"], folder=m["folder"], experiment=e, **_exp_info(src)))
    imported = list((old or {}).get("imported") or [])
    for m in mem:
        if not any(x.get("member") == m["index"] for x in imported):
            imported += import_settings(dest, m, width)
    added = {"%s:%s" % (j["tag"], j["experiment"]) for j in jobs}
    for m in mem:
        m["rel"] = os.path.relpath(m["folder"], dest)                  # where the data folder is seen from the project (projmove: after a move)
    man = dict(kind="combined", path=dest, removed=(old or {}).get("removed") or [], name=name or (old or {}).get("name") or os.path.basename(dest), created=(old or {}).get("created") or time.strftime("%Y-%m-%d %H:%M"),
               updated=time.strftime("%Y-%m-%d %H:%M"), width=width, members=mem, jobs=jobs, warnings=differences(jobs), imported=imported,
               ignored=[k for k in ((old or {}).get("ignored") or []) if k not in added])
    os.makedirs(paths.out_dir(dest), exist_ok=True)
    with open(manifest_path(dest), "w") as fh:
        json.dump(man, fh, indent=1)
    return man


def new_experiments(project: str) -> List[dict]:
    """experiments that appeared in the data folders of a combined project after it was made (author
    ), minus those the user chose not to add (``ignored``, "B:33"); [dict(tag, folder, name, pulprog, date, bf1_mhz)]"""
    man = load(project)
    if not man:
        return []
    ign = set(man.get("ignored") or [])
    out = []
    for m in man["members"]:
        if not os.path.isdir(m["folder"]):
            continue
        have = set(m.get("experiments") or [])
        for e in scan(m["folder"])["experiments"]:
            if e["name"] not in have and "%s:%s" % (m["tag"], e["name"]) not in ign:
                out.append(dict(tag=m["tag"], folder=m["folder"], name=e["name"], pulprog=e.get("pulprog", ""), date=e.get("date", ""), bf1_mhz=e.get("bf1_mhz")))
    return out


def ignore(project: str, keys: List[str]) -> dict:
    """remember experiments ("B:33") the user does not want in the project: not offered again on loading (the Add experiments dialog still lists them, unticked)"""
    man = load(project)
    if not man:
        raise ValueError("not a combined project")
    man["ignored"] = sorted(set(man.get("ignored") or []) | set(str(k) for k in keys))
    with open(manifest_path(project), "w") as fh:
        json.dump(man, fh, indent=1)
    return dict(ignored=man["ignored"])


def differences(jobs: List[dict]) -> List[str]:
    """what differs between the members (field, temperature, date): shown on the page; calibration first handles constant offsets only"""
    w = []
    by: Dict[str, List[dict]] = {}
    for j in jobs:
        by.setdefault(j["tag"], []).append(j)
    fields = {t: sorted({round(j["bf1_mhz"]) for j in js if j.get("bf1_mhz")}) for t, js in by.items()}
    temps = {t: sorted({round(j["temperature_k"], 1) for j in js if j.get("temperature_k")}) for t, js in by.items()}
    if len({f for v in fields.values() for f in v}) > 1:
        w.append("spectrometers differ: " + "; ".join("%s %s MHz" % (t, "/".join(str(f) for f in v)) for t, v in fields.items() if v) +
                 " (peak positions in ppm are comparable after calibration; line widths and resolution differ)")
    allt = [x for v in temps.values() for x in v]
    if allt and max(allt) - min(allt) >= 0.5:
        w.append("temperatures differ by %.1f K: " % (max(allt) - min(allt)) + "; ".join("%s %s K" % (t, "/".join("%.1f" % x for x in v)) for t, v in temps.items() if v) +
                 " (amide 1H move by about -5 to -10 ppb / K, not uniformly: calibration removes the mean offset only)")
    dates = sorted(j["date"][:10] for j in jobs if j.get("date"))
    if dates and dates[0][:7] != dates[-1][:7]:
        w.append("recorded from %s to %s: check that the sample did not change (degradation, pH, buffer)" % (dates[0], dates[-1]))
    return w


def job_source(project: str) -> Dict[str, dict]:
    """job name -> dict(tag, member, folder, experiment) for a combined project; {} otherwise"""
    m = load(project)
    return {j["job"]: dict(tag=j["tag"], member=j["member"], folder=j["folder"], experiment=j["experiment"]) for j in (m or {}).get("jobs", [])}



def import_settings(dest: str, m: dict, width: int) -> List[dict]:
    """The project-level settings of a member folder that was itself a Pheasant project (``<folder>/PheasantNMR/``) into the combined project, with the job names of
    the combined project: the SpinWeave setup (which experiments, sequence, expected-shift source, options), the autoNOE setup, the S2CS / CNNShift predictions and the
    structure files (*.pdb, *.cif) of the folder. Results (SpinWeave / autoNOE runs, structures, quality) are not copied: they are made again in the new project. A file the
    combined project has already is not overwritten (the SpinWeave setup gets the new experiments added). Returns what was imported."""
    from . import paths
    src = paths.out_dir(m["folder"])
    out = paths.out_dir(dest)
    os.makedirs(out, exist_ok=True)
    rename = {e: link_name(m["index"], e, width) for e in m["experiments"] if str(e).isdigit()}
    done = []
    def load(p):
        try:
            return json.load(open(p))
        except (OSError, ValueError):
            return None
    a = load(os.path.join(src, "autoassign-setup.json"))
    if a:
        use = {rename[j]: v for j, v in (a.get("use") or {}).items() if j in rename}
        p = os.path.join(out, "autoassign-setup.json")
        cur = load(p)
        if cur:
            cur.setdefault("use", {}).update(use)
            a = cur
        else:
            a["use"] = use
        a["imported_from"] = (a.get("imported_from") or []) + [m["folder"]]
        json.dump(a, open(p, "w"), indent=1)
        done.append(dict(member=m["index"], what="SpinWeave setup (%d experiments)" % len(use)))
    n = load(os.path.join(src, "autonoe-setup.json"))
    p = os.path.join(out, "autonoe-setup.json")
    if n and not os.path.exists(p):
        n["jobs"] = [dict(j, job=rename[j["job"]]) for j in n.get("jobs") or [] if j.get("job") in rename]
        json.dump(n, open(p, "w"), indent=1)
        done.append(dict(member=m["index"], what="autoNOE setup"))
    sdir = os.path.join(src, "structure")
    if os.path.isdir(sdir):
        os.makedirs(os.path.join(out, "structure"), exist_ok=True)
        for fn in sorted(os.listdir(sdir)):
            q = os.path.join(out, "structure", fn)
            if fn.endswith(".json") and not os.path.exists(q):
                d = load(os.path.join(sdir, fn))
                if d is not None:
                    json.dump(d, open(q, "w"), indent=1)
                    done.append(dict(member=m["index"], what="structure/" + fn))
    for fn in sorted(os.listdir(m["folder"])):
        if fn.lower().endswith((".pdb", ".cif")) and os.path.isfile(os.path.join(m["folder"], fn)) and not os.path.exists(os.path.join(dest, fn)):
            import shutil
            shutil.copy2(os.path.join(m["folder"], fn), os.path.join(dest, fn))
            done.append(dict(member=m["index"], what=fn))
    return done
