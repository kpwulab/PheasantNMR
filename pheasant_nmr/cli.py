"""pheasant command line: info | process | flipcheck | peakshift | phase | view."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__, __codename__


def _cmd_pairs(a):
    """noe: NOE ratio per peak from two spectra."""
    from .ucsf import read_ucsf
    from .peaklist import read_peaklist
    from . import analysis as an
    peaks = read_peaklist(a.peaklist)
    if a.cmd == "noe":
        first, second = read_ucsf(a.first), read_ucsf(a.second)
        if a.auto:                                  # the two files are in any order: decide which is the reference
            g = an.guess_noe_roles(first, second, a.first, a.second)
            print(f"reference = {'first' if g['ref'] == 'a' else 'second'} file (from {g['basis']}: {g['detail']})", file=sys.stderr)
            if g["ref"] == "b":
                first, second = second, first
        rows, sm = an.noe_ratio(first, second, peaks)
        if sm.get("warn"):
            print("warning: " + sm["warn"] + "  (use --auto to let the program decide, or swap the two files)", file=sys.stderr)
        cols, hdr = ("ref", "noe", "ratio", "err"), "assign,w1,w2,I_ref,I_noe,NOE,err"
    out = open(a.output, "w") if a.output else sys.stdout
    out.write(hdr + "\n")
    for r in rows:
        out.write(",".join([str(r.get("assign", "?-?")), f"{r['w1']:.3f}", f"{r['w2']:.4f}"] + ["" if r.get(k) is None else f"{r[k]:.6g}" for k in cols]) + "\n")
    print(f"{a.cmd}: {sm['used']}/{sm['n']} peaks, mean {sm['mean']:.4g}" + (f", sd {sm['std']:.3g}" if sm.get("std") is not None else "") + (f" Hz in the {sm['dim_label']} dimension" if "dim_label" in sm else "") if sm.get("mean") is not None else f"{a.cmd}: no result", file=sys.stderr)      # no medians


def _cmd_peakshift(a):
    """peakshift: is a peak list systematically shifted against a spectrum? Prints the evidence; writes a moved list only with -o."""
    from .ucsf import read_ucsf
    from .peaklist import read_peaklist, write_poky_list
    from . import analysis as an
    peaks = read_peaklist(a.peaklist)
    r = an.estimate_list_shift(read_ucsf(a.spectrum), peaks, tol_h=a.tol_h, tol_n=a.tol_n, max_h=a.max_h, max_n=a.max_n)
    print(f"{len(peaks)} list peaks, {r['maxima']} maxima in the spectrum")
    print(f"best displacement of the list: 1H {r['dh']:+.4f} ppm, 15N {r['dn']:+.3f} ppm"
          + (f" (spread {r['spread_h']:.4f} / {r['spread_n']:.3f} ppm)" if r["spread_h"] is not None else ""))
    print(r["note"])
    if a.output:
        if r["significant"] or a.force:
            write_poky_list(a.output, [dict(p, w1=p["w1"] + r["dn"], w2=p["w2"] + r["dh"]) for p in peaks])
            print(f"wrote {a.output} (every peak moved by that displacement)")
        else:
            print("not written: no clear systematic shift (use --force to move the list anyway)")


def _expand(tokens):
    """'31 33-35 40,41' -> ['31','33','34','35','40','41']"""
    out = []
    for t in tokens:
        for part in str(t).split(","):
            if "-" in part and all(x.isdigit() for x in part.split("-", 1)):
                lo, hi = (int(x) for x in part.split("-", 1))
                out += [str(i) for i in range(lo, hi + 1)]
            elif part:
                out.append(part)
    return out


def _cmd_batch(a):
    """batch: process several experiments of a project folder with the same parameters and save them like Save .ucsf."""
    from .batch import process_experiment, kind_of
    from .params import read_params
    from .phaser import is_bruker, find_saved_params
    from .bruker import read_jcamp
    proj = os.path.abspath(a.project)
    names = _expand(a.exps)
    if a.like:
        like = str(read_jcamp(os.path.join(proj, a.like, "acqus")).get("PULPROG", ""))
        names += [n for n in sorted(os.listdir(proj), key=lambda s: (0, int(s)) if s.isdigit() else (1, 0))
                  if is_bruker(os.path.join(proj, n)) and str(read_jcamp(os.path.join(proj, n, "acqus")).get("PULPROG", "")) == like]
    names = [n for n in dict.fromkeys(names)]
    if not names:
        raise SystemExit("no experiments: give them (--exps 31-40) or --like EXP")
    if a.params:
        params = read_params(a.params)
    elif a.source:
        files = find_saved_params(os.path.join(proj, a.source))
        if not files:
            raise SystemExit(f"experiment {a.source} has no saved parameters")
        params = read_params(files[0])
    else:
        raise SystemExit("give the parameters: --params FILE or --from EXP (its saved parameters)")
    bad = 0
    for n in names:
        d = os.path.join(proj, n)
        if not is_bruker(d):
            print(f"{n}: not an experiment folder"); bad += 1; continue
        try:
            r = process_experiment(d, params, a.overwrite)
        except Exception as e:
            print(f"{n}: FAILED {type(e).__name__}: {e}"); bad += 1; continue
        tag = "skipped" if r["skipped"] else "ok"
        print(f"{n} [{r['kind']}] {tag}: {r['note']}" + (f"  ({len(r['files'])} file{'s' if len(r['files']) != 1 else ''})" if r["files"] else ""))
    if bad:
        raise SystemExit(1)


def _cmd_info(a):
    from .bruker import read_bruker
    s = read_bruker(a.expdir)
    print(f"{a.expdir}\n  data shape {s.data.shape} ({s.data.dtype})")
    for i, ax in enumerate(s.axes):
        print(f"  dim{i}: {ax.label:>4}  td={ax.td:<5} sw={ax.sw_hz:.2f} Hz  obs={ax.obs_mhz:.4f} MHz  car={ax.car_ppm:.3f} ppm")


def _params_from_args(a) -> dict:
    p = {}
    if a.params:
        from .params import read_params
        p.update(read_params(a.params))
    for k in ("p0", "p1", "p0_2", "p1_2"):
        v = getattr(a, k)
        if v is not None:
            p[k] = v
    if a.poly:
        p["poly"] = {"direct": a.poly in ("direct", "both"), "indirect": a.poly in ("indirect", "both")}
    if a.flip is not None:
        p["flip"] = a.flip
    if a.zf_direct is not None or a.zf_indirect is not None:
        p["zf"] = {k: v for k, v in (("direct", a.zf_direct), ("indirect", a.zf_indirect)) if v is not None}
    if a.sol is not None or a.sol_fl is not None or a.sol_shape is not None:
        p["sol"] = {"on": True if a.sol is None else a.sol}
        if a.sol_fl is not None:
            p["sol"]["fl"] = a.sol_fl
        if a.sol_shape is not None:
            p["sol"]["shape"] = a.sol_shape
    if a.ref_water is not None or a.ref_temp is not None or a.ref:
        p["ref"] = {"on": True, **{k: v for k, v in (("temp", a.ref_temp), ("water_obs", a.ref_water_obs), ("water_ref", a.ref_water)) if v is not None}}
    if getattr(a, "noe_sat", None):
        p["noe"] = {"sat": a.noe_sat}
    ip = {k: v for k, v in (("k", a.ap_scale), ("d0", a.ap_offset_f2), ("d0_2", a.ap_offset_f1)) if v is not None}
    if ip:
        p["ipap"] = ip
    lp = {}
    if a.lp is not None:
        lp["on"] = a.lp
    for k in ("order", "pred"):
        v = getattr(a, "lp_" + k)
        if v is not None:
            lp[k] = v
            lp.setdefault("on", True)
    if a.lp_fb is not None:
        lp["fb"] = a.lp_fb
    if lp:
        p["lp"] = {**p.get("lp", {}), **lp}
    if a.ext is not None:
        p["ext"] = None if a.ext.lower() == "none" else [float(x) for x in a.ext.split(":")]
    return p


def _cmd_flipcheck(a):
    from .bruker import read_bruker
    from .orient import detect_flip
    r = detect_flip(read_bruker(a.expdir))
    print(f"indirect {r['nucleus']}, carrier {r['carrier_ppm']:.2f} ppm, {r['n_peaks']} peaks used")
    print(f"suggestion: {'FLIP' if r['flip'] else 'keep as is'}   confidence: {r['confidence']}   score: {r['score']:.1f}")
    print(r["note"])
    print("This is a suggestion from protein statistics only. Check the 2D view; if the pattern looks "
          "mirrored, re-run with --flip (or tick it in the phaser).")


def _cmd_process(a):
    from .pipeline import process, process_ipap, merged
    from .ucsf import write_ucsf
    from .bruker import is_ipap, is_hetnoe
    params = _params_from_args(a)
    out = a.output or os.path.basename(os.path.normpath(a.expdir)) + ".ucsf"
    if is_hetnoe(a.expdir):                    # interleaved heteronuclear NOE: write the NOE and the reference spectrum
        from .params import write_params_txt
        from .pipeline import process_noe
        res = process_noe(a.expdir, params)
        stem = os.path.splitext(out)[0]
        for comp, key in (("NOE", "noe"), ("REF", "ref")):
            write_ucsf(f"{stem}-{comp}.ucsf", res[key], comment=f"Pheasant NMR {__version__} {comp}")
        write_params_txt(stem + ".params.txt", params, source=os.path.abspath(a.expdir), output=f"{stem}-NOE.ucsf")
        print(f"hetNOE: wrote {stem}-NOE.ucsf and {stem}-REF.ucsf {tuple(res['noe'].data.shape)}; "
              + (f"median NOE/reference ratio {res['ratio']:.2f} over {res['peaks']} peaks" + ("; the recorded order of the two classes was swapped" if res["swapped"] else "")
                 if res["ratio"] else "too few peaks to check the ratio"))
        return
    if is_ipap(a.expdir):                      # IPAP: write IP, AP and the two components
        from .params import write_params_txt
        res = process_ipap(a.expdir, params)
        stem = os.path.splitext(out)[0]
        names = []
        for comp, key in (("IP", "ip"), ("AP", "ap"), ("up", "up"), ("down", "down")):
            write_ucsf(f"{stem}-{comp}.ucsf", res[key], comment=f"Pheasant NMR {__version__} {comp}")
            names.append(f"{stem}-{comp}.ucsf")
        write_params_txt(stem + ".params.txt", params, source=os.path.abspath(a.expdir), output=names[0])
        print("IPAP: wrote " + ", ".join(names) + f" {tuple(res['ip'].data.shape)} and {stem}.params.txt")
        return
    from .threed import is_3d
    if not is_3d(a.expdir) and os.path.isfile(os.path.join(a.expdir, "nuslist")) and os.path.isfile(os.path.join(a.expdir, "acqu3s")):
        # NUS 3D: reconstruction by IST (nus.py), then the 3D processing; the phases etc. come from a processed uniform 3D of the same kind (--threed-params)
        from .nus import process_nus_3d
        from .threed import params_from_planes
        p3 = params.get("threed")
        if getattr(a, "threed_params", None):
            sv = json.load(open(a.threed_params))
            o = sv.get("options", {})
            pl = sv["planes"]
            p3 = params_from_planes(pl["f2f3"], pl.get("f1f3"), rev=o.get("rev", "auto"), lp=bool(o.get("lp")), poly=bool(o.get("poly")), poly_order=int(o.get("poly_order") or 1))
        ist = {k: v for k, v in (("itr", getattr(a, "ist_iter", None)), ("gamma", getattr(a, "ist_gamma", None)), ("extend", getattr(a, "ist_extend", None))) if v is not None}
        spec = process_nus_3d(a.expdir, p3, progress=lambda m, fr=None: print("  " + m + (f"  {100 * fr:.0f} %" if fr is not None and m != "done" else ""), flush=True), ist=ist)
        spec = _hsqc_check_cli(spec, a.expdir, (p3 or {}).get("f2", {}).get("rev", "auto") if isinstance(p3, dict) else "auto")
        write_ucsf(out, spec, comment=f"Pheasant NMR {__version__} 3D NUS (IST)", order=[0, 1, 2])
        chk = spec.meta.get("nus_check") or {}
        if chk.get("text"):
            print(("WARNING: " if chk.get("level") == "poor" else "Note: ") + chk["text"])
        n = spec.meta.get("nus", {})
        print(f"NUS 3D: {n.get('sampled')} sampled points of {n.get('grid')}, IST {n.get('ist')}; wrote {out} {tuple(spec.data.shape)} ({' x '.join(x.label for x in spec.axes)})")
        return
    if is_3d(a.expdir):                        # uniform 3D (HN-detected triple resonance): 13C x 15N x 1H cube
        from .threed import process_3d, read_bruker_3d
        spec = process_3d(read_bruker_3d(a.expdir), params.get("threed"), progress=lambda m, fr=None: print("  " + m + (f"  {100 * fr:.0f} %" if fr is not None and m != "done" else ""), flush=True))
        spec = _hsqc_check_cli(spec, a.expdir, ((params.get("threed") or {}).get("f2") or {}).get("rev", "auto"))
        write_ucsf(out, spec, comment=f"Pheasant NMR {__version__} 3D", order=[0, 1, 2])
        print(f"3D: wrote {out} {tuple(spec.data.shape)} ({' x '.join(x.label for x in spec.axes)}); 15N axis {'reversed (REV)' if spec.meta.get('rev15n') else 'as transformed'}")
        o = spec.meta.get("orientation") or {}
        if o.get("mirrored"):
            print("WARNING: the amide 15N shifts of this cube look mirrored about the carrier (protein statistics); set threed f2 rev to the other value and check")
        elif o.get("mirrored") is False:
            print(f"15N orientation agrees with protein statistics ({o['peaks']} H-N peaks)")
        return
    spec = process(a.expdir, params)
    write_ucsf(out, spec, comment=f"Pheasant NMR {__version__}")
    from .params import write_params_txt
    side = os.path.splitext(out)[0] + ".params.txt"
    write_params_txt(side, params, source=os.path.abspath(a.expdir), output=out)
    print(f"wrote {out} {tuple(spec.data.shape)} and {side}")


def _hsqc_check_cli(spec, expdir, rev):
    """The cube against the 15N / 13C HSQC of the project (as on the page, phaser._hsqc_check_3d); printed."""
    from .phaser import _hsqc_check_3d
    spec = _hsqc_check_3d(spec, expdir, rev)
    chk = spec.meta.get("hsqc_check") or {}
    bad = (chk.get("level") == "mirrored" and not chk.get("fixed")) or chk.get("level") == "poor"
    if chk.get("text"):
        print(("WARNING: " if bad else "HSQC check: ") + chk["text"])
    return spec


def _cmd_solvent(a):
    from .bruker import read_bruker
    from .solvent import detect
    s = read_bruker(a.expdir)
    r = detect(s, s.meta.get("solvent", ""), s.meta.get("te"))
    print(f"declared: {r['declared'] or '(none)'}   family: {r['family']}   detected from the spectrum: {r['detected']}   consistent: {r['consistent']}")
    if r["observed_ppm"] is not None:
        print(f"residual signal: observed {r['observed_ppm']:.3f} ppm, expected {r['expected_ppm']:.3f} ppm (offset {r['offset_ppm']:+.3f})")
    for e in r["evidence"]:
        print("  evidence:", e["family"], f"score {e['score']:.0f}", ", ".join(f"{x['signal']} {x['ppm']:.2f} ppm" for x in e["signals"]))
    if r["tms"]:
        print("a strong signal at 0 ppm: probably TMS (organic solvent)")
    if r["note"]:
        print(r["note"])


def _cmd_phase(a):
    from .phaser import serve
    serve(a.expdir, port=a.port, params_file=a.params, open_browser=not a.no_browser,
          host=a.host, require_token=a.require_token)


def _cmd_view(a):
    from .phaser import serve
    serve(None, port=a.port, open_browser=not a.no_browser, host=a.host, ucsf=a.ucsf)


_COMMANDS = {"modelfree", "license", "selftest", "repair-gpu", "info", "process", "flipcheck", "noe", "batch", "autoassign", "spinweave", "peakshift", "solvent", "phase", "serve", "start", "view", "-h", "--help", "--version"}


def _cmd_modelfree(a):
    """modelfree: diffusion tensor + S2 / te / Rex from R1, R2, NOE (modelfree.py)"""
    from . import modelfree as MF
    ds = []
    for spec in a.data:
        path, _, fld = spec.partition("@")                         # result.json[@MHz] or table.csv@MHz
        if path.endswith(".json"):
            ds.append(MF.dataset_from_autorelax(path, float(fld) if fld else None))
        else:
            if not fld:
                raise SystemExit("a table needs its field: %s@600" % path)
            ds.append(MF.dataset_from_csv(path, float(fld)))
    MF.run(ds, a.structure, a.chain, a.out, r_nh=a.rnh * 1e-10, csa=a.csa * 1e-6, tensor_kind=a.tensor, mc=a.mc, ref_field=a.rex_field, plots=not a.no_plots)
    print("written to %s (modelfree.csv, modelfree.json, tensor2_data.txt%s)" % (a.out, "" if a.no_plots else ", modelfree.png/svg/pdf"))


def _cmd_license(a):
    """license show | activate CODE | import FILE | remove | release-check (licensing.py; registration is voluntary and changes no function)"""
    from . import licensing as L
    if a.action in ("activate", "import"):
        if a.action == "import":
            if not a.arg:
                raise SystemExit("license import FILE.pheasant-license")
            with open(a.arg, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        else:
            text = a.arg or sys.stdin.read()
        try:
            info = L.activate(text, confirm=a.yes)
        except L.LicenseError as e:
            print("not saved: %s%s" % (e, " (add --yes to replace it)" if e.state == "needs_confirm" else ""), file=sys.stderr)
            return sys.exit(1)
        print("saved: %s, %s, valid %s to %s (kept in %s)" % (info.kind(), info.institution, info.not_before.date(), info.expires_at.date(), L.key_file()))
    elif a.action == "remove":
        print("removed %s" % L.key_file() if L.deactivate() else "no license code stored (%s)" % L.key_file())
    elif a.action == "release-check":
        todo = L.release_check()
        print("\n".join(["open release settings:"] + ["  - " + t for t in todo]) if todo else "all release settings are set")
        return sys.exit(1 if todo else 0)
    else:
        st = L.status()
        print("%s %s: %s" % (st["product"], st["version"], st["message"]))
        lic = st.get("license")
        if lic:
            print("  %s; %s%s; license %s; %s to %s; terms %s%s" % (lic["kind"], lic["institution"], (", " + lic["group_name"]) if lic["group_name"] else "",
                  lic["license_id"], lic["not_before"][:10], lic["expires_at"][:10], lic["terms_version"], " (TEST key)" if lic["test_key"] else ""))
        print("  every function works the same with or without registration")


def _with_default_command(argv):
    """``pheasant``, ``pheasant /path/to/job`` and ``pheasant --port 8766`` start the browser app (the command ``phase``, also called ``serve`` / ``start``); the other commands are named."""
    argv = list(argv)
    i = 0
    while i < len(argv) and (argv[i] == "--workers" or argv[i].startswith("--workers=")):
        i += 1 if "=" in argv[i] else 2
    if i < len(argv) and argv[i] in _COMMANDS:
        return argv
    return argv[:i] + ["phase"] + argv[i:]


def _read_sequence(arg: str) -> str:
    """A sequence given as letters or as the path of a plain / FASTA file (the first record)."""
    import os
    text = open(arg).read() if os.path.isfile(arg) else arg
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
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
        raise SystemExit("the sequence must be one-letter codes of the 20 amino acids" + (" (not: %s)" % ", ".join(bad) if bad else ""))
    return seq


def _cmd_autoassign(a):
    """autoassign backbone FOLDER --sequence SEQ: the residue of every HSQC peak from the peak lists of the triple-resonance experiments of a folder."""
    import json
    import os
    from .autoassign import io_peaks, outputs, predictors
    from .autoassign.backbone import run_backbone
    seq = _read_sequence(a.sequence)
    lists, hnn_lists = io_peaks.read_backbone_set(a.folder, a.hsqc)
    if a.predictor == "nef":
        pseq, mu, sg = predictors.from_nef(a.nef)
        mu, sg, note = predictors.fit_to_reference(seq, pseq, mu, sg)
        if note:
            print("expected shifts: " + note, file=sys.stderr)
    elif a.predictor == "structure":
        pseq, mu, sg = predictors.from_structure(a.structure, a.chain, a.source)
        mu, sg, note = predictors.fit_to_reference(seq, pseq, mu, sg)
        if note:
            print("expected shifts: " + note, file=sys.stderr)
    else:
        mu, sg = predictors.random_coil_predictor(seq)
    sc_lists = []
    scdir = a.sidechains or (os.path.join(a.folder, "sidechains") if os.path.isdir(os.path.join(a.folder, "sidechains")) else None)
    if scdir and not a.no_sidechains:
        sc_lists = io_peaks.read_side_chain_set(scdir)
    print("lists: " + ", ".join("%s %d" % (l.kind, len(l)) for l in lists) + (" | HNN: " + ", ".join("%s %d" % (l.name, len(l)) for l in hnn_lists) if hnn_lists else "")
          + (" | side chains: " + ", ".join("%s %d" % (l.kind, len(l)) for l in sc_lists) if sc_lists else "") + " | predictor: " + a.predictor)
    res = run_backbone(lists, seq, mu, sg, hnn_lists=hnn_lists, sidechain_lists=sc_lists, signed=not a.unsigned, unfold_hnn=a.unfold_hnn, use_noe=a.noe)
    out = a.output or os.path.join(os.getcwd(), "autoassign-backbone")
    os.makedirs(out, exist_ok=True)
    outputs.write_csv(res, os.path.join(out, "backbone-assignment.csv"), a.first)
    n = outputs.write_poky(res, os.path.join(out, "backbone-assignment.list"), a.first, a.min_p)
    outputs.write_json(res, os.path.join(out, "backbone-assignment.json"), dict(folder=os.path.abspath(a.folder), sequence=seq, first=a.first, predictor=a.predictor, min_p=a.min_p, signed=not a.unsigned, sidechains=[l.kind for l in sc_lists], noe=a.noe, unfold_hnn=a.unfold_hnn))
    print("roots %d, assigned %d; classes: %s" % (len(res.roots), len(res.decision), json.dumps(res.summary())))
    print("13C offsets estimated against the predictor: %s" % {k: round(v, 2) for k, v in res.offsets.items()})
    for w in res.warnings:
        print("warning:", w)
    print("written to %s (backbone-assignment.csv, .list with %d peaks of probability >= %.2f, .json)" % (out, n, a.min_p))
    return 0


def _utf8_mode() -> None:
    """Pheasant NMR reads and writes its text files as UTF-8. Where the system's default is another encoding (Windows: cp1252, cp950 ...), the command runs
    again in Python's UTF-8 mode (``-X utf8``; PYTHONUTF8=1 for the worker processes it starts), instead of every ``open`` naming the encoding."""
    import locale
    if sys.flags.utf8_mode or os.environ.get("PYTHONUTF8") == "0" or os.environ.get("PHEASANT_UTF8_RERUN"):
        return
    if (locale.getpreferredencoding(False) or "").lower().replace("-", "") in ("utf8", ""):
        return
    import subprocess
    env = dict(os.environ, PYTHONUTF8="1", PHEASANT_UTF8_RERUN="1")
    p = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "pheasant_nmr.cli"] + sys.argv[1:], env=env)
    while True:
        try:
            sys.exit(p.wait())
        except KeyboardInterrupt:                    # Ctrl-C reaches both: the run ends itself, this one waits for it
            continue


def main(argv=None):
    if argv is None:
        _utf8_mode()
    argv = _with_default_command(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="pheasant", description="Pheasant NMR: NMR processing and structure from NOESY (Bruker -> UCSF)")
    ap.add_argument("--version", action="version", version=f"Pheasant NMR {__version__} ({__codename__})")
    ap.add_argument("--workers", type=int, help="worker processes for long steps such as the 3D transform (default: half of the cores; 1 = one process)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("modelfree", help="model-free analysis: modelfree --data RUN/result.json [--data other field] [--structure X.pdb] -o DIR")
    s.add_argument("--data", action="append", required=True, help="an autoRelax result.json (field from the run; override with @MHz) or a CSV residue,R1,dR1,R2,dR2,NOE,dNOE @MHz; once per field")
    s.add_argument("--structure", help="PDB or mmCIF (AF3 models too) for the NH directions; omitted: isotropic tensor only")
    s.add_argument("--chain")
    s.add_argument("-o", "--out", required=True)
    s.add_argument("--tensor", choices=["auto", "iso", "axial", "aniso"], default="auto", help="auto: chosen by F-tests")
    s.add_argument("--rnh", type=float, default=1.02, help="N-H distance (A), default 1.02")
    s.add_argument("--csa", type=float, default=-172.0, help="15N CSA (ppm), default -172")
    s.add_argument("--mc", type=int, default=200, help="Monte Carlo data sets (0: none)")
    s.add_argument("--rex-field", type=float, help="the field (MHz) Rex is given at (default: the first data set)")
    s.add_argument("--no-plots", action="store_true")
    s.set_defaults(fn=_cmd_modelfree)

    s = sub.add_parser("license", help="voluntary registration: license show | activate CODE | import FILE | remove (no function depends on it)")
    s.add_argument("action", choices=["show", "activate", "import", "remove", "release-check"])
    s.add_argument("arg", nargs="?", help="activate: the code (omitted: read from stdin); import: a .pheasant-license file")
    s.add_argument("--yes", action="store_true", help="replace a stored code that expires later")
    s.set_defaults(fn=_cmd_license)

    s = sub.add_parser("info", help="show parameters of a Bruker experiment")
    s.add_argument("expdir"); s.set_defaults(fn=_cmd_info)

    s = sub.add_parser("process", help="process a 2D experiment to .ucsf")
    s.add_argument("expdir"); s.add_argument("-o", "--output")
    s.add_argument("--params", help="parameter file (.txt from 'pheasant phase' / a previous run; old .json also works)")
    s.add_argument("--p0", type=float); s.add_argument("--p1", type=float)
    s.add_argument("--p0-2", dest="p0_2", type=float); s.add_argument("--p1-2", dest="p1_2", type=float)
    s.add_argument("--ext", help="direct-dimension region 'hi:lo' in ppm, or 'none'")
    s.add_argument("--poly", nargs="?", const="both", choices=["both", "direct", "indirect"],
                   help="POLY baseline correction (default when given: both dimensions)")
    s.add_argument("--noe-sat", choices=["auto", "even", "odd"], help="interleaved hetNOE: which recorded FID class is saturated (default auto: from the data)")
    s.add_argument("--flip", action=argparse.BooleanOptionalAction, default=None,
                   help="mirror the indirect dimension (default: off; see 'flipcheck')")
    s.add_argument("--zf-direct", type=float, help="zero-fill factor, direct dimension (default 2: next power of 2 >= 2 x points)")
    s.add_argument("--zf-indirect", type=float, help="zero-fill factor, indirect dimension (default 2)")
    s.add_argument("--ap-scale", type=float, help="IPAP data: scale of the AP part in IP +- k*AP (default 1)")
    s.add_argument("--ap-offset-f2", type=float, help="IPAP data: AP phase offset from IP in the direct dimension, degrees (default -90)")
    s.add_argument("--ap-offset-f1", type=float, help="IPAP data: AP phase offset from IP in the indirect dimension, degrees (default 90)")
    s.add_argument("--sol", action=argparse.BooleanOptionalAction, default=None,
                   help="time-domain solvent suppression (also switched on by --sol-fl/--sol-shape)")
    s.add_argument("--sol-fl", type=int, help="smoother half-width in points (default 16)")
    s.add_argument("--sol-shape", type=int, choices=[1, 2, 3], help="1 boxcar, 2 sine (default), 3 sine squared")
    s.add_argument("--ref", action="store_true", help="reference ppm from the water signal and temperature (15N/13C via IUPAC ratios)")
    s.add_argument("--ref-temp", type=float, help="temperature in K (default: TE from the data)")
    s.add_argument("--ref-water-obs", type=float, help="ppm where the water peak sits on the unreferenced axis (default: carrier)")
    s.add_argument("--ref-water", type=float, help="ppm the water should have (default: from the temperature)")
    s.add_argument("--lp", action=argparse.BooleanOptionalAction, default=None,
                   help="linear prediction of the indirect dimension (also switched on by --lp-order/--lp-pred)")
    s.add_argument("--lp-order", type=int, help="LP order (default 8)")
    s.add_argument("--lp-pred", type=int, help="points to add (default 0 = double the acquired points)")
    s.add_argument("--lp-fb", action=argparse.BooleanOptionalAction, default=None,
                   help="forward-backward LP (default) or forward only (--no-lp-fb)")
    s.add_argument("--threed-params", help="NUS 3D: the saved parameters of a processed 3D (PheasantNMR/PheasantNMR-3D.params.json of a uniform job): phases, window, LP, POLY")
    s.add_argument("--ist-iter", type=int, help="NUS 3D: IST iterations (default 500)")
    s.add_argument("--ist-gamma", type=float, help="NUS 3D: factor of the threshold per iteration (default 0.99)")
    s.add_argument("--ist-extend", type=float, help="NUS 3D: cut the time domain of the reconstruction at this many times the acquired grid (1 = as acquired, default; 2 = twice as long, an extension that needs no LP)")
    s.set_defaults(fn=_cmd_process)

    s = sub.add_parser("flipcheck", help="suggest whether the indirect dimension should be flipped")
    s.add_argument("expdir"); s.set_defaults(fn=_cmd_flipcheck)

    s = sub.add_parser("noe", help="heteronuclear NOE ratio per peak of a peak list: noe REF.ucsf NOE.ucsf LIST")
    s.add_argument("first", metavar="REF.ucsf"); s.add_argument("second", metavar="NOE.ucsf"); s.add_argument("peaklist")
    s.add_argument("--auto", action="store_true", help="the two files may be in any order: decide which is the reference (file names, then peak heights)")
    s.add_argument("-o", "--output"); s.set_defaults(fn=_cmd_pairs)

    s = sub.add_parser("batch", help="process several experiments of a project folder with the same parameters: batch PROJECT --exps 31-40 --from 30")
    s.add_argument("project", help="folder that contains the experiment folders")
    s.add_argument("--exps", nargs="*", default=[], help="experiment numbers: 31 33-35 40,41")
    s.add_argument("--like", help="also every experiment with the same pulse program as this one")
    s.add_argument("--params", help="parameter file (PheasantNMR.params or .params.txt)")
    s.add_argument("--from", dest="source", help="use the saved parameters of this experiment")
    s.add_argument("--overwrite", action="store_true", help="process again experiments that already have a spectrum")
    s.set_defaults(fn=_cmd_batch)


    s = sub.add_parser("autoassign", aliases=["spinweave"], help="SpinWeave: automatic assignment from peak lists: autoassign backbone FOLDER --sequence SEQ [--predictor random-coil|nef|structure]")
    s.add_argument("what", choices=["backbone"], help="what to assign (side chains and NOE are not ported yet)")
    s.add_argument("folder", help="folder of the peak lists (NEF of the 3D experiments and the 15N-HSQC list)")
    s.add_argument("--sequence", required=True, help="one-letter sequence, or a FASTA / plain text file")
    s.add_argument("--first", type=int, default=1, help="the number of the first residue of the sequence (default 1)")
    s.add_argument("--hsqc", help="file name of the HSQC list in the folder (default: the one with hsqc and 15N in its name)")
    s.add_argument("--predictor", choices=["random-coil", "nef", "structure"], default="random-coil", help="where the expected CA, CB, CO come from (default random coil)")
    s.add_argument("--nef", help="NEF shift list of the S2CS tab (with --predictor nef)")
    s.add_argument("--structure", help="PDB / mmCIF file (with --predictor structure: the S2CS model of Pheasant NMR is run on it)")
    s.add_argument("--chain", help="chain of the structure")
    s.add_argument("--source", default="crystal", choices=["crystal", "boltz", "nmr"], help="kind of structure for S2CS (default crystal)")
    s.add_argument("--min-p", type=float, default=0.5, help="the peak list written has the peaks of at least this probability (default 0.5)")
    s.add_argument("--sidechains", help="folder of the side-chain lists (CSV of C(CO)NH, 15N-TOCSY, HBHA(CO)NH, H(CCO)NH, 15N-NOESY; default: the sub-folder `sidechains` of FOLDER when it exists)")
    s.add_argument("--no-sidechains", action="store_true", help="do not use side-chain lists even if there are some")
    s.add_argument("--noe", action="store_true", help="also use the 15N-NOESY-HSQC for the links between residues (it added nothing on the test data)")
    s.add_argument("--unfold-hnn", action="store_true", help="the (H)N(CA)NNH lists are folded in the origin-N dimension: unfold them and add the amides they confirm to the roots")
    s.add_argument("--unsigned", action="store_true", help="do not use the sign of the CB peaks of HNCACB / CBCA(CO)NH")
    s.add_argument("-o", "--output", help="output folder (default ./autoassign-backbone)")
    s.set_defaults(fn=_cmd_autoassign)
    s = sub.add_parser("peakshift", help="detect a systematic shift of a peak list against a spectrum: peakshift SPECTRUM.ucsf LIST [-o MOVED.list]")
    s.add_argument("spectrum", metavar="SPECTRUM.ucsf"); s.add_argument("peaklist")
    s.add_argument("--tol-h", type=float, default=0.02, help="1H tolerance of a match, ppm (default 0.02)")
    s.add_argument("--tol-n", type=float, default=0.2, help="15N tolerance of a match, ppm (default 0.2)")
    s.add_argument("--max-h", type=float, default=0.15, help="largest 1H shift looked for, ppm (default 0.15)")
    s.add_argument("--max-n", type=float, default=2.0, help="largest 15N shift looked for, ppm (default 2)")
    s.add_argument("-o", "--output", help="write the list moved by the detected shift (only when the shift is clear)")
    s.add_argument("--force", action="store_true", help="with -o: write even when the evidence is weak")
    s.set_defaults(fn=_cmd_peakshift)

    s = sub.add_parser("solvent", help="declared solvent and what the spectrum shows (residual signals)")
    s.add_argument("expdir"); s.set_defaults(fn=_cmd_solvent)

    s = sub.add_parser("phase", aliases=["serve", "start"], help="start the Pheasant NMR browser app (this is the default: plain `pheasant` or `pheasant /path/to/job` does it; the name phase is the old one)")
    s.add_argument("expdir", nargs="?", help="a project folder or an experiment; omitted: the last session")
    s.add_argument("--params")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--no-browser", action="store_true")
    s.add_argument("--require-token", action="store_true", help="a random key is needed to use the server (printed in the address it opens): for a computer that other people also log in to; always on with a --host that is not this computer")
    s.set_defaults(fn=_cmd_phase)

    s = sub.add_parser("selftest", help="check what this computer can run (packages, models, GPU, OpenMM, Xplor-NIH); nothing is changed")
    s.set_defaults(fn=lambda a: sys.exit(__import__("pheasant_nmr.selftest", fromlist=["run"]).run()))

    s = sub.add_parser("repair-gpu", help="make OpenMM's GPU work with this NVIDIA driver (holds NVRTC at the driver's CUDA version); --check changes nothing")
    s.add_argument("--check", action="store_true", help="only report")
    s.set_defaults(fn=lambda a: sys.exit(__import__("pheasant_nmr.gpufix", fromlist=["repair"]).repair(apply=not a.check)))

    s = sub.add_parser("view", help="view a processed 2D .ucsf spectrum in a browser")
    s.add_argument("ucsf"); s.add_argument("--port", type=int, default=8766)
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--no-browser", action="store_true")
    s.set_defaults(fn=_cmd_view)

    a = ap.parse_args(argv)
    if getattr(a, "workers", None):
        os.environ["PHEASANT_WORKERS"] = str(a.workers)                 # processes for the long steps (3D now, NUS later); default: half of the cores
    a.fn(a)


if __name__ == "__main__":
    main()
