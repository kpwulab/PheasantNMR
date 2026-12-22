"""Method 5c, default NOE source (after the six-approach comparison: "by default we have all NOEs go in one time, shrink a few runs, then water by
OpenMM, same #5 protocol"): the NOESY peaks of a structure run's setup (its picked or saved peak lists, SpinWeave shifts and offsets) assigned from the TEMPLATE, every assigned
peak (all tiers, p >= MINP = the lowest probability 5a uses), its candidates as one ambiguous restraint (r^-6 sum), intensity classes calibrated on the template (as step A of 5a
does on its last ensemble), the template's backbone H-bonds and the phi / psi windows of the run. Nothing screened or cleaned: the Xplor-NIH cycles of 5c leave out what the
structures violate.

    build(source_run_dir, out_dir) -> dict(peaks_assigned, restraints, classes, hbonds, torsions, ambiguous)
writes noe_hbond.tbl (NOEs, then the H-bonds after the line "... backbone H-bonds ..."), torsion.tbl, seq.txt in ``out_dir``."""
from __future__ import annotations

import json
import os
import shutil

from ..calc3d import runner as RN, engine, geometry, export as EX, noe as N

MINP = 0.3
AA3 = dict(A="ALA", R="ARG", N="ASN", D="ASP", C="CYS", Q="GLN", E="GLU", G="GLY", H="HIS", I="ILE", L="LEU", K="LYS", M="MET", F="PHE", P="PRO", S="SER", T="THR",
           W="TRP", Y="TYR", V="VAL")


def build(src: str, out: str, log=print, uniform: bool = False) -> dict:
    """``uniform`` (research trial, author): every NOE 1.8 - 6.0 A, no intensity classes"""
    s = json.load(open(os.path.join(src, "setup.json")))
    tmp = os.path.join(out, "assign_run")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    json.dump(s, open(os.path.join(tmp, "setup.json"), "w"))
    r = RN.Run(tmp)                                                          # only its assignment code (as 5a's first round, but every tier)
    st = s["structure"]
    seq, first = s["sequence"], int(s["first"])
    r.M = M = engine.Model(st["text"], st.get("chain") or None, seq, first, "cpu", 1)
    r.prior = None
    try:
        from ...autoassign import service as aas, template as T
        kind = "nmr" if len(T.parse(st["text"], st.get("chain") or None)[0]) > 1 else "crystal"
        r.prior, _ = aas.side_chain_prior(s.get("project") or "", dict(predictor=dict(type="structure", text=st["text"], chain=st.get("chain") or None, source=kind,
                                                                                      name=st.get("name", ""))), seq, first)
    except Exception as e:
        log("shifts of the unassigned protons: typical shifts (%s)" % str(e)[:80])
    ss = geometry.template_ss(st["text"], st.get("chain") or None, M.pdb_to_seq)
    tors, tnote = geometry.torsion_windows((s.get("torsions") or {}).get("source", "both"), M.names, M.start_xyz(), ss, (s.get("torsions") or {}).get("cnnshift_rows"))
    hb = geometry.template_hbonds(M.names, M.start_xyz(), ss)
    S = M.sites()
    resu = r.assign(st["text"], st.get("chain") or None, os.path.join(tmp, "proj"), MINP)
    allp = resu["result"]["peaks"]
    P = [p for p in allp if p["state"] == "assigned" and p["p"] >= MINP and p.get("candidates")]
    X0 = M.start_xyz()[None]
    info = N.peak_info(S, M.resname, P, X0, X0, allp)
    med, Kget = N.calibrate(info)
    bounds = N.class_bounds(info, Kget)
    if uniform:
        bounds = {k: [1.8, 6.0, "uniform 1.8-6.0"] for k in bounds}
    Rs, _ = N.build_restraints(S, [p for p in P if "%s:%s" % (p["job"], p["id"]) in info], bounds)
    atom_of = lambda i: (M.number[M.atoms[i].residue.index], M.atoms[i].residue.name, M.atoms[i].name)       # as the 5a downloads
    noe = EX.write_xplor(EX.groups_of(Rs, atom_of), ("all NOEs assigned from the template, every tier, p >= %.1f, " % MINP) + ("every NOE 1.8 - 6.0 A (no classes)" if uniform else "classes calibrated on the template"))
    hbt = EX.write_xplor(EX.hbond_rows(hb["accepted"], M.resname), "backbone H-bonds of the template")
    open(os.path.join(out, "noe_hbond.tbl"), "w").write(noe + "\n" + hbt)
    open(os.path.join(out, "torsion.tbl"), "w").write(EX.write_xplor_dihedral(EX.torsion_rows(tors, M.resname), "phi/psi windows of the run's setup"))
    open(os.path.join(out, "seq.txt"), "w").write("".join(AA3.get(a, "UNK") + "\n" for a in seq))
    cls = {}
    for b in bounds.values():
        cls[b[2]] = cls.get(b[2], 0) + 1
    shutil.rmtree(tmp, ignore_errors=True)
    return dict(peaks_assigned=len(P), restraints=len(Rs), classes=cls, hbonds=len(hb["accepted"]), torsions=len(tors), torsion_note=tnote,
                ambiguous=sum(1 for x in Rs if len({M.number[M.atoms[i].residue.index] for i in list(x.a) + list(x.b)}) > 2))
