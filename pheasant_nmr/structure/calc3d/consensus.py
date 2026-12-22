"""Consensus of autoNOE and NOEmatch NOE assignments in the 3D structure calculation (option ``noematch``, off by default; a second opinion, not a claimed improvement).

NOEmatch assigns the HSQC roots itself; its table is moved onto the SpinWeave frame and passed through the same autoNOE code. For every peak, in every round:
  same strip and same partner -> FIXED: the partner is kept in later rounds (Screen still checks it; a flagged fixed NOE is reported but stays in Clean by default)
  same resonances, another partner -> AMBIGUOUS restraint (both partners, r^-6 sum); after Screen it becomes unambiguous when one partner holds >= 90 % of the sum
  another resonance (strip or partner atom) -> SET ASIDE: the rounds use autoNOE; afterwards each case is examined in the hold-out ensembles of Screen (report only)
  NOEmatch abstains -> autoNOE as without the option
Modes (``noematch_mode``): ``consensus`` (the rules above), ``union`` (NOEmatch as an additional NOE source; disagreements become ambiguous restraints),
``replace`` (NOEmatch's table only) and ``merge`` (SpinWeave atoms with p >= ``noematch_anchor_p`` kept, NOEmatch's for the rest).
``noematch_anchor`` runs NOEmatch with SpinWeave's confident atoms (p >= ``noematch_anchor_p``, default 0.9) fixed; ``noematch_lists`` selects the saved peak tables ("saved", default) or the run's NOESY lists ("run").
Output goes to ``noematch/``, ``R*/consensus.json`` and the ``FINAL/noematch_*`` files of the run.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import os
import shutil

import numpy as np


class Consensus:
    def __init__(self, run):
        self.r = run
        self.fixed = {}                 # "job:id" -> (res, site), kept from the round where autoNOE and NOEmatch agreed
        self.last = {}                  # "job:id" -> category of the last round
        self.cat3 = {}                  # the set-aside peaks of the last round
        self.counts = []                # per round
        self.ai_assigned = None
        self.mode = (run.o or {}).get("noematch_mode", "consensus")

    # ---- NOEmatch's own assignment (or a given table, option noematch_nef: a research re-run)
    def setup(self):
        from ...autoassign import shifts_io
        from ...noematch import service as NM
        r, s, o = self.r, self.r.s, self.r.o
        d = os.path.join(r.dir, "noematch")
        os.makedirs(d, exist_ok=True)
        if o.get("noematch_nef"):
            src = o["noematch_nef"]
            nef = open(src).read() if os.path.isfile(src) else src
            self.source = "given table (%s)" % (src if os.path.isfile(src) else "text")
            r.log("NOEmatch: the given shift table is used (%s)" % self.source)
        else:
            from ...autoassign import service as aas
            lists = [u for u in s["lists"] if u["kind"] in ("NOESY", "NOESY13C")]
            if not lists:
                raise ValueError("NOEmatch needs a 15N-NOESY-HSQC or 13C-NOESY-HSQC list (the 4D lists are not used by it)")
            if o.get("noematch_lists", "saved") == "saved":                  # the saved peak tables of the jobs (as NOEmatch was trained / validated), not a dense picking of the run
                lists = [dict(u, dir=aas._expdir(s.get("project") or "", u["job"])) for u in lists]
            tp = os.path.join(d, "template.pdb")
            open(tp, "w").write(s["structure"]["text"])
            C = dict(name=os.path.basename(r.dir), out=d, seq=s["sequence"], first=int(s["first"]), template=tp, root_filter=o.get("noematch_root_filter", "ridge+ridge15"),
                     noesy15=[u["dir"] for u in lists if u["kind"] == "NOESY"], noesy13=[u["dir"] for u in lists if u["kind"] == "NOESY13C"], **NM.hsqc_dirs(s.get("project") or ""))
            r.save_status(state="preparing", stage="NOEmatch", message="NOEmatch: assigning the HSQC roots from the NOESY strips and the template")
            anc = dict(assigned=s["assigned"], p_min=float(o.get("noematch_anchor_p", 0.9))) if o.get("noematch_anchor") else None
            res = NM.run_case(C, log=r.log, anchor=anc)
            nef = open(res["nef"]).read()
            self.source = "NOEmatch run (noematch/%s)" % ("anchored/: SpinWeave's confident atoms fixed, %d anchors" % res["anchors"] if anc else "")
        nef, self.off = NM.calibrated(nef, s["assigned"], s["sequence"], int(s["first"]), r.log)
        open(os.path.join(r.dir, "noematch_spinweave_frame.nef"), "w").write(nef)
        sh, names, notes = shifts_io.read_shifts(nef)
        self.ai_assigned, _ = shifts_io.to_result(sh, names, s["sequence"], int(s["first"]))
        ag = NM.agreement(self.ai_assigned, s["assigned"])
        self.agree = ag
        r.log("NOEmatch vs SpinWeave (amide H / N on the same residue within 0.03 / 0.3 ppm): %d same, %d differ%s, %d SpinWeave only, %d NOEmatch only" % (
            ag["same"], ag["differ"], (" (%s)" % ", ".join(str(x) for x in ag["differ_residues"][:30])) if ag["differ"] else "", ag["spinweave_only"], ag["noematch_only"]))
        self.mode = o.get("noematch_mode", "consensus")
        if self.mode not in ("consensus", "union", "replace", "merge"):
            raise ValueError("noematch_mode: consensus | union | replace | merge")
        r.st["noematch"] = dict(source=self.source, atoms=len(sh), mode=self.mode, anchored=bool(o.get("noematch_anchor")), agreement={k: v for k, v in ag.items() if k != "differ_residues"})

    def table_for_run(self):
        """replace / merge: the shift table autoNOE uses instead of SpinWeave's (no per-peak comparison then); None for consensus / union"""
        from ...noematch import service as NM
        if self.mode == "replace":
            self.r.log("NOEmatch mode replace: autoNOE uses NOEmatch's table only")
            return self.ai_assigned
        if self.mode == "merge":
            m = NM.merge_tables(self.r.s["assigned"], self.ai_assigned, float(self.r.o.get("noematch_anchor_p", 0.9)))
            self.r.log("NOEmatch mode merge: SpinWeave's atoms with p >= %g kept; from NOEmatch: %d backbone rows, %d side-chain carbon groups" % (
                m["merged"]["p_min"], m["merged"]["backbone_from_noematch"], m["merged"]["carbon_groups_from_noematch"]))
            self.r.st["noematch"]["merged"] = m["merged"]
            return m
        return None

    def dump(self) -> dict:
        return dict(fixed={k: list(v) for k, v in self.fixed.items()}, last=self.last, cat3=self.cat3, counts=self.counts)

    def load(self, d):
        if not d:
            self.r.log("NOEmatch: the checkpoint has no consensus state (the earlier run was without NOEmatch): nothing is fixed in Screen")
            return
        self.fixed = {k: tuple(v) for k, v in d.get("fixed", {}).items()}
        self.last, self.cat3, self.counts = d.get("last", {}), d.get("cat3", {}), d.get("counts", [])

    # ---- per round: autoNOE with NOEmatch's table, compared peak by peak with autoNOE with SpinWeave's
    def compare(self, res, template_text, chain, work, min_p):
        from ...autoassign import writeback as WB
        r = self.r
        ai = r._assign(template_text, chain, work.rstrip("/") + "_noematch", min_p, assigned=self.ai_assigned)
        aip = {"%s:%s" % (q["job"], q["id"]): q for q in ai["result"]["peaks"]}
        seq, first = r.s["sequence"], int(r.s["first"])
        Asw, Aai = WB.Assigned(r.s["assigned"], seq, first, min_p), WB.Assigned(self.ai_assigned, seq, first, min_p)

        def hs(A, res_, site):
            if site == "H":
                v = [h for r_, n_, h, p_ in A.roots if r_ == res_]
            else:
                v = [h for nm, c, tag, h, p_ in A.protons.get(res_, []) if nm.startswith(site)]
            return float(np.mean(v)) if v else None

        def same_res(res_, site):
            a_, b_ = hs(Asw, res_, site), hs(Aai, res_, site)
            return a_ is not None and b_ is not None and abs(a_ - b_) <= 0.03

        self.cat3 = {}
        cnt = collections.Counter()
        cons = {}
        union = self.mode == "union"
        peaks = res["result"]["peaks"]
        for k_, p in enumerate(peaks):
            if p["state"] != "assigned" or not p.get("candidates"):
                q = aip.get("%s:%s" % (p["job"], p["id"])) if union else None
                if q is not None and q["state"] == "assigned" and q.get("candidates") and q["candidates"][0].get("src") == "assigned" and q.get("strip_src") == "assigned" and not p.get("free"):
                    q = dict(q, consensus="NOEmatch only")                     # union: NOEmatch's NOE that autoNOE did not assign is added with NOEmatch's assignment
                    peaks[k_] = q
                    cons["%s:%s" % (p["job"], p["id"])] = "NOEmatch only"
                    cnt["NOEmatch only (added)"] += 1
                continue
            rid = "%s:%s" % (p["job"], p["id"])
            c0 = p["candidates"][0]
            if rid in self.fixed:                                             # agreed in an earlier round: that partner stays
                fr, fs = self.fixed[rid]
                if (c0["res"], c0["site"]) != (fr, fs):
                    hit = next((c for c in p["candidates"] if (c["res"], c["site"]) == (fr, fs)), None)
                    p["candidates"] = [hit or dict(c0, res=fr, site=fs, label=fs, src="fixed")] + [c for c in p["candidates"] if c is not hit]
                    cnt["fixed, autoNOE moved (kept)"] += 1
                p["consensus"] = cons[rid] = "fixed"
                cnt["fixed"] += 1
                continue
            q = aip.get(rid)
            qt = q["candidates"][0] if q and q["state"] == "assigned" and q.get("candidates") else None
            if qt is None or qt.get("src") != "assigned" or q.get("strip_src") != "assigned":
                p["consensus"] = cons[rid] = "autoNOE only"
                cnt["autoNOE only (NOEmatch abstains)"] += 1
                continue
            if tuple(q["strip"]) == tuple(p["strip"]) and (qt["res"], qt["site"]) == (c0["res"], c0["site"]):
                self.fixed[rid] = (c0["res"], c0["site"])
                p["consensus"] = cons[rid] = "fixed"
                cnt["fixed"] += 1
                continue
            if union and (tuple(q["strip"]) != tuple(p["strip"]) or (qt["res"], qt["site"]) != (c0["res"], c0["site"])):
                p["alt"] = dict(strip=list(q["strip"]), res=qt["res"], site=qt["site"])      # either strip with either partner (r^-6 sum); decided after Screen
                p["amb_ai"] = True
                kind = "resonance" if (tuple(q["strip"]) != tuple(p["strip"]) or not (same_res(c0["res"], c0["site"]) and same_res(qt["res"], qt["site"]))) else "partner"
                p["consensus"] = cons[rid] = "ambiguous (%s)" % kind
                cnt["ambiguous (%s differs)" % kind] += 1
                continue
            if tuple(q["strip"]) != tuple(p["strip"]) or not (same_res(c0["res"], c0["site"]) and same_res(qt["res"], qt["site"])):
                p["consensus"] = cons[rid] = "set aside"
                cnt["set aside (NOEmatch: another resonance assignment)"] += 1
                self.cat3[rid] = dict(job=p["job"], peak=p["id"], kind=("strip" if tuple(q["strip"]) != tuple(p["strip"]) else "partner"), sw_strip=list(p["strip"]), ai_strip=list(q["strip"]),
                                      sw_partner=[c0["res"], c0["site"]], ai_partner=[qt["res"], qt["site"]], sw_p=c0["p"], ai_p=qt["p"])
                continue
            p["alt"] = dict(strip=list(p["strip"]), res=qt["res"], site=qt["site"])
            p["amb_ai"] = True
            p["consensus"] = cons[rid] = "ambiguous"
            cnt["ambiguous (autoNOE / NOEmatch partners differ)"] += 1
        ai_only = sum(1 for k, q in aip.items() if q["state"] == "assigned" and q.get("candidates") and k not in cons)
        self.last = cons
        amb = cnt["ambiguous (autoNOE / NOEmatch partners differ)"] + cnt["ambiguous (partner differs)"] + cnt["ambiguous (resonance differs)"]
        sa, fx = cnt["set aside (NOEmatch: another resonance assignment)"], cnt["fixed"]
        rnd = os.path.basename(os.path.dirname(work.rstrip("/")))
        r.log("autoNOE vs NOEmatch (%s, %s): %d assigned peaks: %s; NOEmatch only (not used) %d; inconsistent (ambiguous + set aside) %.1f %% of the peaks both assigned" % (
            rnd, self.mode, len(cons), dict(cnt), ai_only, 100.0 * (amb + sa) / max(1, amb + sa + fx)))
        self.counts.append(dict(round=rnd, peaks=len(cons), noematch_only=ai_only, **dict(cnt)))
        json.dump(dict(counts=dict(cnt), noematch_only=ai_only, consensus=cons, set_aside=self.cat3), open(os.path.join(os.path.dirname(work.rstrip("/")), "consensus.json"), "w"))
        shutil.rmtree(work.rstrip("/") + "_noematch", ignore_errors=True)
        return res

    # ---- Screen: a fixed NOE that is flagged stays in Clean (reported)
    def protect_fixed(self, remove, ids, fin):
        src = collections.defaultdict(lambda: [0, 0])                         # category of the last round -> [NOEs, flagged by Screen] (before any protection)
        for rid in ids:
            c = self.last.get(rid, "autoNOE only")
            c = "autoNOE only" if c.startswith("autoNOE only") else c
            src[c][0] += 1
            src[c][1] += int(rid in remove)
        self.by_source = {k: dict(noes=v[0], flagged=v[1], flagged_frac=round(v[1] / max(1, v[0]), 3)) for k, v in sorted(src.items())}
        json.dump(dict(by_source=self.by_source, category={rid: self.last.get(rid, "autoNOE only") for rid in ids}), open(os.path.join(fin, "noematch_sources.json"), "w"), indent=1)
        self.r.log("Screen by NOE source: " + "; ".join("%s %d NOEs, %d flagged (%.0f %%)" % (k, v["noes"], v["flagged"], 100 * v["flagged_frac"]) for k, v in self.by_source.items()))
        fx = {rid for rid in ids if self.last.get(rid) == "fixed"}
        kept = remove & fx
        if not self.r.o.get("noematch_keep_fixed", True):                     # research option: Screen treats the fixed NOEs like the others (#8a: ~1/3 of the flagged fixed ones were wrong in both)
            self.r.log("Screen: %d fixed NOEs (autoNOE = NOEmatch) were flagged; option noematch_keep_fixed off: left out of Clean like the others" % len(kept))
            json.dump(sorted(kept), open(os.path.join(fin, "noematch_fixed_flagged.json"), "w"))
            self.n_kept = 0
            return remove
        self.r.log("Screen: %d fixed NOEs (autoNOE = NOEmatch) were flagged; they are reported and kept in Clean (FINAL/noematch_fixed_flagged.json)" % len(kept))
        json.dump(sorted(kept), open(os.path.join(fin, "noematch_fixed_flagged.json"), "w"))
        self.n_kept = len(kept)
        return remove - fx

    # ---- after Screen: an ambiguous autoNOE / NOEmatch restraint with one partner holding >= 90 % of the r^-6 sum in the ensemble of Screen becomes unambiguous
    def resolve_ambiguous(self, Rs, XA, S, P, fin):
        byid = {x.id: x for x in Rs}
        out = collections.Counter()
        rows = []
        for p in P:
            if not p.get("amb_ai"):
                continue
            rid = "%s:%s" % (p["job"], p["id"])
            x = byid.get(rid)
            if x is None:
                out["not a restraint of its own"] += 1
                continue
            c0, alt = p["candidates"][0], p["alt"]
            ga, gs, gi = S.get((p["strip"][0], p["strip"][1])), S.get((c0["res"], c0["site"])), S.get((alt["res"], alt["site"]))
            ga2 = S.get((alt["strip"][0], alt["strip"][1])) if alt.get("strip") else ga             # union: NOEmatch's strip may differ
            if not (ga and gs and gi and ga2):
                out["groups missing"] += 1
                continue

            def s6(g1, g):
                v = np.zeros(len(XA))
                for i in g1:
                    for j in g:
                        if i != j:
                            v += np.linalg.norm(XA[:, i] - XA[:, j], axis=1) ** -6
                return v

            a, b = s6(ga, gs), s6(ga2, gi)
            share = float(np.mean(a / np.maximum(a + b, 1e-30)))
            dec = "autoNOE" if share >= 0.9 else ("NOEmatch" if share <= 0.1 else "ambiguous")
            if dec == "autoNOE":
                x.a, x.b = list(ga), [k for k in gs if k not in ga]
            elif dec == "NOEmatch":
                x.a, x.b = list(ga2), [k for k in gi if k not in ga2]
            out[dec] += 1
            rows.append(dict(id=rid, strip="%s%s" % tuple(p["strip"]), autonoe="%s%s" % (c0["res"], c0["site"]), noematch_strip="%s%s" % tuple(alt.get("strip") or p["strip"]),
                             noematch="%s%s" % (alt["res"], alt["site"]), share_autonoe=round(share, 3), decision=dec))
        self.r.log("after Screen: ambiguous autoNOE / NOEmatch restraints resolved in the ensemble of Screen (>= 90 %% of the r^-6 sum): %s (FINAL/noematch_ambiguous_resolved.csv)" % dict(out))
        self.resolved = dict(out)
        if rows:
            with open(os.path.join(fin, "noematch_ambiguous_resolved.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    # ---- after the run: the set-aside cases against the hold-out ensembles of Screen (report only)
    def revisit(self, fin):
        from . import noe as NOE
        import glob
        r = self.r
        nf = int(r.o["nfold"])
        Xh = {}
        for f in range(nf):
            fs = sorted(glob.glob(os.path.join(fin, "H%d" % f, "conf_*.npz")))
            if fs:
                Xh[f] = np.array([np.load(x)["x"] for x in fs])
        verdicts = {}
        if not Xh:
            r.log("NOEmatch set-aside check: no hold-out ensembles")
        else:
            S = r.M.sites()
            pres = {int(x["residue"]): x.get("p") for x in r.s["assigned"]["rows"]}
            out = []
            for rid, c in self.cat3.items():
                f = int(hashlib.md5(rid.encode()).hexdigest(), 16) % nf
                X = Xh.get(f)
                if X is None:
                    continue

                def dist(strip, partner):
                    ga, gb = S.get((strip[0], strip[1])), S.get((partner[0], partner[1]))
                    if not ga or not gb or set(ga) == set(gb):
                        return None
                    return float(NOE.effective_distance(X, ga, gb))

                dsw, dai = dist(c["sw_strip"], c["sw_partner"]), dist(c["ai_strip"], c["ai_partner"])
                out.append(dict(id=rid, kind=c["kind"], sw="%d%s-%d%s" % (c["sw_strip"][0], c["sw_strip"][1], c["sw_partner"][0], c["sw_partner"][1]),
                                ai="%d%s-%d%s" % (c["ai_strip"][0], c["ai_strip"][1], c["ai_partner"][0], c["ai_partner"][1]), d_sw=None if dsw is None else round(dsw, 2),
                                d_ai=None if dai is None else round(dai, 2), sw_strip_p=pres.get(c["sw_strip"][0]), fold=f))
            agg = collections.defaultdict(lambda: dict(n=0, sw_expl=0, ai_expl=0))
            for x in out:
                k = ("strip", x["sw"].split("-")[0], x["ai"].split("-")[0]) if x["kind"] == "strip" else ("partner", x["sw"].split("-")[1], x["ai"].split("-")[1])
                a_ = agg[k]
                a_["n"] += 1
                a_["sw_expl"] += int(x["d_sw"] is not None and x["d_sw"] <= 5.5)
                a_["ai_expl"] += int(x["d_ai"] is not None and x["d_ai"] <= 5.5)
            rows = []
            for (kind, sw, ai), a_ in sorted(agg.items(), key=lambda kv: -kv[1]["n"]):
                v = "NOEmatch explains more" if a_["ai_expl"] >= a_["sw_expl"] + max(2, 0.2 * a_["n"]) else ("SpinWeave explains more" if a_["sw_expl"] >= a_["ai_expl"] + max(2, 0.2 * a_["n"]) else "undecided")
                rows.append(dict(kind=kind, spinweave=sw, noematch=ai, peaks=a_["n"], explained_spinweave=a_["sw_expl"], explained_noematch=a_["ai_expl"], verdict=v))
            for name, rr in (("noematch_set_aside_peaks.csv", out), ("noematch_set_aside.csv", rows)):
                if rr:
                    with open(os.path.join(fin, name), "w", newline="") as fh:
                        w = csv.DictWriter(fh, list(rr[0]))
                        w.writeheader()
                        w.writerows(rr)
            verdicts = dict(collections.Counter(x["verdict"] for x in rows))
            r.log("NOEmatch set-aside check (hold-out ensembles of Screen; a peak is explained at <= 5.5 A): %d peaks, %d disputed atoms: %s (FINAL/noematch_set_aside.csv; report only)" % (
                len(out), len(rows), verdicts))
        summ = dict(source=getattr(self, "source", ""), mode=getattr(self, "mode", "consensus"), offsets=getattr(self, "off", {}), agreement=getattr(self, "agree", {}), rounds=self.counts,
                    screen_by_source=getattr(self, "by_source", {}),
                    fixed_flagged_kept=getattr(self, "n_kept", None), ambiguous_resolved=getattr(self, "resolved", {}), set_aside_verdicts=verdicts,
                    note="TEST: a second opinion next to autoNOE; judge the run by its own checks (violations, ensemble RMSD), not by the agreement")
        json.dump(summ, open(os.path.join(fin, "noematch_summary.json"), "w"), indent=1)
        r.st.setdefault("noematch", {}).update(rounds=self.counts[-1] if self.counts else None, set_aside=verdicts)
