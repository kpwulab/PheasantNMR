"""OpenMM layer of the 3D structure calculation (only imported in the worker process that has OpenMM): the template prepared on the sequence, restraints, a short restrained annealing.

Force field ff19SB + GBn2 implicit solvent (OpenMM amber19 files). NOE restraints: flat-bottom with a Huber tail on the effective distance d = (sum over the proton pairs of r^-6)^(-1/6) of the two
proton groups (the sum, as in Xplor-NIH 'SUM' / CYANA 'expand'; the bound is used as it is, the multiplicity is in the calibration of the intensities)."""
from __future__ import annotations

import os
import tempfile
import time
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from .noe import Restraint

import numpy as np

try:
    import openmm as mm
    from openmm import app, unit
except Exception as e:                                            # pragma: no cover
    mm = app = unit = None
    IMPORT_ERROR = e
else:
    IMPORT_ERROR = None


def require():
    if mm is None:
        raise RuntimeError("OpenMM is not available in this Python (%s): set PHEASANT_OPENMM_PYTHON to a Python with openmm and pdbfixer" % IMPORT_ERROR)


_USABLE: dict = {}


def _usable(name: str) -> bool:
    """a GPU platform that makes a context here (a Mac lists OpenCL but may have no OpenCL device: "No compatible OpenCL platform is available")"""
    if name not in _USABLE:
        try:
            s = mm.System()
            s.addParticle(1.0)
            c = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName(name))
            del c
            _USABLE[name] = True
        except Exception:
            _USABLE[name] = False
    return _USABLE[name]


def platform(name: Optional[str] = None, threads: Optional[int] = None):
    """(Platform, properties, name): CUDA, then OpenCL, then CPU; ``name`` forces one (cpu / cuda / opencl; ``gpu``: CUDA, else OpenCL); ``threads`` limits the CPU platform to that many threads.
    A GPU platform that is listed but cannot make a context is left out."""
    require()
    have = [n for n in (mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())) if n not in ("CUDA", "OpenCL") or _usable(n)]
    if name and name.lower() == "gpu":                                      # any GPU platform: CUDA, else OpenCL
        pick = next((h for h in ("CUDA", "OpenCL") if h in have), None)
        if pick is None:
            raise RuntimeError("OpenMM finds no GPU here (platforms: %s): choose the CPU" % ", ".join(have))
    elif name and name.lower() not in ("auto", ""):
        pick = next((h for h in have if h.lower() == name.lower()), None)
        if pick is None:
            raise RuntimeError("platform %s is not available (have %s)" % (name, have))
    else:
        pick = next(p for p in ("CUDA", "OpenCL", "CPU") if p in have)
    props = {"Precision": "mixed"} if pick in ("CUDA", "OpenCL") else ({"Threads": str(int(threads))} if threads else {})
    return mm.Platform.getPlatformByName(pick), props, pick


def _loss(x: str, delta: Optional[float]) -> str:
    if not delta:
        return "knoe/2*(%s)^2" % x
    return "knoe/2*(min(%s,%s)^2+2*%s*((%s)-min(%s,%s)))" % (x, delta, delta, x, x, delta)


class Model:
    """The template as an OpenMM system (hydrogens built), the proton groups of every site, and the restrained annealing."""

    def __init__(self, text: str, chain: Optional[str], seq: str, first: int, device: Optional[str] = None, threads: Optional[int] = None, disulfides=None):
        """``disulfides``: None = the S-S bonds of the template (SG-SG < 2.5 A, as read); a list of [residue, residue] (sequence numbers, may be empty) = exactly these
        (with the authors' restraints the covalent structure must be the authors', not the predicted template's)"""
        require()
        from pdbfixer import PDBFixer
        from ...autoassign import template as T, predictors
        # (author on a Mac, CPU chosen: "No compatible OpenCL platform is available"): PDBFixer (missing atoms and hydrogens) and Modeller.addHydrogens
        # make their own OpenMM contexts without a platform, and OpenMM then takes the fastest one it lists (a Mac: OpenCL, which may have no device). Every
        # context made without a platform in this process uses the platform of this model (the one chosen, CPU when the CPU was chosen).
        plat_obj, _, self.platform_name = platform(device, threads)
        os.environ["OPENMM_DEFAULT_PLATFORM"] = self.platform_name          # any other context made without a platform
        models, order = T.parse(text, chain)
        pseq = "".join(a for _, a in order)
        d, _ = predictors.place(seq, pseq)
        cif = "_atom_site." in text
        with tempfile.NamedTemporaryFile("w", suffix=".cif" if cif else ".pdb", delete=False) as fh:
            fh.write(text if not chain or cif else "".join(l for l in text.splitlines(True) if not l.startswith(("ATOM", "HETATM")) or l[21] == chain))
            tmp = fh.name
        try:
            try:
                fx = PDBFixer(filename=tmp, platform=plat_obj)              # PDBFixer's own contexts (missing atoms, hydrogens) on the chosen platform
            except TypeError:                                            # an older PDBFixer without the argument: OPENMM_DEFAULT_PLATFORM above
                fx = PDBFixer(filename=tmp)
        finally:
            os.remove(tmp)
        chains = list(fx.topology.chains())
        if len(chains) > 1 and not chain:                            # the first chain only (as the autoNOE template)
            keep = {a.index for a in chains[0].atoms()}
            md = app.Modeller(fx.topology, fx.positions)
            md.delete([a for a in md.topology.atoms() if a.index not in keep])
            fx.topology, fx.positions = md.topology, md.positions
        fx.findMissingResidues()
        fx.missingResidues = {}
        fx.findNonstandardResidues()
        fx.replaceNonstandardResidues()
        fx.removeHeterogens(False)
        md = app.Modeller(fx.topology, fx.positions)
        md.delete([a for a in md.topology.atoms() if a.element is not None and a.element.symbol in ("H", "D")])
        fx.topology, fx.positions = md.topology, md.positions
        fx.findMissingAtoms()
        fx.addMissingAtoms()
        fx.addMissingHydrogens(7.0)
        self.top, self.pos = fx.topology, fx.positions
        if disulfides is not None:                                   # PDBFixer bonds every SG pair < 2.5 A: replace them, then the cysteine hydrogens again (HG only without S-S)
            md = app.Modeller(self.top, self.pos)
            num = {r.index: first + i + d for i, r in enumerate(md.topology.residues())}
            sg = {num[a.residue.index]: a for a in md.topology.atoms() if a.name == "SG"}
            want = set()
            for r1, r2 in disulfides:
                if int(r1) not in sg or int(r2) not in sg:
                    raise ValueError("disulfide %s-%s: no cysteine SG at both residues" % (r1, r2))
                want.add(frozenset((int(r1), int(r2))))
            have = {frozenset((num[b[0].residue.index], num[b[1].residue.index])) for b in md.topology.bonds() if b[0].name == "SG" and b[1].name == "SG"}
            if have != want:
                md.delete([b for b in md.topology.bonds() if b[0].name == "SG" and b[1].name == "SG"])
                md.delete([a for a in md.topology.atoms() if a.residue.name in ("CYS", "CYX", "CYM") and a.element is not None and a.element.symbol == "H"])
                sg = {num[a.residue.index]: a for a in md.topology.atoms() if a.name == "SG"}
                for p_ in want:
                    r1, r2 = sorted(p_)
                    md.topology.addBond(sg[r1], sg[r2])
                bonded = {r for p_ in want for r in p_}
                var = [("CYX" if num[r.index] in bonded else "CYS") if r.name in ("CYS", "CYX", "CYM") else None for r in md.topology.residues()]
                md.addHydrogens(app.ForceField("amber19/protein.ff19SB.xml"), pH=7.0, variants=var, platform=plat_obj)
                self.top, self.pos = md.topology, md.positions
        self.atoms = list(self.top.atoms())
        letters = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
                   "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "HID": "H", "HIE": "H", "HIP": "H", "CYX": "C", "CYM": "C", "ASH": "D", "GLH": "E", "LYN": "K"}
        res = list(self.top.residues())
        mine = "".join(letters.get(r.name, "X") for r in res)
        if mine != pseq:
            raise ValueError("the template could not be prepared residue by residue (%d residues prepared, %d read); check non-standard residues and chain breaks" % (len(mine), len(pseq)))
        self.pdb_to_seq = {num: first + i + d for i, (num, _) in enumerate(order)}
        self.number = {r.index: first + i + d for i, r in enumerate(res)}          # residue number on the sequence of the assignment: the same placement as autoNOE
        for r in res:
            r.id = str(self.number[r.index])
        self.resname = {self.number[r.index]: r.name for r in res}
        self.heavy = np.array([a.element.symbol != "H" for a in self.atoms])
        self.device = device
        self.threads = threads
        self.R: List["Restraint"] = []
        self.tors: List[tuple] = []
        self.names = {(self.number[a.residue.index], a.name): a.index for a in self.atoms}
        self._sites = None

    # --- proton groups: (residue number, site) -> atom indices; ``H`` the amide, ``HB`` the protons on CB ...
    def sites(self) -> Dict[Tuple[int, str], List[int]]:
        if self._sites is None:
            bond: Dict[int, list] = {}
            for b in self.top.bonds():
                bond.setdefault(b.atom1.index, []).append(b.atom2.index)
                bond.setdefault(b.atom2.index, []).append(b.atom1.index)
            out: Dict[Tuple[int, str], list] = {}
            for a in self.atoms:
                if a.element.symbol != "H":
                    continue
                hv = [i for i in bond.get(a.index, []) if self.atoms[i].element.symbol != "H"]
                if not hv:
                    continue
                nm = self.atoms[hv[0]].name
                out.setdefault((self.number[a.residue.index], "H" if nm == "N" else "H" + nm[1:]), []).append(a.index)
            self._sites = out
        return self._sites

    def adjacency(self) -> Dict[int, List[int]]:
        if getattr(self, "_adj", None) is None:
            adj: Dict[int, List[int]] = {}
            for b in self.top.bonds():
                adj.setdefault(b.atom1.index, []).append(b.atom2.index)
                adj.setdefault(b.atom2.index, []).append(b.atom1.index)
            self._adj = adj
        return self._adj

    def extended(self, rng, jitter: float = 25.0) -> np.ndarray:
        """A stretched chain with generic rotamers (see ``build``): no phi / psi, chi or contact of the template."""
        from . import build
        return build.extended_chain(self.adjacency(), self.names, self.resname, self.start_xyz(), rng, jitter=jitter)

    def start_xyz(self) -> np.ndarray:
        return np.array(self.pos.value_in_unit(unit.angstrom))

    def write(self, X: np.ndarray, fh):
        """one MODEL per conformer (Angstrom; residue numbers of the sequence of the assignment)."""
        for k, x in enumerate(X if X.ndim == 3 else [X]):
            fh.write("MODEL %8d\n" % (k + 1))
            app.PDBFile.writeModel(self.top, x / 10 * unit.nanometer, fh, keepIds=True)
            fh.write("ENDMDL\n")

    # --- restrained annealing from the start (a model of the template or an earlier conformer)
    def _sim(self):
        ff = app.ForceField("amber19/protein.ff19SB.xml", "implicit/gbn2.xml")
        system = ff.createSystem(self.top, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
        integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds)
        plat, props, _ = platform(self.device, self.threads)
        sim = app.Simulation(self.top, system, integ, plat, props)
        sim.context.setPositions(self.pos)
        return sim

    def add_noe(self, sim, restraints, k: float, delta: float = 0.5):
        added = self.noe_forces(restraints, k, delta)
        for f in added:
            sim.system.addForce(f)
        if added:
            sim.context.reinitialize(preserveState=True)
            sim.context.setParameter("knoe", k)

    def noe_forces(self, restraints, k: float, delta: float = 0.5) -> list:
        """the NOE restraint forces (to add to a System before its Context is made: one compile instead of two)"""
        dl = delta / 10 if delta else None
        single = [r for r in restraints if len(r.a) == 1 and len(r.b) == 1]
        groups = [r for r in restraints if not (len(r.a) == 1 and len(r.b) == 1)]
        added = []
        if single:
            f = mm.CustomBondForce(_loss("x", dl) + ";x=step(r-u)*(r-u)+step(l-r)*(l-r)")
            f.addPerBondParameter("u"); f.addPerBondParameter("l"); f.addGlobalParameter("knoe", k)
            for r in single:
                f.addBond(int(r.a[0]), int(r.b[0]), [r.upper / 10, r.lower / 10])
            added.append(f)
        buckets: dict = {}
        for r in groups:
            pairs = [(i, j) for i, a_ in enumerate(r.a) for j, b_ in enumerate(r.b) if a_ != b_]
            if pairs:
                buckets.setdefault((len(r.a), len(r.b), tuple(pairs)), []).append(r)
        for (na, nb, pairs), rs in buckets.items():
            s = "+".join("1/distance(p%d,p%d)^6" % (i + 1, na + j + 1) for i, j in pairs)
            f = mm.CustomCompoundBondForce(na + nb, _loss("x", dl) + ";x=step(d-u)*(d-u)+step(l-d)*(l-d);d=(" + s + ")^(-1/6)")
            f.addPerBondParameter("u"); f.addPerBondParameter("l"); f.addGlobalParameter("knoe", k)
            for r in rs:
                f.addBond([int(i) for i in r.a] + [int(i) for i in r.b], [r.upper / 10, r.lower / 10])
            added.append(f)
        return added

    def add_torsions(self, sim, k: float, scale: float = 0.1):
        f = self.torsion_force(k, scale)
        if f is None:
            return
        sim.system.addForce(f)
        sim.context.reinitialize(preserveState=True)
        sim.context.setParameter("knoe", k)

    def torsion_force(self, k: float, scale: float = 0.1):
        """the phi / psi window force, or None"""
        import math
        if not self.tors:
            return None
        d = lambda i: "abs(atan2(sin(theta-c%d),cos(theta-c%d)))-h%d" % (i, i, i)
        f = mm.CustomTorsionForce("scale*knoe/2*x^2; x=max(min(min(a1,a2),min(a3,a4)),0);" + ";".join("a%d=%s" % (i, d(i)) for i in (1, 2, 3, 4)))
        for i in (1, 2, 3, 4):
            f.addPerTorsionParameter("c%d" % i); f.addPerTorsionParameter("h%d" % i)
        f.addGlobalParameter("knoe", k); f.addGlobalParameter("scale", scale)
        for _, q, wins in self.tors:
            w = (list(wins) + [wins[0]] * 4)[:4]
            par = []
            for lo, hi in w:
                width = (hi - lo) % 360.0
                par += [math.radians(((lo + width / 2.0) + 180.0) % 360.0 - 180.0), math.radians(width / 2.0)]
            f.addTorsion(*[int(i) for i in q], par)
        return f

    def anneal(self, x0: np.ndarray, use: np.ndarray, seed: int, scale: float = 0.5, k_hot: float = 100.0, k_cold: float = 5000.0, T_hot: float = 300.0, delta: float = 0.5, min_pre: int = 1000, min_final: int = 3000):
        """Restrained annealing from ``x0`` (Angstrom): the force constant of the restraints is raised from ``k_hot`` to ``k_cold`` while the temperature goes from ``T_hot`` to 10 K; ``scale`` 1 is 1400 ps (0.5: 700 ps, the GPU protocol), ``min_pre`` / ``min_final`` the iterations of the minimisations before and after; returns (x, E kJ/mol)."""
        # one compiled context per restraint set (a stage): building the restraint forces (one CustomCompoundBondForce per group pattern) took 2/3 of a
        # conformer on one GPU and far more with several runs sharing the CPUs (the GPU idle while the kernels compile); the conformers of a stage now share it
        key = (len(self.R), np.asarray(use, bool).tobytes(), len(self.tors), delta)
        cache = getattr(self, "_anneal_cache", None)
        if cache is not None and cache[0] == key and cache[2] is self.R and cache[3] is self.tors:
            s = cache[1]
            s.context.setPositions(x0 / 10)
            s.context.setVelocities(np.zeros((len(x0), 3)))
        else:
            self._anneal_cache = None
            s = self._sim()
            s.context.setPositions(x0 / 10)
            s.integrator.setRandomNumberSeed(int(seed))
            self.add_noe(s, [self.R[i] for i in np.where(use)[0]], k_hot, delta)
            self.add_torsions(s, k_hot)
            self._anneal_cache = (key, s, self.R, self.tors)                   # the lists themselves: the same objects, not a reused id
        s.context.setParameter("knoe", k_hot)
        s.minimizeEnergy(maxIterations=min_pre)
        s.integrator.setTemperature(T_hot * unit.kelvin)
        s.step(max(int(100000 * scale), 1))
        for t in range(60):
            f = (t + 1) / 60
            s.integrator.setTemperature((T_hot * (1 - f) + 10 * f) * unit.kelvin)
            s.context.setParameter("knoe", k_hot + (k_cold - k_hot) * f)
            s.step(max(int(10000 * scale), 1))
        s.minimizeEnergy(maxIterations=min_final)
        e = s.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        return s.context.getState(getPositions=True).getPositions(asNumpy=True)._value * 10, float(e)

    # --- direct refinement in explicit water (no annealing): the restraints keep their final strength, the temperature is constant
    def refine_water(self, x0: np.ndarray, use: np.ndarray, seed: int, ps: float = 20.0, k: float = 5000.0, water: str = "opc", padding: float = 1.0, salt: float = 0.1, delta: float = 0.5):
        """A conformer (Angstrom, the atoms of the model) in a box of water (padding ``padding`` nm, neutralised, ``salt`` M NaCl; ff19SB with OPC or TIP3P, PME, 2 fs): restrained minimisation, ``ps`` picoseconds at
        300 K and 1 bar with the restraints at their final strength (``k``; no heating, no cooling, no change of the force constant: it is not an annealing), restrained minimisation. Returns (x of the protein atoms
        in Angstrom, potential energy of the whole system in kJ/mol)."""
        require()
        files = {"opc": ("amber19/opc.xml", "tip4pew"), "tip3p": ("amber19/tip3p.xml", "tip3p")}
        if water not in files:
            raise ValueError("water model: opc | tip3p")
        ff = app.ForceField("amber19/protein.ff19SB.xml", files[water][0])
        md = app.Modeller(self.top, (x0 / 10) * unit.nanometer)
        md.addSolvent(ff, model=files[water][1], padding=padding * unit.nanometer, ionicStrength=salt * unit.molar, neutralize=True)
        system = ff.createSystem(md.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer, constraints=app.HBonds, rigidWater=True)
        system.addForce(mm.MonteCarloBarostat(1 * unit.bar, 300 * unit.kelvin))
        integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds)
        integ.setRandomNumberSeed(int(seed))
        plat, props, _ = platform(self.device, self.threads)
        for f in self.noe_forces([self.R[i] for i in np.where(use)[0]], k, delta):     # the restraints in the System before the Context is made (one compile)
            system.addForce(f)
        tf = self.torsion_force(k)
        if tf is not None:
            system.addForce(tf)
        sim = app.Simulation(md.topology, system, integ, plat, props)
        sim.context.setPositions(md.positions)
        try:
            sim.context.setParameter("knoe", k)
        except Exception:                                                          # no restraint at all in this system
            pass
        sim.minimizeEnergy(maxIterations=1000)
        sim.context.setVelocitiesToTemperature(300 * unit.kelvin, int(seed))
        sim.step(max(int(round(ps / 0.002)), 0))
        sim.minimizeEnergy(maxIterations=1000)
        st = sim.context.getState(getPositions=True, getEnergy=True)
        return st.getPositions(asNumpy=True)._value[: len(self.atoms)] * 10, float(st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))

    def rama_ok(self, x: np.ndarray) -> float:
        def dih(p):
            b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]; b1 = b1 / np.linalg.norm(b1)
            v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
            return np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w))
        n, ok, tot = self.names, 0, 0
        for r in sorted({k[0] for k in n}):
            try:
                idx = [n[(r - 1, "C")], n[(r, "N")], n[(r, "CA")], n[(r, "C")], n[(r + 1, "N")]]
            except KeyError:
                continue
            if self.resname.get(r) == "GLY":
                continue
            phi, psi = dih(x[idx[:4]]), dih(x[idx[1:]]); tot += 1
            ok += (phi < -30 and (psi > 90 or psi < -150)) or (-160 < phi < -20 and -120 < psi < 50) or (30 < phi < 90 and -20 < psi < 90)
        return ok / max(tot, 1)
