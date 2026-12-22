"""python -m pheasant_nmr.structure.cnnshift SHIFTS [--structure FILE] [options]"""
import argparse
import os
import sys

from . import api, bundle, report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pheasant_nmr.structure.cnnshift", description=__doc__)
    ap.add_argument("shifts", nargs="?", help="Sparky / Poky .list, XEASY .prot, NMR-STAR .str, NEF, CSV / TSV")
    ap.add_argument("--format", choices=["sparky", "xeasy", "star", "nef", "csv"], help="default: detected")
    ap.add_argument("--sequence", help="sequence letters, a FASTA or a .seq file (needed for .prot; optional otherwise)")
    ap.add_argument("--first-residue", type=int, default=1, help="residue number of the first position of a plain --sequence")
    ap.add_argument("--structure", help="PDB or mmCIF file of a model (any source)")
    ap.add_argument("--chain", help="chain of the structure (default: the first)")
    ap.add_argument("--use-plddt", action="store_true", help="the B-factor column of the structure is the pLDDT (AF2 / AF3 / Boltz models only)")
    ap.add_argument("--correct-offsets", nargs="?", const="13C", default="", help="subtract the estimated referencing offsets: 13C (default) or e.g. 13C,1H,15N")
    ap.add_argument("--offset", default="auto", help="shift residue number = sequence number - offset (default: found from the residue names)")
    ap.add_argument("--entry", help="entry of a file that holds several")
    ap.add_argument("--bundle", help="path of the model bundle (default: searched, see bundle.find_bundle)")
    ap.add_argument("--out", help="prefix of the output files (.json .tsv .txt); default: the name of the shift file")
    ap.add_argument("--force", action="store_true", help="continue although the residue names do not agree")
    ap.add_argument("--selftest", action="store_true", help="check the bundle against its stored reference output and exit")
    a = ap.parse_args(argv)
    if a.selftest:
        b = bundle.load_bundle(a.bundle)
        d1, d2 = bundle.selftest(b)
        print("bundle %s | selftest: largest difference ss %.2e, phi/psi %.2e -> %s" % (b.path, d1, d2, "PASS" if max(d1, d2) < 1e-3 else "FAIL"))
        return 0 if max(d1, d2) < 1e-3 else 1
    if not a.shifts:
        ap.error("the shift file is required")
    try:
        res = api.run(a.shifts, fmt=a.format, sequence=a.sequence, structure=a.structure, chain=a.chain, use_plddt=a.use_plddt, correct_offsets=a.correct_offsets,
                      offset=a.offset if a.offset == "auto" else int(a.offset), entry=a.entry, bundle_path=a.bundle, force=a.force, first_residue=a.first_residue,
                      shifts_name=os.path.basename(a.shifts))
    except (ValueError, bundle.BundleNotFound) as e:
        sys.exit("error: %s" % e)
    prefix = a.out or os.path.splitext(os.path.basename(a.shifts))[0] + ".cnnshift"
    print(report.to_text(res))
    print("wrote " + ", ".join(report.write_files(prefix, res)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
