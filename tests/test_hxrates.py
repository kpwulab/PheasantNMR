"""intrinsic exchange rates (hxrates.py) against the stored example of the Englander laboratory spreadsheet HXrates2018_HD (H in D2O, poly, pD 7.0
read as pH 6.6 + 0.4, 279 K, sequence AAAWADEAA; its column 'PREDICTED kc' in 1/min). The spreadsheet itself is not shipped."""
import math

from pheasant_nmr import hxrates as X

SHEET = [None, 1299.3981092388808, 31.170390839354024, 12.126689234927463, 24.19592549791409, 39.58050930470155, 16.39487832988578,
         22.52326816472056, 0.49402867413146917]


def test_spreadsheet_example():
    k = X.kint("AAAWADEAA", 6.6, 279.0)
    assert k[0] is None
    for a, b in zip(k[1:], SHEET[1:]):
        assert abs(a * 60 / b - 1) < 1e-6


def test_no_rate_first_and_pro():
    k = X.kint("MKPAG", 7.0, 298.0)
    assert k[0] is None and k[2] is None and all(v and v > 0 for v in (k[1], k[3], k[4]))


def test_trends():
    # base catalysed above pD ~3: ten times faster per pD unit; faster when warmer
    a, b = X.kint("AAAAA", 6.0, 298.0)[2], X.kint("AAAAA", 7.0, 298.0)[2]
    assert 8 < b / a < 11
    assert X.kint("AAAAA", 7.0, 308.0)[2] > X.kint("AAAAA", 7.0, 298.0)[2]


def test_protection():
    r = X.protection(0.01, 100.0, 300.0)
    assert abs(r["pf"] - 1e4) < 1e-6 and abs(r["dG"] - 1.987 * 300 * math.log(1e4) / 1000) < 1e-9
    assert X.protection(None, 1.0, 300.0)["pf"] is None
