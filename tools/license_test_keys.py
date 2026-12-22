#!/usr/bin/env python3
"""Test keys and test license codes for PheasantNMR development (never for real users).

    python tools/license_test_keys.py new DIR                      # a test key pair: DIR/test_priv.pem, DIR/test_keys.json ({"test-<date>": public PEM})
    python tools/license_test_keys.py issue DIR [--type academic_group] [--institution "Example Institute"] [--group "NMR Lab"] [--days 365] [--start -10]

Use a test code with:  PHEASANT_LICENSE_TEST_KEYS=DIR/test_keys.json pheasant license activate CODE
A release build has no test keys, so these codes never verify there. Keep DIR out of git (it holds a private key, even if only a test one).
"""
import argparse
import datetime as dt
import json
import os
import sys
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pheasant_nmr import licensing as L  # noqa: E402


def new(d):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    os.makedirs(d, exist_ok=True)
    kid = "test-" + dt.date.today().strftime("%Y%m%d")
    p = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    f = os.path.join(d, "test_priv.pem")
    fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(p.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode())
    with open(os.path.join(d, "test_keys.json"), "w") as fh:
        json.dump({kid: p.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()}, fh, indent=1)
    with open(os.path.join(d, "key_id.txt"), "w") as fh:
        fh.write(kid + "\n")
    print("test key %s in %s" % (kid, d))


def issue(d, a):
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    kid = open(os.path.join(d, "key_id.txt")).read().strip()
    priv = serialization.load_pem_private_key(open(os.path.join(d, "test_priv.pem"), "rb").read(), None)
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0) + dt.timedelta(days=a.start)
    z = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")                        # noqa: E731
    pl = dict(schema_version=1, product=L.PRODUCT, license_id="L-" + str(uuid.uuid4()), subject_id=str(uuid.uuid4()), license_type=a.type,
              institution=a.institution, group_name=a.group if a.type == "academic_group" else "", issued_at=z(now), not_before=z(now),
              expires_at=z(now + dt.timedelta(days=a.days)), terms_version="DRAFT")
    head = "%s.%s.%s" % (L.KEY_PREFIX, kid, L.b64e(json.dumps(pl).encode()))
    print(head + "." + L.b64e(priv.sign(head.encode("ascii"), padding.PKCS1v15(), hashes.SHA256())))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["new", "issue"])
    ap.add_argument("dir")
    ap.add_argument("--type", default="academic_group", choices=list(L.LICENSE_TYPES))
    ap.add_argument("--institution", default="Example Institute")
    ap.add_argument("--group", default="Example NMR Lab")
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--start", type=int, default=0, help="days from today to the issue date (negative: in the past, e.g. to make an expired code)")
    a = ap.parse_args(argv)
    new(a.dir) if a.action == "new" else issue(a.dir, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
