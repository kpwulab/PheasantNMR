"""Voluntary registration code: offline check of a signed registration code and the local files that hold it.

No function is limited by the registration state: with no code, a pending request, an invalid or an expired code, every page, CLI command, calculation and export works the same.
A valid code is accepted for 365 days; after that only a reminder is shown.

The code: ``PHEASANT1.<key_id>.<payload_b64url>.<signature_b64url>``. The signature is RSA-SHA256, PKCS#1 v1.5, over the exact ASCII bytes of the first three parts joined by '.',
made by the registration service (tools/license_server/Code.gs) with a private key that stays there; this file holds public keys only (``PUBLIC_KEYS``, by key_id). The payload is
JSON (``PAYLOAD_FIELDS``: license id, type, institution, group name, dates, terms version) and holds no personal name, email or address (a code can be decoded by anyone). Verification is offline and never contacts anything.

Local files (the config folder, ``userdirs.config_dir``): ``license.key`` (the code) and ``registration.json`` (welcome shown, the last automatic reminder, a pending request).
Nothing about spectra, sequences, structures, paths or usage is stored or sent.
"""
from __future__ import annotations

import base64
import datetime as _dt
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from typing import Optional

from . import __version__, userdirs

PRODUCT = "PheasantNMR"
KEY_PREFIX = "PHEASANT1"
SCHEMA_VERSIONS = (1,)                          # payload schema versions this build reads
LICENSE_TYPES = ("academic_personal", "academic_group", "commercial")
PAYLOAD_FIELDS = ("schema_version", "product", "license_id", "subject_id", "license_type", "institution", "group_name", "issued_at", "not_before",
                  "expires_at", "terms_version")

# ---------------------------------------------------------------- author settings (placeholders until set; release_check() lists them)
# key_id -> PEM of the production public key(s); old keys stay here until every code they signed has expired.
# The private key never enters this repository: it is only in the Script Properties of the registration service (SIGNING_PRIVATE_KEY).
PUBLIC_KEYS: dict = {
    "pheasant-2026a": """-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAtVqoQ63Jy3mcfTJ2q7Wh
VfVLZLldl6Dk2dT34Am0yoF3Bb1RnPLwDC98vZoG6WkOV1h1u93sntURmuNrm63b
3L6/iekzZPBgiHYvdDUl0XtFCb4AURrzbH+hu5zppK+vDwGVw2dw6FMaM03pz07O
1+MrIbigCTx5k1wXES+14kmV2nMAPF+6sYvxl4sQwHFGRXshCb3rikGduN/tQcmj
aiUX0k1xdpayroUYi+LBune2W4qWQNfiCRvtP2amRdVWyTFsT4dreQ3UNUaYEJhp
+MRgisL5qlwMaHByRCTftCx2SPEdO1dJJCr/GDvdRsP4Yy97+cvruoxlCJZv9rtD
HwIDAQAB
-----END PUBLIC KEY-----""",                    # RSA 2048
}
CONTACT = dict(
    name="Kuen-Phon Wu, Academia Sinica",       # the licensing / commercial contact
    licensing_email="kpwulab@gmail.com",
    commercial_url="https://ticket.apps.sinica.edu.tw/forms/out_demand",   # commercial licensing: the Department of Intellectual Property and Technology Transfer (IPTT), Academia Sinica
)
TERMS_VERSION = "none"                          # no separate terms document: the LICENSE file is the terms
PRIVACY_VERSION = "none"                        # no separate privacy notice
COPYRIGHT_HOLDER = "Kuen-Phon Wu, Academia Sinica"

# reminders: all timing in one place (the page asks /api/license/reminder; nothing else decides when to remind)
REMIND = dict(
    renew_days=30,                              # remind about renewal this many days before expiry
    pending_quiet_hours=48,                     # after a request was sent: no registration reminders for this long
)


class LicenseError(Exception):
    """a code that cannot be used; ``state``: malformed, bad_signature, wrong_product, unsupported_key, unsupported_schema, needs_confirm"""

    def __init__(self, state: str, msg: str):
        super().__init__(msg)
        self.state = state


@dataclass
class LicenseInfo:
    key_id: str
    license_id: str
    subject_id: str
    license_type: str
    institution: str
    group_name: str
    issued_at: _dt.datetime
    not_before: _dt.datetime
    expires_at: _dt.datetime
    terms_version: str
    test_key: bool = False
    raw: dict = field(default_factory=dict, repr=False)

    def state(self, now: Optional[_dt.datetime] = None) -> str:
        """valid | expiring | expired | not_yet_valid (UTC)"""
        now = now or _utcnow()
        if now < self.not_before:
            return "not_yet_valid"
        if now > self.expires_at:
            return "expired"
        return "expiring" if (self.expires_at - now) <= _dt.timedelta(days=REMIND["renew_days"]) else "valid"

    def days_left(self, now: Optional[_dt.datetime] = None) -> int:
        return int((self.expires_at - (now or _utcnow())).total_seconds() // 86400)

    def kind(self) -> str:
        return {"academic_personal": "Academic, personal", "academic_group": "Academic, research group", "commercial": "Commercial"}.get(self.license_type, self.license_type)

    def as_dict(self, now: Optional[_dt.datetime] = None) -> dict:
        return dict(key_id=self.key_id, license_id=self.license_id, subject_id=self.subject_id, license_type=self.license_type, kind=self.kind(),
                    institution=self.institution, group_name=self.group_name, issued_at=_iso(self.issued_at), not_before=_iso(self.not_before),
                    expires_at=_iso(self.expires_at), terms_version=self.terms_version, test_key=self.test_key, days_left=self.days_left(now))


# ---------------------------------------------------------------- time
def _utcnow() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _iso(t: _dt.datetime) -> str:
    return t.astimezone(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_time(s) -> _dt.datetime:
    if not isinstance(s, str) or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z", s):
        raise ValueError("not a UTC time")
    return _dt.datetime.fromisoformat(s[:-1].split(".")[0]).replace(tzinfo=_dt.timezone.utc)


# ---------------------------------------------------------------- the code
def _b64d(s: str) -> bytes:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+={0,2}", s or ""):
        raise ValueError("not base64url")
    t = s.rstrip("=")
    return base64.urlsafe_b64decode(t + "=" * (-len(t) % 4))


def b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode("ascii").rstrip("=")


def extract_code(text: str) -> str:
    """the code out of pasted text or a .pheasant-license file: from 'PHEASANT1.' on, over line breaks (an email may wrap it), until a blank line or a line
    with other characters"""
    text = text or ""
    i = text.find(KEY_PREFIX + ".")
    if i < 0:
        return "".join(text.split())
    out = []
    for ln in text[i:].splitlines():
        s = ln.strip()
        if not s or not re.fullmatch(r"[A-Za-z0-9_\-.=]+", s):
            break
        out.append(s)
    return "".join(out)


def _public_keys(keys: Optional[dict]) -> dict:
    """the keys a code may be signed with: the built-in production keys; test keys only when the caller passes them (tests) or the environment variable
    PHEASANT_LICENSE_TEST_KEYS names a JSON file {key_id: PEM} with key_ids starting 'test-' (development only)"""
    if keys is not None:
        return dict(keys)
    out = dict(PUBLIC_KEYS)
    f = userdirs.env("LICENSE_TEST_KEYS")
    if f and os.path.isfile(f):
        try:
            with open(f) as fh:
                extra = json.load(fh)
            out.update({k: v for k, v in extra.items() if str(k).startswith("test-")})
        except (OSError, ValueError, AttributeError):
            pass
    return out


def verify(code: str, keys: Optional[dict] = None) -> LicenseInfo:
    """check the signature and the format of a code (the time window is reported by ``LicenseInfo.state``, not raised); LicenseError otherwise"""
    k = extract_code(code)
    parts = k.split(".")
    if len(parts) != 4 or parts[0] != KEY_PREFIX or not all(parts[1:]):
        raise LicenseError("malformed", "this is not a %s license code (it starts with %s. and has four parts separated by dots)" % (PRODUCT, KEY_PREFIX))
    key_id, p64, s64 = parts[1], parts[2], parts[3]
    try:
        payload_bytes, sig = _b64d(p64), _b64d(s64)
    except (ValueError, TypeError):
        raise LicenseError("malformed", "the code is damaged: copy it again from the email (all of it)")
    pk = _public_keys(keys)
    if key_id not in pk:
        if key_id.startswith("test-"):
            raise LicenseError("unsupported_key", "this code was signed with a test key and is not valid in this version")
        raise LicenseError("unsupported_key", "this code was signed with a key this version does not know (%s): a newer version of %s may be needed" % (key_id, PRODUCT))
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding
    pub = serialization.load_pem_public_key(pk[key_id].encode("ascii"))
    try:
        pub.verify(sig, ("%s.%s.%s" % (KEY_PREFIX, key_id, p64)).encode("ascii"), padding.PKCS1v15(), hashes.SHA256())
    except InvalidSignature:
        raise LicenseError("bad_signature", "the signature does not match: the code was changed or copied incompletely")
    try:
        payload = json.loads(payload_bytes.decode("utf-8"))
    except ValueError:
        raise LicenseError("malformed", "the code is damaged: copy it again from the email")
    if not isinstance(payload, dict):
        raise LicenseError("malformed", "the code is damaged: copy it again from the email")
    if payload.get("schema_version") not in SCHEMA_VERSIONS:
        raise LicenseError("unsupported_schema", "this code has a newer format (%s): a newer version of %s may be needed" % (payload.get("schema_version"), PRODUCT))
    if payload.get("product") != PRODUCT:
        raise LicenseError("wrong_product", "this code is not for %s" % PRODUCT)
    if payload.get("license_type") not in LICENSE_TYPES:
        raise LicenseError("unsupported_schema", "unknown license type %r: a newer version of %s may be needed" % (payload.get("license_type"), PRODUCT))
    try:
        t = {n: _parse_time(payload.get(n)) for n in ("issued_at", "not_before", "expires_at")}
    except ValueError:
        raise LicenseError("malformed", "the code has no readable dates")
    return LicenseInfo(key_id=key_id, license_id=str(payload.get("license_id") or ""), subject_id=str(payload.get("subject_id") or ""),
                       license_type=payload["license_type"], institution=str(payload.get("institution") or ""), group_name=str(payload.get("group_name") or ""),
                       issued_at=t["issued_at"], not_before=t["not_before"], expires_at=t["expires_at"], terms_version=str(payload.get("terms_version") or ""),
                       test_key=key_id.startswith("test-"), raw=payload)


# ---------------------------------------------------------------- local files
def _dir() -> str:
    return userdirs.config_dir()


def key_file() -> str:
    return os.path.join(_dir(), "license.key")


def state_file() -> str:
    return os.path.join(_dir(), "registration.json")


def _write_atomic(path: str, text: str, mode: int = 0o600) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        try:
            os.chmod(tmp, mode)
        except OSError:
            pass
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def load_state() -> dict:
    try:
        with open(state_file(), encoding="utf-8") as fh:
            s = json.load(fh)
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(s: dict) -> None:
    _write_atomic(state_file(), json.dumps(s, indent=1))


def stored_code() -> Optional[str]:
    try:
        with open(key_file(), encoding="utf-8") as fh:
            return fh.read().strip() or None
    except OSError:
        return None


def current(keys: Optional[dict] = None) -> tuple:
    """-> (LicenseInfo or None, error state or None) of the stored code"""
    c = stored_code()
    if not c:
        return None, None
    try:
        return verify(c, keys), None
    except LicenseError as e:
        return None, e.state


def activate(text: str, confirm: bool = False, keys: Optional[dict] = None) -> LicenseInfo:
    """keep a code. A code that does not verify is never stored (the old one stays). An expired code that verifies may be stored (shown as expired, with
    renewal). Replacing a code by one that expires earlier needs ``confirm`` (LicenseError 'needs_confirm' otherwise)."""
    code = extract_code(text)
    info = verify(code, keys)
    old, _ = current(keys)
    if old is not None and old.license_id != info.license_id and info.expires_at < old.expires_at and not confirm:
        raise LicenseError("needs_confirm", "the new code expires earlier (%s) than the one in use (%s). Replace it anyway?" % (
            info.expires_at.date().isoformat(), old.expires_at.date().isoformat()))
    _write_atomic(key_file(), code + "\n")
    s = load_state()
    if s.pop("pending", None) is not None:                            # a code arrived: the request is done
        save_state(s)
    return info


def deactivate() -> bool:
    f = key_file()
    if os.path.isfile(f):
        os.remove(f)
        return True
    return False


def set_pending(email: str, request_id: str, op: str, now: Optional[_dt.datetime] = None) -> None:
    s = load_state()
    s["pending"] = dict(email=email, request_id=request_id, op=op, submitted_at=_iso(now or _utcnow()))
    save_state(s)


def clear_pending() -> bool:
    s = load_state()
    if s.pop("pending", None) is not None:
        save_state(s)
        return True
    return False


# ---------------------------------------------------------------- what the page and the CLI show
def status(keys: Optional[dict] = None, now: Optional[_dt.datetime] = None) -> dict:
    """state: unregistered | pending | valid | expiring | expired | not_yet_valid | invalid (a stored code that does not verify). ``full_function`` is always
    True: nothing depends on this."""
    from . import registration
    now = now or _utcnow()
    info, err = current(keys)
    s = load_state()
    out = dict(product=PRODUCT, version=__version__, full_function=True, contact=CONTACT, terms_version=TERMS_VERSION, privacy_version=PRIVACY_VERSION,
               remind=REMIND, key_file=key_file(), service=registration.service_info())
    pend = s.get("pending")
    if pend:
        try:
            age_h = (now - _parse_time(pend.get("submitted_at"))).total_seconds() / 3600
        except ValueError:
            age_h = 1e9
        out["pending"] = dict(pend, hours=round(age_h, 1))
    if info is not None:
        st = info.state(now)
        out.update(state=st, license=info.as_dict(now))
        msg = {"valid": "Registered: %s." % info.kind(),
               "expiring": "Registered: %s. Free renewal is due by %s." % (info.kind(), info.expires_at.date()),
               "expired": "The registration expired on %s; renewal is free. Everything keeps working." % info.expires_at.date(),
               "not_yet_valid": "This code starts on %s." % info.not_before.date()}[st]
        if now < info.issued_at - _dt.timedelta(days=1):
            msg += " This computer's date is earlier than the date the code was issued: please check the clock (nothing is blocked)."
        out["message"] = msg
    elif err:
        out.update(state="invalid", error=err, message="The stored license code cannot be read (%s). Everything keeps working; paste the code again or remove it." % err)
    elif pend:
        out.update(state="pending", message="Request sent (%s); the license code will arrive by email." % pend.get("email", ""))
    else:
        out.update(state="unregistered", message="Not registered. Registration is voluntary and free for academic research and teaching.")
    return out


def reminder(now: Optional[_dt.datetime] = None, today: Optional[_dt.date] = None, claim: bool = True, keys: Optional[dict] = None) -> Optional[str]:
    """the automatic reminder due now, or None: welcome (once, while there is no valid code), register, pending_check (48 h after a request with no code yet),
    renew_soon (<= 30 days left), renew_expired. At most one per local calendar day (the welcome counts). ``claim`` records it, so other tabs, reloads and
    restarts on the same day get None."""
    now = now or _utcnow()
    today = today or _dt.date.today()
    st = status(keys, now)
    s = load_state()
    if (s.get("last_reminder") or {}).get("date") == today.isoformat():
        return None
    state = st["state"]
    if state in ("valid", "not_yet_valid"):
        kind = None
    elif state == "expiring":
        kind = "renew_soon"
    elif state == "expired":
        kind = "renew_expired"
    elif st.get("pending"):                                           # pending (or an unreadable code while a request is out)
        kind = "pending_check" if st["pending"]["hours"] >= REMIND["pending_quiet_hours"] else None
    elif not s.get("welcome_shown"):
        kind = "welcome"
    else:
        kind = "register"
    if kind and claim:
        if kind == "welcome":
            s["welcome_shown"] = True
        s["last_reminder"] = dict(date=today.isoformat(), kind=kind)
        save_state(s)
    return kind


def release_check() -> list:
    """the author settings still open (a release must not quietly use placeholders or a test service)"""
    from . import registration
    out = []
    if not PUBLIC_KEYS:
        out.append("licensing.PUBLIC_KEYS: no production public key (key_id + PEM)")
    if any(str(k).startswith("test-") for k in PUBLIC_KEYS):
        out.append("licensing.PUBLIC_KEYS: contains a test key")
    for k in ("licensing_email",):
        if not CONTACT.get(k):
            out.append("licensing.CONTACT['%s']" % k)
    if not COPYRIGHT_HOLDER:
        out.append("licensing.COPYRIGHT_HOLDER")
    if not registration.SERVICE_URL:
        out.append("registration.SERVICE_URL: the address of the registration service")
    return out
