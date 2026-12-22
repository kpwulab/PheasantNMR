"""PheasantNMR voluntary registration: the form, its checks, and the one place that talks to the registration service.

Only the Python server sends requests (the page never posts to Google directly), and only when the person opens registration, resend or renewal: nothing
is contacted at start-up or in the background. Calls: register_academic, resend_license, renew_academic. A request carries a request_id made once per
submission; a retry after a time-out sends the same id, so the service never makes a second registration or license for it.

The service address is resolved here only (``service_info``): the built-in ``SERVICE_URL`` (OPEN until the author deploys it), or for tests the
environment variable PHEASANT_REGISTRATION_URL. Only https addresses (or http on this computer, for tests) receive personal data.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
import uuid
from typing import Optional

from . import __version__, userdirs

# the deployed Apps Script web app (tools/license_server/Code.gs); a new version of Code.gs is deployed under the same address
SERVICE_URL: Optional[str] = "https://script.google.com/macros/s/AKfycbwZoOPnXfW8dVR8nAOgIFqrreOQz1rARSQQXaR8tbDFEHsDbD34r6kqUWTqtxta0sAR/exec"
API_VERSION = 1
TIMEOUT_S = 25
RETRIES = 3                                     # attempts on a network error / 5xx, same request_id
MAX_BODY = 16000                                # bytes of one request

POSITIONS = ["Principal investigator / Faculty", "Research scientist", "Postdoctoral researcher", "Graduate student", "Undergraduate student",
             "Research assistant / Technician", "Facility staff", "Other"]
GROUP_SIZES = ["1-5", "6-10", "11-30", "31+"]
USES = ["Research", "Teaching", "Research and teaching"]

# field: (required for, max length); required for: "all", "group", "" (optional)
FIELDS = {
    "name": ("all", 120), "email": ("all", 200), "position": ("all", 80), "position_other": ("", 120),
    "institution": ("all", 200), "department": ("", 200), "country": ("all", 80), "address": ("", 400),
    "webpage": ("all", 300),
    "scope": ("all", 10),
    "group_name": ("group", 200), "leader_name": ("group", 120), "leader_is_applicant": ("", 5), "group_size": ("group", 10),
    "use": ("all", 40), "note": ("", 1000),
    "agree_noncommercial": ("all", 5), "agree_terms": ("all", 5), "agree_privacy": ("all", 5),
}
GROUP_ONLY = ("group_name", "leader_name", "leader_is_applicant", "group_size")
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s.]{2,}$")
URL_RE = re.compile(r"^https?://[^\s/$.?#][^\s]*\.[^\s]+$", re.I)


class ServiceError(Exception):
    """the service could not be reached or refused the request; ``retry``: the same request can be sent again"""

    def __init__(self, msg: str, retry: bool = False):
        super().__init__(msg)
        self.retry = retry


def _truthy(v) -> bool:
    return v is True or str(v).lower() in ("1", "true", "yes", "on")


def clean_form(form: dict) -> tuple:
    """-> (clean dict, errors {field: message}). Text is trimmed; a personal registration sends no group fields; 'applicant is the group leader' copies the
    name. The checks are the same as those of the service (Code.gs validateForm)."""
    form = dict(form)       # the page has ONE confirmation box (non-commercial use, the LICENSE terms, use of the data); the service still expects three fields
    form["agree_terms"] = form["agree_privacy"] = form.get("agree_noncommercial")
    f = {k: (form.get(k) if isinstance(form.get(k), bool) else str(form.get(k) if form.get(k) is not None else "").strip()) for k in FIELDS}
    err = {}
    scope = f["scope"]
    if scope not in ("personal", "group"):
        err["scope"] = "choose personal or research group use"
    if scope != "group":
        for k in GROUP_ONLY:
            f[k] = ""
    else:
        f["leader_is_applicant"] = _truthy(f["leader_is_applicant"])
        if f["leader_is_applicant"]:
            f["leader_name"] = f["name"]
    for k in ("agree_noncommercial", "agree_terms", "agree_privacy"):
        f[k] = _truthy(f[k])
        if not f[k]:
            err[k] = "required"
    for k, (req, mx) in FIELDS.items():
        v = f[k]
        if isinstance(v, bool):
            continue
        if len(v) > mx:
            err[k] = "at most %d characters" % mx
        elif not v and (req == "all" or (req == "group" and scope == "group")):
            err.setdefault(k, "required")
    if f["email"] and not EMAIL_RE.match(f["email"]):
        err["email"] = "not an email address"
    f["email"] = f["email"].lower() if isinstance(f["email"], str) else f["email"]
    if f["webpage"] and not URL_RE.match(f["webpage"]):
        err["webpage"] = "a web address starting with http:// or https://"
    if f["position"] and f["position"] not in POSITIONS:
        err["position"] = "choose from the list"
    if f["position"] == "Other" and not f["position_other"]:
        err["position_other"] = "required for Other"
    if f["position"] != "Other":
        f["position_other"] = ""
    if scope == "group" and f["group_size"] and f["group_size"] not in GROUP_SIZES:
        err["group_size"] = "choose from the list"
    if f["use"] and f["use"] not in USES:
        err["use"] = "choose from the list"
    return f, err


def service_info() -> dict:
    """the registration service to use: url (or None), where it came from, api version; never contacts anything"""
    env = userdirs.env("REGISTRATION_URL")
    url, src = (env, "environment variable PHEASANT_REGISTRATION_URL") if env else (SERVICE_URL, "built in")
    ok = bool(url) and (url.startswith("https://") or re.match(r"^http://(127\.0\.0\.1|localhost)(:\d+)?/", url or "") is not None)
    return dict(url=url if ok else None, source=src if url else None, configured=ok, api_version=API_VERSION,
                note=None if ok else ("the registration service is not set up yet" if not url else "the service address is not https: not used"))


def new_request_id() -> str:
    return str(uuid.uuid4())


def _post(url: str, body: bytes) -> dict:
    """one POST; Apps Script answers with a 302 to googleusercontent.com, which urllib follows as a GET (the response of the script)"""
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "application/json", "User-Agent": "PheasantNMR/%s" % __version__})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        txt = r.read(200000).decode("utf-8", "replace")
    try:
        out = json.loads(txt)
    except ValueError:
        raise ServiceError("the registration service sent an unexpected answer", retry=True)
    if not isinstance(out, dict):
        raise ServiceError("the registration service sent an unexpected answer", retry=True)
    return out


def send(op: str, data: dict, request_id: str, sleep=time.sleep) -> dict:
    """send one request (with RETRIES attempts on network errors, the same request_id) -> the service answer {ok, status, message}. ServiceError when it
    fails; nothing is stored here (the caller records the pending request after success)."""
    if op not in ("register_academic", "resend_license", "renew_academic"):
        raise ValueError("unknown request %r" % op)
    si = service_info()
    if not si["configured"]:
        raise ServiceError("Registration is not available yet: %s. Everything keeps working without it." % si["note"])
    from . import licensing
    body = json.dumps(dict(api=API_VERSION, op=op, request_id=request_id, client=dict(product=licensing.PRODUCT, version=__version__),
                           terms_version=licensing.TERMS_VERSION, privacy_version=licensing.PRIVACY_VERSION, data=data), ensure_ascii=False).encode("utf-8")
    if len(body) > MAX_BODY:
        raise ServiceError("the request is too large (shorten the note)")
    last = None
    for i in range(RETRIES):
        try:
            out = _post(si["url"], body)
            if out.get("ok"):
                return out
            raise ServiceError(str(out.get("message") or "the request was not accepted"), retry=bool(out.get("retry")))
        except urllib.error.HTTPError as e:
            last = ServiceError("the registration service answered %d" % e.code, retry=e.code >= 500 or e.code == 429)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = ServiceError("the registration service could not be reached (%s); try again later" % getattr(e, "reason", e), retry=True)
        except ServiceError as e:
            last = e
        if not last.retry:
            break
        if i < RETRIES - 1:
            sleep(1.5 * (i + 1))
    raise last


def register(op: str, form: dict, request_id: Optional[str] = None) -> dict:
    """register_academic / renew_academic: check the form, send it, record the pending request (email + request_id only) on success"""
    from . import licensing
    f, err = clean_form(form)
    if err:
        return dict(ok=False, errors=err)
    rid = request_id or new_request_id()
    out = send(op, f, rid)
    licensing.set_pending(f["email"], rid, op)
    return dict(ok=True, request_id=rid, status=out.get("status"), message=out.get("message"))


def resend(email: str, request_id: Optional[str] = None) -> dict:
    """ask the service to send the existing code again to the email of the registration (the answer is the same whether or not it is registered)"""
    e = (email or "").strip().lower()
    if not EMAIL_RE.match(e):
        return dict(ok=False, errors=dict(email="not an email address"))
    out = send("resend_license", dict(email=e), request_id or new_request_id())
    return dict(ok=True, status=out.get("status"), message=out.get("message"))
