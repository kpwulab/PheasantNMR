"""Voluntary registration and license codes (licensing.py, registration.py, tools/license_server/Code.gs;).

Test key pairs only (made here), never the production key. The Apps Script runs in node with stand-ins for the Google services (Sheet, mail, lock,
properties); its codes are verified by Python (second implementation of the signature)."""
import base64
import datetime as dt
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading

import pytest

cryptography = pytest.importorskip("cryptography")
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import padding, rsa  # noqa: E402

from pheasant_nmr import licensing as L, registration as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_GS = os.path.join(HERE, "..", "tools", "license_server", "Code.gs")
UTC = dt.timezone.utc
NOW = dt.datetime(2026, 12, 14, 3, 0, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def kp():
    def make():
        p = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        return p, p.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode(), \
            p.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    a, b = make(), make()
    return dict(priv=a[0], pem_priv=a[1], pem_pub=a[2], other=b[0], keys={"test-k1": a[2]})


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def payload(**kw):
    p = dict(schema_version=1, product=L.PRODUCT, license_id="L-1", subject_id="S-1", license_type="academic_group", institution="Example University",
             group_name="NMR Lab", issued_at=iso(NOW), not_before=iso(NOW), expires_at=iso(NOW + dt.timedelta(days=365)), terms_version="DRAFT")
    p.update(kw)
    return p


def sign(priv, pl, key_id="test-k1"):
    p64 = L.b64e(json.dumps(pl).encode())
    head = "%s.%s.%s" % (L.KEY_PREFIX, key_id, p64)
    return head + "." + L.b64e(priv.sign(head.encode("ascii"), padding.PKCS1v15(), hashes.SHA256()))


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.delenv("PHEASANT_LICENSE_TEST_KEYS", raising=False)
    monkeypatch.delenv("PHEASANT_REGISTRATION_URL", raising=False)
    return tmp_path


# ------------------------------------------------------------------------------------------------ the code
def test_valid_code_and_states(kp):
    c = sign(kp["priv"], payload())
    i = L.verify(c, kp["keys"])
    assert i.license_type == "academic_group" and i.institution == "Example University" and i.test_key and i.kind() == "Academic, research group"
    assert i.state(NOW) == "valid" and i.days_left(NOW) == 365
    assert i.state(NOW + dt.timedelta(days=335)) == "expiring" and i.state(NOW + dt.timedelta(days=334)) == "valid"
    assert i.state(NOW + dt.timedelta(days=365, seconds=1)) == "expired" and i.state(NOW - dt.timedelta(seconds=1)) == "not_yet_valid"
    assert not set(i.raw) - set(L.PAYLOAD_FIELDS)                                     # nothing personal in the code


def test_code_from_email_text_and_file(kp):
    c = sign(kp["priv"], payload())
    wrapped = "Dear Jane,\n\nYour license code:\n\n" + "\n".join(c[i:i + 60] for i in range(0, len(c), 60)) + "\n\nTo use it: ..."
    assert L.extract_code(wrapped) == c and L.verify(wrapped, kp["keys"]).license_id == "L-1"
    assert L.extract_code("  " + c + "  \n") == c


@pytest.mark.parametrize("field,value", [("institution", "Other University"), ("expires_at", "2030-01-01T00:00:00Z"), ("license_type", "commercial"),
                                         ("license_id", "L-2"), ("subject_id", "S-9"), ("group_name", "Another lab")])
def test_tampered_fields_fail(kp, field, value):
    c = sign(kp["priv"], payload())
    h, k, p64, s = c.split(".")
    pl = json.loads(base64.urlsafe_b64decode(p64 + "=" * (-len(p64) % 4)))
    pl[field] = value
    forged = ".".join([h, k, L.b64e(json.dumps(pl).encode()), s])
    with pytest.raises(L.LicenseError) as e:
        L.verify(forged, kp["keys"])
    assert e.value.state == "bad_signature"


@pytest.mark.parametrize("make,state", [
    (lambda K: "PHEASANT1.abc", "malformed"),
    (lambda K: "PHEASANT1.test-k1.!!!.xyz", "malformed"),
    (lambda K: sign(K["priv"], payload()).replace("PHEASANT1.", "PHEASANT2.", 1), "malformed"),
    (lambda K: sign(K["other"], payload()), "bad_signature"),
    (lambda K: sign(K["priv"], payload(), key_id="test-k2"), "unsupported_key"),
    (lambda K: sign(K["priv"], payload(schema_version=2)), "unsupported_schema"),
    (lambda K: sign(K["priv"], payload(product="Other")), "wrong_product"),
    (lambda K: sign(K["priv"], payload(expires_at="2027-13-01")), "malformed"),
])
def test_bad_codes(kp, make, state):
    with pytest.raises(L.LicenseError) as e:
        L.verify(make(kp), kp["keys"])
    assert e.value.state == state, str(e.value)


def test_release_rejects_test_keys(kp, home, monkeypatch):
    c = sign(kp["priv"], payload())
    with pytest.raises(L.LicenseError) as e:                                          # the built-in keys only: no test key
        L.verify(c)
    assert e.value.state == "unsupported_key" and "test key" in str(e.value)
    f = home / "testkeys.json"
    f.write_text(json.dumps({"test-k1": kp["pem_pub"], "prod-x": kp["pem_pub"]}))
    monkeypatch.setenv("PHEASANT_LICENSE_TEST_KEYS", str(f))                           # development: test- key_ids only
    assert L.verify(c).test_key
    with pytest.raises(L.LicenseError):
        L.verify(sign(kp["priv"], payload(), key_id="prod-x"))
    assert all(not k.startswith("test-") for k in L.PUBLIC_KEYS)


def test_no_function_gate_anywhere():
    """policy: no license state limits any function"""
    for name in ("post_allowed", "FREE_POSTS", "FREE_COMMANDS", "ENFORCE", "enforced", "install_weights"):
        assert not hasattr(L, name), name
    root = os.path.join(HERE, "..", "pheasant_nmr")
    for fn in ("phaser.py", "cli.py"):
        src = open(os.path.join(root, fn)).read()
        assert "post_allowed" not in src and "enforced(" not in src and "FREE_COMMANDS" not in src, fn
    assert not os.path.exists(os.path.join(HERE, "..", "tools", "encrypt_weights.py"))


# ------------------------------------------------------------------------------------------------ local storage, activation, reminders
def test_activate_rules(kp, home):
    K = kp["keys"]
    good = sign(kp["priv"], payload(license_id="L-a", expires_at=iso(NOW + dt.timedelta(days=365))))
    L.set_pending("jane@example.org", "rid-1", "register_academic")
    L.activate(good, keys=K)
    assert L.stored_code() == good and "pending" not in L.load_state()
    if os.name == "posix":
        assert oct(os.stat(L.key_file()).st_mode & 0o777) == "0o600"
    for bad in ("PHEASANT1.nonsense", sign(kp["other"], payload())):                   # a code that does not verify never replaces the stored one
        with pytest.raises(L.LicenseError):
            L.activate(bad, keys=K)
        assert L.stored_code() == good
    earlier = sign(kp["priv"], payload(license_id="L-b", expires_at=iso(NOW + dt.timedelta(days=100))))
    with pytest.raises(L.LicenseError) as e:
        L.activate(earlier, keys=K)
    assert e.value.state == "needs_confirm" and L.stored_code() == good
    L.activate(earlier, confirm=True, keys=K)
    assert L.stored_code() == earlier
    expired = sign(kp["priv"], payload(license_id="L-c", issued_at=iso(NOW - dt.timedelta(days=400)), not_before=iso(NOW - dt.timedelta(days=400)),
                                       expires_at=iso(NOW - dt.timedelta(days=35))))
    L.deactivate()
    L.activate(expired, keys=K)                                                        # expired but genuine: kept, shown as expired
    st = L.status(K, now=NOW)
    assert st["state"] == "expired" and st["full_function"] and "renewal is free" in st["message"]
    assert L.deactivate() and L.status(K, now=NOW)["state"] == "unregistered"


def test_reminders_once_a_day(kp, home):
    K = kp["keys"]
    d0 = dt.date(2026, 12, 14)
    assert L.reminder(now=NOW, today=d0, keys=K) == "welcome"
    assert L.reminder(now=NOW, today=d0, keys=K) is None                              # same day: reload, another tab, restart
    assert L.reminder(now=NOW, today=d0 + dt.timedelta(days=1), keys=K) == "register"
    assert L.reminder(now=NOW, today=d0 + dt.timedelta(days=1), keys=K) is None
    L.set_pending("jane@example.org", "rid-1", "register_academic", now=NOW + dt.timedelta(days=1))
    assert L.status(K, now=NOW + dt.timedelta(days=1))["state"] == "pending"
    assert L.reminder(now=NOW + dt.timedelta(days=2), today=d0 + dt.timedelta(days=2), keys=K) is None          # 24 h after the request: quiet
    assert L.reminder(now=NOW + dt.timedelta(days=3, hours=1), today=d0 + dt.timedelta(days=3), keys=K) == "pending_check"
    L.activate(sign(kp["priv"], payload(expires_at=iso(NOW + dt.timedelta(days=200)))), keys=K)
    assert L.reminder(now=NOW, today=d0 + dt.timedelta(days=4), keys=K) is None       # valid: nothing
    assert L.reminder(now=NOW + dt.timedelta(days=180), today=d0 + dt.timedelta(days=5), keys=K) == "renew_soon"
    assert L.reminder(now=NOW + dt.timedelta(days=201), today=d0 + dt.timedelta(days=6), keys=K) == "renew_expired"
    assert L.reminder(now=NOW + dt.timedelta(days=201), today=d0 + dt.timedelta(days=6), keys=K) is None


def test_clock_note_and_release_check(kp, home):
    L.activate(sign(kp["priv"], payload()), keys=kp["keys"])
    st = L.status(kp["keys"], now=NOW - dt.timedelta(days=5))
    assert st["state"] == "not_yet_valid" and "clock" in st["message"] and st["full_function"]
    todo = L.release_check()                                                          # the production key and the service are set
    assert not any("PUBLIC_KEYS" in t or "SERVICE_URL" in t for t in todo)
    assert all(not k.startswith("test-") and "BEGIN PUBLIC KEY" in v and "PRIVATE" not in v for k, v in L.PUBLIC_KEYS.items())


# ------------------------------------------------------------------------------------------------ the form and the service client
FORM = dict(name="Jane Doe", email="Jane@Example.ORG", position="Postdoctoral researcher", institution="Example Institute", country="Taiwan",
            webpage="https://lab.example.org/people", scope="group", group_name="NMR Lab", leader_name="", leader_is_applicant=True, group_size="6-10",
            use="Research", agree_noncommercial=True, agree_terms=True, agree_privacy=True)


def test_form_rules():
    f, err = R.clean_form(FORM)
    assert not err and f["email"] == "jane@example.org" and f["leader_name"] == "Jane Doe"       # non-.edu address accepted; leader copied
    f, err = R.clean_form(dict(FORM, scope="personal", group_name="Hidden", leader_name="X", group_size="1-5"))
    assert not err and f["group_name"] == f["leader_name"] == f["group_size"] == ""               # nothing hidden goes with a personal registration
    f, err = R.clean_form(dict(FORM, leader_is_applicant=False, leader_name=""))
    assert err == {"leader_name": "required"}
    f, err = R.clean_form(dict(FORM, agree_noncommercial=False, webpage="lab.example.org", group_size="5-10", email="jane@", position="Other"))
    assert set(err) == {"agree_noncommercial", "agree_terms", "agree_privacy", "webpage", "group_size", "email", "position_other"}
    assert R.GROUP_SIZES == ["1-5", "6-10", "11-30", "31+"]
    f, err = R.clean_form(dict(FORM, webpage=""))
    assert err == {"webpage": "required"}


def test_service_resolver(home, monkeypatch):
    assert R.service_info()["configured"] and R.SERVICE_URL.startswith("https://script.google.com/")   # the built-in service
    monkeypatch.setattr(R, "SERVICE_URL", None)
    monkeypatch.setattr(L, "PUBLIC_KEYS", {})
    todo = L.release_check()
    assert any("PUBLIC_KEYS" in t for t in todo) and any("SERVICE_URL" in t for t in todo)
    assert not R.service_info()["configured"]                                         # no service: registration says so, nothing else changes
    with pytest.raises(R.ServiceError):
        R.send("register_academic", {}, "x")
    monkeypatch.setenv("PHEASANT_REGISTRATION_URL", "http://example.org/exec")        # not https: never receives personal data
    assert not R.service_info()["configured"]
    monkeypatch.setenv("PHEASANT_REGISTRATION_URL", "https://script.google.com/macros/s/X/exec")
    assert R.service_info()["configured"]


def test_send_retries_with_the_same_request_id(home, monkeypatch):
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            if len(seen) == 1:
                self.send_response(503)
                self.end_headers()
                return
            out = json.dumps(dict(ok=True, status="received", message="Your registration was received.")).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("PHEASANT_REGISTRATION_URL", "http://127.0.0.1:%d/exec" % srv.server_port)
    monkeypatch.setattr(R.time, "sleep", lambda s: None)
    out = R.register("register_academic", FORM)
    srv.shutdown()
    assert out["ok"] and len(seen) == 2 and seen[0]["request_id"] == seen[1]["request_id"] == out["request_id"]
    assert seen[1]["data"]["email"] == "jane@example.org" and "agree_noncommercial" in seen[1]["data"] and seen[1]["op"] == "register_academic"
    st = L.status()
    assert st["state"] == "pending" and st["pending"]["email"] == "jane@example.org" and st["pending"]["request_id"] == out["request_id"]
    assert set(L.load_state()["pending"]) == {"email", "request_id", "op", "submitted_at"}   # only what a resend needs is kept locally


def test_cli_status_and_no_gate(kp, home):
    env = dict(os.environ, XDG_CONFIG_HOME=str(home / "cfg"))
    r = subprocess.run([sys.executable, "-m", "pheasant_nmr.cli", "license", "show"], capture_output=True, text=True, env=env, timeout=60,
                       cwd=os.path.join(HERE, ".."))
    assert r.returncode == 0 and "Not registered" in r.stdout and "every function works" in r.stdout
    r = subprocess.run([sys.executable, "-m", "pheasant_nmr.cli", "license", "activate", "PHEASANT1.bad"], capture_output=True, text=True, env=env, timeout=60,
                       cwd=os.path.join(HERE, ".."))
    assert r.returncode == 1 and "not saved" in r.stderr and r.stdout == ""


# ------------------------------------------------------------------------------------------------ the Apps Script (node)
HARNESS = r"""
const fs = require('fs'), vm = require('vm'), crypto = require('crypto');
const toSigned = b => Array.from(b).map(x => x > 127 ? x - 256 : x);
class Sheet {
  constructor(n) { this.n = n; this.data = []; }
  getName() { return this.n; } setFrozenRows() {} appendRow(r) { this.data.push(r.slice()); }
  getDataRange() { const d = this.data; return {getValues: () => d.map(r => r.slice())}; }
  clearContents() { this.data = []; }
  getRange(row, col, nr, nc) { const s = this; return {
    getValues: () => Array.from({length: nr}, (_, k) => (s.data[row - 1 + k] || []).slice(col - 1, col - 1 + nc)),
    setValues: v => { for (let k = 0; k < nr; k++) { s.data[row - 1 + k] = s.data[row - 1 + k] || []; for (let i = 0; i < nc; i++) s.data[row - 1 + k][col - 1 + i] = v[k][i]; } }}; }
}
const sheets = {}, sent = [], props = {};
const M = {quota: 100, failNext: 0, http: 200, unis: []};
const ctx = {
  console, module: {exports: {}}, __NOW__: null,
  SpreadsheetApp: {getActiveSpreadsheet: () => ({getSheetByName: n => sheets[n] || null, insertSheet: n => (sheets[n] = new Sheet(n))})},
  MailApp: {getRemainingDailyQuota: () => M.quota, sendEmail: o => {
    if (M.failNext > 0) { M.failNext--; throw new Error('Service unavailable: Gmail'); }
    if (M.quota <= 0) throw new Error('Service invoked too many times for one day: email.');
    M.quota--; sent.push({to: o.to, subject: o.subject, body: o.body, attach: o.attachments.map(a => a.name)}); }},
  UrlFetchApp: {fetch: () => ({getResponseCode: () => M.http, getContentText: () => JSON.stringify(M.unis)})},
  LockService: {getScriptLock: () => ({waitLock() {}, tryLock() { return true; }, releaseLock() {}})},
  PropertiesService: {getScriptProperties: () => ({getProperties: () => props, getProperty: k => props[k], setProperty: (k, v) => { props[k] = v; }})},
  Utilities: {
    getUuid: () => crypto.randomUUID(),
    newBlob: (s, type, name) => ({name, getBytes: () => toSigned(Buffer.from(s, 'utf8'))}),
    base64EncodeWebSafe: a => Buffer.from(a.map(x => x & 255)).toString('base64').replace(/\+/g, '-').replace(/\//g, '_'),
    computeRsaSha256Signature: (v, pem) => toSigned(crypto.sign('RSA-SHA256', Buffer.from(v, 'utf8'), pem)),
  },
};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
const G = ctx.module.exports, inp = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
// the key as it arrives from the one-line Script Properties box: line breaks gone (Code.gs puts them back)
Object.assign(props, {SIGNING_KEY_ID: 'test-k1', SIGNING_PRIVATE_KEY: inp.pem.replace(/\n/g, ' '), CONTACT_EMAIL: 'licensing@example.org', TERMS_VERSION: 'T1'});
const out = {}, at = t => { ctx.__NOW__ = t; };
const pemErr = p => { try { G.normalizePem(p); return ''; } catch (x) { return x.message; } };
out.pem = {same: G.normalizePem(inp.pem.replace(/\n/g, '')) === G.normalizePem(inp.pem), literal: G.normalizePem(inp.pem.replace(/\n/g, '\\n')) === G.normalizePem(inp.pem),
  body: G.normalizePem(inp.pem.split('\n').filter(l => l && l.indexOf('-----') < 0).join(' ')) === G.normalizePem(inp.pem),
  pkcs1: pemErr('-----BEGIN RSA PRIVATE KEY-----\nAAAA\n-----END RSA PRIVATE KEY-----'), empty: pemErr(''), pub: pemErr('-----BEGIN PUBLIC KEY-----AAAA-----END PUBLIC KEY-----'),
  cut: pemErr('-----BEGIN PRIVATE KEY-----AAAA-----END PRIVATE KEY-----')};
const req = (op, rid, data) => G.handle({api: 1, op, request_id: rid, terms_version: 'T1', privacy_version: 'P1', data});
const rid = n => '00000000-0000-4000-8000-' + String(n).padStart(12, '0');
const table = n => G.rows_(n);
const F = inp.form;
// a Registrations tab made by the first version (28 columns): the domain columns are added; the Whitelist tab starts with the seed list
sheets.Registrations = new Sheet('Registrations');
sheets.Registrations.data = [['registration_id', 'request_id', 'op', 'subject_id', 'scope', 'name', 'email', 'position', 'position_other', 'institution',
  'department', 'country', 'address', 'webpage', 'group_name', 'leader_name', 'leader_is_applicant', 'group_size', 'use', 'note', 'terms_version',
  'privacy_version', 'agreed_at', 'created_at', 'updated_at', 'status', 'license_id', 'detail']];
table('Whitelist'); sheets.Whitelist.appendRow(['@Example.ORG', 'the test institute']);
// 1. register, the same request again (retry), a second form within the cooldown
at('2026-12-14T03:00:00Z');
out.r1 = req('register_academic', rid(1), F); out.r1b = req('register_academic', rid(1), F);
at('2026-12-14T03:05:00Z'); out.r1c = req('register_academic', rid(2), F);
out.after_register = {regs: table('Registrations').length, jobs: table('MailQueue').length, lic: table('Licenses').length};
// 2. quota 0: nothing sent, nothing issued; then a failure after issuing: the retry sends the same code
M.quota = 0; at('2026-12-14T03:15:00Z'); G.processQueue();
out.quota0 = {sent: sent.length, lic: table('Licenses').length, job: table('MailQueue')[0].status};
M.quota = 100; M.failNext = 1; G.processQueue();
out.fail1 = {sent: sent.length, lic: table('Licenses').length, job: table('MailQueue')[0]};
out.wait = (G.processQueue(), table('MailQueue')[0].attempts);                     // the trigger waits for the retry time
G.processQueue(true);                                                                 // the menu does not
out.forced = {sent: sent.length, job: table('MailQueue')[0].status};
at('2026-12-14T04:00:00Z'); G.processQueue();
out.retry = {sent: sent.length, lic: table('Licenses').length, job: table('MailQueue')[0], code: table('Licenses')[0].code, mail: sent[0]};
// 3. resend: the same code, no new license; cooldown; unknown address: same answer, no job
at('2026-12-15T00:00:00Z');
out.rs1 = req('resend_license', rid(3), {email: 'JANE@example.org'}); out.rs2 = req('resend_license', rid(4), {email: 'jane@example.org'});
out.rs3 = req('resend_license', rid(5), {email: 'nobody@example.org'});
G.processQueue();
out.after_resend = {sent: sent.length, lic: table('Licenses').length, jobs: table('MailQueue').map(j => [j.kind, j.status, j.license_id])};
// 4. early re-registration (> 30 days left): existing code again
at('2027-06-01T00:00:00Z'); out.early = req('register_academic', rid(6), F); G.processQueue();
out.after_early = {lic: table('Licenses').length, last: sent[sent.length - 1].subject};
// 5. renewal 20 days before expiry: old expiry + 365; a second renewal request does not extend again
at('2027-11-24T03:00:00Z'); out.ren = req('renew_academic', rid(7), F);
at('2027-11-24T03:30:00Z'); out.ren2 = req('renew_academic', rid(8), F);
G.processQueue();
out.after_renew = {lic: table('Licenses').map(l => [l.license_id, l.expires_at, l.subject_id]), sent: sent.length};
// 6. renewal after expiry: now + 365
at('2029-02-01T00:00:00Z'); out.ren3 = req('renew_academic', rid(9), F); G.processQueue();
out.after_late = table('Licenses').map(l => l.expires_at);
// 7. the same email with another institution: waits for a person, no job; approval queues it
at('2029-03-01T00:00:00Z'); out.chg = req('register_academic', rid(10), Object.assign({}, F, {institution: 'Another University'}));
const regs = table('Registrations'); out.chg_status = regs[regs.length - 1].status; out.jobs_before = table('MailQueue').length;
G.approveRow(regs[regs.length - 1]._row); out.jobs_after = table('MailQueue').length;
// 8. formula text, validation, personal scope
at('2029-04-01T00:00:00Z');
out.inj = req('register_academic', rid(11), Object.assign({}, F, {email: 'mal@example.net', name: '=HYPERLINK("http://x","y")', scope: 'personal', group_name: 'hidden'}));
const rr = sheets['Registrations'].data; out.inj_cell = rr[rr.length - 1][5]; out.inj_group = rr[rr.length - 1][14];
out.bad = req('register_academic', rid(12), Object.assign({}, F, {email: 'x@example.com', agree_terms: false}));
out.badrid = G.handle({api: 1, op: 'register_academic', request_id: 'x', data: F});
// 9. commercial (manual only)
out.comm = G.issueCommercial('buyer@company.example', 'Company Ltd', '2030-06-30', 'test');
G.processQueue();
out.codes = table('Licenses').map(l => l.code);
out.sent_total = sent.length;
out.reg_header = sheets.Registrations.data[0].slice(-3);
out.first_reg = (r => [r.email_domain, r.domain_category, r.matched_by])(table('Registrations')[0]);
// 10. the email domain check
const U = {'uni-heidelberg.de': true}, W = table('Whitelist').map(r => r.domain);
out.cls = ['a@chem.ntu.edu.tw', 'a@ox.ac.uk', 'a@mit.edu', 'a@uni-heidelberg.de', 'a@bio.uni-heidelberg.de', 'a@gmail.com', 'a@company.com',
  'a@biochem.mpg.de', 'a@ibc.sinica.edu.tw', 'not-an-email'].map(e => { const c = G.classifyDomain(e, W, U); return [c.category, c.by]; });
at('2029-05-01T00:00:00Z');
const last = () => (r => ({status: r.status, cat: r.domain_category, by: r.matched_by, detail: r.detail}))(table('Registrations').slice(-1)[0]);
let j0 = table('MailQueue').length;
req('register_academic', rid(20), Object.assign({}, F, {email: 'someone@gmail.com'})); out.gmail = last(); out.gmail_jobs = table('MailQueue').length - j0;
j0 = table('MailQueue').length;
req('register_academic', rid(21), Object.assign({}, F, {email: 'pi@biochem.mpg.de'})); out.mpg = last(); out.mpg_jobs = table('MailQueue').length - j0;
req('register_academic', rid(22), Object.assign({}, F, {email: 'pi@bio.uni-heidelberg.de'})); out.hd_before = last();
M.unis = Array.from({length: 1200}, (_, i) => ({domains: ['u' + i + '.example']})).concat([{domains: ['uni-heidelberg.de', 'www.tum.de', 'gmail.com']}]);
out.refresh = G.refreshAcademicDomains();
req('register_academic', rid(23), Object.assign({}, F, {email: 'x@tum.de'})); out.tum = last();
M.http = 500; out.refresh_fail = G.refreshAcademicDomains(); out.uni_rows = sheets.AcademicDomains.data.length;
M.unis = [{domains: ['few.example']}]; M.http = 200; out.refresh_short = G.refreshAcademicDomains(); out.uni_rows2 = sheets.AcademicDomains.data.length;
props.AUTO_ISSUE = 'off'; req('register_academic', rid(24), Object.assign({}, F, {email: 'y@tum.de'})); out.paused = last();
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the Apps Script outside Google")
def test_apps_script_service(kp, tmp_path):
    h = tmp_path / "h.js"
    h.write_text(HARNESS)
    form = dict(FORM, email="jane@example.org")
    (tmp_path / "in.json").write_text(json.dumps(dict(pem=kp["pem_priv"], form=form)))
    env = dict(os.environ, OPENSSL_CONF="/dev/null")                                   # a system openssl.cnf with modules node cannot load
    r = subprocess.run(["node", str(h), CODE_GS, str(tmp_path / "in.json")], capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0, r.stderr
    o = json.loads(r.stdout)
    K = kp["keys"]
    # 1. one registration and one job for one request (retries and a quick second form change nothing)
    assert o["r1"]["ok"] and o["r1b"]["ok"] and o["r1c"]["ok"] and "24 hours" in o["r1"]["message"]
    assert o["after_register"] == dict(regs=2, jobs=1, lic=0)                          # the second form is kept as 'duplicate', no job
    # 2. quota and failures
    assert o["quota0"] == dict(sent=0, lic=0, job="pending")
    assert o["fail1"]["sent"] == 0 and o["fail1"]["lic"] == 1 and o["fail1"]["job"]["status"] == "pending" and o["fail1"]["job"]["license_id"]
    assert o["wait"] == 1 and o["forced"] == dict(sent=1, job="sent")                       # menu: at once, the same stored code
    assert o["retry"]["sent"] == 1 and o["retry"]["lic"] == 1 and o["retry"]["job"]["status"] == "sent"
    assert o["retry"]["job"]["license_id"] == o["fail1"]["job"]["license_id"]          # the retry sent the same code
    code = o["retry"]["code"]
    info = L.verify(code, K)
    assert info.license_type == "academic_group" and info.group_name == "NMR Lab" and info.institution == "Example Institute"
    assert info.issued_at == dt.datetime(2026, 12, 14, 3, 15, tzinfo=UTC) and info.expires_at == info.issued_at + dt.timedelta(days=365)
    assert not set(info.raw) - set(L.PAYLOAD_FIELDS) and "jane" not in json.dumps(info.raw).lower()
    m = o["retry"]["mail"]
    assert m["to"] == "jane@example.org" and code in m["body"] and m["attach"] == ["PheasantNMR.pheasant-license"] and "research group license" in m["body"]
    # 3. resend
    assert o["rs1"]["message"] == o["rs3"]["message"] == o["rs2"]["message"]
    assert o["after_resend"]["lic"] == 1 and o["after_resend"]["sent"] == 2
    assert [j[0] for j in o["after_resend"]["jobs"]] == ["issue", "resend"] and o["after_resend"]["jobs"][1][2] == info.license_id
    # 4. early re-registration: no new license
    assert o["after_early"]["lic"] == 1 and "sent again" in o["after_early"]["last"]
    # 5. renewal within 30 days: old expiry + 365, once
    lic = o["after_renew"]["lic"]
    assert len(lic) == 2 and lic[1][2] == lic[0][2] and lic[1][1] == "2028-12-13T03:15:00Z"
    ren = L.verify(o["codes"][1], K)
    assert ren.subject_id == info.subject_id and ren.license_id != info.license_id
    # 6. renewal after expiry: from now
    assert o["after_late"][2] == "2030-02-01T00:00:00Z"
    # 7. changed details: manual review, then approval
    assert o["chg"]["ok"] and o["chg_status"] == "review" and o["jobs_after"] == o["jobs_before"] + 1
    # 8. formula text kept as text; personal registration without group data; validation; request id
    assert o["inj"]["ok"] and o["inj_cell"].startswith("'=") and o["inj_group"] == ""
    assert not o["bad"]["ok"] and o["bad"]["errors"] == {"agree_terms": "required"} and not o["badrid"]["ok"]
    # 9. commercial
    com = [i for i in (L.verify(c, K) for c in o["codes"]) if i.license_type == "commercial"]
    assert len(com) == 1 and com[0].institution == "Company Ltd" and com[0].expires_at == dt.datetime(2030, 6, 30, 23, 59, 59, tzinfo=UTC)
    # the one-line Script Properties key works; wrong keys get a clear message
    assert o["pem"]["same"] and o["pem"]["literal"]
    assert o["pem"]["body"] and "PKCS#1" in o["pem"]["pkcs1"] and "missing" in o["pem"]["empty"] and "PUBLIC KEY" in o["pem"]["pub"] and "cut off" in o["pem"]["cut"]
    # 10. email domain check: a review aid; automatic issuing only for academic domains
    assert o["reg_header"] == ["email_domain", "domain_category", "matched_by"]                  # an old Sheet gets the new columns
    assert o["first_reg"] == ["example.org", "academic", "whitelist example.org"]
    assert o["cls"] == [["academic", "suffix .edu.tw"], ["academic", "suffix .ac.uk"], ["academic", "suffix .edu"],
                        ["academic", "university list uni-heidelberg.de"], ["academic", "university list uni-heidelberg.de"], ["free_mail", ""],
                        ["other", ""], ["academic", "whitelist mpg.de"], ["academic", "whitelist sinica.edu.tw"], ["unknown", ""]]
    assert o["gmail"]["status"] == "review" and o["gmail"]["cat"] == "free_mail" and "not recognized" in o["gmail"]["detail"] and o["gmail_jobs"] == 0
    assert o["mpg"]["status"] == "queued" and o["mpg"]["by"] == "whitelist mpg.de" and o["mpg_jobs"] == 1
    assert o["hd_before"]["status"] == "review" and o["hd_before"]["cat"] == "other"                 # the university list not loaded yet
    assert o["refresh"] == 1202 and o["tum"]["status"] == "queued" and o["tum"]["by"] == "university list tum.de"   # www. removed, gmail.com left out
    assert o["refresh_fail"] == 0 and o["refresh_short"] == 0 and o["uni_rows"] == o["uni_rows2"] == 1203         # failures keep the old list
    assert o["paused"]["status"] == "review" and o["paused"]["detail"] == "automatic issuing paused"
