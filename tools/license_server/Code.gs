/**
 * PheasantNMR voluntary registration service: an Apps Script web app bound to a PRIVATE Google Sheet (2026-12-14; replaces the Google Form version).
 *
 * Registration is voluntary and no license state limits any function of PheasantNMR. This script receives the requests that the PheasantNMR server sends
 * (never the browser), keeps them in the Sheet, and emails signed license codes from a mail queue that a 15-minute trigger works through within the
 * account's daily mail quota.
 *
 * Public operations (doPost, JSON): register_academic, resend_license, renew_academic. Nothing else is public: commercial codes, manual approval and
 * queue repair are menu functions of the Sheet (onOpen) for its editors.
 *
 * Code: PHEASANT1.<key_id>.<payload_b64url>.<signature_b64url>; RSA-SHA256 PKCS#1 v1.5 over the ASCII text "PHEASANT1.<key_id>.<payload_b64url>";
 * verified offline by pheasant_nmr/licensing.py. The payload holds no name, email, address, group leader or group size.
 *
 * Script Properties (Project Settings; never in the Sheet, the code or GitHub; every editor of this Apps Script project can read them):
 *   SIGNING_KEY_ID          e.g. "pheasant-2026"; must be in licensing.PUBLIC_KEYS of the PheasantNMR release
 *   SIGNING_PRIVATE_KEY     the PKCS#8 PEM (-----BEGIN PRIVATE KEY-----)
 *   CONTACT_EMAIL           in the emails (licensing contact)
 *   TERMS_URL, PRIVACY_URL  in the emails
 *   TERMS_VERSION           the terms version written into new codes (the client's version is recorded with the registration)
 *   AUTO_ISSUE              "on" (default) or "off": off = every new registration waits for manual approval (menu)
 *   VALID_DAYS (365), RENEW_WINDOW_DAYS (30), RESEND_COOLDOWN_MIN (60), REGISTER_COOLDOWN_MIN (10), MAX_ATTEMPTS (6)   optional
 *
 * Email domain check (a review aid; it blocks no one): every registration gets email_domain, domain_category (academic / free_mail / other) and
 * matched_by. Academic = the Whitelist tab (research institutes outside .edu/.ac, e.g. mpg.de, nih.gov; editors add more), then the suffixes .edu,
 * .edu.xx, .ac.xx, then the world university list (Hipo university-domains-list, refreshed weekly into the hidden AcademicDomains tab; it covers
 * universities such as uni-heidelberg.de, tum.de, ethz.ch). A subdomain counts (ibc.sinica.edu.tw -> sinica.edu.tw). With AUTO_ISSUE on, a new
 * registration from an academic domain is issued automatically and any other waits for review (status review); with AUTO_ISSUE off every one waits.
 *
 * Setup and operation: README.md in this folder. Tests: tests/test_licensing.py runs this file in node with stand-ins for the Google services.
 */

var PRODUCT = 'PheasantNMR';
var KEY_PREFIX = 'PHEASANT1';
var SCHEMA_VERSION = 1;
var API_VERSION = 1;
var MAX_BODY = 16000;

var POSITIONS = ['Principal investigator / Faculty', 'Research scientist', 'Postdoctoral researcher', 'Graduate student', 'Undergraduate student',
  'Research assistant / Technician', 'Facility staff', 'Other'];
var GROUP_SIZES = ['1-5', '6-10', '11-30', '31+'];
var USES = ['Research', 'Teaching', 'Research and teaching'];
// field: [required for 'all' / 'group' / '' , max length]  (the same as pheasant_nmr/registration.py FIELDS)
var FIELDS = {
  name: ['all', 120], email: ['all', 200], position: ['all', 80], position_other: ['', 120],
  institution: ['all', 200], department: ['', 200], country: ['all', 80], address: ['', 400],
  webpage: ['all', 300], scope: ['all', 10],
  group_name: ['group', 200], leader_name: ['group', 120], leader_is_applicant: ['', 5], group_size: ['group', 10],
  use: ['all', 40], note: ['', 1000],
  agree_noncommercial: ['all', 5], agree_terms: ['all', 5], agree_privacy: ['all', 5]
};
var GROUP_ONLY = ['group_name', 'leader_name', 'leader_is_applicant', 'group_size'];

var HIPO_URL = 'https://raw.githubusercontent.com/Hipo/university-domains-list/master/world_universities_and_domains.json';
var MIN_UNIVERSITY_DOMAINS = 1000;                                       // a shorter download is taken as broken: the old list is kept
var FREE_MAIL = ['gmail.com', 'googlemail.com', 'outlook.com', 'hotmail.com', 'live.com', 'msn.com', 'yahoo.com', 'ymail.com', 'qq.com', 'foxmail.com',
  '163.com', '126.com', 'yeah.net', 'sina.com', 'sohu.com', 'aliyun.com', 'icloud.com', 'me.com', 'mac.com', 'proton.me', 'protonmail.com', 'aol.com',
  'gmx.de', 'gmx.net', 'web.de', 't-online.de', 'mail.ru', 'yandex.ru', 'naver.com', 'daum.net', 'hanmail.net', 'yahoo.co.jp', 'yahoo.com.tw', 'hinet.net',
  'zoho.com', 'mail.com'];
var SUFFIX_RULES = [/\.edu$/, /\.edu\.[a-z]{2}$/, /\.ac\.[a-z]{2}$/];
// research institutes whose addresses are neither .edu/.ac nor in the university list; written into a new Whitelist tab (editors keep it up to date)
var SEED_WHITELIST = [
  ['mpg.de', 'Max Planck Society (all institutes)'], ['helmholtz-munich.de', 'Helmholtz Munich'], ['fz-juelich.de', 'Forschungszentrum Juelich'],
  ['dkfz.de', 'German Cancer Research Center'], ['mdc-berlin.de', 'Max Delbrueck Center'], ['fmp-berlin.de', 'Leibniz-Forschungsinstitut fuer Molekulare Pharmakologie'],
  ['embl.org', 'EMBL'], ['embl.de', 'EMBL Heidelberg'], ['cnrs.fr', 'CNRS'], ['inserm.fr', 'INSERM'], ['cea.fr', 'CEA'], ['pasteur.fr', 'Institut Pasteur'],
  ['ibs.fr', 'Institut de Biologie Structurale'], ['csic.es', 'CSIC'], ['cnr.it', 'CNR'], ['nih.gov', 'NIH'], ['nist.gov', 'NIST'], ['anl.gov', 'Argonne'],
  ['ornl.gov', 'Oak Ridge'], ['lbl.gov', 'Berkeley Lab'], ['bnl.gov', 'Brookhaven'], ['pnnl.gov', 'PNNL'], ['nhmfl.gov', 'MagLab'],
  ['stjude.org', 'St. Jude'], ['hhmi.org', 'HHMI / Janelia'], ['scripps.edu', 'Scripps (also .edu)'], ['riken.jp', 'RIKEN'], ['nibb.ac.jp', 'NIBB (also .ac)'],
  ['a-star.edu.sg', 'A*STAR (also .edu.sg)'], ['csiro.au', 'CSIRO'], ['ist.ac.at', 'ISTA (also .ac)'], ['sinica.edu.tw', 'Academia Sinica (also .edu.tw)'],
  ['nhri.edu.tw', 'NHRI (also .edu.tw)'], ['nsrrc.org.tw', 'NSRRC']
];

var SHEETS = {
  Registrations: ['registration_id', 'request_id', 'op', 'subject_id', 'scope', 'name', 'email', 'position', 'position_other', 'institution', 'department',
    'country', 'address', 'webpage', 'group_name', 'leader_name', 'leader_is_applicant', 'group_size', 'use', 'note', 'terms_version', 'privacy_version',
    'agreed_at', 'created_at', 'updated_at', 'status', 'license_id', 'detail', 'email_domain', 'domain_category', 'matched_by'],
  Licenses: ['license_id', 'subject_id', 'license_type', 'institution', 'group_name', 'issued_at', 'not_before', 'expires_at', 'key_id', 'terms_version',
    'registration_id', 'code'],
  MailQueue: ['job_id', 'request_id', 'kind', 'email', 'registration_id', 'license_id', 'status', 'attempts', 'next_try_at', 'last_error', 'sent_at', 'created_at'],
  AdminLog: ['time', 'action', 'detail'],
  Whitelist: ['domain', 'note'],
  AcademicDomains: ['domain']
};

var MSG = {
  received: 'Your registration was received. PheasantNMR academic licenses are free; the license code is usually emailed within 24 hours. Because of a daily ' +
    'email limit, codes are sent in order when there are many requests: please do not register again. Please also check your spam folder. ' +
    'Every function keeps working while you wait.',
  resend: 'If this address has a registration, its license code will be sent to it again (please allow up to 24 hours and check your spam folder).',
  renew: 'Your renewal was received. The new license code is usually emailed within 24 hours (please check your spam folder). Every function keeps working.'
};

// ------------------------------------------------------------------ small helpers (pure)
function now_() { return (typeof __NOW__ !== 'undefined' && __NOW__) ? new Date(__NOW__) : new Date(); }      // __NOW__: the tests' clock only
function iso(d) { return d.toISOString().replace(/\.\d{3}Z$/, 'Z'); }
function addDaysIso(isoText, days) { return iso(new Date(new Date(isoText).getTime() + days * 86400000)); }
function truthy(v) { return v === true || ['1', 'true', 'yes', 'on'].indexOf(String(v).toLowerCase()) >= 0; }
function norm(t) { return String(t || '').toLowerCase().replace(/[\s.,;:'"()\-]+/g, ' ').trim(); }

/** text for a Sheet cell: never read as a formula */
function safe(v) {
  if (v === null || v === undefined) return '';
  if (typeof v === 'number' || typeof v === 'boolean') return v;
  var s = String(v);
  return /^[=+\-@\t\r]/.test(s) ? "'" + s : s;
}
function unsafe(v) { var s = String(v === null || v === undefined ? '' : v); return s.charAt(0) === "'" ? s.slice(1) : s; }

function emailDomain(email) { var m = String(email || '').trim().toLowerCase().match(/@([a-z0-9.\-]+)$/); return m ? m[1] : ''; }
function cleanDomain(d) { return String(d || '').trim().toLowerCase().replace(/^@/, '').replace(/^www\./, ''); }

/** the email's domain and every parent with at least two labels: ibc.sinica.edu.tw -> ibc.sinica.edu.tw, sinica.edu.tw, edu.tw */
function domainParents(d) { var p = d.split('.'), out = []; for (var i = 0; i < p.length - 1; i++) out.push(p.slice(i).join('.')); return out; }

/** -> {domain, category: academic | free_mail | other | unknown, by}; whitelist = list of domains, universities = lookup object {domain: true} */
function classifyDomain(email, whitelist, universities) {
  var d = emailDomain(email), i;
  if (!d) return {domain: '', category: 'unknown', by: ''};
  var ps = domainParents(d), wl = {};
  (whitelist || []).forEach(function (x) { x = cleanDomain(x); if (x) wl[x] = true; });
  for (i = 0; i < ps.length; i++) if (wl[ps[i]]) return {domain: d, category: 'academic', by: 'whitelist ' + ps[i]};
  if (FREE_MAIL.indexOf(d) >= 0) return {domain: d, category: 'free_mail', by: ''};
  for (i = 0; i < SUFFIX_RULES.length; i++) if (SUFFIX_RULES[i].test(d)) return {domain: d, category: 'academic', by: 'suffix ' + d.replace(/^.*?((\.edu|\.ac)(\.[a-z]{2})?)$/, '$1')};
  for (i = 0; i < ps.length; i++) if (universities && universities[ps[i]]) return {domain: d, category: 'academic', by: 'university list ' + ps[i]};
  return {domain: d, category: 'other', by: ''};
}

function maskEmail(e) { var p = String(e || '').split('@'); return p.length === 2 ? p[0].slice(0, 2) + '***@' + p[1] : '***'; }

/** the same checks as pheasant_nmr/registration.py clean_form -> {form, errors} */
function validateForm(input) {
  var f = {}, err = {}, k;
  input = input || {};
  for (k in FIELDS) {
    var v = input[k];
    f[k] = (typeof v === 'boolean') ? v : String(v === null || v === undefined ? '' : v).trim();
  }
  var scope = f.scope;
  if (scope !== 'personal' && scope !== 'group') err.scope = 'choose personal or research group use';
  if (scope !== 'group') GROUP_ONLY.forEach(function (g) { f[g] = ''; });
  else { f.leader_is_applicant = truthy(f.leader_is_applicant); if (f.leader_is_applicant) f.leader_name = f.name; }
  ['agree_noncommercial', 'agree_terms', 'agree_privacy'].forEach(function (a) { f[a] = truthy(f[a]); if (!f[a]) err[a] = 'required'; });
  for (k in FIELDS) {
    var val = f[k];
    if (typeof val === 'boolean') continue;
    if (val.length > FIELDS[k][1]) err[k] = 'at most ' + FIELDS[k][1] + ' characters';
    else if (!val && (FIELDS[k][0] === 'all' || (FIELDS[k][0] === 'group' && scope === 'group'))) { if (!err[k]) err[k] = 'required'; }
  }
  if (f.email && !/^[^@\s]{1,64}@[^@\s]+\.[^@\s.]{2,}$/.test(f.email)) err.email = 'not an email address';
  f.email = String(f.email).toLowerCase();
  if (f.webpage && !/^https?:\/\/[^\s\/$.?#][^\s]*\.[^\s]+$/i.test(f.webpage)) err.webpage = 'a web address starting with http:// or https://';
  if (f.position && POSITIONS.indexOf(f.position) < 0) err.position = 'choose from the list';
  if (f.position === 'Other' && !f.position_other) err.position_other = 'required for Other';
  if (f.position !== 'Other') f.position_other = '';
  if (scope === 'group' && f.group_size && GROUP_SIZES.indexOf(f.group_size) < 0) err.group_size = 'choose from the list';
  if (f.use && USES.indexOf(f.use) < 0) err.use = 'choose from the list';
  return {form: f, errors: err};
}

function b64url(bytes) { return Utilities.base64EncodeWebSafe(bytes).replace(/=+$/, ''); }

/** the private key as Utilities wants it: PKCS#8 PEM with line breaks. The Script Properties box is one line, so a pasted PEM often loses its line
 *  breaks (Google then says "Invalid argument: key"); they are put back here. A PKCS#1 key (BEGIN RSA PRIVATE KEY) is refused with a clear message. */
function normalizePem(pem) {
  var s = String(pem || '').replace(/\\n/g, '\n').trim();
  if (!s) throw new Error('SIGNING_PRIVATE_KEY is empty or missing (check the exact property name in Script Properties)');
  var label = (s.match(/-----\s*BEGIN ([A-Z0-9 ]+?)\s*-----/) || [])[1];
  if (label === 'RSA PRIVATE KEY') throw new Error('SIGNING_PRIVATE_KEY is PKCS#1 (BEGIN RSA PRIVATE KEY): paste the PKCS#8 file instead (BEGIN PRIVATE KEY)');
  if (label === 'ENCRYPTED PRIVATE KEY') throw new Error('SIGNING_PRIVATE_KEY has a passphrase (BEGIN ENCRYPTED PRIVATE KEY): use the PKCS#8 file without a passphrase');
  if (label && label !== 'PRIVATE KEY') throw new Error('SIGNING_PRIVATE_KEY holds a "' + label + '", not the private key (BEGIN PRIVATE KEY)');
  var body = s.replace(/-----\s*(BEGIN|END) [A-Z0-9 ]+?\s*-----/g, '').replace(/[^A-Za-z0-9+\/=]/g, '');   // the base64 part alone is accepted too
  if (body.length < 1200) throw new Error('SIGNING_PRIVATE_KEY looks cut off (' + body.length + ' base64 characters; a 2048-bit key has about 1620)');
  return '-----BEGIN PRIVATE KEY-----\n' + body.match(/.{1,64}/g).join('\n') + '\n-----END PRIVATE KEY-----\n';
}

/** the signed code of a payload object */
function signCode(payload, keyId, privatePem) {
  var p64 = b64url(Utilities.newBlob(JSON.stringify(payload)).getBytes());
  var input = KEY_PREFIX + '.' + keyId + '.' + p64;
  return input + '.' + b64url(Utilities.computeRsaSha256Signature(input, normalizePem(privatePem)));
}

/** menu: is the signing key usable? (signs a test text; shows no part of the key) */
function checkSigningKey() {
  var c = cfg_(), msg;
  try {
    if (!c.keyId) throw new Error('SIGNING_KEY_ID is not set');
    Utilities.computeRsaSha256Signature('PHEASANT key check', normalizePem(c.pem));
    msg = 'The signing key works (key id ' + c.keyId + ').';
  } catch (x) {
    var names = Object.keys(PropertiesService.getScriptProperties().getProperties() || {}).sort().join(', ');   // names only, never values
    msg = 'The signing key does not work: ' + String(x && x.message || x) + '\n\nScript Properties found: ' + names;
  }
  adminLog_('key check', msg);
  SpreadsheetApp.getUi().alert(msg);
}

/** the dates of a new license: issue = now + VALID_DAYS; renew while still valid = old expiry + VALID_DAYS; renew after expiry = now + VALID_DAYS */
function licenseDates(kind, nowIso, oldExpiresIso, validDays) {
  var exp = addDaysIso(nowIso, validDays);
  if (kind === 'renew' && oldExpiresIso && new Date(oldExpiresIso) > new Date(nowIso)) exp = addDaysIso(oldExpiresIso, validDays);
  return {issued_at: nowIso, not_before: nowIso, expires_at: exp};
}

function mailText(kind, v) {
  var head = {issue: 'Your PheasantNMR license code', renew: 'Your renewed PheasantNMR license code', resend: 'Your PheasantNMR license code (sent again)',
    commercial: 'Your PheasantNMR commercial license code'}[kind] || 'Your PheasantNMR license code';
  var lines = [
    'Dear ' + v.name + ',', '',
    (kind === 'resend' ? 'As requested, here is your PheasantNMR license code again.' : 'Thank you for registering PheasantNMR.'), '',
    'License: ' + v.kind + (v.institution ? ', ' + v.institution : '') + (v.group_name ? ', ' + v.group_name : ''),
    'Valid from ' + v.not_before.slice(0, 10) + ' to ' + v.expires_at.slice(0, 10) + ' (license ' + v.license_id + ')', '',
    'Your license code:', '', v.code, '',
    'To use it: in PheasantNMR click License (top bar) > "I have a license code" and paste the code, or import the attached file;',
    'on the command line: pheasant license activate CODE', '',
    'PheasantNMR works the same with or without a license code: the code records your registration. It is valid for one year; ' +
      'renewal is free from the same License window.',
    (v.scope === 'group' ? 'This is a research group license: members of the same group may use the same code on any number of computers.' :
      v.scope === 'personal' ? 'This is a personal license: you may use it on all your computers. For a whole group, please register a group license.' : ''),
    '', 'Terms: ' + (v.terms || '(link to be added)') + '   Privacy notice: ' + (v.privacy || '(link to be added)'),
    'Questions or commercial use: ' + (v.contact || '(contact to be added)'), '',
    'This email was sent because this address was entered in a PheasantNMR registration. Receiving it does not certify academic status.'
  ];
  return {subject: head, body: lines.filter(function (x, i, a) { return !(x === '' && a[i - 1] === ''); }).join('\n')};
}

// ------------------------------------------------------------------ the Sheet as tables
function book_() { return SpreadsheetApp.getActiveSpreadsheet(); }
var HEADER_OK_ = {};
/** a real Sheet refuses getRange outside its size: grow it first (the tests' stand-in has no size) */
function fit_(s, nRows, nCols) {
  if (!s.getMaxRows) return;
  if (s.getMaxRows() < nRows) s.insertRowsAfter(s.getMaxRows(), nRows - s.getMaxRows());
  if (s.getMaxColumns() < nCols) s.insertColumnsAfter(s.getMaxColumns(), nCols - s.getMaxColumns());
}
function sheet_(name) {
  var b = book_(), s = b.getSheetByName(name);
  if (!s) {
    s = b.insertSheet(name); s.appendRow(SHEETS[name]); s.setFrozenRows(1);
    if (name === 'Whitelist') SEED_WHITELIST.forEach(function (w) { s.appendRow(w); });
  } else if (!HEADER_OK_[name]) {                                      // a Sheet made by an older version: the new columns are added at the right
    var h = (s.getDataRange().getValues()[0] || []).map(String), want = SHEETS[name];
    if (h.length < want.length && want.slice(0, h.length).join('|') === h.join('|')) {
      fit_(s, 1, want.length);
      s.getRange(1, h.length + 1, 1, want.length - h.length).setValues([want.slice(h.length)]);
    }
  }
  HEADER_OK_[name] = true;
  return s;
}
/** the first column of a tab as domains (header skipped) */
function domainColumn_(name) {
  var v = sheet_(name).getDataRange().getValues(), out = [];
  for (var r = 1; r < v.length; r++) { var d = cleanDomain(v[r][0]); if (d && d.indexOf('.') > 0) out.push(d); }
  return out;
}
function domainCheck_(email) {
  var u = {};
  domainColumn_('AcademicDomains').forEach(function (d) { u[d] = true; });
  return classifyDomain(email, domainColumn_('Whitelist'), u);
}
/** rows as objects (with _row = the sheet row number) */
function rows_(name) {
  var v = sheet_(name).getDataRange().getValues(), h = v[0], out = [];
  for (var r = 1; r < v.length; r++) {
    var o = {_row: r + 1};
    for (var c = 0; c < h.length; c++) o[h[c]] = (typeof v[r][c] === 'number') ? v[r][c] : unsafe(v[r][c]);
    out.push(o);
  }
  return out;
}
function append_(name, obj) {
  sheet_(name).appendRow(SHEETS[name].map(function (h) { return safe(obj[h]); }));
}
function update_(name, row, obj) {
  var h = SHEETS[name], s = sheet_(name);
  var cur = s.getRange(row, 1, 1, h.length).getValues()[0];
  var next = h.map(function (k, i) { return (k in obj) ? safe(obj[k]) : cur[i]; });
  s.getRange(row, 1, 1, h.length).setValues([next]);
}
function adminLog_(action, detail) { append_('AdminLog', {time: iso(now_()), action: action, detail: detail}); }

function cfg_() {
  var p = PropertiesService.getScriptProperties().getProperties() || {};
  var n = function (k, d) { var x = parseInt(p[k], 10); return isNaN(x) ? d : x; };
  return {keyId: p.SIGNING_KEY_ID || '', pem: p.SIGNING_PRIVATE_KEY || '', contact: p.CONTACT_EMAIL || '', terms: p.TERMS_URL || '', privacy: p.PRIVACY_URL || '',
    termsVersion: p.TERMS_VERSION || 'DRAFT', autoIssue: (p.AUTO_ISSUE || 'on') !== 'off', validDays: n('VALID_DAYS', 365), window: n('RENEW_WINDOW_DAYS', 30),
    resendCooldown: n('RESEND_COOLDOWN_MIN', 60), registerCooldown: n('REGISTER_COOLDOWN_MIN', 10), maxAttempts: n('MAX_ATTEMPTS', 6)};
}

// ------------------------------------------------------------------ the public operations
function doGet() { return json_({ok: true, service: PRODUCT + ' registration', api: API_VERSION}); }

function doPost(e) {
  var body = (e && e.postData && e.postData.contents) || '';
  if (body.length > MAX_BODY) return json_({ok: false, message: 'request too large'});
  var req;
  try { req = JSON.parse(body); } catch (x) { return json_({ok: false, message: 'not JSON'}); }
  return json_(handle(req));
}

function json_(o) { return ContentService.createTextOutput(JSON.stringify(o)).setMimeType(ContentService.MimeType.JSON); }

/** one request -> the answer {ok, status, message[, errors]}; a repeated request_id gets the same answer and never a second record */
function handle(req) {
  if (!req || req.api !== API_VERSION) return {ok: false, message: 'unsupported client version: please update PheasantNMR'};
  var rid = String(req.request_id || '');
  if (!/^[0-9a-f\-]{16,64}$/i.test(rid)) return {ok: false, message: 'missing request id'};
  var lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    if (req.op === 'register_academic' || req.op === 'renew_academic') return register_(req, rid);
    if (req.op === 'resend_license') return resend_(req, rid);
    return {ok: false, message: 'unknown operation'};
  } catch (x) {
    adminLog_('error', req.op + ': ' + String(x && x.message || x).slice(0, 200));
    return {ok: false, retry: true, message: 'the service had a problem; please try again later'};
  } finally {
    lock.releaseLock();
  }
}

function latestLicense_(subjectId) {
  var best = null;
  rows_('Licenses').forEach(function (l) { if (l.subject_id === subjectId && (!best || l.expires_at > best.expires_at)) best = l; });
  return best;
}

function register_(req, rid) {
  var c = cfg_(), nowIso = iso(now_());
  var regs = rows_('Registrations');
  var msg = req.op === 'renew_academic' ? MSG.renew : MSG.received;
  for (var i = 0; i < regs.length; i++) if (regs[i].request_id === rid) return {ok: true, status: 'received', message: msg};
  var v = validateForm(req.data);
  if (Object.keys(v.errors).length) return {ok: false, message: 'please correct the form', errors: v.errors};
  var f = v.form, dom = domainCheck_(f.email);
  var row = {registration_id: Utilities.getUuid(), request_id: rid, op: req.op, scope: f.scope, terms_version: String(req.terms_version || ''),
    privacy_version: String(req.privacy_version || ''), agreed_at: nowIso, created_at: nowIso, updated_at: nowIso,
    email_domain: dom.domain, domain_category: dom.category, matched_by: dom.by};
  for (var k in FIELDS) if (k.indexOf('agree_') !== 0) row[k] = f[k];
  var recent = regs.filter(function (r) { return r.email === f.email && (new Date(nowIso) - new Date(r.created_at)) < c.registerCooldown * 60000; });
  if (recent.length) {                                                 // a second submission within minutes: kept, not acted on
    row.status = 'duplicate'; row.subject_id = recent[recent.length - 1].subject_id; row.detail = 'within cooldown';
    append_('Registrations', row);
    return {ok: true, status: 'received', message: msg};
  }
  // earlier registrations of this applicant email: the same scope, institution and group = the same subject; other details wait for a person
  var mine = regs.filter(function (r) { return r.email === f.email && r.subject_id && r.status !== 'rejected'; });
  var same = null, changed = null;
  mine.forEach(function (r) {
    if (r.scope === f.scope && norm(r.institution) === norm(f.institution) && norm(r.group_name) === norm(f.group_name)) same = r; else changed = r;
  });
  if (!same && changed) {
    row.status = 'review'; row.detail = 'email known with other details (subject ' + changed.subject_id + ')';
    append_('Registrations', row);
    return {ok: true, status: 'received', message: msg};
  }
  if (!same) {                                                         // a new subject: automatic only for an academic email domain
    var auto = c.autoIssue && dom.category === 'academic';
    row.subject_id = Utilities.getUuid();
    row.status = auto ? 'queued' : 'review';
    if (!c.autoIssue) row.detail = 'automatic issuing paused';
    else if (!auto) row.detail = 'email domain not recognized as academic (' + dom.category + '): please check the web page';
    append_('Registrations', row);
    if (auto) queue_('issue', rid, f.email, row.registration_id, '');
    return {ok: true, status: 'received', message: msg};
  }
  row.subject_id = same.subject_id;
  var waiting = mine.some(function (r) { return r.subject_id === same.subject_id && (r.status === 'queued' || r.status === 'review'); });
  var lic = latestLicense_(same.subject_id);
  if (waiting || !lic) {                                               // a code for this subject is still on its way: nothing new
    row.status = 'duplicate'; row.detail = 'a code is still queued';
    append_('Registrations', row);
    return {ok: true, status: 'received', message: msg};
  }
  var daysLeft = (new Date(lic.expires_at) - new Date(nowIso)) / 86400000;
  if (daysLeft > c.window) {                                           // too early to renew: the existing code again, no extension
    row.status = 'queued'; row.license_id = lic.license_id; row.detail = 'valid > ' + c.window + ' days: existing code resent';
    append_('Registrations', row);
    queue_('resend', rid, f.email, row.registration_id, lic.license_id);
  } else {
    row.status = c.autoIssue ? 'queued' : 'review';
    if (!c.autoIssue) row.detail = 'automatic issuing paused';
    append_('Registrations', row);
    if (c.autoIssue) queue_('renew', rid, f.email, row.registration_id, '');
  }
  return {ok: true, status: 'received', message: msg};
}

function resend_(req, rid) {
  var c = cfg_(), nowIso = iso(now_());
  var email = String((req.data || {}).email || '').trim().toLowerCase();
  var jobs = rows_('MailQueue');
  for (var i = 0; i < jobs.length; i++) if (jobs[i].request_id === rid) return {ok: true, status: 'received', message: MSG.resend};
  if (!/^[^@\s]{1,64}@[^@\s]+\.[^@\s.]{2,}$/.test(email)) return {ok: false, message: 'not an email address', errors: {email: 'not an email address'}};
  var cool = jobs.some(function (j) { return j.kind === 'resend' && j.email === email && (new Date(nowIso) - new Date(j.created_at)) < c.resendCooldown * 60000; });
  if (cool) return {ok: true, status: 'received', message: MSG.resend};
  var lic = null;
  rows_('Registrations').forEach(function (r) {
    if (r.email === email && r.subject_id && r.status !== 'rejected' && r.status !== 'review') {
      var l = latestLicense_(r.subject_id);
      if (l && (!lic || l.expires_at > lic.expires_at)) lic = l;
    }
  });
  if (lic) queue_('resend', rid, email, '', lic.license_id);
  return {ok: true, status: 'received', message: MSG.resend};          // the same answer whether or not the address is registered
}

function queue_(kind, rid, email, regId, licId) {
  var t = iso(now_());
  append_('MailQueue', {job_id: Utilities.getUuid(), request_id: rid, kind: kind, email: email, registration_id: regId, license_id: licId, status: 'pending',
    attempts: 0, next_try_at: t, last_error: '', sent_at: '', created_at: t});
}

// ------------------------------------------------------------------ the mail queue (time trigger, every 15 minutes)
function issue_(job, c) {
  var reg = null;
  rows_('Registrations').forEach(function (r) { if (r.registration_id === job.registration_id) reg = r; });
  if (!reg) throw new Error('registration not found');
  if (!c.pem || !c.keyId) throw new Error('signing key not set (Script Properties)');
  var nowIso = iso(now_());
  var old = job.kind === 'renew' ? latestLicense_(reg.subject_id) : null;
  if (old && old.issued_at >= reg.created_at) return old.license_id;   // already renewed since this request: send that code, never extend twice
  var d = licenseDates(job.kind, nowIso, old ? old.expires_at : '', c.validDays);
  var payload = {schema_version: SCHEMA_VERSION, product: PRODUCT, license_id: 'L-' + Utilities.getUuid(), subject_id: reg.subject_id,
    license_type: reg.scope === 'group' ? 'academic_group' : 'academic_personal', institution: reg.institution, group_name: reg.scope === 'group' ? reg.group_name : '',
    issued_at: d.issued_at, not_before: d.not_before, expires_at: d.expires_at, terms_version: c.termsVersion};
  var code = signCode(payload, c.keyId, c.pem);
  append_('Licenses', {license_id: payload.license_id, subject_id: reg.subject_id, license_type: payload.license_type, institution: payload.institution,
    group_name: payload.group_name, issued_at: d.issued_at, not_before: d.not_before, expires_at: d.expires_at, key_id: c.keyId, terms_version: c.termsVersion,
    registration_id: reg.registration_id, code: code});
  update_('MailQueue', job._row, {license_id: payload.license_id});      // kept before the mail: a retry sends this same code
  update_('Registrations', reg._row, {license_id: payload.license_id, updated_at: nowIso});
  return payload.license_id;
}

function send_(job, c) {
  var lic = null, reg = null;
  rows_('Licenses').forEach(function (l) { if (l.license_id === job.license_id) lic = l; });
  if (!lic) throw new Error('license not found');
  rows_('Registrations').forEach(function (r) { if (r.registration_id === (job.registration_id || lic.registration_id)) reg = r; });
  var scope = lic.license_type === 'academic_group' ? 'group' : lic.license_type === 'academic_personal' ? 'personal' : '';
  var kinds = {academic_personal: 'Academic, personal', academic_group: 'Academic, research group', commercial: 'Commercial'};
  var m = mailText(job.kind, {name: reg ? reg.name : 'colleague', kind: kinds[lic.license_type] || lic.license_type,
    institution: lic.institution, group_name: lic.group_name, not_before: lic.not_before, expires_at: lic.expires_at, license_id: lic.license_id, code: lic.code,
    scope: scope, terms: c.terms, privacy: c.privacy, contact: c.contact});
  var opts = {to: job.email, subject: m.subject, body: m.body, name: PRODUCT,
    attachments: [Utilities.newBlob(lic.code + '\n', 'text/plain', PRODUCT + '.pheasant-license')]};
  if (c.contact) opts.replyTo = c.contact;
  MailApp.sendEmail(opts);
}

/** the 15-minute trigger: pending jobs whose retry time has come; now = true (menu): every pending job at once, and failed ones get another try */
function processQueue(now) {
  var force = now === true;                                             // a time trigger passes an event object, never true
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(30000)) return;
  try {
    var c = cfg_(), nowIso = iso(now_()), quota = MailApp.getRemainingDailyQuota();
    var jobs = rows_('MailQueue').filter(function (j) { return (j.status === 'pending' && (force || j.next_try_at <= nowIso)) || (force && j.status === 'failed'); })
      .sort(function (a, b) { return a.created_at < b.created_at ? -1 : 1; });
    for (var i = 0; i < jobs.length && quota > 0; i++) {
      var j = jobs[i];
      try {
        if (!j.license_id && (j.kind === 'issue' || j.kind === 'renew')) j.license_id = issue_(j, c);      // issued only now, just before sending
        send_(j, c);
        quota -= 1;
        update_('MailQueue', j._row, {status: 'sent', sent_at: iso(now_()), attempts: Number(j.attempts || 0) + 1, last_error: ''});
        if (j.registration_id) {
          rows_('Registrations').forEach(function (r) {
            if (r.registration_id === j.registration_id) update_('Registrations', r._row, {status: j.kind === 'resend' ? 'resent' : 'issued', updated_at: iso(now_())});
          });
        }
      } catch (x) {
        var n = Number(j.attempts || 0) + 1, err = String(x && x.message || x).slice(0, 200);
        if (/quota|limit/i.test(err)) { update_('MailQueue', j._row, {license_id: j.license_id || '', last_error: err}); break; }   // stays pending
        update_('MailQueue', j._row, {attempts: n, last_error: err, status: n >= c.maxAttempts ? 'failed' : 'pending',
          next_try_at: addDaysIso(nowIso, Math.min(1, (15 * Math.pow(2, n)) / 1440))});
        if (n >= c.maxAttempts) adminLog_('mail failed', j.job_id + ' ' + maskEmail(j.email) + ': ' + err);
      }
    }
  } finally {
    lock.releaseLock();
  }
}

// ------------------------------------------------------------------ the world university list (weekly trigger and menu)
/** the Hipo university-domains-list into the AcademicDomains tab; a failed or short download keeps the old list -> the number of domains (0 = failed) */
function refreshAcademicDomains() {
  try {
    var r = UrlFetchApp.fetch(HIPO_URL, {muteHttpExceptions: true});
    if (r.getResponseCode() !== 200) throw new Error('HTTP ' + r.getResponseCode());
    var seen = {}, out = [];
    JSON.parse(r.getContentText()).forEach(function (u) {
      (u.domains || []).forEach(function (d) {
        d = cleanDomain(d);
        if (d && d.indexOf('.') > 0 && /^[a-z0-9.\-]+$/.test(d) && FREE_MAIL.indexOf(d) < 0 && !seen[d]) { seen[d] = true; out.push([d]); }
      });
    });
    if (out.length < MIN_UNIVERSITY_DOMAINS) throw new Error('only ' + out.length + ' domains');
    var s = sheet_('AcademicDomains');
    s.clearContents();
    fit_(s, out.length + 1, 1);
    s.getRange(1, 1, out.length + 1, 1).setValues([SHEETS.AcademicDomains].concat(out));
    adminLog_('university domains', out.length + ' domains');
    return out.length;
  } catch (x) {
    adminLog_('error', 'university domain list not refreshed (the old list is kept): ' + String(x && x.message || x).slice(0, 200));
    return 0;
  }
}

/** menu: fill email_domain / domain_category / matched_by of rows that have none (registrations from before this version) */
function checkDomains() {
  var n = 0;
  rows_('Registrations').forEach(function (r) {
    if (r.email && !r.domain_category) {
      var d = domainCheck_(r.email);
      update_('Registrations', r._row, {email_domain: d.domain, domain_category: d.category, matched_by: d.by}); n++;
    }
  });
  return n;
}
function refreshAcademicDomainsMenu() {
  var n = refreshAcademicDomains();
  SpreadsheetApp.getUi().alert(n ? n + ' university domains loaded.' : 'Not refreshed (see AdminLog); the old list is kept.');
}

// ------------------------------------------------------------------ menu functions (editors of the Sheet)
function processQueueNow() {
  processQueue(true);
  var left = rows_('MailQueue').filter(function (j) { return j.status !== 'sent'; });
  var ui = SpreadsheetApp.getUi();
  if (!left.length) { ui.alert('All mail is sent.'); return; }
  ui.alert(left.length + ' mail job(s) not sent. Last error: ' + (left[left.length - 1].last_error || '(none: daily quota?)') + '\nRemaining quota today: ' + MailApp.getRemainingDailyQuota());
}

function retryFailed() {
  var n = 0;
  rows_('MailQueue').forEach(function (j) { if (j.status === 'failed') { update_('MailQueue', j._row, {status: 'pending', attempts: 0, next_try_at: iso(now_())}); n++; } });
  adminLog_('retry failed', n + ' jobs');
  return n;
}

/** approve the registration in the selected row of Registrations (status review): queue its code (a renewal when the subject has a code) */
function approveSelected() {
  var s = SpreadsheetApp.getActiveSheet();
  if (s.getName() !== 'Registrations') { SpreadsheetApp.getUi().alert('Select a row of the Registrations tab.'); return; }
  approveRow(s.getActiveCell().getRow());
}
function approveRow(row) {
  var reg = null;
  rows_('Registrations').forEach(function (r) { if (r._row === row) reg = r; });
  if (!reg || reg.status !== 'review') throw new Error('not a registration waiting for review');
  var subj = reg.subject_id || Utilities.getUuid();
  var has = reg.subject_id ? latestLicense_(reg.subject_id) : null;
  update_('Registrations', row, {subject_id: subj, status: 'queued', updated_at: iso(now_()), detail: 'approved'});
  queue_(has ? 'renew' : 'issue', reg.request_id, reg.email, reg.registration_id, '');
  adminLog_('approved', reg.registration_id);
}

/** a commercial code (manual; never through the public API) */
function issueCommercial(email, institution, expiresDate, note) {
  var c = cfg_(), nowIso = iso(now_());
  if (!c.pem || !c.keyId) throw new Error('signing key not set (Script Properties)');
  var reg = {registration_id: Utilities.getUuid(), request_id: Utilities.getUuid(), op: 'commercial', subject_id: Utilities.getUuid(), scope: 'commercial',
    name: institution, email: String(email).toLowerCase(), institution: institution, created_at: nowIso, updated_at: nowIso, status: 'queued', detail: note || ''};
  append_('Registrations', reg);
  var exp = iso(new Date(expiresDate + 'T23:59:59Z'));
  var payload = {schema_version: SCHEMA_VERSION, product: PRODUCT, license_id: 'L-' + Utilities.getUuid(), subject_id: reg.subject_id, license_type: 'commercial',
    institution: institution, group_name: '', issued_at: nowIso, not_before: nowIso, expires_at: exp, terms_version: c.termsVersion};
  var code = signCode(payload, c.keyId, c.pem);
  append_('Licenses', {license_id: payload.license_id, subject_id: reg.subject_id, license_type: 'commercial', institution: institution, group_name: '',
    issued_at: nowIso, not_before: nowIso, expires_at: exp, key_id: c.keyId, terms_version: c.termsVersion, registration_id: reg.registration_id, code: code});
  queue_('commercial', reg.request_id, reg.email, reg.registration_id, payload.license_id);
  adminLog_('commercial issued', payload.license_id + ' ' + institution);
  return payload.license_id;
}
function issueCommercialPrompt() {
  var ui = SpreadsheetApp.getUi();
  var e = ui.prompt('Commercial license', 'Email of the contact:', ui.ButtonSet.OK_CANCEL); if (e.getSelectedButton() !== ui.Button.OK) return;
  var i = ui.prompt('Commercial license', 'Company / institution:', ui.ButtonSet.OK_CANCEL); if (i.getSelectedButton() !== ui.Button.OK) return;
  var d = ui.prompt('Commercial license', 'Valid until (YYYY-MM-DD, as in the written agreement):', ui.ButtonSet.OK_CANCEL); if (d.getSelectedButton() !== ui.Button.OK) return;
  ui.alert('Queued: ' + issueCommercial(e.getResponseText().trim(), i.getResponseText().trim(), d.getResponseText().trim(), 'menu'));
}

function toggleAutoIssue() {
  var p = PropertiesService.getScriptProperties(), on = (p.getProperty('AUTO_ISSUE') || 'on') !== 'off';
  p.setProperty('AUTO_ISSUE', on ? 'off' : 'on');
  adminLog_('auto issue', on ? 'paused' : 'resumed');
  SpreadsheetApp.getUi().alert('Automatic issuing is now ' + (on ? 'PAUSED (new registrations wait in Registrations, status review)' : 'ON'));
}

function setup() {
  Object.keys(SHEETS).forEach(sheet_);
  var a = book_().getSheetByName('AcademicDomains'); if (a.hideSheet) a.hideSheet();
  ScriptApp.getProjectTriggers().forEach(function (t) {
    if (['processQueue', 'refreshAcademicDomains'].indexOf(t.getHandlerFunction()) >= 0) ScriptApp.deleteTrigger(t);
  });
  ScriptApp.newTrigger('processQueue').timeBased().everyMinutes(15).create();
  ScriptApp.newTrigger('refreshAcademicDomains').timeBased().everyWeeks(1).onWeekDay(ScriptApp.WeekDay.MONDAY).atHour(3).create();
  adminLog_('setup', 'sheets, the 15-minute mail trigger and the weekly university list');
  refreshAcademicDomains();
  checkDomains();
}

function onOpen() {
  SpreadsheetApp.getUi().createMenu('PheasantNMR')
    .addItem('Process the mail queue now', 'processQueueNow')
    .addItem('Retry failed mail', 'retryFailed')
    .addItem('Approve selected registration (review)', 'approveSelected')
    .addItem('Issue a commercial license...', 'issueCommercialPrompt')
    .addItem('Pause / resume automatic issuing', 'toggleAutoIssue')
    .addItem('Refresh the university domain list now', 'refreshAcademicDomainsMenu')
    .addItem('Check the signing key', 'checkSigningKey')
    .addSeparator()
    .addItem('Setup (sheets, trigger)', 'setup')
    .addToUi();
}

if (typeof module !== 'undefined') module.exports = {validateForm: validateForm, signCode: signCode, licenseDates: licenseDates, mailText: mailText, safe: safe,
  handle: handle, processQueue: processQueue, processQueueNow: processQueueNow, approveRow: approveRow, issueCommercial: issueCommercial, retryFailed: retryFailed, rows_: rows_,
  classifyDomain: classifyDomain, normalizePem: normalizePem, refreshAcademicDomains: refreshAcademicDomains, checkDomains: checkDomains};
