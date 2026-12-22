# PheasantNMR registration service (Apps Script web app + private Google Sheet)

Rebuilt 2026-12-14. **Registration is voluntary. No license state limits any function of PheasantNMR** (pages, CLI, calculations, exports).
The service records voluntary academic registrations and emails a signed license code valid for 365 days; renewal is free.

| Part | Where |
|---|---|
| Service code | `tools/license_server/Code.gs` (this folder) |
| PheasantNMR side | `pheasant_nmr/licensing.py` (code format, offline check, reminders), `pheasant_nmr/registration.py` (form, service address, requests) |
| Page | License button (top bar): status, registration form, paste / import code, resend, renewal, remove |
| CLI | `pheasant license show / activate CODE / import FILE / remove / release-check` |
| Tests | `tests/test_licensing.py` (runs `Code.gs` in node with stand-ins for Google; Python verifies its codes) |
| Test keys | `tools/license_test_keys.py` |

Nothing here contacts anything at PheasantNMR start-up. The server talks to the service only when a person sends a registration, resend or renewal.

## 1. Signing key (author, once; then on rotation)

Make the production key on your own computer, never on a shared machine:

```bash
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out pheasant-2026_private.pem
openssl pkey -in pheasant-2026_private.pem -pubout -out pheasant-2026_public.pem
```

- Choose a **key_id**, e.g. `pheasant-2026` (letters, digits, `-`; not starting with `test-`).
- **Public key**: put `{"pheasant-2026": "<the PEM text>"}` into `PUBLIC_KEYS` of `pheasant_nmr/licensing.py`. It is public.
- **Private key**: Script Properties only (section 3). Keep an encrypted offline backup, for example an encrypted USB drive in a safe and a password manager entry. Then delete the working copy.
- The private key must never go into git, an installer, the page, the Sheet, an email or a log.
- **Every editor of the Apps Script project can read Script Properties.** Keep the project's editor list to the people who may sign codes.
- **Rotation** (a new key each few years, or at once if the private key may have leaked):
  1. Make a new pair with a new key_id.
  2. Add the new public key to `PUBLIC_KEYS` and keep the old one there. Release that PheasantNMR version.
  3. Then set `SIGNING_KEY_ID` and `SIGNING_PRIVATE_KEY` to the new pair.
  4. Remove the old public key in a release after the last code it signed has expired, at most 365 days later.
  5. If a key leaked, also remove it at once and ask registered people to renew. There is no live revocation, because the program never goes online to check.
- **Test keys** come from `tools/license_test_keys.py new DIR`. Their key_ids start with `test-`. They are never in `PUBLIC_KEYS`, so a release rejects test codes. Development uses `PHEASANT_LICENSE_TEST_KEYS=DIR/test_keys.json`.

## 2. Google Sheet

1. With the Google account that will send the emails (free accounts send about 100 recipients a day), create an empty Google Sheet, e.g. "PheasantNMR registrations".
2. Do **not** share it publicly. Share it only with the people who run the service.
3. The tabs are created by `setup` (section 3):

| Tab | Content |
|---|---|
| Registrations | Every request with all form fields and the agreed terms / privacy versions. `status`: queued, issued, resent, review (waits for a person), duplicate, rejected. Also `subject_id` (the person or group, kept across renewals), `license_id`, and the email domain check: `email_domain`, `domain_category` (academic / free_mail / other), `matched_by` (e.g. `suffix .edu.tw`, `whitelist mpg.de`, `university list uni-heidelberg.de`). |
| Licenses | One row per code: type, institution, group, dates, key_id, terms version, the code |
| MailQueue | Mail jobs (issue, renew, resend, commercial): status pending / sent / failed, attempts, next try, last error |
| AdminLog | Setup, approvals, retries, commercial codes, failures, university list refreshes. Emails are masked. Codes and request bodies are not logged. |
| Whitelist | Academic domains that are neither `.edu` / `.ac` nor in the university list: research institutes such as `mpg.de` (Max Planck), `nih.gov`, `embl.org`, `cnrs.fr`, `riken.jp`. Starts with about 35 entries; add a row (domain, note) for any other institute. A subdomain counts (`biochem.mpg.de` matches `mpg.de`). |
| AcademicDomains | Hidden. The world university list ([Hipo university-domains-list](https://github.com/Hipo/university-domains-list), about 10,000 domains), refreshed every Monday. It covers universities outside the `.edu` / `.ac` systems, e.g. `uni-heidelberg.de`, `tum.de`, `ethz.ch`, `u-tokyo.ac.jp`. A failed or short download keeps the old list. |

**Email domain check** (a help for review; it blocks no one). In this order: Whitelist; the suffixes `.edu`, `.edu.xx`, `.ac.xx` (`.edu.tw`, `.ac.uk`, `.ac.jp`, …); the university list. Free mail (gmail, outlook, qq, 163, gmx, web.de, naver, …) is `free_mail`; anything else is `other`. With `AUTO_ISSUE` on, a new registration from an academic domain gets its code automatically and every other one waits for review (`detail` says why): check the web page in the form, then approve it. Renewals of an approved subject do not depend on the domain.

Text that starts with `= + - @` is stored with a leading `'`, so the Sheet never runs it as a formula.

## 3. Apps Script

1. In the Sheet: Extensions > Apps Script. Replace the default code with `Code.gs`.
2. Project Settings > Script Properties:

| Property | Value |
|---|---|
| `SIGNING_KEY_ID` | e.g. `pheasant-2026` (the same as in `PUBLIC_KEYS`) |
| `SIGNING_PRIVATE_KEY` | the PKCS#8 PEM (`-----BEGIN PRIVATE KEY-----` …). The box is one line: lost line breaks are put back, and the base64 part alone (without the BEGIN / END lines) is accepted. Menu **Check the signing key** says whether it works, without showing it. |
| `CONTACT_EMAIL` | the licensing contact (also used as Reply-To) |
| `TERMS_URL`, `PRIVACY_URL` | the public pages of the terms and the privacy notice |
| `TERMS_VERSION` | e.g. `2026-1`; written into new codes |
| `AUTO_ISSUE` | `on` (default: new registrations from academic email domains are issued automatically, the others wait for review) or `off` (every new registration waits in Registrations, status review) |
| optional | `VALID_DAYS` 365, `RENEW_WINDOW_DAYS` 30, `RESEND_COOLDOWN_MIN` 60, `REGISTER_COOLDOWN_MIN` 10, `MAX_ATTEMPTS` 6 |

3. Run `setup` once from the editor and accept the permissions (Sheets, sending email, triggers, connecting to an external service for the university list). It creates the tabs, a trigger that runs `processQueue` every 15 minutes and a weekly trigger for the university list, loads the list, and fills the domain columns of earlier registrations. Running `setup` again is safe: an older Registrations tab gets the new columns at the right and the triggers are not doubled.
4. Deploy > New deployment > Web app:
   - Execute as **Me**.
   - Who has access: **Anyone**. People do not need a Google account; PheasantNMR posts to the address.
   After a change of `Code.gs`: Deploy > **Manage deployments** > edit (pencil) > Version: **New version** > Deploy. The URL stays the same (a *New deployment* would give a new URL).
5. Copy the web app URL (`https://script.google.com/macros/s/…/exec`). Put it into `SERVICE_URL` of `pheasant_nmr/registration.py`.
6. Reload the Sheet. The menu **PheasantNMR** appears with:
   - Process the mail queue now (every pending job at once, also failed ones; the 15-minute trigger waits for each job's retry time)
   - Retry failed mail
   - Approve selected registration
   - Issue a commercial license…
   - Pause / resume automatic issuing
   - Refresh the university domain list now
   - Check the signing key
   - Setup

## 4. How requests are handled

- **register_academic**: the form is checked again (the same rules as the page).
  - The same `request_id` gets the same answer and is never stored twice. A second form from the same email within 10 minutes is kept but not acted on.
  - **A new email** creates a new subject. An academic email domain queues an issue job (with `AUTO_ISSUE` on); any other domain waits for review.
  - **A known email with the same scope, institution and group**:
    - more than 30 days left: the existing code is sent again, with no extension;
    - 30 days or less, or expired: a renewal is queued.
  - **A known email with other details** (another institution, group or scope) becomes status `review`, with no job. A person approves it from the menu. Nobody can change a record just by knowing its email.
- **renew_academic**: the same as register; the matching decides between renewal and resend.
- **resend_license**: the latest code of that email is queued again, to the email on record only.
  - The answer is the same whether or not the email is registered.
  - 60-minute cooldown per email.
  - The period is never extended.
- **Mail queue** (every 15 min):
  1. Read the real remaining quota (`MailApp.getRemainingDailyQuota`).
  2. Sign the code just before sending.
  3. Store it.
  4. Send it, with the code attached as `PheasantNMR.pheasant-license`.
  5. Mark the job sent.

  If quota runs out, jobs simply wait. A retry always sends the same stored code. After `MAX_ATTEMPTS` a job is marked `failed`; use "Retry failed mail" after checking the error.
- **Dates**:
  - a new code runs from now for 365 days;
  - a renewal within 30 days of expiry runs to old expiry + 365 days;
  - a renewal after expiry runs from now for 365 days;
  - a second renewal request never extends twice.
- **Commercial codes**: menu only, after a written agreement. The expiry is the date of the agreement.

## 5. Email text

`mailText` in `Code.gs` builds the emails: subject, greeting, license type, institution and group, dates, the code, how to activate it, the voluntary-registration note, the personal/group sentence, terms, privacy notice and contact.

The last line says that receiving the email does not certify academic status. Edit the wording there; the tests check only that the code, the dates and the group sentence are present.

## 6. Moving the service later

The address is set in one place: `registration.SERVICE_URL`. The environment variable `PHEASANT_REGISTRATION_URL` overrides it for tests.

- Only https addresses, or this computer for tests, ever receive form data.
- Moving the service (another Google account, or a server of the institute) means a new address in the next release. Old releases keep working; only their registration button would point to the old service.
- A signed remote service setting, so the address could change without a release, is planned for a later version (phase 2). It is not built.

## 7. Before a release

```bash
pheasant license release-check
```

It lists the settings still open and exits 1 until they are set:

- the production public key;
- the contact email;
- the terms and privacy URLs and versions;
- the copyright holder;
- the service URL.

A release must not ship with placeholders, test keys or a test service.

## 8. Statistics: what they mean

Registrations give a conservative record of voluntary adoption.

**Can be counted:**
- requests;
- distinct personal and group subjects;
- valid personal and group codes;
- renewals per year;
- countries and institutions;
- group-size ranges.

**Cannot be counted:**
- active users;
- installations;
- frequency of use;
- users online at the same time;
- all adopters.

Do not add up group sizes as "users": not every group member uses the program.
