"""Only the Pheasant page may talk to the server: foreign Origin / Host and cross-site POSTs are refused, ordinary clients still work."""
import http.client
import json
import os
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from pheasant_nmr import phaser


@pytest.fixture()
def server(tmp_path):
    state = SimpleNamespace(allow_browse=True)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), phaser.make_handler(state, b"<html>page</html>"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1], tmp_path, state
    httpd.shutdown()
    httpd.server_close()


def call(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def mk(port, tmp, name, headers):
    return call(port, "POST", "/api/mkdir", json.dumps(dict(parent=str(tmp), name=name)), headers)


def test_page_requests_pass(server):
    port, tmp, _ = server
    same = {"Origin": "http://127.0.0.1:%d" % port, "Content-Type": "application/json", "Sec-Fetch-Site": "same-origin"}
    assert mk(port, tmp, "a", same)[0] == 200 and os.path.isdir(tmp / "a")
    assert call(port, "GET", "/", headers={"Host": "localhost:%d" % port})[0] == 200
    assert call(port, "GET", "/", headers={"Host": "[::1]:%d" % port})[0] == 200


def test_clients_without_browser_headers_pass(server):
    port, tmp, _ = server
    assert mk(port, tmp, "b", {})[0] == 200 and os.path.isdir(tmp / "b")
    assert mk(port, tmp, "c", {"Content-Type": "text/plain"})[0] == 200


def test_foreign_origin_refused(server):
    port, tmp, _ = server
    for h in ({"Origin": "http://evil.example", "Content-Type": "text/plain"},
              {"Origin": "http://evil.example", "Content-Type": "application/json"},
              {"Origin": "null", "Content-Type": "application/json"},
              {"Origin": "http://127.0.0.1:1", "Content-Type": "application/json"},
              {"Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"},
              {"Sec-Fetch-Site": "same-site", "Content-Type": "application/json"}):
        assert mk(port, tmp, "evil", h)[0] == 403, h
    assert not os.path.exists(tmp / "evil")


def test_same_origin_browser_post_needs_json(server):
    port, tmp, _ = server
    h = {"Origin": "http://127.0.0.1:%d" % port, "Content-Type": "text/plain", "Sec-Fetch-Site": "same-origin"}
    assert mk(port, tmp, "d", h)[0] == 403


def test_picture_upload_is_not_json_but_same_origin(server):
    port, tmp, _ = server
    same = {"Origin": "http://127.0.0.1:%d" % port, "Sec-Fetch-Site": "same-origin", "Content-Type": "application/octet-stream"}
    assert call(port, "POST", "/api/export/save?name=x.png", b"abc", same)[0] != 403          # reaches the route (it may answer an error of its own: no project)
    assert call(port, "POST", "/api/export/save?name=x.png", b"abc", dict(same, Origin="http://evil.example"))[0] == 403


def test_foreign_host_refused_on_every_request(server):
    port, tmp, _ = server
    assert call(port, "GET", "/", headers={"Host": "evil.example:%d" % port})[0] == 403
    assert call(port, "GET", "/api/busy", headers={"Host": "evil.example"})[0] == 403
    assert call(port, "POST", "/api/mkdir", json.dumps(dict(parent=str(tmp), name="x")), {"Host": "evil.example:%d" % port})[0] == 403
    assert not os.path.exists(tmp / "x")


def test_listening_beyond_this_computer_does_not_check_host(server):
    port, tmp, state = server
    state.allow_browse = False                  # the server was started with a non-local --host
    assert call(port, "GET", "/", headers={"Host": "lab-pc.example:%d" % port})[0] == 200
    assert mk(port, tmp, "e", {"Origin": "http://evil.example", "Content-Type": "application/json", "Host": "lab-pc.example:%d" % port})[0] == 403


def test_pages_cannot_be_framed(server):
    port, tmp, _ = server
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/")
    r = c.getresponse()
    r.read()
    assert r.getheader("X-Frame-Options") == "DENY" and "frame-ancestors 'none'" in r.getheader("Content-Security-Policy") and r.getheader("X-Content-Type-Options") == "nosniff"


@pytest.fixture()
def keyed(tmp_path):
    state = SimpleNamespace(allow_browse=True, token="s3cret-key")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), phaser.make_handler(state, b"<html>page</html>"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1], tmp_path
    httpd.shutdown()
    httpd.server_close()


def test_with_a_key_nothing_works_without_it(keyed):
    port, tmp = keyed
    assert call(port, "GET", "/")[0] == 401
    assert call(port, "GET", "/api/busy")[0] == 401
    assert call(port, "GET", "/?token=wrong")[0] == 401
    assert mk(port, tmp, "nokey", {})[0] == 401 and not os.path.exists(tmp / "nokey")
    assert mk(port, tmp, "nokey", {"Cookie": "pheasant_token=wrong"})[0] == 401


def test_the_key_in_the_address_becomes_a_cookie(keyed):
    port, tmp = keyed
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/?token=s3cret-key")
    r = c.getresponse()
    r.read()
    assert r.status == 302 and r.getheader("Location") == "/"
    ck = r.getheader("Set-Cookie")
    assert "pheasant_token=s3cret-key" in ck and "HttpOnly" in ck and "SameSite=Strict" in ck
    assert call(port, "GET", "/", headers={"Cookie": "pheasant_token=s3cret-key"})[0] == 200
    assert mk(port, tmp, "withkey", {"Cookie": "pheasant_token=s3cret-key"})[0] == 200 and os.path.isdir(tmp / "withkey")
    assert mk(port, tmp, "withhdr", {"X-Pheasant-Token": "s3cret-key"})[0] == 200
    assert mk(port, tmp, "key+evil", {"Cookie": "pheasant_token=s3cret-key", "Origin": "http://evil.example", "Content-Type": "application/json"})[0] == 403


def test_only_the_scripts_of_the_page_may_run(server):
    port, tmp, _ = server
    seen = []
    for _i in range(2):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/")
        r = c.getresponse()
        r.read()
        csp = r.getheader("Content-Security-Policy")
        assert "script-src 'nonce-" in csp and "unsafe-inline" not in csp and "object-src 'none'" in csp
        seen.append(csp.split("'nonce-")[1].split("'")[0])
    assert seen[0] != seen[1]                       # a new number for every answer
