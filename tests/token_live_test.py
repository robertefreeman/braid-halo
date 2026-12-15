#!/usr/bin/env python3
"""Token-handling test against a THROWAWAY braid-halo container (real Rust API, token stored in braid.toml, not env).
Usage: test_token_live.py BASE_URL      (never run against production: it sets and clears the API token)"""
import json, sys, urllib.request, urllib.error

BASE = sys.argv[1].rstrip("/")
res = []
def check(n, ok, extra=""):
    res.append(ok); print(("PASS " if ok else "FAIL ") + n + (f"  [{extra}]" if extra and not ok else ""))

def call(method, path, body=None, tok=None):
    h = {"Content-Type": "application/json"}
    if tok: h["Authorization"] = "Bearer " + tok
    r = urllib.request.Request(BASE + path, method=method, headers=h, data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(r, timeout=8) as x: raw = x.read(); return x.status, raw.decode()
    except urllib.error.HTTPError as e: return e.code, e.read().decode()

def status(tok=None):
    c, raw = call("GET", "/v1/admin/status", tok=tok); return c, raw, (json.loads(raw) if c == 200 else None)

SECRET = "tok-" + "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6"
SECRET2 = "tok-" + "ffeeddccbbaa99887766554433221100"

c, raw, st = status()
check("starts with auth off", c == 200 and st["auth"]["enabled"] is False and st["auth"]["file_token_set"] is False, f"{c} {st and st['auth']}")
check("status exposes api_token only as null", st["config"]["server"]["api_token"] is None)

# set a token through the API (auth is off so no header needed)
cfg = st["config"]; cfg["server"]["api_token"] = SECRET
c, raw = call("PUT", "/v1/admin/config", cfg)
check("PUT with a token succeeds", c == 200, f"{c} {raw[:120]}")
check("PUT response does not echo the token", SECRET not in raw)

c, _ = call("GET", "/v1/admin/status")[0], None
check("auth now enforced (401 without token)", c == 401, str(c))
c, raw, st = status(SECRET)
check("status with token works", c == 200)
check("TOKEN NOT IN STATUS BODY", SECRET not in raw)
check("status says token is set in file", st["auth"]["enabled"] is True and st["auth"]["file_token_set"] is True and st["auth"]["managed_by_env"] is False, str(st["auth"]))
check("status config.server.api_token is null", st["config"]["server"]["api_token"] is None)
c, raw = call("GET", "/v1/admin/config", tok=SECRET)
check("GET /v1/admin/config has no token either", c == 200 and SECRET not in raw and json.loads(raw)["server"]["api_token"] is None)

# keep: round-trip the redacted config exactly as the new UI does (api_token null)
cfg = st["config"]; cfg["scheduler"]["max_queued_jobs"] = 21
c, raw = call("PUT", "/v1/admin/config", cfg, tok=SECRET)
check("PUT with api_token null succeeds", c == 200, f"{c} {raw[:120]}")
check("null keeps the stored token (still 200 with it)", status(SECRET)[0] == 200 and status("wrong")[0] == 401)
check("other setting saved", status(SECRET)[2]["config"]["scheduler"]["max_queued_jobs"] == 21)

# omitted key behaves like null
cfg = status(SECRET)[2]["config"]; del cfg["server"]["api_token"]; cfg["scheduler"]["max_queued_jobs"] = 22
c, raw = call("PUT", "/v1/admin/config", cfg, tok=SECRET)
check("PUT with api_token omitted keeps the token", c == 200 and status(SECRET)[0] == 200)

# replace
cfg = status(SECRET)[2]["config"]; cfg["server"]["api_token"] = SECRET2
c, raw = call("PUT", "/v1/admin/config", cfg, tok=SECRET)
check("replace token: PUT ok, response clean", c == 200 and SECRET2 not in raw)
check("old token rejected, new token accepted", status(SECRET)[0] == 401 and status(SECRET2)[0] == 200)

# blank string clears; whitespace-only also clears
cfg = status(SECRET2)[2]["config"]; cfg["server"]["api_token"] = "   "
c, raw = call("PUT", "/v1/admin/config", cfg, tok=SECRET2)
check("blank token clears auth", c == 200 and status()[0] == 200 and status()[2]["auth"]["enabled"] is False and status()[2]["auth"]["file_token_set"] is False)

# persisted file never needed to be read by the client: check toml via a fresh set + restart is done by the shell wrapper
cfg = status()[2]["config"]; cfg["server"]["api_token"] = SECRET
call("PUT", "/v1/admin/config", cfg)
check("token set again for the persistence check", status(SECRET)[0] == 200)

print(f"\n{sum(res)}/{len(res)} passed"); sys.exit(0 if all(res) else 1)
