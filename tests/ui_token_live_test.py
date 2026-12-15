#!/usr/bin/env python3
"""Browser test of the token UI against a THROWAWAY braid-halo container whose token lives in braid.toml.
Usage: ui_token_live_test.py BASE_URL CURRENT_TOKEN   (never run against production: it rotates and clears the token)"""
import json, sys, urllib.request, urllib.error
from playwright.sync_api import sync_playwright

BASE, TOK = sys.argv[1].rstrip("/"), sys.argv[2]
res = []
def check(n, ok, extra=""):
    res.append(ok); print(("PASS " if ok else "FAIL ") + n + (f"  [{extra}]" if extra and not ok else ""))
def code(tok):
    r = urllib.request.Request(BASE + "/v1/admin/status", headers={"Authorization": "Bearer " + tok} if tok else {})
    try: return urllib.request.urlopen(r, timeout=8).status
    except urllib.error.HTTPError as e: return e.code

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True); errs = []
    ctx = b.new_context(viewport=dict(width=1200, height=900)); pg = ctx.new_page()
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: errs.append(m.text) if m.type == "error" and "401" not in m.text else None)
    pg.add_init_script(f"localStorage.setItem('braid_api_token', {json.dumps(TOK)})")
    pg.goto(BASE + "/"); pg.wait_for_selector(".card", timeout=8000)

    check("badge: token in braid.toml", "braid.toml" in pg.locator("#authStatusBadge").inner_text(), pg.locator("#authStatusBadge").inner_text())
    check("token field empty and enabled", pg.input_value("#cfgApiToken") == "" and pg.locator("#cfgApiToken").is_enabled())
    check("placeholder says a token is set", "Token set" in (pg.get_attribute("#cfgApiToken", "placeholder") or ""))
    check("page DOM contains no token text", TOK not in pg.content().replace(f'"{TOK}"', ""), "token found in DOM")
    ls_only = pg.evaluate("[document.documentElement.innerHTML.includes(%s)]" % json.dumps(TOK))[0]
    check("token is not rendered anywhere in the page", ls_only is False)

    # save an unrelated setting: token must survive, browser stays signed in
    pg.fill("#maxQueued", "33"); pg.click("#saveBtn"); pg.wait_for_timeout(1200)
    check("unrelated save works and token still valid", code(TOK) == 200 and code("") == 401)
    check("browser still signed in", pg.locator("#lock").is_hidden() and pg.evaluate("localStorage.getItem('braid_api_token')") == TOK)

    # rotate via Generate
    pg.click("#genTokenBtn"); new = pg.input_value("#cfgApiToken"); check("generated 64 hex", len(new) == 64)
    pg.click("#saveBtn"); pg.wait_for_timeout(1200)
    check("rotation: new token works, old rejected", code(new) == 200 and code(TOK) == 401)
    check("rotation: browser key follows, field cleared", pg.evaluate("localStorage.getItem('braid_api_token')") == new and pg.input_value("#cfgApiToken") == "")
    pg.wait_for_timeout(3500)
    check("rotation: still unlocked after next poll", pg.locator("#lock").is_hidden())

    # disable auth
    pg.click("#clearTokenBtn"); pg.click("#saveBtn"); pg.wait_for_timeout(1200)
    check("disable: API open, badge Off", code("") == 200 and "Off" in pg.locator("#authStatusBadge").inner_text())
    check("disable: browser key forgotten", pg.evaluate("localStorage.getItem('braid_api_token')") in (None, ""))
    pg.wait_for_timeout(3500)
    check("disable: no unlock dialog", pg.locator("#lock").is_hidden())

    # turn auth back on from the open state
    pg.click("#genTokenBtn"); n2 = pg.input_value("#cfgApiToken"); pg.click("#saveBtn"); pg.wait_for_timeout(1200)
    check("re-enable: auth enforced, this browser signed in", code("") == 401 and code(n2) == 200 and pg.evaluate("localStorage.getItem('braid_api_token')") == n2)
    pg.wait_for_timeout(3500)
    check("re-enable: still unlocked", pg.locator("#lock").is_hidden())
    check("no JS errors", not errs, "; ".join(errs[:3]))
    open("/tmp/last_token.txt", "w").write(n2)
    ctx.close(); b.close()

print(f"\n{sum(res)}/{len(res)} passed"); sys.exit(0 if all(res) else 1)
