#!/usr/bin/env python3
"""Browser test for web/index.html against a stub of the /v1/admin API (synthetic data).
Run: python3 tests/ui_test.py   (needs `pip install playwright` and Chrome) -> prints PASS/FAIL per check, saves screenshots to tests/shots/."""
import copy, json, os, sys
from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.abspath(__file__))
HTML = open(os.path.join(ROOT, "..", "web", "index.html"), encoding="utf-8").read()
os.makedirs(os.path.join(ROOT, "shots"), exist_ok=True)

def mk(id, name, desc, repo, disk, gtt, **kw):
    d = dict(id=id, display_name=name, category="x", description=desc, hf_repo=repo, est_disk_gib=disk, est_gtt_gib=gtt,
             enabled=True, profile="ms", residency="cold", evict_after_sec=300, evict_override=None, downloaded=True,
             loaded=False, loading=False, in_flight=0, idle_sec=None, last_error=None, download=None)
    d.update(kw); return d

def fresh():
    models = [
        mk("sam31", "SAM 3.1", "Open-vocabulary image segmentation", "robrary/sam31-halo", 3.4, 5.2, loaded=True, residency="hot"),
        mk("breeze2", "Breeze TTS 2", "Speech synthesis", "robrary/breeze-tts-2-w8a16-halo", 3.9, 3.6, loaded=True, residency="hot"),
        mk("ace", "ACE-Step Music v1 Flash", "Text-to-music", "robrary/ace-music-v1-flash-w8a16-halo", 9.8, 11.5, idle_sec=12),
        mk("yue2", "YuE2 3B", "Lyrics-to-song", "robrary/yue2-3b-w8a16-halo", 7.2, 9.0, downloaded=False,
           download=dict(model="yue2", profile="hp", hf_repo="x", state="downloading", current_file="model-00002-of-00003.safetensors",
                         files_done=1, files_total=3, bytes_done=int(3.1*2**30), bytes_total=int(7.2*2**30), error=None)),
    ]
    cm = {"sam31": dict(enabled=True, profile="ms", residency="hot", evict_after_sec=None, limits=dict(max_sessions=4, enable_pcs=True)),
          "breeze2": dict(enabled=True, profile="ms", residency="hot", evict_after_sec=None, limits=dict(max_duration_sec=120.0, max_chars=4000)),
          "ace": dict(enabled=True, profile="ms", residency="cold", evict_after_sec=600, limits=dict(max_duration_sec=240.0, default_steps=9)),
          "yue2": dict(enabled=True, profile="hp", residency="cold", evict_after_sec=None, limits=dict(max_duration_sec=240.0, default_steps=8, max_ctx=8192))}
    return dict(engine="braid-halo", version="0.1.0", auth=dict(enabled=True, managed_by_env=False),
        memory=dict(gtt_used_gib=8.9, gtt_total_gib=96, proc_rss_mib=812, host_avail_gib=21.4, host_total_gib=128),
        scheduler=dict(active_slots=0, max_concurrent_slots=1, queued_high=0, queued_normal=0, max_queued_jobs=16),
        models=models,
        config=dict(server=dict(host="0.0.0.0", port=8000, data_dir="/data", voices_dir="/data/voices", api_token="secret"),
                    scheduler=dict(max_concurrent_slots=1, max_queued_jobs=16, default_evict_after_sec=300, gtt_budget_gib=None), models=cm))

results = []
def check(name, ok, extra=""):
    results.append(ok); print(("PASS " if ok else "FAIL ") + name + (f"  [{extra}]" if extra and not ok else ""))

class Stub:
    def __init__(self): self.s = fresh(); self.token = "secret"; self.puts = []; self.posts = []; self.fail_put = False; self.polls = 0
    def handle(self, route):
        req = route.request; url = req.url; path = url.split("braid.test", 1)[1] if "braid.test" in url else url
        if path == "/":
            return route.fulfill(status=200, content_type="text/html", body=HTML)
        auth = req.headers.get("authorization", "")
        if self.token and auth != f"Bearer {self.token}":
            return route.fulfill(status=401, body="")
        if path == "/v1/admin/status" and req.method == "GET":
            self.polls += 1; return route.fulfill(status=200, content_type="application/json", body=json.dumps(self.s))
        if path == "/v1/admin/config" and req.method == "PUT":
            body = json.loads(req.post_data)
            if self.fail_put: return route.fulfill(status=500, content_type="application/json", body=json.dumps({"error": "disk full"}))
            self.puts.append(body); self.s["config"] = body
            self.token = body["server"].get("api_token") or None
            self.s["auth"]["enabled"] = bool(self.token)
            return route.fulfill(status=200, content_type="application/json", body=json.dumps({"ok": True, "config": body}))
        if path.startswith("/v1/admin/models/") and req.method == "POST":
            self.posts.append(path); mid, act = path.split("/")[-2:]
            m = next(x for x in self.s["models"] if x["id"] == mid)
            if act == "evict": m["loaded"] = False
            if act == "load": m["loaded"] = True
            return route.fulfill(status=200, content_type="application/json", body=json.dumps({"ok": True}))
        return route.fulfill(status=404, body="")

def open_page(b, stub, w, h, key="secret", touch=False):
    ctx = b.new_context(viewport=dict(width=w, height=h), has_touch=touch, is_mobile=touch)
    pg = ctx.new_page(); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.on("console", lambda m: errs.append(m.text) if m.type == "error" and "401" not in m.text and "500" not in m.text else None)
    pg.route("http://braid.test/**", stub.handle)
    if key is not None:
        pg.add_init_script(f"localStorage.setItem('braid_api_token', {json.dumps(key)})")
    pg.goto("http://braid.test/"); pg.wait_for_selector(".card, .lock:not([hidden])", timeout=5000)
    return ctx, pg, errs

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True)

    # 1. render + state-aware actions
    st = Stub(); ctx, pg, errs = open_page(b, st, 1440, 900)
    check("renders 4 model cards", pg.locator(".card").count() == 4)
    acts = {i: pg.locator(f"#card-{i} [data-r=actions]").inner_text().strip() for i in ("sam31", "breeze2", "ace", "yue2")}
    check("loaded->Unload, on-disk->Load, downloading->disabled", acts == {"sam31": "Unload", "breeze2": "Unload", "ace": "Load", "yue2": "Downloading…"}, str(acts))
    check("on-disk model offers Re-download (in details), not Download", pg.locator("#card-ace [data-act=download]").count() == 1 and "Re-download" in (pg.locator("#card-ace [data-r=more]").text_content() or "") and pg.locator("#card-ace [data-r=actions] [data-act=download]").count() == 0)
    check("download progress text", "of 7.2 GiB" in pg.locator("#card-yue2 [data-r=dltxt]").inner_text(), pg.locator("#card-yue2 [data-r=dltxt]").inner_text())
    check("GTT chip OK and stats", pg.locator("#gttChip").inner_text().strip().endswith("OK") and "8.9 / 96 GiB" in pg.locator("#gttVal").inner_text())
    check("GTT bar fill = used/total", abs(pg.evaluate("parseFloat(document.getElementById('gttBar').style.transform.slice(7))") - 8.9/96) < 0.005, pg.evaluate("document.getElementById('gttBar').style.transform"))
    check("header aligned to content edge", abs(pg.evaluate("document.querySelector('.brand').getBoundingClientRect().left - (document.querySelector('main').getBoundingClientRect().left + 24)")) < 1)
    check("stat values share a baseline", len(set(pg.evaluate("[...document.querySelectorAll('.stat .val')].map(e=>Math.round(e.getBoundingClientRect().top))"))) == 1)
    check("idle timer hidden on unloaded model", "idle" not in pg.locator("#card-ace [data-r=meta]").inner_text())
    check("server token masked", pg.locator("#cfgApiToken").get_attribute("type") == "password")
    check("no save bar when clean", pg.locator("#savebar").is_hidden())
    pg.screenshot(path=os.path.join(ROOT, "shots", "desktop.png"), full_page=True)

    # 2. dirty tracking, poll doesn't clobber, discard
    pg.locator("#card-ace input[value=hot]").check(force=True)
    check("save bar shows 1 unsaved change", pg.locator("#dirtyN").inner_text() == "1 unsaved change", pg.locator("#dirtyN").inner_text())
    st.s["config"]["scheduler"]["max_queued_jobs"] = 32  # server-side drift while dirty
    n = st.polls; pg.wait_for_timeout(3400)
    check("polling continues while dirty", st.polls > n)
    check("edit survives poll", pg.locator("#card-ace input[value=hot]").is_checked())
    pg.fill("#maxSlots", "2")
    check("2 unsaved changes", pg.locator("#dirtyN").inner_text() == "2 unsaved changes")
    pg.screenshot(path=os.path.join(ROOT, "shots", "dirty.png"))
    pg.click("#discardBtn")
    check("discard clears bar and reverts", pg.locator("#savebar").is_hidden() and pg.input_value("#maxSlots") == "1" and pg.locator("#card-ace input[value=cold]").is_checked())
    check("clean state picks up server drift", pg.input_value("#maxQueued") == "32", pg.input_value("#maxQueued"))
    st.s["config"]["scheduler"]["max_queued_jobs"] = 16

    # 3. save payload fidelity
    pg.wait_for_timeout(3400)
    pg.locator("#card-ace input[value=hot]").check(force=True); pg.fill("#gttBudget", "64"); pg.click("#card-ace summary"); pg.fill("#card-ace input[data-path='models.ace.limits.default_steps']", "10")
    pg.click("#saveBtn"); pg.wait_for_timeout(500)
    sent = st.puts[-1] if st.puts else {}
    exp = copy.deepcopy(fresh()["config"]); exp["models"]["ace"]["residency"] = "hot"; exp["scheduler"]["gtt_budget_gib"] = 64.0; exp["models"]["ace"]["limits"]["default_steps"] = 10
    check("PUT body = original config + 3 edits only", sent == exp, json.dumps(sent)[:300] if sent != exp else "")
    check("unchanged nulls preserved", sent.get("models", {}).get("sam31", {}).get("evict_after_sec", 0) is None and sent.get("models", {}).get("yue2", {}).get("limits", {}).get("max_ctx") == 8192)
    check("bar hides after save", pg.locator("#savebar").is_hidden())

    # 4. evict needs confirmation
    st.posts.clear(); pg.click("#card-sam31 [data-act=evict]")
    check("first Unload click only arms", st.posts == [] and "Confirm" in pg.locator("#card-sam31 [data-r=actions]").inner_text())
    pg.click("#card-sam31 [data-act=evict]"); pg.wait_for_timeout(400)
    check("second click POSTs evict", st.posts == ["/v1/admin/models/sam31/evict"], str(st.posts))
    pg.wait_for_timeout(3300)
    check("card flips to Load after evict", pg.locator("#card-sam31 [data-r=actions]").inner_text().strip() == "Load", pg.locator("#card-sam31 [data-r=actions]").inner_text())
    st.posts.clear(); pg.click("#card-ace [data-act=load]"); pg.wait_for_timeout(300)
    check("Load is one click", st.posts == ["/v1/admin/models/ace/load"])

    # 5. token generation, masked + save re-keys browser
    pg.click("#genTokenBtn")
    check("generated token is 64 hex", len(pg.input_value("#cfgApiToken")) == 64)
    pg.click("#saveBtn"); pg.wait_for_timeout(600)
    newk = st.puts[-1]["server"]["api_token"]
    check("browser key follows new token", pg.evaluate("localStorage.getItem('braid_api_token')") == newk and pg.locator("#cfgApiToken").get_attribute("type") == "password")
    pg.wait_for_timeout(3400)
    check("still unlocked after rotation", pg.locator("#lock").is_hidden())

    # 6. save failure keeps edits
    st.fail_put = True; pg.fill("#maxSlots", "3"); pg.click("#saveBtn"); pg.wait_for_timeout(400)
    check("save error shown, edit kept", "disk full" in pg.locator("#barErr").inner_text() and pg.input_value("#maxSlots") == "3" and pg.locator("#savebar").is_visible())
    check("no JS errors (desktop)", not errs, "; ".join(errs[:3]))
    ctx.close()

    # 7. lock screen
    st = Stub(); ctx, pg, errs = open_page(b, st, 390, 844, key=None, touch=True)
    check("401 shows unlock dialog", pg.locator("#lock").is_visible() and pg.locator("#lockErr").is_hidden())
    pg.fill("#lockKey", "wrong"); pg.press("#lockKey", "Enter"); pg.wait_for_timeout(500)
    check("wrong token shows error", pg.locator("#lockErr").is_visible())
    pg.screenshot(path=os.path.join(ROOT, "shots", "lock_phone.png"))
    pg.fill("#lockKey", "secret"); pg.press("#lockKey", "Enter"); pg.wait_for_selector(".card", timeout=4000)
    check("correct token unlocks", pg.locator("#lock").is_hidden() and pg.locator(".card").count() == 4)
    ctx.close()

    # 8. phone / tablet layout, no horizontal overflow
    for w, h, nm in [(390, 844, "phone"), (320, 700, "narrow"), (768, 1024, "tablet")]:
        st = Stub(); ctx, pg, errs = open_page(b, st, w, h, touch=(w < 800))
        sw = pg.evaluate("document.documentElement.scrollWidth")
        check(f"no horizontal overflow @{w}px", sw <= w, f"scrollWidth={sw}")
        small = pg.evaluate("[...document.querySelectorAll('.btn,.seg label,input[type=number]')].filter(e=>e.offsetParent&&e.getBoundingClientRect().height<44).length") if w < 800 else 0
        check(f"touch targets >=44px @{w}px", small == 0, f"{small} under 44")
        pg.screenshot(path=os.path.join(ROOT, "shots", f"{nm}.png"), full_page=True)
        ctx.close()

    # 9. unreachable server
    st = Stub(); ctx, pg, errs = open_page(b, st, 1000, 700)
    pg.unroute("http://braid.test/**"); pg.route("http://braid.test/**", lambda r: r.fulfill(status=200, content_type="text/html", body=HTML) if r.request.url.endswith("braid.test/") else r.abort())
    pg.wait_for_timeout(3400)
    check("offline shows retrying state", "Offline" in pg.locator("#live").inner_text(), pg.locator("#live").inner_text())
    ctx.close()

    # 10. production shape: token managed by env/secret file (config.server.api_token is null)
    st = Stub(); st.s["auth"]["managed_by_env"] = True; st.s["config"]["server"]["api_token"] = None
    ctx, pg, errs = open_page(b, st, 1000, 800)
    check("env-managed: token field + buttons disabled", pg.locator("#cfgApiToken").is_disabled() and pg.locator("#genTokenBtn").is_disabled() and pg.locator("#clearTokenBtn").is_disabled())
    check("env-managed: badge says set by environment", "environment" in pg.locator("#authStatusBadge").inner_text())
    pg.fill("#maxSlots", "2"); pg.click("#saveBtn"); pg.wait_for_timeout(500)
    body = st.puts[-1] if st.puts else {}
    check("env-managed: save leaves api_token null and browser key intact", body.get("server", {}).get("api_token", 1) is None and pg.evaluate("localStorage.getItem('braid_api_token')") == "secret")
    check("env-managed: no JS errors", not errs, "; ".join(errs[:3]))
    ctx.close(); b.close()

print(f"\n{sum(results)}/{len(results)} passed"); sys.exit(0 if all(results) else 1)
