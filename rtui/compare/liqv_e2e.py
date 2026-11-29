"""«청산» 보기(liqv.rs) 끝까지 시험: 127.0.0.1 가짜 서버(이 파일 안 · 지어낸 값만 = 정답지 입력 rem_in·liqx_in·liq_in) + 헤드리스 크로미움 1920×1080 으로 진짜 웹어셈블리 묶음(rtui/dist)을 띄워
카드 머리 «청산»을 실제로 누르고(자리 = rtui.test_hits().tabs) 묻는 주소 · 기간 단추(남은 매물 30일 = 지도 30일도 · 고통 1주) · «풋프린트»로 돌아가면 청산 자료를 안 묻는지 본다 → 화면 tmp/liqv_e2e.png.
실제 rtserve·대시보드 서버·거래소에는 붙지 않는다(네트워크 없는 이름공간 + 크로미움 이름 풀기 막음). 시계 = 지어낸 자료 시각(liqx_in now).
실행: unshare -rn bash -c 'ip link set lo up; python3 -I rtui/compare/liqv_e2e.py <worktree>'   (먼저 bash rtui/compare/build.sh)"""
import json, pathlib, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from playwright.sync_api import sync_playwright

W = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
R, FX = W / "rtui", W / "rtui/compare/fixture"
LX = json.loads((FX / "liqx_in.json").read_text())[0]
TAB = {**LX["tab"], **{k: json.loads((FX / "rem_in.json").read_text())[0]["tab"][k] for k in ("days", "remain")}}   # 띠(오늘 누적) + 일봉·남은 매물
MAP = json.loads((FX / "liq_in.json").read_text())[0]["map"]
LOG = []
CT = {".js": "application/javascript", ".html": "text/html", ".wasm": "application/wasm", ".json": "application/json"}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ct="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path); p, q = u.path, parse_qs(u.query)
        if p.startswith("/api/"):
            LOG.append(self.path)
            if p == "/api/liq-tab": return self.send(200, LX["all"] if q.get("asset") == ["all"] else TAB)
            if p == "/api/liquidation-map/tiers": return self.send(200, {**MAP, "days": int(q["days"][0])})
            if p == "/api/liquidation-5m-history": return self.send(200, {"warmed_up": True, "bars": LX["bars"]})
            if p == "/api/market-history": return self.send(200, json.loads((FX / "market-history.json").read_text()))
            if p == "/api/footprint": return self.send(200, json.loads((FX / "footprint.json").read_text()))
            return self.send(404, {"ok": False})
        f = (R / p.lstrip("/")).resolve()
        if R not in f.parents or not f.is_file(): return self.send(404, b"", "text/plain")
        self.send(200, f.read_bytes(), CT.get(f.suffix, "application/octet-stream"))


srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}"
CLOCK = "(() => { const OFF = %d - Date.now(), RD = Date; class D extends RD { constructor(...a) { if (a.length) super(...a); else super(RD.now() + OFF); } static now() { return RD.now() + OFF; } } window.Date = D; })();" % LX["now"]
fails = []
def check(name, ok, info=""):
    print(("✓ " if ok else "✗ ") + name + ("" if ok else f" -- {info}"))
    if not ok: fails.append(name)
def hits(pg): return json.loads(pg.evaluate("rtui.test_hits()"))
def click(pg, kind, name):
    h = next(h for h in hits(pg)[kind] if h[4] == name)
    pg.mouse.click(h[0] + h[2] / 2, h[1] + h[3] / 2); pg.wait_for_timeout(600)

with sync_playwright() as p:
    b = p.chromium.launch(args=["--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"])
    ctx = b.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    ctx.add_init_script(CLOCK)
    outside = []
    ctx.on("request", lambda r: outside.append(r.url) if not (r.url.startswith(BASE) or r.url.startswith("data:") or r.url.startswith("blob:")) else None)
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(BASE + "/index.html?asset=eth")
    pg.wait_for_function("window.rtui && rtui.test_hits && JSON.parse(rtui.test_hits()).tabs.length", timeout=20000); pg.wait_for_timeout(1500)
    check("처음엔 청산 자료를 안 묻는다", not [q for q in LOG if q.startswith("/api/liq-tab")], LOG)
    k = len(LOG); click(pg, "tabs", "View:liq"); pg.wait_for_timeout(1500)
    asked = LOG[k:]
    want = ["/api/liq-tab?asset=eth", "/api/liq-tab?asset=all", "/api/liquidation-map/tiers?asset=eth&days=7", "/api/liquidation-5m-history?asset=eth&bars=288"]
    check("«청산» 누르면 판 다섯 자료(liq-tab · all · 지도 7일 · 5분봉 288)", all(w in asked for w in want), asked)
    seg = {h[4] for h in hits(pg)["liqv"]}
    check("기간 단추 = 남은 매물 6 · 지도 7(실측·HL 없음) · 고통 7", len(seg) == 20 and "Win:365" in seg and "Lad:1" in seg and "Pp:1M" in seg, sorted(seg))
    check("봉 단추 줄 숨김(보기 넷만)", {h[4] for h in hits(pg)["tabs"]} == {"View:fp", "View:bubble", "View:liq", "View:tick"}, hits(pg)["tabs"])
    pg.screenshot(path=str(W / "tmp/liqv_e2e.png"))
    k = len(LOG); click(pg, "liqv", "Win:30"); pg.wait_for_timeout(800)
    check("남은 매물 30일 = 지도 30일도 다시 묻기", "/api/liquidation-map/tiers?asset=eth&days=30" in LOG[k:], LOG[k:])
    check("눌린 단추: 남은 매물 30일 · 지도 30일", {h[4] for h in hits(pg)["liqv"] if h[5]} >= {"Win:30", "Lad:30"}, [h for h in hits(pg)["liqv"] if h[5]])
    click(pg, "liqv", "Pp:1W")
    check("고통 주기 1주 눌림", "Pp:1W" in {h[4] for h in hits(pg)["liqv"] if h[5]})
    pg.screenshot(path=str(W / "tmp/liqv_e2e_30.png"))
    click(pg, "tabs", "View:fp"); pg.wait_for_timeout(600)
    k = len(LOG); pg.wait_for_timeout(6000)
    check("«풋프린트»로 돌아가면 청산 자료를 안 묻는다 · 봉 단추 줄 다시", not [q for q in LOG[k:] if "liq-tab" in q or "liquidation-map" in q] and any(h[4] == "Win:M5" for h in hits(pg)["tabs"]), LOG[k:])
    check("페이지 오류 없음", not errs, errs)
    check("바깥 주소 안 부름", not outside, outside[:5])
    b.close()
srv.shutdown()
print("결과", "통과" if not fails else f"실패 {len(fails)}: {fails}")
sys.exit(1 if fails else 0)
