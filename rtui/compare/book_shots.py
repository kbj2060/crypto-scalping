"""풋프린트 오른쪽 기둥(지난 5분 호가 띠 book.rs · 청산 기둥 liqcol.rs) 실데이터 캡처: 서버 rtserve 에서 읽기 GET 으로 받아 둔 응답 폴더(<cap>) 를 127.0.0.1 가짜 서버가 그대로 내주고
헤드리스 크로미움 1920×1080 으로 rtui(dist) 를 띄워 전체 PNG(C.png) + 오른쪽 기둥 확대 PNG(2배) 를 <out> 에 찍는다. 시계는 받은 시각(<cap>/at.txt)부터 흐르게.
받는 응답(파일 이름): footprint · market-history · footprint-week · liq5m-signal · liq5m-history · trend · swing-lines · situation · sr-lean · liqmap1·7·30 · liq-tab ·
  market-context · heatmap-rows · heatmap-img · ob5m (계좌 응답은 받지 않는다 -- /api/binance-account 는 404).
실행: unshare -rn bash -c 'ip link set lo up; python3 -I rtui/compare/book_shots.py <worktree> <cap> <out>'   (먼저 bash rtui/compare/build.sh)"""
import json, pathlib, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from PIL import Image
from playwright.sync_api import sync_playwright

W, CAP, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:4])
R = W / "rtui"
OUT.mkdir(parents=True, exist_ok=True)
CT = {".js": "application/javascript", ".html": "text/html", ".wasm": "application/wasm", ".json": "application/json"}
API = {"/api/footprint": "footprint", "/api/market-history": "market-history", "/api/footprint-week": "footprint-week", "/api/liquidation-5m-signal": "liq5m-signal",
       "/api/liquidation-5m-history": "liq5m-history", "/api/trend": "trend", "/api/swing-lines": "swing-lines", "/api/situation": "situation", "/api/sr-lean": "sr-lean",
       "/api/liquidation-map": "liqmap1", "/api/liq-tab": "liq-tab", "/api/market-context": "market-context", "/api/ob5m": "ob5m"}
MISS = set()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, b, ct="application/json"):
        self.send_response(code); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path); p, q = u.path, parse_qs(u.query)
        if p.startswith("/api/"):
            name = API.get(p)
            if p == "/api/liquidation-map/tiers": name = "liqmap" + q.get("days", ["7"])[0]
            if p == "/api/flow/heatmap": name = "heatmap-rows" if q.get("mode") == ["rows"] else "heatmap-img"
            f = CAP / f"{name}.json" if name else None
            if f and f.is_file(): return self.send(200, f.read_bytes())
            MISS.add(p); return self.send(404, b'{"ok":false}')
        f = (R / p.lstrip("/")).resolve()
        if R not in f.parents or not f.is_file(): return self.send(404, b"", "text/plain")
        self.send(200, f.read_bytes(), CT.get(f.suffix, "application/octet-stream"))


srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_port}"
t0 = int((CAP / "at.txt").read_text().strip()) * 1000
with sync_playwright() as pw:
    br = pw.chromium.launch(args=["--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"])
    for m in "c":
        ctx = br.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        pg = ctx.new_page()
        pg.clock.install(time=t0 + 5000); pg.clock.resume()
        pg.goto(f"{base}/index.html?asset=eth&tz=-540")
        pg.wait_for_function("window.RESULT && window.RESULT.geo", timeout=60000)
        pg.wait_for_timeout(5000)   # 지도 1·7·30일 · 호가 · 시장 맥락이 한 바퀴 돈 뒤
        g = json.loads(pg.evaluate("window.rtui_scene()"))["geo"]
        full = OUT / f"{m.upper()}.png"
        pg.screenshot(path=str(full))
        ctx.close()
        # 확대 2배: 캔들 끝 40px ~ 화면 오른쪽 끝 · 기둥 머리 위 ~ 플롯 바닥(상자 왼쪽 위 = 8, 8)
        x0, y0 = int(8 + g["ml"] + g["cw"] - 40), int(8 + g["mt"] - 30)
        im = Image.open(full).crop((x0, y0, 1920, int(8 + g["pb"] + 8)))
        im.resize((im.width * 2, im.height * 2), Image.LANCZOS).save(OUT / f"{m.upper()}_zoom.png")
    br.close()
print("못 준 API:", sorted(MISS))
print("찍음:", sorted(p.name for p in OUT.glob("*.png")))
