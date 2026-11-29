"""주문 무관 입력(inp.rs) 끝까지 시험: 127.0.0.1 가짜 서버(이 파일 안 · 지어낸 값만) + 헤드리스 크로미움으로 진짜 웹어셈블리 묶음(rtui/dist)을 띄워
맨 위 줄 단추를 실제로 누르고(자리 = rtui.test_hits()) · 메모·오답노트 칸에 실제로 글을 친 뒤 가짜 서버가 받은 요청(방법·주소·본문)과 localStorage 를 본다.
실제 rtserve·대시보드 서버·데이터 파일·거래소에는 붙지 않는다(네트워크 없는 이름공간 + 크로미움 이름 풀기 막음). 브라우저 PushManager.subscribe 만 가짜(푸시 서비스가 없다).
실행: unshare -rn bash -c 'ip link set lo up; python3 -I rtui/compare/inp_e2e.py <worktree>'   (먼저 bash rtui/compare/build.sh)"""
import json, pathlib, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright

W = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
R = W / "rtui"
ACCT = json.loads((R / "compare/fixture/acc_in.json").read_text())[0]["acct"]   # 지어낸 계좌(acc 정답지 입력)
LOG, ST = [], {"notes": {}, "rows": [{"id": 1, "date": "2026-11-18", "text": "지어낸 오답 한 줄", "tag": "기타"}], "devs": [], "nid": 10}
NC = {"verdicts": [{"date": "2026-12-17", "title": "지어낸 판정", "kind": "전진", "what": "가짜 서버 시험용"}], "kinds": [{"name": "포지션 위험", "when": "보유 중"}], "recent": []}
CT = {".js": "application/javascript", ".html": "text/html", ".wasm": "application/wasm", ".json": "application/json"}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ct="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path); p = u.path
        if p.startswith("/api/"):
            LOG.append(["GET", self.path, None])
            if p == "/api/acct-notes": return self.send(200, {"notes": ST["notes"]})
            if p == "/api/acct-wrong": return self.send(200, {"rows": ST["rows"]})
            if p == "/api/push/config": return self.send(200, {"enabled": True, "vapid_public_key": "BEl62iUYgUivxIkv69yViEuiBIa-Ib9-SkvMeAtA3LFgDzkrxZJjSgSnfckjBJuBkr3qBUYIHBQFLXYp5Nksh8U"})
            if p == "/api/push/devices": return self.send(200, {"devices": ST["devs"]})
            if p == "/api/notify-center": return self.send(200, NC)
            if p == "/api/binance-account": return self.send(200, ACCT)
            return self.send(404, {"ok": False})
        if p == "/dashboard/live/sw.js": return self.send(200, b"self.addEventListener('push', () => {});", "application/javascript")
        f = (R / p.lstrip("/")).resolve()
        if R not in f.parents or not f.is_file(): return self.send(404, b"", "text/plain")
        self.send(200, f.read_bytes(), CT.get(f.suffix, "application/octet-stream"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n).decode() if n else None
        b = json.loads(raw) if raw else None
        LOG.append(["POST", self.path, b, self.headers.get("Content-Type")])
        p = urlparse(self.path).path
        if p == "/api/acct-notes":
            at = int(time.time() * 1000)
            if b["text"].strip(): ST["notes"][b["date"]] = {"text": b["text"], "at": at}
            else: ST["notes"].pop(b["date"], None)
            return self.send(200, {"ok": True, "at": at})
        if p == "/api/acct-wrong":
            if "del" in b: ST["rows"] = [r for r in ST["rows"] if r["id"] != b["del"]]; return self.send(200, {"ok": True})
            r = {"id": ST["nid"], "date": b["date"], "text": b["text"], "tag": b["tag"]}; ST["nid"] += 1; ST["rows"].append(r); return self.send(200, r)
        if p == "/api/push/subscribe": ST["devs"].append({"id": "d1", "endpoint_tail": b["subscription"]["endpoint"][-12:]}); return self.send(200, {"ok": True})
        if p == "/api/push/unsubscribe": ST["devs"] = []; return self.send(200, {"ok": True})
        if p == "/api/push/test": return self.send(200, {"sent": len(ST["devs"]), "pruned": 0, "failed": 0})
        self.send(404, {"ok": False})


srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}"
# 브라우저 쪽 가짜: PushManager.subscribe·getSubscription(푸시 서비스 없음) · Notification 권한(헤드리스는 허용해도 denied) -- 서비스워커 등록은 진짜
FAKE_PUSH = r"""(() => { let s = null; const mk = () => ({ endpoint: 'https://push.invalid/send/e2e-000111222333', toJSON() { return { endpoint: this.endpoint, keys: { p256dh: 'P', auth: 'A' } }; }, unsubscribe: async () => { s = null; return true; } });
  PushManager.prototype.subscribe = async function () { s = mk(); return s; }; PushManager.prototype.getSubscription = async function () { return s; };
  let perm = 'default'; Object.defineProperty(Notification, 'permission', { get: () => perm }); Notification.requestPermission = async () => (perm = 'granted'); })();"""
res, fails = {}, []
def check(name, ok, info=""):
    res[name] = bool(ok)
    print(("✓ " if ok else "✗ ") + name + ("" if ok else f" -- {info}"))
    if not ok: fails.append(name)
def since(k): return LOG[k:]
def hits(pg): return json.loads(pg.evaluate("rtui.test_hits()"))
def at(pg, kind, name=None):
    for h in hits(pg)[kind]:
        if name is None or h[4] == name: return h[0] + min(h[2] / 2, 12), h[1] + h[3] / 2
    raise KeyError(f"{kind} {name}")
def click(pg, kind, name=None):
    x, y = at(pg, kind, name); pg.mouse.click(x, y); pg.wait_for_timeout(350)
def ls(pg, k): return pg.evaluate(f"localStorage.getItem({json.dumps(k)})")

with sync_playwright() as p:
    b = p.chromium.launch(args=["--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"])
    ctx = b.new_context(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    ctx.grant_permissions(["notifications"], origin=BASE)
    ctx.add_init_script(FAKE_PUSH)
    outside = []
    ctx.on("request", lambda r: outside.append(r.url) if not (r.url.startswith(BASE) or r.url.startswith("data:") or r.url.startswith("blob:")) else None)
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(BASE + "/index.html?asset=eth")
    pg.wait_for_function("window.rtui && rtui.test_hits", timeout=20000); pg.wait_for_timeout(1500)
    # 지표 팝업: 열기 → FVG 켬 → 바깥 = 닫기 · 저장 = localStorage(서버 요청 없음)
    k = len(LOG); click(pg, "inp", "Ind")
    check("지표 팝업 열림", any(h[4].startswith("Chip:") for h in hits(pg)["inp"]))
    click(pg, "inp", "Chip:fvg")
    check("FVG 켬 저장(localStorage mcLine)", json.loads(ls(pg, "mcLine") or "{}").get("fvg") is True, ls(pg, "mcLine"))
    pg.mouse.click(900, 700); pg.wait_for_timeout(300)
    check("바깥 누르면 팝업 닫힘", not any(h[4].startswith("Chip:") for h in hits(pg)["inp"]))
    check("지표 스위치는 서버에 안 씀", not [q for q in since(k) if q[0] == "POST"])
    # 코인: «전체» → BTC 고정 → SOL 고르기 → 새 코인 주소로 묻기
    click(pg, "inp", "More"); click(pg, "inp", "Pin:btc")
    check("BTC 고정 저장(snapPins)", "btc" in json.loads(ls(pg, "snapPins") or "[]"), ls(pg, "snapPins"))
    k = len(LOG); click(pg, "inp", "Pick:sol"); pg.wait_for_timeout(1500)
    asked = [q[1] for q in since(k)]
    check("SOL 로 바꿈 → SOL 주소로 묻기 · ETH 안 물음", any("sol" in q.lower() for q in asked) and not any("asset=eth" in q or "ETHUSDT" in q for q in asked), asked[:12])
    check("코인 기억(snapAsset)", ls(pg, "snapAsset") == "sol")
    check("칩 줄에 SOL 켜짐", any(h[4] == "Tab:sol" for h in hits(pg)["inp"]))
    # 테마
    click(pg, "inp", "Theme")
    check("테마 = 글래스 저장(dashTheme)", ls(pg, "dashTheme") == "light")
    click(pg, "inp", "Theme")
    # 알림 센터 → 켜기(권한 허용 · 가짜 subscribe) → 서버 시험 → 끄기
    k = len(LOG); click(pg, "inp", "Bell"); pg.wait_for_timeout(1200)
    got = since(k)
    check("알림 센터 열면 설정·기기·센터 묻기", {"/api/push/config", "/api/push/devices", "/api/notify-center"} <= {q[1] for q in got}, got)
    k = len(LOG); pg.evaluate("rtui.inp_act('toggle')"); pg.wait_for_timeout(1500)
    sub = [q for q in since(k) if q[0] == "POST" and q[1] == "/api/push/subscribe"]
    check("켜기 = POST /api/push/subscribe {subscription, label}", sub and sub[0][2]["subscription"]["endpoint"].endswith("e2e-000111222333") and sub[0][2]["label"].startswith("Mozilla") and sub[0][3] == "application/json", since(k))
    k = len(LOG); pg.evaluate("rtui.inp_act('test')"); pg.wait_for_timeout(1200)
    check("서버 시험 = POST /api/push/test(본문 없음)", any(q[:3] == ["POST", "/api/push/test", None] for q in since(k)), since(k))
    k = len(LOG); pg.evaluate("rtui.inp_act('toggle')"); pg.wait_for_timeout(1500)
    un = [q for q in since(k) if q[1] == "/api/push/unsubscribe"]
    check("끄기 = POST /api/push/unsubscribe {subscription}", un and un[0][2]["subscription"]["endpoint"].endswith("e2e-000111222333"), since(k))
    pg.keyboard.press("Escape"); pg.wait_for_timeout(300)
    check("페이지 오류 없음(풋프린트)", not errs, errs)

    # 계좌 카드: 달력·복기 → 메모 치고 저장 → 오답노트 → 한 줄 치고 엔터 → 지우기
    pa = ctx.new_page(); pa.on("pageerror", lambda e: errs.append(str(e)))
    pa.goto(BASE + "/index.html?card=acc")
    pa.wait_for_function("window.rtui && rtui.test_hits", timeout=20000); pa.wait_for_timeout(2500)
    click(pa, "acc", "Tab:cal"); pa.wait_for_timeout(800)
    nr = hits(pa)["note"]
    check("메모 칸 자리", bool(nr), hits(pa))
    if nr:
        x, y, w, h = nr[0][:4]
        k = len(LOG)
        pa.mouse.click(x + 40, y + 34 + 20); pa.keyboard.type("지어낸 복기 메모 e2e"); pa.wait_for_timeout(300)
        pa.mouse.click(x + w - 28, y + 14); pa.wait_for_timeout(1000)
        post = [q for q in since(k) if q[0] == "POST" and q[1] == "/api/acct-notes"]
        check("메모 저장 = POST /api/acct-notes {date, text}", post and post[0][2]["text"] == "지어낸 복기 메모 e2e" and len(post[0][2]["date"]) == 10, since(k))
    click(pa, "acc", "Tab:wr"); pa.wait_for_timeout(800)
    wr = hits(pa)["wr"]
    check("오답노트 칸 자리", bool(wr), hits(pa))
    if wr:
        x, y = wr[0][:2]
        k = len(LOG)
        pa.mouse.click(x + 60, y + 12); pa.keyboard.type("지어낸 오답 e2e"); pa.keyboard.press("Enter"); pa.wait_for_timeout(1000)
        post = [q for q in since(k) if q[0] == "POST" and q[1] == "/api/acct-wrong"]
        check("오답 추가 = POST /api/acct-wrong {date, text, tag}", post and post[0][2]["text"] == "지어낸 오답 e2e" and post[0][2]["tag"] == "" and len(post[0][2]["date"]) == 10, since(k))
        k = len(LOG); pa.evaluate("rtui.inp_act('wdel:1')"); pa.wait_for_timeout(800)
        check("오답 지우기 = POST /api/acct-wrong {del}", any(q[0] == "POST" and q[2] == {"del": 1} for q in since(k)), since(k))
    check("페이지 오류 없음(계좌)", not errs, errs)
    check("127.0.0.1 밖 요청 없음", not outside, outside[:5])
    pa.screenshot(path=str(W / "tmp/inp_e2e_acc.png")); pg.screenshot(path=str(W / "tmp/inp_e2e_fp.png"))
    b.close()
srv.shutdown()
posts = [q[:3] for q in LOG if q[0] == "POST"]
print(json.dumps({"pass": not fails, "checks": res, "posts": posts}, ensure_ascii=False))
sys.exit(1 if fails else 0)
