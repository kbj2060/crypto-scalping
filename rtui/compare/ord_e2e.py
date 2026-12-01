"""주문 층 끝에서 끝: 진짜 웹어셈블리 묶음(rtui/dist) 한 화면 ?orders=1 + 127.0.0.1 가짜 서버(이 파일 Srv -- 지어낸 계좌·주문 응답) + 헤드리스 크로미움.
rtui 가 그린 주문 단추 자리(rtui.ord_hits)를 진짜 마우스로 누르고 끌어, 가짜 서버가 받은 주문 요청을 원본 app.js 정답지(ord_js · 같은 Srv·rtui 가 그린 차트 자리·가격)와 걸음마다 맞댄다.
  11-30 걸음 맞춤: rtui 한 걸음 → 같은 걸음(실제로 쓴 y)을 정답지에 → 정답지가 그 걸음에 보낸 요청을 rtui 가 다 보내고 답을 다 받을 때까지(ord_state.inflight 0 · 20초까지) 기다린 뒤 다음 걸음 ·
  맞대기 = 묶음(wait 로 끝나는 걸음들) 안 POST(주문을 바꾸는 요청) 차례 그대로 · 나머지는 다중집합 · 다르면 그 묶음에서 빠진/늘어난 요청을 찍는다.
11-29 둘째: 진짜 키보드(Tab 으로 초점 → Enter: 진입 두 번 · 청산 src ep-key) · 진짜 터치(has_touch · touchscreen.tap -- 진입 두 번) · 차트 진입 배지 누름 → MANAGE ·
  보기 «틱»(Srv 가 지어낸 틱 봉) → 주문 층이 주문 칸 자리로 옮겨 그 위에서 들어간 선 끌기(정답지엔 ["geo", 주문 칸 자리] 걸음).
맞대는 요청 = /api/manual-* 전부(대기 조회 status?asset= 빼고 -- 실제 시계에선 원본도 횟수·자리가 응답 차례 따라 달라진다) + 계좌 다시 받기(?fresh=1).
바깥 연결 0 을 센다(페이지가 연 모든 주소·소켓의 호스트). ?orders=0 으로 띄우면 주문 단추·주문 요청이 하나도 없어야 한다(끔 · 11-30 부터 기본 켬).
실행: unshare -rn bash -c 'ip link set lo up; python3 -I rtui/compare/ord_e2e.py <worktree>'   (먼저 bash rtui/compare/build.sh)"""
import json, os, pathlib, sys, threading, time, datetime
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from playwright.sync_api import sync_playwright

W = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
R = W / "rtui"
sys.path.insert(0, str(R / "compare"))
import ord_js   # noqa: E402  (정답지 -- 원본 app.js 함수)

FX = R / "compare/fixture"
CT = {".js": "application/javascript", ".html": "text/html", ".wasm": "application/wasm", ".json": "application/json"}


class Srv:
    """가짜 서버(상태로 답한다 -- 정답지도 같은 함수를 부른다). POST 차례마다 정한 답 · 대기 목록 = 상태."""
    def __init__(s, acct):
        s.acct, s.waits, s.entry, s.n, s.log, s.tl = acct, [], None, {}, [], []

    def __call__(s, method, url):
        u = urlparse(url); p, q = u.path, parse_qs(u.query); s.tl.append((time.time(), method, url))
        k = s.n[p] = s.n.get(p, 0) + 1
        ok = lambda b=None: {"s": 200, "b": {"ok": True, **(b or {})}}
        bad = lambda b, st=400: {"s": st, "b": {"ok": False, **b}}
        if p == "/api/binance-account": return {"s": 200, "b": s.acct}
        if p == "/api/manual-entry/status":
            if "asset" in q: return {"s": 200, "b": {"wait_list": s.waits}}
            return {"s": 200, "b": {"state": s.entry or {"phase": "idle"}}}
        if p == "/api/manual-entry/preview": return ok({"plan": {"quantity": 0.25, "target_leverage": 10, "leverage_steps": [5, 10, 20, 25, 50], "projection": {"equity_usdt": 1000}}})
        if p in ("/api/manual-entry/submit", "/api/manual-exit/submit"):
            if "limit" in q:
                lim = float(q["limit"][0])
                s.waits = [{"wid": 2, "phase": "working", "mode": "limit", "asset": "eth", "side": q["side"][0], "quantity": 0.25, "filled": 0, "limit_price": round(lim * 1.0002, 2),
                            "plan": {"limit": {"usdt": lim, "price": round(lim * 1.0002, 2)}, "bracket": {"tp_level": float(q["tp"][0]), "sl_level": float(q["sl"][0])}, "quantity": 0.25}}]
                return ok({"wait": True, "wid": 2})
            e = {"side": q["side"][0], "asset": "eth", "kind": "exit" if "exit" in p else "entry", "quantity": 0.25}
            s.entry = {**e, "phase": "filled_maker", "filled": 0.25, **({} if "exit" in p else {"bracket": {"tp": {"placed": True, "price": 1.0}}})}   # 조회 = 끝(되풀이 조회 없음 -- 실제 시계와 정답지 시계가 달라도 같은 열 · 진입은 TP 걸림까지)
            return ok({"state": {**e, "phase": "submitting", "filled": 0}})
        if p == "/api/manual-entry/limit-amend": return bad({"detail": "amend_rejected"})
        if p == "/api/manual-entry/wait-action":
            if q["action"][0] == "cancel":
                s.waits = [{**w, "phase": "cancelled", "done_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cancel_reason": "사용자 취소"} for w in s.waits]
                return ok()
            return bad({"error": "tp_sl_wrong_side"}, 409)
        if p == "/api/manual-bracket/modify":
            b = s.acct["bracket_armed"]["ETHUSDC:LONG"]
            if k > 1: return bad({"detail": "sl_wrong"})
            b.update(tp_level=float(q["tp"][0]), sl_up=False, tp_resting=True)   # 진짜 서버처럼 다음 계좌 조회에도 새 선(안 그러면 실제 시계 10초 계좌 조회가 rtui 선만 옛 값으로 되돌려 다음 수정 값이 달라진다 -- 11-30)
            return ok({"tp_level": b["tp_level"], "sl_level": b["sl_level"], "sl_price": b["sl_price"], "sl_up": False, "tp_resting": True, "tp": {"placed": True}})
        if p == "/api/manual-bracket/tp": return ok({"tp_off": {"at": 1}, "tp_resting": False})
        if p == "/api/tick-bars" and getattr(s, "ticks", None): return {"s": 200, "b": s.ticks}   # 틱 보기(주문 층 자리만 -- 맞대는 열 밖)
        return {"s": 404, "b": {"ok": False, "error": "not_found"}}


def tick_bars(p):
    """틱 봉 다섯 칸(지어낸 값 · 지금가 근처 ±0.3%) -- 늘 같은 답(번호가 같으면 rtui 가 다시 안 붙인다)"""
    t0, out = int(time.time() * 1000) - 80000, {}
    for n in [100, 500, 1000, 2000, 5000]:
        rows, c = [], p
        for i in range(80):
            o, c = c, round(p * (1 + 0.003 * ((i * 37 + n) % 19 - 9) / 9), 2)
            rows.append([i, t0 + i * 1000, t0 + i * 1000 + 900, o, max(o, c) + 0.3, min(o, c) - 0.3, c, 5.0, 1.0 if c >= o else -1.0, n, [[c, 1.0]]])
        out[str(n)] = {"bars": rows, "cur": None}
    return {"ticks": out, "big": []}


def serve(srv):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def send(self, code, body, ct="application/json"):
            b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        def api(self, m):
            u = urlparse(self.path)
            if u.path in ("/api/footprint", "/api/market-history"): return self.send(200, (FX / (u.path[5:] + ".json")).read_bytes())
            srv.log.append([m, self.path])
            r = srv(m, self.path)
            self.send(r["s"], r["b"])

        def do_GET(self):
            p = urlparse(self.path).path
            if p.startswith("/api/"): return self.api("GET")
            f = (R / p[len("/rtweb/"):]).resolve() if p.startswith("/rtweb/") else None
            if not f or R not in f.parents or not f.is_file(): return self.send(404, b"", "text/plain")
            self.send(200, f.read_bytes(), CT.get(f.suffix, "application/octet-stream"))

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n: self.rfile.read(n)
            if urlparse(self.path).path.startswith("/api/"): return self.api("POST")
            self.send(404, b"", "text/plain")
    h = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=h.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{h.server_address[1]}", h


def orders(log):
    """맞대는 요청 열(주문 경로 + 계좌 다시 받기) -- 대기 조회(status?asset=)는 뺀다: 읽기만이고, 실제 시계에선 응답 차례(늦게 온 옛 조회 → 3초 되풀이)에 따라 원본 화면도 횟수·자리가 달라진다(11-29 둘째 · 10번 중 2번)"""
    out = []
    for m, u in log:
        if not (u.startswith("/api/manual-") or u == "/api/binance-account?fresh=1"): continue
        if u.startswith("/api/manual-entry/status?asset="): continue
        out.append([m, u])
    return out


def multi_sub(a, b):
    """다중집합 a - b(차례 무시)"""
    c = Counter(map(tuple, b)); out = []
    for x in a:
        if c[tuple(x)]: c[tuple(x)] -= 1
        else: out.append(x)
    return out


posts = lambda l: [x for x in l if x[0] == "POST"]   # 주문을 바꾸는 요청(submit·wait-action·bracket·exit·amend -- 맞대는 /api/manual-* POST 전부)


def same_step(a, b):
    """한 묶음 안: POST 는 차례까지 · 나머지(조회·계좌 다시 받기)는 다중집합(같은 걸음 안 응답 차례로 바뀐다)"""
    return posts(a) == posts(b) and not multi_sub(a, b) and not multi_sub(b, a)


assert same_step([["GET", "a"], ["POST", "x"], ["GET", "b"]], [["GET", "b"], ["POST", "x"], ["GET", "a"]])
assert not same_step([["POST", "x"], ["POST", "y"]], [["POST", "y"], ["POST", "x"]]) and not same_step([["GET", "a"]], [["GET", "a"], ["GET", "a"]])


def acct_of(p, g):
    ymax, ymin = g[0], g[1]
    tp, sl = round(p + 0.45 * (ymax - p), 2), round(p - 0.45 * (p - ymin), 2)
    return {"ok": True, "exec_symbol": "ETHUSDC", "exec_symbols": {"eth": "ETHUSDC"}, "balances": {"USDC": {"margin": 1000, "available": 800, "wallet": 1000}},
            "positions": [{"symbol": "ETHUSDC", "side": "LONG", "qty": 0.5, "entry_price": round(p * 1.0005 - 1, 2), "mark_price": round(p * 1.0005, 2), "leverage": 10, "notional": 1500, "liquidation_price": round(p * 0.8, 2)}],
            "bracket_armed": {"ETHUSDC:LONG": {"lines": True, "tp_level": tp, "tp_price": round(tp * 1.0005, 3), "sl_level": sl, "sl_price": round(sl * 1.0005, 3), "sl_up": False, "tp_resting": True}}}


ext, fails = [], []
with sync_playwright() as pw:
    br = pw.chromium.launch(args=["--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"])

    def open_page(base, orders_on):
        ctx = br.new_context(viewport={"width": 1920, "height": 1080}, has_touch=True)   # 터치 화면 데스크톱(마우스도 그대로)
        ctx.add_cookies([{"name": "ui", "value": "rt", "url": base}])   # has_touch = pointer: coarse → index.html 이 휴대폰(원래 화면)으로 보낸다 -- 고른 화면 기억(쿠키 ui)으로 남는다
        pg = ctx.new_page()
        far = lambda u: urlparse(u).scheme in ("http", "https", "ws", "wss") and urlparse(u).hostname != "127.0.0.1"
        pg.on("request", lambda r: ext.append(r.url) if far(r.url) else None)
        pg.on("websocket", lambda w: ext.append(w.url) if far(w.url) else None)
        pg.on("console", lambda m: print("console:", m.text[:400]) if m.type == "error" and "panicked" in m.text else None)
        port = base.rsplit(":", 1)[1]
        pg.goto(f"{base}/rtweb/index.html?asset=eth&ws=ws://127.0.0.1:{port}/nows/{{sym}}@trade" + ("" if orders_on else "&orders=0"))
        pg.wait_for_function("() => window.rtui && window.rtui.page_boxes && window.rtui.page_boxes().length > 2", timeout=60000)
        return ctx, pg

    # 0) 끔: ?orders=0 이면 주문 단추 0 · 주문 요청 0
    s0 = Srv(acct_of(3000.0, [3100.0, 2900.0]))
    base, h0 = serve(s0)
    ctx, pg = open_page(base, False)
    pg.wait_for_timeout(3000)
    off_hits = json.loads(pg.evaluate("rtui.ord_hits()") or "[]")
    off_reqs = orders(s0.log)
    ctx.close(); h0.shutdown()
    if off_hits or off_reqs: fails.append(f"?orders=0 인데 주문 단추 {len(off_hits)} · 요청 {off_reqs}")

    # 1) 차트 자리·지금가 재기(계좌 없이)
    s1 = Srv({"ok": True, "exec_symbol": "ETHUSDC", "exec_symbols": {"eth": "ETHUSDC"}, "balances": {}, "positions": [], "bracket_armed": {}})
    base, h1 = serve(s1)
    ctx, pg = open_page(base, True)
    pg.wait_for_function("() => { const s = JSON.parse(rtui.ord_state() || '{}'); return s.geo && s.price > 0; }", timeout=60000)
    st = json.loads(pg.evaluate("rtui.ord_state()"))
    ctx.close(); h1.shutdown()
    g, p = st["geo"], st["price"]

    # 2) 계좌(롱 포지션 + 선 무장) 넣고 진짜 마우스로
    A = acct_of(p, g)
    srv = Srv(json.loads(json.dumps(A))); srv.ticks = tick_bars(p)
    base, h2 = serve(srv)
    ctx, pg = open_page(base, True)
    pg.wait_for_function("() => JSON.parse(rtui.ord_hits() || '[]').some((h) => h[0].startsWith('AmTag'))", timeout=60000)
    st2 = json.loads(pg.evaluate("rtui.ord_state()"))
    if st2["geo"] != g or st2["price"] != p: fails.append(f"차트 자리가 바뀌었다 {g}/{p} → {st2['geo']}/{st2['price']}")
    G = dict(zip(["ymax", "ymin", "mt", "pb", "ml", "cw", "e", "f"], g)); G0 = dict(G)   # G0 = 처음 자리(정답지 장면 · 틱 보기 뒤 G 는 주문 칸 자리)
    y_of = lambda v: G["f"] + G["mt"] + (G["ymax"] - v) * (G["pb"] - G["mt"]) / (G["ymax"] - G["ymin"])
    hits = lambda: json.loads(pg.evaluate("rtui.ord_hits()"))

    def at(name):
        for _ in range(60):   # 그 단추가 다음 장에 생길 때까지(응답 → 다시 그림) 3초까지
            for h in reversed(hits()):
                if h[0] == name: return h
            pg.wait_for_timeout(50)
        raise SystemExit(f"단추 없음: {name} -- {[h[0] for h in hits()]} · {pg.evaluate('rtui.ord_state()')} · 요청 {srv.log[-6:]}")
    steps, held, tsteps, clk = [], {}, [], {}

    def do(st):
        tsteps.append((time.time(), list(st)))
        a = st[0]
        if a == "wait": pg.wait_for_timeout(st[1]); steps.append(st); return
        if a == "down":
            name = {"am:tp": 'AmTag("tp", None)', "am:sl": 'AmTag("sl", None)', "lt:tp": 'LtTag("tp")', "lt:sl": 'LtTag("sl")', "lt:en": 'LtTag("en")'}[st[1]]
            h = at(name); x, y = round(h[1] + 10), round(h[2] + h[4] / 2)
            pg.mouse.move(x, y); pg.mouse.down(); held.update(x=x, y=y); steps.append(["down", st[1], y]); return
        if a == "move":
            y = round(y_of(st[2])) if len(st) > 2 else round(held["y"] + st[1])   # [move, dy] = 끈 만큼 · [move, 0, 가격] = 그 가격 자리
            pg.mouse.move(held["x"], y); held["y"] = y; steps.append(["move", y]); pg.wait_for_timeout(60); return
        if a == "up": pg.mouse.up(); steps.append(["up"]); pg.wait_for_timeout(250); return
        if a in ("kgo", "kclose"):   # 키보드: Tab 으로 그 단추까지(초점 = rtui ord_state.focus) → Enter
            want = "Go" if a == "kgo" else f"Close({float(st[1])})"
            pg.evaluate("document.querySelector('canvas').focus()")
            for _ in range(160):
                if json.loads(pg.evaluate("rtui.ord_state()")).get("focus") == want: break
                pg.keyboard.press("Tab"); pg.wait_for_timeout(20)
            else: raise SystemExit(f"초점 못 감: {want} -- {[h[0] for h in hits()]} · {pg.evaluate('rtui.ord_state()')} · 요청 {orders(srv.log)} · 걸음 {steps}")
            pg.keyboard.press("Enter"); steps.append(st); pg.wait_for_timeout(300); return
        if a == "tgo":   # 터치 탭(pointerdown touch → 접착 ord_pt)
            h = at("Go"); pg.touchscreen.tap(h[1] + h[3] / 2, h[2] + h[4] / 2); steps.append(st); pg.wait_for_timeout(300)
            if os.environ.get("E2E_DBG"): print("tgo", pg.evaluate("rtui.ord_state()"), orders(srv.log)[-3:])
            return
        if a == "badge":   # 차트 오른쪽 가격 배지 칸 · 진입선 높이(원본 hitSvg)
            b = A["bracket_armed"]["ETHUSDC:LONG"]; en = A["positions"][0]["entry_price"] / (b["sl_price"] / b["sl_level"])
            x, y = round(G["e"] + G["ml"] + G["cw"] + 8), round(y_of(en))
            pg.mouse.click(x, y); steps.append(["badge", y, 0, x]); pg.wait_for_timeout(300); return
        if a == "tick":   # 보기 «틱» → 주문 층이 주문 칸(2000틱) 자리로
            t = next(h for h in json.loads(pg.evaluate("rtui.test_hits()"))["tabs"] if h[4] == "View:tick")
            pg.mouse.click(t[0] + t[2] / 2, t[1] + t[3] / 2)
            pg.wait_for_function("() => { const s = JSON.parse(rtui.ord_state()); return s.tick && s.geo; }", timeout=20000)
            pg.wait_for_timeout(400)
            s2 = json.loads(pg.evaluate("rtui.ord_state()")); G2 = dict(zip(["ymax", "ymin", "mt", "pb", "ml", "cw", "e", "f"], s2["geo"]))
            if s2["geo"] == g: fails.append("틱 보기인데 주문 층 자리가 5분 차트 그대로")
            G.update(G2); steps.append(["geo", G2]); return
        if a == "tickzoom":   # 주문 칸 위 휠 확대(12-01) → 가격 축이 바뀌고 주문 층이 새 축을 따른다(정답지에도 새 자리)
            pg.mouse.move(round(G["e"] + G["ml"] + G["cw"] / 2), round(G["f"] + (G["mt"] + G["pb"]) / 2))
            for _ in range(5): pg.mouse.wheel(0, -400); pg.wait_for_timeout(120)   # 끝까지(12봉 -- 지어낸 봉은 19봉 주기라 몇 번만으론 범위가 같다)
            pg.wait_for_timeout(400)
            G3 = dict(zip(["ymax", "ymin", "mt", "pb", "ml", "cw", "e", "f"], json.loads(pg.evaluate("rtui.ord_state()"))["geo"]))
            if (G3["ymax"], G3["ymin"]) == (G["ymax"], G["ymin"]): fails.append("휠 확대 뒤에도 주문 칸 가격 축 그대로")
            G.update(G3); steps.append(["geo", G3]); return
        geo_now = lambda: dict(zip(["ymax", "ymin", "mt", "pb", "ml", "cw", "e", "f"], json.loads(pg.evaluate("rtui.ord_state()"))["geo"]))
        if a == "geochk":   # 들어간 선 꼬리표 끌기가 칸 이동(끌기 · 12-01)으로 새지 않았나 = 주문 칸 가격 축 그대로
            if geo_now() != G: fails.append(f"선 끌기가 칸을 옮겼다 {G} → {geo_now()}")
            steps.append(["wait", 0]); return
        if a == "tickpan":   # 주문 칸 빈 캔버스 잡고 끌기(12-01) → 창·가격 축 이동 · 주문 요청 없음 · 주문 층이 새 축을 따른다(정답지에도 새 자리)
            x, y = round(G["e"] + G["ml"] + 30), round(G["f"] + G["mt"] + 30)
            pg.mouse.move(x, y); pg.mouse.down()
            for k in range(1, 9): pg.mouse.move(x + 6 * k, y + 5 * k); pg.wait_for_timeout(30)
            pg.mouse.up(); pg.wait_for_timeout(400)
            G4 = geo_now()
            if (G4["ymax"], G4["ymin"]) == (G["ymax"], G["ymin"]): fails.append("빈 캔버스 끌기인데 주문 칸 가격 축 그대로")
            G.update(G4); steps.append(["geo", G4]); return
        name = {"toggle": lambda: f'Toggle("{st[1]}")', "go": lambda: "Go", "tx": lambda: "Tx", "taker": lambda: f'Taker("{st[1]}")', "cf": lambda: f"Cf({'true' if st[1] == 'go' else 'false'})",
                "act": lambda: f'Act(false, "{st[2]}", None)', "pm": lambda: "Pm", "close": lambda: f"Close({float(st[1])})", "pct": lambda: None}[a]()
        if a == "pct":
            h = next(x for x in hits() if x[0].startswith("Slider(true"))
            r = json.loads(h[0][len("Slider(true, "):-1])
            mx = 80.0; x = r[0] + (st[1] - 5.0) / (mx - 5.0) * r[2]   # 증거금 칸 = 5 ~ 가용/순자산(800/1000 → 80) · 5 눈금
            pg.mouse.click(x, r[1]); steps.append(st); pg.wait_for_timeout(250); return
        for _ in range(20):   # 자리가 두 장 잇달아 같을 때 누른다(응답 → 글 폭이 바뀌며 단추가 밀리는 사이를 피한다)
            h = at(name); pg.wait_for_timeout(120)
            if at(name) == h: break
        pg.mouse.click(h[1] + h[3] / 2, h[2] + h[4] / 2); clk[len(steps)] = [h]; steps.append(st); pg.wait_for_timeout(300)
        clk[len(steps) - 1] += [[x for x in hits() if x[0] == name], pg.evaluate("rtui.ord_state()")]   # 다른 묶음일 때 찍는다(누른 자리 · 300ms 뒤 그 단추 자리 · 상태)
        if os.environ.get("E2E_DBG") and a == "tx": print("tx", h, pg.evaluate("rtui.ord_state()"), [x for x in hits() if x[0] in ("Tx", 'LtTag("en")')], orders(srv.log)[-2:])

    plan = [["wait", 1800],
            ["down", "am:tp"], ["move", -20], ["up"],
            ["down", "am:sl"], ["move", 0, p + 0.2 * (G["ymax"] - p)], ["up"], ["cf", "go"],
            ["act", "x", "tp"], ["act", "x", "tp"], ["wait", 400],
            ["toggle", "SHORT"], ["wait", 900], ["pct", 25], ["wait", 900],
            ["down", "lt:en"], ["move", 0, p + 0.15 * (G["ymax"] - p)], ["up"], ["wait", 900],
            ["go"], ["wait", 400],
            ["down", "lt:tp"], ["move", 12], ["up"], ["wait", 400],
            ["taker", "market"], ["wait", 600], ["taker", "market"], ["wait", 1200],   # TAKER 답(바쁨 «…» → 글) 뒤 꼬리표 폭이 자리 잡은 다음 ✕
            ["tx"], ["wait", 600],
            ["pm"], ["close", 25], ["wait", 1300],
            ["wait", 3200], ["badge"], ["kclose", 50], ["wait", 1300],   # (늦게 온 옛 대기 조회가 지운 선을 되살려도 3초 조회가 다시 지운다) 차트 진입 배지 → MANAGE 막대 → 키보드 청산(src ep-key)
            ["toggle", "SHORT"], ["wait", 900], ["kgo"], ["kgo"], ["wait", 2500],   # 키보드 진입 = 두 번(첫 Enter = 확인 · 둘째 = 보냄)
            ["toggle", "SHORT"], ["wait", 900], ["tgo"], ["tgo"], ["wait", 2500],   # 터치 진입 = 두 번
            ["tick"], ["down", "am:tp"], ["move", -20], ["up"], ["wait", 600], ["geochk"],   # 틱 보기 주문 칸 위 들어간 선 끌기 → 수정(칸은 안 옮겨짐)
            ["tickpan"], ["tickzoom"], ["down", "am:sl"], ["move", 15], ["up"], ["wait", 600], ["geochk"]]   # 빈 캔버스 끌기 · 휠 확대 뒤 새 가격 축에서 손절선 끌기 → 수정
    for _ in range(100):   # 첫 대기 조회(켠 뒤 1.5초 -- 원본 setTimeout(manualWaitPoll, 1500))가 나간 뒤에 손을 댄다(정답지 첫 걸음 wait 1800 과 같은 차례)
        if any(u.startswith("/api/manual-entry/status?asset=") for _, u in srv.log): break
        pg.wait_for_timeout(50)
    # 3) 정답지(원본 app.js · 같은 Srv 함수 · rtui 가 그린 자리·지금가 · 지어낸 계좌)를 걸음마다 함께: rtui 걸음(실제로 쓴 y) → 같은 걸음을 정답지에 →
    #    정답지가 지금까지 보낸 요청을 rtui 도 다 보내고 답을 다 받을 때까지(ord_state.inflight 0 · 20초까지) 기다린 뒤 다음 걸음
    #    (고정 대기만으로는 부하 때 응답이 다음 걸음 뒤로 밀렸다 -- 11-30 10번 중 3번). 맞대기 = 묶음(wait 로 끝나는 걸음들 -- rtui 걸음은 누른 뒤 300ms 등 실제 시간이 들어
    #    정답지의 다음 wait 에 나갈 미룬 조회(preview 등)가 누른 걸음 안에서 나간다)마다.
    gs = Srv(json.loads(json.dumps(A)))
    jp, jerr = ord_js.page({"geo": G0, "now": time.time() * 1000, "scenes": []}, br, gs)
    ord_js.setup(jp, {"name": "e2e", "acct": A, "price": p, "store": {}, "resp": {}})
    base, wcum, lost, per, seg = len(srv.log), [], [], [], [[], 0, []]   # lost = 시한 넘도록 안 온 요청(다음 걸음부터는 안 기다린다 -- 묶음 맞대기가 잡는다) · per = 묶음마다 [[(번호, 걸음)..], rtui 요청(먼저 = 끝 자리), 정답지 요청]
    for stp in plan:
        do(stp)
        w = orders(ord_js.step(jp, steps[-1])["reqs"]); wcum += w
        t0 = time.time()
        while True:
            end = len(srv.log)
            owe = multi_sub(multi_sub(wcum, lost), orders(srv.log[base:end]))
            if not owe and json.loads(pg.evaluate("rtui.ord_state()"))["inflight"] == 0 and end == len(srv.log): break
            if time.time() - t0 > 20: lost += owe; break
            pg.wait_for_timeout(30)
        seg[0].append((len(steps) - 1, steps[-1])); seg[2] += w
        if stp[0] == "wait":
            seg[1] = end; per.append(seg); seg = [[], 0, []]
            if os.environ.get("E2E_DBG"): print(f"묶음 {len(per)} · 걸음 {len(steps)} · 요청 {len(orders(srv.log))}/{len(wcum)}", file=sys.stderr, flush=True)
    if seg[0]: per.append(seg)
    pg.wait_for_timeout(1000); per[-1][1] = len(srv.log)   # 마지막 묶음 = 끝난 뒤 늦게 온 것까지
    for x in per: x[1], base = orders(srv.log[base:x[1]]), x[1]
    tl = srv.tl
    shot = pg.screenshot()
    (W / "tmp").mkdir(exist_ok=True); (W / "tmp/ord_e2e.png").write_bytes(shot)
    ctx.close(); h2.shutdown(); jp.close()
    br.close()
if jerr: fails.append("정답지 페이지 오류: " + "; ".join(jerr[:3]))

got, want = [x for st in per for x in st[1]], [x for st in per for x in st[2]]
print("rtui 요청", len(got), "· 정답지", len(want), "· 걸음", len(steps), "· 바깥 요청", len(ext))
bad = [x for x in per if not same_step(x[1], x[2])]
for st, a, b in bad:
    print(f"✗ 걸음 {st[0][0]}~{st[-1][0]} {[x[1] for x in st]}: 빠짐 {multi_sub(b, a)} · 늘어남 {multi_sub(a, b)}" + ("" if posts(a) == posts(b) else f" · 주문 POST 차례 rtui {posts(a)} | js {posts(b)}"))
for st, a, b in bad:
    for i, _ in st:
        if i in clk: print(f"  걸음 {i} 누름", *clk[i])
if bad:
    fails.append(f"요청이 다른 묶음 {len(bad)}")
    if os.environ.get("E2E_DBG"):
        for t, *x in sorted([(t, "걸음", s) for t, s in tsteps] + [(t, m, u) for t, m, u in tl if "/manual-" in u or "fresh=1" in u]): print(f"  {t % 1000:8.3f}", *[str(v)[:110] for v in x])
if ext: fails.append(f"127.0.0.1 밖 요청 {len(ext)}: {ext[:3]}")
if len(want) < 12: fails.append(f"요청이 너무 적다({len(want)})")
for x in got: print("  ", x[0], x[1][:150])
if fails: raise SystemExit("실패: " + " · ".join(fails))
print("통과: 끝에서 끝 걸음마다 요청 == 원본 정답지 · ?orders=0 끔 확인 · 바깥 요청 0")
