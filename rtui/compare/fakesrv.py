"""127.0.0.1 가짜 서버(한 화면 실데이터 캡처 · page_onepage.py · page_layout.py): 서버 rtserve 에서 GET 으로 받아 둔 응답(cap.json -- 저장소 밖) + 허브 /rt 녹화 다시 틀기 + 지어낸 계좌.
cap.json = {"t_ms": 받은 시각, "get": {"/api/..?q": [상태, 글]}, "hub": [허브 글..]} -- 같은 경로의 쿼리가 다르면 경로만 같은 첫 응답을 준다(since 처럼 바뀌는 쿼리).
/dashboard/live/* = 작업 폴더 원본(읽기만) · /rtweb/* = rtui/(index.html · dist) · 그 밖 404. 바깥 접속 없음(부르는 쪽이 네트워크 없는 이름공간에서 돌린다)."""
import base64, hashlib, json, pathlib, socket, struct, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

CT = {".js": "application/javascript", ".mjs": "application/javascript", ".css": "text/css", ".html": "text/html", ".png": "image/png", ".svg": "image/svg+xml",
      ".wasm": "application/wasm", ".json": "application/json", ".ttf": "font/ttf", ".woff2": "font/woff2", "": "text/plain"}


def ws_frame(text):
    b = text.encode()
    n = len(b)
    head = bytes([0x81]) + (bytes([n]) if n < 126 else bytes([126]) + struct.pack(">H", n) if n < 65536 else bytes([127]) + struct.pack(">Q", n))
    return head + b


def start(wt, cap, acct, log=None, hub=True):
    """→ (기본 주소, 서버) · log = 받은 /api 경로를 넣을 목록 · hub = /rt 녹화를 틀까(False 면 404)"""
    wt, cap = pathlib.Path(wt), json.loads(pathlib.Path(cap).read_text())
    by_path = {}
    for u, v in cap["get"].items():
        by_path.setdefault(u.split("?")[0], v)
    live, rt = wt / "dashboard/live", wt / "rtui"

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass

        def send(self, code, body, ct="application/json"):
            b = body if isinstance(body, bytes) else body.encode()
            self.send_response(code); self.send_header("Content-Type", ct); self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

        def file(self, root, rel):
            f = (root / rel).resolve()
            if root.resolve() not in f.parents or not f.is_file() or f.name == "sw.js": return self.send(404, b"", "text/plain")
            self.send(200, f.read_bytes(), CT.get(f.suffix, "application/octet-stream"))

        def do_POST(self): self.send(405, "{}")

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/rt" and self.headers.get("Upgrade", "").lower() == "websocket":
                if not hub: return self.send(404, "{}")
                return self.hub()
            if u.path == "/api/events": return self.sse()
            if u.path.startswith("/api/"):
                if log is not None: log.append(self.path)
                if u.path == "/api/binance-account": return self.send(200, json.dumps(acct))
                s, b = cap["get"].get(self.path) or by_path.get(u.path) or (404, "{}")
                return self.send(s or 502, b)
            if u.path.startswith("/dashboard/live/"): return self.file(live, u.path[len("/dashboard/live/"):] or "index.html")
            if u.path.startswith("/rtweb/"): return self.file(rt, u.path[len("/rtweb/"):] or "index.html")
            self.send(404, b"", "text/plain")

        def sse(self):
            """원본 화면 SSE /api/events 한 번(세션 = 받아 둔 /api/state · 켜진 코인 = rtui inp.rs ASSETS -- 서버가 HYPE 를 숨긴 것과 같게) -- 열어 둔다"""
            st = json.loads((cap["get"].get("/api/state") or [0, "{}"])[1])
            msg = json.dumps({"state": st, "assets": ["eth", "btc", "sol", "xrp", "sndk", "soxl", "skhynix", "mu"]})
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store"); self.end_headers()
            try:
                self.wfile.write(f"data: {msg}\n\n".encode()); self.wfile.flush()
                while True: time.sleep(5); self.wfile.write(b": k\n\n"); self.wfile.flush()
            except OSError:
                pass
            self.close_connection = True

        def hub(self):
            k = base64.b64encode(hashlib.sha1((self.headers["Sec-WebSocket-Key"] + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
            self.send_response(101); self.send_header("Upgrade", "websocket"); self.send_header("Connection", "Upgrade"); self.send_header("Sec-WebSocket-Accept", k); self.end_headers(); self.wfile.flush()
            c = self.connection
            try:
                c.settimeout(10); c.recv(4096)   # 첫 메시지(구독) -- 녹화는 ethusdt 하나
                for m in cap["hub"]: c.sendall(ws_frame(m))
                c.settimeout(None)
                while c.recv(4096): pass   # 열어 둔다(끊으면 다시 붙어 스냅숏부터)
            except OSError:
                pass
            self.close_connection = True

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}", srv


def clock(t_ms):
    """페이지 시계 = 받은 시각(두 화면 같은 순간)"""
    return "(() => { const OFF = %d - Date.now(), RD = Date; class D extends RD { constructor(...a) { if (a.length) super(...a); else super(RD.now() + OFF); } static now() { return RD.now() + OFF; } } window.Date = D; })();" % t_ms
