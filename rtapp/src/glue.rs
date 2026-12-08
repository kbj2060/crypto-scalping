//! 네이티브 접착(설계 §2-1) -- rtui 가 내놓는 할 일(feed::Req)을 HTTP·웹소켓으로 하고 답을 돌려준다. 웹 접착(rtui/index.html rtui_io)과 같은 규칙:
//!   같은 주소 GET 이 오는 중이면 새로 안 묻고 기다리는 카드에 같이 준다 · 20초 제한 · 실패 = None(틱 봉은 «HTTP n» · 체결 버블은 «400») · 소켓은 카드 차례마다 하나.
//! 주소·머리(토큰 A)는 저장소에 없다: 실행 때 환경 변수, 없으면 빌드 때 환경 변수(APK 에 박힌다) -- RTAPP_API(https://… 끝 / 없이) · RTAPP_HDR(«이름: 값; 이름: 값») · RTAPP_TRADE_WS(체결 소켓 바꿔치기 · 시험용).
//! ponytail: 토큰이 APK 안 글자다(내 폰 전용 디버그 빌드) -- 배포 전 Kotlin Keystore 로(설계 §4). 요청마다 스레드 하나 -- 초당 십여 개 수준이라 충분 · 늘면 일꾼 풀로.
//! ponytail: 앱이 뒤로 가도 소켓 스레드는 읽는다(화면이 안 돌아 쌓이기만) -- 안드로이드 pause/resume 에 맞춰 닫기는 A2.
use eframe::egui;
use rtui::feed::Req;
use std::collections::HashMap;
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::time::Duration;
use tungstenite::{client::IntoClientRequest, http::{HeaderName, HeaderValue}, stream::MaybeTlsStream, Message};

pub struct Cfg { pub api: String, pub trade_ws: Option<String>, pub headers: Vec<(String, String)> }
impl Cfg {
    pub fn load() -> Option<Cfg> {
        let get = |k: &str, built: Option<&'static str>| std::env::var(k).ok().or(built.map(String::from)).filter(|s| !s.is_empty());
        let api = get("RTAPP_API", option_env!("RTAPP_API"))?.trim_end_matches('/').to_string();
        Some(Cfg { api, trade_ws: get("RTAPP_TRADE_WS", option_env!("RTAPP_TRADE_WS")), headers: headers(&get("RTAPP_HDR", option_env!("RTAPP_HDR")).unwrap_or_default()) })
    }
    /// 허브 등 «/» 로 시작하는 소켓 주소 = 같은 서버의 ws(s)
    fn ws_base(&self) -> String { self.api.replacen("http", "ws", 1) }
}
fn headers(s: &str) -> Vec<(String, String)> { s.split(';').filter_map(|kv| kv.split_once(':')).map(|(k, v)| (k.trim().to_string(), v.trim().to_string())).filter(|(k, _)| !k.is_empty()).collect() }

/// 화면으로 돌아가는 것
pub enum Ev { Get { at: usize, kind: String, body: Option<String> }, Ws { at: usize, text: String }, WsClose { at: usize } }
/// 머리 줄 꼬리표(설계 띠 규칙): 인증 실패 = 401·403·3xx·JSON 자리에 HTML · 끊김 = 연결 실패·5xx·408·429
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Link { Wait, Ok, Down, Auth }

/// 새 판(설계 §5): 서버 /rtweb/app/rtapp.ver(판 번호 한 줄)가 이 빌드의 번호(RTAPP_VER · build.sh 가 넣는다)보다 크면 New → 누르면 rtapp.apk 를 받아 Ready(파일)
#[derive(Clone, PartialEq, Debug)]
pub enum Upd { No, New, Loading, Ready(std::path::PathBuf), Fail }
/// 인증 실패(HTML)·없는 파일·같은 판 = 새 판 아님
pub fn newer(status: u16, body: &str, mine: u64) -> bool { status == 200 && body.trim().parse::<u64>().is_ok_and(|v| v > mine) }

enum Msg { Done { url: String, status: Option<u16>, text: String, why: String }, Ord { kind: String, body: Option<String> }, Ws { at: usize, id: u64, text: String }, WsClose { at: usize, id: u64 } }

pub struct Glue {
    cfg: Cfg, agent: ureq::Agent, tx: Sender<Msg>, rx: Receiver<Msg>, ctx: egui::Context,
    waiting: HashMap<String, Vec<(usize, String)>>,
    ws: HashMap<usize, (u64, Sender<String>)>, ws_id: u64,
    /** 내가 못 하는 할 일(Store -- lib.rs 가 가져가 앱 저장에 적는다) */ pub kept: Vec<serde_json::Value>, /** 계좌 메모·오답노트(rtui::inp) 답 줄 */ itx: Sender<(String, Option<String>)>, irx: Receiver<(String, Option<String>)>,
    pub link: Link,
    /// 마지막으로 잘 안 된 답의 까닭(«HTTP 404» · 오류 글) -- 머리 줄 꼬리표 옆에 보인다(폰에는 로그 창이 없다)
    pub why: String,
    /** 이 빌드의 판 번호(0 = 번호 없는 빌드 -- 새 판을 안 본다) · 새 판 상태 · 마지막으로 본 시각 */ pub ver: u64, pub upd: Upd, upd_at: f64, utx: Sender<Upd>, urx: Receiver<Upd>,
}

/// 응답 → 카드에 줄 글(웹 접착의 read 와 같은 규칙)
pub fn body_for(kind: &str, status: Option<u16>, text: &str) -> Option<String> {
    let s = status?;
    if (200..300).contains(&s) { return Some(text.to_string()); }
    if kind == "TickBars" { return Some(format!("HTTP {s}")); }
    (kind.starts_with("Bbm") && s == 400).then(|| "400".to_string())
}
pub fn link_for(status: Option<u16>, text: &str) -> Option<Link> {
    match status {
        None => Some(Link::Down),
        Some(401 | 403) | Some(300..=399) => Some(Link::Auth),
        Some(200..=299) => Some(if text.trim_start().starts_with('<') { Link::Auth } else { Link::Ok }),
        Some(408 | 429) | Some(500..=599) => Some(Link::Down),
        _ => None, // 그 밖 4xx = 그 주소만의 일(안 모으는 코인 등) -- 연결 상태는 그대로
    }
}

impl Glue {
    pub fn new(cfg: Cfg, ctx: egui::Context) -> Self {
        let (tx, rx) = channel();
        let agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(20))).http_status_as_error(false).max_redirects(0).max_redirects_will_error(false).build().new_agent();
        let (itx, irx) = channel();
        let (utx, urx) = channel();
        let ver = option_env!("RTAPP_VER").and_then(|v| v.parse().ok()).unwrap_or(0);
        Glue { kept: vec![], cfg, agent, tx, rx, ctx, itx, irx, waiting: HashMap::new(), ws: HashMap::new(), ws_id: 0, link: Link::Wait, why: String::new(), ver, upd: Upd::No, upd_at: f64::MIN, utx, urx }
    }
    /// 매 장: 받기 결과를 거두고, 10분마다 새 판이 있는지 묻는다
    pub fn upd_check(&mut self, now: f64) {
        while let Ok(u) = self.urx.try_recv() { self.upd = u; }
        if self.ver == 0 || self.upd != Upd::No || now - self.upd_at < 600_000.0 { return; }
        self.upd_at = now;
        let (agent, tx, ctx, hs, url, mine) = (self.agent.clone(), self.utx.clone(), self.ctx.clone(), self.cfg.headers.clone(), format!("{}/rtweb/app/rtapp.ver", self.cfg.api), self.ver);
        std::thread::spawn(move || {
            let mut q = agent.get(&url);
            for (k, v) in &hs { q = q.header(k, v); }
            if let Ok(mut r) = q.call() && newer(r.status().as_u16(), &r.body_mut().read_to_string().unwrap_or_default(), mine) { let _ = tx.send(Upd::New); ctx.request_repaint(); }
        });
    }
    /// 새 판 받기(칩을 누른 뒤) → dir/rtapp.apk. 다 받은 뒤에 이름을 바꾼다(반쪽 파일을 설치 화면에 안 넘긴다)
    /// ponytail: 내용 해시는 안 본다(TLS + 서명이 다른 APK 는 안드로이드가 거절) · 끊기면 처음부터 다시 · 제한 10분
    pub fn upd_get(&mut self, dir: std::path::PathBuf) {
        if !matches!(self.upd, Upd::New | Upd::Fail) { return; }
        self.upd = Upd::Loading;
        let (agent, tx, ctx, hs, url) = (self.agent.clone(), self.utx.clone(), self.ctx.clone(), self.cfg.headers.clone(), // ?t = 받을 때마다 다른 주소: Cloudflare 가 .apk 를 4시간 캐시한다(판 번호는 새것인데 파일은 옛 판이 와서 «설치해도 그대로» -- 12-08 실기 · 거점마다 캐시가 따로)
            format!("{}/rtweb/app/rtapp.apk?t={}", self.cfg.api, std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())));
        std::thread::spawn(move || {
            let run = || -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
                let mut q = agent.get(&url);
                for (k, v) in &hs { q = q.header(k, v); }
                let mut r = q.config().timeout_global(Some(Duration::from_secs(600))).build().call()?;
                if r.status().as_u16() != 200 { return Err("상태".into()); }
                let (part, done) = (dir.join("rtapp.apk.part"), dir.join("rtapp.apk"));
                std::io::copy(&mut r.body_mut().as_reader(), &mut std::fs::File::create(&part)?)?;
                let mut head = [0u8; 2];
                std::io::Read::read_exact(&mut std::fs::File::open(&part)?, &mut head)?;
                if &head != b"PK" { return Err("APK 아님".into()); } // 인증 화면(HTML) 등
                std::fs::rename(&part, &done)?;
                Ok(done)
            };
            let _ = tx.send(run().map_or(Upd::Fail, Upd::Ready));
            ctx.request_repaint();
        });
    }
    /// 코인을 바꿀 때: 오는 중인 답은 버리고(기다리는 카드가 없으면 안 나눠 준다) 소켓은 닫는다(보내는 쪽이 사라지면 스레드가 닫는다)
    pub fn reset(&mut self) { self.waiting.clear(); self.ws.clear(); }
    pub fn api(&self) -> &str { &self.cfg.api }
    pub fn trade_ws(&self) -> Option<&str> { self.cfg.trade_ws.as_deref() }

    /// 계좌 메모·오답노트(rtui::inp)의 받기·올리기 → 답을 inp 에 돌려준다(올리기 답 = {"s":상태,"b":본문} 글 -- 웹과 같은 모양) · 우리 서버 주소만 보낸다(토큰 머리가 실린다)
    pub fn inp(&mut self, now: f64) {
        while let Ok((kind, body)) = self.irx.try_recv() { rtui::inp::with(|s| s.on_get(&kind, body.as_deref(), now, &self.cfg.api)); }
        for r in rtui::inp::take_out() {
            let (post, q) = match (r.get("Post"), r.get("Get")) { (Some(q), _) => (true, q), (_, Some(q)) => (false, q), _ => { self.kept.push(r); continue } }; // Store = 앱 저장(lib.rs store_put 이 가져간다) · Push = 브라우저 것
            let (Some(kind), Some(url)) = (q["kind"].as_str().map(String::from), q["url"].as_str().map(String::from)) else { continue };
            if !url.starts_with(&format!("{}/", self.cfg.api)) { continue; }
            let body = q["body"].as_str().unwrap_or_default().to_string();
            let (agent, tx, ctx, hs) = (self.agent.clone(), self.itx.clone(), self.ctx.clone(), self.cfg.headers.clone());
            std::thread::spawn(move || {
                let out = if post {
                    let mut q = agent.post(&url).header("Content-Type", "application/json");
                    for (k, v) in &hs { q = q.header(k, v); }
                    q.send(body).ok().map(|mut r| serde_json::json!({"s": r.status().as_u16(), "b": r.body_mut().read_to_string().unwrap_or_default()}).to_string())
                } else {
                    let mut q = agent.get(&url);
                    for (k, v) in &hs { q = q.header(k, v); }
                    q.call().ok().and_then(|mut r| r.body_mut().read_to_string().ok())
                };
                let _ = tx.send((kind, out));
                ctx.request_repaint();
            });
        }
    }

    /// 주문 문(설계 §2-1 Ord): rtui 주문 층(ord.rs)의 할 일을 보낸다 -- 주문이 서버로 나가는 길은 여기 한 곳. 주문 층은 지문으로 연 뒤에만 켜진다(lib.rs · 꺼져 있으면 할 일이 없다)
    /// 답(차례 0 카드로): Ord = {"s":상태,"b":글}(웹 접착과 같은 모양) · Get = 글 · 끊김 = None. 우리 서버 주소·GET/POST 만 보낸다
    /// ponytail: 읽기와 같은 토큰으로 나간다 -- 주문 전용 토큰(Cloudflare 에서 주문 경로 분리 · 설계 §4)은 사용자 쪽 설정 뒤에 · Store(주문 칸 기억)는 앱 저장이 생기면
    pub fn ord(&mut self, reqs: Vec<serde_json::Value>) {
        for r in reqs {
            let (wrap, q) = match (r.get("Ord"), r.get("Get")) { (Some(q), _) => (true, q), (_, Some(q)) => (false, q), _ => continue };
            let (Some(kind), Some(url)) = (q["kind"].as_str().map(String::from), q["url"].as_str().map(String::from)) else { continue };
            let post = match q["method"].as_str().unwrap_or("GET") { "GET" => false, "POST" => true, _ => continue };
            if !url.starts_with(&format!("{}/", self.cfg.api)) { continue; }
            let (agent, tx, ctx, hs) = (self.agent.clone(), self.tx.clone(), self.ctx.clone(), self.cfg.headers.clone());
            std::thread::spawn(move || {
                let call = || {
                    let mut r = if post { let mut q = agent.post(&url); for (k, v) in &hs { q = q.header(k, v); } q.send_empty().ok()? }
                                else { let mut q = agent.get(&url); for (k, v) in &hs { q = q.header(k, v); } q.call().ok()? };
                    Some((r.status().as_u16(), r.body_mut().read_to_string().unwrap_or_default()))
                };
                let body = call().and_then(|(s, b)| if wrap { Some(serde_json::json!({"s": s, "b": b}).to_string()) } else { (200..300).contains(&s).then_some(b) });
                let _ = tx.send(Msg::Ord { kind, body });
                ctx.request_repaint();
            });
        }
    }

    /// 카드 at 의 할 일 -- ws = 이 카드가 소켓 주인인가(아니면 소켓 할 일은 버린다 · page.rs owns_ws)
    pub fn exec(&mut self, at: usize, reqs: Vec<Req>, ws: bool) {
        for r in reqs {
            match r {
                Req::Get { kind, url } => {
                    let kind = format!("{kind:?}");
                    if let Some(w) = self.waiting.get_mut(&url) { w.push((at, kind)); continue; }
                    self.waiting.insert(url.clone(), vec![(at, kind)]);
                    let (agent, tx, ctx, hs) = (self.agent.clone(), self.tx.clone(), self.ctx.clone(), self.cfg.headers.clone());
                    std::thread::spawn(move || {
                        let mut q = agent.get(&url);
                        for (k, v) in &hs { q = q.header(k, v); }
                        // 스레드가 죽어도 답은 간다(안 가면 그 주소는 영영 «오는 중»)
                        let (status, text, why) = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| q.call())) {
                            Ok(Ok(mut r)) => { let s = r.status().as_u16(); (Some(s), r.body_mut().read_to_string().unwrap_or_default(), format!("HTTP {s}")) }
                            Ok(Err(e)) => (None, String::new(), e.to_string()),
                            Err(_) => (None, String::new(), "요청 스레드 죽음".into()),
                        };
                        let _ = tx.send(Msg::Done { url, status, text, why });
                        ctx.request_repaint();
                    });
                }
                Req::WsOpen(u) if ws => {
                    let own = u.starts_with('/'); // 우리 서버 소켓만 토큰 머리를 싣는다(거래소 체결 소켓에 토큰을 보내지 않는다)
                    let url = if own { format!("{}{u}", self.cfg.ws_base()) } else { u };
                    self.ws_id += 1;
                    let (id, (stx, srx)) = (self.ws_id, channel());
                    self.ws.insert(at, (id, stx));
                    let (tx, ctx, hs) = (self.tx.clone(), self.ctx.clone(), if own { self.cfg.headers.clone() } else { vec![] });
                    std::thread::spawn(move || { let _ = ws_run(&url, &hs, at, id, srx, &tx, &ctx); let _ = tx.send(Msg::WsClose { at, id }); ctx.request_repaint(); });
                }
                Req::WsSend(t) if ws => if let Some((_, s)) = self.ws.get(&at) { let _ = s.send(t); },
                Req::WsClose if ws => { self.ws.remove(&at); } // 보내는 쪽이 사라지면 스레드가 닫는다
                _ => {}
            }
        }
    }

    /// 온 답들(매 장) -- 옛 소켓의 글·닫힘은 버린다
    pub fn poll(&mut self) -> Vec<Ev> {
        let mut out = vec![];
        while let Ok(m) = self.rx.try_recv() {
            match m {
                Msg::Done { url, status, text, why } => {
                    let l = link_for(status, &text);
                    if l != Some(Link::Ok) { self.why = why.chars().take(60).collect(); }
                    if let Some(l) = l { self.link = l; }
                    for (at, kind) in self.waiting.remove(&url).unwrap_or_default() { let body = body_for(&kind, status, &text); out.push(Ev::Get { at, kind, body }); }
                }
                Msg::Ord { kind, body } => out.push(Ev::Get { at: 0, kind, body }),
                Msg::Ws { at, id, text } => if self.ws.get(&at).is_some_and(|w| w.0 == id) { out.push(Ev::Ws { at, text }); },
                Msg::WsClose { at, id } => if self.ws.get(&at).is_some_and(|w| w.0 == id) { self.ws.remove(&at); out.push(Ev::WsClose { at }); },
            }
        }
        out
    }
}

fn ws_run(url: &str, hs: &[(String, String)], at: usize, id: u64, rx: Receiver<String>, tx: &Sender<Msg>, ctx: &egui::Context) -> Result<(), Box<dyn std::error::Error>> {
    let mut req = url.into_client_request()?;
    for (k, v) in hs { req.headers_mut().insert(HeaderName::from_bytes(k.as_bytes())?, HeaderValue::from_str(v)?); }
    let (mut s, _) = tungstenite::connect(req)?;
    // 읽기를 0.1초마다 풀어 보낼 글·닫기를 본다
    let t = Some(Duration::from_millis(100));
    match s.get_mut() { MaybeTlsStream::Plain(p) => p.set_read_timeout(t)?, MaybeTlsStream::Rustls(r) => r.get_mut().set_read_timeout(t)?, _ => {} }
    loop {
        loop {
            match rx.try_recv() { Ok(t) => s.send(Message::text(t))?, Err(TryRecvError::Empty) => break, Err(TryRecvError::Disconnected) => { let _ = s.close(None); return Ok(()); } }
        }
        match s.read() {
            Ok(Message::Text(t)) => { tx.send(Msg::Ws { at, id, text: t.to_string() })?; ctx.request_repaint(); }
            Ok(Message::Close(_)) => return Ok(()),
            Ok(_) => {}
            Err(tungstenite::Error::Io(e)) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
            Err(e) => return Err(e.into()),
        }
    }
}

#[cfg(test)]
mod t {
    use super::*;
    use std::io::{Read, Write};

    #[test]
    fn rules() {
        assert_eq!(headers("A: 1; B-C: x:y ;"), vec![("A".to_string(), "1".to_string()), ("B-C".to_string(), "x:y".to_string())]);
        assert_eq!(body_for("Mc", Some(200), "{}"), Some("{}".into()));
        assert_eq!((body_for("Mc", Some(503), "x"), body_for("Mc", None, "")), (None, None));
        assert_eq!((body_for("TickBars", Some(503), "x"), body_for("TickBars", None, "")), (Some("HTTP 503".into()), None));
        assert_eq!((body_for("BbmTape", Some(400), ""), body_for("BbmTape", Some(404), "")), (Some("400".into()), None));
        assert_eq!([link_for(None, ""), link_for(Some(403), ""), link_for(Some(302), ""), link_for(Some(200), " <html>"), link_for(Some(200), "{}"), link_for(Some(502), ""), link_for(Some(404), "")],
                   [Some(Link::Down), Some(Link::Auth), Some(Link::Auth), Some(Link::Auth), Some(Link::Ok), Some(Link::Down), None]);
    }

    /// 새 판: 가짜 서버의 판 번호가 내 것보다 크면 New → 받으면 파일이 그대로 → Ready · 같은 판이면 그대로 No · APK 가 아니면(인증 화면) Fail
    #[test]
    fn upd_roundtrip() {
        assert_eq!([newer(200, "8\n", 7), newer(200, "7", 7), newer(403, "8", 7), newer(200, "<html>", 7)], [true, false, false, false]);
        let serve = |apk: &'static [u8]| {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            std::thread::spawn(move || for s in l.incoming() {
                let mut s = s.unwrap();
                let mut buf = [0u8; 2048];
                let n = s.read(&mut buf).unwrap();
                let q = String::from_utf8_lossy(&buf[..n]).to_string();
                let body: &[u8] = if q.starts_with("GET /rtweb/app/rtapp.ver ") { b"8\n" } else if q.starts_with("GET /rtweb/app/rtapp.apk?t=") && q.to_lowercase().contains("x-token: abc") { apk } else { b"" };
                write!(s, "HTTP/1.1 {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", if body.is_empty() { "404 Not Found" } else { "200 OK" }, body.len()).unwrap();
                s.write_all(body).unwrap();
            });
            Glue::new(Cfg { api: format!("http://127.0.0.1:{port}"), trade_ws: None, headers: headers("X-Token: abc") }, egui::Context::default())
        };
        let wait = |g: &mut Glue, want: fn(&Upd) -> bool| { for _ in 0..100 { g.upd_check(0.0); if want(&g.upd) { return; } std::thread::sleep(Duration::from_millis(30)); } panic!("새 판 상태 {:?}", g.upd) };
        let dir = std::env::temp_dir().join(format!("rtapp-upd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut g = serve(b"PK\x03\x04apk");
        g.ver = 8;
        g.upd_check(0.0);
        std::thread::sleep(Duration::from_millis(300));
        g.upd_check(1.0);
        assert_eq!(g.upd, Upd::No, "같은 판");
        (g.ver, g.upd_at) = (7, f64::MIN);
        wait(&mut g, |u| *u == Upd::New);
        g.upd_get(dir.clone());
        wait(&mut g, |u| matches!(u, Upd::Ready(_)));
        assert_eq!(std::fs::read(dir.join("rtapp.apk")).unwrap(), b"PK\x03\x04apk");
        let mut g = serve(b"<html>login</html>");
        g.upd = Upd::New;
        g.upd_get(dir.clone());
        wait(&mut g, |u| *u == Upd::Fail);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// 가짜 서버 하나로: 토큰 머리가 실린다 · 같은 주소를 두 카드가 물으면 한 번만 가고 둘 다 받는다 · 인증 실패 = 꼬리표
    #[test]
    fn get_roundtrip() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let (seen_tx, seen) = channel();
        std::thread::spawn(move || for s in l.incoming() {
            let mut s = s.unwrap();
            let mut buf = [0u8; 2048];
            let n = s.read(&mut buf).unwrap();
            let q = String::from_utf8_lossy(&buf[..n]).to_string();
            let (code, body) = if q.to_lowercase().contains("x-token: abc") { ("200 OK", "{\"ok\":true}") } else { ("403 Forbidden", "no") };
            std::thread::sleep(Duration::from_millis(150)); // 둘째 물음이 «오는 중»에 걸리게
            write!(s, "HTTP/1.1 {code}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            seen_tx.send(q.lines().next().unwrap_or("").to_string()).unwrap();
        });
        let wait = |g: &mut Glue, n: usize| { let mut v = vec![]; for _ in 0..100 { v.extend(g.poll()); if v.len() >= n { break; } std::thread::sleep(Duration::from_millis(30)); } v };
        let url = format!("http://127.0.0.1:{port}/api/market-context?asset=eth");
        let get = || vec![Req::Get { kind: rtui::feed::Kind::Mc, url: url.clone() }];
        let mut g = Glue::new(Cfg { api: format!("http://127.0.0.1:{port}"), trade_ws: None, headers: headers("X-Token: abc") }, egui::Context::default());
        g.exec(2, get(), false);
        g.exec(3, get(), false);
        let ev = wait(&mut g, 2);
        assert_eq!(ev.len(), 2);
        assert!(ev.iter().all(|e| matches!(e, Ev::Get { kind, body: Some(b), .. } if kind == "Mc" && b == "{\"ok\":true}")));
        assert_eq!(seen.try_iter().count(), 1, "같은 주소는 한 번만");
        assert_eq!(g.link, Link::Ok);
        let mut g = Glue::new(Cfg { api: String::new(), trade_ws: None, headers: vec![] }, egui::Context::default());
        g.exec(0, get(), false);
        assert!(matches!(&wait(&mut g, 1)[..], [Ev::Get { body: None, .. }]));
        assert_eq!((g.link, g.why.as_str()), (Link::Auth, "HTTP 403"));
    }
}
