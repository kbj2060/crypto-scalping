//! 접속 루프(실행 파일 main.rs 만 쓴다). 원본마다 소켓 몫만 옮겼다 -- 메시지 → 행은 각 모듈:
//! · 바이낸스 테이프 `run_symbol` = scripts/live_trade_tape_collector_20260916.py `collect()` :923-1000(줄 번호는 그 파일)
//!   + 정지 감시(`_watchdog`·`_beat` :883-906, 종료코드 70) + 심볼 여럿 한 프로세스(`run_all` :909-920)
//! · OKX 테이프 `run_okx` = live_okx_trade_tape_collector_20260923.py `collect()` :333-392 (정지 감시는 바이낸스 것을 그대로 -- 원본도 `_bn.run_all`)
//! · Bybit 청산·테이프 `run_bybit` = live_bybit_liquidation_collector_20261003.py `run()` :62-99 · live_bybit_trade_tape_collector_20261006.py
//!   `run()` :175-270 (+ 체결 정지 감시 `start_stall_guard`, 종료코드 3). 청산 수집기는 정지 감시가 없다(원본 그대로).
//! 한 스레드(tokio current_thread + LocalSet): 심볼들이 SQLite 연결 하나(Rc)를 나눠 쓴다 -- 원본 sqlite_shared 와 같은 모양.
// ponytail: 쓰기(5초마다 트랜잭션 하나, NVMe ~ms)가 같은 스레드에서 돈다(원본은 to_thread) -- 쓰기가 수신을 눈에 띄게 막으면 쓰기 스레드로 뺀다.
use crate::binance::Collector;
use crate::bybit_liq::LiqCollector;
use crate::bybit_tape::BybitCollector;
use crate::{okx, Reconnect, LAST_WRITE_MS};
use futures_util::{SinkExt, StreamExt};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use tokio::time::{sleep, sleep_until, timeout, timeout_at};
use tokio_tungstenite::{connect_async, tungstenite::Message};

pub const RECONNECT_WAIT: Duration = Duration::from_secs(3); // asyncio.sleep(3.0) (:1000)
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(15); // WS_CONNECT_S -- 반쯤 열린 접속에서 영원히 안 끝났다(11-02 재현, :90-97)
/// aiohttp heartbeat=30(:952): 30초마다 ping, pong 이 15초 안에 안 오면 닫는다. 여기는 «ping 30초 · 아무 프레임도 없이 45초 = 침묵».
pub const PING_EVERY: Duration = Duration::from_secs(30);
/// 2026-11-01 정지 감시: 프로세스는 살아 있는데 7심볼이 15~18시간 기록이 끊겼다(오류 로그 없음) -- 루프 박동·쓰기 성공이 끊기면 종료코드 70.
pub const WD_LOOP_STALL_S: f64 = 120.0;
pub const WD_WRITE_STALL_S: f64 = 600.0;
pub const EXIT_STALL: i32 = 70;

static START: OnceLock<Instant> = OnceLock::new();
/// 루프 박동(5초마다, `_beat`) -- 단조 ms.
pub static LOOP_BEAT_MS: AtomicU64 = AtomicU64::new(0);
pub static RECONNECTS: AtomicU64 = AtomicU64::new(0);

/// 프로세스 시작 뒤 단조 ms(원본 time.monotonic 대신). 0 은 «아직 없음» 이라 1 부터.
pub fn mono_ms() -> u64 {
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

pub fn mono_s() -> f64 {
    mono_ms() as f64 / 1000.0
}

/// 정지 판정(:890-900). None = 괜찮음.
pub fn stall_reason(now_ms: u64, loop_ms: u64, write_ms: u64, loop_s: f64, write_s: f64) -> Option<String> {
    let (l, w) = ((now_ms.saturating_sub(loop_ms)) as f64 / 1000.0, (now_ms.saturating_sub(write_ms)) as f64 / 1000.0);
    if l > loop_s {
        Some(format!("이벤트 루프 {l:.0}초 정지"))
    } else if w > write_s {
        Some(format!("쓰기 성공이 {w:.0}초 없음"))
    } else {
        None
    }
}

/// 감시 스레드(이벤트 루프가 쓰기에 묶여 멈춰도 돈다). 원본은 10초마다 본다 -- 짧은 문턱(시험)이면 그만큼 자주.
pub fn start_watchdog(loop_s: f64, write_s: f64) {
    let now = mono_ms();
    LOOP_BEAT_MS.store(now, Relaxed);
    LAST_WRITE_MS.store(now, Relaxed);
    let every = Duration::from_secs_f64((loop_s.min(write_s) / 3.0).min(10.0));
    std::thread::spawn(move || loop {
        std::thread::sleep(every);
        if let Some(why) = stall_reason(mono_ms(), LOOP_BEAT_MS.load(Relaxed), LAST_WRITE_MS.load(Relaxed), loop_s, write_s) {
            // 원본은 여기서 모든 스레드 스택을 남긴다(faulthandler) -- Rust 는 스택을 못 떠서 이유만 남긴다.
            eprintln!("⚠️정지 감지({why}) -- 종료, supervisor 가 재기동한다");
            std::process::exit(EXIT_STALL);
        }
    });
}

/// 루프 박동(`_beat`): 5초마다.
pub async fn beat() {
    loop {
        LOOP_BEAT_MS.store(mono_ms(), Relaxed);
        sleep(Duration::from_secs(5)).await;
    }
}

/// 한 심볼 영원히(:950-1000). 끊김·글자 아닌 메시지·침묵·접속 실패·메시지 예외 → 진행 중인 초를 빼고 쓰고 → 3초 → 다시.
pub async fn run_symbol(c: Rc<RefCell<Collector>>, url: String, silence: Duration) {
    let sym = c.borrow().store.symbol.clone();
    loop {
        match timeout(CONNECT_TIMEOUT, connect_async(url.as_str())).await {
            Ok(Ok((ws, _))) => {
                c.borrow_mut().on_connect();
                let (mut tx, mut rx) = ws.split();
                let mut last = tokio::time::Instant::now();
                let mut ping_at = last + PING_EVERY;
                loop {
                    let r = tokio::select! {
                        _ = sleep_until(ping_at) => {
                            ping_at += PING_EVERY;
                            if let Err(e) = tx.send(Message::Ping(Default::default())).await {
                                eprintln!("[{sym}] 연결 실패, 3초 뒤 재시도: ping {e}");
                                break;
                            }
                            continue;
                        }
                        r = timeout_at(last + silence, rx.next()) => r,
                    };
                    match r {
                        Err(_) => {
                            eprintln!("[{sym}] 연결 실패, 3초 뒤 재시도: {:.0}초 침묵", silence.as_secs_f64());
                            break;
                        }
                        Ok(Some(Ok(Message::Text(t)))) => {
                            last = tokio::time::Instant::now();
                            if let Err(e) = c.borrow_mut().on_text(mono_s(), t.as_str()) {
                                eprintln!("[{sym}] 연결 실패, 3초 뒤 재시도: {}", e.0);
                                break;
                            }
                        }
                        // ping 은 tungstenite 가 알아서 pong 한다 · pong 도 «살아 있다»
                        Ok(Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_)))) => last = tokio::time::Instant::now(),
                        // `if msg.type is not WSMsgType.TEXT: break` -- 바이너리·닫힘
                        Ok(Some(Ok(_))) | Ok(None) => break,
                        Ok(Some(Err(e))) => {
                            eprintln!("[{sym}] 연결 실패, 3초 뒤 재시도: {e}");
                            break;
                        }
                    }
                }
            }
            Ok(Err(e)) => eprintln!("[{sym}] 연결 실패, 3초 뒤 재시도: {e}"),
            Err(_) => eprintln!("[{sym}] 연결 실패, 3초 뒤 재시도: 접속 {}초 초과", CONNECT_TIMEOUT.as_secs()),
        }
        RECONNECTS.fetch_add(1, Relaxed);
        c.borrow_mut().on_disconnect(); // await asyncio.to_thread(store.write, buffer.take_closed()) (:999)
        sleep(RECONNECT_WAIT).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stall_boundaries() {
        assert_eq!(stall_reason(200_000, 80_000, 199_000, 120.0, 600.0), None, "루프 120초는 아직");
        assert!(stall_reason(200_001, 80_000, 199_000, 120.0, 600.0).unwrap().contains("루프"), "루프 120.001초 = 정지");
        assert!(stall_reason(700_001, 699_000, 100_000, 120.0, 600.0).unwrap().contains("쓰기"), "쓰기 600.001초 = 정지");
        assert!(stall_reason(900_000, 100_000, 100_000, 120.0, 600.0).unwrap().contains("루프"), "둘 다면 루프가 먼저(원본 순서)");
    }
}

// ── OKX ──────────────────────────────────────────────────────────────────────────────────────────
/// aiohttp heartbeat=20(테이프 :347 · 맥락 :286): 마지막 수신(제어 프레임 포함) 뒤 20초면 PING 프레임 하나. pong 시한(10초)은 안 옮겼다 --
/// 테이프는 수신 시한 25초가 늘 먼저 온다(20+10 > 25). ponytail: 맥락(40초)은 원본이면 pong 이 30초에 안 오면 aiohttp 가 닫는데,
/// 여기는 40초 시한으로 닫는다(서버가 pong 을 안 하는 경우만 10초 늦다 -- 행은 같다). 🔴원본 주석은 «25초 조용하면 ping» 이지만 코드는 25초면 재연결이다.
pub const OKX_HEARTBEAT: Duration = Duration::from_secs(20);

/// OKX 공개 WS 수집기 둘(체결 테이프 · 맥락)의 같은 뼈대: 접속 → 구독 → 글자 → 시한·끊김·구독 거부·예외면 연결 끝 처리 → 3초 → 다시.
pub trait Okx {
    /// 이 시간 아무 프레임도 없으면 재연결(테이프 25초 · 맥락 40초).
    const SILENCE_S: f64;
    fn name(&self) -> String;
    fn subscribe(&self) -> String;
    /// 구독을 보낸 직후.
    fn connected(&mut self, now: f64, wall: f64);
    /// Err = 그 연결을 접는다.
    fn text(&mut self, now: f64, wall: f64, t: &str) -> Result<(), Reconnect>;
    fn ended(&mut self, now: f64, wall: f64);
}

impl Okx for okx::Collector {
    const SILENCE_S: f64 = okx::RECV_TIMEOUT_S;
    fn name(&self) -> String {
        self.store.symbol.clone()
    }
    fn subscribe(&self) -> String {
        okx::Collector::subscribe(self)
    }
    fn connected(&mut self, _now: f64, _wall: f64) {
        self.on_connect()
    }
    fn text(&mut self, now: f64, _wall: f64, t: &str) -> Result<(), Reconnect> {
        self.on_text(now, t).map(drop)
    }
    fn ended(&mut self, _now: f64, _wall: f64) {
        self.on_disconnect(); // await asyncio.to_thread(store.write, buffer.take_closed()) (:391)
    }
}

impl Okx for crate::okx_ctx::CtxCollector {
    const SILENCE_S: f64 = crate::okx_ctx::RECV_TIMEOUT_S;
    fn name(&self) -> String {
        self.inst.clone()
    }
    fn subscribe(&self) -> String {
        crate::okx_ctx::CtxCollector::subscribe(self)
    }
    fn connected(&mut self, now: f64, wall: f64) {
        self.on_connect(now, wall)
    }
    fn text(&mut self, now: f64, wall: f64, t: &str) -> Result<(), Reconnect> {
        self.on_text(now, wall, t)
    }
    fn ended(&mut self, now: f64, wall: f64) {
        self.on_disconnect(now, wall)
    }
}

/// 한 종목 영원히: 접속(15초 시한) → 구독 → 글자 메시지 → 무음(`SILENCE_S`)·글자 아닌 메시지·구독 거부·예외면 연결 끝 처리 → 3초 → 다시.
/// aiohttp receive 는 제어 프레임(pong)을 삼키고 시한을 다시 잰다 -- 여기도 어떤 프레임이든 «마지막 수신»을 민다.
pub async fn run_okx<C: Okx>(c: Rc<RefCell<C>>, url: String) {
    let inst = c.borrow().name();
    let silence = Duration::from_secs_f64(C::SILENCE_S);
    loop {
        match timeout(CONNECT_TIMEOUT, connect_async(url.as_str())).await {
            Ok(Ok((ws, _))) => {
                let (mut tx, mut rx) = ws.split();
                let sub = c.borrow().subscribe();
                if let Err(e) = tx.send(Message::text(sub)).await {
                    eprintln!("[{inst}] 연결 실패, 3초 뒤 재시도: 구독 {e}");
                } else {
                    c.borrow_mut().connected(mono_s(), rtbase::wall_s());
                    let mut last = tokio::time::Instant::now();
                    let mut pinged = false;
                    loop {
                        let r = tokio::select! {
                            _ = sleep_until(last + OKX_HEARTBEAT), if !pinged => {
                                pinged = true;
                                if let Err(e) = tx.send(Message::Ping(Default::default())).await {
                                    eprintln!("[{inst}] 연결 실패, 3초 뒤 재시도: ping {e}");
                                    break;
                                }
                                continue;
                            }
                            r = timeout_at(last + silence, rx.next()) => r,
                        };
                        match r {
                            Err(_) => {
                                eprintln!("[{inst}] {:.0}초 무음 -- 재연결", C::SILENCE_S);
                                break;
                            }
                            Ok(Some(Ok(Message::Text(t)))) => {
                                (last, pinged) = (tokio::time::Instant::now(), false);
                                if c.borrow_mut().text(mono_s(), rtbase::wall_s(), t.as_str()).is_err() {
                                    break; // 구독 거부(on_text 가 로그) · 파싱 예외 = 재연결
                                }
                            }
                            Ok(Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_)))) => (last, pinged) = (tokio::time::Instant::now(), false),
                            Ok(Some(Ok(_))) | Ok(None) => break, // CLOSE/ERROR/BINARY -- `if msg.type is not WSMsgType.TEXT: break`
                            Ok(Some(Err(e))) => {
                                eprintln!("[{inst}] 연결 실패, 3초 뒤 재시도: {e}");
                                break;
                            }
                        }
                    }
                }
            }
            Ok(Err(e)) => eprintln!("[{inst}] 연결 실패, 3초 뒤 재시도: {e}"),
            Err(_) => eprintln!("[{inst}] 연결 실패, 3초 뒤 재시도: 접속 {}초 초과", CONNECT_TIMEOUT.as_secs()),
        }
        RECONNECTS.fetch_add(1, Relaxed);
        c.borrow_mut().ended(mono_s(), rtbase::wall_s());
        sleep(RECONNECT_WAIT).await;
    }
}

// ── Bybit(청산·테이프) ───────────────────────────────────────────────────────────────────────────
/// 두 원본 `run()` 의 같은 뼈대: 접속 → 구독 → 5초 수신 시한으로 돌며(시한·메시지마다 ping·플러시 판정) → 예외면 정한 만큼 쉬고 다시.
/// 상태(무엇을 쓰고 언제 ping 하나)는 각 모듈의 수집기, 여기는 소켓과 예외 이름만.
pub trait Bybit {
    /// 원본 웹소켓 라이브러리가 aiohttp(테이프)인가 websockets(청산)인가 -- 예외 이름과 수신 시한 규칙이 다르다:
    /// websockets `wait_for(ws.recv(), 5)` 는 제어 프레임이 와도 시한이 그대로, aiohttp `receive(timeout=5)` 는 제어 프레임을 삼키고 다시 잰다.
    const AIOHTTP: bool;
    /// 접속 시한: websockets 기본 open_timeout 10초 · aiohttp 는 `_bn.ws_open` 15초.
    const CONNECT: Duration;
    fn open(&mut self, now: f64, wall: f64) -> Result<(), Reconnect>;
    /// Ok(true) = 지금 {"op": "ping"} 을 보낸다.
    fn text(&mut self, now: f64, wall: f64, t: &str) -> Result<bool, Reconnect>;
    fn idle(&mut self, now: f64, wall: f64) -> Result<bool, Reconnect>;
    /// 반환 = 다시 붙기 전에 쉴 초.
    fn fail(&mut self, now: f64, wall: f64, why: &str) -> f64;
}

impl Bybit for LiqCollector {
    const AIOHTTP: bool = false;
    const CONNECT: Duration = Duration::from_secs(10);
    fn open(&mut self, now: f64, wall: f64) -> Result<(), Reconnect> {
        self.on_open(now, wall)
    }
    fn text(&mut self, now: f64, wall: f64, t: &str) -> Result<bool, Reconnect> {
        self.on_text(now, wall, t)
    }
    fn idle(&mut self, now: f64, _wall: f64) -> Result<bool, Reconnect> {
        self.on_timeout(now)
    }
    fn fail(&mut self, _now: f64, wall: f64, why: &str) -> f64 {
        self.on_error(wall, why) // 1 → 2 → 4 … 60초
    }
}

impl Bybit for BybitCollector {
    const AIOHTTP: bool = true;
    const CONNECT: Duration = CONNECT_TIMEOUT;
    fn open(&mut self, now: f64, _wall: f64) -> Result<(), Reconnect> {
        self.on_open(now);
        Ok(())
    }
    fn text(&mut self, now: f64, wall: f64, t: &str) -> Result<bool, Reconnect> {
        let r = self.on_text(now, wall, t);
        TRADE_BEAT_MS.store((self.beat * 1000.0) as u64, Relaxed);
        r
    }
    fn idle(&mut self, now: f64, wall: f64) -> Result<bool, Reconnect> {
        self.on_timeout(now, wall)
    }
    fn fail(&mut self, now: f64, wall: f64, why: &str) -> f64 {
        self.on_error(now, wall, why);
        3.0
    }
}

pub const BYBIT_PING: &str = r#"{"op": "ping"}"#; // json.dumps({"op": "ping"})
const BYBIT_RECV: Duration = Duration::from_secs(5);

/// 영원히(원본 `while True`). `sub` = 구독 글자.
pub async fn run_bybit<C: Bybit>(c: Rc<RefCell<C>>, url: String, sub: String) {
    loop {
        let why = match timeout(C::CONNECT, connect_async(url.as_str())).await {
            Ok(Ok((ws, _))) => bybit_session(&c, ws, &sub).await,
            Ok(Err(e)) if C::AIOHTTP => format!("ClientConnectorError: {e}"),
            Ok(Err(e)) => format!("OSError: {e}"),
            Err(_) => "TimeoutError: ".to_string(),
        };
        RECONNECTS.fetch_add(1, Relaxed);
        let wait = c.borrow_mut().fail(mono_s(), rtbase::wall_s(), &why);
        eprintln!("끊김 {why} -- {wait:.0}초 뒤 재접속");
        sleep(Duration::from_secs_f64(wait)).await;
    }
}

/// 한 연결. 반환 = 끊긴 이유(원본 `f"{type(exc).__name__}: {exc}"` 모양 -- 테이프는 이름만 남긴다).
async fn bybit_session<C: Bybit, S>(c: &Rc<RefCell<C>>, ws: tokio_tungstenite::WebSocketStream<S>, sub: &str) -> String
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    let send_err = |e: tokio_tungstenite::tungstenite::Error| {
        if C::AIOHTTP { format!("ClientConnectionResetError: {e}") } else { format!("ConnectionClosedError: {e}") }
    };
    let closed = |e: Option<String>| match (C::AIOHTTP, e) {
        (true, _) => "ConnectionError: ws CLOSE".to_string(), // `raise ConnectionError(f"ws {m.type}")`
        (false, None) => "ConnectionClosedOK: received close".to_string(),
        (false, Some(e)) => format!("ConnectionClosedError: {e}"),
    };
    let (mut tx, mut rx) = ws.split();
    if let Err(e) = tx.send(Message::text(sub)).await {
        return send_err(e);
    }
    if let Err(e) = c.borrow_mut().open(mono_s(), rtbase::wall_s()) {
        return e.0;
    }
    loop {
        let mut dl = tokio::time::Instant::now() + BYBIT_RECV;
        let r = loop {
            match timeout_at(dl, rx.next()).await {
                Ok(Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_)))) => {
                    if C::AIOHTTP {
                        dl = tokio::time::Instant::now() + BYBIT_RECV;
                    }
                }
                r => break r,
            }
        };
        let (now, wall) = (mono_s(), rtbase::wall_s());
        let step = match r {
            Err(_) => c.borrow_mut().idle(now, wall),
            Ok(Some(Ok(Message::Text(t)))) => c.borrow_mut().text(now, wall, t.as_str()),
            // websockets recv() 는 바이너리도 돌려주고 json.loads 는 bytes 도 읽는다 · aiohttp 는 글자 아닌 메시지 = ConnectionError
            Ok(Some(Ok(Message::Binary(b)))) if !C::AIOHTTP => c.borrow_mut().text(now, wall, &String::from_utf8_lossy(&b)),
            Ok(Some(Ok(Message::Binary(_)))) => return "ConnectionError: ws BINARY".into(),
            Ok(Some(Ok(_))) | Ok(None) => return closed(None),
            Ok(Some(Err(e))) => return closed(Some(e.to_string())),
        };
        match step {
            Ok(true) => {
                if let Err(e) = tx.send(Message::text(BYBIT_PING)).await {
                    return send_err(e);
                }
            }
            Ok(false) => {}
            Err(e) => return e.0,
        }
    }
}

/// Bybit 테이프의 체결 박동(단조 ms, `BybitCollector::beat`) -- 정지 감시가 본다.
pub static TRADE_BEAT_MS: AtomicU64 = AtomicU64::new(0);
/// 2026-10-31 멈춤 자가 종료: 10-28~31 프로세스가 살아 있는 채 72시간 멈췄다 -- 구독 종목 체결이 600초 없으면 종료코드 3.
pub const EXIT_TRADE_STALL: i32 = 3;

/// 원본 `start_stall_guard`(30초마다 본다 -- 짧은 문턱(시험)이면 그만큼 자주). 이벤트 루프가 쓰기에 묶여 멈춰도 도는 별도 스레드.
pub fn start_trade_guard(stall_s: f64) {
    TRADE_BEAT_MS.store(mono_ms(), Relaxed);
    let every = Duration::from_secs_f64((stall_s / 3.0).min(30.0));
    std::thread::spawn(move || loop {
        std::thread::sleep(every);
        if mono_ms().saturating_sub(TRADE_BEAT_MS.load(Relaxed)) as f64 / 1000.0 > stall_s {
            eprintln!("체결 {stall_s:.0}초 없음 -- 멈춤으로 보고 종료(감독 프로세스가 다시 띄운다)");
            std::process::exit(EXIT_TRADE_STALL);
        }
    });
}

// ── aiohttp `async for msg in ws`(바이낸스 맥락 마크·강제청산) ────────────────────────────────────────
/// `ws_connect(url, heartbeat=30)`: 마지막 수신 뒤 30초면 PING, 그 뒤 15초 안에 아무 프레임도 없으면 aiohttp 가 닫는다(수신 시한은 없다).
pub const AIO_HEARTBEAT: Duration = Duration::from_secs(30);

/// 한 URL 영원히(live_binance_ctx_collector_20261001.py `ws_loop` :152-168): 접속(15초 시한) → 글자마다 `Stream::text`(Err = 연결을 접는다) →
/// 글자 아닌 메시지·끊김·예외 → 3초 → 다시. 🔧끊긴 구간은 gaps 에(원본에 없다).
pub async fn run_aio(url: String, name: String, mut s: crate::binance_ctx::Stream) {
    loop {
        match timeout(CONNECT_TIMEOUT, connect_async(url.as_str())).await {
            Ok(Ok((ws, _))) => {
                eprintln!("{name} ws connected");
                s.connected(mono_s(), rtbase::wall_s());
                let (mut tx, mut rx) = ws.split();
                let mut last = tokio::time::Instant::now();
                let mut pinged: Option<tokio::time::Instant> = None;
                loop {
                    let r = tokio::select! {
                        _ = sleep_until(last + AIO_HEARTBEAT), if pinged.is_none() => {
                            pinged = Some(tokio::time::Instant::now());
                            if let Err(e) = tx.send(Message::Ping(Default::default())).await {
                                eprintln!("{name} ws: ping {e}");
                                break;
                            }
                            continue;
                        }
                        _ = sleep_until(pinged.unwrap_or(last) + AIO_HEARTBEAT / 2), if pinged.is_some() => {
                            eprintln!("{name} ws: pong 없음 -- 닫는다");
                            break;
                        }
                        r = rx.next() => r,
                    };
                    match r {
                        Some(Ok(Message::Text(t))) => {
                            (last, pinged) = (tokio::time::Instant::now(), None);
                            if let Err(e) = s.text(rtbase::wall_s(), t.as_str()) {
                                eprintln!("{name} ws: {}", e.0);
                                break;
                            }
                        }
                        Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_))) => (last, pinged) = (tokio::time::Instant::now(), None),
                        Some(Ok(_)) | None => break, // `if msg.type is not WSMsgType.TEXT: break` · 닫힘 = 반복 끝
                        Some(Err(e)) => {
                            eprintln!("{name} ws: {e}");
                            break;
                        }
                    }
                }
            }
            Ok(Err(e)) => eprintln!("{name} ws: {e}"),
            Err(_) => eprintln!("{name} ws: 접속 {}초 초과", CONNECT_TIMEOUT.as_secs()),
        }
        RECONNECTS.fetch_add(1, Relaxed);
        s.ended(mono_s(), rtbase::wall_s());
        sleep(RECONNECT_WAIT).await;
    }
}

// ── xyz100(Hyperliquid) ───────────────────────────────────────────────────────────────────────────────
/// aiohttp heartbeat=25(:118): 마지막 수신(제어 프레임 포함) 뒤 25초면 PING, 12.5초 안에 아무 프레임도 없으면 aiohttp 가 닫는다.
/// 🔴그래서 원본의 «30초 조용하면 {"method":"ping"}, 세 번이면 끊김»은 pong 이 오는 한 시한(30초)이 25초 PING·pong 으로 늘 다시 재져 거의 안 탄다.
pub const XYZ_HEARTBEAT: Duration = Duration::from_secs(25);
/// 하이퍼리퀴드 공개 WS 수집기 둘(xyz100 · 자산 맥락)의 같은 뼈대: 접속 → 구독 글자들 → 수신(30초 시한이면 {"method": "ping"}) → 끊김이면 쉬고 다시.
pub trait Hl {
    /// 접속 시한: xyz `wait_for(…, 30)` · 자산 맥락 `wait_for(…, 15)`.
    const CONNECT: Duration;
    fn open(&mut self, now: f64) -> Vec<String>;
    fn text(&mut self, now: f64, wall: f64, t: &str) -> Result<(), Reconnect>;
    /// 30초 시한. Ok = ping 을 보낸다.
    fn idle(&mut self) -> Result<(), Reconnect>;
    /// 연결 끝. 반환 = 쉴 초.
    fn fail(&mut self) -> f64;
    /// 연결 안 수신 공백(GAP_LOG_S 이상)을 로그에 남기나(hl_bt).
    fn gap_log(&self) -> bool {
        false
    }
}

/// 수신 공백 로그 문턱(초). «끊김» 줄과 달리 글자 «끊김»을 쓰지 않는다(takeover.sh 가 «끊김» 줄 수 = 재접속 수로 센다).
pub const GAP_LOG_S: f64 = 2.0; // 11-28 서버: 1.0 이면 조용한 XRP 가 매초 한 줄(bbo 가 1초 넘게 안 바뀐다) · 따질 빈틈은 2.7~3.7초

/// 수신 공백 줄(문턱 미만이면 None). `now`·`last` = (단조 초, 벽시계 초) -- 길이는 단조끼리 잰다(12-01: 개발기 WSL 벽시계는 부하 때
/// 0.5~2.9초씩 뒤로 뛴다 -- 벽시계 차이면 공백이 줄거나 음수가 돼 줄이 빠졌다) · 벽시계는 UTC 표시에만.
pub fn gap_line(now: (f64, f64), last: (f64, f64)) -> Option<String> {
    let gap = now.0 - last.0;
    (gap >= GAP_LOG_S).then(|| format!("[hl] {} 수신 공백 {gap:.1}초({} 부터)", utc(crate::ms(now.1)), utc(crate::ms(last.1))))
}

/// 벽시계 ms → «YYYY-MM-DDTHH:MM:SS.mmmZ»(UTC)
pub fn utc(ms: i64) -> String {
    let s = ms.div_euclid(1000);
    format!("{}:{:02}:{:02}.{:03}Z", crate::depth::hour_key(ms).unwrap_or_default(), s.rem_euclid(3600) / 60, s.rem_euclid(60), ms.rem_euclid(1000))
}

impl Hl for crate::xyz::XyzCollector {
    const CONNECT: Duration = Duration::from_secs(30); // 핸드셰이크가 멈추면 30초에 끊는다
    fn open(&mut self, now: f64) -> Vec<String> {
        self.on_open(now)
    }
    fn text(&mut self, now: f64, wall: f64, t: &str) -> Result<(), Reconnect> {
        self.on_text(now, wall, t)
    }
    fn idle(&mut self) -> Result<(), Reconnect> {
        self.on_timeout()
    }
    fn fail(&mut self) -> f64 {
        self.on_error()
    }
}

impl Hl for crate::hl_ctx::HlCtx {
    const CONNECT: Duration = Duration::from_secs(15);
    fn open(&mut self, _now: f64) -> Vec<String> {
        self.subscribe()
    }
    fn text(&mut self, now: f64, wall: f64, t: &str) -> Result<(), Reconnect> {
        self.on_text(now, wall, t)
    }
    fn idle(&mut self) -> Result<(), Reconnect> {
        Ok(()) // 끊지 않는다(재연결이 더 비싸다)
    }
    fn fail(&mut self) -> f64 {
        self.on_disconnect();
        3.0
    }
    fn gap_log(&self) -> bool {
        self.bt.is_some()
    }
}

/// 영원히(xyz `run()` :107-152 · 자산 맥락 `run()` :120-168): [before = REST 메움(켰을 때)] → 접속 → 구독 → 수신 → 끊김이면 쉬고 다시.
pub async fn run_hl<C: Hl>(c: Rc<RefCell<C>>, url: String, mut before: impl FnMut()) {
    let silence = Duration::from_secs_f64(crate::xyz::RECV_TIMEOUT_S); // 둘 다 receive(timeout=30)
    loop {
        before();
        let (why, last) = match timeout(C::CONNECT, connect_async(url.as_str())).await {
            Ok(Ok((ws, _))) => xyz_session(&c, ws, silence).await,
            Ok(Err(e)) => (format!("ClientConnectorError: {e}"), None),
            Err(_) => ("TimeoutError: ".into(), None),
        };
        RECONNECTS.fetch_add(1, Relaxed);
        let wait = c.borrow_mut().fail();
        let since = last.map(|(m, w): (f64, f64)| format!(" · 마지막 수신 {} ({:.1}초 전)", utc(crate::ms(w)), mono_s() - m)).unwrap_or_default();
        eprintln!("[hl] {} 끊김 {why}{since} -- {wait:.0}초 뒤 재접속", utc(crate::ms(rtbase::wall_s())));
        sleep(Duration::from_secs_f64(wait)).await;
    }
}

/// 반환 = (끊긴 까닭, 이 연결의 마지막 글자 수신 (단조 초, 벽시계 초)).
async fn xyz_session<C: Hl, S>(c: &Rc<RefCell<C>>, ws: tokio_tungstenite::WebSocketStream<S>, silence: Duration) -> (String, Option<(f64, f64)>)
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    let (mut tx, mut rx) = ws.split();
    let subs = c.borrow_mut().open(mono_s());
    for s in subs {
        if let Err(e) = tx.send(Message::text(s)).await {
            return (format!("ClientConnectionResetError: {e}"), None);
        }
    }
    let mut last = tokio::time::Instant::now();
    let mut last_text: Option<(f64, f64)> = None;
    let log_gap = c.borrow().gap_log();
    let mut pinged: Option<tokio::time::Instant> = None;
    loop {
        let r = tokio::select! {
            _ = sleep_until(last + XYZ_HEARTBEAT), if pinged.is_none() => {
                pinged = Some(tokio::time::Instant::now());
                if let Err(e) = tx.send(Message::Ping(Default::default())).await {
                    return (format!("ClientConnectionResetError: {e}"), last_text);
                }
                continue;
            }
            _ = sleep_until(pinged.unwrap_or(last) + XYZ_HEARTBEAT / 2), if pinged.is_some() => return ("ConnectionError: ws CLOSED(pong 없음)".into(), last_text),
            r = timeout_at(last + silence, rx.next()) => r,
        };
        let step = match r {
            Err(_) => {
                last = tokio::time::Instant::now(); // 다음 receive(timeout=30)
                match c.borrow_mut().idle() {
                    Ok(()) => {
                        if let Err(e) = tx.send(Message::text(crate::xyz::PING)).await {
                            return (format!("ClientConnectionResetError: {e}"), last_text);
                        }
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
            Ok(Some(Ok(Message::Text(t)))) => {
                (last, pinged) = (tokio::time::Instant::now(), None);
                let now = (mono_s(), rtbase::wall_s());
                if let Some(l) = last_text.filter(|_| log_gap).and_then(|p| gap_line(now, p)) {
                    eprintln!("{l}");
                }
                last_text = Some(now);
                c.borrow_mut().text(now.0, now.1, t.as_str())
            }
            Ok(Some(Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_)))) => {
                (last, pinged) = (tokio::time::Instant::now(), None);
                Ok(())
            }
            Ok(Some(Ok(m))) => return (format!("ConnectionError: ws {}", if m.is_binary() { "BINARY" } else { "CLOSE" }), last_text),
            Ok(None) => return ("ConnectionError: ws CLOSED".into(), last_text),
            Ok(Some(Err(e))) => return (format!("ConnectionError: {e}"), last_text),
        };
        if let Err(e) = step {
            return (e.0, last_text);
        }
    }
}

// ── depth_diff(websockets 라이브러리) ─────────────────────────────────────────────────────────────────
/// websockets ping_interval=20 · ping_timeout=10(:131-132): 20초마다 PING(받는 것과 무관), 10초 안에 pong 이 없으면 끊는다 · 접속 시한 = 기본 open_timeout 10초.
pub const DEPTH_PING: Duration = Duration::from_secs(20);
const DEPTH_PONG: Duration = Duration::from_secs(10);
const DEPTH_CONNECT: Duration = Duration::from_secs(10);

/// 영원히(live_depth_diff_collector_20260915.py `run()` :126-160): 접속 → 프레임마다 쓰기 → 깨끗한 닫힘이면 **곧바로** 다시(파일 유지) ·
/// 예외(끊김·접속 실패·프레임 예외)면 파일을 닫고 3초 뒤 다시.
pub async fn run_depth(c: Rc<RefCell<crate::depth::DepthCollector>>, url: String, mut snap: impl FnMut() -> Option<serde_json::Value>) {
    loop {
        let clean = match timeout(DEPTH_CONNECT, connect_async(url.as_str())).await {
            Ok(Ok((ws, _))) => {
                c.borrow_mut().on_connect();
                let (mut tx, mut rx) = ws.split();
                let mut ping_at = tokio::time::Instant::now() + DEPTH_PING;
                let mut pong_by: Option<tokio::time::Instant> = None;
                loop {
                    let r = tokio::select! {
                        _ = sleep_until(ping_at) => {
                            ping_at += DEPTH_PING;
                            if tx.send(Message::Ping(Default::default())).await.is_err() {
                                break false;
                            }
                            pong_by.get_or_insert(tokio::time::Instant::now() + DEPTH_PONG);
                            continue;
                        }
                        _ = sleep_until(pong_by.unwrap_or(ping_at)), if pong_by.is_some() => {
                            eprintln!("depth ws: pong 10초 없음 -- 끊는다");
                            break false;
                        }
                        r = rx.next() => r,
                    };
                    match r {
                        Some(Ok(Message::Text(t))) => {
                            if let Err(e) = c.borrow_mut().on_text(t.as_str(), rtbase::wall_s(), &mut snap) {
                                eprintln!("depth ws 끊김 {}", e.0);
                                break false;
                            }
                        }
                        Some(Ok(Message::Binary(b))) => {
                            let t = String::from_utf8_lossy(&b).to_string(); // 원본 raw.decode()
                            if let Err(e) = c.borrow_mut().on_text(&t, rtbase::wall_s(), &mut snap) {
                                eprintln!("depth ws 끊김 {}", e.0);
                                break false;
                            }
                        }
                        Some(Ok(Message::Pong(_))) => pong_by = None,
                        Some(Ok(Message::Close(_))) | None => break true, // ConnectionClosedOK = `async for` 가 그냥 끝난다
                        Some(Ok(_)) => {}
                        Some(Err(e)) => {
                            eprintln!("depth ws 끊김 {e}");
                            break false;
                        }
                    }
                }
            }
            Ok(Err(e)) => {
                eprintln!("depth ws 접속 실패 {e}");
                false
            }
            Err(_) => {
                eprintln!("depth ws 접속 10초 초과");
                false
            }
        };
        RECONNECTS.fetch_add(1, Relaxed);
        if !clean {
            c.borrow_mut().on_error();
            sleep(RECONNECT_WAIT).await;
        }
    }
}

// ── 호가 래스터(websockets) ──────────────────────────────────────────────────────────────────────────
/// 영원히(live_orderflow_raster_collector_20260914.py `_depth_loop` :587-632): 접속(ping 20 · pong 10) → 메시지 → 35초 수신 시한·끊김·예외면
/// `delay`(3초, 1.5배씩 60초까지 · 동기된 이벤트가 오면 3초로) 쉬고 다시. 스냅숏은 `fetch`(다른 스레드 -- 그동안 틱이 돈다).
pub async fn run_raster(r: Rc<RefCell<crate::raster::Raster>>, url: String, fetch: std::sync::Arc<dyn Fn() -> Result<serde_json::Value, String> + Send + Sync>) {
    let silence = Duration::from_secs_f64(crate::raster::RECV_TIMEOUT_S);
    loop {
        let why: String = match timeout(DEPTH_CONNECT, connect_async(url.as_str())).await {
            Ok(Ok((ws, _))) => {
                r.borrow_mut().on_connect();
                let (mut tx, mut rx) = ws.split();
                let mut ping_at = tokio::time::Instant::now() + DEPTH_PING;
                let mut pong_by: Option<tokio::time::Instant> = None;
                let mut deadline = tokio::time::Instant::now() + silence;
                loop {
                    let m = tokio::select! {
                        _ = sleep_until(ping_at) => {
                            ping_at += DEPTH_PING;
                            if tx.send(Message::Ping(Default::default())).await.is_err() {
                                break "ping 실패".to_string();
                            }
                            pong_by.get_or_insert(tokio::time::Instant::now() + DEPTH_PONG);
                            continue;
                        }
                        _ = sleep_until(pong_by.unwrap_or(ping_at)), if pong_by.is_some() => break "pong 10초 없음".to_string(),
                        _ = sleep_until(deadline) => break "TimeoutError: recv 35초".to_string(),
                        m = rx.next() => m,
                    };
                    let raw = match m {
                        Some(Ok(Message::Text(t))) => t.as_str().to_string(),
                        Some(Ok(Message::Binary(b))) => String::from_utf8_lossy(&b).to_string(),
                        Some(Ok(Message::Pong(_))) => {
                            pong_by = None;
                            continue;
                        }
                        Some(Ok(Message::Ping(_) | Message::Frame(_))) => continue,
                        Some(Ok(_)) | None => break "ConnectionClosed".to_string(), // recv() 는 닫히면 예외
                        Some(Err(e)) => break format!("{e}"),
                    };
                    deadline = tokio::time::Instant::now() + silence; // wait_for(ws.recv(), 35) -- 메시지마다
                    let is_depth = serde_json::from_str::<serde_json::Value>(&raw).ok().and_then(|v| v.get("e").cloned()) == Some("depthUpdate".into());
                    let pre = if is_depth && r.borrow().wants_snapshot() {
                        let f = fetch.clone();
                        Some(tokio::task::spawn_blocking(move || f()).await.unwrap_or_else(|e| Err(e.to_string())))
                    } else {
                        None
                    };
                    let mut snap = || pre.clone().unwrap_or_else(|| Err("스냅숏 없음".into()));
                    if let Err(e) = r.borrow_mut().on_text(&raw, rtbase::wall_s(), &mut snap) {
                        break e;
                    }
                }
            }
            Ok(Err(e)) => format!("{e}"),
            Err(_) => "접속 10초 초과".into(),
        };
        RECONNECTS.fetch_add(1, Relaxed);
        let d = r.borrow_mut().on_error();
        eprintln!("depth WS 끊김, {d:.0}s 후 재접속: {why}");
        sleep(Duration::from_secs_f64(d)).await;
    }
}

/// `_raster_loop`(:654-702): 목표 초를 세며 매초 한 행. 늦으면 `next_tick` 이 따라잡는다(건너뛴 초는 writer 가 무효행으로).
pub async fn raster_ticks(r: Rc<RefCell<crate::raster::Raster>>) {
    let mut target = rtbase::wall_s() as i64 + 1;
    loop {
        let d = target as f64 - rtbase::wall_s();
        if d > 0.0 {
            sleep(Duration::from_secs_f64(d)).await;
        }
        if let Err(e) = r.borrow_mut().tick(target, rtbase::wall_s()) {
            eprintln!("래스터 쓰기 실패: {e}");
        }
        let nxt = crate::raster::next_tick(target, rtbase::wall_s());
        if nxt > target + 1 {
            eprintln!("틱 건너뜀 {target}→{nxt}");
        }
        target = nxt;
    }
}
