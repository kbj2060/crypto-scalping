//! 실행 파일 뼈대(2026-11-21 D) -- `bin/rtorder` 가 부르는 몸통. 설정(환경변수) · 시작 복구(원본 기동 훅 `start_wait_cleanup` → 감시 시작과 같은 순서) ·
//! 감시 루프(틱 앞에서 `drain_tp_fills`) · 사용자 스트림(켜면) · 그림자 모드.
//! 접수 HTTP(웹 서버)는 붙이지 않는다(R6 몫).
//!
//! 🔴그림자 모드(기본): 쓰기(주문·취소·레버리지·익절·고아 정리)는 **보내지 않고** `would` 에 적은 뒤 «못 함» 결과를 돌려준다(원본의 «키 없음»과 같은 모양 --
//! 감시는 무장을 남기고 30초 뒤 다시). 그래도 어딘가 쓰기 경로가 새면 `http::Binance` 의 그림자 막이가 보내기 전에 panic 한다(마지막 방어).
//! 상태 폴더는 Rust 전용이어야 한다(파이썬 서버의 data/live 를 같이 쓰면 무장 파일을 서로 덮는다 -- `config_from` 이 막는다).

use crate::account::{account_refresher, user_stream_run, RefreshIo, SharedAccount, UserStream};
use crate::bracket;
use crate::coreval::{self, Feed};
use crate::exec::{Common, Exchange, LimitOrder, OrderRef, Reply};
use crate::http::Binance;
use crate::telegram::{html_escape, Telegram};
use crate::userstream::{Hub, LiveStream};
use crate::assemble::{Cached, Desk};
use crate::route::Front;
use crate::runner::DeskCell;
use crate::watch::{Obj, WatchIo, Watcher};
use crate::wire::Wired;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct Config {
    pub dir: PathBuf,
    pub base: String,
    pub ws_base: String,
    pub eth_symbol: String,
    pub period: f64,
    pub max_ticks: Option<u64>,
    pub stream: bool,
    pub hub_url: Option<String>,
    pub ban_file: PathBuf,
    /// TELEGRAM_BOT_TOKEN·TELEGRAM_CHAT_ID(둘 다 있어야) · RTORDER_TELEGRAM_BASE(시험용 주소). 그림자에서는 안 보낸다.
    pub telegram: Option<Telegram>,
    /// 루프백 HTTP 문(RTORDER_LISTEN · 기본 127.0.0.1:8791 · 루프백이 아니면 설정 오류). 실제로 여는 것은 bin(묶기 실패 = 시작 안 함 -- 같은 주소로 둘째 rtorder 가 뜨지 않게).
    pub listen: std::net::SocketAddr,
    /// 로그를 그때그때 표준출력으로(bin) · false = 끝에 Summary 로(시험).
    pub echo: bool,
    /// 그림자 모드의 감시 틱 계좌 캐시 수명(RTORDER_SHADOW_ACCOUNT_TTL · 기본 60초 · 실전송은 원본 10초 그대로).
    pub shadow_account_ttl: f64,
    /// 실전송 userTrades 심볼별 기억 수명(RTORDER_TRADES_TTL · 기본 60초 · 0 = 원본처럼 매번).
    pub trades_ttl: f64,
    /// 요청 계량 한 줄 주기(초 · RTORDER_METER_SEC · 기본 60 -- 시험이 줄인다).
    pub meter_sec: f64,
    /// 허브 끊김 → 거래소 직접 조회 중 알림 다시 보내는 주기(초 · RTORDER_FALLBACK_ALERT_SEC · 기본 600 -- 시험이 줄인다).
    pub fallback_alert_sec: f64,
    /// 화면 몫 파일 폴더(RTORDER_SCREEN_DIR · 실전송 감독이 data/live 로 준다 -- 파이썬 원장을 이어 쓴다). None = 계좌 응답에 원장·income·day_start 를 안 붙인다. 그림자는 늘 안 붙인다.
    pub screen_dir: Option<PathBuf>,
}

/// 그림자 모드의 체결 뒤 계좌 다시 읽기 최소 간격(원본 3초 · 몰려도 분당 2회 = 가중치 44 이하).
pub const SHADOW_PUSH_GAP_S: f64 = 30.0;

/// RTORDER_DIR 안 표식 -- rtorder 가 쓰는 폴더라는 뜻(접수 기록 order_requests.jsonl 이 있어도 파이썬 폴더가 아니다).
pub const DIR_MARK: &str = ".rtorder";

/// RTORDER_DIR(필수 · Rust 전용 폴더) · RTORDER_BASE(기본 바이낸스 선물) · RTORDER_WS(사용자 스트림 앞부분) · DASHBOARD_MANUAL_EXEC_SYMBOL(eth 주문 심볼 -- 원본과 같은 이름) ·
/// RTORDER_PERIOD(감시 주기 초, 기본 2) · RTORDER_MAX_TICKS(시험용) · RTORDER_STREAM=1(사용자 스트림) · RTORDER_HUB(rtcore 허브 ws 주소) · RTORDER_BAN_FILE(기본 폴더/binance_ban_until).
pub fn config_from(get: &dyn Fn(&str) -> Option<String>) -> Result<Config, String> {
    let dir = PathBuf::from(get("RTORDER_DIR").filter(|s| !s.is_empty()).ok_or("RTORDER_DIR 가 필요합니다(Rust 전용 상태 폴더)")?);
    if dir.join("order_requests.jsonl").exists() && !dir.join(DIR_MARK).exists() {
        return Err(format!("{} 는 파이썬 서버 폴더로 보입니다(order_requests.jsonl) -- 무장 파일을 서로 덮지 않게 Rust 전용 폴더를 쓰세요", dir.display()));
    }
    let num = |k: &str, d: f64| get(k).filter(|s| !s.is_empty()).map_or(Ok(d), |s| s.parse::<f64>().map_err(|e| format!("{k}: {e}")));
    let period = num("RTORDER_PERIOD", crate::watch::WATCH_PERIOD_SEC)?;
    if !(period > 0.0 && period.is_finite()) {
        return Err("RTORDER_PERIOD 는 양수".into());
    }
    Ok(Config {
        ban_file: get("RTORDER_BAN_FILE").filter(|s| !s.is_empty()).map(PathBuf::from).unwrap_or_else(|| dir.join("binance_ban_until")),
        dir,
        base: get("RTORDER_BASE").filter(|s| !s.is_empty()).unwrap_or_else(|| crate::http::FAPI.into()),
        ws_base: get("RTORDER_WS").filter(|s| !s.is_empty()).unwrap_or_else(|| crate::account::USER_STREAM_WS.into()),
        eth_symbol: get("DASHBOARD_MANUAL_EXEC_SYMBOL").filter(|s| !s.is_empty()).unwrap_or_else(|| "ETHUSDC".into()),
        period,
        max_ticks: get("RTORDER_MAX_TICKS").and_then(|s| s.parse().ok()),
        stream: get("RTORDER_STREAM").as_deref() == Some("1"),
        hub_url: get("RTORDER_HUB").filter(|s| !s.is_empty()),
        telegram: Telegram::from_env(get),
        shadow_account_ttl: num("RTORDER_SHADOW_ACCOUNT_TTL", 60.0)?,
        trades_ttl: num("RTORDER_TRADES_TTL", 60.0)?,
        meter_sec: num("RTORDER_METER_SEC", 60.0)?,
        fallback_alert_sec: num("RTORDER_FALLBACK_ALERT_SEC", 600.0)?,
        screen_dir: get("RTORDER_SCREEN_DIR").filter(|s| !s.is_empty()).map(PathBuf::from),
        listen: {
            let raw = get("RTORDER_LISTEN").filter(|s| !s.is_empty()).unwrap_or_else(|| "127.0.0.1:8791".into());
            let a: std::net::SocketAddr = raw.parse().map_err(|e| format!("RTORDER_LISTEN {raw:?}: {e}"))?;
            crate::door::loopback_only(&a)?;
            a
        },
        echo: false,
    })
}

type Would = Arc<Mutex<Vec<String>>>;
const SHADOW_NOTE: &str = "그림자 모드: 주문을 내지 않았습니다";

/// 집행(청산 따라가기) 전송 -- 그림자면 쓰기를 거절 응답으로 바꾼다(«400 [shadow]» = 확정 거부라 «나갔는지 모름» 조회·표식 DELETE 도 안 탄다).
pub struct GuardEx {
    pub bx: Binance,
    pub would: Would,
}
impl GuardEx {
    fn refuse(&self, what: String) -> Reply {
        self.would.lock().unwrap().push(what);
        Err(format!("400 [shadow] {SHADOW_NOTE}"))
    }
}
impl Exchange for GuardEx {
    async fn place_limit_gtx(&mut self, o: &LimitOrder) -> Reply {
        if self.bx.is_shadow() {
            return self.refuse(format!("GTX {} {} {} {}@{}", o.symbol, o.side, o.position_side, o.quantity, o.price));
        }
        self.bx.place_limit_gtx(o).await
    }
    async fn place_market(&mut self, c: &Common<'_>, q: f64) -> Reply {
        if self.bx.is_shadow() {
            return self.refuse(format!("MARKET {} {} {} {q}", c.symbol, c.side, c.position_side));
        }
        self.bx.place_market(c, q).await
    }
    async fn get_order(&mut self, c: &Common<'_>, r: &OrderRef) -> Reply {
        self.bx.get_order(c, r).await
    }
    async fn cancel_order(&mut self, c: &Common<'_>, r: &OrderRef) -> Reply {
        if self.bx.is_shadow() {
            return self.refuse(format!("CANCEL {} {r:?}", c.symbol));
        }
        self.bx.cancel_order(c, r).await
    }
    async fn book(&mut self, s: &str) -> Result<(f64, f64), String> {
        self.bx.book_ticker(s).await
    }
    fn now(&self) -> f64 {
        self.bx.now()
    }
    fn wall_ms(&self) -> i64 {
        self.bx.wall_ms()
    }
    async fn nap(&mut self, s: f64) {
        self.bx.nap(s).await
    }
    async fn sleep(&mut self, s: f64) {
        self.bx.sleep(s).await
    }
    async fn prepare(&mut self, symbol: &str, leverage: Option<i64>) -> Result<Option<Value>, String> {
        if self.bx.is_shadow() {
            // 레버리지 POST 는 쓰기 -- 그림자에서는 시계만 맞추고 바꿨을 값만 적는다
            if !self.bx.has_keys() {
                return Err("API 키가 없습니다".into());
            }
            self.bx.sync_clock().await;
            if let Some(t) = leverage.filter(|t| *t > 0) {
                self.would.lock().unwrap().push(format!("LEVERAGE {symbol} {t}"));
            }
            return Ok(leverage.map(|t| json!({"changed": false, "shadow": true, "to": t})));
        }
        self.bx.prepare(symbol, leverage).await
    }
}

/// 감시가 바깥에 닿는 곳(계좌·청산 조립·집행은 `Wired` 가 덮는다). 5분봉·1초가 = `Feed`(rtcore 허브 구독 -- E) · 손절·익절 함수 = `bracket::*`(그림자면 적기만).
pub struct Ops {
    pub bx: Binance,
    pub feed: Arc<Mutex<Feed>>,
    pub hub: Arc<Hub>,
    pub stop: Arc<tokio::sync::Notify>,
    pub stopped: Arc<AtomicBool>,
    pub would: Would,
    pub alerts: Vec<String>,
    pub telegram: Option<Telegram>,
    /// 주문 잠금(원본 manual_order_lock) -- 감시가 손절 발동을 미룬다(D9 · G9).
    pub front: Arc<Front>,
    /// 2026-11-22 사용자 결정: 허브 가격이 끊기면(`Feed` stale) 무장 코인의 5분봉·1초가를 거래소에서 직접 읽어 감시를 잇고 알린다. None = 허브 없이 띄움(대체 안 함).
    pub rest_feed: Option<RestFeed>,
}

/// 허브 끊김 동안의 거래소 직접 조회 상태. 한 틱은 한 원천만: 대체에 들어가면(`on`) 그 틱의 남은 코인도 대체 · 나오는 것은 다음 틱 머리(`nap`)에서만.
#[derive(Debug, Default)]
pub struct RestFeed {
    pub alert_every: f64,
    // 시각 칸은 전부 단조 시계(Instant) -- 벽시계는 뒤로 뛸 수 있다(2026-11-30 개발기 WSL 30초마다 ~2.9초): 재면 대체 조회·알림 간격이 그만큼 멈췄다
    on: Option<Instant>,
    last_alert: Option<Instant>,
    coins: std::collections::BTreeSet<String>,
    bars: std::collections::HashMap<String, (i64, f64)>,
    secs: std::collections::HashMap<String, Vec<(i64, f64)>>,
    fetched: std::collections::HashMap<String, Instant>,
    said: std::collections::HashMap<String, Instant>,
}
/// 실전송: 같은 화면 심볼을 1초 안에 다시 묻지 않는다(롱·숏 두 칸이어도 틱당 코인마다 ticker 1 + klines ≤1 = 2 이하).
pub const REST_FEED_GAP_S: f64 = 1.0;
/// 그림자: 실제 요청은 코인마다 60초에 한 번(가중치 줄임 규칙) -- 나머지 틱은 «대체했을 것» 줄(60초에 한 번)만.
pub const REST_FEED_SHADOW_GAP_S: f64 = 60.0;
impl Ops {
    /// 허브가 낡았으면 Some(마지막 수신 뒤 초 · 한 번도 못 받음 = 무한).
    fn hub_stale(&self) -> Option<f64> {
        let age = self.feed.lock().unwrap().rx_age();
        (age > coreval::FEED_STALE_S).then_some(age)
    }
    fn fallback_note(&mut self, line: String) {
        self.hub.logs.lock().unwrap().push(format!("rtorder {line}"));
        self.alert(&line); // 그림자 = 안 보내고 «TELEGRAM …» 목록(기존 규칙)
    }
    /// 허브 끊김 중 5분봉(그리고 같은 틱 1초가) -- 원본 load_market_history = REST klines 5m 의 마감 봉 · 1초가 자리 = ticker/price(마지막 체결가).
    async fn rest_bars(&mut self, asset: &str, sym: &str, age: Option<f64>) -> Vec<Value> {
        let (now, shadow, mono) = (self.bx.time(), self.bx.is_shadow(), Instant::now());
        let since = |t: Option<&Instant>| t.map_or(f64::INFINITY, |t| mono.duration_since(*t).as_secs_f64());
        let (mut note, mut quiet, fetch, need_bar) = {
            let rf = self.rest_feed.as_mut().unwrap();
            let first = rf.on.is_none();
            if first {
                rf.on = Some(mono);
            }
            rf.coins.insert(asset.to_string());
            let (mut note, mut quiet) = (vec![], vec![]);
            if let Some(age) = age.filter(|_| first || since(rf.last_alert.as_ref()) >= rf.alert_every) {
                rf.last_alert = Some(mono);
                let a = if age.is_finite() { format!("{age:.0}초") } else { "한 번도 못 받음".into() };
                note.push(format!("허브 가격 끊김 {a} · 거래소 직접 조회로 감시 계속 · 무장 코인 {}", rf.coins.iter().cloned().collect::<Vec<_>>().join("·")));
            }
            let gap = if shadow { REST_FEED_SHADOW_GAP_S } else { REST_FEED_GAP_S };
            let fetch = since(rf.fetched.get(sym)) >= gap;
            if fetch {
                rf.fetched.insert(sym.into(), mono);
            } else if shadow && since(rf.said.get(sym)) >= REST_FEED_SHADOW_GAP_S {
                rf.said.insert(sym.into(), mono);
                quiet.push(format!("그림자: 허브 끊김 → 거래소 직접 조회했을 것 ({sym} · 실제 요청은 {REST_FEED_SHADOW_GAP_S:.0}초에 한 번)"));
            }
            let need_bar = rf.bars.get(sym).is_none_or(|(end, _)| now >= *end as f64 + 300.0);
            (note, quiet, fetch, need_bar)
        };
        if fetch {
            use crate::sign::{py_float, P};
            let px = self.bx.public("/fapi/v1/ticker/price", &[("symbol", P::s(sym))]).await.ok().and_then(|v| v.get("price").and_then(|p| py_float(p).ok()));
            let bar = if need_bar {
                self.bx.public("/fapi/v1/klines", &[("symbol", P::s(sym)), ("interval", P::s("5m")), ("limit", P::s("2"))]).await.ok().and_then(|v| {
                    v.as_array()?.iter().filter_map(|r| Some((r.get(0)?.as_i64()? / 1000 + 300, py_float(r.get(4)?).ok()?))).filter(|(end, _)| *end as f64 <= now).last()
                })
            } else {
                None
            };
            let rf = self.rest_feed.as_mut().unwrap();
            if let Some(px) = px {
                let v = rf.secs.entry(sym.into()).or_default();
                let t = now.floor() as i64;
                match v.last_mut() {
                    Some(l) if l.0 == t => l.1 = px,
                    _ => v.push((t, px)),
                }
                v.retain(|x| x.0 > t - coreval::SEC_KEEP);
            }
            if let Some(b) = bar {
                rf.bars.insert(sym.into(), b);
            }
            if px.is_none() {
                // 허브도 거래소도 못 읽는다 = 감시가 눈을 감은 상태 -- 60초에 한 번은 알림으로(나머지 틱은 로그 줄만)
                if since(rf.said.get("fail")) >= 60.0 {
                    rf.said.insert("fail".into(), mono);
                    note.push(format!("🔴허브·거래소 둘 다 가격을 못 읽음({sym}) -- 손절 감시가 멈춰 있다 · 다음 틱에 다시"));
                } else {
                    quiet.push(format!("거래소 직접 조회 실패({sym} 가격) -- 다음 틱에 다시"));
                }
            }
        }
        for n in note.drain(..) {
            self.fallback_note(n);
        }
        self.hub.logs.lock().unwrap().extend(quiet.drain(..).map(|q| format!("rtorder {q}"))); // 알림 아님(로그 줄만)
        coreval::bars(self.rest_feed.as_ref().unwrap().bars.get(sym).copied(), now)
    }
    fn shadow(&self, what: String) -> bool {
        if self.bx.is_shadow() {
            self.would.lock().unwrap().push(what);
            return true;
        }
        false
    }
}
impl WatchIo for Ops {
    fn now(&self) -> f64 {
        self.bx.time()
    }
    fn exec_enabled(&self) -> bool {
        crate::plan::exec_enabled()
    }
    fn order_locked(&self) -> bool {
        self.front.order_lock.try_lock().is_err()
    }
    /// 감시 주기 잠 -- 체결 알림(Hub.wake)이면 일찍 깨고, 멈춤 신호면 false(원본 CancelledError).
    async fn nap(&mut self, sec: f64) -> bool {
        if self.stopped.load(Ordering::SeqCst) {
            return false;
        }
        // 허브가 돌아왔으면 다음 틱부터 허브 값(틱 머리에서만 바꾼다 -- 한 틱 안에서 두 원천을 섞지 않게)
        let back = self.rest_feed.as_ref().and_then(|r| r.on).filter(|_| self.hub_stale().is_none());
        if let Some(t0) = back {
            let rf = self.rest_feed.as_mut().unwrap();
            let coins = std::mem::take(&mut rf.coins).into_iter().collect::<Vec<_>>().join("·");
            *rf = RestFeed { alert_every: rf.alert_every, ..Default::default() };
            let line = format!("허브 가격 돌아옴 · 거래소 직접 조회 {:.0}초 끝 · 허브 값으로 감시 · 코인 {coins}", t0.elapsed().as_secs_f64());
            self.fallback_note(line);
        }
        tokio::select! {
            _ = tokio::time::sleep(std::time::Duration::from_secs_f64(sec)) => {}
            _ = self.hub.wake.notified() => {}
            _ = self.stop.notified() => {}
        }
        !self.stopped.load(Ordering::SeqCst)
    }
    async fn account(&mut self) -> Result<Value, String> {
        unreachable!("계좌는 Wired 가 읽는다")
    }
    async fn produce_account(&mut self) -> Result<Value, String> {
        unreachable!("계좌는 Wired 가 읽는다")
    }
    async fn bars(&mut self, asset: &str) -> Result<Vec<Value>, String> {
        if let (Some(rf), Some(sym)) = (&self.rest_feed, crate::assemble::market_symbol(asset)) {
            // 대체 중이면(이 틱에 이미 들어갔으면) 그대로 · 아니면 허브가 낡았을 때 들어간다 -- 감시가 무장 코인에만 bars 를 부른다(무장 없음 = 요청 0)
            let age = self.hub_stale();
            if rf.on.is_some() || age.is_some() {
                return Ok(self.rest_bars(asset, sym, age).await); // 허브가 이 틱 안에 돌아왔어도 틱 끝까지 대체(다시 알리지는 않는다)
            }
        }
        let f = self.feed.lock().unwrap(); // 감시 5분봉 = 화면 심볼(USDT) -- 원본 load_market_history
        Ok(coreval::bars(crate::assemble::market_symbol(asset).and_then(|s| f.bar5m.get(s)).copied(), self.bx.time()))
    }
    fn sec_prices(&mut self, asset: &str) -> Result<Option<Vec<(f64, f64)>>, String> {
        if let (Some(rf), Some(sym)) = (self.rest_feed.as_ref().filter(|r| r.on.is_some()), crate::assemble::market_symbol(asset)) {
            return Ok(coreval::sec_prices(rf.secs.get(sym).map(Vec::as_slice)).or(Some(vec![]))); // 대체 중 = 거래소 직접 조회 값만(허브 값과 안 섞는다)
        }
        let f = self.feed.lock().unwrap();
        Ok(coreval::sec_prices(crate::assemble::market_symbol(asset).and_then(|s| f.secs.get(s)).map(Vec::as_slice)))
    }
    async fn clear_bracket(&mut self, s: &str, p: &str, only_sl: bool, only_tp: bool) -> Result<Value, String> {
        if self.shadow(format!("CLEAR {s} {p} only_sl={only_sl} only_tp={only_tp}")) {
            return Ok(json!({"cancelled": 0, "errors": [SHADOW_NOTE]}));
        }
        Ok(bracket::clear_bracket(&mut self.bx, s, p, only_sl, only_tp).await)
    }
    async fn exit_plan(&mut self, _: &str, _: f64, _: &str, _: &str) -> Result<Value, Value> {
        unreachable!("청산 조립은 Wired 가 한다")
    }
    async fn run_exit(&mut self, _: &Value, _: &mut Obj) -> Result<(), String> {
        unreachable!("청산 집행은 Wired 가 한다")
    }
    async fn place_bracket(&mut self, spec: &Value, s: &str, p: &str, strict: bool) -> Result<Value, String> {
        if self.shadow(format!("BRACKET {s} {p} {spec}")) {
            return Ok(json!({"placed": false, "reason": SHADOW_NOTE}));
        }
        Ok(bracket::place_bracket(&mut self.bx, spec, s, p, strict).await)
    }
    async fn place_tp_ladder(&mut self, legs: &Value, s: &str, p: &str) -> Result<Value, String> {
        if self.shadow(format!("TP_LADDER {s} {p} {legs}")) {
            return Ok(json!({"placed": false, "reason": SHADOW_NOTE}));
        }
        bracket::place_tp_ladder(&mut self.bx, legs.as_array().map(Vec::as_slice).unwrap_or(&[]), s, p).await
    }
    async fn cancel_wait_orphans(&mut self, syms: &[String]) -> Result<Value, String> {
        if self.shadow(format!("CANCEL_WAIT_ORPHANS {syms:?}")) {
            return Ok(json!({"cancelled": [], "errors": [SHADOW_NOTE]}));
        }
        Ok(bracket::cancel_wait_orphans(&mut self.bx, &syms.iter().map(String::as_str).collect::<Vec<_>>()).await)
    }
    async fn cancel_exit_orders(&mut self, s: &str, p: &str) -> Result<Value, String> {
        if self.shadow(format!("CANCEL_EXIT_ORDERS {s} {p}")) {
            return Ok(json!({"cancelled": 0, "errors": [SHADOW_NOTE]}));
        }
        Ok(bracket::cancel_exit_orders(&mut self.bx, s, p).await)
    }
    fn alert(&mut self, msg: &str) {
        self.alerts.push(msg.into());
        // 원본 bracket_tick_alert: html.escape 해서 뒤에서 보낸다(최대 8초 -- 감시를 기다리게 하지 않는다 · 결과는 안 본다). 그림자 = 보내지 않고 «안 보낸 알림»
        if self.shadow(format!("TELEGRAM {msg}")) {
            return;
        }
        if let Some(t) = self.telegram.clone() {
            let text = html_escape(msg);
            tokio::task::spawn_blocking(move || t.send(&text));
        }
    }
}

/// 원본 `account_refresher` 의 바깥: 체결 알림(Hub.dirty) → 계좌 새로 읽기 → 공유 캐시 · 스트림 계좌 대조 → 번호(Hub.seq)+1 → 감시 깨움.
struct Refresher {
    rest: Binance,
    gap: f64,
    acct: Arc<SharedAccount>,
    hub: Arc<Hub>,
    stop: Stop,
}
impl RefreshIo for Refresher {
    async fn wait_dirty(&mut self) -> bool {
        if self.stop.flag.load(Ordering::SeqCst) {
            return false;
        }
        tokio::select! { _ = self.hub.dirty.notified() => {}, _ = self.stop.notify.notified() => {} }
        !self.stop.flag.load(Ordering::SeqCst)
    }
    /// acct_dirty.clear() -- 묶는 0.3초 사이에 온 알림은 이번 조회가 덮는다.
    fn clear_dirty(&mut self) {
        use futures_util::FutureExt;
        let _ = self.hub.dirty.notified().now_or_never();
    }
    fn gap(&self) -> f64 {
        self.gap
    }
    async fn sleep(&mut self, sec: f64) -> bool {
        if self.stop.flag.load(Ordering::SeqCst) {
            return false;
        }
        tokio::select! { _ = tokio::time::sleep(std::time::Duration::from_secs_f64(sec)) => {}, _ = self.stop.notify.notified() => {} }
        !self.stop.flag.load(Ordering::SeqCst)
    }
    async fn refresh(&mut self) -> Result<(), String> {
        self.acct.refresh(&mut self.rest, Some(&self.hub), false).await.map(|_| ())
    }
    fn wake(&mut self) {
        self.hub.seq.fetch_add(1, Ordering::SeqCst); // 원본: seq += 1 바로 뒤 wake_fills.set()
        self.hub.wake.notify_waiters();
    }
    fn log(&mut self, s: String) {
        self.hub.logs.lock().unwrap().push(s);
    }
}

pub struct Summary {
    pub ticks: u64,
    pub logs: Vec<String>,
    pub would: Vec<String>,
    pub shadow: bool,
}

/// 멈춤 손잡이(SIGTERM 이 누른다).
#[derive(Clone, Default)]
pub struct Stop {
    pub notify: Arc<tokio::sync::Notify>,
    pub flag: Arc<AtomicBool>,
}
impl Stop {
    pub fn stop(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }
}

/// 감시 틱(칸 사본 `w2`) 끝 → 접수 원본 칸(`d`)으로: 발동 청산이 올린 칸의 마지막 값(정리 결과 등) · 틱이 대기 칸에 쓴 취소(action·action_reason --
/// 도는 대기 집행에 바로 `push_live`) · 알림 표시. 그 밖 칸은 원본(접수가 그 사이 쓴 값)이 이긴다.
pub fn merge_tick(d: &mut Desk, w2: &mut Watcher, waits0: &Obj, touched: &[crate::watch::SlotId]) {
    for at in touched {
        *d.w.slot_mut(at) = w2.slot_mut(at).clone();
    }
    for (k, v) in w2.waits.iter() {
        if waits0.get(k) == Some(v) {
            continue;
        }
        if let (Some(cur), Some(nv)) = (d.w.waits.get_mut(k).and_then(Value::as_object_mut), v.as_object()) {
            for f in ["action", "action_reason"] {
                if let Some(x) = nv.get(f) {
                    cur.insert(f.into(), x.clone());
                }
            }
            d.push_live(&crate::intake::SlotRef::Wait(k.clone()));
        }
    }
    d.w.alerted.extend(w2.alerted.iter().cloned());
}

/// 몸통: 시작 복구 → (사용자 스트림 · 계좌 갱신기 · 허브 구독 · 루프백 HTTP 문과 함께) 감시 루프 → 멈춤. `mk` = 같은 설정의 `Binance` 를 하나 더 만든다(계좌·시세·집행·손절 함수가 각자 하나).
/// `hub` = 스트림 상태(`hub.acct_seq()` · `hub.us` -- 문의 /internal/acct 가 낸다) · `listener` = bin 이 묶어 둔 루프백 문(None = 문 없음 · 시험).
/// 감시·접수·작업이 **같은 `DeskCell`**(무장·대기 칸이 메모리에서도 하나 -- 원본 같은 dict) 과 **같은 계좌 한 곳**(`SharedAccount`)을 쓴다.
pub async fn run(cfg: &Config, mk: &dyn Fn() -> Binance, stop: Stop, hub: Arc<Hub>, listener: Option<tokio::net::TcpListener>) -> Summary {
    let _ = std::fs::write(cfg.dir.join(DIR_MARK), "rtorder 상태 폴더\n"); // 이 폴더의 접수 기록(order_requests.jsonl)은 rtorder 것 -- 재기동 때 파이썬 폴더로 보지 않게
    let would: Would = Arc::new(Mutex::new(vec![]));
    let feed = Arc::new(Mutex::new(Feed::default()));
    let shadow = mk().is_shadow();
    let front = Arc::new(Front::default());
    let acct = Arc::new(shared_account(cfg, shadow));
    let desk = Arc::new(DeskCell::new(Desk::new(Watcher::new(&cfg.dir, &cfg.eth_symbol))));
    let ops = |front: &Arc<Front>| Ops { bx: mk(), feed: feed.clone(), hub: hub.clone(), stop: stop.notify.clone(), stopped: stop.flag.clone(), would: would.clone(), alerts: vec![],
                                         telegram: cfg.telegram.clone(), front: front.clone(),
                                         rest_feed: cfg.hub_url.is_some().then(|| RestFeed { alert_every: cfg.fallback_alert_sec, ..Default::default() }) };
    // 원본 기동 훅 게이트: start_wait_cleanup = 실행 스위치 · start_user_stream = 실행 스위치 + 키(주문이 없는 곳은 알림도 필요 없다)
    let gate = crate::plan::exec_enabled();
    let streaming = cfg.stream && gate && mk().has_keys();
    let wired = || {
        let mut w = Wired::new(ops(&front), mk(), Cached::new(mk()), GuardEx { bx: mk(), would: would.clone() }, &cfg.eth_symbol);
        w.acct = acct.clone();
        if streaming {
            w.stream = Some(hub.clone()); // 청산 조립의 새 계좌 = 스트림 계좌(쓸 수 있을 때) · 아니면 REST
        }
        w
    };
    let mut io = wired();
    io.desk = Some(desk.clone());
    let mut logs: Vec<String> = vec![];
    let echo = |logs: &mut Vec<String>, more: Vec<String>| {
        if cfg.echo {
            for l in &more {
                println!("{l}");
            }
        } else {
            logs.extend(more);
        }
    };
    {
        let mut d = desk.lock().await;
        d.w.log(format!("rtorder 시작 · {} · 폴더 {} · 주기 {}초", if shadow { "그림자" } else { "실전송" }, cfg.dir.display(), cfg.period));
        // 원본 기동 훅 순서: start_wait_cleanup(남은 대기 주문 정리 → 지정가 대기 복구 파일로 무장) → 감시 시작
        // ponytail: 원본은 정리를 작업으로 띄우고 바로 감시를 시작한다 -- 여기는 정리를 끝낸 뒤 감시(첫 틱이 정리 전 상태를 보지 않게 · 기동이 그만큼 늦다)
        if gate {
            if let Err(e) = d.w.wait_cleanup(&mut io).await {
                d.w.log(format!("wait cleanup 실패: {e}"));
            }
        }
        let l = std::mem::take(&mut d.w.logs);
        echo(&mut logs, l);
    }
    let mut ticks = 0u64;
    let watch = async {
        loop {
            if !io.nap(cfg.period).await {
                break;
            }
            io.quotes.now = io.ops.bx.time();
            coreval::sync_cached(&feed.lock().unwrap(), &mut io.quotes); // 받아 둔 호가·변동성(허브) -- 낡으면 Cached 가 REST 로
            let Some(l) = watch_tick(&desk, &mut io, &hub, &stop).await else { break };
            echo(&mut logs, l);
            ticks += 1;
            if cfg.max_ticks.is_some_and(|m| ticks >= m) {
                stop.stop();
                break;
            }
        }
    };
    let stream = async {
        if streaming {
            let mut ls = LiveStream::new(mk(), &cfg.ws_base, hub.clone());
            let mut us = UserStream::default();
            tokio::select! { _ = user_stream_run(&mut ls, &mut us) => {}, _ = stop.notify.notified() => {} }
        }
    };
    let refresher = async {
        if streaming {
            let mut r = Refresher { rest: mk(), gap: if shadow { SHADOW_PUSH_GAP_S } else { crate::account::ACCOUNT_PUSH_GAP_S }, acct: acct.clone(), hub: hub.clone(), stop: stop.clone() };
            account_refresher(&mut r, &mut UserStream::default()).await;
        }
    };
    let sub = async {
        if let Some(url) = &cfg.hub_url {
            tokio::select! { _ = coreval::subscribe(url, feed.clone(), stop.flag.clone()) => {}, _ = stop.notify.notified() => {} }
        }
    };
    let door = async {
        if let Some(l) = listener {
            let dio = crate::door::DoorIo { ops: ops(&front), rest: mk(), acct: acct.clone(), stream: streaming.then(|| hub.clone()) };
            let d = crate::door::Door { desk: desk.clone(), hub: hub.clone(), front: front.clone(), feed: feed.clone(), dir: cfg.dir.clone(),
                                        io: tokio::sync::Mutex::new((dio, Cached::new(mk()))),
                                        make_task_io: Box::new(|| (wired(), GuardEx { bx: mk(), would: would.clone() }, Cached::new(mk()))) };
            d.serve(l, &stop).await;
        }
    };
    let ledger = ledger_loop(&acct, mk, &stop);
    let meter = meter_loop(cfg, shadow, &feed, &hub, &stop);
    tokio::join!(watch, stream, refresher, sub, door, meter, ledger);
    let mut d = desk.lock().await;
    logs.extend(std::mem::take(&mut d.w.logs));
    logs.extend(hub.logs.lock().unwrap().drain(..));
    logs.extend(io.ops.alerts.drain(..));
    let would = would.lock().unwrap().clone();
    Summary { ticks, logs, would, shadow }
}

/// 계좌 한 곳. 🔴그림자 = 같은 IP 의 파이썬 주문 경로 가중치를 지킨다: 감시 틱 계좌 캐시 60초 · 체결 뒤 다시 읽기 최소 30초 · userTrades 건너뜀(한 번 읽기 가중치 77 → 22)
///   실전송은 원본 그대로(10초 · 3초 · userTrades 포함)
fn shared_account(cfg: &Config, shadow: bool) -> SharedAccount {
    let mut a = SharedAccount::new(&cfg.eth_symbol);
    if shadow {
        a.ttl = cfg.shadow_account_ttl;
        a.book.get_mut().trades = false;
    } else {
        // 2026-11-30 가중치 줄이기(사용자 «권장대로»): 실전송 감시 틱(10초)마다 11심볼 userTrades(가중치 55)를 다시 묻던 것 → 심볼별 60초 기억 ·
        //   체결 알림 뒤 갱신기·화면 ?fresh=1 은 그 자리에서 새로(SharedAccount::refresh) -- 원장·entry_at 이 최대 60초 늦을 수 있는 건 체결 없는 동안뿐
        a.book.get_mut().fills_ttl = cfg.trades_ttl;
        if let Some(d) = &cfg.screen_dir { a.screen = Some(tokio::sync::Mutex::new(crate::screen::Screen::new(d.clone()))); }
    }
    a
}

/// 감시 틱 하나 -- 돌려주기 = 이번 틱 로그 줄(None = 멈춤 신호).
async fn watch_tick(desk: &DeskCell, io: &mut Wired<Ops, Binance, Cached<Binance>, GuardEx>, hub: &Hub, stop: &Stop) -> Option<Vec<String>> {
    // 틱은 칸 **사본**에서 돈다(칸 잠금을 쥐지 않는다 -- 원본처럼 기다리는 사이 접수가 돈다). 사본과 원본을 잇는 것:
    // ① exiting 표시 = 같은 Arc(B1) ② 발동 청산의 칸 = `Wired::run_exit_at` 이 원본에 «submitting»·결과를 올린다
    // ③ 틱 끝에 원본으로: 올린 칸의 마지막 값 · 대기 칸에 쓴 취소(action) -- 도는 대기 집행에 바로(push_live) · 로그·알림 표시
    // 접수 핸들러가 원본 칸에 남긴 로그 줄은 사본으로 한 번만 가져간다 -- 원본에 남기면 틱마다(2초) 같은 줄을 다시 찍는다
    //   (2026-11-22 서버 실측: 취소 한 번이 1분에 44줄 · 로그가 줄 수 × 틱 수로 자람)
    let mut w2 = {
        let mut d = desk.lock().await;
        let w = d.w.clone();
        d.w.logs.clear();
        w
    };
    let waits0 = w2.waits.clone();
    if let Err(e) = w2.drain_tp_fills(&hub.tp_fills) {
        w2.log(format!("tp_leg_filled: {e}"));
    }
    io.touched.clear();
    // R5: 멈춤 신호면 도는 틱(손절 청산 따라가기 포함)도 그 자리에서 취소한다(원본 stop_bracket_watcher 가 감시 작업을 cancel)
    let r = tokio::select! { r = w2.bracket_tick(io) => Some(r), _ = stop.notify.notified() => None };
    let r = r?;
    if let Err(e) = r {
        w2.log(format!("bracket watch: {e}"));
    }
    let mut d = desk.lock().await;
    let touched: Vec<_> = io.touched.drain(..).collect();
    merge_tick(&mut d, &mut w2, &waits0, &touched);
    let mut l = std::mem::take(&mut w2.logs);
    l.extend(hub.logs.lock().unwrap().drain(..));
    l.extend(io.ops.alerts.drain(..));
    Some(l)
}

/// 2026-11-23 원장 주기(원본 keep_trip_ledger · 300초): 브라우저가 닫혀 있어도 닫힌 왕복을 적는다 -- 거래소 userTrades 는 7일이 지나면 사라진다
async fn ledger_loop(acct: &SharedAccount, mk: &dyn Fn() -> Binance, stop: &Stop) {
    if acct.screen.is_some() {
        let mut rest = mk();
        loop {
            match acct.cached(&mut rest, None).await {
                Ok(p) => {
                    for l in acct.with_screen(p, &mut rest).await.1 {
                        println!("{l}");
                    }
                }
                Err(e) => println!("account_round_trips cycle failed (will retry next cycle): {e}"),
            }
            tokio::select! { _ = tokio::time::sleep(std::time::Duration::from_secs_f64(crate::screen::RECORD_SEC)) => {}, _ = stop.notify.notified() => break }
            if stop.flag.load(Ordering::SeqCst) {
                break;
            }
        }
    }
}

/// 요청 계량 한 줄(서버에서 그림자가 더하는 가중치를 본다) -- 실전송도 찍는다(쉼은 그림자만)
async fn meter_loop(cfg: &Config, shadow: bool, feed: &Mutex<Feed>, hub: &Hub, stop: &Stop) {
    let _ = crate::http::meter::take();
    loop {
        tokio::select! { _ = tokio::time::sleep(std::time::Duration::from_secs_f64(cfg.meter_sec)) => {}, _ = stop.notify.notified() => break }
        if stop.flag.load(Ordering::SeqCst) {
            break;
        }
        let (n, w, used, skipped) = crate::http::meter::take();
        let line = format!("rtorder 요청 계량 · 지난 {}초 · 요청 {n} · 가중치 {w}(추정) · 거래소 사용 가중치(마지막 응답) {used} · 쉰 요청 {skipped}{}",
                           cfg.meter_sec, if shadow { " · 그림자" } else { "" });
        // 허브: 구독 루프가 남긴 닫힘 사유 + N초 넘게 못 받았으면 한 줄(떠 있고 panic 0 인데 감시 자료가 빈 상태를 드러낸다)
        let mut lines = vec![line];
        {
            let mut f = feed.lock().unwrap();
            lines.append(&mut f.logs);
            if cfg.hub_url.is_some() {
                let h = f.health(coreval::wall());
                if h["stale"] == true {
                    lines.push(format!("rtorder 허브 가격 못 받음 · 마지막 수신 뒤 {}초 · 연결 {} · 붙은 횟수 {}", h["last_rx_age_s"], h["connected"], h["connects"]));
                }
            }
        }
        for line in lines {
            if cfg.echo {
                println!("{line}");
            } else {
                hub.logs.lock().unwrap().push(line);
            }
        }
    }
}
