//! 차트 위 주문 층(원본 dashboard/live/app.js 415~1560 · 12383~12760 의 상태·처리기를 줄 그대로 옮김 -- 그리기는 ordui.rs).
//!   선 주문 도구(lineTool: LONG/SHORT 줄 → 익절·손절·진입선 끌기 · 미리보기 · 증거금·배수 · 손익비 · 진입 · ✕) · 지정가·감시 대기(placed · 끌면 limit-amend · PEG·TAKER · ✕ 취소) ·
//!   세워 둔 추가 진입 대기(lineParked) · 들어간 선(armed: 익절·손절·조각 끌기 → modify · 넘어간 손절 확인 · + 나누기 · ✕ 두 번 지우기) · 선 초안(add) ·
//!   MANAGE 막대(청산 25·50·100 · 선 칩) · 차트 위 상태 줄(#ordStat: 결과·대기·말풍선 · 대기 취소 두 번 · peg ✕) · 대기 조회(status?asset · 3초).
//! 요청 = 원본과 같은 주소·방법(같은 출처 · rtserve 가 rtorder 로 넘긴다) -- 접착 할 일 {"Ord":{kind,url,method}} → 답 {"s":상태,"b":글} · 끊김 = null(원본 fetch 예외 «Failed to fetch»).
//! 시계 = 부르는 쪽의 Date.now(ms) · setTimeout = 이 파일 안 타이머 표(같은 마감이면 건 차례 -- 브라우저와 같다) · tick 이 돌린다.
//! 키보드·터치(11-29 둘째): 진입 단추 = 마우스는 누르면 바로 · 키보드(click detail 0)·터치 = 두 번(30초 확인) · 청산 = 키보드·터치는 click(src ep-key·ep-touch) ·
//!   터치로 실주문 선(대기 지정가·들어간 선)을 0.25초 안에 쓸면 안 옮기고 «잠깐 누른 뒤» 안내 · 꼬리표 «15분·24h 안 닿을 확률» 덧말 · 차트 진입 배지 누름 = MANAGE 막대 · 들어간 꼬리표 겹침 정리(26px).
//! 틱 보기(tick.rs)면 geo = 주문 칸 자리(tick = true) · alt = 체결 버블·청산·일봉이 차트를 덮음(원본 ordAltOn -- 층을 숨긴다).
//! 안 옮김: 휴대폰 자리 · M0 주문 왕복 측정.
use crate::data::to_fixed;
use serde_json::{json, Value};

pub const CONFIRM_WINDOW_MS: f64 = 30000.0;
const STATUS_POLL_MS: f64 = 3000.0;
const TAKER_ARM_MS: f64 = 5000.0;
const MANUAL_LEV_AUTO: f64 = 10.0;
const ARMED_TOUCH_HOLD_MS: f64 = 250.0;
pub const LINE_RR: [f64; 4] = [1.0, 1.5, 2.0, 3.0];

// ── JS 값 흉내(Number(x) || 0 · 참거짓 · 글자로) ──
pub fn nz(v: &Value) -> f64 {
    let x = match v { Value::Number(n) => n.as_f64().unwrap_or(0.0), Value::String(s) => { let t = s.trim(); if t.is_empty() { 0.0 } else { t.parse().unwrap_or(f64::NAN) } } Value::Bool(b) => *b as u8 as f64, _ => 0.0 };
    if x.is_nan() { 0.0 } else { x }
}
pub use crate::data::truthy;
/// `${v}` (JS 글자 바꿈)
pub fn js_str(v: &Value) -> String { match v { Value::String(s) => s.clone(), Value::Number(n) => num_str(n.as_f64().unwrap_or(0.0)), Value::Bool(b) => b.to_string(), Value::Null => "null".into(), Value::Array(a) => a.iter().map(|x| if x.is_null() { String::new() } else { js_str(x) }).collect::<Vec<_>>().join(","), Value::Object(_) => "[object Object]".into() } }
/// JS 숫자 → 글자(정수면 소수점 없이 · 아니면 가장 짧은 표현 -- 보통 범위에서 Rust {} 와 같다)
pub fn num_str(x: f64) -> String { if x.is_nan() { "NaN".into() } else if x == x.trunc() && x.abs() < 1e21 { format!("{}", x as i64) } else { format!("{x}") } }
/// a || b || c (JS) -- 처음 참인 값
fn or_s(vs: &[&Value]) -> Option<String> { vs.iter().find(|v| truthy(v)).map(|v| js_str(v)) }
/// toLocaleString("en-US", {min=max=d})
pub fn loc(x: f64, d: usize) -> String {
    if x.is_nan() { return "NaN".into(); }
    let s = to_fixed(x.abs(), d);
    let (i, f) = s.split_once('.').map_or((s.as_str(), ""), |(a, b)| (a, b));
    let mut g = String::new();
    for (k, c) in i.chars().enumerate() { if k > 0 && (i.len() - k) % 3 == 0 { g.push(','); } g.push(c); }
    format!("{}{g}{}{f}", if x < 0.0 && s.bytes().any(|b| b.is_ascii_digit() && b != b'0') { "-" } else { "" }, if f.is_empty() { "" } else { "." })
}
pub fn line_dig(v: f64) -> usize { if v >= 100.0 { 2 } else { 4 } }
pub fn line_fmt(v: f64) -> String { loc(v, line_dig(v)) }
pub fn line_px(v: f64) -> String { to_fixed(v, line_dig(v)) }
fn acct_px(v: f64) -> String { loc(v, if v.abs() < 10.0 { 4 } else { 2 }) }
fn enc(s: &str) -> String { s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.!~*'()".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect() }
const LABELS: [(&str, &str, &str); 5] = [("eth", "ETH", "ETHUSDT"), ("btc", "BTC", "BTCUSDT"), ("soxl", "SOXL", "SOXLUSDT"), ("qqq", "QQQ", "QQQUSDT"), ("spy", "SPY", "SPYUSDT")];
fn label(a: &str) -> Option<(&'static str, &'static str)> { LABELS.iter().find(|l| l.0 == a).map(|l| (l.1, l.2)) }
/// Date.parse(ISO) -- 시각대 표기 없으면 UTC 로 읽는다(ponytail: 원본은 그때 보는 사람 시계 -- 서버는 늘 +00:00 을 붙인다)
pub fn date_parse(s: &str) -> f64 {
    let b = s.as_bytes();
    let n = |i: usize, k: usize| -> Option<i64> { s.get(i..i + k)?.parse().ok() };
    let (Some(y), Some(mo), Some(d)) = (n(0, 4), n(5, 2), n(8, 2)) else { return f64::NAN };
    let (h, mi, se) = if b.len() >= 19 { (n(11, 2).unwrap_or(0), n(14, 2).unwrap_or(0), n(17, 2).unwrap_or(0)) } else { (0, 0, 0) };
    let mut i = 19; let mut ms = 0.0;
    if b.get(i) == Some(&b'.') { let j = i + 1 + b[i + 1..].iter().take_while(|c| c.is_ascii_digit()).count(); ms = format!("0.{}", &s[i + 1..j]).parse::<f64>().unwrap_or(0.0) * 1000.0; ms = ms.trunc(); i = j; }
    let off = match b.get(i) { Some(b'+') | Some(b'-') => { let sg = if b[i] == b'-' { -1 } else { 1 }; sg * (n(i + 1, 2).unwrap_or(0) * 60 + n(i + 4, 2).unwrap_or(0)) } _ => 0 };
    let days = { let (y, m) = if mo <= 2 { (y - 1, mo + 9) } else { (y, mo - 3) }; let era = y.div_euclid(400); let yoe = y - era * 400; let doy = (153 * m + 2) / 5 + d - 1; era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468 };
    ((days * 86400 + h * 3600 + mi * 60 + se - off * 60) * 1000) as f64 + ms
}

/// 차트 자리(원본 chartGeo + svg.getScreenCTM 의 e·f -- 데스크톱 배율 1): 화면 y ↔ 가격
#[derive(Clone, Copy, Debug, Default)]
pub struct Geo { pub ymax: f64, pub ymin: f64, pub mt: f64, pub pb: f64, pub ml: f64, pub cw: f64, pub e: f64, pub f: f64 }
impl Geo {
    pub fn ok(&self) -> bool { self.ymax > self.ymin }
    /// 513 chartValAt
    pub fn val_at(&self, cy: f64) -> f64 { self.ymax - ((cy - self.f) - self.mt) * (self.ymax - self.ymin) / (self.pb - self.mt) }
    /// 화면 y(뒤집기 -- 그리기·하네스)
    pub fn y_of(&self, v: f64) -> f64 { self.f + self.mt + (self.ymax - v) * (self.pb - self.mt) / (self.ymax - self.ymin) }
}

/// 선 도구 하나(원본 lineTool · lineParked 원소)
#[derive(Clone, Debug, Default)]
pub struct Lt {
    pub id: u64, pub tp: f64, pub sl: f64, /** 0 = null(지금가 peg) */ pub entry: f64, pub plan: Option<Value>, pub err: String, pub fail: String, pub arm: f64, pub asset: String,
    pub add: bool, pub add_side: String, pub placed: bool, /** 0 = 없음 */ pub wid: i64, pub busy: bool, pub stop_p: bool, pub trig: bool, pub px: f64, pub amended: f64,
    pub tk_k: String, pub tk_at: f64, pub tk_arm: f64,
}
impl Lt { pub fn wid1(&self) -> i64 { if self.wid != 0 { self.wid } else { 1 } } }
#[derive(Clone, Debug)]
pub struct Drag { pub k: &'static str, pub y0: f64, pub off: f64, pub moved: bool, pub t0: f64, pub touch: bool }
/// 들어간 선 끌기·보내기·결과(원본 armedEdit -- 결과만 남은 것도 같은 칸)
#[derive(Clone, Debug, Default)]
pub struct Edit { pub key: String, pub k: &'static str, pub tp: f64, pub sl: f64, pub tpi: Option<usize>, pub sli: Option<usize>, pub y0: f64, pub off: f64, pub moved: bool,
    pub busy: bool, pub cfm: bool, pub slup_fix: Option<u8>, pub err: String, pub ok_at: f64, pub tp_ok: Option<bool>, pub warn: String, pub err_shown: f64, pub t0: f64, pub touch: bool, pub hint: String }
#[derive(Clone, Debug, Default)]
pub struct Draft { pub id: u64, pub key: String, pub leg: &'static str, pub side: String, pub level: f64, pub busy: bool, pub err: String, pub drag: bool, pub y0: f64, pub lv0: Option<f64>, pub moved: bool, pub cfm: bool, pub slup_fix: Option<u8> }
#[derive(Clone, Debug, Default)]
pub struct Pending { pub side: String, pub kind: String, pub pct: f64, pub asset: String, pub lev: f64, pub fresh: bool, pub tp: String, pub sl: String, pub limit: String, pub src: String, pub exec: String }
#[derive(Clone, Debug)]
pub struct Peg { pub side: String, pub price: f64, pub qty: f64, pub filled: f64, pub action: String, pub asset: String }
/// 상태 줄 칸 하나(snapEntryResult · snapWait · ordSay) -- 글·색·숨김 + 결과 칸 «대기 취소» 단추(글·막힘·무장)
#[derive(Clone, Debug, Default)]
pub struct Note { pub hidden: bool, pub text: String, pub tone: String, pub btn: Option<(String, bool, bool)>, pub done_at: String, ah: u64, gn: u64 }
impl Note { fn key(&self) -> String { format!("{}|{}|{:?}", self.tone, self.text, self.btn) } fn bad(&self) -> bool { self.tone == "bad" || self.text.contains('🔴') || self.text.contains('⚠') || self.btn.as_ref().is_some_and(|b| b.0.contains('🔴') || b.0.contains('⚠')) } }

/// 들어간 선 꼬리표 하나(armed_tags): 글 = off + amt + pc + st + reach(원본 textContent 차례 -- 그릴 땐 «·» 로 가른다)
#[derive(Clone, Debug)]
pub struct ATag { pub k: &'static str, pub i: Option<usize>, pub v: f64, pub y: f64, pub off: &'static str, pub amt: String, pub pc: Option<String>, pub st: String, pub reach: String, pub cross: bool }
impl ATag {
    pub fn text(&self) -> String { format!("{}{}{}{}{}", self.off, self.amt, self.pc.as_deref().unwrap_or(""), self.st, self.reach) }
    /// 그릴 글(.lt-m 덧말마다 앞에 «·»)
    pub fn label(&self) -> String { let mut s = format!("{}{}", self.off, self.amt); for m in [self.pc.as_deref().unwrap_or(""), &self.st, &self.reach] { if !m.is_empty() { s += " · "; s += m; } } s }
}
#[derive(Clone, Debug)]
enum Tm { Preview(u64), Render, PollStatus, WaitPoll, EntryCancelDisarm, EpDisarm, BusyReset, Hide(u8, String), PopClose, HintClear(String) }
#[derive(Clone, Debug)]
enum Cont { Preview { tid: u64, seq: u64 }, Submit(Pending), PollStatus, WaitPoll(String), WaitAction { action: String, busy_reset: bool }, Taker { tid: u64, a: String }, Amend(u64),
    EntryCancel(u64), PegCancel, DraftAdd { id: u64, key: String, leg: &'static str }, Modify(String), Legs { kind: &'static str, rm: bool, key: String }, LinePress { k: String, act: String, key: String }, Acct }

pub struct St {
    pub asset: String, pub price: f64, pub geo: Option<Geo>, pub acct: Value,
    pub tool: Option<Lt>, pub parked: Vec<Lt>, pub pct: f64, pub drag: Option<Drag>, prev_t: u64, prev_seq: u64, pub fold: bool,
    pub lev_auto: bool, pub lev: f64, pub lev_max: f64, pub busy: bool,
    /// 상태 알림 자동 접힘(ms) -- 12-15 데스크톱 1초 · 원본 app.js(폰) 10초 = 대조 시험(ord_parity)은 10000 으로 맞댄다
    pub hide_ms: f64,
    pub peg: Option<Peg>, pub cancel_armed: bool, cancel_t: u64, cancel_live: bool,
    pub res: Note, pub wait: Note, pub say: Note, wait_hid: String,
    wait_timer: u64, wait_live: bool, pub wait_asset: String, pub wait_wid: i64,
    pub edit: Option<Edit>, pub adrag: bool, pub draft: Option<Draft>, pub ep_arm: String, ep_arm_t: u64, pub ep_busy: bool, pub pop: Option<String>, /** 들어간 선 아래 한 줄(마지막 장에 그린 글) */ pub anote: (String, bool), px_by: std::collections::HashMap<String, f64>,
    timers: Vec<(f64, u64, Tm)>, tseq: u64, conts: Vec<(u64, Cont)>, cseq: u64, ids: u64,
    /// 할 일(접착 · 차례대로): {"Ord":{kind,url,method}} · {"Get":{kind:"Acct",url}} · {"Store":{key,val}}
    pub out: Vec<Value>, pub api: String,
    /// 마지막으로 선 도구를 누른 손(linePt -- 키보드는 안 바꾼다) · 막대 누름이 터치였나(entryPop touched)
    pub pt: String, pub pop_touch: bool,
    /// latestRiskRadar(/api/risk-radar -- 한 화면 ⑤ 줄 카드가 받은 것) · S.all(/api/liq-tab?asset=all 10분 -- 여기서 묻는다) · 덮음(ordAltOn) · 틱 주문 칸 위(ordTick)
    pub radar: Value, pub all: Value, all_at: f64, pub alt: bool, pub tick: bool,
}

impl St {
    pub fn new(asset: &str, api: &str, now: f64, store: &Value) -> Self {
        // 431 linePct(5% 단위 · 저장 없음 = 10) · 521 lineFold
        let lp = store["linePct"].as_str().map(|s| s.trim().parse::<f64>().unwrap_or(f64::NAN)).unwrap_or(0.0);
        let r = (lp / 5.0).round() * 5.0;
        let pct = (if r.is_nan() || r == 0.0 { 10.0 } else { r }).clamp(5.0, 100.0);
        let mut s = Self { asset: asset.into(), price: 0.0, geo: None, acct: Value::Null, tool: None, parked: vec![], pct, drag: None, prev_t: 0, prev_seq: 0, fold: store["ltFold"].as_str() == Some("1"),
            lev_auto: true, lev: 10.0, lev_max: 50.0, busy: false, hide_ms: 1000.0, peg: None, cancel_armed: false, cancel_t: 0, cancel_live: false,
            res: Note { hidden: true, ..Default::default() }, wait: Note { hidden: true, ..Default::default() }, say: Note { hidden: true, ..Default::default() }, wait_hid: String::new(),
            wait_timer: 0, wait_live: false, wait_asset: "eth".into(), wait_wid: 1, edit: None, adrag: false, draft: None, ep_arm: String::new(), ep_arm_t: 0, ep_busy: false, pop: None, anote: Default::default(), px_by: Default::default(),
            timers: vec![], tseq: 0, conts: vec![], cseq: 0, ids: 0, out: vec![], api: api.into(), pt: String::new(), pop_touch: false,
            radar: Value::Null, all: Value::Null, all_at: f64::NEG_INFINITY, alt: false, tick: false };
        s.set_timeout(now, 1500.0, Tm::WaitPoll); // 12742 새로고침·재접속 뒤에도 걸린 대기 주문을 다시 보인다
        s
    }
    // ── 타이머·요청 ──
    fn set_timeout(&mut self, now: f64, ms: f64, t: Tm) -> u64 { self.tseq += 1; self.timers.push((now + ms.max(0.0), self.tseq, t)); self.tseq }
    fn clear(&mut self, h: u64) { self.timers.retain(|t| t.1 != h); }
    fn req(&mut self, method: &str, path: String, c: Cont) {
        self.cseq += 1;
        self.conts.push((self.cseq, c));
        self.out.push(json!({"Ord": {"kind": format!("Ord{}", self.cseq), "url": format!("{}{path}", self.api), "method": method}}));
    }
    /// 2991 refreshBinanceAccount(true) -- 계좌 다시(서버 캐시 건너뜀)
    fn refresh_acct(&mut self) { self.req("GET", "/api/binance-account?fresh=1".into(), Cont::Acct); }
    pub fn take_out(&mut self) -> Vec<Value> { std::mem::take(&mut self.out) }
    /// 시계 → 마감 지난 타이머 차례대로(하나마다 다시 그리기 몫)
    pub fn tick(&mut self, now: f64) {
        if now - self.all_at >= 600000.0 { self.all_at = now; self.out.push(json!({"Get": {"kind": "OrdAll", "url": format!("{}/api/liq-tab?asset=all", self.api)}})); } // liq_tab.js fetchAll(10분 · 탭이 꺼져도 -- 24h 닿을 확률)
        while self.tick_one(now) {}
        self.sync(now);
    }
    /// fetchAll 답: ok 면 갈아 끼움 · 실패·ok 아님 = 옛 값
    pub fn on_all(&mut self, body: Option<&str>) { if let Some(j) = body.and_then(|b| serde_json::from_str::<Value>(b).ok()).filter(|j| truthy(&j["ok"])) { self.all = j; } }
    pub fn next_due(&self) -> Option<f64> { self.timers.iter().map(|t| t.0).min_by(f64::total_cmp) }
    /// 마감이 end 안인 가장 이른 타이머 하나(그 마감 시각으로) -- 없으면 false
    pub fn tick_one(&mut self, end: f64) -> bool {
        let Some(i) = self.timers.iter().enumerate().filter(|(_, t)| t.0 <= end).min_by(|a, b| a.1 .0.total_cmp(&b.1 .0).then(a.1 .1.cmp(&b.1 .1))).map(|x| x.0) else { return false };
        let (at, _, t) = self.timers.remove(i);
        self.fire(t, at);
        self.sync(at);
        true
    }
    fn fire(&mut self, t: Tm, now: f64) {
        match t {
            Tm::Preview(seq) => self.preview_fire(seq, now),
            Tm::Render => {}
            Tm::PollStatus => self.poll_status(),
            Tm::WaitPoll => self.wait_poll(),
            Tm::EntryCancelDisarm => { self.cancel_armed = false; if let Some(b) = self.res.btn.as_mut() { if !b.1 { b.2 = false; b.0 = "대기 취소".into(); } } }
            Tm::EpDisarm => self.ep_arm.clear(),
            Tm::BusyReset => if let Some(t) = self.tool.as_mut() { if t.busy { t.busy = false; } },
            Tm::Hide(w, key) => { let n = self.note(w); if n.key() == key { n.hidden = true; if w == 1 { let d = n.done_at.clone(); self.wait_hid = d; } } }
            Tm::PopClose => self.pop = None,
            Tm::HintClear(h) => if let Some(t) = self.tool.as_mut() { if t.err == h { t.err.clear(); } },
        }
    }
    fn note(&mut self, w: u8) -> &mut Note { match w { 0 => &mut self.res, 1 => &mut self.wait, _ => &mut self.say } }
    /// 12490 ordAutoHide -- 실패(빨강·🔴·⚠)는 ✕ 까지 남는다 · 1초 뒤 글이 그대로면 접는다(12-15 사용자 «알림창은 1초 뒤 자동으로» · 전엔 10초)
    fn auto_hide(&mut self, w: u8, now: f64) {
        let h = self.note(w).ah; self.clear(h);
        let n = self.note(w).clone();
        if n.hidden || n.bad() { return; }
        let id = self.set_timeout(now, self.hide_ms, Tm::Hide(w, n.key()));
        self.note(w).ah = id;
    }
    fn say(&mut self, text: String, tone: &str, now: f64) { self.say.tone = tone.into(); self.say.text = text; self.say.hidden = false; self.say.gn += 1; self.auto_hide(2, now); }

    // ── 계좌·코인 ──
    pub fn exec_symbol(&self) -> String { let a = &self.acct; let v = &a["exec_symbols"][&self.asset]; (if truthy(v) { js_str(v) } else if self.asset == "eth" && truthy(&a["exec_symbol"]) { js_str(&a["exec_symbol"]) } else { String::new() }).to_uppercase() }
    fn exec_or_eth(&self) -> String { let e = self.exec_symbol(); if e.is_empty() && self.asset == "eth" { "ETHUSDC".into() } else { e } }
    pub fn unit(&self) -> String { label(&self.asset).map_or(self.asset.to_uppercase(), |l| l.0.into()) }
    /// 12423 orderCoinOk
    pub fn coin_ok(&self) -> bool { let e = self.exec_or_eth(); !e.is_empty() && e.starts_with(&self.unit().to_uppercase()) }
    /// 2407 snapshotAccountPosition
    pub fn pos(&self) -> Option<&Value> {
        let ps = self.acct["positions"].as_array()?;
        let market = label(&self.asset).map_or(format!("{}USDT", self.asset.to_uppercase()), |l| l.1.into());
        let exec = self.exec_symbol();
        let base = market.strip_suffix("USDT").unwrap_or(&market).to_string();
        let order = if !exec.is_empty() && exec != market && exec.starts_with(&base) { vec![exec, market] } else { vec![market] };
        order.iter().find_map(|s| ps.iter().find(|p| p["symbol"].as_str() == Some(s)))
    }
    fn side_of(p: &Value) -> String { js_str(&p["side"]).to_uppercase() }
    pub fn pos_key(p: &Value) -> String { format!("{}:{}", js_str(&p["symbol"]), Self::side_of(p)) }
    /// 445 execPosSide
    fn exec_pos_side(&self, want: &str) -> bool {
        let sym = self.exec_or_eth();
        !sym.is_empty() && self.acct["positions"].as_array().is_some_and(|ps| ps.iter().any(|p| p["symbol"].as_str() == Some(&sym) && Self::side_of(p) == want && nz(&p["qty"]) != 0.0))
    }
    fn ba(&self, key: &str) -> Option<&Value> { self.acct["bracket_armed"].get(key).filter(|v| !v.is_null()) }
    /// 970 armedBasis
    pub fn armed_basis(b: &Value, dflt: f64) -> f64 {
        let (sp, sl, tp, tl) = (nz(&b["sl_price"]), nz(&b["sl_level"]), nz(&b["tp_price"]), nz(&b["tp_level"]));
        if sp > 0.0 && sl > 0.0 { sp / sl } else if tp > 0.0 && tl > 0.0 { tp / tl } else { let x = nz(&b["basis"]); if x != 0.0 { x } else { dflt } }
    }
    /// 2423 entryUsdt
    pub fn entry_usdt(&self, pos: &Value, cp: f64) -> f64 {
        let en = nz(&pos["entry_price"]);
        if !(en > 0.0) || !js_str(&pos["symbol"]).ends_with("USDC") { return en; }
        let bb = self.ba(&Self::pos_key(pos)).map_or(0.0, |b| Self::armed_basis(b, 0.0));
        let mk = nz(&pos["mark_price"]);
        en / if bb > 0.0 { bb } else if mk > 0.0 && cp > 0.0 { mk / cp } else { 1.0 }
    }
    /// 478 assetBalance
    fn balance(&self) -> Value { let q = if self.exec_symbol().ends_with("USDC") { "USDC" } else { "USDT" }; if truthy(&self.acct["balances"]) { let v = &self.acct["balances"][q]; if truthy(v) { v.clone() } else { json!({}) } } else { self.acct["balance"].clone() } }
    /// 482 lineMaxPct
    pub fn max_pct(&self) -> f64 { let b = self.balance(); let (eq, av) = (nz(&b["margin"]), nz(&b["available"])); if eq > 0.0 && av > 0.0 { (100.0 * av / eq).floor().clamp(1.0, 100.0) } else { 50.0 } }
    /// 12406 manualLevLocked · 12410 manualLevEffective
    pub fn lev_locked(&self) -> Option<f64> { let v = self.pos().map_or(0.0, |p| nz(&p["leverage"])); (v > 0.0).then_some(v) }
    pub fn lev_eff(&self) -> f64 { self.lev_locked().unwrap_or(if self.lev_auto { MANUAL_LEV_AUTO } else { self.lev }) }
    /// 1085 armedLinesNow → (키, 포지션, 무장, 방향)
    pub fn armed(&self) -> Option<(String, Value, Value, String)> {
        let sym = self.exec_or_eth();
        if sym.is_empty() { return None; }
        for p in self.acct["positions"].as_array()? {
            let side = Self::side_of(p); let k = format!("{}:{side}", js_str(&p["symbol"]));
            let Some(b) = self.ba(&k) else { continue };
            if p["symbol"].as_str() == Some(&sym) && nz(&p["qty"]) != 0.0 && truthy(&b["lines"]) && (nz(&b["tp_level"]) > 0.0 || truthy(&b["tp_off"])) && (nz(&b["sl_level"]) > 0.0 || truthy(&b["sl_off"])) {
                return Some((k, p.clone(), b.clone(), side));
            }
        }
        None
    }
    fn show_ok(&self) -> bool { self.geo.is_some_and(|g| g.ok()) && !self.alt && self.coin_ok() }
    fn val_at(&self, cy: f64) -> Option<f64> { self.geo.map(|g| g.val_at(cy)) }

    // ── 선 도구 계산(436~444) ──
    pub fn line_ref(t: &Lt, p: f64) -> f64 { if t.entry > 0.0 { t.entry } else { p } }
    pub fn line_side(t: &Lt, p: f64) -> &'static str {
        if t.add && !t.add_side.is_empty() { return if t.add_side == "SHORT" { "SHORT" } else { "LONG" }; }
        let r = Self::line_ref(t, p);
        if t.tp > r && t.sl < r { "LONG" } else if t.tp < r && t.sl > r { "SHORT" } else { "" }
    }
    pub fn line_stop(t: &Lt, p: f64) -> bool { if t.placed { return t.stop_p; } let s = Self::line_side(t, p); t.entry > 0.0 && ((s == "LONG" && t.entry > p) || (s == "SHORT" && t.entry < p)) }
    fn nid(&mut self) -> u64 { self.ids += 1; self.ids }

    /// 원본 차트 다시 그리기마다 도는 renderLineTool·renderArmedLines 의 상태 바꾸기 몫(그리기 없음)
    pub fn sync(&mut self, now: f64) {
        if self.tool.as_ref().is_some_and(|t| t.asset != self.asset) { self.tool = None; }
        let p = self.price;
        if self.tool.is_some() && self.show_ok() && p > 0.0 {
            let (add, side) = { let t = self.tool.as_ref().unwrap(); (t.add, t.add_side.clone()) };
            if add && !self.exec_pos_side(&side) { self.tool.as_mut().unwrap().add = false; }
            let mx = self.max_pct();
            if self.pct > mx && !self.tool.as_ref().unwrap().placed { self.pct = mx; }
        }
        // renderLineDraft · pmSync
        let pos = self.pos().cloned();
        if let Some(d) = &self.draft { if !pos.as_ref().is_some_and(|p| Self::pos_key(p) == d.key && nz(&p["qty"]) != 0.0) { self.draft = None; } }
        if self.pop.is_some() {
            let on = pos.as_ref().is_some_and(|p| nz(&p["qty"]) != 0.0) && self.coin_ok() && !self.alt;
            if !on || pos.as_ref().is_some_and(|p| self.pop.as_deref() != Some(&Self::pos_key(p))) { self.pop = None; }
        }
        let a = self.armed();
        if a.is_none() || !self.show_ok() { if !self.adrag { self.edit = None; } return; }
        let (k, ..) = a.unwrap();
        if self.edit.as_ref().is_some_and(|e| e.key != k) { self.edit = None; }
        self.anote = self.armed_note(now); // DOM 글 = 이 장에 쓴 것(아래 8초 지움은 다음 장에 보인다 -- 원본 renderArmedLines 차례)
        if let Some(e) = self.edit.as_mut() { if !e.err.is_empty() { if e.err_shown == 0.0 { e.err_shown = now; } if now - e.err_shown > 8000.0 { self.edit = None; } } }
    }

    // ── 449 lineToolToggle(LONG/SHORT 단추 · 그 전에 entryPopClose) ──
    pub fn toggle(&mut self, want: &str, now: f64) {
        self.pop = None;
        let p = self.price;
        let cur = self.tool.as_ref().filter(|_| p > 0.0).map_or("", |t| Self::line_side(t, p));
        if self.tool.as_ref().is_some_and(|t| t.placed && t.add && t.add_side == want) && self.exec_pos_side(want) { let t = self.tool.take().unwrap(); self.parked.push(t); }
        if self.tool.as_ref().is_some_and(|t| t.placed) { return; }
        if self.tool.is_some() && cur == want { self.tool = self.parked.pop(); return; }
        let Some(g) = self.geo.filter(|g| g.ok()) else { return };
        if !(p > 0.0) { return; }
        if self.tool.as_ref().is_some_and(|t| t.add) { self.tool = None; }
        let arm = self.armed();
        if self.tool.is_none() && self.exec_pos_side(want) {
            let p1 = if want == "LONG" { 1.0 } else { -1.0 };
            let b = arm.as_ref().map(|a| a.2.clone()).unwrap_or(Value::Null);
            let id = self.nid();
            self.tool = Some(Lt { id, tp: if nz(&b["tp_level"]) > 0.0 { nz(&b["tp_level"]) } else { p * (1.0 + 0.02 * p1) }, sl: if nz(&b["sl_level"]) > 0.0 { nz(&b["sl_level"]) } else { p * (1.0 - 0.02 * p1) },
                asset: self.asset.clone(), add: true, add_side: want.into(), ..Default::default() });
            self.preview(now); return;
        }
        if !cur.is_empty() && self.tool.is_some() {
            let t = self.tool.as_mut().unwrap();
            t.tp = (2.0 * p - t.tp).max(0.01); t.sl = (2.0 * p - t.sl).max(0.01); t.entry = if t.entry != 0.0 { (2.0 * p - t.entry).max(0.01) } else { 0.0 };
            t.plan = None; t.err.clear(); t.arm = 0.0;
        } else {
            let (up, dn, sh) = (p + 0.6 * (g.ymax - p), p - 0.6 * (p - g.ymin), want == "SHORT");
            let id = self.nid();
            self.tool = Some(Lt { id, tp: if sh { dn } else { up }, sl: if sh { up } else { dn }, asset: self.asset.clone(), ..Default::default() });
        }
        self.preview(now);
    }
    /// 486 linePreview -- 끌기를 멈추고 0.5초 뒤 한 번
    fn preview(&mut self, now: f64) { let h = self.prev_t; self.clear(h); self.prev_seq += 1; let s = self.prev_seq; self.prev_t = self.set_timeout(now, 500.0, Tm::Preview(s)); }
    fn preview_fire(&mut self, seq: u64, _now: f64) {
        let p = self.price;
        let Some(t) = self.tool.clone() else { return };
        if t.placed { return; }
        let side = Self::line_side(&t, p);
        if side.is_empty() { let t = self.tool.as_mut().unwrap(); t.plan = None; t.err = "익절과 손절이 현재가 양쪽에 있어야 합니다".into(); return; }
        // 12433 manualEntryFetch
        if !self.coin_ok() { let d = json!({"ok": false, "error": "order_coin_mismatch", "detail": format!("{} 탭에서는 주문하지 않습니다", self.unit())}); self.preview_done(t.id, seq, Some(d)); return; }
        let lim = if t.entry > 0.0 { line_px(t.entry) } else { String::new() };
        let lq = if self.lev_eff() != 0.0 { format!("&lev={}", num_str(self.lev_eff())) } else { String::new() };
        let q = format!("&pct={}{lq}&tp={}&sl={}{}", num_str(self.pct), line_px(t.tp), line_px(t.sl), if lim.is_empty() { String::new() } else { format!("&limit={lim}{}", if Self::line_stop(&t, p) { "&stop=1" } else { "" }) });
        let path = format!("/api/manual-entry/preview?side={side}&asset={}{q}", self.asset);
        self.req("GET", path, Cont::Preview { tid: t.id, seq });
    }
    fn preview_done(&mut self, tid: u64, seq: u64, d: Option<Value>) {
        if self.tool.as_ref().map(|t| t.id) != Some(tid) || seq != self.prev_seq { return; }
        let mut lm = None;
        let t = self.tool.as_mut().unwrap();
        match d {
            None => { t.plan = None; t.err = "미리보기 실패".into(); }
            Some(d) => {
                if truthy(&d["ok"]) { t.plan = Some(d["plan"].clone()); t.err = if truthy(&d["plan"]["blocked"]) { js_str(&d["plan"]["blocked"]) } else { String::new() }; }
                else { t.plan = None; t.err = or_s(&[&d["detail"], &d["error"]]).unwrap_or("미리보기 실패".into()); }
                if truthy(&d["ok"]) { if let Some(st) = d["plan"]["leverage_steps"].as_array().filter(|a| !a.is_empty()) { let m = st.iter().map(nz).fold(f64::NEG_INFINITY, f64::max); lm = Some(((m / 5.0).floor() * 5.0).max(5.0)); } }
            }
        }
        if let Some(m) = lm { self.lev_max = m; }
    }
    /// 502 lineFire
    fn fire_line(&mut self, now: f64) {
        let p = self.price;
        let Some(t) = self.tool.clone() else { return };
        let side = Self::line_side(&t, p);
        if side.is_empty() { return; }
        if self.busy { self.tool.as_mut().unwrap().fail = "이전 주문 처리 중 -- 끝나면 다시 누르세요".into(); return; }
        self.tool.as_mut().unwrap().fail.clear();
        let lim = t.entry > 0.0;
        let stp = lim && Self::line_stop(&t, p);
        let (tp, sl, limit) = (line_px(t.tp), line_px(t.sl), if lim { line_px(t.entry) } else { String::new() });
        let pct = self.pct;
        self.fire_now(side, "entry", pct, true, tp, sl, limit, stp, String::new(), now);
    }
    /// 12749 manualFireNow
    #[allow(clippy::too_many_arguments)]
    fn fire_now(&mut self, side: &str, kind: &str, pct: f64, fresh: bool, tp: String, sl: String, limit: String, stop: bool, src: String, now: f64) {
        if self.busy { return; }
        let exec = if limit.is_empty() { String::new() } else { format!("&mode=limit{}", if stop { "&stop=1" } else { "" }) };
        let pd = Pending { side: side.into(), kind: kind.into(), pct, asset: self.asset.clone(), lev: self.lev_eff(), fresh, tp, sl, limit, src, exec };
        self.submit(pd, now);
    }
    fn res_set(&mut self, text: String, tone: &str) { self.res.text = text; self.res.tone = tone.into(); self.res.btn = None; self.res.gn += 1; }
    /// 12608 manualEntrySubmit
    fn submit(&mut self, pd: Pending, _now: f64) {
        if !self.coin_ok() || (!pd.asset.is_empty() && pd.asset != self.asset) {
            self.res.hidden = false; let u = self.unit(); self.res_set(format!("주문 취소 — 지금 탭({u})은 주문 심볼의 코인이 아닙니다"), "bad"); return;
        }
        self.busy = true;
        let h = self.res.ah; self.clear(h);
        self.res.hidden = false; self.res_set("주문 전송 중…".into(), "live");
        let exit = pd.kind == "exit";
        let q = format!("&pct={}{}{}{}{}{}{}", num_str(pd.pct), if exit || pd.lev == 0.0 { String::new() } else { format!("&lev={}", num_str(pd.lev)) }, if pd.fresh { "&fresh=1" } else { "" }, pd.exec,
            if pd.src.is_empty() { String::new() } else { format!("&src={}", pd.src) }, if !exit && !pd.tp.is_empty() { format!("&tp={}&sl={}", pd.tp, pd.sl) } else { String::new() },
            if !exit && !pd.limit.is_empty() { format!("&limit={}", pd.limit) } else { String::new() });
        let path = format!("/api/manual-{}/submit?side={}&asset={}&confirm=1{q}", if pd.kind.is_empty() { "entry" } else { &pd.kind }, pd.side, if pd.asset.is_empty() { "eth" } else { &pd.asset });
        self.req("POST", path, Cont::Submit(pd));
    }
    fn submit_fail(&mut self, pd: &Pending, msg: String) {
        self.res_set(msg.clone(), "bad");
        if !pd.tp.is_empty() { if let Some(t) = self.tool.as_mut() { t.fail = msg.strip_suffix("already_working").map_or(msg.clone(), |m| format!("{m}이 코인 주문이 진행 중입니다 -- 끝난 뒤 다시")); } }
        self.busy = false;
    }
    fn submit_done(&mut self, pd: Pending, r: Option<(u16, Option<Value>)>, now: f64) {
        let (s, d) = match r { None => return self.submit_fail(&pd, "주문 실패: Failed to fetch".into()), Some((s, None)) => return self.submit_fail(&pd, format!("주문 실패: 응답이 JSON 이 아닙니다 (HTTP {s})")), Some((s, Some(d))) => (s, d) };
        if !truthy(&d["ok"]) { let m = format!("주문 실패: {}", or_s(&[&d["detail"], &d["error"]]).unwrap_or(s.to_string())); return self.submit_fail(&pd, m); }
        if truthy(&d["wait"]) {
            self.busy = false;
            if !pd.limit.is_empty() { let w = nz(&d["wid"]) as i64; if let Some(t) = self.tool.as_mut() { t.placed = true; t.wid = if w != 0 { w } else { 1 }; t.arm = 0.0; t.err.clear(); } }
            self.res_set(if !pd.limit.is_empty() && pd.exec.contains("stop=1") { "감시 진입 — 차트가 선에 닿으면 최우선 호가로 따라가며 진입합니다(120초 · 남은 수량 버림 · 시장가 전환 없음). 선을 끌면 수정, «주문 취소»로 거둡니다".into() }
                else { "지정가 대기 — 선 가격에 걸어 두었습니다. 선을 끌면 주문이 수정되고, «주문 취소»로 거둡니다(시장가 전환 없음)".into() }, "live");
            self.auto_hide(0, now);
            self.wait_poll();
            return;
        }
        self.entry_result(&d["state"], "live");
        if !pd.tp.is_empty() && pd.limit.is_empty() && self.tool.is_some() { self.tool = None; }
        self.set_timeout(now, 800.0, Tm::PollStatus);
    }
    /// 12546 entryCancelableP · 12548 entryResultHtml
    fn entry_result(&mut self, st: &Value, tone: &str) {
        let ph = st["phase"].as_str().unwrap_or("");
        self.cancel_live = (ph == "working" || ph == "submitting") && st["kind"].as_str() != Some("exit") && !truthy(&st["switch"]) && st["plan"]["type"].as_str() != Some("MARKET");
        self.peg = self.cancel_live.then(|| Peg { side: js_str(&st["side"]), price: nz(&st["limit_price"]), qty: nz(if st["quantity"].is_null() { &st["plan"]["quantity"] } else { &st["quantity"] }), filled: nz(&st["filled"]),
            action: if truthy(&st["action"]) { js_str(&st["action"]) } else { String::new() }, asset: if truthy(&st["asset"]) { js_str(&st["asset"]) } else { "eth".into() } });
        let text = state_text(st, &self.unit());
        self.res_set(text, tone);
        if !self.cancel_live { self.cancel_armed = false; return; }
        let act = truthy(&st["action"]);
        let label = if act { "취소 요청됨 — 3초 안에 처리" } else if self.cancel_armed { "한 번 더 = 대기 취소(남은 수량 안 삼)" } else { "대기 취소" };
        self.res.btn = Some((label.into(), act, self.cancel_armed && !act));
    }
    /// 12575 manualEntryPollStatus
    fn poll_status(&mut self) { self.req("GET", "/api/manual-entry/status".into(), Cont::PollStatus); }
    fn poll_status_done(&mut self, d: Option<Value>, now: f64) {
        let Some(mut d) = d else { self.res_set("상태 조회 실패: Failed to fetch".into(), "bad"); self.busy = false; return; };
        let sx = d["side_exits"][&self.asset].clone();
        if truthy(&sx) && truthy(&sx["phase"]) && sx["phase"].as_str() != Some("idle") && d["state"]["asset"].as_str().filter(|s| !s.is_empty()).unwrap_or("eth") != self.asset { d["state"] = sx; }
        let st = d["state"].clone();
        let ph = st["phase"].as_str().unwrap_or("").to_string();
        let tone = if matches!(ph.as_str(), "error" | "taker_failed" | "rejected") || state_text(&st, &self.unit()).contains('🔴') { "bad" } else { "live" };
        self.entry_result(&st, tone);
        let bp = st["kind"].as_str() != Some("exit") && nz(&st["filled"]) > 0.0 && (!truthy(&st["bracket"]) || truthy(&st["add_order"]["pending"]));
        let sw = matches!(st["switch"]["phase"].as_str(), Some("exit" | "entry"));
        if ph == "submitting" || ph == "working" || bp || sw { let h = self.res.ah; self.clear(h); self.set_timeout(now, 1500.0, Tm::PollStatus); }
        else { self.busy = false; self.auto_hide(0, now); self.refresh_acct(); }
    }
    /// 12701 manualWaitPoll
    fn wait_poll(&mut self) { let h = self.wait_timer; self.clear(h); let a = self.asset.clone(); self.req("GET", format!("/api/manual-entry/status?asset={a}"), Cont::WaitPoll(a)); }
    fn wait_poll_done(&mut self, a: String, j: Option<Value>, now: f64) {
        let Some(j) = j else { self.wait_timer = self.set_timeout(now, 10000.0, Tm::WaitPoll); return; };
        let wl: Vec<Value> = if truthy(&j["wait_list"]) { j["wait_list"].as_array().cloned().unwrap_or_default() } else if truthy(&j["wait"]) { vec![j["wait"].clone()] } else { vec![] };
        if a != self.asset { return; }
        self.render_wait(wl.clone(), now);
        let live = wl.iter().any(wait_live);
        if self.wait_live && !live && self.wait_asset == a { self.refresh_acct(); }
        self.wait_live = live; self.wait_asset = a;
        if live { self.wait_timer = self.set_timeout(now, STATUS_POLL_MS, Tm::WaitPoll); }
    }
    /// 12665 renderManualWait
    fn render_wait(&mut self, list: Vec<Value>, now: f64) {
        let list: Vec<Value> = list.into_iter().filter(|x| truthy(x) && truthy(&x["phase"]) && x["phase"].as_str() != Some("idle")).collect();
        self.sync_waits(&list);
        let recent_p = |x: &Value| now - date_parse(x["done_at"].as_str().unwrap_or("")) < 600000.0;
        let w = list.iter().find(|x| wait_live(x)).cloned().or_else(|| {
            let mut v = list.clone();
            v.sort_by(|a, b| { let (x, y) = (date_parse(a["done_at"].as_str().unwrap_or("")), date_parse(b["done_at"].as_str().unwrap_or(""))); if x.is_nan() || y.is_nan() { std::cmp::Ordering::Equal } else { y.total_cmp(&x) } });
            v.first().cloned()
        });
        self.wait_wid = w.as_ref().map_or(1, |w| { let x = nz(&w["wid"]) as i64; if x != 0 { x } else { 1 } });
        let others: Vec<&Value> = list.iter().filter(|x| Some(*x) != w.as_ref()).collect();
        let lv: Vec<&&Value> = others.iter().filter(|x| wait_live(x)).collect();
        let ended: Vec<&&Value> = others.iter().filter(|x| !wait_live(x) && recent_p(x)).collect();
        let unit = self.unit();
        let mut also = String::new();
        if !lv.is_empty() {
            also += &format!(" ｜ 다른 대기 {}개(서로 독립): ", lv.len());
            also += &lv.iter().map(|x| format!("{} {} ({}/{})", if truthy(&x["stop"]) { "감시" } else { "지정가" }, if x["plan"]["limit"]["usdt"].is_null() { "-".into() } else { js_str(&x["plan"]["limit"]["usdt"]) },
                num_str(nz(&x["filled"])), num_str(nz(if x["quantity"].is_null() { &x["plan"]["quantity"] } else { &x["quantity"] })))).collect::<Vec<_>>().join(" · ");
        }
        for x in &ended { also += &format!(" ｜ 끝난 대기 — {}{}{}", state_text(x, &unit).replace('\n', " · "), if truthy(&x["cancel_reason"]) { format!(" ({})", js_str(&x["cancel_reason"])) } else { String::new() },
            if truthy(&x["recovered"]["reason"]) { format!(" · 🔴{}", js_str(&x["recovered"]["reason"])) } else { String::new() }); }
        let wv = w.clone().unwrap_or(Value::Null);
        let ph = wv["phase"].as_str().unwrap_or("idle").to_string();
        let live = wait_live(&wv);
        let recent = now - date_parse(wv["done_at"].as_str().unwrap_or("")) < 600000.0;
        let da = wv["done_at"].as_str().unwrap_or("").to_string();
        self.wait.hidden = ph == "idle" || live || !recent || (!da.is_empty() && da == self.wait_hid);
        if self.wait.hidden { return; }
        self.wait.done_at = da;
        let unit = label(wv["asset"].as_str().unwrap_or("")).map_or(unit, |l| l.0.into());
        let wk = if wv["mode"].as_str() == Some("limit") { if truthy(&wv["stop"]) { "감시 진입" } else { "지정가 대기" } } else { "기다리기" };
        let (t, tone);
        if ph == "restart_cancelled" {
            let n = wv["cancelled"].as_array().map_or(0, |a| a.len());
            let errs = wv["errors"].as_array().map_or(String::new(), |a| a.iter().map(js_str).collect::<Vec<_>>().join(" · "));
            let mut s = format!("서버 재시작 — 기다리던 진입 주문 {n}건을 거래소에서 취소했습니다(이미 든 몫·손절은 그대로){}", if errs.is_empty() { String::new() } else { format!(" · 🔴정리 실패: {errs}") });
            let rc = &wv["recovered"];
            if truthy(rc) { s += &if truthy(&rc["reason"]) { format!(" · 🔴{}", js_str(&rc["reason"])) } else if truthy(&rc["armed"]) { " · 그 사이 체결된 포지션에 익절·손절을 걸었습니다".into() } else { " · 체결된 포지션 없음".into() }; }
            tone = if !errs.is_empty() || truthy(&rc["reason"]) { "bad" } else { "live" };
            t = s;
        } else {
            t = format!("{wk} 끝 — {}{}{}", state_text(&wv, &unit).replace('\n', " · "), if truthy(&wv["taker_reason"]) { format!(" ({})", js_str(&wv["taker_reason"])) } else { String::new() }, if truthy(&wv["cancel_reason"]) { format!(" ({})", js_str(&wv["cancel_reason"])) } else { String::new() });
            tone = if matches!(ph.as_str(), "error" | "taker_failed" | "rejected") { "bad" } else { "" };
        }
        self.wait.tone = tone.into(); self.wait.text = t + &also; self.wait.gn += 1;
        self.auto_hide(1, now);
    }
    /// 659 lineSyncWaits
    fn sync_waits(&mut self, list: &[Value]) {
        if self.tool.as_ref().is_some_and(|t| t.asset != self.asset) { self.tool = None; }
        let a = self.asset.clone();
        self.parked.retain(|o| o.asset == a);
        let wid = |w: &Value| { let x = nz(&w["wid"]) as i64; if x != 0 { x } else { 1 } };
        let (mut keep, mut show) = (vec![], vec![]);
        for w in list {
            let (pl, br) = (&w["plan"], &w["plan"]["bracket"]);
            if w["mode"].as_str() != Some("limit") || !wait_live(w) || nz(&w["filled"]) > 0.0 || w["asset"].as_str().filter(|s| !s.is_empty()).unwrap_or("eth") != a { continue; }
            keep.push(wid(w));
            if nz(&br["tp_level"]) > 0.0 && nz(&br["sl_level"]) > 0.0 && nz(&pl["limit"]["usdt"]) > 0.0 { show.push((wid(w), w.clone())); }
        }
        if self.tool.as_ref().is_some_and(|t| t.placed && !keep.contains(&t.wid1())) { self.tool = None; }
        self.parked.retain(|o| !(o.placed && !keep.contains(&o.wid1())));
        for (wd, w) in &show {
            let has = self.tool.iter().chain(self.parked.iter()).any(|o| o.placed && o.wid1() == *wd);
            if has { continue; }
            let pl = &w["plan"];
            let id = self.nid();
            let ps = js_str(&pl["positionSide"]).to_uppercase();
            let o = Lt { id, placed: true, wid: *wd, asset: if truthy(&w["asset"]) { js_str(&w["asset"]) } else { "eth".into() }, add: truthy(&pl["add_keep"]), add_side: if pl["positionSide"].is_null() { String::new() } else { ps }, ..Default::default() };
            if self.tool.is_none() { self.tool = Some(o); } else { self.parked.push(o); }
        }
        if self.tool.is_none() && !self.parked.is_empty() { self.tool = Some(self.parked.remove(0)); }
        let dragging = self.drag.is_some();
        let upd = |t: &mut Lt, is_tool: bool| {
            if !t.placed { return; }
            let Some((_, w)) = show.iter().find(|(wd, _)| *wd == t.wid1()) else { return };
            if is_tool && (dragging || t.busy) { return; }
            let (pl, br) = (&w["plan"], &w["plan"]["bracket"]);
            t.tp = nz(&br["tp_level"]); t.sl = nz(&br["sl_level"]);
            t.entry = if (truthy(&w["pegged"]) || truthy(&w["triggered"])) && nz(&w["limit_price"]) > 0.0 && nz(&pl["limit"]["price"]) > 0.0 { nz(&w["limit_price"]) * nz(&pl["limit"]["usdt"]) / nz(&pl["limit"]["price"]) } else { nz(&pl["limit"]["usdt"]) };
            t.px = nz(&w["limit_price"]); t.amended = nz(&w["amends"]); t.stop_p = truthy(&w["stop"]) || truthy(&pl["stop"]); t.trig = truthy(&w["triggered"]) || truthy(&w["pegged"]);
            let mut p2 = pl.clone(); p2["quantity"] = json!(nz(if w["quantity"].is_null() { &pl["quantity"] } else { &w["quantity"] }));
            t.plan = Some(p2);
        };
        if let Some(t) = self.tool.as_mut() { upd(t, true); }
        for t in self.parked.iter_mut() { upd(t, false); }
    }
    /// 12719 manualWaitAction
    fn wait_action(&mut self, action: &str, wid: i64, busy_reset: bool) {
        let path = format!("/api/manual-entry/wait-action?action={action}&asset={}&wid={wid}&confirm=1", self.wait_asset);
        self.req("POST", path, Cont::WaitAction { action: action.into(), busy_reset });
    }

    // ── 선 도구 손(522 lineToolEl 처리기) -- y = 화면 y(clientY) ──
    /// 꼬리표 누름(k = "tp" | "sl" | "en")
    pub fn tag_down(&mut self, k: &'static str, cy: f64, touch: bool, now: f64) {
        self.pt = if touch { "touch" } else { "mouse" }.into();
        let p = self.price;
        let Some(t) = self.tool.as_ref() else { return };
        let lv = match k { "en" => Self::line_ref(t, p), "tp" => t.tp, _ => t.sl };
        let v0 = self.val_at(cy);
        self.drag = Some(Drag { k, y0: cy, off: match v0 { Some(v) if lv > 0.0 => lv - v, _ => 0.0 }, moved: false, t0: now, touch });
    }
    pub fn tag_move(&mut self, cy: f64, now: f64) {
        let (Some(d), Some(g)) = (self.drag.clone(), self.geo) else { return };
        if self.tool.is_none() { return; }
        let v1 = g.val_at(cy);
        let far = (cy - d.y0).abs() > 3.0;
        if self.tool.as_ref().unwrap().placed && far && !d.moved && d.touch && now - d.t0 < ARMED_TOUCH_HOLD_MS { // 대기 지정가 = 실주문 -- 쓸다 걸린 손가락은 무시
            let h = "선을 옮기려면 잠깐 누른 뒤 끄세요".to_string();
            self.drag = None; self.tool.as_mut().unwrap().err = h.clone();
            self.set_timeout(now, 3000.0, Tm::HintClear(h));
            return;
        }
        let dd = self.drag.as_mut().unwrap(); dd.moved = dd.moved || far;
        let v = (v1 + d.off).max(0.01);
        let p = self.price;
        let t = self.tool.as_mut().unwrap();
        if d.k == "en" {
            let s = Self::line_side(t, p); let up = (s == "LONG" && v > p) || (s == "SHORT" && v < p);
            if t.placed { if !s.is_empty() && up == t.stop_p && !t.trig { t.entry = v; } }
            else { t.entry = if (v - p).abs() < 8.0 * (g.ymax - g.ymin) / (g.pb - g.mt) { 0.0 } else { v }; }
        } else if d.k == "tp" { t.tp = v; } else { t.sl = v; }
        t.plan = None; t.arm = 0.0; self.prev_seq += 1;
    }
    /// 뗌(up = pointerup · 아니면 pointercancel)
    pub fn tag_up(&mut self, up: bool, now: f64) {
        let Some(d) = self.drag.take() else { return };
        if self.tool.as_ref().is_some_and(|t| t.placed) { if d.moved && up { self.amend(); } } else { self.preview(now); }
    }
    /// 진입 단추(마우스 누름 = 바로 · HOLD_FIRE_MS 0)
    pub fn go(&mut self, now: f64) { self.pt = "mouse".into(); if !self.go_view().0 { self.fire_line(now); } }
    /// 진입 단추 click(612) -- detail 0 = 키보드(Enter·Space) · 마우스 click 은 위 누름이 이미 보냈다 · 터치·키보드 = 두 번(30초 안 한 번 더)
    pub fn go_click(&mut self, detail: u32, now: f64) {
        if self.tool.is_none() || self.go_view().0 || (self.pt == "mouse" && detail > 0) { return; }
        if now < self.tool.as_ref().unwrap().arm { self.fire_line(now); return; }
        self.tool.as_mut().unwrap().arm = now + CONFIRM_WINDOW_MS;
        self.set_timeout(now, CONFIRM_WINDOW_MS + 50.0, Tm::Render);
    }
    /// 진입 단추 터치 누름(마우스만 바로 보낸다 -- 터치는 손만 적는다)
    pub fn go_touch(&mut self) { self.pt = "touch".into(); }
    /// ✕(상자 · 꼬리표 ✕ = tx -- 꼬리표 쪽은 막힘이 없다: 원본 span)
    pub fn x(&mut self, tx: bool) {
        if !tx && self.tool.as_ref().is_some_and(|t| t.busy) { return; } // lx.disabled
        if self.tool.as_ref().is_some_and(|t| t.placed) { let w = { let t = self.tool.as_mut().unwrap(); t.busy = true; t.wid1() }; self.wait_action("cancel", w, true); return; }
        self.tool = self.parked.pop();
    }
    pub fn rr(&mut self, r: f64, now: f64) {
        let Some(t) = self.tool.as_ref() else { return };
        if t.placed { return; }
        let p = Self::line_ref(t, self.price); let risk = (p - t.sl).abs();
        if p > 0.0 && risk > 0.0 { let t = self.tool.as_mut().unwrap(); t.tp = (p + if t.sl < p { 1.0 } else { -1.0 } * r * risk).max(0.01); t.plan = None; t.arm = 0.0; self.preview(now); }
    }
    /// 증거금 슬라이더(값 = 막대가 고른 칸 · 막혔으면 부르지 않는다)
    pub fn pct_input(&mut self, v: f64, now: f64) {
        let r = v.round(); self.pct = self.max_pct().min((if r == 0.0 || r.is_nan() { 10.0 } else { r }).max(1.0));
        self.out.push(json!({"Store": {"key": "linePct", "val": num_str(self.pct)}}));
        if let Some(t) = self.tool.as_mut() { t.plan = None; t.arm = 0.0; self.preview(now); }
    }
    pub fn lev_input(&mut self, v: f64, now: f64) {
        if self.lev_locked().is_some() { return; }
        self.lev_auto = false; let r = (if v == 0.0 || v.is_nan() { 5.0 } else { v }) / 5.0; self.lev = (r.round() * 5.0).max(5.0);
        if let Some(t) = self.tool.as_mut() { t.plan = None; t.arm = 0.0; self.preview(now); }
    }
    pub fn lev_auto_click(&mut self, now: f64) {
        if self.tool.as_ref().is_some_and(|t| !t.placed) && self.lev_locked().is_none() { self.lev_auto = !self.lev_auto; let t = self.tool.as_mut().unwrap(); t.plan = None; t.arm = 0.0; self.preview(now); }
    }
    pub fn fold_click(&mut self, fold: bool) { self.fold = fold; self.out.push(json!({"Store": {"key": "ltFold", "val": if fold { "1" } else { "0" }}})); }
    /// 626 lineTakerClick(a = "market" | "peg") -- detail = 누름 횟수(더블클릭 2)
    pub fn taker(&mut self, a: &str, detail: u32, now: f64) {
        let Some(t) = self.tool.as_ref() else { return };
        if !t.placed || t.busy || !(t.entry > 0.0) || t.asset != self.asset { return; }
        let t = self.tool.as_mut().unwrap();
        if a == "peg" {
            if detail > 1 || (t.tk_k == a && now - t.tk_at < 1500.0) { return; }
            t.tk_k = a.into(); t.tk_at = now;
        } else {
            if !(now < t.tk_arm) || t.tk_k != a { t.tk_arm = now + TAKER_ARM_MS; t.tk_at = now; t.tk_k = a.into(); t.err.clear(); self.set_timeout(now, TAKER_ARM_MS + 50.0, Tm::Render); return; }
            if detail > 1 || now - t.tk_at < 400.0 { return; }
        }
        t.tk_arm = 0.0; t.busy = true; t.err.clear();
        let (id, path) = (t.id, format!("/api/manual-entry/wait-action?action={a}&asset={}&wid={}&confirm=1", if t.asset.is_empty() { "eth" } else { &t.asset }, t.wid1()));
        self.req("POST", path, Cont::Taker { tid: id, a: a.into() });
    }
    /// 647 lineAmend
    fn amend(&mut self) {
        let Some(t) = self.tool.as_mut() else { return };
        if !t.placed || !(t.entry > 0.0) || t.asset != self.asset { return; }
        t.busy = true; t.err.clear();
        let path = format!("/api/manual-entry/limit-amend?confirm=1&asset={}&wid={}&tp={}&sl={}&limit={}", if t.asset.is_empty() { "eth" } else { &t.asset }, t.wid1(), line_px(t.tp), line_px(t.sl), line_px(t.entry));
        let id = t.id;
        self.req("POST", path, Cont::Amend(id));
    }
    fn lt_mut(&mut self, id: u64) -> Option<&mut Lt> { if self.tool.as_ref().is_some_and(|t| t.id == id) { return self.tool.as_mut(); } self.parked.iter_mut().find(|t| t.id == id) }
    /// 세워 둔 대기 칩(x = 그 ✕)
    pub fn parked_click(&mut self, wid: i64, x: bool) {
        let Some(i) = self.parked.iter().position(|o| o.wid1() == wid) else { return };
        if x { let w = self.parked[i].wid1(); self.wait_action("cancel", w, false); return; }
        if self.tool.as_ref().is_none_or(|t| t.placed) { let p = self.parked.remove(i); if let Some(t) = self.tool.take() { self.parked.push(t); } self.tool = Some(p); }
    }

    // ── 상태 줄 ──
    /// #ordStat ✕(누름이 문서까지 올라가 막대도 닫힌다)
    pub fn stat_x(&mut self) {
        self.pop = None;
        if !self.wait.done_at.is_empty() { self.wait_hid = self.wait.done_at.clone(); }
        for w in 0..3 { let h = self.note(w).ah; self.clear(h); self.note(w).hidden = true; }
    }
    /// 결과 칸 «대기 취소»(두 번 · 5초 무장)
    pub fn entry_cancel(&mut self, now: f64) {
        let Some(b) = self.res.btn.clone() else { return };
        self.pop = None; // 누름이 문서까지(entryPopClose)
        if b.1 { return; }
        if !self.cancel_armed {
            self.cancel_armed = true; self.res.btn = Some(("한 번 더 = 대기 취소(남은 수량 안 삼)".into(), false, true));
            let h = self.cancel_t; self.clear(h); self.cancel_t = self.set_timeout(now, 5000.0, Tm::EntryCancelDisarm); return;
        }
        let h = self.cancel_t; self.clear(h); self.cancel_armed = false;
        self.res.btn = Some(("취소 요청 중…".into(), true, false));
        let g = self.res.gn;
        self.req("POST", "/api/manual-entry/cancel?confirm=1".into(), Cont::EntryCancel(g));
    }
    /// 차트 peg 꼬리표 ✕(784 renderPegTag)
    pub fn peg_x(&mut self) {
        if !self.peg_shown() { return; }
        let Some(p) = self.peg.as_mut() else { return };
        if !p.action.is_empty() { return; }
        p.action = "cancel".into();
        self.req("POST", "/api/manual-entry/cancel?confirm=1".into(), Cont::PegCancel);
    }
    pub fn peg_shown(&self) -> bool { self.peg.as_ref().is_some_and(|o| o.asset == self.asset) && self.geo.is_some_and(|g| g.ok()) && self.price > 0.0 && !self.alt && self.coin_ok() }

    // ── 들어간 선(1150 armedEl) ──
    /// 꼬리표 누름: k = tp|sl · i = 조각 차례
    pub fn armed_down(&mut self, k: &'static str, i: Option<usize>, cy: f64, touch: bool, now: f64) {
        let Some((key, _, b, _)) = self.armed() else { return };
        if self.edit.as_ref().is_some_and(|e| e.busy || e.cfm) || self.tool_blocks_armed() { return; }
        let leg = i.and_then(|i| b[format!("{k}_legs")].as_array().and_then(|a| a.get(i)).cloned());
        let mut e = Edit { key, k, tp: if k == "tp" && leg.is_some() { nz(&leg.as_ref().unwrap()["level"]) } else { nz(&b["tp_level"]) }, sl: if k == "sl" && leg.is_some() { nz(&leg.as_ref().unwrap()["level"]) } else { nz(&b["sl_level"]) },
            tpi: if k == "tp" && leg.is_some() { i } else { None }, sli: if k == "sl" && leg.is_some() { i } else { None }, y0: cy, t0: now, touch, ..Default::default() };
        let v0 = self.val_at(cy);
        e.off = v0.map_or(0.0, |v| (if k == "tp" { e.tp } else { e.sl }) - v);
        self.edit = Some(e); self.adrag = true;
    }
    pub fn armed_move(&mut self, cy: f64, now: f64) {
        if !self.adrag { return; }
        let Some(v) = self.val_at(cy) else { return };
        let Some(e) = self.edit.as_mut() else { return };
        let far = (cy - e.y0).abs() > 3.0;
        if far && !e.moved && e.touch && now - e.t0 < ARMED_TOUCH_HOLD_MS { // 휴대폰에서 차트를 쓸다 꼬리표에 걸린 손가락 -- 아무것도 안 바꾼다
            let key = e.key.clone();
            self.adrag = false;
            self.edit = Some(Edit { key, hint: "선을 옮기려면 잠깐 누른 뒤 끄세요".into(), ok_at: now, ..Default::default() });
            self.set_timeout(now, 3000.0, Tm::Render);
            return;
        }
        let x = (v + e.off).max(0.01);
        if e.k == "tp" { e.tp = x; } else { e.sl = x; }
        e.moved = e.moved || far;
    }
    pub fn armed_up(&mut self, up: bool) {
        if !self.adrag { return; }
        self.adrag = false;
        if up && self.edit.as_ref().is_some_and(|e| e.moved) { if self.cross_needed() { self.edit.as_mut().unwrap().cfm = true; } else { self.armed_submit(); } }
        else { self.edit = None; }
    }
    pub fn tool_blocks_armed(&self) -> bool { self.tool.as_ref().is_some_and(|t| !(t.add && t.placed)) }
    fn watch_side(&self, side: &str, level: f64) -> bool { let p = self.price; p > 0.0 && if side == "SHORT" { level < p } else { level > p } }
    /// 1139 armedCrossNeeded
    fn cross_needed(&self) -> bool {
        let (Some(e), Some((_, _, b, side))) = (self.edit.as_ref(), self.armed()) else { return false };
        if e.k != "sl" || !self.watch_side(&side, e.sl) { return false; }
        let leg = e.sli.and_then(|i| b["sl_legs"].as_array().and_then(|a| a.get(i)).cloned());
        let up = leg.map_or(b["sl_up"].clone(), |l| l["up"].clone());
        (if up.is_null() { side == "SHORT" } else { truthy(&up) }) != (side == "LONG")
    }
    /// 1094 armedSubmit
    fn armed_submit(&mut self) {
        let p = self.price;
        let Some(e) = self.edit.as_mut() else { return };
        if e.busy || !(e.tp > 0.0 || e.sl > 0.0) { return; }
        e.busy = true; e.err.clear();
        let (sym, side) = e.key.split_once(':').map(|(a, b)| (a.to_string(), b.to_string())).unwrap_or_default();
        let lp = |v: f64| if v > 0.0 { line_px(v) } else { "1".into() };
        let slup = if let Some(f) = e.slup_fix { format!("&slup={f}") } else if e.k == "sl" && e.sl > 0.0 && p > 0.0 { format!("&slup={}", (e.sl > p) as u8) } else { String::new() };
        let path = format!("/api/manual-bracket/modify?side={}&symbol={}&tp={}&sl={}{slup}{}{}&confirm=1", enc(&side), enc(&sym), lp(e.tp), lp(e.sl), e.tpi.map_or(String::new(), |i| format!("&tpi={i}")), e.sli.map_or(String::new(), |i| format!("&sli={i}")));
        let k = e.key.clone();
        self.req("POST", path, Cont::Modify(k));
    }
    /// 넘어간 손절 확인 상자(들어간 선 · 초안 -- 떠 있는 쪽) go = «감시 손절로 걸기»
    pub fn cf(&mut self, go: bool) {
        if self.edit.as_ref().is_some_and(|e| e.cfm) {
            if go { let s = self.armed().map(|a| a.3).unwrap_or_default(); let e = self.edit.as_mut().unwrap(); e.cfm = false; e.slup_fix = Some(if s == "SHORT" { 0 } else { 1 }); self.armed_submit(); } else { self.edit = None; }
            return;
        }
        if let Some(d) = self.draft.as_mut().filter(|d| d.cfm) {
            if go { d.cfm = false; d.slup_fix = Some(if d.side == "SHORT" { 0 } else { 1 }); self.draft_submit(); } else { d.cfm = false; d.level = d.lv0.unwrap_or(d.level); }
        }
    }
    /// Esc(문서 처리기 둘 -- 건 차례대로)
    pub fn esc(&mut self) {
        if self.edit.as_ref().is_some_and(|e| e.cfm) { self.edit = None; } else if let Some(d) = self.draft.as_mut().filter(|d| d.cfm) { d.cfm = false; d.level = d.lv0.unwrap_or(d.level); }
        self.pop = None;
        if self.draft.as_ref().is_some_and(|d| !d.busy) { self.draft = None; }
        self.drop_tool(); // 아직 안 세운 선 주문 판도 닫는다(전엔 Esc 뒤에도 남아 MANAGE 막대와 함께 떴다)
    }
    /// 안 세운(placed 아님 · 보내는 중 아님) 선 주문 판 닫기 = ✕ 와 같은 길
    fn drop_tool(&mut self) { if self.tool.as_ref().is_some_and(|t| !t.placed && !t.busy) { self.tool = self.parked.pop(); } }

    // ── 선 초안(977 lineDraftStart · 1022 renderLineDraft 처리기) ──
    fn draft_start(&mut self, key: &str, leg: &'static str) {
        let cur = self.price;
        if self.pos().is_none() || !(cur > 0.0) { return; }
        let side = key.split(':').nth(1).unwrap_or("").to_string();
        let b = self.ba(key).cloned();
        let old = b.as_ref().map_or(0.0, |b| nz(&b[format!("{leg}_level")]));
        let sgn = if side == "SHORT" { -1.0 } else { 1.0 };
        let up = (leg == "tp") == (sgn > 0.0);
        let mut dflt = cur * (1.0 + sgn * if leg == "tp" { 0.02 } else { -0.02 });
        let g = self.geo;
        let gin = g.is_some_and(|g| g.ymax > cur && cur > g.ymin);
        if gin { let g = g.unwrap(); dflt = if up { dflt.min(cur + (g.ymax - cur) * 0.7) } else { dflt.max(cur - (cur - g.ymin) * 0.7) }; }
        let ok_old = old > 0.0 && (leg == "sl" || (old - cur) * sgn > 0.0);
        let mut level = if ok_old { old } else { dflt };
        if let Some(b) = b.as_ref().filter(|b| !truthy(&b[format!("{leg}_off")]) && nz(&b[format!("{leg}_level")]) > 0.0) {
            let lv: Vec<f64> = b[format!("{leg}_legs")].as_array().filter(|a| !a.is_empty()).map_or(vec![nz(&b[format!("{leg}_level")])], |a| a.iter().map(|g| nz(&g["level"])).collect());
            let far = if up { lv.iter().cloned().fold(f64::NEG_INFINITY, f64::max) } else { lv.iter().cloned().fold(f64::INFINITY, f64::min) };
            level = far + (far - cur) * 0.5;
            if gin { let g = g.unwrap(); level = if up { level.min(g.ymax - (g.ymax - g.ymin) * 0.04) } else { level.max(g.ymin + (g.ymax - g.ymin) * 0.04) }; }
        }
        let id = self.nid();
        self.draft = Some(Draft { id, key: key.into(), leg, side, level, ..Default::default() });
    }
    pub fn draft_x(&mut self) { self.draft = None; }
    pub fn draft_down(&mut self, cy: f64) { if let Some(d) = self.draft.as_mut() { if d.busy || d.cfm { return; } d.drag = true; d.y0 = cy; d.lv0 = Some(d.level); d.moved = false; } }
    pub fn draft_move(&mut self, cy: f64) {
        let Some(g) = self.geo else { return };
        if let Some(d) = self.draft.as_mut().filter(|d| d.drag) { d.level = g.val_at(cy).max(0.01); d.moved = d.moved || (cy - d.y0).abs() > 3.0; }
    }
    pub fn draft_up(&mut self, up: bool) {
        let p = self.price;
        let Some(d) = self.draft.as_mut().filter(|d| d.drag) else { return };
        d.drag = false;
        let watch = p > 0.0 && if d.side == "SHORT" { d.level < p } else { d.level > p };
        if up && d.moved && d.leg == "sl" && watch { d.cfm = true; } else if up && d.moved { self.draft_submit(); }
    }
    fn draft_submit(&mut self) {
        let p = self.price;
        let Some(d) = self.draft.as_mut() else { return };
        if d.busy { return; }
        d.busy = true; d.err.clear();
        let (symbol, side) = d.key.split_once(':').map(|(a, b)| (a.to_string(), b.to_string())).unwrap_or_default();
        let slup = if let Some(f) = d.slup_fix { format!("&slup={f}") } else if d.leg == "sl" && p > 0.0 { format!("&slup={}", (d.level > p) as u8) } else { String::new() };
        let path = format!("/api/manual-bracket/add?side={}&symbol={}&leg={}&level={}{slup}&confirm=1", enc(&side), enc(&symbol), d.leg, line_px(d.level));
        let c = Cont::DraftAdd { id: d.id, key: d.key.clone(), leg: d.leg };
        self.req("POST", path, c);
    }

    // ── MANAGE 막대(1493 entryPopOpen · 1405 epLinesHtml 단추) ──
    pub fn pm_on(&self) -> bool { self.pos().is_some_and(|p| nz(&p["qty"]) != 0.0) && self.coin_ok() && !self.alt }
    pub fn pm_click(&mut self) {
        if self.pop.is_some() { self.pop = None; return; }
        let Some(p) = self.pos().cloned() else { return };
        if nz(&p["qty"]) == 0.0 || !self.coin_ok() { return; }
        self.drop_tool(); // 주문 판은 하나만
        self.pop = Some(Self::pos_key(&p));
    }
    /// 청산 25·50·100(마우스 누름 = 바로 · 60ms 뒤 막대 닫음)
    pub fn close_pct(&mut self, pct: f64, now: f64) {
        self.pop_touch = false;
        if self.pop.is_none() || self.busy { return; }
        let side = self.pos().map(Self::side_of).unwrap_or_default();
        self.fire_now(&side, "exit", pct, false, String::new(), String::new(), String::new(), false, "ep-mouse".into(), now);
        self.set_timeout(now, 60.0, Tm::PopClose);
    }
    /// 막대 위 누름(1525 pointerdown) -- 터치면 청산 단추는 click 이 보낸다 · pct = 누른 청산 단추(마우스면 바로)
    /// 폰 청산 단추 두 번 확인(선 지우기와 같은 5초 무장 · 12-08 사용자 «두 번 누르면 나가게»): 첫 누름 = 무장(false) · 무장된 채 같은 단추 = 풀고 true
    pub fn close_arm(&mut self, pct: f64, now: f64) -> bool {
        let id = format!("close:{pct}");
        let h = self.ep_arm_t; self.clear(h);
        if self.ep_arm != id { self.ep_arm = id; self.ep_arm_t = self.set_timeout(now, 5000.0, Tm::EpDisarm); return false; }
        self.ep_arm.clear();
        true
    }
    pub fn pop_down(&mut self, touch: bool, pct: Option<f64>, now: f64) { match pct { Some(p) if !touch => self.close_pct(p, now), _ => self.pop_touch = touch } }
    /// 청산 단추 click(1533) -- 터치 뒤 click 또는 키보드(detail 0) = 바로 막대 닫고 청산(마우스 click 은 위 누름이 이미 보냈다)
    pub fn close_click(&mut self, pct: f64, detail: u32, now: f64) {
        if self.pop.is_none() || !(self.pop_touch || detail == 0) || self.busy { return; }
        let src = if self.pop_touch { "ep-touch" } else { "ep-key" };
        self.pop_touch = false; self.pop = None;
        let side = self.pos().map(Self::side_of).unwrap_or_default();
        self.fire_now(&side, "exit", pct, false, String::new(), String::new(), String::new(), false, src.into(), now);
    }
    /// 차트 오른쪽 가격 배지 칸 진입선 ±11px 누름(1546 hitSvg -- 5분 차트만 · 누르고 4px 넘게 움직였으면 아님) → 막대 열고 닫기 · 반환 = 맞음
    pub fn badge(&mut self, cx: f64, cy: f64, moved: f64) -> bool {
        let (Some(g), Some(pos)) = (self.geo, self.pos().cloned()) else { return false };
        if self.tick || self.alt || nz(&pos["qty"]) == 0.0 || g.ymax <= g.ymin || moved > 4.0 { return false; }
        let en = self.entry_usdt(&pos, self.price);
        let (x, y) = (cx - g.e, cy - g.f);
        if !(en > 0.0 && x >= g.ml + g.cw && (y - (g.mt + (g.ymax - en) * (g.pb - g.mt) / (g.ymax - g.ymin))).abs() <= 11.0) { return false; }
        if self.pop.is_some() { self.pop = None; } else if self.coin_ok() { self.pop = Some(Self::pos_key(&pos)); }
        true
    }
    /// 선 칩 단추 막힘(청산 진행 중 · 보내는 중 · 조각 청산 중)
    pub fn ep_dis(&self, key: &str, leg: Option<(&str, usize)>) -> bool {
        let b = self.ba(key);
        b.is_some_and(|b| truthy(&b["fired"])) || self.ep_busy || leg.is_some_and(|(k, i)| b.is_some_and(|b| truthy(&b[format!("{k}_legs")][i]["fired"])))
    }
    /// 1465 epLinePress(k = sl|tp · act = off|on|add)
    pub fn ep_line(&mut self, k: &str, act: &str, key: &str, now: f64) {
        if self.ep_dis(key, None) { return; }
        let id = format!("{k}:{act}:{key}");
        if act == "add" { self.pop = None; self.draft_start(key, if k == "sl" { "sl" } else { "tp" }); return; }
        if self.ep_arm != id { let h = self.ep_arm_t; self.clear(h); self.ep_arm = id; self.ep_arm_t = self.set_timeout(now, 5000.0, Tm::EpDisarm); return; }
        let h = self.ep_arm_t; self.clear(h); self.ep_arm.clear(); self.ep_busy = true;
        let (symbol, side) = key.split_once(':').map(|(a, b)| (a.to_string(), b.to_string())).unwrap_or_default();
        let q = format!("side={}&symbol={}&confirm=1", enc(&side), enc(&symbol));
        let path = if k == "sl" { format!("/api/manual-bracket/{}?{q}", if act == "on" { "rearm" } else { "disarm" }) } else { format!("/api/manual-bracket/tp?act={act}&{q}") };
        self.req("POST", path, Cont::LinePress { k: k.into(), act: act.into(), key: key.into() });
    }
    /// 1433 epLegPress(act = minus|plus|rm)
    pub fn ep_leg(&mut self, act: &str, kind: &'static str, i: usize, key: &str, now: f64) {
        if self.ep_dis(key, Some((kind, i))) { return; }
        let Some(legs) = self.ba(key).and_then(|b| b[format!("{kind}_legs")].as_array().cloned()) else { return };
        if legs.get(i).is_none() { return; }
        let q;
        if act == "rm" {
            let id = format!("leg:rm:{kind}:{i}:{key}");
            if self.ep_arm != id { let h = self.ep_arm_t; self.clear(h); self.ep_arm = id; self.ep_arm_t = self.set_timeout(now, 5000.0, Tm::EpDisarm); return; }
            let h = self.ep_arm_t; self.clear(h); self.ep_arm.clear(); q = format!("act=remove&i={i}");
        } else {
            let mut w: Vec<f64> = legs.iter().map(|g| { let x = nz(&g["w"]); (if x == 0.0 { 1.0 } else { x }).round().clamp(1.0, 9.0) }).collect();
            let nw = (w[i] + if act == "plus" { 1.0 } else { -1.0 }).clamp(1.0, 9.0);
            // 12-03 펜 메모 «50%/50% 에서 + 는 되는데 − 가 안 된다»: 무게가 바닥 1 이면 − = 나머지 조각을 1씩(그 조각 몫이 준다 · 50/50 → 33/67) -- JS epLegPress 와 같은 식
            if nw == w[i] && act != "plus" && w.iter().enumerate().any(|(j, x)| j != i && *x < 9.0) { for (j, x) in w.iter_mut().enumerate() { if j != i { *x = (*x + 1.0).min(9.0); } } }
            else if nw == w[i] { return; } else { w[i] = nw; }
            q = format!("act=weights&w={}", w.iter().map(|x| num_str(*x)).collect::<Vec<_>>().join(","));
        }
        self.ep_busy = true;
        let (symbol, side) = key.split_once(':').map(|(a, b)| (a.to_string(), b.to_string())).unwrap_or_default();
        let path = format!("/api/manual-bracket/tp-legs?{q}&kind={kind}&side={}&symbol={}&confirm=1", enc(&side), enc(&symbol));
        self.req("POST", path, Cont::Legs { kind, rm: act == "rm", key: key.into() });
    }
    /// 들어간 선 칩 오른쪽 «+ ✕»(armedActs -- 같은 함수) · i = 조각
    pub fn act(&mut self, add: bool, k: &'static str, i: Option<usize>, now: f64) {
        let Some((key, ..)) = self.armed() else { return };
        if self.acts_dis(&key, k, i) { return; }
        match (add, i) { (true, _) => self.ep_line(k, "add", &key, now), (false, None) => self.ep_line(k, "off", &key, now), (false, Some(i)) => self.ep_leg("rm", k, i, &key, now) }
    }
    pub fn acts_dis(&self, key: &str, k: &str, i: Option<usize>) -> bool {
        let b = self.ba(key);
        b.is_some_and(|b| truthy(&b["fired"])) || self.ep_busy || self.edit.as_ref().is_some_and(|e| e.busy) || i.is_some_and(|i| b.is_some_and(|b| truthy(&b[format!("{k}_legs")][i]["fired"])))
    }
    /// 코인 바꿈(1861 setActiveSnapshotAsset → manualWaitPoll)
    pub fn switch(&mut self, asset: &str, now: f64) {
        if asset == self.asset { return; }
        self.px_by.insert(std::mem::replace(&mut self.asset, asset.into()), self.price); // 원본 latestLivePriceByAsset -- 코인마다 마지막 가격
        self.price = self.px_by.get(asset).copied().unwrap_or(0.0);
        self.wait_poll(); self.sync(now);
    }
    pub fn on_acct(&mut self, body: Option<&str>) { let j: Value = body.and_then(|b| serde_json::from_str(b).ok()).unwrap_or(Value::Null); self.acct = if truthy(&j["ok"]) { j } else { Value::Null }; }

    // ── 답 ──
    /// kind = "Ord<번호>" · r = (상태, 글) · None = 끊김
    pub fn on_resp(&mut self, kind: &str, r: Option<(u16, String)>, now: f64) {
        let Some(id) = kind.strip_prefix("Ord").and_then(|s| s.parse::<u64>().ok()) else { return };
        let Some(i) = self.conts.iter().position(|c| c.0 == id) else { return };
        let c = self.conts.remove(i).1;
        let parsed: Option<(u16, Option<Value>)> = r.map(|(s, b)| (s, serde_json::from_str(&b).ok()));
        let js = || parsed.as_ref().and_then(|x| x.1.clone()); // await res.json() -- 끊김·JSON 아님 = 예외
        match c {
            Cont::Preview { tid, seq } => { let d = js(); self.preview_done(tid, seq, d); }
            Cont::Submit(pd) => self.submit_done(pd, parsed, now),
            Cont::PollStatus => { let d = js(); self.poll_status_done(d, now); }
            Cont::WaitPoll(a) => { let d = js(); self.wait_poll_done(a, d, now); }
            Cont::WaitAction { action, busy_reset } => {
                if let Some(r) = js() { if !truthy(&r["ok"]) { let w = match action.as_str() { "cancel" => "취소", "peg" => "peg", _ => "시장가" }; self.say(format!("대기 주문 {w} 요청 실패: {}", or_s(&[&r["detail"], &r["error"]]).unwrap_or("undefined".into())), "bad", now); } }
                self.wait_poll();
                if busy_reset { self.set_timeout(now, 8000.0, Tm::BusyReset); }
            }
            Cont::Taker { tid, a } => {
                let msg = match js() { None => "서버에 닿지 못했습니다".into(), Some(r) if !truthy(&r["ok"]) => or_s(&[&r["detail"], &r["error"]]).unwrap_or(if a == "peg" { "peg 요청 실패".into() } else { "시장가 요청 실패".into() }), _ => String::new() };
                if let Some(t) = self.tool.as_mut().filter(|t| t.id == tid) { t.busy = false; t.err = msg; }
                self.wait_poll();
            }
            Cont::Amend(tid) => {
                let e = match js() { None => Some("서버에 닿지 못했습니다".to_string()), Some(r) if !truthy(&r["ok"]) => Some(or_s(&[&r["detail"], &r["error"]]).unwrap_or("수정 실패".into())), _ => None };
                if let Some(t) = self.lt_mut(tid) { if let Some(e) = e { t.err = e; } t.busy = false; }
                self.wait_poll();
            }
            Cont::EntryCancel(g) => {
                let l = match js() { None => None, Some(r) => Some(if truthy(&r["ok"]) { "취소 요청됨 — 3초 안에 처리".to_string() } else { format!("취소 못 함: {}", or_s(&[&r["detail"], &r["error"]]).unwrap_or("undefined".into())) }) };
                if self.res.gn == g { self.res.btn = Some(match l { Some(l) => (l, true, false), None => ("대기 취소".into(), false, false) }); }
            }
            Cont::PegCancel => self.poll_status(),
            Cont::DraftAdd { id: did, key, leg } => {
                let name = if leg == "sl" { "손절" } else { "익절" };
                let mine = self.draft.as_ref().is_some_and(|d| d.id == did); // 원본은 보낸 초안 d 를 고친다(새 초안이면 바뀌지 않는다)
                match parsed {
                    None => if mine { let d = self.draft.as_mut().unwrap(); d.busy = false; d.err = "네트워크 오류 — 걸렸는지 모릅니다(계좌 확인)".into(); },
                    Some((s, j)) => {
                        let j = j.unwrap_or(json!({}));
                        if (200..300).contains(&s) && truthy(&j["ok"]) {
                            if self.acct.is_object() {
                                if !self.acct["bracket_armed"].is_object() { self.acct["bracket_armed"] = json!({}); }
                                let ba = &mut self.acct["bracket_armed"];
                                if !truthy(&ba[&key]) { ba[&key] = json!({"lines": true}); ba[&key][format!("{}_off", if leg == "sl" { "tp" } else { "sl" })] = json!({"never": true}); }
                                let b = &mut ba[&key];
                                if truthy(&j["tp_legs"]) { b["tp_legs"] = j["tp_legs"].clone(); b["tp_resting"] = j["tp_resting"].clone(); }
                                else if truthy(&j["sl_legs"]) { for f in ["sl_legs", "sl_level", "sl_price", "sl_up"] { b[f] = j[f].clone(); } }
                                else {
                                    b[format!("{leg}_level")] = j["level"].clone(); if let Some(o) = b.as_object_mut() { o.remove(&format!("{leg}_off")); }
                                    if nz(&j["basis"]) > 0.0 && !truthy(&b["basis"]) { b["basis"] = j["basis"].clone(); }
                                    if leg == "sl" { b["sl_up"] = j["sl_up"].clone(); } else { b["tp_resting"] = j["tp_resting"].clone(); }
                                }
                            }
                            self.draft = None;
                            let lv = if j["level"].is_null() { f64::NAN } else { nz(&j["level"]) };
                            let warn = truthy(&j["warn"]);
                            self.say(format!("{name}선 걸림 {}{}", line_fmt(lv), if warn { format!(" — {}", js_str(&j["warn"])) } else { String::new() }), if warn { "bad" } else { "" }, now);
                        } else if mine { let d = self.draft.as_mut().unwrap(); d.busy = false; d.err = or_s(&[&j["detail"], &j["error"]]).unwrap_or(format!("HTTP {s}")); }
                    }
                }
                self.refresh_acct();
            }
            Cont::Modify(key) => {
                let e = Edit { key, ..Default::default() };
                self.edit = Some(match parsed {
                    None => Edit { key: e.key, err: "네트워크 오류 — 바뀌었는지 모릅니다(계좌 카드·거래소 확인)".into(), ..Default::default() },
                    Some((s, d)) => {
                        let d = d.unwrap_or(json!({}));
                        if (200..300).contains(&s) && truthy(&d["ok"]) {
                            if truthy(&self.acct["bracket_armed"][&e.key]) { let b = &mut self.acct["bracket_armed"][&e.key]; for f in ["tp_level", "sl_level", "sl_price", "sl_up", "tp_resting"] { b[f] = d[f].clone(); } for f in ["tp_legs", "sl_legs"] { b[f] = if truthy(&d[f]) { d[f].clone() } else { Value::Null }; } }
                            Edit { key: e.key, ok_at: now, tp_ok: truthy(&d["tp"]).then(|| truthy(&d["tp"]["placed"])), warn: if truthy(&d["warn"]) { js_str(&d["warn"]) } else { String::new() }, ..Default::default() }
                        } else { Edit { key: e.key, err: or_s(&[&d["detail"], &d["error"]]).unwrap_or(format!("HTTP {s}")), ..Default::default() } }
                    }
                });
            }
            Cont::Legs { kind, rm, key } => {
                let name = if kind == "tp" { "익절" } else { "손절" };
                match js() {
                    None => self.say(format!("{name} 나눔 — 바뀌었는지 모릅니다(계좌 확인): {}", if parsed.is_none() { "Failed to fetch" } else { "응답이 JSON 이 아닙니다" }), "bad", now),
                    Some(r) => {
                        let ok = truthy(&r["ok"]);
                        if ok && truthy(&self.acct["bracket_armed"][&key]) { let b = &mut self.acct["bracket_armed"][&key]; let fs: &[&str] = if kind == "tp" { &["tp_level", "tp_resting"] } else { &["sl_level", "sl_price", "sl_up"] }; b[format!("{kind}_legs")] = if truthy(&r[format!("{kind}_legs")]) { r[format!("{kind}_legs")].clone() } else { Value::Null }; for f in fs { b[*f] = r[*f].clone(); } }
                        if !ok || rm { self.say(if ok { format!("{name}선 지움 — 남은 {name}선이 포지션을 나눕니다") } else { format!("{name} 나눔 못 바꿈: {}", or_s(&[&r["detail"], &r["error"]]).unwrap_or("undefined".into())) }, if ok { "" } else { "bad" }, now); }
                    }
                }
                self.ep_busy = false; self.refresh_acct();
            }
            Cont::LinePress { k, act, key } => {
                let what = format!("{} {}", if k == "sl" { "손절선" } else { "익절선" }, if act == "on" { if k == "sl" { "다시 켜기" } else { "다시 걸기" } } else { "지우기" });
                match js() {
                    None => self.say(format!("{what} — 바뀌었는지 모릅니다(계좌 확인): {}", if parsed.is_none() { "Failed to fetch" } else { "응답이 JSON 이 아닙니다" }), "bad", now),
                    Some(r) => {
                        let ok = truthy(&r["ok"]);
                        if ok {
                            if truthy(&self.acct["bracket_armed"][&key]) {
                                let b = &mut self.acct["bracket_armed"][&key]; let f = if k == "sl" { "sl_off" } else { "tp_off" };
                                if act == "off" { b[f] = if truthy(&r[f]) { r[f].clone() } else if truthy(&r["sl_off"]) { r["sl_off"].clone() } else { json!({"at": now / 1000.0}) }; } else if let Some(o) = b.as_object_mut() { o.remove(f); }
                                if k == "tp" && r.get("tp_resting").is_some() { b["tp_resting"] = r["tp_resting"].clone(); }
                                if k == "tp" && act == "off" { b["tp_legs"] = Value::Null; }
                            }
                            self.pop = None;
                        }
                        self.say(if ok { format!("{what} 완료{}", if k == "tp" && act == "on" && r["tp_resting"] == json!(false) { " — 지정가를 못 걸어 서버가 닿으면 닫습니다" } else { "" }) } else { format!("{what} 못 함: {}", or_s(&[&r["detail"], &r["error"]]).unwrap_or("undefined".into())) }, if ok { "" } else { "bad" }, now);
                    }
                }
                self.ep_busy = false; self.refresh_acct();
            }
            Cont::Acct => { let b = parsed.and_then(|x| x.1).map(|v| v.to_string()); self.on_acct(b.as_deref()); }
        }
        self.sync(now);
    }

    // ── 보이는 것(그리기·시험) ──
    pub fn tool_shown(&self) -> bool { self.tool.is_some() && self.show_ok() && self.price > 0.0 }
    /// 답 기다리는 요청 수(시험 ord_e2e: 걸음마다 답이 다 반영될 때까지 기다린다)
    pub fn inflight(&self) -> usize { self.conts.len() }
    pub fn armed_shown(&self) -> bool { self.armed().is_some() && self.show_ok() }
    pub fn draft_shown(&self) -> bool { self.draft.is_some() && self.show_ok() }
    /// 들어간 선 칩 «+ ✕» 를 숨기나(끄는 중·확인·보내는 중·선 도구·초안)
    pub fn acts_hidden(&self) -> bool { self.adrag || self.edit.as_ref().is_some_and(|e| e.cfm || e.busy) || self.tool_blocks_armed() || self.draft.is_some() }
    /// 조각(2개 이상일 때만 · 지운 선 아님)
    pub fn legs(b: &Value, k: &str) -> Option<Vec<Value>> { if Self::line_off(b, k) { return None; } b[format!("{k}_legs")].as_array().filter(|a| a.len() > 1).cloned() }
    pub fn line_off(b: &Value, k: &str) -> bool { truthy(&b[format!("{k}_off")]) || !(nz(&b[format!("{k}_level")]) > 0.0) }
    /// 선 꼬리표 금액 앞 화살표(화면 밖 선)
    pub fn off_arrow(&self, v: f64) -> &'static str { self.geo.map_or("", |g| if g.y_of(v) < g.f + g.mt { "↑ " } else if g.y_of(v) > g.f + g.pb { "↓ " } else { "" }) }
    /// 진입 꼬리표 글(방향 · 추가 · 감시 · 대기 가격 · PEG · TAKER · 상자 · ✕)
    pub fn en_text(&self) -> String {
        let Some(t) = self.tool.as_ref() else { return String::new() };
        let p = self.price; let side = Self::line_side(t, p); let lim = t.entry > 0.0; let stp = lim && Self::line_stop(t, p); let r = Self::line_ref(t, p);
        let mut s = format!("{}{}{}{}", if side == "SHORT" { "SHORT" } else { "LONG" }, if t.add { " 추가" } else { "" }, if stp { " 감시" } else { "" }, if lim && t.placed { format!(" {}", line_fmt(r)) } else { String::new() });
        if lim && t.placed && !t.trig { s += "PEGTAKER"; } // 바쁨 «…» 는 그림만(원본 .lt-tkr.busy::after · 글은 그대로 -- 폭 고정)
        if lim && t.placed && self.fold { s += "상자"; }
        if lim && t.placed { s += "✕"; }
        s
    }
    /// TAKER 무장(빨강 · 5초)
    pub fn taker_armed(&self, now: f64) -> bool { self.tool.as_ref().is_some_and(|t| now < t.tk_arm && t.tk_k != "peg") }

    // ── 보이는 글(renderLineTool 의 글 몫 -- 그리기·시험) ──
    /// 진입 단추: (막힘, 글)
    pub fn go_view(&self) -> (bool, String) { self.go_view_at(f64::NEG_INFINITY) }
    /// now = 지금(두 번 확인 무장 «확인: …» 글 · 무장 모르면 NEG_INFINITY)
    pub fn go_view_at(&self, now: f64) -> (bool, String) {
        let Some(t) = self.tool.as_ref() else { return (true, String::new()) };
        let p = self.price; let side = Self::line_side(t, p); let lim = t.entry > 0.0; let stp = lim && Self::line_stop(t, p);
        let kind_ko = if stp { if t.trig { "닿음 · 따라가는 중" } else { "감시" } } else if t.trig { "따라가는 중" } else { "지정가" };
        let qty = t.plan.as_ref().map_or(0.0, |p| nz(&p["quantity"]));
        let dis = side.is_empty() || !t.err.is_empty() || qty == 0.0 || t.placed;
        let ko = if side == "LONG" { "롱" } else { "숏" };
        let txt = if t.placed { format!("✓ {ko} {kind_ko}{}", if t.trig { "" } else if stp { " 중" } else { " 대기 중" }) }
            else if now < t.arm { format!("확인: {} {} {} {}", if side == "LONG" { "롱" } else { "숏" }, num_str(qty), self.unit(), if lim { format!("{kind_ko} {}", line_fmt(Self::line_ref(t, p))) } else { "주문".into() }) }
            else { format!("{} {}{} 누르면 바로", if side.is_empty() { "진입" } else { side }, if t.add { "추가 " } else { "" }, if stp { "감시 진입" } else if lim { "지정가 대기" } else { "진입 · peg" }) };
        (dis, txt)
    }
    /// 손익비 줄(글, 빨강)
    pub fn rr_view(&self) -> (String, bool) {
        let Some(t) = self.tool.as_ref() else { return (String::new(), false) };
        let p = self.price; let side = Self::line_side(t, p); let r = Self::line_ref(t, p);
        let rr = if side.is_empty() { 0.0 } else { ((t.tp - r) / (t.sl - r)).abs() };
        let bad = !t.err.is_empty() || !t.fail.is_empty();
        (if !t.err.is_empty() { t.err.clone() } else if !t.fail.is_empty() { t.fail.clone() } else if t.add { "기존 익절·손절선 그대로 · 크기만 늘림".into() } else if !side.is_empty() { format!("손익비 {} : 1", to_fixed(rr, 2)) } else { String::new() }, bad)
    }
    /// 크기 줄(방향 · 수량)
    pub fn side_view(&self) -> (String, String) {
        let Some(t) = self.tool.as_ref() else { return Default::default() };
        let side = Self::line_side(t, self.price);
        let lev = t.plan.as_ref().map_or(0.0, |p| nz(&p["target_leverage"])); let lev = if lev != 0.0 { lev } else { self.lev_eff() };
        let qty = t.plan.as_ref().map_or(0.0, |p| nz(&p["quantity"]));
        (if side.is_empty() { "방향 없음".into() } else { format!("{}{}{}", if side == "SHORT" { "숏" } else { "롱" }, if t.add { " 추가" } else { "" }, if lev != 0.0 { format!(" · {}×", num_str(lev)) } else { String::new() }) },
         if !side.is_empty() && t.err.is_empty() { if qty != 0.0 { format!("{} {}", num_str(qty), self.unit()) } else { "크기 계산 중…".into() } } else { String::new() })
    }
    /// 꼬리표 금액(tp·sl) -- 수량을 모르면 어림(≈) · 그것도 없으면 %
    pub fn tag_amt(&self, v: f64) -> String {
        let Some(t) = self.tool.as_ref() else { return String::new() };
        let p = self.price; let side = Self::line_side(t, p); let sgn = if side == "SHORT" { -1.0 } else { 1.0 }; let r = Self::line_ref(t, p);
        let qty = t.plan.as_ref().map_or(0.0, |p| nz(&p["quantity"]));
        let eq0 = t.plan.as_ref().map_or(0.0, |p| nz(&p["projection"]["equity_usdt"])); let eq0 = if eq0 != 0.0 { eq0 } else { nz(&self.balance()["margin"]) };
        let lev0 = t.plan.as_ref().map_or(0.0, |p| nz(&p["target_leverage"])); let lev0 = if lev0 != 0.0 { lev0 } else { self.lev_eff() };
        let qs = if qty != 0.0 { qty } else if eq0 > 0.0 && lev0 > 0.0 && r > 0.0 { eq0 * self.pct / 100.0 * lev0 / r } else { 0.0 };
        let d = v / r - 1.0;
        if qs != 0.0 { format!("{}{}${}", if qty != 0.0 { "" } else { "≈" }, if d * sgn >= 0.0 { "+" } else { "−" }, to_fixed((d * r * qs).abs(), 1)) } else { format!("{}{}%", if d >= 0.0 { "+" } else { "−" }, to_fixed((100.0 * d).abs(), 2)) }
    }
    /// 증거금 숫자(값, 금액)
    pub fn mg_view(&self) -> (String, String) {
        let eq = self.tool.as_ref().and_then(|t| t.plan.as_ref()).map_or(0.0, |p| nz(&p["projection"]["equity_usdt"])); let eq = if eq != 0.0 { eq } else { nz(&self.balance()["margin"]) };
        (format!("{}%", num_str(self.pct)), if eq > 0.0 { format!("${}", loc((eq * self.pct / 100.0).round(), 0)) } else { String::new() })
    }
    /// 959 reach15 -- 15분 안 닿을 확률 %(위험 레이더 σ15 의 몇 배 거리 → touch_k·touch 표 직선 보간)
    pub fn reach15(&self, v: f64) -> Option<i64> {
        let r = &self.radar;
        let o = &r["coins"][&self.asset];
        if !(truthy(&r["ok"]) && !truthy(&r["stale"]) && truthy(o) && truthy(&o["valid"]) && !truthy(&o["error"])) { return None; }
        let (k_, t_) = (r["touch_k"].as_array()?, o["touch"].as_array()?);
        let (kk, tt): (Vec<f64>, Vec<f64>) = (k_.iter().map(nz).collect(), t_.iter().map(nz).collect());
        let (p, s) = (self.price, nz(&o["sigma15_pct"]));
        if kk.is_empty() || tt.is_empty() || !(p > 0.0) || !(s > 0.0) || !(v > 0.0) { return None; }
        let k = (v / p - 1.0).abs() * 100.0 / s;
        let rd = |x: f64| (x * 100.0 + 0.5).floor() as i64;
        if k <= kk[0] { return Some(rd(1.0 - k / kk[0] * (1.0 - tt[0]))); } // ponytail: 0~첫 칸 = (0σ = 100%) 와 직선(원본 그대로)
        for i in 1..kk.len() { if k <= kk[i] { return Some(rd(tt[i - 1] + (k - kk[i - 1]) / (kk[i] - kk[i - 1]) * (tt[i] - tt[i - 1]))); } }
        Some(rd(*tt.last().unwrap()))
    }
    /// 952 reach24 -- 24시간 안 닿을 확률 %(liq_tab.js liqReach · 하루 σ 무작위 보행)
    pub fn reach24(&self, v: f64) -> Option<i64> {
        let e = &self.all["coins"][&self.asset];
        let (sd, p) = (nz(&e["sigma_d"]), self.price);
        if !truthy(e) || !(sd > 0.0) || !(v > 0.0) || !(p > 0.0) { return None; }
        Some((crate::liqx::reach((v / p).ln().abs() / sd) * 100.0 + 0.5).floor() as i64)
    }
    /// 968 reachSpan 의 글(15분 먼저 · 없으면 24h · 둘 다 없으면 빈 글)
    pub fn reach_span(&self, v: f64) -> String {
        let pc = |r: i64| if r < 1 { "<1%".to_string() } else { format!("{r}%") };
        self.reach15(v).map(|r| format!("15분 {}", pc(r))).or_else(|| self.reach24(v).map(|r| format!("24h {}", pc(r)))).unwrap_or_default()
    }
    /// 1336~1344 들어간 선 꼬리표(분할 조각 포함 · 진입 꼬리표 뺌): 화면 y(겹침 정리 뒤 -- 끄는 중엔 안 한다) · 글 조각 · 넘어간 손절 확인 중
    pub fn armed_tags(&self) -> Vec<ATag> {
        let (Some((_, pos, b, side)), Some(g)) = (self.armed(), self.geo) else { return vec![] };
        let ed = self.edit.as_ref().filter(|e| self.adrag || e.busy || e.cfm);
        let (tp, sl) = ed.map_or((nz(&b["tp_level"]), nz(&b["sl_level"])), |e| (e.tp, e.sl));
        let en = nz(&pos["entry_price"]) / Self::armed_basis(&b, 1.0);
        let (qty, sgn, p) = (nz(&pos["qty"]).abs(), if side == "SHORT" { -1.0 } else { 1.0 }, self.price);
        let (top, bot) = (g.f + g.mt, g.f + g.pb);
        let sg = |x: f64| if x >= 0.0 { "+" } else { "−" };
        let amt = |v: f64, share: f64| { let d = v / en - 1.0; if qty != 0.0 { format!("{}${}", sg(d * sgn), to_fixed(((v - en) * qty * share).abs(), 1)) } else { format!("{}{}%", sg(d), to_fixed((100.0 * d).abs(), 2)) } };
        let watch = |up: &Value| (if up.is_null() { side == "SHORT" } else { truthy(up) }) == (side == "LONG");
        let mut v: Vec<ATag> = vec![];
        let tag = |k: &'static str, i: Option<usize>, lv: f64, pc: Option<String>, st: &str, cross: bool| {
            let y = g.y_of(lv);
            ATag { k, i, v: lv, y: y.clamp(top, bot), off: if y < top { "↑ " } else if y > bot { "↓ " } else { "" }, amt: String::new(), pc, st: st.into(), reach: self.reach_span(lv), cross }
        };
        for (k, lv) in [("tp", tp), ("sl", sl)] {
            if truthy(&b[format!("{k}_off")]) || Self::legs(&b, k).is_some() { continue; } // display none
            let up = if ed.is_some() && p > 0.0 { json!(lv > p) } else { b["sl_up"].clone() };
            let st = if k == "tp" { if truthy(&b["tp_resting"]) { "" } else { "서버 감시" } } else if truthy(&b["sl_off"]) { "꺼짐" } else if watch(&up) { "감시" } else { "" };
            let mut t = tag(k, None, lv, None, st, ed.is_some_and(|e| e.cfm && k == "sl" && e.sli.is_none()));
            t.amt = amt(lv, 1.0); v.push(t);
        }
        for k in ["tp", "sl"] {
            let Some(gs) = Self::legs(&b, k) else { continue };
            let tw = gs.iter().map(|q| if truthy(&q["merged"]) { 0.0 } else { let w = nz(&q["w"]); if w == 0.0 { 1.0 } else { w } }).sum::<f64>();
            let tw = if tw == 0.0 { 1.0 } else { tw };
            for (i, q) in gs.iter().enumerate() {
                let lv = if ed.is_some_and(|e| if k == "tp" { e.tpi == Some(i) } else { e.sli == Some(i) }) { if k == "tp" { tp } else { sl } } else { nz(&q["level"]) };
                let share = if truthy(&q["merged"]) { 0.0 } else { (if nz(&q["w"]) == 0.0 { 1.0 } else { nz(&q["w"]) }) / tw };
                let st = if k == "tp" { if truthy(&q["merged"]) { "합침" } else if truthy(&q["resting"]) { "" } else { "서버 감시" } } else if truthy(&q["fired"]) { "청산 중" } else if watch(&q["up"]) { "감시" } else { "" };
                let mut t = tag(k, Some(i), lv, Some(format!("{}%", (share * 100.0 + 0.5).floor())), st, ed.is_some_and(|e| e.cfm && k == "sl" && e.sli == Some(i)));
                t.amt = amt(lv, share); v.push(t);
            }
        }
        if !self.adrag { // 1338 겹침 정리: 위→아래 한 번 · 아래→위 한 번(26px · 끝에서 11px 안)
            let mut ix: Vec<usize> = (0..v.len()).collect();
            ix.sort_by(|a, b| v[*a].y.total_cmp(&v[*b].y));
            let (gap, lo, hi) = (26.0, top + 11.0, bot - 11.0);
            for j in 0..ix.len() { let prev = if j > 0 { v[ix[j - 1]].y + gap } else { lo }; let t = &mut v[ix[j]]; t.y = t.y.max(lo).max(prev); }
            for j in (0..ix.len()).rev() { let next = if j + 1 < ix.len() { v[ix[j + 1]].y - gap } else { hi }; let t = &mut v[ix[j]]; t.y = t.y.min(hi).min(next); }
        }
        v
    }
    /// 선 초안 꼬리표 글(renderLineDraft)
    pub fn draft_tag(&self) -> String {
        let Some(d) = self.draft.as_ref() else { return String::new() };
        let dp = if self.price > 0.0 { (d.level / self.price - 1.0) * 100.0 } else { 0.0 };
        format!("{} 초안 {} · {}{}%{}", if d.leg == "sl" { "손절" } else { "익절" }, line_fmt(d.level), if dp >= 0.0 { "+" } else { "−" }, to_fixed(dp.abs(), 2), self.reach_span(d.level))
    }
    /// 들어간 선 아래 한 줄(renderArmedLines note)
    pub fn armed_note(&self, now: f64) -> (String, bool) {
        let a = self.armed();
        let (slo, tpo) = a.as_ref().map_or((false, false), |a| (truthy(&a.2["sl_off"]), truthy(&a.2["tp_off"])));
        let e = self.edit.as_ref();
        let t = match e {
            Some(e) if e.busy => "주문 수정 중…".into(),
            Some(e) if !e.err.is_empty() => format!("수정 실패 — {}", e.err),
            Some(e) if !e.hint.is_empty() => if now - e.ok_at < 3000.0 { e.hint.clone() } else { String::new() },
            Some(e) if e.ok_at != 0.0 && now - e.ok_at < 6000.0 => if !e.warn.is_empty() { format!("수정됨 — {}", e.warn) } else if e.tp_ok == Some(false) { "수정됨 — 익절 지정가를 못 걸어 서버가 닿으면 닫습니다".into() } else { "수정됨".into() },
            _ => if let Some(t) = self.tool.as_ref() { if t.add { if t.placed { "추가 진입 대기 중 — 익절·손절선을 끌면 그 선으로 체결됩니다".into() } else { String::new() } } else { "선 주문 도구를 닫으면 들어간 선을 옮길 수 있습니다".into() } }
                 else if slo || tpo { format!("{} 없음 — 추가 = 위 MANAGE 탭", [slo.then_some("손절"), tpo.then_some("익절")].into_iter().flatten().collect::<Vec<_>>().join("·")) } else { String::new() },
        };
        (t, e.is_some_and(|e| !e.err.is_empty() || !e.warn.is_empty()))
    }
    pub fn draft_note(&self) -> String {
        let Some(d) = self.draft.as_ref() else { return String::new() };
        let name = if d.leg == "sl" { "손절" } else { "익절" };
        if d.cfm { String::new() } else if d.busy { format!("{name}선 거는 중…") } else if !d.err.is_empty() { format!("못 걸었습니다 — {}", d.err) } else { "끌어 놓으면 걸립니다 · ✕ 취소".into() }
    }
}

fn wait_live(w: &Value) -> bool { matches!(w["phase"].as_str(), Some("working" | "submitting")) }

/// 12470 manualEntryStateText
pub fn state_text(st: &Value, unit: &str) -> String {
    let phase = st["phase"].as_str().filter(|s| !s.is_empty()).unwrap_or("idle");
    let ph_ko = match phase { "submitting" => "주문 전송 중…", "working" => "peg 지정가 대기 중 — 미체결분은 120초 뒤 테이커 전환", "filled_maker" => "✅ 전량 메이커 체결 (peg)", "filled_taker" => "✅ 체결 — 일부/전부 테이커 전환",
        "rejected" => "거부됨 — post-only 가 테이커가 될 상황이라 거절했습니다(주문 안 나감)", "cancelled" => "대기 취소 — 남은 수량은 사지 않았습니다(시장가 없음)", "taker_failed" => "🔴 테이커 전환 실패", "error" => "🔴 오류", "idle" => "대기", x => x };
    let mut rows = vec![ph_ko.to_string()];
    let sw = &st["switch"];
    if truthy(sw) {
        let ko = |s: &Value| if s.as_str() == Some("LONG") { "롱" } else { "숏" };
        let swp = js_str(&sw["phase"]);
        rows.insert(0, if sw["phase"].as_str() == Some("aborted") { format!("🔴스위칭 중단 — {}", or_s(&[&sw["error"]]).unwrap_or("?".into())) }
            else { format!("스위칭 {} → {} · {}", ko(&sw["from"]), ko(&sw["to"]), match swp.as_str() { "exit" => "전량 청산 중 — 다 닫히면 서버가 반대 진입", "entry" => "청산 완료 → 반대 진입 중", "done" => "완료", _ => &swp }) });
    }
    if st.get("quantity").is_some() && st.is_object() {
        let u = label(st["asset"].as_str().unwrap_or("")).map_or(unit.to_string(), |l| l.0.into());
        rows.push(format!("체결 {} / {} {u}{}", num_str(nz(&st["filled"])), if st["quantity"].is_null() { "0".into() } else { num_str(nz(&st["quantity"])) }, if truthy(&st["taker_qty"]) { format!(" (테이커 {})", num_str(nz(&st["taker_qty"]))) } else { String::new() }));
    }
    let br = &st["bracket"];
    let fq = nz(&st["filled"]);
    let ph = st["phase"].as_str().unwrap_or("");
    let fin = ph.starts_with("filled") || ph.contains("failed") || ph.contains("error") || ph.contains("rejected") || ph.contains("cancelled");
    if truthy(br) && (truthy(&br["tp"]) || truthy(&br["backstop"])) {
        let leg = |name: &str, x: &Value| if !truthy(x) { String::new() } else if truthy(&x["placed"]) { format!("{name} {} 걸림", js_str(&x["price"])) } else { format!("🔴{name} 실패 ({})", or_s(&[&x["error"]]).unwrap_or("?".into())) };
        rows.push([leg("TP", &br["tp"]), leg("비상 스탑", &br["backstop"])].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" · "));
    } else if truthy(br) && truthy(&br["kept"]) { rows.push(or_s(&[&br["note"]]).unwrap_or("기존 익절·손절 그대로".into())); }
    else if truthy(br) && truthy(&br["disabled"]) { rows.push(if truthy(&br["unprotected"]) { "🔴SL/TP 끔 — 이 포지션엔 손절이 없습니다(거래소 스탑·서버 감시 없음)".into() } else { "SL/TP 끔 — 걸지 않았습니다(기존 SL/TP 는 그대로)".into() }); }
    else if st["trigger"].as_str() == Some("bracket_sl") { rows.push("SL 이탈 — 메이커 추격 청산".into()); }
    else if fq > 0.0 && st["kind"].as_str() != Some("exit") && !truthy(br) && fin { rows.push("TP/SL 거는 중…".into()); }
    else if truthy(br) { rows.push(format!("🔴TP/SL 을 못 걸었습니다 ({})", or_s(&[&br["reason"]]).unwrap_or("시도 기록 없음".into()))); }
    let ad = &st["add_order"];
    if truthy(ad) && st["kind"].as_str() != Some("exit") {
        rows.push(if truthy(&ad["pending"]) { "물타기 지정가 거는 중…".into() } else if truthy(&ad["placed"]) { format!("물타기 지정가 {} × {} 걸림(포지션 닫히면 자동 취소)", acct_px(nz(&ad["price"])), js_str(&ad["qty"])) }
            else { format!("🔴물타기 지정가 못 걸었습니다 ({}) — 필요하면 손으로", or_s(&[&ad["error"], &ad["reason"]]).unwrap_or("?".into())) });
    }
    if nz(&st["repegs"]) > 0.0 && st["mode"].as_str() != Some("wait") { rows.push(format!("리페그 {}회 — 호가를 따라갔습니다{}", num_str(nz(&st["repegs"])), if truthy(&st["limit_price"]) { format!(" (현재 지정가 {})", js_str(&st["limit_price"])) } else { String::new() })); }
    let lv = &st["leverage"];
    if truthy(lv) && truthy(&lv["error"]) { rows.push(format!("⚠레버리지 {}배 설정 실패 — 거래소 천장이 그대로입니다 ({})", js_str(&lv["to"]), js_str(&lv["error"]))); }
    else if truthy(lv) && truthy(&lv["changed"]) { rows.push(format!("레버리지 {}배 → {}배 적용", js_str(&lv["from"]), js_str(&lv["to"]))); }
    if truthy(&st["error"]) { rows.push(format!("사유: {}", js_str(&st["error"]))); }
    rows.join("\n")
}

// ── 한 화면 전역(thread_local · inp.rs 와 같은 꼴) ──
thread_local! { static ST: std::cell::RefCell<Option<St>> = const { std::cell::RefCell::new(None) }; }
pub fn with<R>(f: impl FnOnce(&mut St) -> R) -> Option<R> { ST.with(|s| s.borrow_mut().as_mut().map(f)) }
pub fn on() -> bool { ST.with(|s| s.borrow().is_some()) }
pub fn enable(asset: &str, api: &str, now: f64, store: &Value) { ST.with(|s| *s.borrow_mut() = Some(St::new(asset, api, now, store))); }
/// 앱(rtapp): 다시 잠글 때 주문 층을 끈다(할 일·단추가 사라진다)
pub fn disable() { ST.with(|s| *s.borrow_mut() = None); }
pub fn take_out() -> Vec<Value> { with(|s| s.take_out()).unwrap_or_default() }
/// 1815: 주문 막대(MANAGE)·선 초안·선 확인이 열려 있으면 참(전체화면 [ ] 가 코인을 안 바꾼다)
pub fn busy() -> bool { with(|s| s.pop.is_some() || s.draft.is_some() || s.edit.as_ref().is_some_and(|e| e.cfm)).unwrap_or(false) }

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn fmt() {
        assert_eq!(to_fixed(0.125, 2), "0.13"); assert_eq!(to_fixed(2.5, 0), "3"); assert_eq!(to_fixed(1.005, 2), "1.00"); assert_eq!(to_fixed(-0.25, 1), "-0.3"); assert_eq!(to_fixed(3010.0, 2), "3010.00");
        assert_eq!(loc(1234567.891, 2), "1,234,567.89"); assert_eq!(loc(2.5, 4), "2.5000"); assert_eq!(line_fmt(f64::NAN), "NaN"); assert_eq!(num_str(10.0), "10"); assert_eq!(num_str(0.123), "0.123");
        assert_eq!(date_parse("2026-11-29T10:00:00+00:00"), 1795946400000.0); assert_eq!(date_parse("2026-11-29T19:00:00.5+09:00"), 1795946400500.0); assert!(date_parse("").is_nan());
    }
}
