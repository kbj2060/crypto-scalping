//! 주문과 무관한 입력(카드 목록 ⛔ 칸 중 입력 · 11-29 열한째 · 정답지 compare/inp_js.mjs = 원본 함수를 가짜 전역에서 그대로):
//!   코인 탭(renderSnapshotAssetTabs · renderAssetPop · assetPinToggle · setActiveSnapshotAsset) · 지표 팝업(#fpLineSwitch · fpIndSet · mcLine -- ovl.rs·fp.rs 가 line_on 으로 읽는다) ·
//!   테마(applyTheme · dashTheme) · 알림 센터(renderNotifyCenter · refreshNotifyPage · 푸시 켜고 끄기 · 시험) · 계좌 메모(/api/acct-notes)·오답노트(/api/acct-wrong) = ?card=acc 안.
//! 자리: 혼자 뜨는 풋프린트 페이지 맨 위 줄 오른쪽(tabs.rs 줄과 같은 높이) [지표 N] [코인 칩 · 전체 N ▾] [다크] [알림] · 팝업은 그 아래.
//! 접착 할 일(web.rs flush → rtui_io): {"Get":{kind,url}} · {"Post":{kind,url,body}}(응답 = {"s":상태,"b":글} · 끊김 = null) · {"Store":{key,val}}(localStorage) · {"Push":{op,…}}(서비스워커·PushManager -- 응답 = inp_push).
//! 🔴주문 경로(선 주문·대기선·손절선·주문 상태 줄·/api/manual-*)는 여기 없다.
//! 안 옮김: 코인 검색 칸·[ ] 이전·다음(전체화면) · 선 굵기·모양·색 설정(톱니 mcLine.st -- 저장값은 그대로 둔다) · 알림 센터 «전진 검증 중»(?card=ice 몫)·진단 줄·기기 목록·해지 ·
//!   툴팁 · 호버 밝기 · 초점 테 · 탭 기억(acctTab) · 좁은 화면. 그림이 없는 스위치(EMA·VWMA·SMMA·볼린저·주간 VWAP·세션 시작부터)는 켜고 끄기·저장만(칩 흐림).
//! ponytail: 상태는 이 파일의 thread_local(웹어셈블리 = 한 스레드 · acc.rs 와 같은 꼴) -- 공용 Feed 를 안 건드리려고.
use crate::data::{civil_from_days, days_from_civil, truthy};
use crate::fp::Col;
use crate::mt::It;
use serde_json::{json, Map, Value};
use std::cell::RefCell;
use std::collections::HashMap;

// ── 지표 스위치(mcLine) ──
/// 6119 mcLine 기본값
fn line_default() -> Value {
    json!({ "st": {}, "poc": true, "vwap": true, "veto": true, "sma50": true, "sw1h": true, "sw30m": true, "ob": true, "fvg": false, "orb": true, "cci": true, "rsi2": true, "rdiv": false,
            "bb": false, "wvwap": false, "vsess": false, "ema5": false, "ema20": false, "vwma": false, "smma21": false, "smma50": false })
}
/// 6547 indOn 이 세는 것
const IND_KEYS: [&str; 24] = ["wkrev", "bd5", "btcob", "imb", "zz", "ema5", "ema20", "vwma", "smma21", "smma50", "bb", "veto", "sma50", "sw1h", "sw30m", "vwap", "wvwap", "poc", "ob", "fvg", "orb", "cci", "rsi2", "rdiv"];
/// 팝업 칩(lineSw 차례 · 묶음 번호 · 이름 · 보조 칩 · 견본(선 색 · 점선)) -- 견본 없음 = None
pub const CHIPS: [(u8, &str, &str, bool, Option<(Col, bool)>); 25] = [
    (0, "ema5", "EMA 5", false, Some((Col::Rgb(0xe6, 0xd3, 0x6e), false))), (0, "ema20", "EMA 20", false, Some((Col::Rgb(0xf0, 0x8f, 0xc6), false))),
    (0, "vwma", "VWMA 100", false, Some((Col::Rgb(0xd3, 0xc2, 0xff), false))), (0, "smma21", "SMMA 21", false, Some((Col::Rgb(0xc3, 0xe8, 0x8d), false))),
    (0, "smma50", "SMMA 50", false, Some((Col::Rgb(0x8e, 0xcb, 0xff), false))), (0, "bb", "볼린저", false, Some((Col::Muted, true))),
    (0, "veto", "추세 veto", false, Some((Col::Muted, false))), (0, "sma50", "일봉 SMA50", false, Some((Col::Muted, true))),
    (1, "vwap", "VWAP ±σ", false, Some((Col::Ink, false))), (1, "vsess", "세션 시작부터", true, None), (1, "wvwap", "주간·앵커 VWAP", false, Some((Col::Ink, true))),
    (2, "poc", "POC 선", false, Some((Col::Amber, false))), (2, "zz", "지그재그", false, Some((Col::Ink, false))), // zz = rtui 만(12-08 · zz.rs · 기본 꺼짐 -- 원본 JS 에 없음)
    (2, "imb", "호가 불균형", false, None), // imb = rtui 만(12-13 · marks::stack 대각 불균형 스택 띠 · 기본 꺼짐)
    (3, "ob", "오더블록", false, None), (3, "fvg", "FVG 15m", false, None),
    (4, "sw1h", "1h 스윙", false, Some((Col::Ink, true))), (4, "sw30m", "30m 스윙", false, Some((Col::Ink, true))),
    (5, "orb", "뉴욕 개장 범위", false, None), (5, "cci", "CCI 1h", false, None), (5, "rsi2", "RSI2 눌림", false, None), (5, "rdiv", "RSI 다이버전스", false, None),
    // 연구 S 등급(12-14 · rtui 만 · 기본 꺼짐 · sg.rs · ovl.rs sg_rows) -- 호가 깊이·BTC 기울기는 ETH 만(다른 코인 = 흐림)
    (6, "wkrev", "주말 4h 되돌림", false, None), (6, "bd5", "호가 ±1~5% 깊이", false, None), (6, "btcob", "BTC 호가 기울기", false, None),
];

// ── 코인 ──
/// 흐름 코인(app.js SNAPSHOT_ASSET_KEYS 중 rtui 가 그리는 것 -- HYPE 는 흐름 코인이 아니라 뺌 = 서버가 hidden 으로 내보낸 것과 같다)
/// 2026-12-07 사용자 «ETH·BTC·SOXL·QQQ·SPY 5개만»(예전 eth·btc·sol·xrp·sndk·soxl·skhynix·mu)
pub const ASSETS: [&str; 5] = ["eth", "btc", "soxl", "qqq", "spy"];
const STOCK: [&str; 3] = ["soxl", "qqq", "spy"];

/// 누르기 자리
#[derive(Clone, Debug, PartialEq)]
pub enum Hit { Ind, Chip(&'static str), Tab(&'static str), More, Pick(&'static str), Pin(&'static str), Theme, Bell, /** 전체화면 코인 이름(#fpCoinBtn) */ Coin, /** 선택 창 안(검색 칸·빈 곳 -- 누르면 안 닫힘 1827) */ PopIn,
               /** 지표 팝업: 전통 지표 조절 칸 · 값 −/+(칩, 칸, 방향) · 튜닝값으로 · 빈 곳(안 닫힘) */ Gear(&'static str), Step(&'static str, usize, i8), Reset(&'static str), IndIn }

#[derive(Default)]
pub struct Push {
    /// 브라우저(접착이 알려 준 것) -- None = 아직 모름(«확인 중…»)
    pub supported: Option<bool>, pub perm: String, pub reg: bool, pub sub: Option<Value>, pub ua: String,
    pub config: Option<Value>, pub devices: Vec<Value>,
    /// 이어지는 걸음(원본 async 함수의 await 자리) · 끝나면 다시 새로 고칠 것
    pub step: &'static str, again: bool,
    /// 켜기 단추 «처리 중…» · 시험 결과(글 · 색)
    pub busy: bool, pub result: (String, &'static str),
}

#[derive(Default)]
pub struct St {
    pub out: Vec<Value>,
    pub ui: bool,
    pub line: Value, pub ind: bool,
    /** 전통 지표 사용자 값(localStorage rtInd = {자산: {칩: [값]}}) · 값 칸이 열린 칩 · 쓰는 중인 글(칩, 칸) */ pub tune: Value, pub edit: Option<&'static str>, pub tt: HashMap<(&'static str, usize), String>,
    pub active: String, pub pins: Vec<String>, pub pop: bool,
    pub light: bool,
    /** 차트 전체화면(localStorage fpWide -- page.rs 가 처음 장에 읽고 바꿀 때 적는다) */ pub fp_wide: bool,
    /** 전체화면 오른쪽 칸 서랍(localStorage fpSide · 4092) */ pub fp_side: bool,
    /** 코인 선택 창 검색 글(#assetSearch · 열 때 비움 · 1803) · 열 때 초점 요청 */ pub q: String, pub q_focus: bool,
    /** 전체화면 코인 이름 단추 자리(화면 px · page.rs 가 매 장 · 아니면 None) -- 선택 창이 그 아래에 뜬다(1801 open(coinBtn)) */ pub coin_at: Option<[f64; 2]>,
    pub nc: Option<Value>, nc_at: f64, pub nc_open: bool, pub seen: f64, seen_pending: bool, pub push: Push,
    pub notes: Option<Map<String, Value>>, notes_at: f64, pub busy: &'static str, pub drafts: HashMap<String, String>,
    /// textarea(날 · 받은 뒤인가 · 글)
    pub ta: (String, bool, String), save_k: (String, String),
    pub wrong: Option<Vec<Value>>, wrong_at: f64, pub wbusy: bool, pub wst: String, pub win: String, pub wtag: String, wpost: Option<Value>,
    /// 끊긴 응답 버리기(코인 바꾼 뒤 옛 코인 응답) -- 종류별 나가 있는 수 · 버릴 수
    /// 12-03 펜 메모 «코인을 바꿀 때마다 캔들이 잘 안 그려져 새로고침» -- 코인 세대(coin_gen · pick 마다 +1)와 나간 요청마다 그때 세대(«차례|종류|주소» → 세대).
    ///   옛 방식(종류별 «나간 수만큼 다음 답을 버림»)은 새 코인 답이 옛 답보다 먼저 오면 새 답을 버리고 옛 코인 답을 받았다(5분 이력이면 5분 동안 옛 코인 캔들).
    coin_gen: u32, sent_gen: HashMap<String, u32>,
    pub hits: Vec<([f64; 4], Hit)>,
    /** 시험(test_hits): 지난 장의 메모·오답노트 칸 자리(화면 px) */ pub rects: (Option<[f64; 4]>, Option<[f64; 4]>),
    /** 한 화면(page.rs): 차트 상자 왼쪽 위에서 [줄 오른쪽 끝 dx, 줄 위 dy, 지표 단추 오른쪽 끝 dx, 지표 단추 위 dy] -- 원본 1920 은 지표 단추가 차트 위(#fpLineSwitch) · 나머지는 맨 위 줄 */ pub at: Option<[f64; 4]>,
    /** 그 화면 px(지표 단추 오른쪽 끝, 위) -- ui 가 at 에서 매 장 */ ind_at: Option<(f64, f64)>,
    /** 한 화면 1단(page.rs Narrow): 코인 탭 묶음 가운데(차트 상자 왼쪽에서 dx) · ui 가 화면 px 로 */ pub mid: Option<f64>, mid_at: Option<f64>,
}

impl St {
    pub fn new() -> Self {
        Self { line: line_default(), active: "eth".into(), pins: ["eth", "btc", "soxl", "qqq", "spy"].map(String::from).to_vec(), nc_at: f64::NEG_INFINITY, ..Default::default() }
    }
    fn get(&mut self, kind: &str, url: String) { self.out.push(json!({"Get": {"kind": kind, "url": url}})); }
    fn post(&mut self, kind: &str, url: &str, body: Option<Value>) { self.out.push(json!({"Post": {"kind": kind, "url": url, "body": body.map(|b| b.to_string())}})); }
    pub(crate) fn store(&mut self, key: &str, val: String) { self.out.push(json!({"Store": {"key": key, "val": val}})); }
    fn push_op(&mut self, op: Value) { self.out.push(json!({ "Push": op })); }

    /// 처음 읽기(localStorage 값 · null = 없음) -- 6120 Object.assign · 6121 sw30mOn · 6122 vwW · 1779 snapPins · dashTheme · ncSeenAt
    pub fn init(&mut self, s: &Value) {
        if let Some(Value::Object(m)) = s["mcLine"].as_str().and_then(|t| serde_json::from_str::<Value>(t).ok()) { for (k, v) in m { self.line[k] = v; } }
        if !truthy(&self.line["sw30mOn"]) { self.line["sw30m"] = json!(true); self.line["sw30mOn"] = json!(1); }
        if truthy(&self.line["vwW"]) {
            let mut st = self.line["st"].as_object().cloned().unwrap_or_default();
            st.insert("vwap".into(), json!({"w": self.line["vwW"], "d": self.line["vwD"], "c": self.line["vwC"]}));
            self.line["st"] = Value::Object(st);
            for k in ["vwW", "vwD", "vwC"] { self.line.as_object_mut().unwrap().remove(k); }
        }
        if let Some(Value::Array(a)) = s["snapPins"].as_str().and_then(|t| serde_json::from_str::<Value>(t).ok()) { self.pins = a.iter().map(js_str).collect(); }
        if let Some(v) = s["rtInd"].as_str().and_then(|t| serde_json::from_str::<Value>(t).ok()).filter(Value::is_object) { self.tune = v; }
        crate::ovl::set_user(&self.tune); // 범위 검사는 ovl::par 가(저장값은 믿지 않는다)
        self.light = s["dashTheme"].as_str() == Some("light");
        self.fp_wide = s["fpWide"].as_str() == Some("1"); // 4121
        self.fp_side = s["fpSide"].as_str() == Some("1"); // 4092
        crate::brk::set(s["fpBrk"].as_str() != Some("0")); // 12-11 층 계단(처음 = 켬)
        self.seen = s["ncSeenAt"].as_str().and_then(|t| t.trim().parse::<f64>().ok()).filter(|v| v.is_finite()).unwrap_or(0.0);
    }

    // ── 지표 ──
    pub fn on(&self, k: &str) -> bool { truthy(&self.line[k]) }
    pub fn count(&self) -> usize { IND_KEYS.iter().filter(|k| self.on(k)).count() }
    /// 6524 «세션 시작부터»는 VWAP 을 끄면 못 누른다
    pub fn disabled(&self, k: &str) -> bool { k == "vsess" && !self.on("vwap") || matches!(k, "bd5" | "btcob") && self.active != "eth" }
    /// 6727 change: mcLine[k] = 켬 · 저장(통째로)
    pub fn toggle(&mut self, k: &str) {
        if self.disabled(k) { return; }
        let v = !self.on(k);
        self.line[k] = json!(v);
        let s = self.line.to_string();
        self.store("mcLine", s);
    }

    /// 전통 지표 값 하나 바꾸기(지금 자산 · 범위·칸에 맞춤 · 튜닝값과 같아지면 지움) → ovl 에 알림 · 저장
    pub fn tune_set(&mut self, k: &'static str, j: usize, v: f64) {
        let Some(f) = tune_of(k).and_then(|t| t.2.get(j)) else { return };
        if !v.is_finite() { return; }
        let v = ((v.clamp(f.1, f.2) / f.3).round() * f.3 * 10.0).round() / 10.0;
        let a = self.active.clone();
        let mut cur = crate::ovl::vals(&crate::ovl::par(&a), k);
        cur[j] = v;
        if cur == crate::ovl::vals(&crate::ovl::par_base(&a), k) { return self.tune_reset(k); }
        if !self.tune.is_object() { self.tune = json!({}); }
        self.tune[&a][k] = json!(cur);
        self.tune_save();
    }
    pub fn tune_reset(&mut self, k: &str) {
        let a = self.active.clone();
        if let Some(m) = self.tune.get_mut(&a).and_then(Value::as_object_mut) { m.remove(k); if m.is_empty() { self.tune.as_object_mut().unwrap().remove(&a); } }
        self.tune_save();
    }
    fn tune_save(&mut self) { crate::ovl::set_user(&self.tune); let t = self.tune.to_string(); self.store("rtInd", t); }

    // ── 코인 ──
    pub fn pinned(&self, a: &str) -> bool { self.pins.iter().any(|p| p == a) }
    /// 1845 칩 = 고정한 것 + 지금 보는 것(탭 차례)
    pub fn chips(&self) -> Vec<&'static str> { ASSETS.iter().copied().filter(|a| self.pinned(a) || *a == self.active).collect() }
    /// 1781 assetPinToggle
    pub fn pin(&mut self, a: &str) {
        match self.pins.iter().position(|p| p == a) { Some(i) => { self.pins.remove(i); } None => self.pins.push(a.into()) }
        let s = serde_json::to_string(&self.pins).unwrap();
        self.store("snapPins", s);
    }
    /// 1785 renderAssetPop(넓은 화면 · 검색 없음) -- (묶음 이름, [코인])
    pub fn pop_groups(&self) -> Vec<(&'static str, Vec<&'static str>)> {
        let q = self.q.trim().to_lowercase();
        let all: Vec<&'static str> = ASSETS.iter().copied().filter(|a| q.is_empty() || a.contains(q.as_str())).collect(); // 1789 글(대문자 이름) · 열쇠 둘 다 소문자로 견줌
        [("고정", all.iter().copied().filter(|a| self.pinned(a)).collect::<Vec<_>>()), ("코인", all.iter().copied().filter(|a| !STOCK.contains(a)).collect()),
         ("주식", all.iter().copied().filter(|a| STOCK.contains(a)).collect())].into_iter().filter(|g| !g.1.is_empty()).collect()
    }
    /// 1854 setActiveSnapshotAsset 앞부분(같은 코인 · 모르는 코인 = 그대로) -- 바꿨으면 참
    pub fn pick(&mut self, a: &str) -> bool {
        if !ASSETS.contains(&a) || a == self.active { return false; }
        self.active = a.into();
        self.store("snapAsset", a.into());
        self.coin_gen += 1;
        true
    }
    /// web.rs flush: 나가는 받기 종류 세기
    pub fn sent(&mut self, reqs: impl Iterator<Item = String>) { for k in reqs { self.sent_gen.insert(k, self.coin_gen); } }
    /// web.rs on_get: 코인을 바꾸기 전에 나간 응답이면 참(버린다)
    pub fn stale(&mut self, kind: &str) -> bool {
        // kind = «차례|종류|주소»(web.rs on_get) · 모르는 요청(기록 전 · 같은 주소 두 번 기다림의 둘째)은 지금 것으로 본다
        // 12-07: 주소에 코인이 없는 답(계좌·매크로·뉴스 …)은 코인과 무관하니 버리지 않는다 -- 버리면 그 칸의 «답 기다림»이 안 풀려 멈췄다(매크로 xyz · 계좌 새로고침 단추)
        self.sent_gen.remove(kind).is_some_and(|g| g != self.coin_gen) && (kind.contains("asset=") || kind.contains("symbol="))
    }

    // ── 테마 ──
    /// 1949 테마 단추: 바꾸고 저장
    pub fn theme(&mut self) { self.light = !self.light; let v = if self.light { "light" } else { "dark" }; self.store("dashTheme", v.into()); }

    // ── 알림 센터 ──
    /// 12302 refreshNotifyCenter(5분 · 실패면 1분 뒤)
    pub fn nc_tick(&mut self, now: f64, api: &str, force: bool) {
        if !force && now - self.nc_at < 300_000.0 { return; }
        self.nc_at = now;
        self.get("InpNc", format!("{api}/api/notify-center"));
    }
    /// 12317 openNotifyCenter
    pub fn nc_open(&mut self, now: f64, api: &str) {
        if self.nc_open { return; }
        self.nc_open = true;
        self.refresh(api);
        self.nc_tick(now, api, true);
        self.seen_pending = true;
    }
    /// 12146 refreshNotifyPage 시작
    pub fn refresh(&mut self, api: &str) {
        if self.push.supported != Some(true) { return; }
        if !self.push.step.is_empty() { self.push.again = true; return; }
        self.push.step = "cfg";
        self.get("InpPushCfg", format!("{api}/api/push/config"));
    }
    fn refresh_done(&mut self, api: &str) {
        self.push.step = "";
        self.push.busy = false;
        if std::mem::take(&mut self.push.again) { self.refresh(api); }
    }
    /// 단추 «알림 켜기/끄기»(12179)
    pub fn push_toggle(&mut self, api: &str) {
        if self.main().3 || self.push.busy || !self.push.step.is_empty() { return; }
        self.push.busy = true;
        match self.push.sub.clone() {
            Some(s) => { self.push.step = "unsub_post"; self.post("InpPushUnsub", &format!("{api}/api/push/unsubscribe"), Some(json!({"subscription": s["json"]}))); }
            None => { self.push.step = "perm"; self.push_op(json!({"op": "perm"})); }
        }
    }
    /// 단추 «서버에서 보내기»(12229)
    pub fn push_test(&mut self, api: &str) {
        if !self.push.step.is_empty() { return; }
        self.push.result = ("서버에 발송을 요청했습니다…".into(), "");
        self.push.step = "test";
        self.post("InpPushTest", &format!("{api}/api/push/test"), None);
    }
    /// 단추 «이 브라우저에서 바로 띄우기»(12212)
    pub fn push_local(&mut self) { self.push.result = ("띄우는 중…".into(), ""); self.push_op(json!({"op": "local"})); }
    fn browser(&mut self, v: &Value) {
        if let Some(s) = v["supported"].as_bool() { self.push.supported = Some(s); }
        if let Some(p) = v["perm"].as_str() { self.push.perm = p.into(); }
        if let Some(r) = v["reg"].as_bool() { self.push.reg = r; }
        if v.get("sub").is_some() { self.push.sub = Some(v["sub"].clone()).filter(|s| !s.is_null()); }
        if let Some(u) = v["ua"].as_str() { self.push.ua = u.chars().take(80).collect(); }
    }
    /// 접착 답(op = reg · state · perm · sub · unsub · local · err)
    pub fn on_push(&mut self, v: &Value, api: &str) {
        self.browser(v);
        let fail = |st: &mut Self, msg: &str| { st.push.result = (format!("설정을 바꾸지 못했습니다: {msg}"), "bad"); st.push.step = ""; st.refresh(api); };
        match (v["op"].as_str().unwrap_or(""), self.push.step) {
            ("reg", _) => self.refresh(api), // 12171 setupNotifyPage(지원 안 되면 그리기만)
            ("state", "state") => { self.push.step = "dev"; self.get("InpPushDev", format!("{api}/api/push/devices")); }
            ("local", _) => self.push.result = if v["ok"] == true { ("띄웠습니다. 화면에 안 보이면 브라우저·OS의 알림 설정(집중 지원, 방해 금지)을 확인해주세요.".into(), "warn") }
                                               else { (format!("띄우지 못했습니다: {}", js_str(&v["msg"])), "bad") },
            ("perm", "perm") => if self.push.perm == "granted" {
                self.push.step = "sub";
                let key = self.push.config.as_ref().map_or(Value::Null, |c| c["vapid_public_key"].clone());
                self.push_op(json!({"op": "sub", "key": key}));
            } else { self.push.step = ""; self.refresh(api) },
            ("sub", "sub") => { self.push.step = "sub_post"; let sub = self.push.sub.as_ref().map_or(Value::Null, |s| s["json"].clone()); let ua = self.push.ua.clone(); self.post("InpPushSub", &format!("{api}/api/push/subscribe"), Some(json!({"subscription": sub, "label": ua}))); }
            ("unsub", "unsub") => { self.push.step = ""; self.refresh(api); }
            ("err", _) => { let m = js_str(&v["msg"]); fail(self, &m) }
            _ => {}
        }
    }
    fn push_resp(&mut self, kind: &str, body: Option<&str>, api: &str) {
        let j = body.and_then(|b| serde_json::from_str::<Value>(b).ok());
        match (kind, self.push.step) {
            ("InpPushCfg", "cfg") => { self.push.config = j; self.push.step = "state"; self.push_op(json!({"op": "state"})); }
            ("InpPushDev", "dev" | "dev2") => {
                if let Some(j) = j { self.push.devices = j["devices"].as_array().cloned().unwrap_or_default(); }
                let tail = self.push.sub.as_ref().map(|s| tail12(&js_str(&s["endpoint"])));
                if self.push.step == "dev" && tail.as_ref().is_some_and(|t| !self.push.devices.iter().any(|d| js_str(&d["endpoint_tail"]) == *t)) {
                    self.push.step = "resub";
                    let (sub, ua) = (self.push.sub.as_ref().unwrap()["json"].clone(), self.push.ua.clone());
                    self.post("InpPushSub", &format!("{api}/api/push/subscribe"), Some(json!({"subscription": sub, "label": ua})));
                } else { self.refresh_done(api); }
            }
            ("InpPushSub", "resub") => { if body.is_some() { self.push.step = "dev2"; self.get("InpPushDev", format!("{api}/api/push/devices")); } else { self.refresh_done(api); } }
            ("InpPushSub", "sub_post") => { if body.is_none() { self.push.result = ("설정을 바꾸지 못했습니다: Failed to fetch".into(), "bad"); } self.push.step = ""; self.refresh(api); }
            ("InpPushUnsub", "unsub_post") => if body.is_some() { self.push.step = "unsub"; self.push_op(json!({"op": "unsub"})); }
                                              else { self.push.result = ("설정을 바꾸지 못했습니다: Failed to fetch".into(), "bad"); self.push.step = ""; self.refresh(api); },
            ("InpPushTest", "test") => {
                let r = body.and_then(|b| serde_json::from_str::<Value>(b).ok()).and_then(|w| serde_json::from_str::<Value>(w["b"].as_str()?).ok());
                self.push.step = "";
                self.push.result = match r {
                    Some(r) if r["sent"].as_f64().unwrap_or(0.0) > 0.0 => (format!("서버가 {}대에 보냈습니다. 몇 초 안에 도착하지 않으면 위의 로컬 테스트로 표시 자체가 되는지 먼저 확인해주세요.", js_num(&r["sent"])), "good"),
                    Some(r) => (format!("발송 대상이 없습니다 (보냄 {} · 정리 {} · 실패 {}). 알림을 껐다 다시 켜주세요.", js_num(&r["sent"]), js_num(&r["pruned"]), js_num(&r["failed"])), "bad"),
                    None => { self.push.result = ("발송 요청이 실패했습니다: Failed to fetch".into(), "bad"); return; }
                };
                self.refresh(api);
            }
            _ => {}
        }
    }
    /// 12062 renderNotifyMain → (머리 · 글 · 단추 이름 · 단추 막힘 · 색) · 시험 단추 막힘(로컬, 서버)
    pub fn main(&self) -> (String, String, String, bool, &'static str, bool, bool) {
        let p = &self.push;
        let s = |x: &str| x.to_string();
        let (h, d, l, dis, tone) = match p.supported {
            None => (s("확인 중…"), s("브라우저와 서버 상태를 읽고 있습니다."), s("확인 중…"), true, ""),
            Some(false) => (s("이 브라우저에서는 알림을 쓸 수 없습니다"), s("아래 진단에서 막힌 항목을 확인해주세요."), s("사용 불가"), true, "bad"),
            _ if p.config.as_ref().is_some_and(|c| !truthy(&c["enabled"])) => (s("서버가 알림을 보낼 수 없는 상태입니다"), s("서버에 발송 키가 설정되지 않았습니다."), s("사용 불가"), true, "bad"),
            _ if p.perm == "denied" => (s("브라우저가 이 사이트의 알림을 차단했습니다"), s("주소창 자물쇠 아이콘 → 알림 → 허용으로 바꾸면 다시 켤 수 있습니다."), s("차단됨"), true, "bad"),
            _ if p.sub.is_some() => (s("알림이 켜져 있습니다"), s("포지션 위험·보유 중 청산 급증은 소리와 함께, 판정일은 무음으로 옵니다."), s("알림 끄기"), false, "good"),
            _ => (s("알림이 꺼져 있습니다"), s("켜면 이 기기로 신호가 도착합니다. 창을 닫아도 옵니다."), s("알림 켜기"), false, "neutral"),
        };
        let (l, dis) = if p.busy { (s("처리 중…"), true) } else { (l, dis) };
        let can = p.reg && p.perm == "granted";
        (h, d, l, dis, tone, !can, !can || p.sub.is_none())
    }
    /// 12255 renderNotifyCenter 판정 줄(꼬리 · 언제 · 해 · 색 · 제목 · 종류 · 무엇 · 끝) -- tz = getTimezoneOffset(분)
    pub fn verdicts(&self, now: f64, tz: f64) -> Vec<[String; 8]> {
        let d = self.nc.as_ref();
        let vs = d.and_then(|d| d["verdicts"].as_array()).cloned().unwrap_or_default();
        let ny = civil_y(now, tz);
        vs.iter().map(|v| {
            let ds = js_str(&v["date"]);
            let n = days_until(&ds, now, tz);
            let ms = date_ms(&ds);
            let (y, m, dd) = local_ymd(ms, tz);
            let yr = if y != ny { format!("{y}년") } else { String::new() };
            let when = if truthy(&v["approx"]) { format!("{m}월 무렵") } else { format!("{m}월 {dd}일 {}", ["일", "월", "화", "수", "목", "금", "토"][local_dow(ms, tz)]) };
            let tag = if truthy(&v["done"]) { "판정 끝".into() } else if truthy(&v["approx"]) { "건수 기준".into() } else if n > 0 { format!("D-{n}") } else if n == 0 { "오늘".into() } else { "판정 대기".into() };
            let tone = if truthy(&v["done"]) { "done" } else if truthy(&v["approx"]) { "" } else if n <= 0 { "due" } else if n <= 7 { "soon" } else { "" };
            [tag, when, yr, tone.into(), js_str(&v["title"]), js_str(&v["kind"]), js_str(&v["what"]), if truthy(&v["done"]) { js_str(&v["done"]) } else { String::new() }]
        }).collect()
    }
    /// 종 옆 점 = 내일·오늘·지난 판정(끝 · 무렵 아닌 것) 또는 마지막으로 연 뒤 새 알림
    pub fn dot(&self, now: f64, tz: f64) -> bool {
        let Some(d) = self.nc.as_ref() else { return false };
        let due = d["verdicts"].as_array().into_iter().flatten().any(|v| !truthy(&v["done"]) && !truthy(&v["approx"]) && days_until(&js_str(&v["date"]), now, tz) <= 1);
        let fresh = d["recent"].as_array().into_iter().flatten().any(|r| parse_iso(&js_str(&r["ts"])).is_some_and(|t| t > self.seen));
        due || fresh
    }

    // ── 계좌 메모 ──
    /// 2842 렌더마다: 못 받았으면 30초에 한 번
    pub fn notes_want(&mut self, now: f64, api: &str) { if self.notes.is_none() && now - self.notes_at > 30_000.0 { self.notes_at = now; self.get("InpNotes", format!("{api}/api/acct-notes")); } }
    fn saved(&self, k: &str) -> String { self.notes.as_ref().and_then(|n| n.get(k)).map(|v| js_str(&v["text"])).unwrap_or_default() }
    /// 2521 acctNoteSync
    pub fn note_sync(&mut self, k: &str) {
        let loaded = self.notes.is_some();
        if self.ta.0 != k || self.ta.1 != loaded { self.ta = (k.into(), loaded, self.drafts.get(k).cloned().unwrap_or_else(|| self.saved(k))); }
    }
    /// 2510 acctNoteStatus → (글 · 경고색 · 칸 막힘 · 저장 막힘)
    pub fn note_status(&self) -> (String, bool, bool, bool) {
        let k = &self.ta.0;
        let dirty = self.ta.2 != self.saved(k);
        let at = self.notes.as_ref().and_then(|n| n.get(k)).and_then(|v| v["at"].as_f64()).filter(|a| *a != 0.0);
        let t = if self.notes.is_none() { "서버 메모를 불러오지 못했습니다 — 잠시 뒤 다시 시도합니다".into() } else if self.busy == "saving" { "저장 중…".into() }
                else if self.busy == "fail" { "저장 실패 — 저장을 다시 눌러 주세요".into() } else if dirty { "저장 안 됨".into() }
                else if let Some(a) = at { format!("저장됨 · {} {}", crate::acc::md(a), crate::acc::hm(a)) } else { "아직 메모 없음".into() };
        (t, dirty || self.busy == "fail", self.notes.is_none(), self.notes.is_none() || self.busy == "saving" || !dirty)
    }
    /// 2545 input
    pub fn note_input(&mut self, text: String) { self.drafts.insert(self.ta.0.clone(), text.clone()); self.ta.2 = text; if self.busy == "fail" { self.busy = ""; } }
    /// 2531 acctNoteSave
    pub fn note_save(&mut self, api: &str) {
        if self.notes.is_none() || self.busy == "saving" { return; }
        let (k, text) = (self.ta.0.clone(), self.ta.2.clone());
        self.busy = "saving";
        self.save_k = (k.clone(), text.clone());
        self.post("InpNoteSave", &format!("{api}/api/acct-notes"), Some(json!({"date": k, "text": text})));
    }

    // ── 오답노트 ──
    pub fn wrong_load(&mut self, now: f64, api: &str) { self.wrong_at = now; self.get("InpWrong", format!("{api}/api/acct-wrong")); }
    /// 2554 acctWrongRender 의 알림 글
    fn wrong_render(&mut self) { self.wst = match &self.wrong { None => "오답노트를 불러오지 못했습니다 — 잠시 뒤 다시 시도합니다".into(), Some(w) if w.is_empty() => "아직 쌓인 오답이 없습니다.".into(), _ => String::new() }; }
    /// 2575 acctWrongAdd -- day = 고른 날(없으면 오늘)
    pub fn wrong_add(&mut self, day: &str, api: &str) {
        let text = self.win.trim().to_string();
        if text.is_empty() || self.wrong.is_none() || self.wbusy { return; }
        self.wbusy = true;
        let b = json!({"date": day, "text": text, "tag": self.wtag});
        self.wpost = Some(b.clone());
        self.post("InpWrongPost", &format!("{api}/api/acct-wrong"), Some(b));
    }
    /// 2593 지우기
    pub fn wrong_del(&mut self, id: f64, api: &str) {
        if self.wbusy { return; }
        self.wbusy = true;
        let b = json!({"del": if id.fract() == 0.0 && id.abs() < 9e15 { json!(id as i64) } else { json!(id) }}); // JSON.stringify(Number) 와 같은 글
        self.wpost = Some(b.clone());
        self.post("InpWrongPost", &format!("{api}/api/acct-wrong"), Some(b));
    }

    /// 응답(web.rs on_get "Inp…") -- 쓰기(Post) 응답 = {"s": 상태, "b": 글} · 끊김 = None
    pub fn on_get(&mut self, kind: &str, body: Option<&str>, now: f64, api: &str) {
        let j = body.and_then(|b| serde_json::from_str::<Value>(b).ok());
        let post_ok = || j.as_ref().filter(|w| w["s"].as_f64().is_some_and(|s| (200.0..300.0).contains(&s))).and_then(|w| serde_json::from_str::<Value>(w["b"].as_str()?).ok());
        match kind {
            "InpNc" => {
                match j { Some(v) => self.nc = Some(v), None => self.nc_at = now - 300_000.0 + 60_000.0 }
                if std::mem::take(&mut self.seen_pending) { self.seen = now; self.store("ncSeenAt", js_num(&json!(now))); } // 12321 열고 받은 뒤 «본 시각»
            }
            "InpNotes" => { // 2501: 응답이 오면(ok 아니어도) 오답노트도 같이 -- ponytail: 접착이 끊김과 ok 아님을 둘 다 None 으로 줘서 끊김에도 오답노트를 묻는다(원본은 안 묻는다)
                if let Some(v) = j { self.notes = Some(v["notes"].as_object().cloned().unwrap_or_default()); }
                if self.wrong.is_none() { self.wrong_load(now, api); }
            }
            "InpNoteSave" => {
                let (k, text) = std::mem::take(&mut self.save_k);
                match post_ok() {
                    Some(r) => {
                        let n = self.notes.get_or_insert_with(Map::new);
                        if !text.trim().is_empty() { n.insert(k.clone(), json!({"text": text, "at": r["at"]})); } else { n.remove(&k); }
                        self.drafts.remove(&k);
                        self.busy = "";
                    }
                    None => self.busy = "fail",
                }
            }
            "InpWrong" => if let Some(v) = j { self.wrong = Some(v["rows"].as_array().cloned().unwrap_or_default()); self.wrong_render(); },
            "InpWrongPost" => {
                self.wbusy = false;
                let b = self.wpost.take().unwrap_or(Value::Null);
                match post_ok() {
                    Some(r) => {
                        let w = self.wrong.get_or_insert_with(Vec::new);
                        if b.get("del").is_some() { w.retain(|x| x["id"].as_f64() != b["del"].as_f64()); } else { w.push(r); self.win.clear(); }
                        self.wrong_render();
                    }
                    None => self.wst = "저장 실패 — 다시 눌러 주세요".into(),
                }
            }
            "InpPushCfg" | "InpPushDev" => self.push_resp(kind, body, api),
            _ => self.push_resp(kind, body, api),
        }
    }
}

// ── 작은 도우미 ──
fn js_str(v: &Value) -> String { match v { Value::String(s) => s.clone(), Value::Null => String::new(), o => o.to_string() } }
fn js_num(v: &Value) -> String { match v.as_f64() { Some(x) if x.fract() == 0.0 => format!("{}", x as i64), Some(x) => x.to_string(), None => js_str(v) } }
fn tail12(s: &str) -> String { let c: Vec<char> = s.chars().collect(); c[c.len().saturating_sub(12)..].iter().collect() }
/// "YYYY-MM-DD" → 그날 00:00 UTC(ms)
fn date_ms(s: &str) -> f64 {
    let p = |a: usize, b: usize| s.get(a..b).and_then(|x| x.parse::<i64>().ok());
    match (p(0, 4), p(5, 7), p(8, 10)) { (Some(y), Some(m), Some(d)) => days_from_civil(y, m, d) as f64 * 86_400_000.0, _ => f64::NAN }
}
/// 보는 사람 시계(getTimezoneOffset = tz 분) 의 날짜 번호
fn local_day(ms: f64, tz: f64) -> i64 { ((ms - tz * 60_000.0) / 86_400_000.0).floor() as i64 }
fn local_ymd(ms: f64, tz: f64) -> (i64, i64, i64) { civil_from_days(local_day(ms, tz)) }
fn local_dow(ms: f64, tz: f64) -> usize { (local_day(ms, tz) + 4).rem_euclid(7) as usize }
fn civil_y(ms: f64, tz: f64) -> i64 { local_ymd(ms, tz).0 }
/// 12251 ncDaysUntil -- ponytail: 서머타임 없는 시계(고정 tz)로 본다
fn days_until(ds: &str, now: f64, tz: f64) -> i64 { let d = date_ms(ds); if d.is_nan() { return i64::MIN / 2; } local_day(d, tz) - local_day(now, tz) }
/// Date.parse(ISO · 끝 Z 또는 ±hh:mm · 없으면 UTC 로 봄) -- ponytail: 시간대 없는 ISO 시각은 원본(지역 시각)과 다르다
fn parse_iso(s: &str) -> Option<f64> {
    let d = date_ms(s);
    if d.is_nan() { return None; }
    let t = s.get(11..)?;
    let p = |a: usize, b: usize| t.get(a..b).and_then(|x| x.parse::<f64>().ok());
    let (h, mi, sec) = (p(0, 2)?, p(3, 5)?, p(6, 8).unwrap_or(0.0));
    let frac = t.get(8..).filter(|x| x.starts_with('.')).map(|x| x[1..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>()).filter(|x| !x.is_empty()).map(|x| format!("0.{x}").parse::<f64>().unwrap()).unwrap_or(0.0);
    let off = t.rfind(['+', '-']).filter(|&i| i >= 8).and_then(|i| { let sg = if &t[i..i + 1] == "-" { -1.0 } else { 1.0 }; let q = &t[i + 1..]; Some(sg * (q.get(0..2)?.parse::<f64>().ok()? * 60.0 + q.get(3..5).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0))) }).unwrap_or(0.0);
    Some(d + ((h * 60.0 + mi - off) * 60.0 + sec + frac) * 1000.0)
}

// ── 페이지(thread_local) ──
thread_local! { static ST: RefCell<St> = RefCell::new(St::new()); }
pub fn with<R>(f: impl FnOnce(&mut St) -> R) -> R { ST.with(|s| f(&mut s.borrow_mut())) }
/// ovl.rs·fp.rs: 이 선을 그리나(mcLine)
pub fn line_on(k: &str) -> bool { ST.with(|s| s.borrow().on(k)) }
/// 시험: Object.assign(mcLine, v)
pub fn set_lines(v: &Value) { with(|s| { s.line = line_default(); if let Some(m) = v.as_object() { for (k, x) in m { s.line[k] = x.clone(); } } }); }
pub fn take_out() -> Vec<Value> { with(|s| std::mem::take(&mut s.out)) }
pub fn light() -> bool { ST.with(|s| s.borrow().light) }
/// 오답노트 탭 숫자(받기 전 = 빈칸)
pub fn wrong_n() -> Option<String> { ST.with(|s| s.borrow().wrong.as_ref().map(|w| w.len().to_string())) }

// ── 그리기·누르기(혼자 뜨는 풋프린트 페이지 맨 위 줄 오른쪽 · 계좌 카드 메모·오답노트) ──
use crate::mt::Measure;
const BH: f64 = 32.0; // .push-toggle · 코인 탭 줄 높이
#[allow(clippy::too_many_arguments)]
fn txt(v: &mut Vec<It>, x: f64, y: f64, s: &str, z: f64, wt: u16, c: Col, a: f64) { v.push(It::T { x, y, s: s.into(), size: z, wt, mono: false, ls: 0.0, c, a, k: false }); }
#[allow(clippy::too_many_arguments)]
fn bx(v: &mut Vec<It>, x: f64, y: f64, w: f64, h: f64, c: Col, a: f64, rad: f64) { v.push(It::B { x, y, w, h, c, a, rad, k: false }); }
#[allow(clippy::too_many_arguments)]
fn ol(v: &mut Vec<It>, x: f64, y: f64, w: f64, h: f64, c: Col, a: f64, rad: f64) { v.push(It::O { x, y, w, h, lw: 1.0, c, a, rad, k: false }); }
/// 테마·알림 단추(.push-toggle · 안쪽 7 12 · 테 1 · 간격 6): 선 아이콘 14(.ptg-icon · viewBox 24 · 선 2) + 글 -- 폭 = 글 + 46 · 아이콘 x+13 y+9 · 글 x+33 (원본 1920 실측 66)
fn ipill(v: &mut Vec<It>, m: Measure, x: f64, y: f64, s: &str, on: bool, bell: bool) -> f64 {
    let w = m(s, 11.0, 700, false) + 46.0;
    bx(v, x, y, w, BH, Col::White, if on { 0.1 } else { 0.035 }, 999.0);
    ol(v, x, y, w, BH, if on { Col::Accent } else { Col::Line }, if on { 0.5 } else { 1.0 }, 999.0);
    let c = if on { Col::Text } else { Col::Muted };
    let arc = |cx: f64, cy: f64, r: f64, a0: f64, a1: f64| (0..=12).map(|k| { let a = (a0 + (a1 - a0) * k as f64 / 12.0).to_radians(); [cx + r * a.cos(), cy + r * a.sin()] }).collect::<Vec<_>>();
    let bez = |a: [f64; 2], b: [f64; 2], c2: [f64; 2], d: [f64; 2]| (1..=8).map(|k| { let t = k as f64 / 8.0; let u = 1.0 - t;
        [u * u * u * a[0] + 3.0 * u * u * t * b[0] + 3.0 * u * t * t * c2[0] + t * t * t * d[0], u * u * u * a[1] + 3.0 * u * u * t * b[1] + 3.0 * u * t * t * c2[1] + t * t * t * d[1]] }).collect::<Vec<_>>();
    let mut els = vec![];
    if bell { // M6 9.5a6 6 0 0 1 12 0c0 4.6 1.6 6.4 2.4 7.2H3.6C4.4 15.9 6 14.1 6 9.5Z · M10 20a2.2 2.2 0 0 0 4 0
        let mut b = arc(12.0, 9.5, 6.0, 180.0, 360.0);
        b.extend(bez([18.0, 9.5], [18.0, 14.1], [19.6, 15.9], [20.4, 16.7]));
        b.push([3.6, 16.7]);
        b.extend(bez([3.6, 16.7], [4.4, 15.9], [6.0, 14.1], [6.0, 9.5]));
        let h = (2.2f64 * 2.2 - 4.0).sqrt();
        let a0 = (h / 2.2).asin().to_degrees(); // 작은 호(아래로 처짐) -- 가운데 (12, 20 − h)
        els.push(crate::mt::El::Path { segs: vec![b, arc(12.0, 20.0 - h, 2.2, 180.0 - a0, a0)], c, a: 1.0, sw: 2.0, dash: None, ns: false });
    } else { // 원 r 8.5 + 오른쪽 반 칠(M12 3.5a8.5 8.5 0 0 1 0 17Z) -- 칠 = 촘촘한 세로선
        els.push(crate::mt::El::Path { segs: vec![arc(12.0, 12.0, 8.5, 0.0, 360.0)], c, a: 1.0, sw: 2.0, dash: None, ns: false });
        for k in 0..=17 { let xx = 12.0 + k as f64 * 0.5; let hh = (8.5f64 * 8.5 - (xx - 12.0).powi(2)).max(0.0).sqrt(); els.push(crate::mt::El::Line { p: [xx, 12.0 - hh, xx, 12.0 + hh], c, a: 1.0, sw: 0.6, dash: None, ns: false }); }
    }
    v.push(It::S { x: x + 13.0, y: y + 9.0, w: 14.0, h: 14.0, vb: [24.0, 24.0], meet: true, a: 1.0, k: false, els });
    txt(v, x + 33.0, y + 10.5, s, 11.0, 700, c, 1.0);
    w
}
type Chip = (u8, &'static str, &'static str, bool, Option<(Col, bool)>);

/// 한 장의 그림 + 누르기 자리 + 상자(이 안의 누르기·휠은 차트가 안 받는다) -- x1 = 오른쪽 끝 · y = 줄 위 · sw = 화면 폭
pub struct Out { pub items: Vec<It>, pub pops: Vec<It>, pub hits: Vec<([f64; 4], Hit)>, pub boxes: Vec<[f64; 4]>, /** 선택 창 검색 칸 자리(열렸을 때) */ pub search: Option<[f64; 4]>,
                 /** 지표 값 글 칸(자리, 칩, 칸 차례) */ pub fields: Vec<([f64; 4], &'static str, usize)> }
pub fn build(s: &St, x1: f64, y: f64, sw: f64, now: f64, tz: f64, m: Measure) -> Out {
    let mut o = Out { items: vec![], pops: vec![], hits: vec![], boxes: vec![], search: None, fields: vec![] };
    let (more_x, row_x) = top_row(&mut o, s, x1, y, now, tz, m);
    let (ind_x, iw, iy) = ind_btn(&mut o, s, row_x, y, m);
    if s.ind { ind_pop(&mut o, s, ind_x + iw, iy + 34.0 + 8.0, m); }
    let coin = s.coin_at.map(|c| coin_btn(&mut o, s, c, m));
    if s.pop { asset_pop(&mut o, s, more_x, coin, y, sw, m); }
    match s.ind_at { Some(_) => { o.boxes.push([row_x, y - 1.0, x1 - row_x, BH + 2.0]); o.boxes.push([ind_x, iy - 1.0, iw, 34.0]); } None => o.boxes.push([ind_x, iy - 1.0, x1 - ind_x, BH + 2.0]) }
    o
}
/// 맨 위 줄 오른쪽부터: 알림 · 테마 · 전체 ▾ · 코인 칩 → («전체» 단추 왼쪽, 줄 왼쪽 끝 − 14)
///   원본 1920 실측: 알림·다크 66(아이콘 + 글) · 사이 20 · «전체 N ▾» 12px 높이 30(위 +1) · 코인 탭과 사이 8
#[allow(clippy::too_many_arguments)]
fn top_row(o: &mut Out, s: &St, x1: f64, y: f64, now: f64, tz: f64, m: Measure) -> (f64, f64) {
    let v = &mut o.items;
    let mut x = x1;
    let bw = m("알림", 11.0, 700, false) + 46.0;
    x -= bw;
    o.hits.push(([x, y, bw, BH], Hit::Bell));
    ipill(v, m, x, y, "알림", s.nc_open, true);
    if s.dot(now, tz) { bx(v, x + bw - 13.0, y + 4.0, 7.0, 7.0, Col::Bad, 1.0, 3.5); }
    x -= 20.0;
    let th = if s.light { "글래스" } else { "다크" };
    let tw = m(th, 11.0, 700, false) + 46.0;
    x -= tw;
    o.hits.push(([x, y, tw, BH], Hit::Theme));
    ipill(v, m, x, y, th, s.light, false);
    x -= 20.0;
    let more = format!("전체 {} ▾", ASSETS.len());
    let mw = m(&more, 12.0, 700, false) + 26.0;
    let chips = s.chips();
    let cw = chips.iter().map(|a| m(&a.to_uppercase(), 11.0, if *a == s.active { 800 } else { 600 }, false) + 26.0).fold(0f64, f64::max); // 칸 = 제 굵기로 잰 가장 넓은 칸(grid 1fr)
    let trw = 6.0 + chips.len() as f64 * cw;
    if let Some(c) = s.mid_at { x = c + (trw + 8.0 + mw) / 2.0; } // 1단(page.rs Narrow): 코인 탭 + «전체» 묶음 = 맨 위 줄 가운데
    x -= mw;
    o.hits.push(([x, y + 1.0, mw, BH - 2.0], Hit::More));
    let more_x = x;
    bx(v, x, y + 1.0, mw, BH - 2.0, Col::White, if s.pop { 0.1 } else { 0.035 }, 999.0);
    ol(v, x, y + 1.0, mw, BH - 2.0, if s.pop { Col::Accent } else { Col::Line }, if s.pop { 0.5 } else { 1.0 }, 999.0);
    txt(v, x + 13.0, y + 9.0, &more, 12.0, 700, if s.pop { Col::Text } else { Col::Muted }, 1.0);
    x -= 8.0;
    // 코인 칩 = 세그먼트(트랙 안쪽 3 · 칸 = 가장 넓은 칸 등폭 · 켜진 칸 조각)
    x -= trw;
    if s.mid_at.is_none() { crate::head::set_tabs_l(x); }
    bx(v, x, y, trw, BH, Col::White, 0.035, 999.0);
    for (k, a) in chips.iter().enumerate() {
        let (cx, on) = (x + 3.0 + k as f64 * cw, *a == s.active);
        if on { bx(v, cx, y + 3.0, cw, 26.0, Col::White, 0.14, 13.0); }
        let lab = a.to_uppercase();
        let wt = if on { 800 } else { 600 };
        txt(v, cx + (cw - m(&lab, 11.0, wt, false)) / 2.0, y + 9.5, &lab, 11.0, wt, Col::White, if on { 1.0 } else { 0.72 });
        o.hits.push(([cx, y + 3.0, cw, 26.0], Hit::Tab(a)));
    }
    (more_x, x - 14.0)
}
/// 지표 단추(.fp-ind-btn · 바닥 실선 · 켠 개수 알약) -- 한 화면(s.ind_at)은 차트 위 제자리 · 아니면 줄 왼쪽 끝(row_x)에 붙임 → (왼쪽, 폭, 위)
fn ind_btn(o: &mut Out, s: &St, row_x: f64, y: f64, m: Measure) -> (f64, f64, f64) {
    let v = &mut o.items;
    let n = s.count().to_string();
    let lw = m("지표", 12.0, 700, false) + 2.0 * 2.4; // .fp-ind-btn 자간 .2em(2.4px -- 글자마다 뒤에)
    let nb = (m(&n, 11.0, 700, true) + 10.0).max(18.0);
    let iw = 20.0 + 15.0 + 8.0 + lw + 8.0 + nb + 20.0;
    let (ix1, y) = s.ind_at.unwrap_or((row_x, y));
    let x = ix1 - iw;
    o.hits.push(([x, y - 1.0, iw, 34.0], Hit::Ind));
    let ic = if s.ind { Col::Text } else { Col::Muted };
    bx(v, x, y + 32.0, iw, 1.0, if s.ind { Col::Text } else { Col::Line }, 1.0, 0.0);
    v.push(It::S { x: x + 20.0, y: y + 8.5, w: 15.0, h: 15.0, vb: [16.0, 16.0], meet: true, a: 1.0, k: false,
                   els: vec![crate::mt::El::Path { segs: vec![vec![[1.5, 12.5], [5.5, 8.0], [8.5, 10.5], [14.5, 4.0]], vec![[1.5, 14.5], [14.5, 14.5]]], c: ic, a: 1.0, sw: 1.6, dash: None, ns: false }] });
    v.push(It::T { x: x + 43.0, y: y + 10.0, s: "지표".into(), size: 12.0, wt: 700, mono: false, ls: 2.4, c: ic, a: 1.0, k: false });
    bx(v, x + 43.0 + lw + 8.0, y + 7.0, nb, 18.0, Col::Text, 0.12, 999.0);
    v.push(It::T { x: x + 43.0 + lw + 8.0 + (nb - m(&n, 11.0, 700, true)) / 2.0, y: y + 9.5, s: n, size: 11.0, wt: 700, mono: true, ls: 0.0, c: ic, a: 1.0, k: false });
    (x, iw, y)
}
/// 지표 팝업 줄(12-08 사용자 «전통 지표 / 규칙 지표 둘로 나눔 · 전통 지표는 트레이딩뷰처럼 직접 튜닝») -- 줄마다 칩 키
const TRAD: [&[&str]; 3] = [&["ema5", "ema20", "vwma", "smma21", "smma50"], &["bb", "veto", "sma50", "poc", "imb"], &["vwap", "vsess", "wvwap", "zz"]];
const RULE: [&[&str]; 2] = [&["ob", "fvg", "sw1h", "sw30m"], &["orb", "cci", "rsi2", "rdiv"]];
/// 12-14 연구 S 등급(예측 통과 · 우연 검증 통과 -- 매매 근거 아님)
const RES: [&[&str]; 1] = [&["wkrev", "bd5", "btcob"]];
/// 12-14 사용자 «기존에 있던 것들을 연구 통과로 옮겨»: 규칙 지표 중 그 자산에서 엄격 통과한 칩 → 연구 통과 둘째 줄(RULE 에서 빠짐).
///   RSI2 = 기본값 5종목 4h MFE 엄격(docs/experiments/rsi2_mfe_confirm_20261209.md) · SOXL 뉴욕 짧은 범위·30m 스윙·FVG · SPY FVG = 12-08 자산별 튜닝 엄격 칸
///   (chart_indicators_tuned_per_asset_20261208.md · ETH 오더블록 5m 은 12-09 ETF 이후 재검정에서 후보로 내려가 안 옮김).
fn res_moved(asset: &str) -> &'static [&'static str] { match asset { "soxl" => &["rsi2", "orb", "sw30m", "fvg"], "spy" => &["rsi2", "fvg"], _ => &["rsi2"] } }
/// 칩 오른쪽 값 조절 칸 폭 · 값 칸(−·글·+) 폭
const GW: f64 = 24.0;
const FW: [f64; 3] = [24.0, 58.0, 24.0];
fn tune_of(k: &str) -> Option<&'static (&'static str, &'static str, &'static [(&'static str, f64, f64, f64)])> { crate::ovl::TUNE.iter().find(|t| t.0 == k) }
/// 값 글(한 칸 1 = 정수 · 아니면 소수 한 자리)
pub fn tune_fmt(step: f64, v: f64) -> String { if step >= 1.0 { format!("{}", v.round()) } else { format!("{v:.1}") } }
/// 지표 팝업(.fp-ind-pop · 오른쪽 = 단추 오른쪽(right) · 위 py · 안쪽 12 · 묶음 머리 → 줄들 · 칩 높이 26 · 사이 4 · 줄 사이 8)
///   전통 지표 칩 = 켜고 끄기 + 오른쪽 조절 칸(누르면 아래에 값 칸 -- 자산별 · 고친 값은 조절 칸이 강조색) · 규칙 지표 = 켜고 끄기만(값 = 자산별 튜닝값)
fn ind_pop(o: &mut Out, s: &St, right: f64, py: f64, m: Measure) {
    let pv = &mut o.pops;
    let (pr, base) = (crate::ovl::par(&s.active), crate::ovl::par_base(&s.active));
    let chip = |k: &str| CHIPS.iter().find(|c| c.1 == k).unwrap();
    let nm = |c: &Chip| crate::ovl::chip_name(&s.active, c.1, c.2); // 12-08 자산별 길이·tf · 미통과 꼬리(ETH = c.2 그대로)
    let chip_w = |c: &Chip| m(&nm(c), 11.0, 600, false) + 18.0 + if c.4.is_some() { 19.0 } else { 0.0 } + if tune_of(c.1).is_some() { GW } else { 0.0 };
    let rw = |r: &[&str]| r.iter().map(|k| chip_w(chip(k))).sum::<f64>() + 4.0 * (r.len() as f64 - 1.0);
    let heads = [("전통 지표", "누르면 켜고 끄기 · 오른쪽 조절 칸 = 값 바꾸기"), ("규칙 지표", "자산별 튜닝값 고정"), ("연구 통과", "엄격 검정 통과 · 표시용 · 매매 근거 아님")];
    let head_w = |h: &(&str, &str)| m(h.0, 11.0, 700, false) + 8.0 + m(h.1, 11.0, 400, false);
    // 값 칸(열린 칩 하나): 제목 줄 + 칸 줄(이름 · − 값 + · 튜닝값)
    let ed = s.edit.and_then(|k| tune_of(k).map(|t| (k, t.2, crate::ovl::vals(&base, k))));
    let own = |k: &str| crate::ovl::TUNE.iter().position(|t| t.0 == k).is_some_and(|j| pr.own & (1 << j) != 0);
    let def_s = |f: &(&str, f64, f64, f64), v: f64| format!("튜닝값 {}", tune_fmt(f.3, v));
    let ew = ed.as_ref().map_or(0.0, |(k, fs, bv)| {
        let row = fs.iter().zip(bv).map(|(f, v)| m(f.0, 11.0, 400, false) + 8.0 + FW.iter().sum::<f64>() + 4.0 + 8.0 + m(&def_s(f, *v), 11.0, 400, false)).sum::<f64>() + 20.0 * (fs.len() as f64 - 1.0);
        24.0 + row.max(m(&format!("{} 값", nm(chip(k))), 12.0, 700, false) + 16.0 + m("튜닝값으로", 11.0, 600, false) + 20.0)
    });
    const EH: f64 = 76.0;
    // 맨 아래 설명 줄(이 자산에 «*» · «†» 칸이 하나라도 있을 때만 -- ETH 는 없음 · 줄 사이 4)
    let mfe = |k: &&str| crate::ovl::MFE_SLOTS.contains(k);
    let foot: Vec<(&str, &str)> = [(pr.nt.iter().any(|k| !mfe(k)), ("*", "= 시험 미통과(검정 문턱을 못 넘었지만 튜닝값으로 표시)")),
                                   (pr.nt.iter().any(mfe), (crate::ovl::MFE_MARK, "= 수익 bp 시험은 미통과 · 4시간 최대 이익(MFE) 기준 5종목 견고 · 전진 기록으로 검증 중"))]
        .into_iter().filter(|q| q.0).map(|q| q.1).collect();
    let mv = res_moved(&s.active);
    let trad: Vec<Vec<&str>> = TRAD.iter().map(|r| r.to_vec()).collect();
    let rule: Vec<Vec<&str>> = RULE.iter().map(|r| r.iter().copied().filter(|k| !mv.contains(k)).collect::<Vec<_>>()).filter(|r| !r.is_empty()).collect();
    let res: Vec<Vec<&str>> = vec![RES[0].to_vec(), mv.to_vec()];
    let pw = 24.0 + trad.iter().chain(rule.iter()).chain(res.iter()).map(|r| rw(r)).chain(heads.iter().map(head_w)).chain(foot.iter().map(head_w)).fold(ew, f64::max);
    let ph = 12.0 + (14.0 + 8.0) + trad.len() as f64 * 34.0 + if ed.is_some() { EH + 8.0 } else { 0.0 } + 2.0 * (4.0 + 1.0 + 12.0 + (14.0 + 8.0)) + (rule.len() + res.len()) as f64 * 34.0 - 8.0
        + if foot.is_empty() { 0.0 } else { 8.0 + 18.0 * foot.len() as f64 - 4.0 } + 12.0;
    let px = (right - pw).max(8.0);
    bx(pv, px, py, pw, ph, Col::Rgb(0x23, 0x28, 0x31), 1.0, 12.0);
    ol(pv, px, py, pw, ph, Col::Line, 1.0, 12.0);
    let mut cy = py + 12.0;
    for (sec, rows) in [&trad, &rule, &res].into_iter().enumerate() {
        if sec >= 1 { bx(pv, px + 12.0, cy + 4.0, pw - 24.0, 1.0, Col::Line, 1.0, 0.0); cy += 4.0 + 1.0 + 12.0; } // 칸막이(위 줄 아래 12 · 선 · 12)
        let h = heads[sec];
        txt(pv, px + 12.0, cy, h.0, 11.0, 700, Col::Text, 1.0);
        txt(pv, px + 12.0 + m(h.0, 11.0, 700, false) + 8.0, cy, h.1, 11.0, 400, Col::Muted, 1.0);
        cy += 14.0 + 8.0;
        for r in rows {
            let mut cx = px + 12.0;
            for k in r.iter() {
                let c = chip(k);
                let (w, on, dis) = (chip_w(c), s.on(c.1), s.disabled(c.1));
                let a = if dis { 0.4 } else { 1.0 };
                if on { bx(pv, cx, cy, w, 26.0, Col::Text, 0.07 * a, 999.0); }
                ol(pv, cx, cy, w, 26.0, if on { Col::Text } else { Col::Line }, if on { 0.22 * a } else { a }, 999.0);
                let mut tx = cx + 9.0;
                if let Some((sc, dash)) = c.4 {
                    let ka = if on { 1.0 } else { 0.35 } * a;
                    if dash { for q in 0..2 { bx(pv, tx + q as f64 * 7.0, cy + 12.0, 4.0, 2.0, sc, ka, 0.0); } } else { bx(pv, tx, cy + 11.5, 14.0, 3.0, sc, ka, 2.0); }
                    tx += 19.0;
                }
                txt(pv, tx, cy + 7.0, &nm(c), 11.0, 600, if on { Col::Text } else { Col::Muted }, a);
                if tune_of(c.1).is_some() {
                    // 조절 칸: 칸막이 + 슬라이더 두 줄(손잡이) -- 열림·고친 값 = 강조색
                    let gx = cx + w - GW;
                    let (open, mine) = (s.edit == Some(c.1), own(c.1));
                    if open { bx(pv, gx, cy, GW, 26.0, Col::Accent, 0.16, 13.0); }
                    bx(pv, gx, cy + 6.0, 1.0, 14.0, Col::Line, 1.0, 0.0);
                    let ic = if open || mine { Col::Accent } else { Col::Muted };
                    for (ly, kx) in [(cy + 10.0, gx + 9.0), (cy + 16.0, gx + 14.0)] { bx(pv, gx + 6.0, ly, 12.0, 1.4, ic, 0.9, 0.0); bx(pv, kx - 2.0, ly - 1.8, 5.0, 5.0, ic, 1.0, 2.5); }
                    o.hits.push(([gx, cy, GW, 26.0], Hit::Gear(c.1)));
                    o.hits.push(([cx, cy, w - GW, 26.0], Hit::Chip(c.1)));
                } else { o.hits.push(([cx, cy, w, 26.0], Hit::Chip(c.1))); }
                cx += w + 4.0;
            }
            cy += 26.0 + 8.0;
        }
        // 값 칸(전통 지표 줄 아래)
        if let (0, Some((k, fs, bv))) = (sec, &ed) {
            let (ex, ey, ewd) = (px + 12.0, cy, pw - 24.0);
            bx(pv, ex, ey, ewd, EH, Col::White, 0.035, 10.0);
            ol(pv, ex, ey, ewd, EH, Col::Accent, 0.35, 10.0);
            txt(pv, ex + 12.0, ey + 11.0, &format!("{} 값", nm(chip(k))), 12.0, 700, Col::Text, 1.0);
            txt(pv, ex + 12.0 + m(&format!("{} 값", nm(chip(k))), 12.0, 700, false) + 10.0, ey + 12.0, &s.active.to_uppercase(), 11.0, 600, Col::Muted, 1.0);
            if own(k) {
                let rw2 = m("튜닝값으로", 11.0, 600, false) + 20.0;
                let rx = ex + ewd - 10.0 - rw2;
                ol(pv, rx, ey + 7.0, rw2, 22.0, Col::Line, 1.0, 999.0);
                txt(pv, rx + 10.0, ey + 11.5, "튜닝값으로", 11.0, 600, Col::Text, 1.0);
                o.hits.push(([rx, ey + 7.0, rw2, 22.0], Hit::Reset(k)));
            }
            let cur = crate::ovl::vals(&pr, k);
            let mut fx = ex + 12.0;
            let fy = ey + 38.0;
            for (j, (f, v)) in fs.iter().zip(bv).enumerate() {
                txt(pv, fx, fy + 7.5, f.0, 11.0, 400, Col::Muted, 1.0);
                fx += m(f.0, 11.0, 400, false) + 8.0;
                for (q, d) in [(0usize, -1i8), (2, 1)] {
                    let bxx = fx + FW[..q].iter().sum::<f64>() + if q == 2 { 4.0 } else { 0.0 };
                    let at_end = if d < 0 { cur[j] <= f.1 } else { cur[j] >= f.2 };
                    bx(pv, bxx, fy, FW[q], 28.0, Col::White, 0.05, 6.0);
                    txt(pv, bxx + 7.5, fy + 5.5, if d < 0 { "−" } else { "+" }, 13.0, 700, Col::Text, if at_end { 0.3 } else { 0.9 });
                    o.hits.push(([bxx, fy, FW[q], 28.0], Hit::Step(k, j, d)));
                }
                let vx = fx + FW[0] + 2.0;
                bx(pv, vx, fy, FW[1], 28.0, Col::Rgb(22, 26, 34), 1.0, 6.0);
                ol(pv, vx, fy, FW[1], 28.0, if cur[j] != *v { Col::Accent } else { Col::Line }, if cur[j] != *v { 0.7 } else { 1.0 }, 6.0);
                o.fields.push(([vx, fy, FW[1], 28.0], k, j));
                fx += FW.iter().sum::<f64>() + 4.0 + 8.0;
                let ds = def_s(f, *v);
                txt(pv, fx, fy + 7.5, &ds, 11.0, 400, Col::Muted, 0.8);
                fx += m(&ds, 11.0, 400, false) + 20.0;
            }
            cy += EH + 8.0;
        }
    }
    for (k, f) in foot.iter().enumerate() {
        let y = cy + 18.0 * k as f64;
        txt(pv, px + 12.0, y, f.0, 11.0, 700, Col::Text, 1.0);
        txt(pv, px + 12.0 + m(f.0, 11.0, 700, false) + 8.0, y, f.1, 11.0, 400, Col::Muted, 1.0);
    }
    o.hits.push(([px, py, pw, ph], Hit::IndIn));
    o.boxes.push([px, py, pw, ph]);
}
/// 전체화면 코인 이름(.fp-coin-btn · 높이 34 · 안쪽 8|14 · 글 15px 800 등폭 자간 .14em · 사이 8 · 화살표 11 · 열리면 뒤집힘) -- 폭 = 41 + 글 → 선택 창 왼쪽 아래
fn coin_btn(o: &mut Out, s: &St, [cx, cy]: [f64; 2], m: Measure) -> [f64; 2] {
    let sym = s.active.to_uppercase();
    let w = 8.0 + m(&sym, 15.0, 800, true) + 2.1 * sym.chars().count() as f64 + 8.0 + 11.0 + 14.0;
    o.items.push(It::T { x: cx + 8.0, y: cy + 7.0, s: sym, size: 15.0, wt: 800, mono: true, ls: 2.1, c: Col::Text, a: 1.0, k: false });
    let (a, b) = if s.pop { (7.5, 4.0) } else { (4.5, 8.0) };
    o.items.push(It::S { x: cx + w - 14.0 - 11.0, y: cy + 11.5, w: 11.0, h: 11.0, vb: [12.0, 12.0], meet: true, a: 1.0, k: false,
                         els: vec![crate::mt::El::Path { segs: vec![vec![[2.5, a], [6.0, b], [9.5, a]]], c: if s.pop { Col::Text } else { Col::Muted }, a: 1.0, sw: 1.8, dash: None, ns: false }] });
    o.hits.push(([cx, cy, w, 34.0], Hit::Coin));
    o.boxes.push([cx, cy, w, 34.0]);
    [cx, cy + 34.0]
}
/// 코인·주식 선택 창(#assetPop · 폭 min(540, 창 − 16) · «전체» 단추 아래 8 · 왼쪽 = 단추 왼쪽, 화면 안으로 · 전체화면 = 코인 이름 아래)
/// 선택 창(3084·3159 .asset-pop: 안쪽 12 · 둥근 14 · 바탕 --pop-bg · 테 선) = 검색 칸(.asset-search 높이 34 · 둥근 10 · 바탕 --bg · 13px) →
///   묶음(.asset-grp 위 12 · 10px 700 자간 .14em · 아래 6) · 4칸 격자(사이 6) · 칸(.asset-cell 높이 38 · 둥근 10 · 바탕 글색 7% · 고른 칸 = 글색 채움 + 바탕색 글 · 이름 12px 700 안쪽
///   없으면 «찾는 코인·주식이 없습니다.» · 전체화면 = 단축키 줄(.asset-pop-keys 위 10 · 선 · 안쪽 8 · 11px 600)
#[allow(clippy::too_many_arguments)]
fn asset_pop(o: &mut Out, s: &St, more_x: f64, coin: Option<[f64; 2]>, y0: f64, sw: f64, m: Measure) {
    let pv = &mut o.pops;
    let w = 540f64.min(sw - 16.0);
    let px = coin.map_or(8f64.max(more_x.min(sw - w - 8.0)), |c| c[0]);
    let py = coin.map_or(y0 + BH + 8.0, |c| c[1] + 8.0);
    let groups = s.pop_groups();
    let cols = 4.0;
    let cwid = (w - 24.0 - 6.0 * (cols - 1.0)) / cols;
    let rows = |n: usize| (n as f64 / cols).ceil();
    let mut h = 12.0 + 34.0;
    for g in &groups { h += 12.0 + 12.0 + 6.0 + rows(g.1.len()) * 38.0 + (rows(g.1.len()) - 1.0).max(0.0) * 6.0; }
    if groups.is_empty() { h += 34.0; }
    if coin.is_some() { h += 10.0 + 1.0 + 8.0 + 17.0; }
    h += 12.0;
    let pop_bg = if s.light { Col::Rgb(0xf7, 0xf9, 0xfd) } else { Col::Rgb(0x1b, 0x21, 0x2b) };
    bx(pv, px, py, w, h, pop_bg, 1.0, 14.0);
    ol(pv, px, py, w, h, Col::Line, 1.0, 14.0);
    let sr = [px + 12.0, py + 12.0, w - 24.0, 34.0];
    bx(pv, sr[0], sr[1], sr[2], sr[3], if s.light { Col::Rgb(0xdf, 0xe4, 0xee) } else { Col::Rgb(22, 26, 34) }, 1.0, 10.0);
    ol(pv, sr[0], sr[1], sr[2], sr[3], Col::Line, 1.0, 10.0);
    if s.q.is_empty() { txt(pv, sr[0] + 12.0, sr[1] + 10.0, "코인·주식 검색 (예: qqq, soxl)", 13.0, 400, Col::Muted, 0.8); }
    o.search = Some(sr);
    let mut gy = py + 12.0 + 34.0;
    for (name, list) in &groups {
        gy += 12.0;
        pv.push(It::T { x: px + 16.0, y: gy, s: (*name).into(), size: 10.0, wt: 700, mono: false, ls: 1.4, c: Col::Muted, a: 1.0, k: false });
        gy += 12.0 + 6.0;
        for (k, a) in list.iter().enumerate() {
            let (cx, cy) = (px + 12.0 + (k as f64 % cols) * (cwid + 6.0), gy + (k as f64 / cols).floor() * 44.0);
            let on = *a == s.active;
            bx(pv, cx, cy, cwid, 38.0, Col::Text, if on { 1.0 } else { 0.07 }, 10.0);
            txt(pv, cx + 10.0, cy + 12.5, &a.to_uppercase(), 12.0, 700, if on { Col::OnFill } else { Col::Text }, 1.0);
            let pin = s.pinned(a);
            txt(pv, cx + cwid - 32.0 + 10.0, cy + 12.5, "★", 12.0, 700, if pin { Col::Amber } else if on { Col::OnFill } else { Col::Muted }, if pin { 1.0 } else { 0.45 });
            o.hits.push(([cx + cwid - 32.0, cy, 32.0, 38.0], Hit::Pin(a)));
            o.hits.push(([cx, cy, cwid - 32.0, 38.0], Hit::Pick(a)));
        }
        gy += rows(list.len()) * 44.0 - 6.0;
    }
    if groups.is_empty() { txt(pv, px + 16.0, gy + 12.0, "찾는 코인·주식이 없습니다.", 12.0, 400, Col::Muted, 1.0); gy += 34.0; }
    if coin.is_some() {
        gy += 10.0;
        bx(pv, px + 16.0, gy, w - 32.0, 1.0, Col::Line, 1.0, 0.0);
        gy += 9.0;
        let mut kx = px + 16.0;
        for k in ["[", "]"] { ol(pv, kx, gy, 15.0, 17.0, Col::Line, 1.0, 4.0); txt(pv, kx + 4.5, gy + 3.5, k, 10.0, 700, Col::Muted, 1.0); kx += 19.0; }
        txt(pv, kx + 2.0, gy + 3.0, "이전·다음 · 이름 입력 후", 11.0, 600, Col::Muted, 1.0);
        let ex = kx + 2.0 + m("이전·다음 · 이름 입력 후", 11.0, 600, false) + 5.0;
        let ew = m("Enter", 10.0, 700, true) + 10.0;
        ol(pv, ex, gy, ew, 17.0, Col::Line, 1.0, 4.0);
        pv.push(It::T { x: ex + 5.0, y: gy + 3.5, s: "Enter".into(), size: 10.0, wt: 700, mono: true, ls: 0.0, c: Col::Muted, a: 1.0, k: false });
        txt(pv, ex + ew + 5.0, gy + 3.0, "· 전체화면 그대로", 11.0, 600, Col::Muted, 1.0);
    }
    o.hits.push((sr, Hit::PopIn));
    o.hits.push(([px, py, w, h], Hit::PopIn));
    o.boxes.push([px, py, w, h]);
}

/// 누르기 하나 → 상태(원본 처리기) · 코인을 바꾸면 Some(코인)
pub fn press(s: &mut St, h: Option<Hit>, now: f64, api: &str) -> Option<&'static str> {
    // 바깥 누르기 = 팝업 닫기(6711 · 1826) -- 팝업 안·제 단추는 아님
    if s.ind && !matches!(h, Some(Hit::Ind | Hit::Chip(_) | Hit::Gear(_) | Hit::Step(..) | Hit::Reset(_) | Hit::IndIn)) { s.ind = false; s.edit = None; }
    if s.pop && !matches!(h, Some(Hit::More | Hit::Coin | Hit::Pick(_) | Hit::Pin(_) | Hit::PopIn)) { s.pop = false; }
    match h? {
        Hit::Ind => s.ind = !s.ind,
        Hit::Chip(k) => s.toggle(k),
        Hit::Gear(k) => { s.edit = if s.edit == Some(k) { None } else { Some(k) }; s.tt.clear(); }
        Hit::Step(k, j, d) => { let st = tune_of(k).map_or(1.0, |t| t.2[j].3); let v = crate::ovl::vals(&crate::ovl::par(&s.active), k)[j] + d as f64 * st; s.tune_set(k, j, v); s.tt.remove(&(k, j)); }
        Hit::Reset(k) => { s.tune_reset(k); s.tt.clear(); }
        Hit::IndIn => {}
        Hit::More | Hit::Coin => { s.pop = !s.pop; if s.pop { s.q.clear(); s.q_focus = true; } } // 1805 열 때 검색 비움 · 초점(마우스 기기)
        Hit::PopIn => {}
        Hit::Pin(a) => s.pin(a),
        Hit::Pick(a) => { s.pop = false; if s.pick(a) { return Some(a); } }
        Hit::Tab(a) => if s.pick(a) { return Some(a); },
        Hit::Theme => s.theme(),
        Hit::Bell => s.nc_open(now, api),
    }
    None
}

/// 1854 setActiveSnapshotAsset 의 rtui 몫: 받은 것·소켓·창 이동·겹침 받기를 새 코인으로(창 봉 수·tf 는 그대로)
pub fn switch(ch: &mut crate::Chart, a: &str) {
    let Some((sym, dp, unit)) = crate::asset_cfg(a) else { return };
    let f = &ch.feed;
    let urls = crate::feed::Urls { api: f.urls.api.clone(), trade_ws: f.urls.trade_ws.clone(), hub: f.urls.hub.clone() };
    let mut nf = crate::feed::Feed::new(a, sym, f.source, urls, f.week_always);
    nf.out.push(crate::feed::Req::WsClose); // 옛 코인 소켓은 바로 닫는다(2026-09-27 -- 다음 틱까지 열려 있으면 옛 코인 덩이가 새 칸에 얹힌다)
    ch.feed = nf;
    (ch.cfg.dp, ch.cfg.unit) = (dp, unit.into());
    ch.view.reset();
    ch.geo = None;
    crate::ovl::reset();
    if crate::fpd::on() { crate::fpd::set_on(true, crate::fpd::period(), a); }
    ch.feed.dirty = true;
}

pub fn on() -> bool { ST.with(|s| s.borrow().ui) && crate::cur(crate::slot::MAIN) }
/// 혼자 뜨는 풋프린트 페이지에서 켠다(web.rs inp_on) -- 지금 코인 · 서비스워커 등록 → 알림 상태 · 알림 센터 받기
pub fn enable(asset: &str, now: f64, api: &str) {
    with(|s| { s.ui = true; s.active = asset.into(); s.push_op(json!({"op": "reg"})); s.nc_tick(now, api, true); });
}
/// 500ms(web.rs inp_tick) -- 알림 센터 5분
pub fn tick(now: f64, hidden: bool, api: &str) { with(|s| if s.ui && !hidden { s.nc_tick(now, api, false); }); }

fn c32(c: Col, a: f64) -> eframe::egui::Color32 { crate::draw::rgba(c, a) }
fn tone(t: &str) -> eframe::egui::Color32 { match t { "good" => c32(Col::Good, 1.0), "bad" => c32(Col::Bad, 1.0), "warn" => c32(Col::Amber, 1.0), _ => c32(Col::Text, 1.0) } }

/// 맨 위 줄 + 팝업 + 알림 센터(Chart::ui 맨 앞에서 -- 팝업·단추 위 누르기·휠은 지운다: 뒤 차트 끌기·줌이 안 받게)
pub fn ui(ch: &mut crate::Chart, ui: &mut eframe::egui::Ui, now: f64) {
    use eframe::egui::{self, Event, Id, LayerId, Order};
    let p = ui.ctx().layer_painter(LayerId::new(Order::Foreground, Id::unique("rtui_inp")));
    let measure = |s: &str, z: f64, wt: u16, mono: bool| if mono { p.layout_no_wrap(s.to_owned(), crate::draw::mono(z as f32, wt), egui::Color32::WHITE).size().x as f64 } else { crate::draw::measure(&p, s, z, wt) };
    let r = ui.ctx().content_rect();
    let (api, tz) = (ch.feed.urls.api.clone(), ch.cfg.tz_off_min as f64);
    let (o, at) = (ch.origin, ST.with(|s| s.borrow().at));
    let (x1, y) = at.map_or((r.width() as f64 - 8.0, o.y as f64 - crate::tabs::ROW), |a| (o.x as f64 + a[0], o.y as f64 + a[1]));
    with(|s| { s.ind_at = at.map(|a| (o.x as f64 + a[2], o.y as f64 + a[3])); s.mid_at = s.mid.map(|c| o.x as f64 + c); });
    let (out, modal) = ST.with(|s| { let s = s.borrow(); (build(&s, x1, y, r.width() as f64, now, tz, &measure), s.nc_open) });
    with(|s| s.hits = out.hits.clone());
    let within = |b: &[f64; 4], q: egui::Pos2| { let (x, y) = (q.x as f64, q.y as f64); x >= b[0] && x < b[0] + b[2] && y >= b[1] && y < b[1] + b[3] };
    let inside = |q: egui::Pos2| out.boxes.iter().any(|b| within(b, q));
    let hit = |q: egui::Pos2| out.hits.iter().find(|(b, _)| within(b, q)).map(|h| h.1.clone());
    if !modal {
        let (press_at, esc) = ui.input(|i| (if i.pointer.primary_pressed() { i.pointer.interact_pos() } else { None }, i.key_pressed(egui::Key::Escape)));
        if let Some(q) = press_at {
            if let Some(a) = with(|s| press(s, hit(q), now, &api)) { switch(ch, a); }
            ui.ctx().request_repaint();
        }
        if esc { with(|s| { s.ind = false; s.edit = None; s.pop = false; }); }
        // 1813 [ ] = 이전·다음 코인(보이는 탭 = 칩 차례 · 목록에만 있는 코인이면 처음·끝) -- 전체화면에서만 · 주문 확인·초안이 열려 있으면 안 바꾼다
        let br = ui.input(|i| if i.modifiers.ctrl || i.modifiers.alt || i.modifiers.command { 0 } else if i.key_pressed(egui::Key::CloseBracket) { 1 } else if i.key_pressed(egui::Key::OpenBracket) { -1 } else { 0 });
        if br != 0 && !crate::ord::busy() && !ui.ctx().memory(|m| m.focused().is_some()) { // 1814 글 쓰는 칸이면 무시
            let next = with(|s| {
                if s.coin_at.is_none() { return None; }
                let ks = s.chips(); let n = ks.len() as i32;
                if n < 2 { return None; }
                let i = ks.iter().position(|a| *a == s.active).map(|i| i as i32);
                let j = match i { None => if br > 0 { 0 } else { n - 1 }, Some(i) => (i + br + n) % n };
                let a = ks[j as usize];
                s.pick(a).then_some(a)
            });
            if let Some(a) = next { switch(ch, a); ui.ctx().request_repaint(); }
        }
        let hov = ui.input(|i| i.pointer.hover_pos());
        ui.ctx().input_mut(|i| i.events.retain(|e| match e { Event::PointerButton { pos, .. } => !inside(*pos), Event::MouseWheel { .. } => !hov.is_some_and(inside), _ => true }));
        if hov.is_some_and(inside) { crate::shield(ui.ctx()); }
        if hov.is_some_and(|q| hit(q).is_some()) { ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand); }
    }
    // 테마: 토큰(draw::rgba)·바탕
    let lt = light();
    crate::draw::set_light(lt);
    if ch.bg.a() > 0 { ch.bg = if lt { egui::Color32::from_rgb(0xdf, 0xe4, 0xee) } else { egui::Color32::from_rgb(0x1e, 0x22, 0x29) }; } // 투명 = 한 화면(page.rs 가 바탕을 칠한다)
    let all = [-1e5, -1e5, 2e5, 2e5];
    crate::draw::paint(&p, &crate::mt::prims(&out.items, &measure), egui::Pos2::ZERO, all, all, 1.0);
    crate::draw::paint(&p, &crate::mt::prims(&out.pops, &measure), egui::Pos2::ZERO, all, all, 1.0);
    // 검색 칸(#assetSearch): 글 바뀌면 목록을 다시(1823 input) · Enter = 첫 칸 고르기(1824) · 열 때 초점(1808 · 마우스 기기)
    if let Some(sr) = out.search {
        let r = egui::Rect::from_min_size(egui::pos2(sr[0] as f32 + 12.0, sr[1] as f32 + 7.0), egui::vec2(sr[2] as f32 - 24.0, 20.0));
        let (mut q, focus) = with(|s| (s.q.clone(), std::mem::take(&mut s.q_focus)));
        let mut picked = None;
        ui.scope_builder(egui::UiBuilder::new().layer_id(p.layer_id()).max_rect(r), |ui| {
            let te = egui::TextEdit::singleline(&mut q).frame(egui::Frame::NONE).font(crate::draw::fid(13.0, 400)).text_color(c32(Col::Text, 1.0)).desired_width(r.width()).id_salt("rtui_asset_search");
            let resp = ui.add(te);
            if focus { resp.request_focus(); }
            if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) { picked = with(|s| s.pop_groups().first().and_then(|g| g.1.first().copied())); }
        });
        let changed = with(|s| { let c = s.q != q; s.q = q; c });
        if changed { ui.ctx().request_repaint(); }
        if let Some(a) = picked { if with(|s| { s.pop = false; s.pick(a) }) { switch(ch, a); } ui.ctx().request_repaint(); }
    }
    // 지표 값 글 칸: 쓰는 대로 맞으면 바로 반영(트레이딩뷰처럼 미리 보기) · 범위 밖·글자 = 반영 안 함 · 칸을 떠나면 지금 값으로 다시 씀 · Enter = 떠남
    for (fr, k, j) in &out.fields {
        let r = egui::Rect::from_min_size(egui::pos2(fr[0] as f32 + 4.0, fr[1] as f32 + 6.0), egui::vec2(fr[2] as f32 - 8.0, 18.0));
        let Some(f) = tune_of(k).map(|t| t.2[*j]) else { continue };
        let mut t = with(|s| s.tt.get(&(*k, *j)).cloned().unwrap_or_else(|| tune_fmt(f.3, crate::ovl::vals(&crate::ovl::par(&s.active), k)[*j])));
        let mut done = false;
        let mut changed = false;
        ui.scope_builder(egui::UiBuilder::new().layer_id(p.layer_id()).max_rect(r), |ui| {
            let te = egui::TextEdit::singleline(&mut t).frame(egui::Frame::NONE).font(crate::draw::fid(12.0, 600)).text_color(c32(Col::Text, 1.0)).desired_width(r.width())
                .align(egui::Align2::CENTER_CENTER).char_limit(7).id_salt(("rtui_ind_val", *k, *j));
            let resp = ui.add(te);
            changed = resp.changed();
            done = resp.lost_focus();
        });
        if changed { with(|s| { if let Ok(v) = t.trim().parse::<f64>() { if v >= f.1 && v <= f.2 { s.tune_set(k, *j, v); } } s.tt.insert((*k, *j), t.clone()); }); ui.ctx().request_repaint(); }
        if done { with(|s| s.tt.remove(&(*k, *j))); ui.ctx().request_repaint(); }
    }
    if modal { nc_modal(ui.ctx(), now, tz, &api); }
}

/// 알림 센터(<dialog id=notifyCenter> -- egui 모달 · 바깥 누르기·Esc = 닫기)
fn nc_modal(ctx: &eframe::egui::Context, now: f64, tz: f64, api: &str) {
    use eframe::egui::{self, FontFamily, FontId, RichText};
    let f = |z: f32, w: &str| FontId::new(z, FontFamily::Name(w.into()));
    let (vs, main, kinds, recent, res, loaded) = ST.with(|s| {
        let s = s.borrow();
        let d = s.nc.clone().unwrap_or(Value::Null);
        (s.verdicts(now, tz), s.main(), d["kinds"].as_array().cloned().unwrap_or_default(), d["recent"].as_array().cloned().unwrap_or_default(), s.push.result.clone(), s.nc.is_some())
    });
    let mut act: Option<&str> = None;
    let muted = c32(Col::Muted, 1.0);
    // 판 바탕·글자색 = 화면 팔레트(egui 기본 밝은 판이 어두운 화면 위에 떠 초록·회색 글이 대비 2:1 이었다) · 글은 칸 폭에서 접음(오른쪽이 잘렸다)
    let frame = egui::Frame::popup(&ctx.global_style()).fill(c32(Col::ChartBg, 1.0)).stroke(egui::Stroke::new(1.0, c32(Col::HoverLine, 1.0)));
    let r = egui::Modal::new(egui::Id::unique("rtui_nc")).frame(frame).show(ctx, |ui| {
        ui.set_width(600.0);
        ui.style_mut().override_font_id = Some(f(13.0, "w400"));
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
        *ui.visuals_mut() = if crate::draw::light() { egui::Visuals::light() } else { egui::Visuals::dark() }; // 단추·접기도 화면 테마
        ui.visuals_mut().override_text_color = Some(c32(Col::Text, 1.0));
        ui.horizontal(|ui| { ui.label(RichText::new("알림").font(f(18.0, "w800"))); ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| if ui.button("✕").clicked() { act = Some("close"); }); });
        egui::ScrollArea::vertical().max_height(ctx.content_rect().height() * 0.78).show(ui, |ui| {
            ui.label(RichText::new("판정 예정일").font(f(14.0, "w700")));
            ui.label(RichText::new("사전등록한 가설의 판정을 처음 돌려도 되는 날입니다. 그 전엔 결과를 보지 않습니다.").color(muted).font(f(12.0, "w400")));
            if vs.is_empty() { ui.label(RichText::new(if loaded { "예정된 판정이 없습니다." } else { "불러오는 중…" }).color(muted)); }
            for v in &vs {
                let tc = match v[3].as_str() { "due" => c32(Col::Bad, 1.0), "soon" => c32(Col::Amber, 1.0), "done" => muted, _ => c32(Col::Text, 1.0) };
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(&v[0]).font(f(13.0, "w800")).color(tc));
                    ui.label(RichText::new(format!("{}{}", if v[2].is_empty() { String::new() } else { format!("{} ", v[2]) }, v[1])).color(muted));
                    ui.label(RichText::new(&v[4]).font(f(13.0, "w700")));
                    ui.label(RichText::new(&v[5]).color(muted).font(f(11.0, "w400")));
                });
                // 설명·결과 원문은 접어 둔다(판정 이름·날짜만 훑게)
                egui::CollapsingHeader::new(RichText::new("자세히").color(muted).font(f(12.0, "w400"))).id_salt(("rtui_nc_v", &v[4], &v[1])).show(ui, |ui| {
                    ui.label(RichText::new(&v[6]).font(f(12.0, "w400")));
                    if !v[7].is_empty() { ui.label(RichText::new(&v[7]).color(c32(Col::Good, 1.0)).font(f(12.0, "w400"))); }
                });
                ui.add_space(4.0);
            }
            ui.separator();
            ui.label(RichText::new("푸시 알림").font(f(14.0, "w700")));
            let (h, d, l, dis, tn, no_local, no_server) = main;
            ui.label(RichText::new(h).font(f(13.0, "w700")).color(tone(tn)));
            ui.label(RichText::new(d).color(muted));
            if ui.add_enabled(!dis, egui::Button::new(RichText::new(l).font(f(12.0, "w700")))).clicked() { act = Some("toggle"); }
            ui.add_space(6.0);
            ui.label(RichText::new("보내는 것").font(f(12.0, "w700")));
            for k in &kinds { ui.horizontal_wrapped(|ui| { ui.label(RichText::new(js_str(&k["name"])).font(f(12.0, "w700"))); ui.label(RichText::new(js_str(&k["when"])).color(muted).font(f(12.0, "w400"))); }); }
            ui.label(RichText::new("최근 보낸 알림").font(f(12.0, "w700")));
            if recent.is_empty() { ui.label(RichText::new(if loaded { "아직 보낸 알림이 없습니다 — 10월 5일 재배선 뒤부터 여기 남습니다." } else { "불러오는 중…" }).color(muted)); }
            for r in recent.iter().take(12) {
                let at = parse_iso(&js_str(&r["ts"])).map(|t| { let (_, m, d) = local_ymd(t, tz); let mi = ((t - tz * 60_000.0) / 60_000.0).floor() as i64; format!("{m}/{d} {:02}:{:02}", mi.rem_euclid(1440) / 60, mi.rem_euclid(60)) }).unwrap_or_default();
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(at).color(muted).font(crate::draw::mono(11.5, 400)));
                    ui.label(RichText::new(js_str(&r["title"])).font(f(12.0, "w700")).color(if r["tier"] == "t1" { c32(Col::Amber, 1.0) } else { c32(Col::Text, 1.0) }));
                    ui.label(RichText::new(js_str(&r["body"]).split('\n').next().unwrap_or("").to_string()).color(muted).font(f(12.0, "w400")));
                });
            }
            egui::CollapsingHeader::new(RichText::new("진단 · 테스트").font(f(12.0, "w700"))).show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.add_enabled(!no_local, egui::Button::new("이 브라우저에서 바로 띄우기")).clicked() { act = Some("local"); }
                    if ui.add_enabled(!no_server, egui::Button::new("서버에서 보내기")).clicked() { act = Some("test"); }
                });
                if !res.0.is_empty() { ui.label(RichText::new(&res.0).color(tone(res.1)).font(f(12.0, "w400"))); }
            });
        });
    });
    let close = r.should_close() || act == Some("close");
    with(|s| {
        match act { Some("toggle") => s.push_toggle(api), Some("local") => s.push_local(), Some("test") => s.push_test(api), _ => {} }
        if close { s.nc_open = false; }
    });
}

/// 계좌 카드(?card=acc) 메모 칸 · 오답노트 탭 -- o = 카드 상자 왼쪽 위 · has = 계좌를 그렸나 · note = (메모 자리, 날 열쇠) · wr = 오답노트 탭 본문 자리 · day = 고른 날(없으면 오늘)
#[allow(clippy::too_many_arguments)]
pub fn acc_ui(ui: &mut eframe::egui::Ui, o: eframe::egui::Pos2, has: bool, note: Option<([f64; 4], String)>, wr: Option<[f64; 4]>, day: &str, now: f64, api: &str) {
    use eframe::egui::{self, FontFamily, FontId, RichText};
    let ab = |r: [f64; 4]| [r[0] + o.x as f64, r[1] + o.y as f64, r[2], r[3]];
    with(|s| s.rects = if has { (note.as_ref().map(|n| ab(n.0)), wr.map(ab)) } else { (None, None) });
    if !has { return; }
    let f = |z: f32, w: &str| FontId::new(z, FontFamily::Name(w.into()));
    let rc = |r: [f64; 4]| egui::Rect::from_min_size(o + egui::vec2(r[0] as f32, r[1] as f32), egui::vec2(r[2] as f32, r[3] as f32));
    let muted = c32(Col::Muted, 1.0);
    with(|s| s.notes_want(now, api));
    if let Some((r, k)) = note {
        let lab = { let s0 = crate::acc::day0(&k); format!("{}({})", k.get(5..).unwrap_or("").replacen('-', "/", 1), ["일", "월", "화", "수", "목", "금", "토"][(crate::acc::kday(s0) + 4).rem_euclid(7) as usize]) };
        with(|s| s.note_sync(&k));
        let (st, warn, ta_off, save_off) = ST.with(|s| s.borrow().note_status());
        let mut text = ST.with(|s| s.borrow().ta.2.clone());
        let mut save = false;
        ui.scope_builder(egui::UiBuilder::new().max_rect(rc([r[0], r[1], r[2], 28.0])), |ui| {
            ui.style_mut().override_font_id = Some(f(12.5, "w400"));
            ui.horizontal_centered(|ui| {
                ui.label(RichText::new(format!("메모 · {lab}")).font(f(12.5, "w700")).color(c32(Col::Text, 1.0)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add_enabled(!save_off, egui::Button::new(RichText::new("저장").font(f(12.5, "w700"))).min_size(egui::vec2(56.0, 28.0))).clicked() { save = true; }
                    ui.label(RichText::new(st).font(f(11.5, "w400")).color(if warn { c32(Col::Amber, 1.0) } else { muted }));
                });
            });
        });
        let ta = rc([r[0], r[1] + 34.0, r[2], r[3] - 34.0]);
        let resp = ui.put(ta, |ui: &mut egui::Ui| ui.add_enabled(!ta_off, egui::TextEdit::multiline(&mut text).font(f(13.0, "w400")).hint_text("이 날의 복기·메모 -- 저장을 누르면 서버에 남습니다").char_limit(4000).desired_width(ta.width())));
        // 앱: 화면 키보드가 아래 절반을 가린다 → 쓰는 동안 칸(과 그 위 저장 줄)을 화면 위쪽에 붙여 둔다
        if crate::plain() && resp.has_focus() { ui.scroll_to_rect(resp.rect.translate(egui::vec2(0.0, -44.0)), Some(egui::Align::TOP)); }
        with(|s| { if resp.changed() { s.note_input(text); } if save { s.note_save(api); } });
    }
    if let Some(r) = wr {
        with(|s| if s.wrong.is_none() && now - s.wrong_at > 10_000.0 { s.wrong_load(now, api); }); // 2587 탭을 열 때 못 받았으면
        let (mut win, mut tag, st, rows) = ST.with(|s| { let s = s.borrow(); (s.win.clone(), s.wtag.clone(), s.wst.clone(), s.wrong.clone().unwrap_or_default()) });
        let (mut add, mut del) = (false, None);
        ui.scope_builder(egui::UiBuilder::new().max_rect(rc(r)), |ui| {
            ui.style_mut().override_font_id = Some(f(13.0, "w400"));
            if crate::plain() { ui.spacing_mut().interact_size.y = 44.0; } // 12-09 진단 P5: 휴대폰 = 글 칸·원인·추가 높이 44(손가락 자리)
            ui.horizontal(|ui| {
                let tw = (r[2] as f32 - 110.0 - 70.0 - 12.0).max(120.0);
                let e = ui.add(egui::TextEdit::singleline(&mut win).hint_text("틀린 점 한 줄 — 엔터로 추가").char_limit(300).desired_width(tw).min_size(egui::vec2(0.0, ui.spacing().interact_size.y)).vertical_align(egui::Align::Center));
                if e.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) { add = true; }
                if crate::plain() && e.has_focus() { ui.scroll_to_rect(e.rect.translate(egui::vec2(0.0, -50.0)), Some(egui::Align::TOP)); }
                egui::ComboBox::from_id_salt("rtui_wrong_tag").width(100.0).selected_text(if tag.is_empty() { "원인".to_string() } else { tag.clone() }).show_ui(ui, |ui| {
                    for o in ["", "진입 성급", "원칙 위반", "가짜 돌파", "사이징", "기타"] { ui.selectable_value(&mut tag, o.to_string(), if o.is_empty() { "원인" } else { o }); }
                });
                if ui.button(RichText::new("추가").font(f(12.5, "w700"))).clicked() { add = true; }
            });
            if !st.is_empty() { ui.label(RichText::new(&st).color(muted).font(f(12.0, "w400"))); }
            egui::ScrollArea::vertical().max_height(240.0).show(ui, |ui| {
                for row in rows.iter().rev() {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new(js_str(&row["date"]).get(5..).unwrap_or("").to_string()).font(crate::draw::mono(11.5, 400)).color(muted));
                        ui.label(js_str(&row["text"]));
                        if truthy(&row["tag"]) { ui.label(RichText::new(js_str(&row["tag"])).font(f(11.5, "w400")).color(muted)); }
                        // 앱: 글꼴에 ✕ 가 없고 손가락엔 작은 단추가 안 눌린다 → «지움» 큰 단추
                        if if crate::plain() { ui.add(egui::Button::new(RichText::new("지움").font(f(11.5, "w400"))).min_size(egui::vec2(44.0, 28.0))) } else { ui.small_button("✕").on_hover_text("이 줄 지우기") }.clicked() { del = row["id"].as_f64(); }
                    });
                    ui.separator();
                }
            });
        });
        with(|s| { s.win = win; s.wtag = tag; if add { s.wrong_add(day, api); } if let Some(id) = del { s.wrong_del(id, api); } });
    }
}

#[cfg(test)]
mod t {
    /// 12-03 코인을 바꾼 뒤 옛 코인 답만 버린다 -- 새 코인 답이 먼저 와도(옛 방식은 이때 새 답을 버리고 옛 답을 받았다)
    #[test]
    fn stale_by_generation() {
        let mut s = St::new();
        s.active = "eth".into();
        s.sent(["0|History|/api/market-history?asset=eth".to_string()].into_iter());
        assert!(s.pick("btc"));
        s.sent(["0|History|/api/market-history?asset=btc".to_string()].into_iter());
        assert!(!s.stale("0|History|/api/market-history?asset=btc"), "새 코인 답이 먼저 와도 받는다");
        assert!(s.stale("0|History|/api/market-history?asset=eth"), "옛 코인 답은 버린다");
        assert!(!s.stale("0|History|/api/unknown"), "모르는 요청은 받는다");
        s.sent(["0|AccAcct|/api/binance-account".to_string()].into_iter());
        assert!(s.pick("eth"));
        assert!(!s.stale("0|AccAcct|/api/binance-account"), "코인 없는 주소는 코인을 바꿔도 받는다");
    }

    use super::*;
    fn js() -> Value {
        let p = std::env::var("INP_JS").unwrap_or_else(|_| format!("{}/compare/fixture/inp_js.json", env!("CARGO_MANIFEST_DIR")));
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    }
    fn stores(st: &Value, key: &str) -> Value { json!({ key: st }) }
    /// 저장값 비교(JSON 이면 값끼리 -- 원본은 키 차례를 넣은 순서로 쓴다)
    fn same_store(a: &[Value], e: &Value, at: &str) {
        let e = e.as_array().unwrap();
        assert_eq!(a.len(), e.len(), "{at} 저장 수 rtui {a:?} 원본 {e:?}");
        for (x, y) in a.iter().zip(e) {
            let (k, v) = (x["Store"]["key"].as_str().unwrap(), x["Store"]["val"].as_str().unwrap());
            assert_eq!(k, y[0].as_str().unwrap(), "{at}");
            let ev = y[1].as_str().unwrap();
            let pj = |s: &str| serde_json::from_str::<Value>(s).ok();
            assert!(v == ev || (pj(v).is_some() && pj(v) == pj(ev)) || ev == "<now>", "{at} 저장값 {k}: rtui {v} 원본 {ev}");
        }
    }
    fn take_store(s: &mut St) -> Vec<Value> { let (st, rest): (Vec<Value>, Vec<Value>) = std::mem::take(&mut s.out).into_iter().partition(|o| o.get("Store").is_some()); s.out = rest; st }
    fn sw_var(c: Col) -> &'static str {
        match c { Col::Rgb(0xe6, 0xd3, 0x6e) => "var(--ma-ema5)", Col::Rgb(0xf0, 0x8f, 0xc6) => "var(--ma-ema20)", Col::Rgb(0xd3, 0xc2, 0xff) => "var(--ma-vwma)", Col::Rgb(0xc3, 0xe8, 0x8d) => "var(--ma-smma21)",
                  Col::Rgb(0x8e, 0xcb, 0xff) => "var(--ma-smma50)", Col::Muted => "var(--muted)", Col::Ink => "var(--ink)", Col::Amber => "var(--amber)", _ => "?" }
    }

    /// 지표 팝업: 저장값 5벌 × 누르기 15 -- 열림 · mcLine 전부 · 켠 개수 · 칩(차례·이름·켬·막힘·보조·견본 색·점선) · 저장값
    #[test]
    fn ind_parity() {
        let d = js();
        let mut n = 0;
        for (ci, c) in d["ind"].as_array().unwrap().iter().enumerate() {
            let mut s = St::new();
            s.init(&stores(&c["store"], "mcLine"));
            for (k, (st, r)) in c["steps"].as_array().unwrap().iter().zip(c["rec"].as_array().unwrap()).enumerate() {
                let at = format!("지표 {ci} 걸음 {k} {st}");
                let h = match st[0].as_str().unwrap() { "btn" => Some(Hit::Ind), "chip" => Some(Hit::Chip(CHIPS.iter().find(|q| q.1 == st[1]).unwrap().1)), _ => None };
                if st[0] == "esc" { s.ind = false; } else { press(&mut s, h, 0.0, ""); }
                assert_eq!(s.ind, r["open"].as_bool().unwrap(), "{at} 열림");
                assert_eq!(s.ind, !r["popHidden"].as_bool().unwrap(), "{at}");
                assert_eq!(s.line, r["line"], "{at} mcLine");
                assert_eq!(s.count() as i64, r["indOn"].as_i64().unwrap(), "{at} 켠 개수");
                let chips = r["chips"].as_array().unwrap();
                let ours: Vec<_> = CHIPS.iter().filter(|q| !matches!(q.1, "zz" | "imb" | "wkrev" | "bd5" | "btcob")).collect(); // 지그재그·호가 불균형·연구 S 칩은 rtui 만
                assert_eq!(chips.len(), ours.len(), "{at}");
                for (q, e) in ours.into_iter().zip(chips) {
                    assert!(q.1 == e[0] && q.2 == e[1] && s.on(q.1) == e[2] && s.disabled(q.1) == e[3] && q.3 == e[4], "{at} 칩 {q:?} vs {e}");
                    if s.line["st"][q.1].is_null() { // ponytail: 선 모양 설정(톱니)은 안 옮김 -- 설정이 없는 칩만 견본을 맞댄다
                        assert_eq!(q.4.map(|w| sw_var(w.0)), e[5].as_str(), "{at} 견본 색 {}", q.1);
                        assert_eq!(q.4.is_some_and(|w| w.1), e[6].as_bool().unwrap(), "{at} 견본 점선 {}", q.1);
                    }
                }
                same_store(&take_store(&mut s), &r["stored"], &at);
                n += 1;
            }
        }
        assert!(n >= 70, "{n}");
    }

    /// 코인 탭: 고정 저장값 5벌 × 누르기 19 -- 지금 코인 · 고정(차례) · 목록 열림 · 칩 · 조각 자리(--i · --seg-n) · «전체 N» · 목록 묶음(켬·★) · 저장값
    #[test]
    fn coin_parity() {
        let d = js();
        let mut n = 0;
        for (ci, c) in d["coin"].as_array().unwrap().iter().enumerate() {
            let mut s = St::new();
            s.init(&stores(&c["store"], "snapPins"));
            for (k, (st, r)) in c["steps"].as_array().unwrap().iter().zip(c["rec"].as_array().unwrap()).enumerate() {
                let at = format!("코인 {ci} 걸음 {k} {st}");
                let a = st.get(1).and_then(|v| v.as_str()).map(|a| *ASSETS.iter().find(|q| **q == a).unwrap());
                let in_pop = |s: &St, a: &str| s.pop && s.pop_groups().iter().any(|g| g.1.contains(&a));
                match st[0].as_str().unwrap() {
                    "more" => { press(&mut s, Some(Hit::More), 0.0, ""); }
                    "out" => { press(&mut s, None, 0.0, ""); }
                    "esc" => s.pop = false,
                    "pin" => if in_pop(&s, a.unwrap()) { press(&mut s, Some(Hit::Pin(a.unwrap())), 0.0, ""); },
                    "pick" => if in_pop(&s, a.unwrap()) { press(&mut s, Some(Hit::Pick(a.unwrap())), 0.0, ""); },
                    "tab" => if s.chips().contains(&a.unwrap()) { press(&mut s, Some(Hit::Tab(a.unwrap())), 0.0, ""); },
                    _ => unreachable!(),
                }
                assert_eq!(s.active, r["active"].as_str().unwrap(), "{at} 지금 코인");
                assert_eq!(json!(s.pins), r["pins"], "{at} 고정");
                assert_eq!(s.pop, !r["popHidden"].as_bool().unwrap(), "{at} 목록");
                let ch = s.chips();
                assert_eq!(json!(ch), r["chips"], "{at} 칩");
                assert_eq!(ch.iter().position(|q| *q == s.active).unwrap_or(0).to_string(), r["i"].as_str().unwrap(), "{at} --i");
                assert_eq!(ch.len().max(1).to_string(), r["n"].as_str().unwrap(), "{at} --seg-n");
                assert_eq!(ASSETS.len().to_string(), r["moreN"].as_str().unwrap(), "{at}");
                if s.pop {
                    let g: Vec<Value> = s.pop_groups().iter().map(|(t, l)| json!([t, l.iter().map(|a| json!([a, *a == s.active, s.pinned(a)])).collect::<Vec<_>>()])).collect();
                    assert_eq!(Value::Array(g), r["pop"], "{at} 목록 묶음");
                } else { assert!(r["pop"].is_null(), "{at}"); }
                same_store(&take_store(&mut s), &r["stored"], &at);
                n += 1;
            }
        }
        assert!(n >= 90, "{n}");
    }

    /// 테마: 저장값 3벌 × 두 번 누름 -- 라이트 · 이름 · 저장값
    #[test]
    fn theme_parity() {
        for c in js()["theme"].as_array().unwrap() {
            let mut s = St::new();
            s.init(&stores(&c["store"], "dashTheme"));
            for (k, r) in c["rec"].as_array().unwrap().iter().enumerate() {
                if k > 0 { press(&mut s, Some(Hit::Theme), 0.0, ""); }
                assert_eq!(s.light, r["light"].as_bool().unwrap(), "{c}");
                assert_eq!(if s.light { "글래스" } else { "다크" }, r["label"].as_str().unwrap());
                same_store(&take_store(&mut s), &r["stored"], &format!("테마 {k}"));
            }
        }
    }

    /// 가짜 서버 + 가짜 브라우저(정답지 fetch·navigator 와 같은 답) -- s.out 이 빌 때까지 · 보낸 요청 = (방법, 주소, 본문)
    struct World { c: Value, devs: Vec<Value>, sub: Option<String>, perm: String, reg: bool, log: Vec<Value>, rows: Vec<Value>, save_fail: i64, wrong_fail: i64, nid: i64 }
    impl World {
        fn new(c: &Value) -> Self {
            Self { c: c.clone(), devs: c["devs"].as_array().cloned().unwrap_or_default(), sub: c["sub"].as_str().map(String::from), perm: c["perm"].as_str().unwrap_or("").into(), reg: false, log: vec![],
                   rows: c["rows"].as_array().cloned().unwrap_or_default(), save_fail: c["saveFail"].as_i64().unwrap_or(0), wrong_fail: c["wrongFail"].as_i64().unwrap_or(0), nid: 10 }
        }
        fn subj(&self) -> Value { self.sub.as_ref().map_or(Value::Null, |e| json!({"endpoint": e, "json": {"endpoint": e, "keys": {"p256dh": "P", "auth": "A"}}})) }
        fn st(&self, op: &str) -> Value { json!({"op": op, "supported": self.c["sup"], "perm": self.perm, "reg": self.reg, "sub": self.subj(), "ua": self.c["ua"]}) }
        /// (응답 글 · 쓰기면 상태 포장)
        fn http(&mut self, m: &str, url: &str, body: Option<&str>) -> Option<String> {
            let b: Value = body.map_or(Value::Null, |b| serde_json::from_str(b).unwrap());
            self.log.push(json!([m, url, b]));
            let ok = |t: String| Some(t);
            let r = match (m, url) {
                ("GET", "/api/push/config") => ok(self.c["cfg"].to_string()),
                ("GET", "/api/push/devices") => ok(json!({"devices": self.devs}).to_string()),
                ("POST", "/api/push/subscribe") => { let e = js_str(&b["subscription"]["endpoint"]); self.devs.push(json!({"id": format!("d{}", self.devs.len() + 2), "endpoint_tail": tail12(&e)})); ok(r#"{"ok":true}"#.into()) }
                ("POST", "/api/push/unsubscribe") => { let t = tail12(&js_str(&b["subscription"]["endpoint"])); self.devs.retain(|d| js_str(&d["endpoint_tail"]) != t); ok(r#"{"ok":true}"#.into()) }
                ("POST", "/api/push/test") => ok(json!({"sent": self.c["sent"].as_f64().unwrap_or(self.devs.len() as f64), "pruned": 0, "failed": 0}).to_string()),
                ("GET", "/api/notify-center") => if self.c["ncFail"] == true { return None } else { ok(self.c["nc"].to_string()) },
                ("GET", "/api/acct-notes") => if self.c["notesFail"] == true { return None } else { ok(json!({"notes": self.c["notes"]}).to_string()) },
                ("POST", "/api/acct-notes") => { self.save_fail -= 1; if self.save_fail >= 0 { return Some(json!({"s": 500, "b": r#"{"ok":false}"#}).to_string()); } ok(json!({"ok": true, "at": 1795156790000.0 + 5000.0}).to_string()) }
                ("GET", "/api/acct-wrong") => ok(json!({"rows": self.rows}).to_string()),
                ("POST", "/api/acct-wrong") => {
                    self.wrong_fail -= 1;
                    if self.wrong_fail >= 0 { return Some(json!({"s": 500, "b": r#"{"ok":false}"#}).to_string()); }
                    if let Some(id) = b["del"].as_f64() { self.rows.retain(|r| r["id"].as_f64() != Some(id)); ok(r#"{"ok":true}"#.into()) }
                    else { let r = json!({"id": self.nid, "date": b["date"], "text": b["text"], "tag": b["tag"]}); self.nid += 1; self.rows.push(r.clone()); ok(r.to_string()) }
                }
                _ => panic!("모르는 주소 {m} {url}"),
            };
            if m == "POST" { r.map(|t| json!({"s": 200, "b": t}).to_string()) } else { r }
        }
        fn run(&mut self, s: &mut St, now: f64) {
            let mut keep = vec![];
            for _ in 0..200 {
                let Some(o) = (!s.out.is_empty()).then(|| s.out.remove(0)) else { s.out = keep; return };
                if let Some(g) = o.get("Get") { let (k, u) = (g["kind"].as_str().unwrap().to_string(), g["url"].as_str().unwrap().to_string()); let r = self.http("GET", &u, None); s.on_get(&k, r.as_deref(), now, ""); }
                else if let Some(p) = o.get("Post") { let (k, u) = (p["kind"].as_str().unwrap().to_string(), p["url"].as_str().unwrap().to_string()); let r = self.http("POST", &u, p["body"].as_str()); s.on_get(&k, r.as_deref(), now, ""); }
                else if let Some(p) = o.get("Push") {
                    let v = match p["op"].as_str().unwrap() {
                        "reg" => { if self.c["sup"] == true { self.reg = true; } self.st("reg") }
                        "state" => self.st("state"),
                        "perm" => { self.perm = js_str(&self.c["ask"]); json!({"op": "perm", "perm": self.perm}) }
                        "sub" => { assert_eq!(p["key"], self.c["cfg"]["vapid_public_key"]); self.sub = Some(js_str(&self.c["ep2"])); json!({"op": "sub", "sub": self.subj()}) }
                        "unsub" => { self.sub = None; json!({"op": "unsub", "sub": null}) }
                        "local" => json!({"op": "local", "ok": true}),
                        o => panic!("{o}"),
                    };
                    s.on_push(&v, "");
                } else { keep.push(o); } // Store 는 남긴다
            }
            panic!("끝나지 않는다");
        }
    }

    /// 알림 센터·푸시: 9갈래 -- 걸음마다 보낸 요청(방법·주소·본문) · 머리·글·단추 · 시험 단추 막힘 · 시험 결과 · 종 점 · 판정 줄(꼬리·언제·해·색) · «본 시각» 저장
    #[test]
    fn push_parity() {
        let d = js();
        let now = d["now"].as_f64().unwrap();
        let mut n = 0;
        for c in d["push"].as_array().unwrap() {
            let mut c2 = c.clone();
            c2["ua"] = json!(js_str(&c["ua"]));
            let mut w = World::new(&c2);
            let mut s = St::new();
            s.init(&json!({"ncSeenAt": format!("{}", parse_iso("2026-11-19T00:00:00Z").unwrap())}));
            s.ui = true;
            s.push_op(json!({"op": "reg"})); // 12171 setupNotifyPage(알림 센터 5분 받기는 원본 tick 몫 -- 정답지도 안 부른다)
            let steps: Vec<&str> = std::iter::once("").chain(c["steps"].as_array().unwrap().iter().map(|x| x.as_str().unwrap())).collect();
            for (k, (st, r)) in steps.iter().zip(c["rec"].as_array().unwrap()).enumerate() {
                let at = format!("푸시 {} 걸음 {k} {st}", c["name"]);
                let m = s.main();
                match *st { "open" => s.nc_open(now, ""), "toggle" if !m.3 => s.push_toggle(""), "test" if !m.6 => s.push_test(""), "local" if !m.5 => s.push_local(), _ => {} }
                w.run(&mut s, now);
                assert_eq!(Value::Array(std::mem::take(&mut w.log)), r["log"], "{at} 보낸 요청");
                let (h, dd, l, dis, tn, nl, ns) = s.main();
                assert!(h == r["title"] && dd == r["detail"] && l == r["label"] && dis == r["dis"] && nl == r["local"] && ns == r["server"], "{at} 상태\nrtui {:?}\n원본 {r}", s.main());
                assert!(r["tone"].is_null() || tn == r["tone"], "{at} 색 {tn} vs {}", r["tone"]);
                assert!(s.push.result.0 == r["result"] && s.push.result.1 == r["rtone"], "{at} 시험 결과 {:?} vs {} {}", s.push.result, r["result"], r["rtone"]);
                assert_eq!(s.dot(now, -540.0) && s.nc.is_some(), r["dot"].as_bool().unwrap(), "{at} 종 점");
                if s.nc.is_some() || r["verdicts"].as_array().is_some_and(|v| !v.is_empty()) {
                    let vs: Vec<Value> = s.verdicts(now, -540.0).iter().map(|v| json!([v[0], v[1], v[2], v[3]])).collect();
                    assert_eq!(Value::Array(vs), r["verdicts"], "{at} 판정 줄");
                }
                same_store(&take_store(&mut s), &r["stored"], &at);
                n += 1;
            }
        }
        assert!(n >= 25, "{n}");
    }

    /// 계좌 메모·오답노트: 3갈래 -- 걸음마다 보낸 요청 · textarea 날·글 · 알림 글·경고·막힘 · 오답 목록(최신 위)·숫자·알림 · 입력 칸
    #[test]
    fn note_parity() {
        let d = js();
        let now = d["now"].as_f64().unwrap();
        let mut n = 0;
        for c in d["note"].as_array().unwrap() {
            let mut w = World::new(c);
            let mut s = St::new();
            let day = c["sel"].as_str().map(String::from).unwrap_or_else(|| crate::acc::key(now));
            s.notes_want(now, "");
            let steps: Vec<Value> = std::iter::once(json!([""])).chain(c["steps"].as_array().unwrap().iter().cloned()).collect();
            for (k, (st, r)) in steps.iter().zip(c["rec"].as_array().unwrap()).enumerate() {
                let at = format!("메모 {} 걸음 {k} {st}", c["name"]);
                let a1 = || js_str(&st[1]);
                match st[0].as_str().unwrap() {
                    "sync" => s.note_sync(&a1()), "type" => s.note_input(a1()), "save" => s.note_save(""),
                    "win" => s.win = a1(), "wtag" => s.wtag = a1(), "wadd" | "enter" => s.wrong_add(&day, ""), "wdel" => s.wrong_del(st[1].as_f64().unwrap(), ""), _ => {}
                }
                w.run(&mut s, now);
                assert_eq!(Value::Array(std::mem::take(&mut w.log)), r["log"], "{at} 보낸 요청");
                if !r["day"].is_null() {
                    let (t, warn, ta_off, save_off) = s.note_status();
                    assert!(s.ta.0 == r["day"] && s.ta.2 == r["text"] && t == r["st"] && warn == r["warn"] && ta_off == r["taOff"] && save_off == r["saveOff"], "{at} 메모\nrtui {:?} {:?}\n원본 {r}", s.ta, s.note_status());
                }
                let rows: Vec<Value> = s.wrong.iter().flatten().rev().map(|x| json!([js_str(&x["date"]).get(5..).unwrap_or(""), js_str(&x["text"]), js_str(&x["tag"]), x["id"]])).collect();
                assert_eq!(Value::Array(rows), r["wrong"], "{at} 오답 목록");
                assert_eq!(s.wrong.as_ref().map(|w| w.len().to_string()).unwrap_or_default(), js_str(&r["wn"]), "{at} 오답 수");
                assert!(s.wst == r["wst"] && s.win == r["win"], "{at} 오답 알림 {:?} 입력 {:?} vs {r}", s.wst, s.win);
                n += 1;
            }
        }
        assert!(n >= 25, "{n}");
    }

    /// 코인 바꾸기 → 받기 주소가 새 코인 · 옛 소켓 닫기 · 바꾸기 전에 나간 같은 종류 응답은 버린다
    #[test]
    fn switch_requests() {
        let mut ch = crate::Chart::new(crate::feed::Feed::new("eth", "ETHUSDT", crate::feed::Source::Poll, crate::feed::Urls::default(), true), crate::default_cfg(36.0, 1751.0, 844.0, -540), eframe::egui::pos2(8.0, 52.0), eframe::egui::Color32::BLACK);
        ch.feed.tick(1e6, false, false);
        let sent: Vec<String> = ch.feed.out.iter().filter_map(|r| match r { crate::feed::Req::Get { kind, url } => Some(format!("0|{kind:?}|{url}")), _ => None }).collect();
        assert!(!sent.is_empty());
        let mut s = St::new();
        s.sent(sent.clone().into_iter());
        ch.feed.out.clear();
        assert!(s.pick("btc"));
        switch(&mut ch, "btc");
        assert_eq!(ch.feed.asset, "btc");
        assert_eq!(ch.cfg.dp, 0);
        ch.feed.tick(1e6 + 1.0, false, false);
        let urls: Vec<String> = ch.feed.out.iter().map(|r| format!("{r:?}")).collect();
        assert!(matches!(ch.feed.out[0], crate::feed::Req::WsClose), "{urls:?}");
        assert!(urls.iter().any(|u| u.contains("BTCUSDT") || u.contains("asset=btc") || u.contains("btcusdt")) && !urls.iter().any(|u| u.contains("ETHUSDT") || u.contains("asset=eth") || u.contains("ethusdt")), "{urls:?}");
        // 바꾸기 전에 나간 응답(같은 종류 수만큼) 버림 · 그 뒤 것은 받음
        for k in &sent { assert_eq!(s.stale(k), k.contains("asset=") || k.contains("symbol="), "{k} -- 코인 주소만 버림(12-07)"); }
        assert!(sent.iter().any(|k| k.contains("asset=")) && !s.stale(&sent[0]));
        assert!(!s.pick("btc") && !s.pick("hype"));
    }

    /// 팝업·단추 자리: 칩 21개 · 코인 목록 8칸(★ 따로) · 팝업 상자 = 화면 안 · 줄 단추는 오른쪽 끝 붙임
    #[test]
    fn layout() {
        let m = |s: &str, z: f64, _wt: u16, _mono: bool| s.chars().count() as f64 * z * 0.6;
        let mut s = St::new();
        (s.ind, s.pop) = (true, true);
        let o = build(&s, 1912.0, 8.0, 1920.0, 0.0, -540.0, &m);
        assert_eq!(o.hits.iter().filter(|h| matches!(h.1, Hit::Chip(_))).count(), CHIPS.len());
        assert_eq!(o.hits.iter().filter(|h| matches!(h.1, Hit::Pick(_))).count(), 10); // 고정 5 + 코인 2 + 주식 3 (12-07 5종목)
        let bell = o.hits.iter().find(|h| h.1 == Hit::Bell).unwrap().0;
        assert!((bell[0] + bell[2] - 1912.0).abs() < 1e-9);
        for b in &o.boxes { assert!(b[0] >= 0.0 && b[0] + b[2] <= 1920.0 + 1e-9, "{b:?}"); }
        assert_eq!(o.hits.iter().filter(|h| matches!(h.1, Hit::Gear(_))).count(), crate::ovl::TUNE.len()); // 전통 지표 중 값 있는 9칩만 조절 칸(POC·세션·주간 VWAP 없음)
        s.edit = Some("bb");
        let o = build(&s, 1912.0, 8.0, 1920.0, 0.0, -540.0, &m);
        assert_eq!(o.fields.iter().map(|f| (f.1, f.2)).collect::<Vec<_>>(), vec![("bb", 0), ("bb", 1)]);
        for f in &o.fields { assert!(o.boxes.iter().any(|b| f.0[0] >= b[0] && f.0[0] + f.0[2] <= b[0] + b[2] && f.0[1] >= b[1] && f.0[1] + f.0[3] <= b[1] + b[3]), "값 칸이 팝업 안 {f:?}"); }
        press(&mut s, Some(Hit::IndIn), 0.0, "");
        assert!(s.ind && s.edit == Some("bb"));
        // 팝업 안 누르기는 닫지 않는다 · 바깥 = 닫기
        press(&mut s, Some(Hit::Chip("fvg")), 0.0, "");
        assert!(s.ind && s.on("fvg"));
        press(&mut s, None, 0.0, "");
        assert!(!s.ind && !s.pop);
    }

    /// 전통 지표 사용자 값(12-08): 저장값 범위 검사 · −/+ · 튜닝값과 같아지면 지움 · 미통과 꼬리 없음 · 튜닝값으로 · 저장
    #[test]
    fn tune_user_values() {
        let mut s = St::new();
        s.init(&json!({"rtInd": r#"{"btc":{"ema5":[9999],"bb":[30,2.5]},"eth":"x"}"#}));
        s.active = "btc".into();
        let p = crate::ovl::par("btc");
        assert_eq!((p.ema[0], p.bb), (5, (30, 2.5)), "범위 밖 9999 는 버림");
        assert_eq!(crate::ovl::chip_name("btc", "bb", "볼린저"), "볼린저 30·2.5σ", "사용자 값 = 미통과 꼬리 없음");
        assert_eq!(crate::ovl::chip_name("btc", "ema5", "EMA 5"), "EMA 5*");
        press(&mut s, Some(Hit::Step("ema5", 0, 1)), 0.0, "");
        assert_eq!(crate::ovl::par("btc").ema[0], 6);
        assert_eq!(crate::ovl::chip_name("btc", "ema5", "EMA 5"), "EMA 6");
        press(&mut s, Some(Hit::Step("ema5", 0, -1)), 0.0, "");
        assert!(s.tune["btc"].get("ema5").is_none(), "튜닝값으로 돌아오면 지움");
        s.tune_set("veto", 1, 1.5);
        s.tune_set("vwap", 1, 0.0); // 최소 0.1 로
        let p = crate::ovl::par("btc");
        assert_eq!((p.veto, p.vb), ((144, 1.5), [1.0, 0.1]));
        assert_eq!(crate::ovl::par("eth").veto, (144, 1.0), "자산별");
        press(&mut s, Some(Hit::Reset("bb")), 0.0, "");
        assert_eq!(crate::ovl::par("btc").bb, crate::ovl::par_base("btc").bb);
        let st = take_store(&mut s);
        let last: Value = serde_json::from_str(st.last().unwrap()["Store"]["val"].as_str().unwrap()).unwrap();
        assert_eq!(last, json!({"btc": {"veto": [144.0, 1.5], "vwap": [1.0, 0.1]}, "eth": "x"}));
    }

    #[test]
    fn helpers() {
        assert_eq!(parse_iso("2026-11-19T22:10:00Z"), Some(1795126200000.0)); // node Date.parse
        assert_eq!(parse_iso("2026-11-19T22:10:00.5+09:00"), Some(1795093800500.0));
        assert_eq!(days_until("2026-11-21", 1795156790000.0, -540.0), 1);
        assert_eq!(tail12("abc"), "abc");
        assert_eq!(js_num(&json!(2.0)), "2");
    }
}

/// 시험(compare/inp_e2e.py): 누르기 이름(Ind · Chip:fvg · Tab:sol · More · Pick:sol · Pin:btc · Theme · Bell)
pub fn hit_name(h: &Hit) -> String {
    match h { Hit::Ind => "Ind".into(), Hit::Chip(k) => format!("Chip:{k}"), Hit::Tab(a) => format!("Tab:{a}"), Hit::More => "More".into(), Hit::Coin => "Coin".into(), Hit::PopIn => "PopIn".into(), Hit::Pick(a) => format!("Pick:{a}"),
              Hit::Gear(k) => format!("Gear:{k}"), Hit::Step(k, j, d) => format!("Step:{k}.{j}.{d}"), Hit::Reset(k) => format!("Reset:{k}"), Hit::IndIn => "IndIn".into(),
              Hit::Pin(a) => format!("Pin:{a}"), Hit::Theme => "Theme".into(), Hit::Bell => "Bell".into() }
}
/// 시험: egui 위젯(알림 센터 모달 단추 · 오답 ✕) 대신 같은 처리기 -- toggle · test · local · wdel:ID (막힌 단추는 안 누른다)
pub fn act(name: &str, api: &str) {
    with(|s| {
        let m = s.main();
        match name {
            "toggle" if !m.3 => s.push_toggle(api), "test" if !m.6 => s.push_test(api), "local" if !m.5 => s.push_local(),
            n => if let Some(id) = n.strip_prefix("wdel:").and_then(|x| x.parse::<f64>().ok()) { s.wrong_del(id, api); },
        }
    });
}
