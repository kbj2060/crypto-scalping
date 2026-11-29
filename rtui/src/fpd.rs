//! 일봉·4시간봉 풋프린트(fp_daily.js) -- 카드 머리 봉 단추 «1d»·«4h»(tabs.rs)가 켠다. 원본 draw() 를 캔버스 명령 하나씩 그대로(가짜 붓 G 가 원본 캔버스 상태 --
//!   색·불투명·굵기·글꼴·정렬·점선·save/restore·clip -- 를 똑같이 들고 다닌다) → 명령 목록(Op) → 기존 그리기(draw::paint · fp::Prim · Col)로 egui.
//! 옮김: 가격 격자 · 청산 히트맵(밀도 + 위·아래 2칸 테두리·금액) · 가격 칸(OHLC 막대·매도|매수·POC 테·숫자) · 캔들/고저 선 · 형성 중 점선 · 레인(CVD·OI·펀딩 거래소별 선·합·이름표 · 델타 막대) ·
//!   호버 십자선(레인 이름표 값) · 체결·델타 프로파일 · 가격 눈금·현재가 · 날짜 축(1d·4h) · 휠 확대·가로 이동 · 끌기(세로 = 가격) · 더블클릭 = 기본 범위.
//! 자료 = 원본과 같은 주소·주기: /api/footprint-{daily|4h}?asset=(켤 때 · 60초마다 since) · …/cells(보이는 날 · 140ms 뒤) · …/heat(화면 칸 + 테두리 칸 · 160ms 뒤 · 4h 는 60칸씩) ·
//!   /api/footprint-daily/xcvd(1d · 10분).
//! 오른쪽 벽 «청산 대기» 반쪽 프로파일(/api/position-profile 보이는 봉 · 60초 / 없으면 5분 · ppCalc·drawLiqWall).
//! 안 옮김: 롱·숏 우세 리본(#fpdRibbon) · 범례 줄(#fpDailyLegend) · 도구 단추(축소·확대·30일·6개월·전체·히트맵·선 차트 크게) ·
//!   툴팁 · 터치·키보드 · 받는 중/실패 글(#fpDailyStatus) · 좁은 화면 배치. ponytail: 상태는 이 파일의 thread_local(news.rs 와 같은 꼴 -- 공용 Feed 를 안 건드린다).
use crate::data::{iso_ms, iso_of};
use crate::feed::{Kind, Req};
use crate::fp::{Anchor, Clip, Col, Prim};
use crate::mt::fixed;
use serde_json::Value;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

fn round(x: f64) -> f64 { (x + 0.5).floor() } // JS Math.round
type Rc4 = Option<[f64; 4]>;

/// 캔버스 명령(정답지 compare/fpd_js.mjs 와 같은 꼴) -- 색 = 원본 글 그대로(css 토큰 이름 · rgb(…) · #hex)
#[derive(Debug, Clone)]
pub enum Op {
    Fr { r: [f64; 4], c: String, a: f64, k: Rc4 },
    Sr { r: [f64; 4], c: String, a: f64, lw: f64, dash: Vec<f64>, k: Rc4 },
    Ln { segs: Vec<Vec<[f64; 2]>>, c: String, a: f64, lw: f64, dash: Vec<f64>, k: Rc4 },
    Tx { s: String, x: f64, y: f64, z: f64, wt: u16, align: &'static str, base: &'static str, c: String, a: f64, halo: bool, k: Rc4 },
    /// 체결 버블(bbm.rs): arc → fill(lw None)·stroke · roundRect → fill · strokeText(바탕 테 -- 다음 Tx 와 짝)
    Ci { x: f64, y: f64, r: f64, c: String, a: f64, lw: Option<f64>, k: Rc4 },
    Rr { r: [f64; 4], rad: f64, c: String, a: f64, k: Rc4 },
    St { s: String, x: f64, y: f64, z: f64, wt: u16, align: &'static str, base: &'static str, c: String, a: f64, lw: f64, k: Rc4 },
}

// ── 가짜 붓: 원본 캔버스 상태 ──
#[derive(Clone)]
pub(crate) struct Gs { pub fill: String, pub stroke: String, pub a: f64, pub lw: f64, pub z: f64, pub wt: u16, pub align: &'static str, pub base: &'static str, pub dash: Vec<f64>, pub clip: Rc4 }
#[derive(Clone, Copy)]
enum Sh { Arc(f64, f64, f64), Rr([f64; 4], f64) }
pub(crate) struct G<'a> { pub s: Gs, stack: Vec<Gs>, path: Vec<Vec<[f64; 2]>>, pclip: Rc4, sh: Option<Sh>, pub ops: Vec<Op>, m: &'a dyn Fn(&str, f64, u16) -> f64 }
#[allow(dead_code)]
impl<'a> G<'a> {
    pub fn new(m: &'a dyn Fn(&str, f64, u16) -> f64) -> Self {
        G { s: Gs { fill: "#000".into(), stroke: "#000".into(), a: 1.0, lw: 1.0, z: 10.0, wt: 400, align: "start", base: "alphabetic", dash: vec![], clip: None }, stack: vec![], path: vec![], pclip: None, sh: None, ops: vec![], m }
    }
    pub fn arc(&mut self, x: f64, y: f64, r: f64) { self.sh = Some(Sh::Arc(x, y, r)); }
    pub fn round_rect(&mut self, x: f64, y: f64, w: f64, h: f64, rad: f64) { self.sh = Some(Sh::Rr([x, y, w, h], rad)); }
    pub fn fill(&mut self) {
        let (c, a, k) = (self.s.fill.clone(), self.s.a, self.s.clip);
        match self.sh { Some(Sh::Arc(x, y, r)) => self.ops.push(Op::Ci { x, y, r, c, a, lw: None, k }), Some(Sh::Rr(r, rad)) => self.ops.push(Op::Rr { r, rad, c, a, k }), None => {} }
    }
    pub fn stroke_text(&mut self, s: &str, x: f64, y: f64) {
        let g = &self.s;
        self.ops.push(Op::St { s: s.into(), x, y, z: g.z, wt: g.wt, align: g.align, base: g.base, c: g.stroke.clone(), a: g.a, lw: g.lw, k: g.clip });
    }
    pub fn save(&mut self) { self.stack.push(self.s.clone()); }
    pub fn restore(&mut self) { if let Some(s) = self.stack.pop() { self.s = s; } }
    pub fn begin(&mut self) { self.path.clear(); self.pclip = None; self.sh = None; }
    pub fn mv(&mut self, x: f64, y: f64) { self.path.push(vec![[x, y]]); }
    pub fn lt(&mut self, x: f64, y: f64) { if self.path.is_empty() { self.path.push(vec![]); } self.path.last_mut().unwrap().push([x, y]); }
    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64) { self.pclip = Some([x, y, w, h]); }
    pub fn clip(&mut self) {
        let c = self.pclip.unwrap();
        self.s.clip = Some(match self.s.clip { None => c, Some(o) => { let (x0, y0) = (o[0].max(c[0]), o[1].max(c[1])); [x0, y0, (o[0] + o[2]).min(c[0] + c[2]) - x0, (o[1] + o[3]).min(c[1] + c[3]) - y0] } });
    }
    pub fn stroke(&mut self) {
        if let Some(Sh::Arc(x, y, r)) = self.sh { self.ops.push(Op::Ci { x, y, r, c: self.s.stroke.clone(), a: self.s.a, lw: Some(self.s.lw), k: self.s.clip }); return; }
        self.ops.push(Op::Ln { segs: self.path.clone(), c: self.s.stroke.clone(), a: self.s.a, lw: self.s.lw, dash: self.s.dash.clone(), k: self.s.clip });
    }
    pub fn fill_rect(&mut self, x: f64, y: f64, w: f64, h: f64) { self.ops.push(Op::Fr { r: [x, y, w, h], c: self.s.fill.clone(), a: self.s.a, k: self.s.clip }); }
    pub fn stroke_rect(&mut self, x: f64, y: f64, w: f64, h: f64) { self.ops.push(Op::Sr { r: [x, y, w, h], c: self.s.stroke.clone(), a: self.s.a, lw: self.s.lw, dash: self.s.dash.clone(), k: self.s.clip }); }
    pub fn text(&mut self, s: &str, x: f64, y: f64, halo: bool) {
        let g = &self.s;
        self.ops.push(Op::Tx { s: s.into(), x, y, z: g.z, wt: g.wt, align: g.align, base: g.base, c: g.fill.clone(), a: g.a, halo, k: g.clip });
    }
    pub fn font(&mut self, wt: u16, z: f64) { (self.s.wt, self.s.z) = (wt, z); }
    pub fn measure(&self, s: &str) -> f64 { (self.m)(s, self.s.z, self.s.wt) }
    pub fn line(&mut self, x0: f64, y0: f64, x1: f64, y1: f64) { self.begin(); self.mv(x0, y0); self.lt(x1, y1); self.stroke(); }
    /// 930 halo: 바탕 3px 테(--chart-bg) + 글 -- 붓 상태도 원본처럼 남긴다(굵기 3 · 테 색)
    pub fn halo(&mut self, s: &str, x: f64, y: f64, col: &str) { self.s.lw = 3.0; self.s.stroke = "--chart-bg".into(); self.s.fill = col.into(); self.text(s, x, y, true); }
}

// ── 자료(서버 cols 그대로) ──
#[derive(serde::Deserialize, Default, Clone, Debug)]
pub struct Days {
    pub d: Vec<String>, pub o: Vec<f64>, pub h: Vec<f64>, pub l: Vec<f64>, pub c: Vec<f64>, pub bv: Vec<f64>, pub sv: Vec<f64>, pub bq: Vec<f64>, pub sq: Vec<f64>,
    #[serde(default)] pub oi: Vec<Option<f64>>, #[serde(default)] pub part: Vec<Option<f64>>,
}
/// 칸 [하한, 매수[], 매도[]] · 히트맵 [하한, 밀도[], 몫[]]
pub type Cell = (f64, Vec<f64>, Vec<f64>);

/// 원본 S(fp_daily.js 61) 중 그리기·받기가 쓰는 것
pub struct St {
    pub on: bool, pub period: &'static str, pub asset: String,
    pub d: Option<Days>, pub i0: f64, pub span: f64, pub y_off: f64,
    pub cells: HashMap<String, Option<Cell>>, pub heat: HashMap<String, Option<Cell>>, stale: HashSet<String>,
    /// S.X(다른 거래소 일봉 · None = undefined 아직 안 받음)
    pub x: Option<Value>,
    pub heat_on: bool, pub lanes_big: bool,
    /// S.hover {i, y}
    pub hover: Option<(i64, f64)>,
    pub view: Option<View>,
    // 받기
    want: Option<(f64, usize, usize)>, want_at: f64, cells_busy: Option<(f64, Vec<String>)>,
    heat_want: Option<(f64, usize, usize)>, heat_at: f64, heat_q: Vec<(f64, Vec<String>)>, heat_busy: Option<(f64, Vec<String>)>,
    days_busy: bool, days_at: f64, first: bool, x_at: f64, x_busy: bool,
    drag: Option<(f64, f64, f64, f64, f64, bool)>,
    /// S.PP(/api/position-profile 응답 + asset·from_s·to_s·nVis) · PPK · PPT(NaN = 방금 받음 -- pump 가 지금 시각으로) · 받는 중 · 보이는 봉 범위가 바라는 것(키, 주소 조각, nVis) · S.ppR
    pub pp: Option<Value>, pp_key: String, pp_t: f64, pp_loading: bool, pp_want: Option<(String, String, usize, f64, f64)>, pub pp_r: Option<PpR>,
}
impl Default for St {
    fn default() -> Self {
        Self { on: false, period: "1d", asset: "eth".into(), d: None, i0: 0.0, span: 30.0, y_off: 0.0, cells: HashMap::new(), heat: HashMap::new(), stale: HashSet::new(), x: None,
               heat_on: true, lanes_big: false, hover: None, view: None, want: None, want_at: 0.0, cells_busy: None, heat_want: None, heat_at: 0.0, heat_q: vec![], heat_busy: None,
               days_busy: false, days_at: 0.0, first: false, x_at: 0.0, x_busy: false, drag: None, pp: None, pp_key: String::new(), pp_t: f64::NEG_INFINITY, pp_loading: false, pp_want: None, pp_r: None }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct View { pub g: Lay, pub a: usize, pub b: usize, pub lo: f64, pub hi: f64, pub bw: f64, pub row: f64, pub cell_mode: bool }
#[derive(Clone, Copy, Debug, Default)]
pub struct Lay { pub w: f64, pub h: f64, pub l: f64, pub r: f64, pub pw: f64, pub plot_w: f64, pub top: f64, pub price_h: f64, pub axis_y: f64, pub narrow: bool, pub big: bool, lanes: [Option<(f64, f64)>; 4] }

const PP_LEVS: [f64; 6] = [10.0, 20.0, 25.0, 50.0, 75.0, 100.0];
const PP_MMR: f64 = 0.005;
/// S.ppR(ppCalc) -- 청산 대기 칸은 넣은 차례 그대로(원본 Map)
#[derive(Clone, Debug)]
pub struct PpR { pub p: f64, pub liq_l: Vec<(i64, f64)>, pub liq_s: Vec<(i64, f64)>, pub l_dn: f64, pub liq_dn: f64, pub liq_up: f64, pub avg_l: Option<f64>, pub tot: f64, pub oi: f64, pub row: f64, pub l_t: f64, pub s_t: f64, pub n_vis: f64, pub out_n: f64 }
/// 414 ppTop -- (가격, 수량, 지금가 대비 %) · 같으면 먼저 넣은 칸
fn pp_top(m: &[(i64, f64)], row: f64, p: f64) -> Option<(f64, f64, f64)> {
    let mut b: Option<(i64, f64)> = None;
    for &(k, q) in m { if b.is_none_or(|b| q > b.1) { b = Some((k, q)); } }
    b.map(|(k, q)| ((k as f64 + 0.5) * row, q, ((k as f64 + 0.5) * row / p - 1.0) * 100.0))
}
/// 81 px
fn pxs(v: f64, dp: usize) -> String { if v >= 1000.0 { fixed(v, 0) } else { fixed(v, dp) } }
const LANES: [(&str, &str, f64); 4] = [("xcvd", "CVD · 거래소별", 5.0), ("xoi", "OI · 거래소별", 3.0), ("xfund", "펀딩 · 거래소별", 2.0), ("delta", "델타", 0.0)];
const F_BASE: f64 = 1e-4;
/// 15 ASSET_CFG(행 단계 · 테두리 칸 · 자릿수 · 이름)
fn acfg(a: &str) -> Option<(&'static [f64; 11], f64, usize)> {
    Some(match a {
        "eth" => (&[1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0, 250.0, 500.0], 25.0, 2),
        "xrp" => (&[0.0005, 0.001, 0.0025, 0.005, 0.01, 0.0125, 0.025, 0.05, 0.1, 0.125, 0.25], 0.0125, 4),
        "btc" => (&[30.0, 60.0, 150.0, 300.0, 600.0, 750.0, 1500.0, 3000.0, 6000.0, 7500.0, 15000.0], 750.0, 0),
        "sndk" => (&[0.5, 1.0, 2.5, 5.0, 10.0, 12.5, 25.0, 50.0, 100.0, 125.0, 250.0], 12.5, 2),
        "soxl" => (&[0.03, 0.06, 0.15, 0.3, 0.6, 0.75, 1.5, 3.0, 6.0, 7.5, 15.0], 0.75, 2),
        "skhynix" => (&[0.4, 0.8, 2.0, 4.0, 8.0, 10.0, 20.0, 40.0, 80.0, 100.0, 200.0], 10.0, 2),
        "mu" => (&[0.3, 0.6, 1.5, 3.0, 6.0, 7.5, 15.0, 30.0, 60.0, 75.0, 150.0], 7.5, 2),
        _ => return None,
    })
}
pub fn asset_on(a: &str) -> bool { acfg(a).is_some() }
fn coin(a: &str) -> String { a.to_uppercase() }
fn per(p: &str) -> (&'static str, f64, f64) { if p == "4h" { ("4h", 12.0, 3.0) } else { ("daily", 30.0, 7.0) } } // 이름 조각 · 기본 범위 · 최소 범위

// ── 숫자 모양(72-82 · 448) ──
fn usd(v: f64) -> String {
    let (a, s) = (v.abs(), if v < 0.0 { "−" } else { "" });
    if a >= 1e9 { format!("{s}${}B", fixed(a / 1e9, 2)) } else if a >= 1e6 { format!("{s}${}M", fixed(a / 1e6, 1)) } else if a >= 1e3 { format!("{s}${}k", fixed(a / 1e3, 0)) } else { format!("{s}${}", fixed(a, 0)) }
}
fn sgn_usd(v: f64) -> String { format!("{}{}", if v > 0.0 { "+" } else { "" }, usd(v)) }
fn cqty(v: f64) -> String {
    if v >= 9.95e5 { format!("{}M", fixed(v / 1e6, 1)) } else if v >= 9950.0 { format!("{}k", round(v / 1e3)) } else if v >= 1e3 { format!("{}k", fixed(v / 1e3, 1)) } else if v >= 99.95 { fixed(v, 0) } else { fixed(v, 1) }
}
fn qty(v: f64) -> String { if v >= 1e6 { format!("{}M", fixed(v / 1e6, 2)) } else if v >= 1e3 { format!("{}k", fixed(v / 1e3, 1)) } else { fixed(v, if v >= 10.0 { 0 } else { 1 }) } }
fn fmt_f(v: f64) -> String {
    let a = (v * 100.0).abs();
    let t = fixed(a, if a < 0.0001 { 5 } else { 4 });
    if t.parse::<f64>().unwrap_or(0.0) == 0.0 { "0%".into() } else { format!("{}{t}%", if v >= 0.0 { "+" } else { "−" }) }
}
fn nice_step(raw: f64) -> f64 { let p = 10f64.powf(raw.log10().floor()); let m = raw / p; (if m <= 1.0 { 1.0 } else if m <= 2.0 { 2.0 } else if m <= 2.5 { 2.5 } else if m <= 5.0 { 5.0 } else { 10.0 }) * p }
/// 636 inkOn(바탕 밝기 → 글자색)
fn ink_on(c: &str) -> &'static str {
    let c = c.trim();
    let rgb = if let Some(h) = c.strip_prefix('#').filter(|h| (h.len() == 3 || h.len() == 6) && h.chars().all(|q| q.is_ascii_hexdigit())) {
        let h: String = if h.len() == 3 { h.chars().flat_map(|q| [q, q]).collect() } else { h.into() };
        let p = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).unwrap() as f64;
        Some((p(0), p(2), p(4)))
    } else { None };
    match rgb { Some((r, g, b)) if 0.299 * r + 0.587 * g + 0.114 * b > 128.0 => "#111318", Some(_) => "#ffffff", None => "#111318" }
}
fn density(t: f64) -> String { match crate::rem::density(t) { Col::Rgb(r, g, b) => format!("rgb({r},{g},{b})"), _ => unreachable!() } }

impl St {
    fn n(&self) -> usize { self.d.as_ref().map_or(0, |d| d.d.len()) }
    fn has_fund(&self) -> bool { self.x.as_ref().and_then(|x| x["bn_fund"].as_object()).is_some_and(|o| !o.is_empty()) }
    fn lanes_now(&self) -> Vec<(&'static str, f64)> { LANES.iter().filter(|l| l.0 != "xfund" || self.has_fund()).map(|l| (l.0, l.2)).collect() }
    /// 232 layout
    pub fn layout(&self, w: f64, h: f64) -> Lay {
        let narrow = w < 560.0;
        let (l, r, axis_h, gap) = (8.0, if narrow { 52.0 } else { 66.0 }, 26.0, 8.0);
        let mut lane_h = 30f64.max(round((h - axis_h) * if narrow { 0.07 } else { 0.055 }));
        let mut ln = self.lanes_now();
        let big = self.lanes_big && self.period == "1d" && ln.iter().any(|l| l.0.starts_with('x'));
        if big { ln = ln.into_iter().filter(|l| l.0.starts_with('x')).map(|l| (l.0, if l.0 == "xoi" { 5.0 } else if l.0 == "xcvd" { 4.0 } else { 2.0 })).collect(); }
        let u = |x: f64| if x == 0.0 { 1.0 } else { x };
        let units: f64 = ln.iter().map(|l| u(l.1)).sum();
        let fixd = axis_h + ln.len() as f64 * gap + 6.0;
        lane_h = if big { 14f64.max(((h - fixd - 48f64.max(round(0.1 * (h - axis_h)))) / units).floor()) }
                 else { (if h < 360.0 { 6f64 } else { 14.0 }).max(lane_h.min(((h - fixd - 0.55 * (h - axis_h)) / units).floor())) };
        let price_h = h - fixd - units * lane_h;
        let mut lanes = [None; 4];
        let mut y = 6.0 + price_h + gap;
        for (k, un) in &ln { let hh = round(lane_h * u(*un)); lanes[LANES.iter().position(|q| q.0 == *k).unwrap()] = Some((y, hh)); y += hh + gap; }
        let pw = if narrow { 56.0 } else { 160.0 };
        Lay { w, h, l, r, pw, plot_w: w - l - r - pw, top: 6.0, price_h, axis_y: h - axis_h, narrow, big, lanes }
    }
    fn row_for(&self, lo: f64, hi: f64, pane_h: f64) -> f64 {
        let want = (hi - lo) / 1f64.max(pane_h / 11.0);
        let st = acfg(&self.asset).unwrap().0;
        st.iter().copied().find(|s| *s >= want).unwrap_or(st[10])
    }
    fn min_span(&self) -> f64 { per(self.period).2 }
    pub fn clamp_view(&mut self) {
        let n = self.n() as f64;
        self.span = self.min_span().max(self.span.min(n + 4.0));
        self.i0 = (-self.span * 0.6).max(self.i0.min(n - self.span * 0.4));
    }
    /// 965 setView
    pub fn set_view(&mut self, span: Option<f64>) {
        let n = self.n() as f64;
        self.span = span.unwrap_or(n + 2.0);
        self.i0 = n - self.span + 1.5f64.min(self.span * 0.1);
        self.y_off = 0.0;
        self.clamp_view();
    }
    fn def_span(&self, w: f64) -> f64 { if self.period == "4h" && w > 0.0 && w < 560.0 { 3.0 } else { per(self.period).1 } }
    fn key(row: f64, d: &str) -> String { format!("{row}|{d}") }

    /// 289 draw() -- 캔버스 w×h · 반환 = 명령 목록(보이는 범위는 self.view 에)
    pub fn draw(&mut self, w: f64, h: f64, tz_off_min: i64, m: &dyn Fn(&str, f64, u16) -> f64) -> Vec<Op> {
        let Some(d) = self.d.clone() else { return vec![] };
        if !self.on || w <= 0.0 { return vec![]; }
        let gg = self.layout(w, h);
        let mut g = G::new(m);
        let n = d.d.len();
        let bw = gg.plot_w / self.span;
        let (l, i0) = (gg.l, self.i0);
        let x_of = |i: usize| l + (i as f64 - i0 + 0.5) * bw;
        let a = 0f64.max(self.i0.floor()) as usize;
        let bi = (n as f64 - 1.0).min((self.i0 + self.span).ceil());
        if bi < a as f64 { return vec![]; }
        let b = bi as usize;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in a..=b { lo = lo.min(d.l[i]); hi = hi.max(d.h[i]); }
        let pad = { let p = (hi - lo) * 0.05; if p == 0.0 { 1.0 } else { p } };
        lo = 0f64.max(lo - pad); hi += pad;
        lo += self.y_off; hi += self.y_off;
        let (top, ph) = (gg.top, gg.price_h);
        let y_of = |p: f64| top + (hi - p) / (hi - lo) * ph;
        let cell_min = if self.period == "4h" { if gg.narrow { 6.0 } else { 16.0 } } else if gg.narrow { 24.0 } else { 34.0 };
        let (cell_mode, row) = (bw >= cell_min, self.row_for(lo, hi, ph));
        if cell_mode || b - a < 399 { self.schedule_cells(row, a, b); }
        self.schedule_heat(row, a, b);
        self.view = Some(View { g: gg, a, b, lo, hi, bw, row, cell_mode });

        g.save();
        g.begin(); g.rect(l, 0.0, gg.plot_w, h); g.clip();
        g.save(); g.begin(); g.rect(l, top, gg.plot_w, ph); g.clip();
        let step = nice_step((hi - lo) / 3f64.max(ph / 60.0));
        (g.s.stroke, g.s.a, g.s.lw) = ("--line".into(), 0.82, 1.0);
        let mut p = (lo / step).ceil() * step;
        while p <= hi { let y = round(y_of(p)) + 0.5; g.line(l, y, l + gg.plot_w, y); p += step; }
        g.s.a = 1.0;
        if self.heat_on { self.draw_heat(&mut g, &gg, &d, a, b, row, &x_of, bw, &y_of); }
        let (mut va, mut vb) = (0f64.max((self.i0 - 0.5).ceil()) as usize, (n as f64 - 1.0).min((self.i0 + self.span - 0.5).floor()));
        if vb < va as f64 { (va, vb) = (a, b as f64); }
        self.draw_liq_wall(&mut g, &gg, row, &y_of, va, vb as usize);
        for i in a..=b {
            let x = x_of(i);
            let col = if d.c[i] >= d.o[i] { "--good" } else { "--bad" };
            let cell = if cell_mode { self.cells.get(&Self::key(row, &d.d[i])).cloned().flatten() } else { None };
            if let Some(c) = cell.as_ref().filter(|c| !c.1.is_empty()) { draw_cells(&mut g, c, row, x, bw, &y_of, &d, i); }
            else if bw >= 4.0 {
                let ww = 1f64.max((bw * 0.62).min(26.0));
                let (y1, y2) = (y_of(d.o[i].max(d.c[i])), y_of(d.o[i].min(d.c[i])));
                (g.s.stroke, g.s.lw) = (col.into(), 1.0);
                g.line(round(x) + 0.5, y_of(d.h[i]), round(x) + 0.5, y_of(d.l[i]));
                (g.s.fill, g.s.a) = (col.into(), 0.85); g.fill_rect(x - ww / 2.0, y1, ww, 1f64.max(y2 - y1)); g.s.a = 1.0;
            } else {
                (g.s.stroke, g.s.lw) = (col.into(), 1f64.max(bw * 0.8));
                g.line(x, y_of(d.h[i]), x, y_of(d.l[i]));
            }
            if d.part.get(i).copied().flatten() == Some(1.0) {
                g.s.dash = vec![3.0, 3.0]; (g.s.stroke, g.s.lw) = ("--muted".into(), 1.0);
                g.stroke_rect(x - bw * 0.47, y_of(d.h[i]) - 2.0, bw * 0.94, y_of(d.l[i]) - y_of(d.h[i]) + 4.0); g.s.dash = vec![];
            }
        }
        g.restore();
        let mut after: Vec<Vec<Tag>> = vec![];
        self.draw_lanes(&mut g, &gg, &d, a, b, &x_of, bw, tz_off_min, &mut after);
        if let Some((hi_i, hy)) = self.hover.filter(|q| q.0 >= a as i64 && q.0 <= b as i64) {
            (g.s.stroke, g.s.a, g.s.lw) = ("--muted".into(), 0.55, 1.0); g.s.dash = vec![2.0, 3.0];
            let hx = round(x_of(hi_i as usize)) + 0.5;
            g.line(hx, 0.0, hx, gg.axis_y);
            if hy < top + ph { let y = round(hy) + 0.5; g.line(l, y, l + gg.plot_w, y); }
            g.s.dash = vec![]; g.s.a = 1.0;
        }
        g.restore();
        for tags in after { draw_tags(&mut g, &gg, &tags); }
        self.draw_profile(&mut g, &gg, a, b, row, &y_of);
        let dp = acfg(&self.asset).unwrap().2;
        let pxf = |v: f64| if v >= 1000.0 { fixed(v, 0) } else { fixed(v, dp) };
        let last = d.c[n - 1];
        let last_y = if last >= lo && last <= hi { y_of(last) } else { -99.0 };
        g.font(600, 12.0); (g.s.align, g.s.base) = ("left", "middle");
        let ax = l + gg.plot_w + gg.pw + 6.0;
        let mut p = (lo / step).ceil() * step;
        while p <= hi { if (y_of(p) - last_y).abs() > 14.0 { g.halo(&pxf(p), ax, y_of(p), "--muted"); } p += step; }
        if last >= lo && last <= hi { g.font(700, 13.0); g.halo(&pxf(last), ax, y_of(last), "--text"); }
        if self.period == "4h" { draw_dates4h(&mut g, &gg, &d, a, b, &x_of, bw, tz_off_min); } else { draw_dates(&mut g, &gg, &d, a, b, &x_of, bw); }
        g.ops
    }

    /// 384 loadPP -- 보이는 봉 [첫 봉 시작, 마지막 봉 끝) 을 바란다(받기는 pump)
    fn load_pp(&mut self, a: usize, b: usize) {
        let d = self.d.as_ref().unwrap();
        let ks = |k: &str| iso_ms(&if k.len() > 10 { format!("{k}:00:00Z") } else { format!("{k}T00:00:00Z") }).unwrap_or(0.0) / 1000.0;
        let (f, t) = (ks(&d.d[a]), ks(&d.d[b]) + if self.period == "4h" { 14400.0 } else { 86400.0 });
        self.pp_want = Some((format!("{}|{f}|{t}", self.asset), format!("asset={}&from_s={f}&to_s={t}", self.asset), b - a + 1, f, t));
    }
    /// 398 ppCalc -- 청산가 = 진입가 × (1 ∓ 1/레버리지 ± 0.5%) · 레버리지 6가지 같은 비중 · 지난 청산가는 뺀다
    fn pp_calc(&self, row: f64) -> Option<PpR> {
        let j = self.pp.as_ref()?;
        let w = &j["win"]["range"];
        let p = j["price"].as_f64().filter(|p| *p > 0.0)?;
        if !w["long"].is_object() || !w["short"].is_object() { return None; }
        let bw = j["bw"].as_f64().unwrap_or(0.0);
        let n_vis = j["nVis"].as_f64().unwrap_or(0.0);
        let (from, first) = (j["from_s"].as_f64().unwrap_or(0.0), w["first_s"].as_f64().filter(|v| *v != 0.0));
        let out_n = match first { Some(fs) if from < fs => n_vis.min(((fs - from) / if self.period == "4h" { 14400.0 } else { 86400.0 }).floor()), _ => 0.0 };
        let mut r = PpR { p, liq_l: vec![], liq_s: vec![], l_dn: 0.0, liq_dn: 0.0, liq_up: 0.0, avg_l: w["long"]["avg"].as_f64(), tot: w["tot"].as_f64().unwrap_or(0.0), oi: j["oi"].as_f64().unwrap_or(f64::NAN),
                         row, l_t: w["long"]["tot"].as_f64().unwrap_or(0.0), s_t: w["short"]["tot"].as_f64().unwrap_or(0.0), n_vis, out_n };
        let add = |m: &mut Vec<(i64, f64)>, price: f64, q: f64| { let k = (price / row + 1e-9).floor() as i64; match m.iter_mut().find(|e| e.0 == k) { Some(e) => e.1 += q, None => m.push((k, q)) } };
        for (side, is_l) in [("long", true), ("short", false)] {
            let dd = &w[side];
            let lo = dd["lo"].as_f64().unwrap_or(0.0);
            for (i, q) in dd["vals"].as_array().into_iter().flatten().enumerate() {
                let q = q.as_f64().unwrap_or(0.0);
                if !(q > 0.0) { continue; }
                let e = (lo + i as f64 + 0.5) * bw;
                let wq = q / PP_LEVS.len() as f64;
                if is_l && e < p { r.l_dn += q; }
                for lv in PP_LEVS {
                    let lp = if is_l { e * (1.0 - 1.0 / lv + PP_MMR) } else { e * (1.0 + 1.0 / lv - PP_MMR) };
                    if is_l && lp < p { add(&mut r.liq_l, lp, wq); r.liq_dn += wq; }
                    if !is_l && lp > p { add(&mut r.liq_s, lp, wq); r.liq_up += wq; }
                }
            }
        }
        Some(r)
    }
    /// 416 drawLiqWall -- 아래 빨강 = 롱 청산 대기 · 위 초록 = 숏 청산 대기(가격 칸 자르기 안 · 봉 뒤) · 가장 큰 칸 이름표
    fn draw_liq_wall(&mut self, g: &mut G, gg: &Lay, row: f64, y_of: &dyn Fn(f64) -> f64, a: usize, b: usize) {
        self.load_pp(a, b);
        let r = if self.pp.as_ref().is_some_and(|j| j["asset"].as_str() == Some(&self.asset)) { self.pp_calc(row) } else { None };
        self.pp_r = r.clone();
        let Some(r) = r else { return };
        let (xr, ww, top) = (gg.l + gg.plot_w, (if gg.narrow { 120f64 } else { 240.0 }).min(gg.plot_w * 0.22), gg.top);
        let bot = top + gg.price_h;
        let mx = r.liq_l.iter().chain(&r.liq_s).fold(1e-9f64, |m, e| m.max(e.1));
        for (m, c) in [(&r.liq_l, "--bad"), (&r.liq_s, "--good")] {
            for &(k, q) in m {
                let (yt, yb) = (top.max(y_of((k + 1) as f64 * row)), bot.min(y_of(k as f64 * row)));
                if yb - yt < 1.0 { continue; }
                let w = ww * q / mx;
                (g.s.fill, g.s.a) = (c.into(), 0.42); g.fill_rect(xr - w, yt + 0.5, w, 1f64.max(yb - yt - 1.0)); g.s.a = 1.0;
            }
        }
        let dp = acfg(&self.asset).unwrap().2;
        g.font(700, 11.0); (g.s.align, g.s.base) = ("right", "middle");
        for (t, c, nm) in [(pp_top(&r.liq_l, row, r.p), "--bad", "롱 청산"), (pp_top(&r.liq_s, row, r.p), "--good", "숏 청산")] {
            let Some(t) = t else { continue };
            let y = y_of(t.0);
            if y < top + 8.0 || y > bot - 8.0 { continue; }
            g.halo(&format!("{nm} {} · {}{}% · {}", pxs(t.0, dp), if t.2 >= 0.0 { "+" } else { "" }, fixed(t.2, 1), usd(t.1 * r.p)), xr - ww * t.1 / mx - 6.0, y, c);
        }
        (g.s.align, g.s.base) = ("left", "top");
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_heat(&self, g: &mut G, gg: &Lay, d: &Days, a: usize, b: usize, row: f64, x_of: &dyn Fn(usize) -> f64, bw: f64, y_of: &dyn Fn(f64) -> f64) {
        let get = |row: f64, i: usize| self.heat.get(&Self::key(row, &d.d[i])).and_then(|h| h.as_ref());
        let mut vals: Vec<f64> = vec![];
        for i in a..=b { if let Some(h) = get(row, i) { vals.extend(h.1.iter().copied().filter(|v| *v > 0.0)); } }
        if vals.is_empty() { return; }
        vals.sort_by(f64::total_cmp);
        let clip = { let v = vals[(vals.len() - 1).min((vals.len() as f64 * 0.98).floor() as usize)]; if v == 0.0 { 1.0 } else { v } };
        g.save(); g.begin(); g.rect(gg.l, gg.top, gg.plot_w, gg.price_h); g.clip();
        for i in a..=b {
            let Some(h) = get(row, i) else { continue };
            let (x0, x1) = ((x_of(i) - bw / 2.0).floor(), (x_of(i) + bw / 2.0).ceil());
            for (k, v) in h.1.iter().enumerate() {
                let t = 1f64.min(v / clip);
                if !(t > 0.0) { continue; }
                let (tp, bt) = (y_of(h.0 + (k as f64 + 1.0) * row).floor(), y_of(h.0 + k as f64 * row).ceil());
                g.s.a = 0.85 * t.powf(2.5); g.s.fill = density(t); g.fill_rect(x0, tp, x1 - x0, 1f64.max(bt - tp));
            }
        }
        g.s.a = 1.0;
        let row = acfg(&self.asset).unwrap().1;
        if bw >= 10.0 {
            for i in a..=b {
                let Some(h) = get(row, i) else { continue };
                let cl = d.c[i];
                let oi_usd = d.oi.get(i).copied().flatten().map(|o| o * cl);
                let (bx0, bxw) = ((x_of(i) - bw / 2.0).floor() + 1.0, bw.ceil() - 2.0);
                for up in [true, false] {
                    let mut ks: Vec<usize> = (0..h.2.len()).filter(|&j| h.2[j] > 0.0 && (h.0 + (j as f64 + 0.5) * row >= cl) == up).collect();
                    ks.sort_by(|x, y| h.2[*y].total_cmp(&h.2[*x]));
                    for &j in ks.iter().take(2) {
                        let (yt, yb) = (y_of(h.0 + (j as f64 + 1.0) * row).floor(), y_of(h.0 + j as f64 * row).ceil());
                        (g.s.stroke, g.s.lw) = ((if up { "--good" } else { "--bad" }).into(), 2.0);
                        g.stroke_rect(bx0 + 1.0, yt + 1.0, bxw - 2.0, 2f64.max(yb - yt - 2.0));
                        let fs = 10f64.min((yb - yt - 2.0).floor());
                        if fs >= 8.0 {
                            let txt = match oi_usd.filter(|o| *o != 0.0) {
                                None => format!("{}%", fixed(h.2[j] * 100.0, 1)),
                                Some(o) => { let v = h.2[j] * 2.0 * o; if v >= 1e9 { format!("{}B", fixed(v / 1e9, 1)) } else if v >= 1e6 { format!("{}M", round(v / 1e6)) } else { format!("{}k", round(v / 1e3)) } }
                            };
                            g.font(700, fs); (g.s.align, g.s.base) = ("center", "middle");
                            if g.measure(&txt) <= bxw - 6.0 { g.halo(&txt, bx0 + bxw / 2.0, (yt + yb) / 2.0, "--text"); }
                        }
                    }
                }
            }
        }
        g.restore();
    }

    /// 537 profAgg → (입력 차례 칸들, got, n, tot, dMax, pocK, vaHi, vaLo)
    fn prof_agg(&self, a: usize, b: usize, row: f64) -> (Vec<(i64, [f64; 2])>, usize, usize, f64, f64, Option<i64>, i64, i64) {
        let d = self.d.as_ref().unwrap();
        let (mut keys, mut agg): (Vec<i64>, HashMap<i64, [f64; 2]>) = (vec![], HashMap::new());
        let mut got = 0;
        for i in a..=b {
            let Some(c) = self.cells.get(&Self::key(row, &d.d[i])) else { continue };
            got += 1;
            let Some(c) = c else { continue };
            let k0 = round(c.0 / row) as i64;
            for j in 0..c.1.len() {
                let (bq, sq) = (c.1[j], c.2[j]);
                if bq + sq == 0.0 || (bq + sq).is_nan() { continue; }
                let e = agg.entry(k0 + j as i64).or_insert_with(|| { keys.push(k0 + j as i64); [0.0, 0.0] });
                e[0] += bq + sq; e[1] += bq - sq;
            }
        }
        let (mut tot, mut dmax, mut poc, mut sum, mut klo, mut khi) = (0.0, 0f64, None, 0.0, i64::MAX, i64::MIN);
        for k in &keys { let e = agg[k]; sum += e[0]; if e[0] > tot { tot = e[0]; poc = Some(*k); } dmax = dmax.max(e[1].abs()); klo = klo.min(*k); khi = khi.max(*k); }
        let (mut up, mut dn, mut acc) = (poc.unwrap_or(0), poc.unwrap_or(0), tot);
        while poc.is_some() && acc < 0.7 * sum && (up < khi || dn > klo) {
            let u = if up < khi { agg.get(&(up + 1)).map_or(0.0, |e| e[0]) } else { -1.0 };
            let dd = if dn > klo { agg.get(&(dn - 1)).map_or(0.0, |e| e[0]) } else { -1.0 };
            if u >= dd { up += 1; acc += u.max(0.0); } else { dn -= 1; acc += dd.max(0.0); }
        }
        (keys.iter().map(|k| (*k, agg[k])).collect(), got, b - a + 1, tot, dmax, poc, up, dn)
    }
    fn draw_profile(&self, g: &mut G, gg: &Lay, a: usize, b: usize, row: f64, y_of: &dyn Fn(f64) -> f64) {
        let (x0, pw) = (gg.l + gg.plot_w + 6.0, gg.pw - 12.0);
        let (mid, top, bot) = (x0 + pw / 2.0, gg.top, gg.top + gg.price_h);
        g.font(700, if gg.narrow { 10.0 } else { 11.0 }); (g.s.align, g.s.base) = ("left", "top");
        if b - a >= 399 { g.halo(if gg.narrow { "400봉↑" } else { "체결 · 델타 — 400봉 넘음" }, x0, top + 2.0, "--muted"); return; }
        let (agg, got, n, tot, dmax, poc, va_hi, va_lo) = self.prof_agg(a, b, row);
        g.save(); g.begin(); g.rect(x0 - 2.0, top, pw + 4.0, gg.price_h); g.clip();
        if tot > 0.0 {
            let (vt, vb) = (top.max(y_of((va_hi as f64 + 1.0) * row)), bot.min(y_of(va_lo as f64 * row)));
            if vb > vt { (g.s.fill, g.s.a) = ("--accent".into(), 0.07); g.fill_rect(x0, vt, pw, vb - vt); g.s.a = 1.0; }
            for (k, e) in &agg {
                let (yt, yb) = (top.max(y_of((*k as f64 + 1.0) * row)), bot.min(y_of(*k as f64 * row)));
                if yb - yt < 1.0 { continue; }
                let hh = 1f64.max(yb - yt - 1.0);
                let ow = (pw / 2.0 - 1.0) * e[0] / tot;
                let dw = if dmax > 0.0 { (pw / 2.0 - 1.0) * e[1].abs() / dmax } else { 0.0 };
                if ow > 0.5 {
                    (g.s.fill, g.s.a) = ("--amber".into(), if Some(*k) == poc { 0.7 } else { 0.5 }); g.fill_rect(mid - 1.0 - ow, yt + 0.5, ow, hh); g.s.a = 1.0;
                    if Some(*k) == poc { (g.s.stroke, g.s.a, g.s.lw) = ("--text".into(), 0.9, 1.2); g.stroke_rect(mid - 1.0 - ow, yt + 0.5, ow, hh); g.s.a = 1.0; }
                }
                if dw > 0.5 { (g.s.fill, g.s.a) = ((if e[1] >= 0.0 { "--good" } else { "--bad" }).into(), 0.85); g.fill_rect(mid + 1.0, yt + 0.5, dw, hh); g.s.a = 1.0; }
            }
            (g.s.stroke, g.s.lw) = ("--soft-line".into(), 1.0); g.line(round(mid) + 0.5, top, round(mid) + 0.5, bot);
        }
        g.restore();
        g.halo(if gg.narrow { "체결·델타" } else { "체결 · 델타" }, x0, top + 2.0, "--muted");
        if got < n { g.s.base = "bottom"; g.halo(&format!("칸 받는 중 {got}/{n}"), x0, bot - 2.0, "--muted"); g.s.base = "top"; }
    }

    /// 642 xSeries -- (이름, 짧은 이름, 색, 점선, 종류, 묶음, 값)
    fn x_series(&self, a: usize, b: usize) -> Vec<Se> {
        let d = self.d.as_ref().unwrap();
        let nul = Value::Null;
        let x = self.x.as_ref().unwrap_or(&nul);
        let m = |key: &str| (a..=b).map(|i| x[key][&d.d[i]].as_f64()).collect::<Vec<_>>();
        let mk = |f: &dyn Fn(usize) -> Option<f64>| (a..=b).map(f).collect::<Vec<_>>();
        let (bn, okx, byb) = ("#f0b90b", "#d65bd6", "#4c8dff");
        let se = |n: &'static str, col: &'static str, dash: bool, kind: &'static str, grp: &'static str, v: Vec<Option<f64>>| Se { n: n.into(), col: col.into(), dash, kind, grp, sum: false, v };
        vec![
            se("바이낸스 선물", bn, false, "cvd", "fut", mk(&|i| Some(d.bv[i] - d.sv[i]))),
            se("OKX 선물", okx, false, "cvd", "fut", m("okx_fut")),
            se("바이낸스 현물", bn, true, "cvd", "spot", m("bn_spot")),
            se("OKX 현물", okx, true, "cvd", "spot", m("okx_spot")),
            se("바이낸스", bn, false, "oi", "", mk(&|i| d.oi.get(i).copied().flatten())),
            se("OKX", okx, false, "oi", "", mk(&|i| { let o = x["okx_oi"][&d.d[i]].as_f64(); let q = d.bq[i] + d.sq[i]; o.filter(|_| q > 0.0).map(|o| o / ((d.bv[i] + d.sv[i]) / q)) })),
            se("Bybit", byb, false, "oi", "", mk(&|i| { let o = x["bybit_oi"][&d.d[i]].as_f64(); let c0 = x["px"][&d.d[i]].as_f64().filter(|c| *c != 0.0); o.and_then(|o| c0.map(|c| o / c)) })),
            se("바이낸스", bn, false, "fund", "", m("bn_fund")),
            se("OKX", okx, false, "fund", "", m("okx_fund")),
            se("Bybit", byb, false, "fund", "", m("bybit_fund")),
        ]
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_x(&self, g: &mut G, gg: &Lay, a: usize, b: usize, x_of: &dyn Fn(usize) -> f64, k: &str, name: &str, y: f64, h: f64, after: &mut Vec<Vec<Tag>>) {
        let want = if k == "xoi" { "oi" } else if k == "xfund" { "fund" } else { "cvd" };
        let pick: Vec<Se> = self.x_series(a, b).into_iter().filter(|s| s.kind == want).collect();
        let mut lines: Vec<(Se, Vec<Option<f64>>)> = pick.iter().map(|s| (s.clone(), if s.kind == "fund" { s.v.clone() } else { x_cum(s.kind, &s.v) })).filter(|l| l.1.iter().any(Option::is_some)).collect();
        if k == "xcvd" {
            for (gp, nm, col) in [("fut", "선물 합", "--text"), ("spot", "현물 합", "--spot")] {
                let mem: Vec<&Se> = pick.iter().filter(|s| s.grp == gp).collect();
                if mem.len() < 2 { continue; }
                let mut acc = 0.0;
                let c: Vec<Option<f64>> = (0..mem[0].v.len()).map(|j| if mem.iter().any(|s| s.v[j].is_none()) { None } else { acc += mem.iter().map(|s| s.v[j].unwrap()).sum::<f64>(); Some(acc) }).collect();
                if c.iter().any(Option::is_some) { lines.push((Se { n: nm.into(), col: col.into(), dash: false, kind: "", grp: "", sum: true, v: vec![] }, c)); }
            }
        }
        if k == "xoi" && pick.len() > 1 {
            let sc = x_cum("oi", &oi_sum(&pick));
            if sc.iter().any(Option::is_some) { lines.push((Se { n: "합산".into(), col: "--text".into(), dash: false, kind: "", grp: "", sum: true, v: vec![] }, sc)); }
        }
        let (top, hh) = (y + 18.0, h - 22.0);
        let (mut lo, mut hi) = (0f64, 0f64);
        for l in &lines { for v in l.1.iter().flatten() { lo = lo.min(*v); hi = hi.max(*v); } }
        if k == "xfund" { hi = hi.max(F_BASE * 1.2); }
        g.font(700, 12.0); (g.s.align, g.s.base) = ("left", "top");
        g.halo(name, gg.l + 4.0, y + 4.0, "--muted");
        let tw = g.measure(name) + 8.0;
        let c = coin(&self.asset);
        let desc = if k == "xfund" { (if gg.narrow { "그날 평균 · 점선 0.01%" } else { "그날 정산 평균(8시간마다 · %) · 점선 = 기본 0.01%(선물 ≈ 현물) · 아래 = 선물 할인(숏이 급함) · 위 = 선물 웃돈(롱이 급함)" }).to_string() }
            else if k == "xoi" { if gg.narrow { format!("보이는 첫 날 대비 {c}") } else { format!("보이는 첫 날 대비 미결제약정 변화({c} 수량 · 점선 0 = 첫 날 · 그날 절대값은 툴팁) · 굵은 선 = 세 거래소 합산 · 노랑 바이낸스 · 분홍 OKX · 파랑 Bybit · 오른쪽 값 = 마우스 올린 날") } }
            else { format!("{}{}", if gg.narrow { format!("{}봉 누적", b - a + 1) } else { format!("보이는 {}봉 누적 · 실선 선물 · 점선 현물 · 굵은 선 = 합(모든 원천이 있는 날)", b - a + 1) },
                           if self.x.is_none() && self.period == "1d" { " · 불러오는 중" } else { "" }) };
        g.halo(&desc, gg.l + 4.0 + tw, y + 4.0, "--muted");
        if !(hi > lo) { return; }
        let yv = |v: f64| top + hh - (v - lo) / (hi - lo) * hh;
        g.s.stroke = "--line".into(); g.s.dash = vec![2.0, 3.0]; g.s.lw = 1.0; let y0 = round(yv(0.0)) + 0.5; g.line(gg.l, y0, gg.l + gg.plot_w, y0); g.s.dash = vec![];
        let hj = self.hover.filter(|q| q.0 >= a as i64 && q.0 <= b as i64).map(|q| q.0 as usize - a);
        if k == "xfund" { g.s.stroke = "--muted".into(); g.s.dash = vec![5.0, 4.0]; let yb = round(yv(F_BASE)) + 0.5; g.line(gg.l, yb, gg.l + gg.plot_w, yb); g.s.dash = vec![]; }
        let mut tags: Vec<Tag> = vec![];
        for (se, cv) in &lines {
            (g.s.stroke, g.s.lw, g.s.a) = (se.col.clone(), if se.sum { 2.6 } else { 1.6 }, if se.sum { 1.0 } else { 0.9 }); g.s.dash = if se.dash { vec![5.0, 3.0] } else { vec![] };
            g.begin();
            let (mut pen, mut last) = (false, None);
            for (j, v) in cv.iter().enumerate() { let Some(v) = *v else { pen = false; continue }; let (xx, yy) = (x_of(a + j), yv(v)); if pen { g.lt(xx, yy); } else { g.mv(xx, yy); } pen = true; last = Some(v); }
            g.stroke(); g.s.dash = vec![]; g.s.a = 1.0;
            let tv = match hj { Some(j) => cv[j], None => last };
            if let Some(v) = tv { tags.push(Tag { y: yv(v), ty: 0.0, v, n: se.n.clone(), col: se.col.clone(), dash: se.dash, k: k.to_string() }); }
        }
        tags.sort_by(|p, q| p.y.total_cmp(&q.y));
        let th = 14.0;
        let mut yy0 = top - 2.0;
        for t in tags.iter_mut() { t.ty = yy0.max(t.y - th / 2.0); yy0 = t.ty + th + 1.0; }
        let over = yy0 - (top + hh + 4.0);
        if over > 0.0 { for t in tags.iter_mut() { t.ty -= over; } }
        after.push(tags);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_lanes(&self, g: &mut G, gg: &Lay, d: &Days, a: usize, b: usize, x_of: &dyn Fn(usize) -> f64, bw: f64, _tz: i64, after: &mut Vec<Vec<Tag>>) {
        let w = 1f64.max((bw * 0.62).min(44.0));
        let hi_i = self.hover.map_or(d.d.len() as i64 - 1, |q| q.0);
        for (li, (k, name, _)) in LANES.iter().enumerate() {
            let Some((y, h)) = gg.lanes[li] else { continue };
            (g.s.stroke, g.s.lw) = ("--soft-line".into(), 1.0);
            g.line(gg.l, y + 0.5, gg.l + gg.plot_w, y + 0.5);
            if k.starts_with('x') { self.draw_x(g, gg, a, b, x_of, k, name, y, h, after); continue; }
            // 델타(LANES 의 나머지 하나 -- 값이 늘 있다: 빗금 없음)
            let val = |i: usize| d.bv[i] - d.sv[i];
            let mx = (a..=b).map(|i| val(i).abs()).fold(0f64, f64::max);
            let mid = y + h / 2.0;
            for i in a..=b {
                let (v, x) = (val(i), x_of(i));
                if mx == 0.0 { continue; }
                let hh = (h / 2.0 - 1.0) * v.abs() / mx;
                (g.s.fill, g.s.a) = ((if v >= 0.0 { "--good" } else { "--bad" }).into(), 0.9);
                g.fill_rect(x - w / 2.0, if v >= 0.0 { mid - hh } else { mid }, w, 1f64.max(hh));
                g.s.a = 1.0;
            }
            g.s.stroke = "--line".into(); g.line(gg.l, round(mid) + 0.5, gg.l + gg.plot_w, round(mid) + 0.5);
            g.font(700, 12.0); (g.s.align, g.s.base) = ("left", "top");
            let tw = g.measure(name) + 8.0;
            g.halo(name, gg.l + 4.0, y + 4.0, "--muted");
            let t = if hi_i >= 0 && (hi_i as usize) < d.d.len() { sgn_usd(val(hi_i as usize)) } else { "모름".into() };
            g.halo(&t, gg.l + 4.0 + tw, y + 4.0, "--text");
        }
    }
}

#[derive(Clone)]
struct Se { n: String, col: String, dash: bool, kind: &'static str, grp: &'static str, sum: bool, v: Vec<Option<f64>> }
struct Tag { y: f64, ty: f64, v: f64, n: String, col: String, dash: bool, k: String }
fn x_cum(kind: &str, v: &[Option<f64>]) -> Vec<Option<f64>> {
    let (mut acc, mut base) = (0.0, None);
    v.iter().map(|q| q.map(|q| if kind == "oi" { let b = *base.get_or_insert(q); q - b } else { acc += q; acc })).collect()
}
fn oi_sum(se: &[Se]) -> Vec<Option<f64>> { (0..se[0].v.len()).map(|j| if se.iter().any(|z| z.v[j].is_none()) { None } else { Some(se.iter().map(|z| z.v[j].unwrap()).sum()) }).collect() }
/// 722 S.after -- 오른쪽 이름표(플롯 자르기 밖)
fn draw_tags(g: &mut G, gg: &Lay, tags: &[Tag]) {
    let (th, x0, w) = (14.0, gg.l + gg.plot_w + 6.0, gg.pw - 12.0);
    g.font(700, 10.0); g.s.base = "middle";
    for t in tags {
        (g.s.fill, g.s.a) = (t.col.clone(), if t.dash { 0.78 } else { 0.92 }); g.fill_rect(x0, t.ty, w, th); g.s.a = 1.0;
        g.s.fill = ink_on(&t.col).into(); g.s.align = "left";
        if !gg.narrow { g.text(&t.n, x0 + 3.0, t.ty + th / 2.0 + 0.5, false); }
        g.s.align = "right";
        let v = if t.k == "xfund" { if gg.narrow { fmt_f(t.v).replace('%', "") } else { fmt_f(t.v) } }
                else if t.k == "xoi" { format!("{}{}", if t.v < 0.0 { "−" } else { "+" }, if gg.narrow { cqty(t.v.abs()) } else { qty(t.v.abs()) }) } else { sgn_usd(t.v) };
        g.text(&v, x0 + w - 3.0, t.ty + th / 2.0 + 0.5, false);
    }
    g.s.align = "left"; g.s.base = "top";
}

#[allow(clippy::too_many_arguments)]
fn draw_cells(g: &mut G, cell: &Cell, row: f64, x: f64, bw: f64, y_of: &dyn Fn(f64) -> f64, d: &Days, i: usize) {
    let (lo, buy, sell) = (cell.0, &cell.1, &cell.2);
    let (mut mx, mut top, mut poc) = (0f64, 0.0, 0);
    for k in 0..buy.len() { let t = buy[k] + sell[k]; mx = mx.max(buy[k]).max(sell[k]); if t > top { top = t; poc = k; } }
    let half = bw * 0.46;
    let h_row = 1f64.max(y_of(lo) - y_of(lo + row));
    let (bx, cx, room) = (x - half + 3.0, x + 3.0, half - 6.0);
    let fs = if bw < 70.0 { 9.0 } else { 10.0 };
    g.font(600, fs);
    let txt = h_row >= 9.0 && g.measure("888k") + 4.0 <= room;
    (g.s.stroke, g.s.lw) = ((if d.c[i] >= d.o[i] { "--good" } else { "--bad" }).into(), 1.5);
    g.begin(); g.mv(bx, y_of(d.h[i])); g.lt(bx, y_of(d.l[i]));
    g.mv(bx - 3.0, y_of(d.o[i])); g.lt(bx, y_of(d.o[i])); g.mv(bx, y_of(d.c[i])); g.lt(bx + 3.0, y_of(d.c[i])); g.stroke();
    for k in 0..buy.len() {
        let t = buy[k] + sell[k];
        if t <= 0.0 { continue; }
        let y_top = y_of(lo + (k as f64 + 1.0) * row);
        let h = 1f64.max(h_row - if h_row > 4.0 { 1.0 } else { 0.0 });
        let imb = (buy[k] - sell[k]) / t;
        let (ws, wb) = (room * sell[k] / mx, room * buy[k] / mx);
        g.s.a = 0.42 + 0.5 * imb.abs().powf(0.7);
        g.s.fill = (if imb < 0.0 { "--bad" } else if imb > 0.0 { "--good" } else { "--soft-line" }).into();
        g.fill_rect(cx - ws, y_top, ws, h); g.fill_rect(cx, y_top, wb, h);
        g.s.a = 1.0;
        if k == poc { (g.s.stroke, g.s.lw) = ("--warn".into(), 1.0); g.stroke_rect(cx - room, y_top + 0.5, room * 2.0, h - 1.0); }
        if txt {
            g.font(600, fs); g.s.base = "middle"; g.s.fill = "--text".into();
            g.s.align = "right"; g.text(&cqty(sell[k]), cx - 3.0, y_top + h / 2.0, false);
            g.s.align = "left"; g.text(&cqty(buy[k]), cx + 3.0, y_top + h / 2.0, false);
        }
    }
    (g.s.stroke, g.s.lw) = ("--soft-line".into(), 1.0);
    g.line(cx + 0.5, y_of(d.h[i]), cx + 0.5, y_of(d.l[i]));
}

fn draw_dates(g: &mut G, gg: &Lay, d: &Days, a: usize, b: usize, x_of: &dyn Fn(usize) -> f64, bw: f64) {
    let every = if bw >= 42.0 { 'd' } else if bw >= 7.0 { 'w' } else if bw >= 1.2 { 'm' } else { 'y' };
    let mut last_x = -1e9;
    g.font(700, if gg.narrow { 12.0 } else { 13.0 }); (g.s.align, g.s.base) = ("center", "top");
    for i in a..=b {
        let (k, prev) = (d.d[i].as_str(), if i > 0 { d.d[i - 1].as_str() } else { "" });
        let sl = |s: &str, x: usize, y: usize| s.get(x..y.min(s.len())).unwrap_or("").to_string();
        let lab = match every {
            'd' => Some(sl(k, 5, k.len()).replacen('-', "/", 1)),
            'w' => (iso_ms(&format!("{k}T00:00:00Z")).map(|ms| ((ms / 86_400_000.0).floor() as i64 + 4).rem_euclid(7)) == Some(1)).then(|| sl(k, 5, k.len()).replacen('-', "/", 1)),
            'm' => (sl(k, 0, 7) != sl(prev, 0, 7)).then(|| if sl(k, 5, 7) == "01" { sl(k, 0, 4) } else { format!("{}월", sl(k, 5, 7).parse::<i64>().unwrap_or(0)) }),
            _ => (sl(k, 0, 4) != sl(prev, 0, 4)).then(|| sl(k, 0, 4)),
        };
        let Some(lab) = lab else { continue };
        let x = x_of(i);
        if x - last_x < 52.0 || x < gg.l + 16.0 || x > gg.l + gg.plot_w - 16.0 { continue; }
        g.s.fill = "--muted".into(); g.text(&lab, x, gg.axis_y + 8.0, false); last_x = x;
        (g.s.stroke, g.s.lw) = ("--line".into(), 1.0);
        g.line(round(x) + 0.5, gg.axis_y, round(x) + 0.5, gg.axis_y + 5.0);
    }
}
#[allow(clippy::too_many_arguments)]
fn draw_dates4h(g: &mut G, gg: &Lay, d: &Days, a: usize, b: usize, x_of: &dyn Fn(usize) -> f64, bw: f64, tz: i64) {
    let mut last_x = -1e9;
    g.font(700, if gg.narrow { 12.0 } else { 13.0 }); (g.s.align, g.s.base) = ("center", "top");
    for i in a..=b {
        let k = &d.d[i];
        let day_start = k.get(11..13) == Some("00");
        let loc = iso_ms(&format!("{k}:00:00Z")).map(|ms| iso_of((ms / 1000.0) as i64 - tz * 60)).unwrap_or_default(); // 보는 사람 시계(getMonth·getDate·getHours)
        let (mo, dd, hh) = (loc[5..7].parse::<i64>().unwrap_or(0), loc[8..10].parse::<i64>().unwrap_or(0), &loc[11..13]);
        let t = if day_start { format!("{mo}/{dd}") } else if bw >= 64.0 { format!("{hh}시") } else { continue };
        let x = x_of(i) - bw / 2.0;
        if x - last_x < 52.0 || x < gg.l + 16.0 || x > gg.l + gg.plot_w - 16.0 { continue; }
        g.s.fill = (if day_start { "--text" } else { "--muted" }).into(); g.text(&t, x, gg.axis_y + 8.0, false); last_x = x;
        (g.s.stroke, g.s.lw) = ("--line".into(), 1.0);
        g.line(round(x) + 0.5, gg.axis_y, round(x) + 0.5, gg.axis_y + 5.0);
    }
}

// ── 받기(87-229 · 628) ──
const REFRESH_MS: f64 = 60_000.0;
const H4_HEAT_SPAN_MS: f64 = 60.0 * 4.0 * 3600e3;
impl St {
    fn schedule_cells(&mut self, row: f64, a: usize, b: usize) {
        if self.want == Some((row, a, b)) { return; }
        self.want = Some((row, a, b));
        self.want_at = f64::NAN; // ui 가 지금 시각 + 140ms 로 채운다
    }
    fn schedule_heat(&mut self, row: f64, a: usize, b: usize) {
        if self.heat_want == Some((row, a, b)) { return; }
        self.heat_want = Some((row, a, b));
        self.heat_at = f64::NAN;
    }
    fn base(&self, api: &str) -> String { format!("{api}/api/footprint-{}", per(self.period).0) }
    fn q(&self) -> String { format!("asset={}", self.asset) }
    /// 켜기·끄기(1093 setOn) -- 봉 길이·코인이 바뀌면 받은 것·보던 자리를 비운다
    pub fn set_on(&mut self, on: bool, period: &'static str, asset: &str) {
        let on = on && asset_on(asset);
        if period != self.period || (on && asset != self.asset) {
            self.period = period;
            if on { self.asset = asset.into(); }
            *self = Self { on: self.on, period: self.period, asset: self.asset.clone(), heat_on: self.heat_on, lanes_big: self.lanes_big, ..Default::default() };
        }
        self.on = on;
        if on && self.d.is_none() { self.first = true; }
    }
    /// 받을 것 -- 그리기 뒤에 부른다(140·160ms 미룸은 시각으로)
    pub fn pump(&mut self, now: f64, hidden: bool, api: &str, out: &mut Vec<Req>) -> bool {
        if !self.on { return false; }
        let mut get = |kind, url: String| out.push(Req::Get { kind, url });
        if self.d.is_none() || now - self.days_at >= REFRESH_MS {
            if !self.days_busy && (self.d.is_none() || !hidden) {
                self.days_busy = true; self.days_at = now;
                let since = self.d.as_ref().and_then(|d| d.d.get(d.d.len().saturating_sub(2)).cloned());
                get(Kind::FpdDays, format!("{}?{}{}", self.base(api), self.q(), since.map_or(String::new(), |s| format!("&since={s}"))));
            }
        }
        if self.d.is_none() { return false; }
        if self.period == "1d" && !self.x_busy && (self.x.is_none() || now - self.x_at >= 600_000.0) {
            self.x_busy = true; self.x_at = now;
            get(Kind::FpdX, format!("{api}/api/footprint-daily/xcvd?{}", self.q()));
        }
        if self.pp_t.is_nan() { self.pp_t = now; }
        if let Some((key, q, ..)) = self.pp_want.clone().filter(|w| !self.pp_loading && (w.0 != self.pp_key || now - self.pp_t >= if self.pp.is_some() { 60_000.0 } else { 300_000.0 })) {
            self.pp_loading = true;
            get(Kind::FpdPp, format!("{api}/api/position-profile?{q}"));
            self.pp_key = key; // 받는 동안 같은 범위를 또 묻지 않게(원본은 ppLoading 이 막는다 -- 답이 오면 PPK = 그 키)
        }
        if self.want_at.is_nan() { self.want_at = now + 140.0; }
        if self.heat_at.is_nan() { self.heat_at = now + 160.0; }
        let mut wait = false;
        if let Some((row, a, b)) = self.want {
            if now >= self.want_at && self.cells_busy.is_none() {
                let d = self.d.as_ref().unwrap();
                let miss: Vec<String> = d.d[a..=b.min(d.d.len() - 1)].iter().filter(|k| { let key = Self::key(row, k); !self.cells.contains_key(&key) || self.stale.contains(&format!("c{key}")) }).cloned().collect();
                self.want_at = f64::INFINITY;
                if !miss.is_empty() {
                    get(Kind::FpdCells, format!("{}/cells?{}&from={}&to={}&row={row}", self.base(api), self.q(), miss[0], miss[miss.len() - 1]));
                    self.cells_busy = Some((row, miss));
                }
            } else if now < self.want_at && self.want_at.is_finite() { wait = true; }
        }
        if let Some((row, a, b)) = self.heat_want {
            if now >= self.heat_at && self.heat_busy.is_none() {
                self.heat_at = f64::INFINITY;
                let d = self.d.as_ref().unwrap();
                let days = &d.d[a..=b.min(d.d.len() - 1)];
                let bx = acfg(&self.asset).unwrap().1;
                let rows = if row == bx { vec![row] } else { vec![row, bx] };
                self.heat_q.clear();
                for r in rows {
                    let ks: Vec<String> = days.iter().filter(|k| { let key = Self::key(r, k); !self.heat.contains_key(&key) || self.stale.contains(&format!("h{key}")) }).cloned().collect();
                    for p in heat_chunks(&ks, self.period == "4h") { self.heat_q.push((r, p)); }
                }
                self.next_heat(api, out);
                return wait;
            } else if now < self.heat_at && self.heat_at.is_finite() { wait = true; }
        }
        wait
    }
    fn next_heat(&mut self, api: &str, out: &mut Vec<Req>) {
        if self.heat_busy.is_some() || self.heat_q.is_empty() { return; }
        let (r, p) = self.heat_q.remove(0);
        out.push(Req::Get { kind: Kind::FpdHeat, url: format!("{}/heat?{}&from={}&to={}&row={r}", self.base(api), self.q(), p[0], p[p.len() - 1]) });
        self.heat_busy = Some((r, p));
    }
    /// 응답 -- 실패(None)는 다음 그리기 때 다시
    pub fn on_get(&mut self, kind: Kind, body: Option<&str>, api: &str, out: &mut Vec<Req>) {
        let j: Option<Value> = body.and_then(|b| serde_json::from_str(b).ok());
        match kind {
            Kind::FpdDays => {
                self.days_busy = false;
                let Some(c) = j.and_then(|j| serde_json::from_value::<Days>(j["cols"].clone()).ok()) else { return };
                let old_n = self.n();
                let at_end = old_n > 0 && self.i0 + self.span >= old_n as f64 - 0.5;
                match self.d.as_mut() {
                    Some(dd) if !c.d.is_empty() => {
                        let keep = dd.d.iter().position(|k| *k == c.d[0]).unwrap_or(dd.d.len());
                        macro_rules! cat { ($($f:ident),*) => { $( dd.$f.truncate(keep); dd.$f.extend(c.$f.iter().cloned()); )* } }
                        cat!(d, o, h, l, c, bv, sv, bq, sq, oi, part);
                        let fresh: HashSet<&String> = c.d.iter().collect();
                        for (p, m) in [("c", &self.cells), ("h", &self.heat)] { for k in m.keys() { if fresh.contains(&k[k.find('|').unwrap() + 1..].to_string()) { self.stale.insert(format!("{p}{k}")); } } }
                        (self.want, self.heat_want) = (None, None);
                    }
                    Some(_) => {}
                    None => self.d = Some(c),
                }
                if at_end { self.i0 += self.n() as f64 - old_n as f64; }
            }
            Kind::FpdCells => {
                let Some((row, miss)) = self.cells_busy.take() else { return };
                if let Some(j) = j { for k in miss { let key = Self::key(row, &k); self.cells.insert(key.clone(), cell_of(&j["cells"][&k])); self.stale.remove(&format!("c{key}")); } }
                self.want_at = f64::NAN; // 228 want 가 바뀌었으면 다시 -- 같으면 빠진 것 없이 끝
            }
            Kind::FpdHeat => {
                let Some((row, p)) = self.heat_busy.take() else { return };
                if let Some(j) = j { for k in p { let key = Self::key(row, &k); self.heat.insert(key.clone(), cell_of(&j["heat"][&k])); self.stale.remove(&format!("h{key}")); } }
                self.next_heat(api, out);
            }
            Kind::FpdPp => {
                self.pp_loading = false;
                let Some((key, _, nv, f, t)) = self.pp_want.clone() else { return };
                if key != self.pp_key { return; } // 받는 사이 범위가 바뀌었다 -- 다음 pump 가 새 범위를 묻는다
                self.pp = j.filter(|j| j["win"]["range"].is_object()).map(|mut j| { j["asset"] = self.asset.clone().into(); j["from_s"] = f.into(); j["to_s"] = t.into(); j["nVis"] = nv.into(); j });
                self.pp_t = f64::NAN;
            }
            Kind::FpdX => { self.x_busy = false; self.x = Some(j.unwrap_or_else(|| self.x.clone().unwrap_or(Value::Object(Default::default())))); }
            _ => {}
        }
    }
}
fn cell_of(v: &Value) -> Option<Cell> {
    let a = v.as_array()?;
    let vf = |x: &Value| x.as_array().map(|q| q.iter().map(|z| z.as_f64().unwrap_or(0.0)).collect::<Vec<_>>()).unwrap_or_default();
    Some((a.first()?.as_f64()?, vf(a.get(1)?), vf(a.get(2)?)))
}
fn heat_chunks(keys: &[String], h4: bool) -> Vec<Vec<String>> {
    if !h4 { return if keys.is_empty() { vec![] } else { vec![keys.to_vec()] }; }
    let t = |k: &str| iso_ms(&format!("{k}:00:00Z")).unwrap_or(0.0);
    let mut out: Vec<Vec<String>> = vec![];
    for k in keys { match out.last_mut() { Some(c) if t(k) - t(&c[0]) <= H4_HEAT_SPAN_MS => c.push(k.clone()), _ => out.push(vec![k.clone()]) } }
    out
}

// ── 조작(955-996) ──
impl St {
    fn idx_at(&self, x: f64, w: f64, h: f64) -> f64 { let g = self.layout(w, h); self.i0 + (x - g.l) / (g.plot_w / self.span) - 0.5 }
    pub fn zoom_at(&mut self, x: f64, factor: f64, w: f64, h: f64) {
        let at = self.idx_at(x, w, h) + 0.5;
        let span = self.min_span().max((self.span * factor).min(self.n() as f64 + 4.0));
        self.i0 = at - (at - self.i0) * span / self.span;
        self.span = span; self.clamp_view();
    }
    pub fn pan_by(&mut self, dx: f64, w: f64, h: f64) { self.i0 -= dx / (self.layout(w, h).plot_w / self.span); self.clamp_view(); }
    /// 1034 hoverAt 의 S.hover(툴팁 없이)
    pub fn hover_at(&mut self, x: f64, y: f64, w: f64, h: f64) {
        let i = round(self.idx_at(x, w, h));
        self.hover = if i < 0.0 || i >= self.n() as f64 { None } else { Some((i as i64, y)) };
        if let Some(v) = self.view { let g = v.g; if x >= g.l + g.plot_w + 4.0 && x <= g.l + g.plot_w + g.pw - 4.0 && y >= g.top && y < g.top + g.price_h { self.hover = None; } } // 프로파일 칸 = 봉 호버 없음
    }
}

// ── 그리기(egui) ──
thread_local! { static ST: RefCell<St> = RefCell::new(St::default()); }
pub fn on() -> bool { ST.with(|s| s.borrow().on) }
pub fn period() -> &'static str { ST.with(|s| s.borrow().period) }
pub fn set_on(on: bool, period: &'static str, asset: &str) { ST.with(|s| s.borrow_mut().set_on(on, period, asset)); }
pub fn on_get(kind: &str, body: Option<&str>, api: &str, out: &mut Vec<Req>) {
    let k = match kind { "FpdDays" => Kind::FpdDays, "FpdCells" => Kind::FpdCells, "FpdHeat" => Kind::FpdHeat, "FpdPp" => Kind::FpdPp, _ => Kind::FpdX };
    ST.with(|s| s.borrow_mut().on_get(k, body, api, out));
}
fn col(c: &str) -> Col {
    match c {
        "--good" => Col::Good, "--bad" => Col::Bad, "--warn" | "--amber" => Col::Amber, "--text" => Col::Text, "--accent" => Col::Accent, "--muted" => Col::Muted,
        "--line" => Col::Line, "--soft-line" => Col::SoftLine, "--chart-bg" => Col::ChartBg, "--spot" => Col::Spot, "--turnover" => Col::Turnover,
        s if s.starts_with("rgba(") => colr(s).0,
        s if s.starts_with("rgb(") => { let v: Vec<u8> = s[4..s.len() - 1].split(',').map(|x| x.trim().parse().unwrap_or(0)).collect(); Col::Rgb(v[0], v[1], v[2]) }
        s if s.starts_with('#') && s.len() == 7 => { let p = |i: usize| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or(0); Col::Rgb(p(1), p(3), p(5)) }
        _ => Col::Text,
    }
}
/// 색 글 → (색, 곱할 불투명) -- rgba(r,g,b,a) 의 a 를 따로
fn colr(c: &str) -> (Col, f64) {
    match c.strip_prefix("rgba(") {
        Some(t) => { let v: Vec<f64> = t.trim_end_matches(')').split(',').map(|x| x.trim().parse().unwrap_or(0.0)).collect(); (Col::Rgb(v[0] as u8, v[1] as u8, v[2] as u8), v[3]) }
        None => (col(c), 1.0),
    }
}
/// 캔버스 textBaseline → 글자 바닥선(Pretendard 600 · 크로미움 measureText().alphabeticBaseline 실측: top +.7978em · middle +.2978em · bottom −.2022em)
fn base_y(y: f64, z: f64, b: &str) -> f64 { match b { "top" => y + 0.7978 * z, "middle" => y + 0.2978 * z, "bottom" => y - 0.2022 * z, _ => y } }
/// 명령 → 기존 그리기 목록(fp::Prim · 자르기 = 명령마다의 상자)
pub fn prims(ops: &[Op]) -> Vec<(Rc4, Prim)> {
    let mut v = vec![];
    let cl = |k: &Rc4| if k.is_some() { Clip::Plot } else { Clip::No };
    let line = |pts: Vec<[f64; 2]>, c: Col, a: f64, lw: f64, dash: &[f64], clip: Clip| if dash.len() >= 2 { Prim::Dashed { pts, c, a, lw, on: dash[0], off: dash[1], clip } } else { Prim::Line { pts, c, a, lw, dash: None, clip } };
    for (i, o) in ops.iter().enumerate() {
        match o {
            Op::Ci { x, y, r, c, a, lw, k } => {
                let (cc, m) = colr(c);
                match lw {
                    None => v.push((*k, Prim::Circle { x: *x, y: *y, r: *r, c: cc, a: a * m, clip: cl(k) })),
                    Some(lw) => v.push((*k, Prim::Line { pts: (0..=48).map(|j| { let t = j as f64 / 48.0 * std::f64::consts::TAU; [x + r * t.cos(), y + r * t.sin()] }).collect(), c: cc, a: a * m, lw: *lw, dash: None, clip: cl(k) })),
                }
            }
            Op::Rr { r, rad, c, a, k } => { let (cc, m) = colr(c); v.push((*k, Prim::Rect { x: r[0], y: r[1], w: r[2], h: r[3], c: cc, a: a * m, rx: *rad, clip: cl(k) })); }
            Op::St { .. } => {} // 바탕 테 = 다음 Tx 의 halo
            Op::Tx { s, x, y, z, wt, align, base, c, a, halo, k } if !*halo && matches!(ops.get(i.wrapping_sub(1)), Some(Op::St { s: s2, x: x2, y: y2, .. }) if s2 == s && x2 == x && y2 == y) => {
                let anchor = match *align { "center" => Anchor::Middle, "right" | "end" => Anchor::End, _ => Anchor::Start };
                let (cc, m) = colr(c);
                v.push((*k, Prim::Text { x: *x, y: base_y(*y, *z, base), s: s.clone(), size: *z, wt: *wt, c: cc, a: a * m, anchor, halo: true, clip: cl(k) }));
            }
            Op::Fr { r, c, a, k } => if r[2] != 0.0 && r[3] != 0.0 { let (x, w) = if r[2] < 0.0 { (r[0] + r[2], -r[2]) } else { (r[0], r[2]) }; let (y, h) = if r[3] < 0.0 { (r[1] + r[3], -r[3]) } else { (r[1], r[3]) }; v.push((*k, Prim::Rect { x, y, w, h, c: col(c), a: *a, rx: 0.0, clip: cl(k) })) },
            Op::Sr { r, c, a, lw, dash, k } => {
                if dash.is_empty() { v.push((*k, Prim::StrokeRect { x: r[0], y: r[1], w: r[2], h: r[3], c: col(c), a: *a, lw: *lw, clip: cl(k) })); }
                else { let [x, y, w, h] = *r; v.push((*k, line(vec![[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]], col(c), *a, *lw, dash, cl(k)))); }
            }
            Op::Ln { segs, c, a, lw, dash, k } => for s in segs { if s.len() >= 2 { v.push((*k, line(s.clone(), col(c), *a, *lw, dash, cl(k)))); } },
            Op::Tx { s, x, y, z, wt, align, base, c, a, halo, k } => {
                let anchor = match *align { "center" => Anchor::Middle, "right" | "end" => Anchor::End, _ => Anchor::Start };
                v.push((*k, Prim::Text { x: *x, y: base_y(*y, *z, base), s: s.clone(), size: *z, wt: *wt, c: col(c), a: *a, anchor, halo: *halo, clip: cl(k) }));
            }
        }
    }
    v
}

/// 명령을 화면에(자르기 상자가 같은 것끼리 묶어서) -- o = 캔버스 왼쪽 위
pub fn paint_ops(p: &eframe::egui::Painter, ops: &[Op], o: eframe::egui::Pos2) {
    let paint = |run: &[Prim], k: Rc4| { let r = k.unwrap_or([-1e5, -1e5, 2e5, 2e5]); crate::draw::paint(p, run, o, r, r, 1.0); };
    let (mut run, mut cur): (Vec<Prim>, Rc4) = (vec![], None);
    for (k, pr) in prims(ops) { if k != cur && !run.is_empty() { paint(&run, cur); run.clear(); } cur = k; run.push(pr); }
    paint(&run, cur);
}
/// 풋프린트 차트 자리에 그린다(tabs.rs 가 부른다) -- 상자 = (o, w, h) 화면 px
pub fn ui(ch: &mut crate::Chart, ui: &mut eframe::egui::Ui, now: f64, o: eframe::egui::Pos2, w: f64, h: f64) {
    use eframe::egui::{Event, MouseWheelUnit, PointerButton};
    let p = ui.painter();
    let measure = |s: &str, z: f64, wt: u16| crate::draw::measure(p, s, z, wt);
    let (events, hover, dbl, down) = ui.input(|i| (i.events.clone(), i.pointer.hover_pos(), i.pointer.button_double_clicked(PointerButton::Primary), i.pointer.primary_down()));
    let sv = |q: eframe::egui::Pos2| ((q.x - o.x) as f64, (q.y - o.y) as f64);
    let inb = |q: eframe::egui::Pos2| { let (x, y) = sv(q); x >= 0.0 && y >= 0.0 && x <= w && y <= h };
    let (api, hidden) = (ch.feed.urls.api.clone(), false);
    ST.with(|s| {
        let mut st = s.borrow_mut();
        if st.asset != ch.feed.asset { let per = st.period; st.set_on(true, per, &ch.feed.asset.clone()); }
        if st.first && st.d.is_some() { st.first = false; let sp = st.def_span(w); st.set_view(Some(sp)); }
        if st.d.is_some() {
            for ev in &events {
                match ev {
                    Event::MouseWheel { unit, delta, modifiers, .. } if hover.is_some_and(inb) => {
                        let k = match unit { MouseWheelUnit::Line => 40.0, MouseWheelUnit::Page => 800.0, _ => 1.0 };
                        let (dx, dy) = (-delta.x as f64 * k, -delta.y as f64 * k);
                        if dx.abs() > dy.abs() || modifiers.shift { st.pan_by(-(if dx != 0.0 { dx } else { dy }), w, h); } else { st.zoom_at(sv(hover.unwrap()).0, (dy * 0.0015).exp(), w, h); }
                    }
                    Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, .. } if inb(*pos) => {
                        let k = st.view.map_or(0.0, |v| (v.hi - v.lo) / v.g.price_h);
                        st.drag = Some((pos.x as f64, pos.y as f64, st.i0, st.y_off, k, false));
                    }
                    Event::PointerButton { button: PointerButton::Primary, pressed: false, .. } => st.drag = None,
                    Event::PointerMoved(pos) => {
                        if let Some((x0, y0, i0, yo, k, moved)) = st.drag.filter(|_| down) {
                            let (dx, dy) = (pos.x as f64 - x0, pos.y as f64 - y0);
                            if !moved && dx.abs() < 4.0 && dy.abs() < 4.0 { continue; }
                            st.drag = Some((x0, y0, i0, yo, k, true));
                            if k != 0.0 { st.y_off = yo + dy * k; }
                            st.i0 = i0 - dx / (st.layout(w, h).plot_w / st.span); st.clamp_view();
                        } else if inb(*pos) { let (x, y) = sv(*pos); st.hover_at(x, y, w, h); }
                    }
                    Event::PointerGone => st.hover = None,
                    _ => {}
                }
            }
            if dbl && hover.is_some_and(inb) { let sp = st.def_span(w); st.set_view(Some(sp)); }
        }
        let ops = st.draw(w, h, ch.cfg.tz_off_min, &measure);
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(if st.pump(now, hidden, &api, &mut ch.feed.out) { 60 } else { 5000 })); // 미룬 받기(140·160ms) · 60초 갱신
        paint_ops(p, &ops, o);
        if st.d.is_none() { crate::draw::text(p, o + eframe::egui::vec2(12.0, 24.0), &format!("{} 불러오는 중…", if st.period == "4h" { "4시간봉" } else { "일봉" }), 12.0, 600, crate::draw::rgba(Col::Muted, 1.0), Anchor::Start, false); }
        if hover.is_some_and(inb) { ui.ctx().set_cursor_icon(if st.drag.is_some_and(|d| d.5) { eframe::egui::CursorIcon::Grabbing } else { eframe::egui::CursorIcon::Crosshair }); }
    });
}

#[cfg(test)]
pub(crate) mod t {
    use super::*;
    fn fx(f: &str) -> Value { serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }
    /// 정답지와 같은 지어낸 글 폭(UTF-16 글자 수)
    fn fw(s: &str, z: f64, wt: u16) -> f64 { s.encode_utf16().count() as f64 * z * 0.55 + wt as f64 / 1000.0 }
    pub(crate) fn js(o: &Op) -> Value {
        use serde_json::json;
        match o {
            Op::Fr { r, c, a, k } => json!(["fr", r, c, a, k]),
            Op::Sr { r, c, a, lw, dash, k } => json!(["sr", r, c, a, lw, dash, k]),
            Op::Ln { segs, c, a, lw, dash, k } => json!(["ln", segs, c, a, lw, dash, k]),
            Op::Tx { s, x, y, z, wt, align, base, c, a, halo, k } => json!(["tx", s, x, y, z, wt, align, base, c, a, *halo as u8, k]),
            Op::Ci { x, y, r, c, a, lw, k } => json!([if lw.is_some() { "cs" } else { "cf" }, x, y, r, c, a, lw, k]),
            Op::Rr { r, rad, c, a, k } => json!(["rr", r, rad, c, a, k]),
            Op::St { s, x, y, z, wt, align, base, c, a, lw, k } => json!(["st", s, x, y, z, wt, align, base, c, a, lw, k]),
        }
    }
    pub(crate) fn near(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Number(x), Value::Number(y)) => (x.as_f64().unwrap() - y.as_f64().unwrap()).abs() < 1e-6,
            (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| near(p, q)),
            _ => a == b,
        }
    }
    pub(crate) fn state(s: &Value) -> St {
        let mut st = St { on: true, period: if s["period"] == "4h" { "4h" } else { "1d" }, asset: s["asset"].as_str().unwrap().into(), d: Some(serde_json::from_value(s["D"].clone()).unwrap()),
                          i0: s["i0"].as_f64().unwrap(), span: s["span"].as_f64().unwrap(), y_off: s["yOff"].as_f64().unwrap(), heat_on: s["heatOn"] == true, lanes_big: s["lanesBig"] == true,
                          x: Some(s["X"].clone()).filter(|v| !v.is_null()), hover: Some(&s["hover"]).filter(|v| !v.is_null()).map(|v| (v["i"].as_i64().unwrap(), v["y"].as_f64().unwrap())), ..Default::default() };
        st.pp = Some(s["PP"].clone()).filter(|v| !v.is_null());
        for (k, v) in s["cells"].as_object().unwrap() { st.cells.insert(k.clone(), cell_of(v)); }
        for (k, v) in s["heat"].as_object().unwrap() { st.heat.insert(k.clone(), cell_of(v)); }
        st
    }
    /// 정답지 = 원본 fp_daily.js draw() 를 가짜 캔버스에서 돌린 명령(compare/fpd_js.mjs) -- 명령 차례·수·글·색·정렬·바닥선 같음 · 수 1e-6 · 조작(zoomAt·panBy·setView) i0·span 1e-9
    #[test]
    fn js_parity() {
        let inp = fx("fpd_in.json");
        let jv = std::env::var("FPD_JS").map(|p| serde_json::from_str::<Value>(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap_or_else(|_| fx("fpd_js.json"));
        let mut n = 0;
        for (k, (s, d)) in inp.as_array().unwrap().iter().zip(jv.as_array().unwrap()).enumerate() {
            let mut st = state(s);
            let ops: Vec<Value> = st.draw(s["W"].as_f64().unwrap(), s["H"].as_f64().unwrap(), -540, &fw).iter().map(js).collect();
            let v = st.view.unwrap();
            assert_eq!((v.a, v.b), (d["view"]["a"].as_u64().unwrap() as usize, d["view"]["b"].as_u64().unwrap() as usize), "입력 {k} 범위");
            assert!((v.row - d["view"]["row"].as_f64().unwrap()).abs() < 1e-12, "입력 {k} 행");
            let e = d["ops"].as_array().unwrap();
            for (j, (a, b)) in ops.iter().zip(e).enumerate() { assert!(near(a, b), "입력 {k} 명령 {j}\nrtui {a}\n원본 {b}"); }
            assert_eq!(ops.len(), e.len(), "입력 {k} 명령 수");
            n += e.len();
            // 조작(원본 zoomAt·panBy·setView 를 차례대로) -- [i0, span] 1e-9
            for a in s["nav"].as_array().unwrap() {
                let (w, h, act) = (s["W"].as_f64().unwrap(), s["H"].as_f64().unwrap(), &a[0]);
                match act[0].as_str().unwrap() {
                    "z" => st.zoom_at(act[1].as_f64().unwrap(), act[2].as_f64().unwrap(), w, h),
                    "p" => st.pan_by(act[1].as_f64().unwrap(), w, h),
                    _ => st.set_view(act[1].as_f64()),
                }
                assert!((st.i0 - a[1].as_f64().unwrap()).abs() < 1e-9 && (st.span - a[2].as_f64().unwrap()).abs() < 1e-9, "입력 {k} 조작 {act}: {} {} vs {a}", st.i0, st.span);
            }
        }
        assert!(n > 20_000, "{n}");
        eprintln!("fpd js_parity: 명령 {n}");
    }
    /// 받기: 켤 때 일봉 → 칸 140ms 뒤 · 히트맵 160ms 뒤(화면 칸 + 테두리 칸) · xcvd · since 이어 붙이기(같은 날 덮고 묵음 표시)
    #[test]
    fn fetch_flow() {
        let gets = |o: &mut Vec<Req>| o.drain(..).map(|r| match r { Req::Get { url, .. } => url, _ => panic!() }).collect::<Vec<_>>();
        let mut st = St::default();
        st.set_on(true, "1d", "eth");
        let mut o = vec![];
        st.pump(0.0, false, "", &mut o);
        assert_eq!(gets(&mut o), ["/api/footprint-daily?asset=eth"]);
        st.pump(10.0, false, "", &mut o);
        assert!(o.is_empty(), "받는 중엔 또 안 묻는다");
        let body = r#"{"cols":{"d":["2026-01-01","2026-01-02","2026-01-03"],"o":[1,2,3],"h":[2,3,4],"l":[0.5,1,2],"c":[2,3,3.5],"bv":[1,1,1],"sv":[1,1,1],"bq":[1,1,1],"sq":[1,1,1],"oi":[null,5,6],"part":[0,0,1]}}"#;
        st.on_get(Kind::FpdDays, Some(body), "", &mut o);
        st.set_view(Some(30.0));
        st.draw(1400.0, 760.0, -540, &fw);
        st.pump(100.0, false, "", &mut o);
        assert_eq!(gets(&mut o), ["/api/footprint-daily/xcvd?asset=eth", "/api/position-profile?asset=eth&from_s=1767225600&to_s=1767484800"], "보이는 봉 = 01-01 00시 ~ 01-04 00시");
        st.pump(120.0, false, "", &mut o);
        assert!(o.is_empty(), "포지션 프로파일 받는 중");
        st.on_get(Kind::FpdPp, Some(r#"{"price":3,"bw":1,"oi":10,"win":{"range":{"long":{"lo":2,"vals":[4],"avg":2.5,"tot":4},"short":{"lo":3,"vals":[0,6],"tot":6},"tot":10}}}"#), "", &mut o);
        assert_eq!(st.pp.as_ref().unwrap()["nVis"], 3);
        st.draw(1400.0, 760.0, -540, &fw);
        let r = st.pp_r.clone().unwrap();
        assert_eq!((r.l_dn, r.liq_l.len(), r.liq_s.len(), (r.liq_dn * 1e6).round(), (r.liq_up * 1e6).round()), (4.0, 1, 1, 4e6, 6e6), "롱 진입 2.5 < 3 · 청산가 6가지 다 2.x 칸 · 숏 4.5 → 4.x 칸");
        st.pump(240.0, false, "", &mut o);
        let row = st.view.unwrap().row;
        assert_eq!(gets(&mut o), [format!("/api/footprint-daily/cells?asset=eth&from=2026-01-01&to=2026-01-03&row={row}")]);
        st.pump(260.0, false, "", &mut o);
        assert_eq!(gets(&mut o), [format!("/api/footprint-daily/heat?asset=eth&from=2026-01-01&to=2026-01-03&row={row}")]);
        st.on_get(Kind::FpdHeat, Some(r#"{"heat":{"2026-01-01":[0,[1],[0.1]]}}"#), "", &mut o);
        assert_eq!(gets(&mut o), ["/api/footprint-daily/heat?asset=eth&from=2026-01-01&to=2026-01-03&row=25"], "테두리 칸 차례");
        assert!(st.heat[&format!("{row}|2026-01-01")].is_some() && st.heat[&format!("{row}|2026-01-02")].is_none());
        st.on_get(Kind::FpdCells, Some(r#"{"cells":{"2026-01-03":[2,[1,2],[3,4]]}}"#), "", &mut o);
        st.on_get(Kind::FpdDays, Some(r#"{"cols":{"d":["2026-01-03","2026-01-04"],"o":[3,4],"h":[4,5],"l":[2,3],"c":[3.6,4.5],"bv":[1,1],"sv":[1,1],"bq":[1,1],"sq":[1,1],"oi":[6,7],"part":[0,1]}}"#), "", &mut o);
        let d = st.d.as_ref().unwrap();
        assert_eq!((d.d.len(), d.c[2], d.c[3]), (4, 3.6, 4.5));
        assert!(st.stale.contains(&format!("c{row}|2026-01-03")) && st.want.is_none());
        st.pump(60_100.0, false, "", &mut o);
        let g6 = gets(&mut o);
        assert_eq!(g6[0], "/api/footprint-daily?asset=eth&since=2026-01-03");
        assert!(g6.iter().all(|u| !u.contains("position-profile")), "60초 안엔 다시 안 묻는다(받은 뒤 첫 pump 240ms 부터)");
        st.pump(61_000.0, false, "", &mut o);
        assert!(gets(&mut o).iter().any(|u| u.contains("position-profile")), "60초 지나면 다시");
        assert_eq!(heat_chunks(&["2026-10-01T00".into(), "2026-10-10T20".into(), "2026-10-11T04".into()], true).len(), 2, "4h 히트맵 = 60칸(10일)씩");
        st.set_on(true, "4h", "eth");
        assert!(st.d.is_none() && st.cells.is_empty(), "봉 길이가 바뀌면 비운다");
        st.set_on(true, "4h", "sol");
        assert!(!st.on, "SOL 은 일봉 풋프린트가 없다");
    }
    #[test]
    fn fmt() {
        assert_eq!([usd(-1.5e9), usd(2.25e6), usd(950.0)], ["−$1.50B", "$2.3M", "$950"]);
        assert_eq!([cqty(995_000.0), cqty(12_345.0), cqty(1234.0), cqty(99.95), cqty(5.04)], ["1.0M", "12k", "1.2k", "100", "5.0"]);
        assert_eq!([fmt_f(0.0), fmt_f(-0.0000005), fmt_f(0.000123)], ["0%", "−0.00005%", "+0.0123%"]);
        assert_eq!([ink_on("#f0b90b"), ink_on("#4c8dff"), ink_on("--text")], ["#111318", "#111318", "#111318"]);
        assert_eq!(ink_on("#123"), "#ffffff");
    }
}
