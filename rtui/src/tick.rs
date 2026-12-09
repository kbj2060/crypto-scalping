//! 틱 보기(tick_charts.js) -- 카드 머리 보기 «틱»(tabs.rs)이 켠다. 100·500·1000·2000·5000틱 다섯 칸(5분 차트 svg 상자 전체 · 위 44 = 위 줄 자리 · 6열 2줄 격자 -- 위 셋 · 아래 둘).
//! 칸 그림 = 원본 drawPanel 을 캔버스 명령 하나씩 그대로(fpd.rs 가짜 붓 G): 가격 눈금 · 청산맵 배경(1일 지도 마지막 판 · densityColor) · POC · 거래량(델타 부호 색) · 캔들 ·
//!   고래 버블(같은 봉·가격·방향 합침 · 큰 것 40) · 가격선(진입 · 무장 익절·손절 · 지금가 -- 주문 칸은 주문 층이 그린다) · 시각 눈금 · 커서(다섯 칸이 같은 체결 시각) · 봉 정보 한 줄.
//! 주문 칸(칸 제목 누르기 · 기본 2000 · 기억 tickOrd2k -- 12-06 펜 메모 «내 포지션 SL/TP 선을 2000틱 차트로»(12-01 «5000틱에서» → 바꿈) · 옛 기억 tickOrd5k·tickOrd(100 등)는 새 열쇠로 한 번 버린다) = 주문 층(ordui.rs)의 자리(원본 fpTickFrame → ordFrame) -- 선 도구·들어간 선·초안·peg 가 그 칸 위에서 같은 함수·같은 주소로.
//! 자료 = 원본과 같은 주소·주기: /api/tick-bars?asset=(1초 · since = 칸마다 마지막 봉 번호 + 1 · big = 마지막 고래 번호 + 1 · 답 오기 전엔 안 묻는다 · 숨으면 안 묻는다).
//! 12-01: 지표 선(EMA 5·20 · SMMA 21·50 · 볼린저 -- 지표 팝업 스위치 inp::line_on ·
//!   색 --ma-* · 계산 ovl::ema·smma·bollinger)을 원본 그대로. 새 기능(원본 없음): 다섯 칸 오른쪽 «호가» 띠(12-06 · 격자 위 ~ 바닥 · 세로 = 보이는 창 중간가 범위(band_span) ·
//!   그림 = 풋프린트 «지난 5분 호가 띠» book::draw_now_in 그대로 -- 농도 4단 · 기울기 색 중간가 선) · 창이 좁으면(상자 < 1000) 안 그린다.
//! 12-01 휠 확대(새 기능 · 원본 없음): 칸 위 = 그 칸 보이는 봉 수(12 ~ 받은 봉 · 240) · 호가 띠 위 = 시간 창(1분 ~ 5분 · 12-06) · 배율 = 풋프린트 휠(view.rs) · 오른쪽 끝 = 최신 고정(끌어 옮긴 창은 커서 밑 고정) · 더블클릭 = 기본.
//! 12-01 끌기 이동(새 기능): 칸 플롯·띠 플롯을 잡고 끌면 창이 과거로(칸 = 봉 폭 단위 + 세로 가격 밀기 · 띠 = 받은 2시간 안 시각) · 옮긴 창은 새 봉이 와도 그 자리 · 끝까지 끌면 실시간 · 주문 층이 잡는 자리 제외 · 관성 없음.
//! 12-01 선명도: 띠를 확대하면 보이는 창만 촘촘히 다시 받는다(fine_want · 휠·끌기가 멈춘 뒤 0.4초 · agg 초마다 갱신 · 답 전·범위 밖 = 거친 2시간 자료) · 진하기 = 보이는 칸 10~97 백분위 연속 · 10px 넘는 가격 행 사이 1px 틈.
//! 12-01 지지/저항 점선(원본 overlays srLevelsLive(3) -- 자료 = ovl::sr_live · 청산맵 배경 뒤 POC 앞) · 호가 기둥 툴팁(풋프린트 띠와 같은 book::tip · hover::tip_rows).
//! 안 옮김: 칸 안 호가벽(latestFlowHeatmap.book -- 12-01 사용자 «칸별 호가 프로파일 제거») · 선 굵기·모양·색 설정(mcLine.st -- 기본 LINE_DEF) · 좁은 화면(한 줄 다섯 칸) 배치. ponytail: 상태는 이 파일의 thread_local(bbm.rs 와 같은 꼴).
use crate::feed::{Kind, Req};
use crate::fpd::{Op, G};
use crate::data::to_fixed;
use serde_json::Value;
use std::cell::RefCell;
use std::collections::HashMap;

pub const SIZES: [usize; 5] = [100, 500, 1000, 2000, 5000];
const POLL_MS: f64 = 1000.0;
fn round(x: f64) -> f64 { (x + 0.5).floor() } // JS Math.round

/// 봉 하나: v = [번호, 첫 체결 ms, 끝 체결 ms, 시, 고, 저, 종, 거래량, 델타, 체결 수] · lv = [[가격, 수량]…](POC)
#[derive(Clone, Debug, Default)]
pub struct Row { pub v: [f64; 10], pub lv: Vec<(f64, f64)> }
fn row(r: &Value) -> Option<Row> {
    let a = r.as_array()?;
    let mut v = [0.0; 10];
    for (i, x) in v.iter_mut().enumerate() { *x = a.get(i).and_then(Value::as_f64).unwrap_or(0.0); }
    let lv = a.get(10).and_then(Value::as_array).map_or(vec![], |l| l.iter().filter_map(|q| Some((q.get(0)?.as_f64()?, q.get(1).and_then(Value::as_f64).unwrap_or(0.0)))).collect());
    Some(Row { v, lv })
}
#[derive(Clone, Debug, Default)]
pub struct D { pub rows: Vec<Row>, pub cur: Option<Row> }
/// 칸 자리(원본 cell._geo): 캔버스 크기 g · 보이는 봉 V
#[derive(Clone, Debug, Default)]
pub struct Pg { pub w: f64, pub h: f64, pub l: f64, pub r: f64, pub top: f64, pub plot_w: f64, pub price_h: f64, pub vol_y: f64, pub vol_h: f64, pub axis_y: f64, pub narrow: bool }
#[derive(Clone, Debug, Default)]
pub struct Vw { pub rows: Vec<Row>, pub cnt: f64, pub lo: f64, pub hi: f64, pub slot: f64 }
/// 가격선(진입 · 무장 익절·손절) -- (값, 색 토큰, 이름, 점선)
pub type Pl = (f64, &'static str, &'static str, Vec<f64>);
/// 그리기 입력(원본 전역): 지금가 · 가격선 · 청산맵 마지막 판([가격, 무게%], 칸 폭) · 자릿수 · 시계(분)
pub struct In { pub now: f64, pub lines: Vec<Pl>, pub dens: Option<(Vec<(f64, f64)>, f64)>, pub dp: usize, pub tz: i64, /** 주문 층이 주문 칸의 선을 그린다(?orders=1) */ pub ord_layer: bool,
    /** 켠 지표(mcLine -- IND 키 · "bb") */ pub ind: Vec<&'static str>,
    /** 지지/저항 srLevelsLive(3) = ovl::sr_live (저항, 지지) -- 가격만 */ pub sr: Option<(Vec<f64>, Vec<f64>)> }
/// 이동평균(app.js LINE_DEF: 키 · n · SMMA · 굵기) -- 색 = --ma-키
pub const IND: [(&str, usize, bool, f64); 4] = [("ema5", 5, false, 1.2), ("ema20", 20, false, 1.4), ("smma21", 21, true, 1.4), ("smma50", 50, true, 1.6)];

#[derive(Default)]
pub struct St {
    /// 휴대폰 앱: 고른 한 칸만(set_solo)
    pub solo: Option<usize>,
    pub on: bool, pub asset: String, pub d: HashMap<usize, D>, pub big: Vec<[f64; 5]>, pub busy: bool, pub err: String,
    /// S.hover {t, n, y}
    pub hover: Option<(f64, usize, Option<f64>)>, pub ord: usize, at: f64, req_asset: String,
    /// 칸마다 지난 그림(원본 cell._geo) · 캔버스 화면 자리
    pub geo: HashMap<usize, (Pg, Vw, [f64; 2])>, pub price: f64, pub acct: Value,
    /// 할 일(기억 tickOrd2k)
    pub out: Vec<Value>,
    /// 휠 확대(12-01 사용자 «휠로 확대/축소»): 칸마다 보이는 봉 수(소수 · 없음 = 칸 폭에 맞춘 기본) · 호가 띠 보이는 열 수(없음 = 기본 5분 BAND_MAX)
    pub zoom: HashMap<usize, f64>, pub band: Option<f64>,
    /// 끌기 이동(12-01 사용자 «마우스로 잡고 이동»): 칸마다 창(오른쪽 끝 봉 번호 · 세로 가격 밀기) · 띠 오른쪽 끝 시각(초 · 없음 = 지금) · 끄는 중
    pub pan: HashMap<usize, Pan>, pub band_end: Option<f64>, pub drag: Option<Drag>,
    /// 촘촘한 띠 묻기 디바운스: (원하는 (agg, cols), 그렇게 바뀐 시각 ms) -- FINE_WAIT_MS 동안 그대로여야 묻는다
    fine_w: (Option<(u32, usize)>, f64),
}
/// 휠·끌기가 멈춘 뒤 이만큼(ms) 그대로면 촘촘한 띠를 묻는다(그 전엔 거친 2시간 자료로 그린다)
const FINE_WAIT_MS: f64 = 400.0;
/// 촘촘한 띠 자료(12-01 «선명도»): 보이는 창 win 초 + 지금부터 창 끝까지 back 초 → (agg, cols) · 2시간 통째·거친 자료보다 안 촘촘함 = None ·
///   agg = max(1, ⌈창 / 900⌉) · cols = ⌈(창 + back) / agg⌉ 를 60열 단위로 올림(끌어 옮기는 동안 열쇠가 덜 바뀌게) · 900(서버 한도) 넘으면 None(거친 자료로)
fn fine_want(win_s: f64, back_s: f64) -> Option<(u32, usize)> {
    let agg = (win_s / 900.0).ceil().max(1.0);
    if win_s >= BAND_COLS * AGG as f64 || agg >= AGG as f64 { return None; }
    let cols = (((win_s + back_s.max(0.0)) / agg / 60.0).ceil() * 60.0).max(60.0);
    (cols <= 900.0).then_some((agg as u32, cols as usize))
}
/// 띠 그릴 자료: (촘촘?, 보일 열 k, 오른쪽 끝에서 건너뛸 열, 창 초, 지금부터 창 끝까지 초) -- 촘촘한 자료가 창을 다 덮을 때만(지금 창이면 거친 자료 끝보다 한 열 넘게 안 묵은 것) · 아니면 거친 자료(k_c, skip_c)
///   end = 붙든 오른쪽 끝 시각(None = 지금) · 촘촘한 자료로 그리면 끌기도 8초 단위가 아니라 그 열(1·2·4초) 단위로 움직인다
fn band_pick(coarse: Option<(f64, f64, usize)>, fine: Option<(f64, f64, usize)>, k_c: usize, skip_c: usize, end: Option<f64>) -> (bool, usize, usize, f64, f64) {
    let win = k_c as f64 * AGG as f64;
    let ce = coarse.map(|(t0, dt, cols)| t0 + cols as f64 * dt);
    if let Some((t0, dt, cols)) = fine.filter(|f| f.1 < AGG as f64 && k_c < BAND_COLS as usize) {
        let fe = t0 + cols as f64 * dt;
        let (e, ok) = match end { None => (fe, ce.is_none_or(|c| fe >= c - AGG as f64)), Some(t) => (t, t <= fe + dt / 2.0) };
        if ok && t0 <= e - win + dt / 2.0 { return (true, (win / dt).round() as usize, ((fe - e) / dt).round().max(0.0) as usize, win, ce.map_or(0.0, |c| (c - e).max(0.0))); }
    }
    (false, k_c, skip_c, win, skip_c as f64 * AGG as f64)
}
/// 칸 창 옮김(풋프린트 chartPanEnd · chartPanY): end = 오른쪽 끝 봉 번호(None = 실시간 · 새 봉이 와도 붙든 봉 그대로) · y = 가격 밀기(세로 끌기)
#[derive(Default, Clone, Debug, PartialEq)]
pub struct Pan { pub end: Option<f64>, pub y: f64 }
/// 끄는 중: n = 칸(None = 호가 띠) · 누른 자리 · e0 = 누를 때 오른쪽 끝(칸 = 배타 봉 인덱스 · 띠 = 시각 초) · per = px 당 그 단위 · py0·ypp = 세로(칸만)
#[derive(Clone, Debug)]
pub struct Drag { n: Option<usize>, x: f64, y: f64, e0: f64, per: f64, py0: f64, ypp: f64, moved: bool }
/// 휠 한 번의 배율 = 풋프린트(view.rs wheel)와 같은 exp(dy · 0.0025) · dy = 픽셀(위로 굴림 = 음수 = 확대) · 한 번에 ±400 까지
fn wheel_k(dy: f64) -> f64 { (dy.clamp(-400.0, 400.0) * 0.0025).exp() }
/// 칸 봉 수 한계: 12(풋프린트 최소와 같음) ~ 받은 봉 수(풋프린트처럼 받은 만큼까지만 넓힘 · 기본이 더 넓으면 기본까지) · 보관 240
const ZOOM_MIN: f64 = 12.0;
/// 띠 열 한계(AGG 8초 열 단위): 7.5열 = 1분 ~ 37열 ≈ 5분(12-06 펜 메모 «호가 차트도 5분까지만» · 기본 = 5분) · 받는 거친 자료는 900열 = 2시간 그대로(끌어 지난 시각 보기)
const BAND_MIN: f64 = 7.5;
const BAND_MAX: f64 = 37.0; // 296초(«5분») -- 촘촘한 자료 1초 × 300열 한 번에 덮음(37.5 는 반올림 38열 = 304초라 300열을 넘어 360열을 묻는다)
const BAND_COLS: f64 = 900.0;
impl St {
    fn reset(&mut self, a: &str) { self.asset = a.into(); self.d.clear(); self.big.clear(); self.hover = None; self.err.clear(); self.busy = false; self.pan.clear(); self.band_end = None; self.drag = None; } // busy: 옛 코인 답은 web.rs 가 버린다(inp stale)
    pub fn rows_of(&self, n: usize) -> Vec<Row> { self.d.get(&n).map_or(vec![], |x| { let mut v = x.rows.clone(); if let Some(c) = &x.cur { v.push(c.clone()); } v }) }
    /// poll(1초 setInterval) -- since = 칸마다 마지막 봉 번호 + 1(없으면 빈 칸) · 하나도 없으면 since 없음
    pub fn poll(&mut self, now: f64, hidden: bool, asset: &str, api: &str, out: &mut Vec<Req>) {
        if asset != self.asset { self.reset(asset); }
        if !self.on || self.busy || hidden || now - self.at < POLL_MS { return; }
        self.at = now;
        let since: Vec<String> = SIZES.iter().map(|n| self.d.get(n).and_then(|x| x.rows.last()).map_or(String::new(), |r| crate::ord::num_str(r.v[0] + 1.0))).collect();
        let since = since.join(",");
        self.busy = true; self.req_asset = asset.into();
        out.push(Req::Get { kind: Kind::TickBars, url: format!("{api}/api/tick-bars?asset={asset}{}{}", if since.replace(',', "").is_empty() { String::new() } else { format!("&since={since}") },
            self.big.last().map_or(String::new(), |b| format!("&big={}", crate::ord::num_str(b[0] + 1.0)))) });
    }
    /// 답 -- 본문 "HTTP n" = 실패 상태(접착) · None = 끊김 · 그 사이 코인이 바뀌었으면 버린다
    pub fn on_get(&mut self, body: Option<&str>) {
        self.busy = false;
        let j: Value = match body {
            Some(b) if b.starts_with("HTTP ") => { self.err = b.into(); return; }
            Some(b) => match serde_json::from_str(b) { Ok(j) => j, Err(_) => { self.err = "응답이 JSON 이 아닙니다".into(); return; } },
            None => { self.err = "Failed to fetch".into(); return; }
        };
        if self.req_asset != self.asset { return; }
        for n in SIZES {
            let t = &j["ticks"][n.to_string()];
            if t.is_null() { continue; }
            let x = self.d.entry(n).or_default();
            let last = x.rows.last().map_or(-1.0, |r| r.v[0]);
            for r in t["bars"].as_array().into_iter().flatten().filter_map(row) { if r.v[0] > last { x.rows.push(r); } }
            if x.rows.len() > 240 { let k = x.rows.len() - 240; x.rows.drain(..k); }
            x.cur = row(&t["cur"]);
        }
        let bl = self.big.last().map_or(-1.0, |b| b[0]);
        for b in j["big"].as_array().into_iter().flatten() {
            let Some(a) = b.as_array() else { continue };
            let g = |i: usize| a.get(i).map_or(0.0, |v| v.as_f64().unwrap_or(if v.as_bool() == Some(true) { 1.0 } else { 0.0 }));
            if g(0) > bl { self.big.push([g(0), g(1), g(2), g(3), g(4)]); }
        }
        if self.big.len() > 2000 { let k = self.big.len() - 2000; self.big.drain(..k); }
        self.err.clear();
    }
    /// 고래 주문 → (봉, 가격, 금액, 매수) -- 같은 봉·가격·방향 합침(넣은 차례) · 보이는 가격만 · 금액 큰 차례
    pub fn bubbles(&self, rows: &[Row], v: &Vw) -> Vec<(usize, f64, f64, bool)> {
        if rows.is_empty() { return vec![]; }
        let (t0, t1) = (rows[0].v[1], rows[rows.len() - 1].v[2]);
        let mut by: Vec<((usize, u64, bool), (usize, f64, f64, bool))> = vec![];
        for b in &self.big {
            if b[1] < t0 || b[1] > t1 { continue; }
            let mut k = idx_at(rows, b[1]);
            while k > 0 && rows[k as usize - 1].v[2] >= b[1] && (b[2] < rows[k as usize].v[5] || b[2] > rows[k as usize].v[4]) { k -= 1; }
            if k < 0 { continue; }
            let key = (k as usize, b[2].to_bits(), b[4] != 0.0);
            match by.iter_mut().find(|e| e.0 == key) { Some(e) => e.1 .2 += b[2] * b[3], None => by.push((key, (k as usize, b[2], b[2] * b[3], b[4] == 0.0))) }
        }
        let mut out: Vec<_> = by.into_iter().map(|e| e.1).filter(|b| b.1 >= v.lo && b.1 <= v.hi).collect();
        out.sort_by(|a, b| b.2.total_cmp(&a.2));
        out
    }
    /// drawPanel(n) -- 캔버스 w×h · 반환 = (명령, 칸 제목 덧말, 자리)
    pub fn panel(&self, n: usize, w: f64, h: f64, inp: &In, m: &dyn Fn(&str, f64, u16) -> f64) -> (Vec<Op>, String, Option<(Pg, Vw)>) {
        let mut c = G::new(m);
        let g = panel_geo(w, h);
        let (muted, ink, good, bad, line) = ("--muted", "--text", "--good", "--bad", "--line");
        let v = self.view(n, &g);
        let rows = &v.rows;
        let dp = inp.dp;
        if rows.is_empty() {
            c.s.fill = muted.into(); c.font(400, 12.0); c.s.align = "center";
            c.text(&if self.err.is_empty() { format!("체결을 세는 중 -- {n}체결마다 봉 하나") } else { format!("틱 봉을 불러오지 못했습니다 ({})", self.err) }, g.w / 2.0, g.h / 2.0, false);
            return (c.ops, if self.err.is_empty() { "쌓는 중".into() } else { "불러오지 못함".into() }, None);
        }
        let span = if rows.len() > 1 { rows[rows.len() - 1].v[1] - rows[0].v[1] } else { 0.0 };
        let x = self.d.get(&n);
        let head = format!("{}봉 · {}{}", rows.len(), dur(span), x.and_then(|x| x.cur.as_ref()).map_or(String::new(), |c| format!(" · 형성 {}/{n}", crate::ord::num_str(c.v[9]))));
        let yf = |p: f64| g.top + (v.hi - p) / (v.hi - v.lo) * g.price_h;
        let xf = |i: f64| g.l + (i + 0.5) * v.slot + (v.cnt - rows.len() as f64) * v.slot;
        let bw = 1f64.max((v.slot * 0.68).min(14.0));
        let fz = if g.narrow { 10.0 } else { 11.0 };
        c.font(400, fz); c.s.align = "left"; c.s.base = "middle";
        for q in 0..=3 {
            let pv = v.lo + (v.hi - v.lo) * (0.1 + q as f64 * 0.8 / 3.0);
            let yy = round(yf(pv)) + 0.5;
            c.s.stroke = line.into(); c.s.lw = 1.0; c.line(g.l, yy, g.l + g.plot_w, yy);
            c.s.fill = muted.into(); c.text(&to_fixed(pv, dp), g.l + g.plot_w + 6.0, yy, false);
        }
        // overlays: 청산맵 마지막 판(보이는 범위 최대로 정규화 · 불투명 .32)
        if let Some((bins, bwid)) = inp.dens.as_ref().filter(|d| d.1 > 0.0) {
            let vis: Vec<&(f64, f64)> = bins.iter().filter(|b| b.0 + bwid / 2.0 >= v.lo && b.0 - bwid / 2.0 <= v.hi && b.1 > 0.0).collect();
            let mx = vis.iter().map(|b| b.1).fold(1e-9, f64::max);
            c.save(); c.s.a = 0.32;
            for b in vis {
                let (y1, y2) = (yf(b.0 + bwid / 2.0), yf(b.0 - bwid / 2.0));
                c.s.fill = crate::fpd::density(b.1 / mx);
                c.fill_rect(g.l, g.top.max(y1), g.plot_w, 1f64.max((g.top + g.price_h).min(y2) - g.top.max(y1)));
            }
            c.restore();
        }
        // 지지/저항: 가까운 셋씩 점선 + «R1 가격»(뒤로 갈수록 옅게 · 글 = 위 눈금 글꼴 · 아래 붙임)
        if let Some((res, sup)) = &inp.sr {
            for (lvs, col, t) in [(res, bad, "R"), (sup, good, "S")] {
                for (j, pv) in lvs.iter().copied().enumerate() {
                    if !(pv > 0.0) || pv < v.lo || pv > v.hi { continue; }
                    let yy = round(yf(pv)) + 0.5;
                    c.save(); c.s.stroke = col.into(); c.s.a = 0.75 - j as f64 * 0.15; c.s.dash = vec![4.0, 4.0]; c.s.lw = 1.0; c.line(g.l, yy, g.l + g.plot_w, yy); c.restore();
                    c.s.fill = col.into(); c.s.align = "left"; c.s.base = "bottom"; c.text(&format!("{t}{} {}", j + 1, to_fixed(pv, dp)), g.l + 2.0, yy - 2.0, false);
                }
            }
        }
        // POC(보이는 봉 가격별 체결량 합 최대 · 같으면 먼저 넘은 것)
        {
            let (mut vol, mut best, mut bv): (HashMap<u64, f64>, Option<f64>, f64) = (HashMap::new(), None, -1.0);
            for r in rows { for l in &r.lv { let e = vol.entry(l.0.to_bits()).or_insert(0.0); *e += l.1; if *e > bv { bv = *e; best = Some(l.0); } } }
            if let Some(px) = best.filter(|p| *p >= v.lo && *p <= v.hi) {
                let yy = round(yf(px)) + 0.5;
                c.save(); c.s.stroke = "--amber".into(); c.s.lw = 1.6; c.s.a = 0.9; c.line(g.l, yy, g.l + g.plot_w, yy); c.restore();
                let s2 = format!("{}{}", if g.narrow { "" } else { "POC " }, to_fixed(px, dp));
                let tw = c.measure(&s2) + 8.0;
                c.s.fill = "--amber".into(); c.fill_rect(g.l + g.plot_w + 2.0, yy - 8.0, tw.min(g.r - 2.0), 16.0);
                c.s.fill = "--on-fill".into(); c.s.align = "left"; c.s.base = "middle"; c.text(&s2, g.l + g.plot_w + 5.0, yy, false);
            }
        }
        // 거래량(색 = 델타 부호)
        let vmax = rows.iter().map(|r| r.v[7]).fold(f64::NEG_INFINITY, f64::max);
        let vmax = if vmax == 0.0 || vmax.is_nan() { 1.0 } else { vmax };
        for (i, r) in rows.iter().enumerate() {
            let hh = 1f64.max(r.v[7] / vmax * (g.vol_h - 4.0));
            c.s.a = 0.5; c.s.fill = if r.v[8] >= 0.0 { good } else { bad }.into(); c.fill_rect(xf(i as f64) - bw / 2.0, g.vol_y + g.vol_h - hh, bw, hh);
        }
        c.s.a = 1.0;
        for (i, r) in rows.iter().enumerate() {
            let cx = round(xf(i as f64)) + 0.5;
            let col = if r.v[6] >= r.v[3] { good } else { bad };
            let (y1, y2) = (yf(r.v[3].max(r.v[6])), yf(r.v[3].min(r.v[6])));
            c.s.stroke = col.into(); c.s.lw = 1.0; c.line(cx, yf(r.v[4]), cx, yf(r.v[5]));
            c.s.fill = col.into(); c.fill_rect(cx - bw / 2.0, y1, bw, 1f64.max(y2 - y1));
        }
        let bub = self.bubbles(rows, &v);
        if !bub.is_empty() {
            let (mx, rmax) = (bub[0].2, if g.narrow { 11.0 } else { 18.0 });
            c.save(); c.begin(); c.rect(g.l, g.top, g.plot_w, g.price_h); c.clip();
            for b in bub.iter().take(40) {
                c.begin(); c.arc(xf(b.0 as f64), yf(b.1), 3.0 + (rmax - 3.0) * (b.2 / mx).sqrt());
                let k = if b.3 { good } else { bad }; c.s.fill = k.into(); c.s.stroke = k.into(); c.s.lw = 1.0;
                c.s.a = 0.34; c.fill(); c.s.a = 0.95; c.stroke();
            }
            c.restore();
        }
        // 지표(5분 차트와 같은 스위치·색 · 계산 = 그 칸 전체 봉 · 선 = 보이는 봉 · 값 없는 봉에서 끊김)
        let all = self.rows_of(n);
        let cs: Vec<(f64, f64)> = all.iter().map(|r| (r.v[0], r.v[6])).collect();
        let mut ls: Vec<(HashMap<u64, f64>, String, f64, Vec<f64>, f64)> = vec![];
        let pr = crate::ovl::par(&self.asset); // 길이 = 5분 차트와 같은 자산별 튜닝값·사용자 값
        for (k, _, sm, wd) in IND {
            if !inp.ind.contains(&k) { continue; }
            let nn = match k { "ema5" => pr.ema[0], "ema20" => pr.ema[1], "smma21" => pr.smma[0], _ => pr.smma[1] };
            let m = if sm { crate::ovl::smma(&cs, nn) } else { crate::ovl::ema(&cs, nn) };
            ls.push((m.into_iter().map(|(t, x)| (t.to_bits(), x)).collect(), format!("--ma-{k}"), wd, vec![], 0.9));
        }
        if inp.ind.contains(&"bb") {
            let bb = crate::ovl::bollinger(&cs, pr.bb.0, pr.bb.1);
            for j in [0, 2] { ls.push((bb.iter().map(|(t, x)| (t.to_bits(), x[j])).collect(), muted.into(), 1.0, vec![3.0, 3.0], 0.55)); }
        }
        for (m, col, wd, dash, a) in ls {
            c.save(); c.begin(); c.rect(g.l, g.top, g.plot_w, g.price_h); c.clip();
            c.s.stroke = col; c.s.lw = wd; c.s.a = a; c.s.dash = dash;
            c.begin();
            let mut on = false;
            for (i, r) in rows.iter().enumerate() {
                let Some(y) = m.get(&r.v[0].to_bits()) else { on = false; continue };
                if on { c.lt(xf(i as f64), yf(*y)); } else { c.mv(xf(i as f64), yf(*y)); on = true; }
            }
            c.stroke(); c.restore();
        }
        // 가격선 -- 주문 칸은 주문 층(끌 수 있는 선)이 그린다
        let tag = |c: &mut G, v0: f64, col: &str, t: &str, dash: &[f64]| {
            if !(v0 > 0.0) { return; }
            let mut yy = yf(v0);
            let off = if yy < g.top { "↑" } else if yy > g.top + g.price_h { "↓" } else { "" };
            yy = yy.clamp(g.top, g.top + g.price_h);
            c.save(); c.s.stroke = col.into(); c.s.dash = dash.to_vec(); c.s.lw = 1.2; c.s.a = if off.is_empty() { 0.9 } else { 0.45 };
            c.line(g.l, round(yy) + 0.5, g.l + g.plot_w, round(yy) + 0.5); c.restore();
            let s = format!("{}{off}{}", if t.is_empty() { String::new() } else { format!("{t} ") }, to_fixed(v0, dp));
            let tw = c.measure(&s) + 8.0;
            c.s.fill = col.into(); c.fill_rect(g.l + g.plot_w + 2.0, yy - 8.0, tw.min(g.r - 2.0), 16.0);
            c.s.fill = "--on-fill".into(); c.s.align = "left"; c.text(&s, g.l + g.plot_w + 5.0, yy, false);
        };
        if n != self.ord || !inp.ord_layer { for l in &inp.lines { tag(&mut c, l.0, l.1, if g.narrow { "" } else { l.2 }, &l.3); } }
        tag(&mut c, inp.now, ink, "", &[2.0, 3.0]);
        c.s.fill = muted.into(); c.s.base = "alphabetic";
        for (i, al) in [(0, "left"), (rows.len() / 2, "center"), (rows.len() - 1, "right")] {
            c.s.align = al; c.text(&hms(rows[i].v[1], inp.tz), g.l.max((g.l + g.plot_w).min(xf(i as f64))), g.axis_y, false);
        }
        if let Some((t, hn, hy)) = self.hover {
            let k = idx_at(rows, t);
            if k >= 0 {
                let (cx2, r) = (round(xf(k as f64)) + 0.5, &rows[k as usize]);
                c.save(); c.s.stroke = ink.into(); c.s.a = 0.55; c.s.dash = vec![3.0, 3.0]; c.line(cx2, g.top, cx2, g.vol_y + g.vol_h); c.restore();
                if let Some(y) = hy.filter(|y| hn == n && *y >= g.top && *y <= g.top + g.price_h) {
                    let pv2 = v.hi - (y - g.top) / g.price_h * (v.hi - v.lo);
                    c.save(); c.s.stroke = ink.into(); c.s.a = 0.45; c.s.dash = vec![3.0, 3.0]; c.line(g.l, y + 0.5, g.l + g.plot_w, y + 0.5); c.restore();
                    c.s.fill = ink.into(); c.fill_rect(g.l + g.plot_w + 2.0, y - 8.0, g.r - 4.0, 16.0);
                    c.s.fill = "--on-fill".into(); c.s.align = "left"; c.s.base = "middle"; c.text(&to_fixed(pv2, dp), g.l + g.plot_w + 5.0, y, false);
                }
                let mut info = format!("{}  시 {} 고 {} 저 {} 종 {}  델타 {}  {}", hms(r.v[1], inp.tz), to_fixed(r.v[3], dp), to_fixed(r.v[4], dp), to_fixed(r.v[5], dp), to_fixed(r.v[6], dp), qty(r.v[8]), dur(r.v[2] - r.v[1]));
                for (buy, nm) in [(true, "큰 매수"), (false, "큰 매도")] {
                    let u: f64 = bub.iter().filter(|b| b.0 == k as usize && b.3 == buy).map(|b| b.2).sum();
                    if u != 0.0 { info += &format!("  {nm} ${}", if u >= 1e6 { format!("{}M", to_fixed(u / 1e6, 1)) } else { format!("{}k", round(u / 1e3)) }); }
                }
                c.font(400, fz); c.s.base = "alphabetic"; c.s.align = "left";
                c.s.fill = if r.v[6] >= r.v[3] { good } else { bad }.into();
                c.text(&if g.narrow { format!("{}  {}  {}", hms(r.v[1], inp.tz), to_fixed(r.v[6], dp), qty(r.v[8])) } else { info }, g.l + 2.0, 14.0, false);
            }
        }
        (c.ops, head, Some((g, v)))
    }
    /// 보이는 봉 = 칸 폭에 맞춘 봉 수(봉당 7px 안팎 · 최소 30 · 휠로 바꾼 칸은 그 수) · 오른쪽 끝 = 최신 봉(끌어 옮긴 칸은 붙든 봉) · 위아래 여유 14%(보이는 봉으로) + 세로 끌기
    pub fn view(&self, n: usize, g: &Pg) -> Vw {
        let rows = self.rows_of(n);
        let cnt = self.zoom.get(&n).map_or(auto_cnt(g.plot_w), |b| b.round());
        let e = self.edge(n, &rows, cnt);
        let v: Vec<Row> = rows[e.saturating_sub(cnt as usize)..e].to_vec();
        let (lo, hi) = v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), r| (lo.min(r.v[5]), hi.max(r.v[4])));
        let pad = { let p = (hi - lo) * 0.14; if p == 0.0 || p.is_nan() { 1.0 } else { p } };
        let py = self.pan.get(&n).map_or(0.0, |p| p.y);
        Vw { rows: v, cnt, lo: lo - pad + py, hi: hi + pad + py, slot: g.plot_w / cnt }
    }
    /// 칸 창 오른쪽 끝(배타 인덱스): 실시간 = 끝 · 옮김 = 붙든 봉 번호까지 · 왼쪽 끝은 첫 봉 앞으로 못 감(풋프린트 chartPanEdge)
    fn edge(&self, n: usize, rows: &[Row], cnt: f64) -> usize {
        let len = rows.len();
        match self.pan.get(&n).and_then(|p| p.end) { None => len, Some(b) => rows.iter().position(|r| r.v[0] > b).unwrap_or(len).max((cnt as usize).min(len)) }
    }
    /// 오른쪽 끝을 e 로(반올림 · 왼쪽 한계 · 끝 이상 = 실시간으로 돌아감 -- 풋프린트 chartPanTo)
    fn set_edge(&mut self, n: usize, rows: &[Row], cnt: f64, e: f64) {
        let len = rows.len();
        let e = e.round().clamp((cnt as usize).min(len) as f64, len as f64) as usize;
        self.pan.entry(n).or_default().end = (e < len).then(|| rows[e - 1].v[0]);
    }
    /// 휠(칸 위): 보이는 봉 수 × wheel_k -- 실시간 = 오른쪽 끝(최신 봉) 고정 · 옮긴 창 = 커서 밑 봉 고정(at = 플롯 안 커서 비율 · 풋프린트 chartZoomAt)
    pub fn wheel_cell(&mut self, n: usize, dy: f64, plot_w: f64, at: f64) {
        let rows = self.rows_of(n);
        let (auto, len) = (auto_cnt(plot_w), rows.len() as f64);
        let hi = len.max(auto).min(240.0);
        let b0 = self.zoom.get(&n).copied().unwrap_or(auto);
        let b1 = (b0 * wheel_k(dy)).clamp(ZOOM_MIN, hi);
        let e0 = self.edge(n, &rows, b0.round()) as f64;
        self.zoom.insert(n, b1);
        if self.pan.get(&n).is_some_and(|p| p.end.is_some()) { self.set_edge(n, &rows, b1.round(), e0 + (1.0 - at) * (b1.round().min(len) - b0.round().min(len))); }
    }
    /// 휠(호가 띠 위): 보이는 열 수 × wheel_k -- 지금 = 오른쪽 끝 고정 · 옮긴 창 = 커서 밑 시각 고정(칸과 같은 규칙) · meta = book::long_meta
    pub fn wheel_band(&mut self, dy: f64, at: f64, meta: Option<(f64, f64, usize)>) {
        let k0 = self.band_cols() as f64;
        self.band = Some((self.band.unwrap_or(BAND_MAX) * wheel_k(dy)).clamp(BAND_MIN, BAND_MAX));
        if let (Some(t), Some((_, dt, _))) = (self.band_end, meta) { self.set_band_end(t + (1.0 - at) * (self.band_cols() as f64 - k0) * dt, meta); }
    }
    /// 띠 오른쪽 끝을 시각 t 로(끝 열 반 칸 안 = 지금으로 돌아감 · 왼쪽 = 받은 첫 열 + 보이는 창)
    fn set_band_end(&mut self, t: f64, meta: Option<(f64, f64, usize)>) {
        let Some((t0, dt, cols)) = meta else { return };
        let k = self.band_cols().min(cols) as f64;
        self.band_end = (k < cols as f64 && t < t0 + cols as f64 * dt - dt / 2.0).then(|| t.max(t0 + k * dt));
    }
    /// 띠가 오른쪽 끝에서 건너뛰는 열(붙든 시각 → 새 열이 와도 그 시각 · 0 = 지금)
    fn band_skip(&self, meta: Option<(f64, f64, usize)>) -> usize {
        let (Some(t), Some((t0, dt, cols))) = (self.band_end, meta) else { return 0 };
        let k = self.band_cols().min(cols);
        (cols as i64 - ((t - t0) / dt).round() as i64).clamp(0, (cols - k) as i64) as usize
    }
    /// 누르기(풋프린트 press): 칸 = 그 칸 지난 그림 자리로(px 당 봉 · 가격) · 띠 = (오른쪽 끝 시각, px 당 초)
    fn press_cell(&mut self, n: usize, x: f64, y: f64) {
        let Some((g, v, _)) = self.geo.get(&n) else { return };
        let e0 = self.edge(n, &self.rows_of(n), v.cnt) as f64;
        self.drag = Some(Drag { n: Some(n), x, y, e0, per: 1.0 / v.slot, py0: self.pan.get(&n).map_or(0.0, |p| p.y), ypp: (v.hi - v.lo) / g.price_h, moved: false });
    }
    fn press_band(&mut self, x: f64, plot_w: f64, meta: Option<(f64, f64, usize)>) {
        let Some((t0, dt, cols)) = meta else { return };
        let k = self.band_cols().min(cols);
        self.drag = Some(Drag { n: None, x, y: 0.0, e0: t0 + (cols - self.band_skip(meta)) as f64 * dt, per: k as f64 * dt / plot_w, py0: 0.0, ypp: 0.0, moved: false });
    }
    /// 끌기(풋프린트 drag_to): 5px 넘어야 시작 · 오른쪽으로 끌면 과거 · 칸은 세로로 가격도(아래로 끌면 그림이 내려감) -- 반환 = 옮겼나
    fn drag_to(&mut self, cx: f64, cy: f64, meta: Option<(f64, f64, usize)>) -> bool {
        let Some(d) = self.drag.as_mut() else { return false };
        if !d.moved && (cx - d.x).hypot(cy - d.y) < 5.0 { return false; }
        d.moved = true;
        let (n, e, py) = (d.n, d.e0 - (cx - d.x) * d.per, d.py0 + (cy - d.y) * d.ypp);
        match n {
            Some(n) => {
                let rows = self.rows_of(n);
                let cnt = self.geo.get(&n).map_or(auto_cnt(0.0), |g| g.1.cnt);
                self.set_edge(n, &rows, cnt, e);
                self.pan.entry(n).or_default().y = py;
            }
            None => self.set_band_end(e, meta),
        }
        true
    }
    /// 촘촘한 띠 디바운스: 원하는 것이 바뀌면 그 시각부터 다시 셈 · FINE_WAIT_MS 동안 그대로 + 끄는 중 아님 = Ok(묻기·갱신) · 아니면 Err(남은 ms · 끄는 중 = 0)
    fn fine_due(&mut self, want: Option<(u32, usize)>, now: f64) -> Result<(), f64> {
        if want != self.fine_w.0 { self.fine_w = (want, now); }
        if self.drag.as_ref().is_some_and(|d| d.moved) { return Err(0.0); }
        let left = FINE_WAIT_MS - (now - self.fine_w.1);
        if left > 0.0 { Err(left) } else { Ok(()) }
    }
    /// 더블클릭 = 처음(기본 봉 수 · 최신 · 세로 밀기 없음) -- 칸
    pub fn home_cell(&mut self, n: usize) { self.zoom.remove(&n); self.pan.remove(&n); }
    /// 띠가 보이는 열 수(정수)
    fn band_cols(&self) -> usize { self.band.unwrap_or(BAND_MAX).round() as usize }
    /// 커서: 그 칸 캔버스 안 x·y → 그 봉 첫 체결 시각(다섯 칸이 함께)
    pub fn hover_at(&self, n: usize, xx: f64, yy: f64) -> Option<(f64, usize, Option<f64>)> {
        let (g, v, _) = self.geo.get(&n)?;
        let i = round((xx - g.l) / v.slot - 0.5 - (v.cnt - v.rows.len() as f64));
        if i < 0.0 || i >= v.rows.len() as f64 { return None; }
        Some((v.rows[i as usize].v[1], n, Some(yy)))
    }
    /// 주문 칸 고르기(칸 제목) -- 기억
    pub fn pick(&mut self, n: usize) { if n == self.ord { return; } self.ord = n; self.out.push(serde_json::json!({"Store": {"key": "tickOrd2k", "val": n.to_string()}})); }
}
/// 칸 폭에 맞춘 기본 봉 수(봉당 7px 안팎 · 최소 30)
fn auto_cnt(plot_w: f64) -> f64 { 30f64.max((plot_w / 7.0).floor()) }
pub fn panel_geo(w: f64, h: f64) -> Pg {
    let narrow = w < 420.0;
    let (r, top, vol_h, axis_h) = (if narrow { 50.0 } else { 84.0 }, 22.0, 12f64.max(round(h * 0.07)), 14.0);
    Pg { w, h, l: 6.0, r, top, plot_w: w - 6.0 - r, price_h: h - top - vol_h - axis_h - 6.0, vol_y: h - vol_h - axis_h, vol_h, axis_y: h - axis_h + 10.0, narrow }
}
/// 그 시각을 품은 봉 = 첫 체결이 그 시각 이하인 마지막 봉(없으면 −1)
pub fn idx_at(rows: &[Row], t: f64) -> i64 {
    let (mut a, mut b, mut k) = (0i64, rows.len() as i64 - 1, -1i64);
    while a <= b { let m = (a + b) >> 1; if rows[m as usize].v[1] <= t { k = m; a = m + 1; } else { b = m - 1; } }
    k
}
fn hms(ms: f64, tz: i64) -> String { let s = ((ms / 1000.0).floor() as i64 - tz * 60).rem_euclid(86_400); format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) }
fn dur(ms: f64) -> String { let s = 0f64.max(round(ms / 1000.0)); if s < 90.0 { format!("{s}초") } else { format!("{}분", round(s / 60.0)) } }
fn qty(v: f64) -> String { let a = v.abs(); format!("{}{}", if v < 0.0 { "−" } else { "+" }, if a >= 1000.0 { format!("{}k", to_fixed(a / 1000.0, 1)) } else { to_fixed(a, if a >= 10.0 { 0 } else { 1 }) }) }

/// 가격선(원본 priceLines): 진입(주황) · 무장 익절·손절(지운 선 뺌 · 조각 2개 이상이면 조각마다) -- 계좌 = 원본 latestBinanceAccount
pub fn price_lines(acct: &Value, asset: &str, price: f64) -> Vec<Pl> {
    let mut s = crate::ord::St::new(asset, "", 0.0, &Value::Null);
    (s.acct, s.price) = (acct.clone(), price);
    let mut v = vec![];
    if let Some(p) = s.pos().cloned() { let e = s.entry_usdt(&p, price); if e > 0.0 { v.push((e, "--amber", "진입", vec![])); } }
    if let Some((_, _, b, _)) = s.armed() {
        for (k, t, c) in [("tp", "익절", "--good"), ("sl", "손절", "--bad")] {
            if crate::ord::truthy(&b[format!("{k}_off")]) { continue; }
            let legs = b[format!("{k}_legs")].as_array().filter(|l| l.len() > 1);
            let vs: Vec<f64> = legs.map_or(vec![crate::ord::nz(&b[format!("{k}_level")])], |l| l.iter().map(|g| crate::ord::nz(&g["level"])).collect());
            for x in vs { if x > 0.0 { v.push((x, c, t, vec![6.0, 4.0])); } }
        }
    }
    v
}

// ── 자리(styles.css .tkc: 위 44 · 6열 2줄 · 칸 사이 12·10 · 칸 = 위 테 1 + 4 + 제목 줄 · 나머지 캔버스) ──
const PAD_TOP: f64 = 44.0;
const TITLE_H: f64 = 17.0;
/// 오른쪽 호가 띠(12-06 펜 메모 «호가 차트를 오른쪽 사이드로 위아래로 길게» · 전엔 바닥 전폭 12-01): 폭 = 상자의 13%(200~280) -- 1920×1080 에서 ~237 ·
///   높이 = 다섯 칸 격자 전체(위 줄 위 ~ 아래 줄 바닥) · 칸 격자는 그 왼쪽(사이 12) -- 상자 폭이 1000 미만이면 없음
fn band_w(w0: f64) -> f64 { (w0 * 0.13).clamp(200.0, 280.0) }
fn col_on(w: f64) -> bool { w >= 1000.0 }
/// 띠 길이 = cols 900 × AGG 초 = 2시간(12-01 사용자 «2시간으로» · 서버 최대 = 900 × 60 = 15시간) · 묻기도 AGG 초마다(열 하나가 새로 차는 주기)
const AGG: u32 = 8;
/// (격자 폭, 격자 높이(상태 글이 있으면 그 줄 + 8 만큼 짧게)) · 오른쪽 띠 [x, y, w, h](없으면 None)
fn band_rect(w0: f64, h: f64, status: bool) -> ((f64, f64), Option<[f64; 4]>) {
    let gh = h - PAD_TOP - if status { 26.0 } else { 0.0 };
    if !col_on(w0) { return ((w0, gh), None); }
    let bw = band_w(w0);
    ((w0 - bw - 12.0, gh), Some([w0 - bw, PAD_TOP, bw, gh]))
}
/// 칸 n 의 (칸 왼쪽 위, 칸 폭, 칸 높이) -- 상자 = 차트 svg 상자 w×h(오른쪽 호가 띠 몫 빼고)
pub fn cells(w0: f64, h: f64, status: bool) -> Vec<(usize, [f64; 4])> {
    let (w, gh) = band_rect(w0, h, status).0;
    let (cw6, rh) = ((w - 5.0 * 12.0) / 6.0, (gh - 10.0) / 2.0);
    SIZES.iter().enumerate().map(|(i, n)| {
        let (col, span, rr) = if i < 3 { (2 * i, 2, 0) } else { (3 * (i - 3), 3, 1) };
        (*n, [col as f64 * (cw6 + 12.0), PAD_TOP + rr as f64 * (rh + 10.0), span as f64 * cw6 + (span - 1) as f64 * 12.0, rh])
    }).collect()
}

thread_local! { static ST: RefCell<St> = RefCell::new(St { ord: 2000, ..Default::default() }); }
pub fn on() -> bool { ST.with(|s| s.borrow().on) }
/// 휴대폰 앱(rtapp): 다섯 칸 격자 대신 고른 한 칸만(None = 격자)
pub fn set_solo(n: Option<usize>) { ST.with(|s| s.borrow_mut().solo = n); }
/// 합성 자료(rtapp · 서버 연결 전): 시험 입력 한 장(fixture/tick_in.json 의 원소)을 그대로 싣는다
pub fn demo(s: &Value) {
    ST.with(|t| { let mut st = t.borrow_mut();
        st.asset = s["asset"].as_str().unwrap_or("").into();
        for (nn, x) in s["d"].as_object().into_iter().flatten() { if let Ok(n) = nn.parse() { st.d.insert(n, D { rows: x["rows"].as_array().map_or(vec![], |r| r.iter().filter_map(row).collect()), cur: row(&x["cur"]) }); } }
        st.big = s["big"].as_array().map_or(vec![], |b| b.iter().filter_map(|b| b.as_array()).filter(|a| a.len() >= 5).map(|a| [0, 1, 2, 3, 4].map(|i| a[i].as_f64().unwrap_or(if a[i] == true { 1.0 } else { 0.0 }))).collect());
    });
}
pub fn set_on(on: bool) { ST.with(|s| { let mut s = s.borrow_mut(); s.on = on; if !on { s.geo.clear(); } }); }
/// 기억(localStorage tickOrd2k)
pub fn init(v: &Value) { if let Some(n) = v["tickOrd2k"].as_str().and_then(|s| s.parse::<usize>().ok()).filter(|n| SIZES.contains(n)) { ST.with(|s| s.borrow_mut().ord = n); } }
pub fn on_get(body: Option<&str>) { ST.with(|s| s.borrow_mut().on_get(body)); }
/// 버린 옛 코인 답(web.rs inp stale) -- 답 기다림만 푼다(reset 은 이 칸이 그려질 때 코인이 바뀐 것을 봐야 돌아서, 그리기 사이에 갔다 오면 busy 가 남았다)
pub fn release() { ST.with(|s| s.borrow_mut().busy = false); }
pub fn on_acct(body: Option<&str>) { let j: Value = body.and_then(|b| serde_json::from_str(b).ok()).unwrap_or(Value::Null); ST.with(|s| s.borrow_mut().acct = if crate::ord::truthy(&j["ok"]) { j } else { Value::Null }); }
pub fn take_out() -> Vec<Value> { ST.with(|s| std::mem::take(&mut s.borrow_mut().out)) }
/// 주문 층 자리(원본 fpTickFrame): 주문 칸 캔버스 화면 자리 + 그 칸 가격 축 · 지금가 -- 틱 보기가 아니거나 칸에 봉이 없으면 None
pub fn frame() -> Option<(crate::ord::Geo, f64)> {
    ST.with(|s| {
        let s = s.borrow();
        if !s.on { return None; }
        let (g, v, o) = s.geo.get(&s.ord)?;
        Some((crate::ord::Geo { mt: g.top, pb: g.top + g.price_h, ymax: v.hi, ymin: v.lo, ml: g.l, cw: g.plot_w, e: o[0], f: o[1] }, s.price))
    })
}
/// 시험(compare/ord_e2e.py): 칸 제목 자리 [n, x, y, w, h](화면 px)
pub fn test_hits() -> Vec<(usize, [f64; 4])> { ST.with(|s| s.borrow().geo.iter().map(|(n, (_, _, o))| (*n, [o[0], o[1] - TITLE_H, 80.0, TITLE_H])).collect()) }

/// 차트 자리에 그린다(tabs.rs) -- 상자 = (o, w, h) 화면 px
pub fn ui(ch: &mut crate::Chart, ui: &mut eframe::egui::Ui, now: f64, o: eframe::egui::Pos2, w: f64, h: f64) {
    use eframe::egui::{pos2, vec2, Align2, Event, Rect};
    let p = ui.painter();
    let measure = |s: &str, z: f64, wt: u16| crate::draw::measure(p, s, z, wt);
    let (events, hover, dbl) = ui.input(|i| (i.events.clone(), i.pointer.hover_pos().filter(|_| !crate::quiet()), i.pointer.button_double_clicked(eframe::egui::PointerButton::Primary)));
    let asset = ch.feed.asset.clone();
    let price = ch.feed.prices.get(&asset).copied().filter(|v| *v > 0.0).unwrap_or(ch.feed.price);
    let dens = ch.feed.fpl_maps[0].as_ref().and_then(|m| { // 1일 지도 heatmap_history 마지막 판(liquidationDensityHistory)
        let bw = m["bin_width"].as_f64().filter(|b| *b != 0.0)?;
        if m["warmed_up"] != true { return None; }
        let last = m["heatmap_history"].as_array()?.last()?;
        Some((last["bins"].as_array().map_or(vec![], |b| b.iter().map(|b| (b["price"].as_f64().unwrap_or(f64::NAN), b["weight_pct"].as_f64().unwrap_or(0.0))).collect()), bw))
    });
    let dp = crate::asset_cfg(&asset).map_or(1, |c| c.1);
    let sr = crate::ovl::sr_live(ch.feed.fpl_maps[0].as_ref(), price, &ch.feed.candles, ch.view.tf_k).map(|(r, s)| (r.iter().map(|q| q.0).collect(), s.iter().map(|q| q.0).collect()));
    ST.with(|s| {
        let mut st = s.borrow_mut();
        st.poll(now, false, &asset, &ch.feed.urls.api, &mut ch.feed.out);
        crate::book::tick_long(now, &asset, &ch.feed.urls.api, AGG, &mut ch.feed.out);
        st.price = price;
        let ind = IND.iter().map(|x| x.0).chain(["bb"]).filter(|k| crate::inp::line_on(k)).collect();
        let inp = In { now: price, lines: price_lines(&st.acct, &asset, price), dens, dp, tz: ch.cfg.tz_off_min, ord_layer: crate::ord::on(), ind, sr };
        let stat = if st.err.is_empty() { String::new() } else { format!("틱 봉 지연 ({})", st.err) };
        let cs = match st.solo { Some(n) => vec![(n, [0.0, PAD_TOP, w, h - PAD_TOP - if stat.is_empty() { 0.0 } else { 26.0 }])], None => cells(w, h, !stat.is_empty()) }; // 휴대폰 앱: 고른 한 칸이 상자 전부
        // 손: 캔버스 위 움직임 = 커서(다섯 칸 같은 시각) · 밖 = 지움 · 칸 제목 누르기 = 주문 칸
        let canvas = |c: &[f64; 4]| Rect::from_min_size(o + vec2(c[0] as f32, (c[1] + 5.0 + TITLE_H) as f32), vec2(c[2] as f32, (c[3] - 5.0 - TITLE_H) as f32));
        st.hover = match hover { // 주문 층 단추 위 = 캔버스 pointerleave
            Some(q) if !crate::ordui::grabs(q) => cs.iter().find(|(_, c)| canvas(c).contains(q)).and_then(|(n, c)| { let r = canvas(c); ui.ctx().set_cursor_icon(eframe::egui::CursorIcon::Crosshair); st.hover_at(*n, (q.x - r.left()) as f64, (q.y - r.top()) as f64) }),
            _ => None,
        };
        // 휠·더블클릭(12-01): 칸 캔버스 위 = 그 칸 봉 수 · 호가 띠 위 = 띠 시간 창 · 더블클릭 = 처음(기본) 상태 · Ctrl+휠 = 브라우저 확대(풋프린트처럼 안 받음) · 가로 휠 = 안 받음(옮기기 없음)
        let band = band_rect(w, h, !stat.is_empty()).1;
        let on_band = |q: eframe::egui::Pos2| band.is_some_and(|b| Rect::from_min_size(o + vec2(b[0] as f32, b[1] as f32), vec2(b[2] as f32, b[3] as f32)).contains(q));
        let cell_at = |q: eframe::egui::Pos2| cs.iter().find(|(_, c)| canvas(c).contains(q)).map(|(n, c)| (*n, canvas(c)));
        // 끌기(12-01): 칸 플롯(가격 눈금 칸 빼고 · 거래량까지) · 띠 플롯 위 누르기 = 잡기 -- 주문 층이 잡는 자리(선·초안·들어간 선 꼬리표 · ordui::grabs)는 주문 층 몫(그 누르기는 ordui 가 먼저 지운다)
        let meta = crate::book::long_meta(false);
        let bp = band.map(band_plot);
        let in_bp = |q: eframe::egui::Pos2| bp.is_some_and(|b| { let (x, y) = ((q.x - o.x) as f64, (q.y - o.y) as f64); x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3] });
        let down = ui.input(|i| i.pointer.primary_down());
        for ev in &events {
            match ev {
                Event::PointerButton { pos, button: eframe::egui::PointerButton::Primary, pressed: true, modifiers, .. } if !modifiers.shift && !crate::ordui::grabs(*pos) => {
                    if let Some((n, r)) = cell_at(*pos) {
                        let ok = st.geo.get(&n).is_some_and(|(g, _, _)| { let (x, y) = ((pos.x - r.left()) as f64, (pos.y - r.top()) as f64); x >= g.l && x <= g.l + g.plot_w && y >= g.top && y <= g.vol_y + g.vol_h });
                        if ok { st.press_cell(n, pos.x as f64, pos.y as f64); }
                    } else if in_bp(*pos) { st.press_band(pos.x as f64, bp.map_or(1.0, |b| b[2] - b[0]), meta); }
                }
                Event::PointerMoved(pos) if st.drag.is_some() => { if down { st.drag_to(pos.x as f64, pos.y as f64, meta); } else { st.drag = None; } }
                Event::PointerButton { pos, button: eframe::egui::PointerButton::Primary, pressed: false, .. } => {
                    if st.drag.take().is_some_and(|d| d.moved) { continue; } // 끌고 놓은 자리가 칸 제목이어도 주문 칸을 안 바꾼다
                    if let Some((n, _)) = cs.iter().find(|(_, c)| Rect::from_min_size(o + vec2(c[0] as f32, (c[1] + 5.0) as f32), vec2(c[2] as f32, TITLE_H as f32)).contains(*pos)) { st.pick(*n); }
                }
                Event::MouseWheel { unit, delta, modifiers, .. } if !modifiers.ctrl && delta.y.abs() >= delta.x.abs() => {
                    let Some(q) = hover else { continue };
                    let dy = -delta.y as f64 * match unit { eframe::egui::MouseWheelUnit::Line => 40.0, eframe::egui::MouseWheelUnit::Page => 800.0, _ => 1.0 };
                    if let Some((n, r)) = cell_at(q) {
                        let g = panel_geo(r.width() as f64, r.height() as f64);
                        st.wheel_cell(n, dy, g.plot_w, (((q.x - r.left()) as f64 - g.l) / g.plot_w).clamp(0.0, 1.0));
                    } else if on_band(q) { st.wheel_band(dy, bp.map_or(1.0, |b| (((q.x - o.x) as f64 - b[0]) / (b[2] - b[0])).clamp(0.0, 1.0)), meta); }
                }
                _ => {}
            }
        }
        if let Some(q) = hover.filter(|_| dbl && !crate::shielded(ui.ctx())) { if let Some((n, _)) = cell_at(q) { st.home_cell(n); } else if on_band(q) { (st.band, st.band_end) = (None, None); } }
        let mut geo = HashMap::new();
        for (n, c) in &cs {
            let r = canvas(c);
            p.line_segment([o + vec2(c[0] as f32, c[1] as f32 + 0.5), o + vec2((c[0] + c[2]) as f32, c[1] as f32 + 0.5)], eframe::egui::Stroke::new(1.0, crate::draw::rgba(crate::fp::Col::SoftLine, 1.0)));
            let (ops, head, g) = st.panel(*n, r.width() as f64, r.height() as f64, &inp, &measure);
            crate::fpd::paint_ops(&p.with_clip_rect(r.intersect(p.clip_rect())), &ops, r.min);
            // 제목: «100틱»(12 · 700) [· 주문] + 덧말(11 · 500 · 흐림)
            let ty = o.y + (c[1] + 5.0 + TITLE_H / 2.0) as f32;
            let b = format!("{n}틱");
            let bwd = crate::draw::measure(p, &b, 12.0, 700) as f32;
            p.text(pos2(o.x + c[0] as f32, ty), Align2::LEFT_CENTER, &b, crate::draw::fid(12.0, 700), crate::draw::rgba(crate::fp::Col::Text, 1.0));
            let mut x = o.x + c[0] as f32 + bwd;
            if *n == st.ord { p.text(pos2(x, ty), Align2::LEFT_CENTER, " · 주문", crate::draw::fid(12.0, 700), crate::draw::rgba(crate::fp::Col::Accent, 1.0)); x += crate::draw::measure(p, " · 주문", 12.0, 700) as f32; }
            p.text(pos2(x + 8.0, ty + 0.5), Align2::LEFT_CENTER, &head, crate::draw::fid(11.0, 500), crate::draw::rgba(crate::fp::Col::Muted, 1.0));
            if let Some((g, v)) = g { geo.insert(*n, (g, v, [r.left() as f64, r.top() as f64])); }
        }
        // 촘촘한 띠: 원하는 (agg, cols) 가 FINE_WAIT_MS 동안 그대로이고 끄는 중이 아니면 묻는다(그 뒤로는 agg 초마다 갱신) · 답 전엔 거친 자료
        let ce = meta.map(|(t0, dt, c)| t0 + c as f64 * dt);
        let want = fine_want(st.band_cols() as f64 * AGG as f64, st.band_end.zip(ce).map_or(0.0, |(t, c)| c - t));
        match st.fine_due(want, now) {
            Ok(()) => crate::book::tick_fine(now, &asset, &ch.feed.urls.api, want, &mut ch.feed.out),
            Err(ms) => if ms > 0.0 { ui.ctx().request_repaint_after(std::time::Duration::from_millis(ms as u64 + 50)); },
        }
        let bw = band_pick(meta, crate::book::long_meta(true), st.band_cols(), st.band_skip(meta), st.band_end);
        if let Some(b) = band { book_band(ui, o, b, geo.get(&st.ord), price, dp, hover, ch.cfg.tz_off_min, &ch.cfg.unit, bw); }
        st.geo = geo;
        if st.drag.as_ref().is_some_and(|d| d.moved) { ui.ctx().set_cursor_icon(eframe::egui::CursorIcon::Grabbing); }
        if !stat.is_empty() { p.text(o + vec2(0.0, (h - 9.0) as f32), Align2::LEFT_CENTER, &stat, crate::draw::fid(12.0, 400), crate::draw::rgba(crate::fp::Col::Muted, 1.0)); }
        if let Some(q) = hover { if cs.iter().any(|(_, c)| Rect::from_min_size(o + vec2(c[0] as f32, (c[1] + 5.0) as f32), vec2(c[2] as f32, TITLE_H as f32)).contains(q)) { ui.ctx().set_cursor_icon(eframe::egui::CursorIcon::PointingHand); } }
    });
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(1000)); // setInterval(poll, 1000)
}

/// 호가 기둥 세로 범위(12-01 실화면: 주문 칸(100틱 등) 범위면 2~3달러라 행이 몇 덩어리뿐이고 지난 5분 중간가가 범위 밖 → 띠 자신의 범위로):
///   띠 창 중간가 최저~최고 ∪ 지금가 · 위아래 여유 = max(폭 15%, 호가 칸 3개) · 띠가 아직 없으면 주문 칸 범위
fn band_span(mid: Option<(f64, f64, f64)>, price: f64, fallback: (f64, f64)) -> (f64, f64) {
    let Some((mlo, mhi, bs)) = mid else { return fallback };
    let (lo, hi) = if price > 0.0 { (mlo.min(price), mhi.max(price)) } else { (mlo, mhi) };
    let pad = ((hi - lo) * 0.15).max(bs * 3.0);
    (lo - pad, hi + pad)
}
/// 시각 눈금 간격(초): 눈금이 n 개 이하가 되는 가장 짧은 간격(n = 플롯 폭 / 55 · 2~8 -- 좁은 세로 띠에서 «05:30» 글이 겹치지 않게)
fn tick_step(total_s: f64, n: f64) -> f64 { [60.0, 120.0, 300.0, 600.0, 900.0, 1800.0, 3600.0, 7200.0, 10800.0, 21600.0].into_iter().find(|s| total_s / s <= n).unwrap_or(43200.0) }
fn tick_n(plot_w: f64) -> f64 { (plot_w / 55.0).floor().clamp(2.0, 8.0) }
/// 띠 플롯 [x0, 위, x1, 바닥](상자 b 안 · 왼쪽 6 ~ 오른쪽 32 앞 = «정보판» 서랍 손잡이(29) 자리 -- 12-06 가격 눈금 칸(84) 없앰 · 꼬리표는 띠 안에)
fn band_plot(b: [f64; 4]) -> [f64; 4] { [b[0] + 6.0, b[1] + 5.0 + TITLE_H + 6.0, b[0] + b[2] - 32.0, b[1] + b[3] - 16.0] }
/// 띠 머리 창 길이: 90분 이상 = 시간(소수 한 자리) · 아래 = 분 -- 기본 7200초 = «2시간»
fn span_txt(s: f64) -> String { if s >= 5400.0 { format!("{}시간", (s / 360.0).round() / 10.0) } else { format!("{}분", (s / 60.0).round()) } }
/// 지금 창: 오른쪽 끝이 한 열(AGG 초) 안이면 «지금»(촘촘한 자료 끝은 거친 자료보다 몇 초 늦다)
fn live(back: f64) -> bool { back < AGG as f64 }
/// 띠 머리 덧말: «지난 5분» / «5분 창 · 10분 전까지» · 좁은 띠(400 미만)는 창 길이만
fn band_head(secs: f64, back: f64, narrow: bool, px: f64) -> String {
    let span = if live(back) { format!("지난 {}", span_txt(secs)) } else { format!("{} 창 · {} 전까지", span_txt(secs), span_txt(back)) };
    if narrow { span } else { format!("{span} · 1px ≈ {}초 · 기울기", px_secs(px)) }
}
/// 1px 당 초: 1 이상 = 정수(기본 그대로) · 아래 = 소수 한 자리
fn px_secs(v: f64) -> String { if v >= 1.0 { format!("{}", v.round()) } else { to_fixed(v, 1) } }
/// 호가 띠(12-06 오른쪽 세로 칸 · 전엔 바닥 -- 12-01 사용자 «호가 5분 프로파일을 바닥에 최대 너비» · 시안 15시간 → «2시간으로»): 풋프린트 «지난 5분 호가 띠»(book.rs 농도 4단 · 기울기 색 중간가 선 · 툴팁)를
///   오른쪽 세로 칸에 · 기본 5분 창(촘촘한 1초 자료 · 끌면 받은 2시간 거친 자료 안). 가로 = band_plot · 세로 = 보이는 창 중간가 범위(band_span) ·
///   cols = 보이는 열(휠 확대 · 오른쪽 끝 = 지금) · 가격 꼬리표 = 띠 안(위·아래 끝 글 + 지금가 알약) · 바닥 = 시각 눈금(tick_step).
#[allow(clippy::too_many_arguments)]
fn book_band(ui: &eframe::egui::Ui, o: eframe::egui::Pos2, b: [f64; 4], ord: Option<&(Pg, Vw, [f64; 2])>, price: f64, dp: usize, hover: Option<eframe::egui::Pos2>, tz: i64, unit: &str, (fine, cols, skip, secs, back): (bool, usize, usize, f64, f64)) {
    use crate::fp::{Anchor, Clip, Col, Prim};
    use eframe::egui::{pos2, vec2, Align2};
    let p = ui.painter();
    let [x0, mt, x1, pb] = band_plot(b);
    let (lo, hi) = band_span(crate::book::long_range(fine, cols, skip), price, ord.map_or((price - 1.0, price + 1.0), |(_, v, _)| (v.lo, v.hi)));
    let (ch, span) = (pb - mt, hi - lo);
    // 머리: 칸 제목과 같은 줄·글꼴(«호가» 12 · 700 + 덧말 11 · 500 흐림)
    let ty = o.y + (b[1] + 5.0 + TITLE_H / 2.0) as f32;
    p.line_segment([o + vec2(b[0] as f32, b[1] as f32 + 0.5), o + vec2((b[0] + b[2]) as f32, b[1] as f32 + 0.5)], eframe::egui::Stroke::new(1.0, crate::draw::rgba(Col::SoftLine, 1.0)));
    p.text(pos2(o.x + b[0] as f32, ty), Align2::LEFT_CENTER, "호가", crate::draw::fid(12.0, 700), crate::draw::rgba(Col::Text, 1.0));
    p.text(pos2(o.x + b[0] as f32 + crate::draw::measure(p, "호가", 12.0, 700) as f32 + 8.0, ty + 0.5), Align2::LEFT_CENTER, &band_head(secs, back, b[2] < 400.0, secs / (x1 - x0)), crate::draw::fid(11.0, 500), crate::draw::rgba(Col::Muted, 1.0));
    if !(span > 0.0) || !(ch > 20.0) { return; }
    let g = crate::fp::Geo { w: b[2], h: pb, ml: x0, mr: 0.0, mt, mb: 0.0, cw: 0.0, ch, plot_bottom: pb, quad_y: pb + 6.0, lane_top: pb, y_min: lo, y_max: hi, y_span: span,
        slot: 0.0, x0b: 0.0, bw: 0.0, row_size: span / ch * 3.0, off: 0.0, row_px: 3.0, current: price, draw_cells: false, trade_x0: x0, trade_w: 0.0, dt_w: 0.0, c_tpo: 0.0, c_del: 0.0, t_anc: 0.0, x_rr: x1 };
    let (mut pr, i) = crate::book::draw_long_in(&g, (x0, x1), fine, cols, skip);
    let Some(i) = i else {
        p.text(pos2(o.x + ((x0 + x1) / 2.0) as f32, o.y + ((mt + pb) / 2.0) as f32), Align2::CENTER_CENTER, "호가 띠를 불러오는 중", crate::draw::fid(12.0, 400), crate::draw::rgba(Col::Muted, 1.0));
        return;
    };
    pr.retain(|q| !matches!(q, Prim::Mono { y, .. } if (*y - (pb - 5.0)).abs() < 1e-9)); // «N시간 전 … 지금» 대신 아래 시각 눈금
    // 가격 꼬리표 = 띠 안에 얹음(12-06 펜 메모 «상/하 가격·현재가 라벨은 다른 방법으로 -- 호가 차트가 넓어지게»): 위·아래 끝 = 왼쪽 위·아래 구석 글(헤일로) ·
    //   지금가 = 오른쪽 끝 안쪽 알약(점선은 그 앞까지) -- 오른쪽 위 기울기 숫자·오른쪽 아래 «지금»과 안 겹친다
    let lab = |y: f64, s: String| Prim::Text { x: x0 + 3.0, y, s, size: 11.0, wt: 600, c: Col::Text, a: 0.85, anchor: Anchor::Start, halo: true, clip: Clip::No };
    pr.push(lab(mt + 12.0, to_fixed(hi, dp)));
    pr.push(lab(pb - 4.0, to_fixed(lo, dp)));
    if price > lo && price < hi {
        let (y, s) = (round(g.y_at(price)) + 0.5, to_fixed(price, dp));
        let pw = crate::draw::measure(p, &s, 11.0, 600) + 8.0;
        pr.push(Prim::Line { pts: vec![[x0, y], [x1 - pw, y]], c: Col::Text, a: 0.55, lw: 1.0, dash: Some(3.0), clip: Clip::No });
        pr.push(Prim::Rect { x: x1 - pw, y: y - 8.0, w: pw, h: 16.0, c: Col::Text, a: 1.0, rx: 0.0, clip: Clip::No });
        pr.push(Prim::Text { x: x1 - 4.0, y: y + 4.0, s, size: 11.0, wt: 600, c: Col::OnFill, a: 1.0, anchor: Anchor::End, halo: false, clip: Clip::No });
    }
    // 바닥 시각 눈금(쪽 시계 · tick_step 의 배수 시각) + 오른쪽 끝 «지금»
    let (t0, tot) = (i.t0, i.cols as f64 * i.dt);
    let st = tick_step(tot, tick_n(x1 - x0));
    let xt = |t: f64| x0 + (t - t0) / tot * (x1 - x0);
    let mut t = ((t0 - tz as f64 * 60.0) / st).ceil() * st + tz as f64 * 60.0;
    while t < t0 + tot - st * 0.4 {
        let s = ((t as i64) - tz * 60).rem_euclid(86_400);
        pr.push(Prim::Line { pts: vec![[xt(t), pb], [xt(t), pb + 4.0]], c: Col::Muted, a: 0.7, lw: 1.0, dash: None, clip: Clip::No });
        pr.push(Prim::Mono { x: xt(t), y: pb + 13.0, s: format!("{:02}:{:02}", s / 3600, s / 60 % 60), size: 9.0, wt: 500, c: Col::Muted, a: 1.0, anchor: Anchor::Middle, halo: false, clip: Clip::No });
        t += st;
    }
    let end = ((t0 + tot) as i64 - tz * 60).rem_euclid(86_400); // 끌어 옮긴 창 = 오른쪽 끝 시각
    pr.push(Prim::Mono { x: x1, y: pb + 13.0, s: if live(back) { "지금".into() } else { format!("{:02}:{:02}", end / 3600, end / 60 % 60) }, size: 9.0, wt: 500, c: Col::Muted, a: 1.0, anchor: Anchor::End, halo: false, clip: Clip::No });
    crate::draw::paint(p, &pr, o, [b[0], b[1], b[2], b[3]], [x0, mt, x1 - x0, ch], 1.0);
    // 툴팁(풋프린트 띠와 같은 book::tip) -- 주문 층 단추 위면 없음
    let Some(q) = hover.filter(|q| !crate::ordui::grabs(*q)) else { return };
    let (mx, my) = ((q.x - o.x) as f64, (q.y - o.y) as f64);
    if !(mx >= i.x0 && mx < i.x1 && my >= mt && my <= pb) { return; }
    if let Some(mut t) = crate::hover::tip_rows(crate::book::tip(&i, mx, hi - (my - mt) * span / ch, tz, dp, unit), [q.x as f64, q.y as f64]) {
        let sr = ui.ctx().content_rect(); crate::draw::tip(&crate::draw::tip_painter(ui.ctx()), &mut t, sr.width(), sr.height()); // 12-03 툴팁 = 맨 위 층
    }
}

#[cfg(test)]
mod t {
    use super::*;
    use crate::fpd::t::{js, near};
    fn fx(f: &str) -> Value { serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }
    fn fw(s: &str, z: f64, wt: u16) -> f64 { s.encode_utf16().count() as f64 * z * 0.55 + wt as f64 / 1000.0 }
    /// 정답지 = 원본 tick_charts.js drawPanel 을 가짜 캔버스·가짜 전역에서 돌린 명령(compare/tick_js.mjs) -- 칸 다섯 × 입력마다 명령 차례·수·글·색 같음 · 수 1e-6 · 칸 제목 덧말 같음 ·
    ///   가격선(원본 priceLines = app.js 계좌 함수) · 커서 시각(at → hover) 같음
    #[test]
    fn js_parity() {
        let inp = fx("tick_in.json");
        let jv = std::env::var("TICK_JS").map(|p| serde_json::from_str::<Value>(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap_or_else(|_| fx("tick_js.json"));
        let mut n = 0;
        for (k, (s, d)) in inp.as_array().unwrap().iter().zip(jv.as_array().unwrap()).enumerate() {
            let mut st = St { on: true, asset: s["asset"].as_str().unwrap().into(), ord: s["ord"].as_u64().unwrap() as usize, err: s["err"].as_str().unwrap_or("").into(), ..Default::default() };
            for (nn, x) in s["d"].as_object().unwrap() { st.d.insert(nn.parse().unwrap(), D { rows: x["rows"].as_array().unwrap().iter().filter_map(row).collect(), cur: row(&x["cur"]) }); }
            st.big = s["big"].as_array().unwrap().iter().map(|b| { let a = b.as_array().unwrap(); [0, 1, 2, 3, 4].map(|i| a[i].as_f64().unwrap_or(if a[i] == true { 1.0 } else { 0.0 })) }).collect();
            st.hover = s["hover"].as_object().map(|h| (h["t"].as_f64().unwrap(), h["n"].as_u64().unwrap() as usize, h["y"].as_f64()));
            let lines = price_lines(&s["acct"], &st.asset, s["price"].as_f64().unwrap());
            let jl: Vec<Value> = lines.iter().map(|l| serde_json::json!([l.2, l.0])).collect();
            assert!(near(&Value::Array(jl.clone()), &d["lines"]), "입력 {k} 가격선 {jl:?} vs {}", d["lines"]);
            let dens = s["dens"].as_object().map(|o| (o["bins"].as_array().unwrap().iter().map(|b| (b["price"].as_f64().unwrap(), b["weightPct"].as_f64().unwrap())).collect(), o["binWidth"].as_f64().unwrap()));
            let ind = if s["ind"] == true { IND.iter().map(|x| x.0).chain(["bb"]).collect() } else { vec![] };
            let px = |k: &str| s["sr"][k].as_array().unwrap().iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect();
            let sr = s["sr"].is_object().then(|| (px("res"), px("sup")));
            let i = In { now: s["price"].as_f64().unwrap(), lines, dens, dp: crate::asset_cfg(&st.asset).map_or(1, |c| c.1), tz: -540, ord_layer: true, ind, sr };
            for (c, nn) in SIZES.into_iter().enumerate() {
                let out = &d["cells"][nn.to_string()];

                let (w, h) = (s["W"][c].as_f64().unwrap(), s["H"][c].as_f64().unwrap());
                let (ops, head, g) = st.panel(nn, w, h, &i, &fw);
                assert_eq!(head, out["head"].as_str().unwrap(), "입력 {k} 칸 {nn} 덧말");
                let e = out["ops"].as_array().unwrap();
                let ops: Vec<Value> = ops.iter().map(js).collect();
                for (j, (a, b)) in ops.iter().zip(e).enumerate() { assert!(near(a, b), "입력 {k} 칸 {nn} 명령 {j}\nrtui {a}\n원본 {b}"); }
                assert_eq!(ops.len(), e.len(), "입력 {k} 칸 {nn} 명령 수");
                n += e.len();
                if let Some((g, v)) = g { st.geo.insert(nn, (g, v, [0.0, 0.0])); }
            }
            for a in s["at"].as_array().unwrap() { // 커서 자리 → 시각(bind at)
                let got = st.hover_at(a[0].as_u64().unwrap() as usize, a[1].as_f64().unwrap(), a[2].as_f64().unwrap()).map(|h| h.0);
                let want = d["at"].as_array().unwrap().iter().find(|x| x[0] == a[0] && x[1] == a[1]).map(|x| x[2].as_f64()).unwrap();
                assert_eq!(got, want, "입력 {k} 커서 {a}");
            }
        }
        assert!(n > 2000, "{n}");
        eprintln!("tick js_parity: 명령 {n}");
    }
    /// 받기: since 없음 → 칸마다 마지막 + 1 · big · 답 오기 전엔 안 묻는다 · 240·2000 자르기 · 실패 글 · 코인이 바뀌면 비움
    /// 호가 기둥 세로 범위: 띠의 5분 중간가 ∪ 지금가 + 여유(폭 15% 와 칸 3개 중 큰 것) · 띠가 없으면 주문 칸 범위
    #[test]
    fn band_span_own_range() {
        assert_eq!(band_span(None, 1700.0, (1699.0, 1701.0)), (1699.0, 1701.0));
        let (lo, hi) = band_span(Some((1690.0, 1700.0, 0.1)), 1705.0, (0.0, 0.0));
        assert!((lo - 1687.75).abs() < 1e-9 && (hi - 1707.25).abs() < 1e-9, "{lo} {hi}"); // 1690~1705 · 여유 2.25
        let (lo, hi) = band_span(Some((1700.0, 1700.2, 0.5)), 1700.1, (0.0, 0.0));
        assert!((lo - 1698.5).abs() < 1e-9 && (hi - 1701.7).abs() < 1e-9, "좁으면 칸 3개 여유 {lo} {hi}");
    }
    /// 오른쪽 띠 자리(12-06): 다섯 칸 오른쪽 · 칸과 띠가 안 겹치고 위아래 격자 전체 · 좁으면 없음 · 시각 눈금 간격(좁은 띠 = 적게)
    #[test]
    fn band_layout() {
        let (w, h) = (1824.0, 915.0);
        let b = band_rect(w, h, false).1.unwrap();
        let cs = cells(w, h, false);
        let right = cs.iter().map(|(_, c)| c[0] + c[2]).fold(0.0, f64::max);
        let bot = cs.iter().map(|(_, c)| c[1] + c[3]).fold(0.0, f64::max);
        assert!((b[0] - right - 12.0).abs() < 1e-9 && (b[0] + b[2] - w).abs() < 1e-9 && b[1] == PAD_TOP && (b[1] + b[3] - h).abs() < 1e-9 && (bot - h).abs() < 1e-9, "오른쪽 띠 = 칸 오른쪽 + 12 ~ 상자 끝 · 위아래 = 격자 전체 {b:?} {right} {bot}");
        assert!((200.0..=280.0).contains(&b[2]));
        assert!(band_rect(900.0, h, false).1.is_none() && (cells(900.0, h, false)[2].1[0] + cells(900.0, h, false)[2].1[2] - 900.0).abs() < 1e-9, "좁으면 띠 없이 칸이 오른쪽 끝까지");
        assert_eq!((tick_step(54_000.0, 8.0), tick_step(5_400.0, 8.0), tick_step(7_200.0, tick_n(147.0))), (7200.0, 900.0, 3600.0));
    }
    /// 휠 확대(12-01): 한 번 = 풋프린트 배율 · 한계(12 ~ 받은 봉 수 · 보관 240) · 오른쪽 끝 최신 봉 · 세로 = 보이는 봉 · 칸마다 따로 · 더블클릭(지움) = 기본 ·
    ///   호가 띠 열(1분 ~ 5분 · 12-06) · 머리 글 · 눈금 간격
    #[test]
    fn wheel_zoom() {
        let mut st = St { on: true, ord: 2000, ..Default::default() };
        let rows: Vec<Row> = (0..100).map(|i| Row { v: [i as f64, i as f64 * 10.0, i as f64 * 10.0 + 5.0, 1.0, 2.0 + i as f64, 0.5, 1.5, 3.0, 1.0, 100.0], lv: vec![] }).collect();
        st.d.insert(100, D { rows, cur: None });
        let g = panel_geo(585.0, 290.0); // 1920 위 줄 칸
        let auto = auto_cnt(g.plot_w);
        assert_eq!((auto, st.view(100, &g).cnt), (70.0, 70.0), "휠 전 = 기본");
        st.wheel_cell(100, -100.0, g.plot_w, 0.5); // 한 번 위로(픽셀 100) = × e^-0.25
        let v = st.view(100, &g);
        assert_eq!((v.cnt, v.rows.len(), v.rows.last().unwrap().v[0]), (55.0, 55, 99.0), "확대 · 오른쪽 끝 = 최신 봉");
        assert!((v.slot - g.plot_w / 55.0).abs() < 1e-9 && (v.hi - (101.0 + 0.14 * 100.5)).abs() < 1e-9, "세로 = 보이는 봉(45~99 고가)");
        for _ in 0..30 { st.wheel_cell(100, -400.0, g.plot_w, 0.5); }
        assert_eq!(st.view(100, &g).cnt, 12.0, "최소 12");
        for _ in 0..30 { st.wheel_cell(100, 400.0, g.plot_w, 0.5); }
        assert_eq!(st.view(100, &g).cnt, 100.0, "받은 봉까지만");
        st.wheel_cell(500, 400.0, g.plot_w, 0.5);
        assert_eq!((st.view(500, &g).cnt, st.view(100, &g).cnt), (70.0, 100.0), "봉 없는 칸 = 기본까지 · 칸마다 따로");
        st.zoom.remove(&100);
        assert_eq!(st.view(100, &g).cnt, 70.0, "더블클릭 = 기본");
        assert_eq!(st.band_cols(), 37, "띠 기본 = 5분(37열 × 8초 = 296초)");
        st.wheel_band(-100.0, 0.5, None);
        assert_eq!(st.band_cols(), 29);
        for _ in 0..30 { st.wheel_band(-400.0, 0.5, None); }
        assert_eq!(st.band_cols(), 8, "띠 최소 1분");
        for _ in 0..30 { st.wheel_band(400.0, 0.5, None); }
        assert_eq!(st.band_cols(), 37, "띠 최대 = 5분(12-06)");
        assert_eq!(fine_want(st.band_cols() as f64 * AGG as f64, 0.0), Some((1, 300)), "5분 창 = 1초 × 300열 촘촘한 자료");
        assert_eq!((band_head(296.0, 3.0, true, 1.0), band_head(296.0, 600.0, true, 1.0), band_head(7200.0, 0.0, false, 4.2)), ("지난 5분".into(), "5분 창 · 10분 전까지".into(), "지난 2시간 · 1px ≈ 4초 · 기울기".into()));
        assert_eq!((span_txt(7200.0), span_txt(600.0), span_txt(5600.0)), ("2시간".into(), "10분".into(), "1.6시간".into()));
        assert_eq!((px_secs(7200.0 / 1690.0), px_secs(600.0 / 1690.0)), ("4".into(), "0.4".into()));
        assert_eq!((tick_step(600.0, 8.0), tick_step(7200.0, 8.0)), (120.0, 900.0));
    }
    /// 끌기 이동(12-01): 5px 문턱 · 오른쪽으로 끌면 과거(봉 폭 단위) · 왼쪽 한계(첫 봉) · 끝까지 끌면 실시간 · 새 봉이 와도 옮긴 창 그대로 · 세로 끌기 = 가격 밀기 ·
    ///   옮긴 창 휠 = 커서 밑 봉 고정 · 더블클릭 = 처음 · 띠: 시각으로 붙듦(새 열이 와도) · 한계 · 지금으로 돌아감
    #[test]
    fn drag_pan() {
        let mk = |i: usize| Row { v: [i as f64, i as f64 * 10.0, i as f64 * 10.0 + 5.0, 1.0, 2.0 + i as f64, 0.5 + i as f64, 1.5, 3.0, 1.0, 100.0], lv: vec![] };
        let mut st = St { on: true, ord: 2000, ..Default::default() };
        st.d.insert(100, D { rows: (0..100).map(mk).collect(), cur: None });
        let g = panel_geo(585.0, 290.0);
        let geo = |st: &mut St| { let v = st.view(100, &g); st.geo.insert(100, (g.clone(), v, [0.0, 0.0])); };
        geo(&mut st);
        let v0 = st.view(100, &g);
        let (slot, ypp) = (v0.slot, (v0.hi - v0.lo) / g.price_h);
        st.press_cell(100, 300.0, 100.0);
        assert!(!st.drag_to(303.0, 102.0, None) && st.pan.is_empty(), "5px 안 = 안 옮김");
        assert!(st.drag_to(300.0 + 10.0 * slot, 100.0, None));
        let v = st.view(100, &g);
        assert_eq!((v.rows[0].v[0], v.rows.last().unwrap().v[0], st.pan[&100].end), (20.0, 89.0, Some(89.0)), "오른쪽 10봉 = 과거로 10봉");
        st.d.get_mut(&100).unwrap().rows.extend((100..110).map(mk));
        assert_eq!(st.view(100, &g).rows.last().unwrap().v[0], 89.0, "새 봉이 와도 옮긴 창 그대로");
        st.drag_to(300.0 + 500.0 * slot, 100.0, None);
        assert_eq!(st.view(100, &g).rows[0].v[0], 0.0, "왼쪽 끝 = 첫 봉");
        st.drag_to(300.0 - 500.0 * slot, 100.0, None);
        assert_eq!((st.pan[&100].end, st.view(100, &g).rows.last().unwrap().v[0]), (None, 109.0), "끝까지 끌면 실시간");
        st.drag_to(300.0, 120.0, None);
        assert!((st.pan[&100].y - 20.0 * ypp).abs() < 1e-9, "아래로 20px = 가격 20px 만큼 위 범위");
        let v = st.view(100, &g);
        st.pan.get_mut(&100).unwrap().y = 0.0;
        let w = st.view(100, &g);
        assert!((v.lo - w.lo - 20.0 * ypp).abs() < 1e-9 && (v.hi - w.hi - 20.0 * ypp).abs() < 1e-9, "세로 = lo·hi 같이 밀기");
        st.drag = None;
        // 옮긴 창 휠: 커서(at 0.5) 밑 봉 고정
        st.pan.insert(100, Pan { end: Some(79.0), y: 0.0 });
        geo(&mut st);
        let mid = |st: &St| { let v = st.view(100, &g); v.rows[v.rows.len() / 2].v[0] };
        let m0 = mid(&st);
        st.wheel_cell(100, -100.0, g.plot_w, 0.5);
        assert!((mid(&st) - m0).abs() <= 1.0, "커서 밑 봉 {m0} → {}", mid(&st));
        assert!(st.pan[&100].end.is_some(), "옮긴 창은 확대해도 옮긴 채");
        st.home_cell(100);
        let v = st.view(100, &g);
        assert_eq!((v.cnt, v.rows.last().unwrap().v[0], st.pan.get(&100)), (70.0, 109.0, None), "더블클릭 = 처음");
        // 띠: 받은 2시간(0초부터 900열 × 8초) · 75열(10분) 창
        let meta = Some((0.0, 8.0, 900));
        st.band = Some(75.0);
        st.press_band(1000.0, 1660.0, meta);
        st.drag_to(1000.0 + 166.0, 0.0, meta); // 띠 폭 10% = 7.5열 = 60초 과거
        assert_eq!((st.band_end, st.band_skip(meta)), (Some(7140.0), 7), "60초 과거 · 7.5열(끝 열 892.5 → 893)");
        assert_eq!(st.band_skip(Some((80.0, 8.0, 900))), 17, "새 열 10개 = 같은 시각이 10열 더 왼쪽");
        st.drag_to(1000.0 + 1e6, 0.0, meta);
        assert_eq!((st.band_end, st.band_skip(meta)), (Some(600.0), 825), "왼쪽 끝 = 받은 첫 열 + 창");
        st.drag_to(1000.0 - 1e6, 0.0, meta);
        assert_eq!(st.band_end, None, "끝까지 끌면 지금");
        st.band = None;
        st.press_band(1000.0, 1660.0, meta);
        st.drag_to(1300.0, 0.0, meta);
        assert!(st.band_end.is_some_and(|e| (e - (7200.0 - 300.0 * 37.0 * 8.0 / 1660.0)).abs() < 1e-6), "기본 5분 창(12-06)도 끌면 과거로 {:?}", st.band_end);
    }
    /// 선명도(12-01): 창 → (agg, cols) · 옮긴 창은 끝까지 담게 cols 를 늘림 · 900 넘으면 거친 자료 · 촘촘한 자료가 창을 덮을 때만 그걸로(지금 창은 한 열 넘게 안 묵은 것)
    #[test]
    fn fine_pick() {
        assert_eq!(fine_want(7200.0, 0.0), None, "2시간 통째 = 거친 자료");
        assert_eq!(fine_want(600.0, 0.0), Some((1, 600)), "10분 = 1초 600열");
        assert_eq!(fine_want(1800.0, 0.0), Some((2, 900)), "30분 = 2초 900열");
        assert_eq!(fine_want(3600.0, 0.0), Some((4, 900)), "1시간 = 4초");
        assert_eq!(fine_want(600.0, 100.0), Some((1, 720)), "100초 옮김 = 700 → 60열 단위 720");
        assert_eq!(fine_want(600.0, 400.0), None, "1초 900열 넘음 = 거친 자료");
        assert_eq!(fine_want(6500.0, 0.0), None, "agg 8 = 거친 자료와 같음");
        let c = Some((0.0, 8.0, 900)); // 거친 자료 끝 = 7200
        assert_eq!(band_pick(c, None, 75, 0, None), (false, 75, 0, 600.0, 0.0), "촘촘한 자료 없음");
        assert_eq!(band_pick(c, Some((6602.0, 1.0, 600)), 75, 0, None), (true, 600, 0, 600.0, 0.0), "지금 창 = 촘촘한 자료 끝(7202)까지");
        assert_eq!(band_pick(c, Some((6000.0, 1.0, 600)), 75, 0, None).0, false, "끝 6600 = 거친 자료보다 한 열 넘게 묵음");
        assert_eq!(band_pick(c, Some((6402.0, 1.0, 800)), 75, 12, Some(7100.0)), (true, 600, 102, 600.0, 100.0), "옮긴 창(끝 7100) = 102열 건너뜀 · 100초 전까지");
        assert_eq!(band_pick(c, Some((6602.0, 1.0, 600)), 75, 12, Some(7100.0)).0, false, "창 시작 6500 이 촘촘한 자료 밖 = 거친 자료");
        assert_eq!(band_pick(c, Some((6602.0, 1.0, 600)), 900, 0, None).0, false, "2시간 통째 = 거친 자료");
        // 디바운스: 바뀐 뒤 400ms 그대로여야 · 또 바뀌면 처음부터 · 끄는 중이면 안 묻음
        let mut st = St::default();
        assert_eq!(st.fine_due(Some((1, 600)), 1000.0), Err(400.0));
        assert_eq!(st.fine_due(Some((1, 600)), 1300.0), Err(100.0));
        assert_eq!(st.fine_due(Some((2, 900)), 1350.0), Err(400.0), "또 바뀜 = 처음부터");
        assert_eq!(st.fine_due(Some((2, 900)), 1750.0), Ok(()));
        st.drag = Some(Drag { n: None, x: 0.0, y: 0.0, e0: 0.0, per: 1.0, py0: 0.0, ypp: 0.0, moved: true });
        assert_eq!(st.fine_due(Some((2, 900)), 1800.0), Err(0.0), "끄는 중");
    }
    #[test]
    fn fetch_flow() {
        let gets = |o: &mut Vec<Req>| o.drain(..).map(|r| match r { Req::Get { url, .. } => url, _ => panic!() }).collect::<Vec<_>>();
        let mut st = St { on: true, ord: 2000, ..Default::default() };
        let mut o = vec![];
        st.poll(10_000.0, false, "eth", "", &mut o);
        assert_eq!(gets(&mut o), ["/api/tick-bars?asset=eth"]);
        st.poll(12_000.0, false, "eth", "", &mut o);
        assert!(o.is_empty(), "답 오기 전");
        let bars: Vec<Value> = (0..250).map(|i| serde_json::json!([i, i * 10, i * 10 + 5, 1, 2, 0.5, 1.5, 3, 1, 100])).collect();
        st.on_get(Some(&serde_json::json!({"ticks": {"100": {"bars": bars, "cur": [250, 2500, 2501, 1, 1, 1, 1, 1, 0, 37]}, "500": {"bars": [[7, 1, 2, 1, 1, 1, 1, 1, 0, 500]]}}, "big": [[41, 5, 1.2, 3, 1]]}).to_string()));
        assert_eq!((st.d[&100].rows.len(), st.d[&100].rows[0].v[0], st.d[&100].cur.as_ref().unwrap().v[9]), (240, 10.0, 37.0));
        st.poll(13_000.0, false, "eth", "", &mut o);
        assert_eq!(gets(&mut o), ["/api/tick-bars?asset=eth&since=250,8,,,&big=42"]);
        st.on_get(Some("HTTP 503"));
        assert_eq!(st.err, "HTTP 503");
        st.poll(14_000.0, false, "eth", "", &mut o); gets(&mut o); st.on_get(None);
        assert_eq!(st.err, "Failed to fetch");
        st.poll(15_000.0, true, "eth", "", &mut o);
        assert!(o.is_empty(), "숨으면 안 묻는다");
        st.poll(16_000.0, false, "btc", "", &mut o);
        assert!(st.d.is_empty() && st.big.is_empty() && st.err.is_empty());
        assert_eq!(gets(&mut o), ["/api/tick-bars?asset=btc"]);
        st.pick(500); st.pick(500);
        assert_eq!((st.ord, st.out.len()), (500, 1));
    }
}
