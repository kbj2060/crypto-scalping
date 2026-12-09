//! 체결 버블(bubble_map.js) -- 카드 머리 보기 «체결 버블»(tabs.rs)이 켠다. 원본 drawInto(큰 화면 · mini 아님)를 캔버스 명령 하나씩 그대로(fpd.rs 의 가짜 붓 G) → 기존 그리기.
//! 옮김: 호가 래스터(/api/flow/heatmap 1초판 300칸·2초판 900칸 -- 보는 창을 다 덮는 판 하나) · 현재가 계단선 · 체결 버블(점·원·큰 체결 고리·금액 글 겹치면 생략) ·
//!   지지·저항 점선(입력 sr = srLevelsLive(3) 모양) · 거래 막대(시계 정각 묶음) · 가격 축·현재가 상자·거래대금 축 · 위 «현재가» 글 · 시간 축 ·
//!   휠 확대(커서 시각 제자리)·가로 이동 · 끌기 = 이동(최근 30분 안) · 더블클릭 = 실시간 · 받기(테이프 30분 한 번 + 매초 since · 1초판 2초 / 2초판 10초 · 400 = 안 모으는 코인).
//! 안 옮김: 지지·저항 자료(srLevelsLive -- 청산맵 1일 지도 쓸림 거르기 · 아직 rtui 에 없음: 페이지는 sr 없이 그린다) · 범례 줄·도구 단추(실시간·확대·축소)·아래 설명 글 ·
//!   시장 맥락 미니(#mcBubble) · 터치·키보드 · 좁은 화면 배치. ponytail: 상태는 이 파일의 thread_local(fpd.rs 와 같은 꼴).
use crate::feed::{Kind, Req};
use crate::fpd::{Op, G};
use crate::data::to_fixed;
use serde_json::Value;
use std::cell::RefCell;

const MAX: f64 = 1800.0;
const MIN_SPAN: f64 = 20.0;
const DEF_SPAN: f64 = 180.0;
const STOPS: [f64; 7] = [0.0, 0.2, 0.4, 0.55, 0.68, 0.84, 1.0];
/// styles.css 2800 --bbm-h0..6 · --bbm-bg · --bbm-price
const HS: [[f64; 3]; 7] = [[18.0, 40.0, 58.0], [24.0, 92.0, 138.0], [60.0, 140.0, 190.0], [150.0, 175.0, 190.0], [226.0, 196.0, 64.0], [232.0, 128.0, 48.0], [214.0, 58.0, 44.0]];
const BG: &str = "rgb(14,30,44)";
const PRICE: &str = "rgb(255,255,255)";
fn round(x: f64) -> f64 { (x + 0.5).floor() }

/// 래스터(/api/flow/heatmap 한 판)
#[derive(Clone, Debug)]
pub struct Ras { pub t0: f64, pub dt: f64, pub cols: usize, pub bs: f64, pub blo: f64, pub nb: usize, pub q: Vec<i8>, pub mid: Vec<f64> }
/// 지지·저항(srLevelsLive) 한 쪽 = [(가격, weight_pct)]
#[derive(Clone, Debug, Default)]
pub struct Sr { pub res: Vec<(f64, f64)>, pub sup: Vec<(f64, f64)> }

pub struct St {
    pub on: bool, pub asset: String, pub rows: Vec<[f64; 4]>, pub bucket: f64, pub end: f64, pub sc: f64, pub none: bool, pub full: bool,
    pub fine: Option<Ras>, pub coarse: Option<Ras>, fine_t: f64, coarse_t: f64,
    busy_t: Option<Option<f64>>, busy_f: bool, busy_c: bool,
    /// VM 보기(span = 보이는 초 · back = 오른쪽 끝이 «지금»에서 몇 초 전) · geo = 지난 그림의 (t0, L, PW)
    pub span: f64, pub back: f64, pub geo: Option<(f64, f64, f64)>,
    drag: Option<(f64, f64, bool)>,
}
impl Default for St {
    fn default() -> Self {
        Self { on: false, asset: String::new(), rows: vec![], bucket: 0.0, end: 0.0, sc: 1.0, none: false, full: false, fine: None, coarse: None, fine_t: 0.0, coarse_t: 0.0,
               busy_t: None, busy_f: false, busy_c: false, span: DEF_SPAN, back: 0.0, geo: None, drag: None }
    }
}

fn won_usd(v: f64) -> String { if v >= 1e6 { format!("${}M", to_fixed(v / 1e6, 1)) } else { format!("${}k", round(v / 1e3) as i64) } }
fn fmt_px(p: f64) -> String { to_fixed(p, if p >= 10.0 { 2 } else { 4 }) }
fn nice(raw: f64) -> f64 {
    let e = 10f64.powf((raw.ln() / std::f64::consts::LN_10).floor());
    let m = raw / e;
    (if m <= 1.0 { 1.0 } else if m <= 2.0 { 2.0 } else if m <= 2.5 { 2.5 } else if m <= 5.0 { 5.0 } else { 10.0 }) * e
}
/// lut() -- |v| 0..127 → 색
fn lut() -> Vec<String> {
    (0..128).map(|k| {
        let v = (k as f64 / 127.0).powf(1.35);
        let mut i = 1;
        while i < STOPS.len() - 1 && v > STOPS[i] { i += 1; }
        let f = (v - STOPS[i - 1]) / (STOPS[i] - STOPS[i - 1]);
        let (a, b) = (HS[i - 1], HS[i]);
        let c: Vec<String> = (0..3).map(|j| (round(a[j] + (b[j] - a[j]) * f) as i64).to_string()).collect();
        format!("rgb({})", c.join(","))
    }).collect()
}
/// new Date(s*1000).toTimeString().slice(0, n) -- tz = getTimezoneOffset(분)
fn hms(s: f64, tz: i64, n: usize) -> String {
    let d = ((s as i64) - tz * 60).rem_euclid(86400);
    let t = format!("{:02}:{:02}:{:02}", d / 3600, d / 60 % 60, d % 60);
    t[..n].to_string()
}

struct Row { t: f64, p: f64, b: f64, s: f64, u: f64 }
struct Lb { x: f64, y: f64, r: f64, u: f64 }
/// 그림 칸 축: 시간 t0 ~ t0 + win → 왼쪽 l0 · 폭 pw · 가격 lo ~ hi → 위 top · 높이 ph
struct Ax { t0: f64, win: f64, l0: f64, pw: f64, top: f64, ph: f64, lo: f64, hi: f64 }
impl Ax {
    fn x_of(&self, t: f64) -> f64 { self.l0 + (t - self.t0) / self.win * self.pw }
    fn y_of(&self, p: f64) -> f64 { self.top + self.ph - (p - self.lo) / (self.hi - self.lo) * self.ph }
    fn clip(&self, g: &mut G) { g.save(); g.begin(); g.rect(self.l0, self.top, self.pw, self.ph); g.clip(); }
}
/// 축 글(테 3 · 차트 바탕)
fn halo(g: &mut G, s: &str, x: f64, y: f64, c: &str) { g.s.lw = 3.0; g.s.stroke = "--chart-bg".into(); g.stroke_text(s, x, y); g.s.fill = c.into(); g.text(s, x, y, false); }
/// 그림 칸 위 글(테 4 · 짙은 바탕 -- 버블 금액·지지/저항) -- halo 와 테 두께·색이 다르다
fn dark_halo(g: &mut G, s: &str, x: f64, y: f64, c: &str) { (g.s.lw, g.s.stroke) = (4.0, "rgba(14,30,44,0.9)".into()); g.stroke_text(s, x, y); g.s.fill = c.into(); g.text(s, x, y, false); }

/// 체결 열지도(칸 = dt × bs · 색 = lut)
fn heat(g: &mut G, ax: &Ax, mr: &Ras, t_end: f64) {
    let lt = lut();
    let (col_w, row_h) = (mr.dt / ax.win * ax.pw, mr.bs / (ax.hi - ax.lo) * ax.ph);
    for c2 in 0..mr.cols {
        let tc2 = mr.t0 + c2 as f64 * mr.dt;
        if tc2 + mr.dt <= ax.t0 || tc2 > t_end { continue; }
        for j in 0..mr.nb {
            let v = mr.q[c2 * mr.nb + j]; if v == 0 { continue; }
            let pj = (mr.blo + j as f64) * mr.bs; if pj < ax.lo - mr.bs || pj > ax.hi + mr.bs { continue; }
            g.s.fill = lt[(v as i32).abs().min(127) as usize].clone(); g.fill_rect(ax.x_of(tc2), ax.y_of(pj + mr.bs / 2.0), col_w + 0.6, row_h + 0.6);
        }
    }
}
/// 1초 버블(작은 쪽부터 · 큰 것 = 고리 + 금액 이름표 -- 겹치면 뺀다)
fn bubbles(g: &mut G, ax: &Ax, rows: &mut [Row], narrow: bool, sc: f64) {
    let win = ax.win;
    let zs = (180.0 / win).sqrt();
    let k = if narrow { 5.0 } else { 10.0 } * zs;
    let mut labels: Vec<Lb> = vec![];
    rows.sort_by(|p, q| p.u.total_cmp(&q.u));
    for x in rows.iter() {
        let col = if x.b >= x.s { "--good" } else { "--bad" };
        let (cx, cy) = (ax.x_of(x.t + 0.5), ax.y_of(x.p));
        (g.s.fill, g.s.stroke) = (col.into(), col.into());
        if x.u < 25000.0 * sc { g.s.a = 0.7; g.begin(); g.arc(cx, cy, if narrow { 1.6 } else { 2.0 }); g.fill(); continue; }
        let r = (if narrow { 13.0 } else { 28.0 } * zs).min(3.0 + k * (x.u / 1e5 / sc).sqrt());
        g.begin(); g.arc(cx, cy, r); g.s.a = 0.6; g.fill(); g.s.a = 1.0; g.s.lw = 1.2; g.stroke();
        if x.u >= if narrow { 2e5 } else { 1e5 } * sc * win / 180.0 {
            (g.s.lw, g.s.stroke) = (1.6, PRICE.into()); g.begin(); g.arc(cx, cy, r + 2.5); g.stroke();
            labels.push(Lb { x: cx, y: cy, r, u: x.u });
        }
    }
    g.s.a = 1.0;
    g.font(800, if narrow { 10.5 } else { 12.0 }); (g.s.base, g.s.align) = ("middle", "left");
    let mut placed: Vec<(f64, f64)> = vec![];
    labels.sort_by(|p, q| q.u.total_cmp(&p.u));
    for lb in labels.iter().take(if win > 180.0 { 10 } else { 40 }) {
        let txt = won_usd(lb.u);
        let tw = g.measure(&txt);
        let mut tx = lb.x + lb.r + 5.0;
        if tx + tw > ax.l0 + ax.pw - 4.0 { tx = lb.x - lb.r - 5.0 - tw; }
        if placed.iter().any(|p| (p.1 - lb.y).abs() < 14.0 && (p.0 - tx).abs() < tw + 6.0) { continue; }
        placed.push((tx, lb.y));
        dark_halo(g, &txt, tx, lb.y, PRICE);
    }
}
/// 지지·저항 선(범위 밖 첫 줄 = 위·아래 끝에 화살표 글)
fn sr_lines(g: &mut G, ax: &Ax, sr: &Sr, last: f64) {
    let (l0, pw, top, ph) = (ax.l0, ax.pw, ax.top, ax.ph);
    let mut edge: Vec<(bool, String, f64)> = vec![];
    let sr_line = |g: &mut G, yy: f64, c: &str, lw: f64| {
        ax.clip(g);
        (g.s.stroke, g.s.lw) = (c.into(), lw); g.s.dash = vec![6.0, 4.0]; g.line(l0, yy, l0 + pw, yy);
        g.restore();
    };
    g.font(700, 11.0); (g.s.base, g.s.align) = ("middle", "left");
    for (res, lv) in [(true, &sr.res), (false, &sr.sup)] {
        let c = if res { "--liq-resistance" } else { "--liq-support" };
        for (i, &(pv, wp)) in lv.iter().enumerate() {
            let tag = format!("{}{}", if res { "저항" } else { "지지" }, i + 1);
            if !(pv > 0.0) { continue; }
            if pv < ax.lo || pv > ax.hi { if i == 0 { edge.push((res, tag, pv)); } continue; }
            let yy = round(ax.y_of(pv)) + 0.5;
            sr_line(g, yy, c, 1f64.max(4f64.min(round(1.0 + wp * 3.0))));
            dark_halo(g, &format!("{tag} {}", fmt_px(pv)), l0 + 6.0, yy - 9.0, c);
        }
    }
    for (res, tag, p) in edge {
        let d = (p / last - 1.0) * 100.0;
        let c = if res { "--liq-resistance" } else { "--liq-support" };
        let txt = format!("{tag} {}{}{}{}%", fmt_px(p), if res { " ↑ " } else { " ↓ " }, if d > 0.0 { "+" } else { "" }, to_fixed(d, 2));
        sr_line(g, if res { top + 1.5 } else { top + ph - 1.5 }, c, 2.0);
        dark_halo(g, &txt, l0 + 6.0, if res { top + 13.0 } else { top + ph - 13.0 }, c);
    }
}
/// 아래 거래대금 막대(bkk 초 묶음 · 매수 | 매도) + 눈금 선 → (bkk, 눈금 간격, 위 끝)
fn vol_bars(g: &mut G, ax: &Ax, rows: &[Row], t_end: f64, narrow: bool, base: f64, vh: f64) -> (f64, f64, f64) {
    let (win, l0, pw, t0) = (ax.win, ax.l0, ax.pw, ax.t0);
    let bkk = 1f64.max(round(win / if narrow { 30.0 } else { 60.0 }));
    let k0 = (t0 / bkk).floor();
    let nb = ((t_end / bkk).floor() - k0 + 1.0) as usize;
    let mut vb = vec![[0.0f64; 2]; nb];
    for x in rows { let i = ((x.t / bkk).floor() - k0).max(0.0).min(nb as f64 - 1.0) as usize; vb[i][0] += x.b; vb[i][1] += x.s; }
    let vmax = vb.iter().fold(1f64, |m, b| m.max(b[0]).max(b[1]));
    let vs = nice(vmax / 2.0);
    let vtop = vs * (vmax / vs).ceil();
    let y_v = |val: f64| y_v(base, vh, vtop, val);
    (g.s.lw, g.s.stroke, g.s.a) = (1.0, "--line".into(), 0.82);
    let mut gv = vs;
    while gv <= vtop + 1e-9 { let gy = round(y_v(gv)) + 0.5; g.line(l0, gy, l0 + pw, gy); gv += vs; }
    g.s.a = 1.0;
    let bw2 = pw * bkk / win;
    let hw = 1f64.max(bw2 * 0.39);
    g.save(); g.begin(); g.rect(l0, base - vh, pw, vh + 1.0); g.clip();
    for (i2, b) in vb.iter().enumerate() {
        let x = ax.x_of((k0 + i2 as f64) * bkk) + bw2 * 0.11;
        let (hb, hs) = (base - y_v(b[0]), base - y_v(b[1]));
        g.s.a = 0.86; g.s.fill = "--good".into(); g.fill_rect(x, base - hb, hw, hb); g.s.fill = "--bad".into(); g.fill_rect(x + hw, base - hs, hw, hs);
    }
    g.restore(); g.s.a = 1.0;
    (bkk, vs, vtop)
}
/// 거래대금 → y(바닥 base · 높이 vh − 2 = 위 끝 vtop)
fn y_v(base: f64, vh: f64, vtop: f64, val: f64) -> f64 { base - val / vtop * (vh - 2.0) }
/// 오른쪽 가격 눈금 + 현재가 알약(넓은 화면만)
fn price_axis(g: &mut G, ax: &Ax, last: f64, r0: f64) {
    let (l0, pw, top, ph) = (ax.l0, ax.pw, ax.top, ax.ph);
    let ly = ax.y_of(last);
    let ps = nice((ax.hi - ax.lo) / 3f64.max(ph / 70.0));
    let dec = 0f64.max(-((ps.ln() / std::f64::consts::LN_10) + 1e-9).floor()) as usize;
    g.font(600, 12.0); (g.s.base, g.s.align) = ("middle", "left");
    let mut p = (ax.lo / ps).ceil() * ps;
    while p <= ax.hi { let y = ax.y_of(p); if !(y < top + 6.0 || y > top + ph - 6.0 || (y - ly).abs() < 14.0) { halo(g, &to_fixed(p, dec), l0 + pw + 6.0, y, "--muted"); } p += ps; }
    if ly >= top && ly <= top + ph {
        let lab = fmt_px(last); g.font(800, 13.0);
        let bw = (r0 - 4.0).min(g.measure(&lab) + 12.0);
        g.s.fill = PRICE.into(); g.begin(); g.round_rect(l0 + pw + 2.0, ly - 11.0, bw, 22.0, 6.0); g.fill();
        g.s.fill = BG.into(); g.text(&lab, l0 + pw + 8.0, ly + 1.0, false);
    }
}
/// 아래 시각 눈금(30초~10분 간격 · 세로 점선)
fn time_axis(g: &mut G, ax: &Ax, t_end: f64, tz: i64, narrow: bool, base: f64) {
    let (l0, pw, top) = (ax.l0, ax.pw, ax.top);
    let ev = [30.0, 60.0, 120.0, 300.0, 600.0].into_iter().find(|&s| s >= ax.win / 2f64.max(pw / 70.0)).unwrap_or(600.0);
    g.font(700, if narrow { 12.0 } else { 13.0 }); (g.s.align, g.s.base, g.s.stroke) = ("center", "top", "--line".into());
    let mut s = (ax.t0 / ev).ceil() * ev;
    while s < t_end {
        let xs = ax.x_of(s);
        if !(xs < l0 + 24.0 || xs > l0 + pw - 24.0) {
            g.s.fill = "--muted".into(); g.text(&hms(s, tz, if ev < 60.0 { 8 } else { 5 }), xs, base + 8.0, false);
            let xr = round(xs) + 0.5;
            g.line(xr, base, xr, base + 5.0);
            g.s.a = 0.35; g.s.dash = vec![3.0, 4.0]; g.line(xr, top, xr, base); g.s.dash = vec![]; g.s.a = 1.0;
        }
        s += ev;
    }
    g.s.stroke = "--line".into(); g.line(l0, base + 0.5, l0 + pw, base + 0.5);
}

impl St {
    /// 31 drawInto(cv, st, false) -- 반환 = (명령, 상태 글 #bubbleMapStatus)
    pub fn draw(&mut self, w: f64, h: f64, tz: i64, sr: Option<&Sr>, m: &dyn Fn(&str, f64, u16) -> f64) -> (Vec<Op>, String) {
        let mut g = G::new(m);
        if w <= 0.0 || h <= 0.0 { return (vec![], String::new()); }
        let narrow = w < 560.0;
        self.geo = None;
        let (win, back) = (self.span, self.back);
        let t_end = self.end - back;
        let t0 = t_end - win;
        let (mut lo, mut hi, bk) = (f64::INFINITY, f64::NEG_INFINITY, self.bucket);
        let f = self.fine.as_ref();
        let fine_ok = f.is_some_and(|f| f.t0 <= t0 && f.t0 + f.cols as f64 * f.dt >= t_end - 10.0);
        let mm = if fine_ok { f } else { self.coarse.as_ref().or(f) };
        let mut rows: Vec<Row> = vec![];
        for r in &self.rows {
            if r[0] < t0 || r[0] > t_end { continue; }
            let p = r[1] * bk;
            rows.push(Row { t: r[0], p, b: r[2] * p, s: r[3] * p, u: (r[2] + r[3]) * p });
            if p < lo { lo = p; } if p > hi { hi = p; }
        }
        let mut mids: Vec<[f64; 2]> = vec![];
        if let Some(mr) = mm {
            for c in 0..mr.cols {
                let (tc, v) = (mr.t0 + c as f64 * mr.dt, mr.mid[c]);
                if tc + mr.dt <= t0 || tc > t_end || !(v > 0.0) { continue; }
                mids.push([tc, v]); if v < lo { lo = v; } if v > hi { hi = v; }
            }
        }
        let st = if self.none { "이 코인은 1초 체결 테이프를 모으지 않습니다" } else if !self.full { "체결 버블을 기다리는 중…" } else if rows.is_empty() { "이 구간에 체결이 없습니다" } else { "" }.to_string();
        if rows.is_empty() && mids.is_empty() { return (vec![], st); }
        let last = match (mm, self.rows.last()) { (Some(mr), _) if mr.mid[mr.cols - 1] > 0.0 => mr.mid[mr.cols - 1], (_, Some(r)) => r[1] * bk, _ => (lo + hi) / 2.0 };
        let pad = ((hi - lo) * 0.35).max(last * 0.0002);
        let min_w = mm.map_or(0.0, |mr| mr.bs * 14.0).max(last * 0.0018);
        lo -= pad; hi += pad;
        if hi - lo < min_w { let cm = (hi + lo) / 2.0; lo = cm - min_w / 2.0; hi = cm + min_w / 2.0; }
        let (l0, r0, top, axis_h, gap) = (if narrow { 0.0 } else { 1.0 }, if narrow { 0.0 } else { 68.0 }, 22.0, 28.0, 6.0);
        let pw = w - l0 - r0;
        let ih = h - top - axis_h;
        let vh = round(ih * 0.2);
        let ph = ih - vh - gap;
        let base = top + ih;
        let ax = Ax { t0, win, l0, pw, top, ph, lo, hi };
        self.geo = Some((t0, l0, pw));

        ax.clip(&mut g);
        g.s.fill = BG.into(); g.fill_rect(l0, top, pw, ph);
        if let Some(mr) = mm { heat(&mut g, &ax, mr, t_end); }
        if !mids.is_empty() {
            let cw = mm.unwrap().dt / win * pw;
            (g.s.stroke, g.s.lw) = (PRICE.into(), 2.0); g.begin();
            for (i, d) in mids.iter().enumerate() { let (x, y) = (ax.x_of(d[0]), ax.y_of(d[1])); if i > 0 { g.lt(x, y); } else { g.mv(x, y); } g.lt(x + cw, y); }
            g.stroke();
        }
        bubbles(&mut g, &ax, &mut rows, narrow, self.sc);
        g.restore();
        if let Some(sr) = sr { sr_lines(&mut g, &ax, sr, last); }
        let (bkk, vs, vtop) = vol_bars(&mut g, &ax, &rows, t_end, narrow, base, vh);
        if !narrow {
            price_axis(&mut g, &ax, last, r0);
            g.font(600, 12.0); g.s.align = "left";
            let mut gv2 = vs;
            while gv2 <= vtop + 1e-9 { halo(&mut g, &won_usd(gv2), l0 + pw + 6.0, y_v(base, vh, vtop, gv2), "--muted"); gv2 += vs; }
            halo(&mut g, &format!("{}초 합", bkk as i64), l0 + pw + 6.0, base - 8.0, "--muted");
        }
        g.font(700, 13.0); g.s.align = "center";
        halo(&mut g, &format!("현재가 {}{}", fmt_px(last), if back != 0.0 { " · 지난 구간(더블클릭 = 실시간)" } else { "" }), l0 + pw / 2.0, 10.0, "--text");
        time_axis(&mut g, &ax, t_end, tz, narrow, base);
        (g.ops, st)
    }

    // ── 조작(285-299) ──
    pub fn set_view(&mut self, span: f64, back: f64) {
        self.span = MIN_SPAN.max(MAX.min(span));
        self.back = 0f64.max((MAX - self.span).min(back));
        if self.back < 1.0 { self.back = 0.0; }
    }
    pub fn time_at(&self, x: f64) -> f64 { self.geo.map_or(0.0, |(t0, l, pw)| t0 + (x - l) / pw * self.span) }
    pub fn zoom_at(&mut self, t: f64, f: f64) {
        let Some((t0, _, _)) = self.geo else { return };
        let span = MIN_SPAN.max(MAX.min(self.span * f));
        let frac = (t - t0) / self.span;
        self.set_view(span, self.end - (t - frac * span + span));
    }
    pub fn pan_px(&mut self, dx: f64, back0: Option<f64>) { if let Some((_, _, pw)) = self.geo { let b = back0.unwrap_or(self.back) + dx / pw * self.span; self.set_view(self.span, b); } }
    pub fn reset_view(&mut self) { self.set_view(DEF_SPAN, 0.0); }

    // ── 받기(43-84 · 92-98 poll) ──
    fn reset_data(&mut self, a: &str) { *self = Self { on: self.on, asset: a.into(), span: self.span, back: self.back, ..Default::default() }; }
    pub fn set_on(&mut self, on: bool) { self.on = on; if on { self.fine_t = 0.0; self.coarse_t = 0.0; } }
    pub fn poll(&mut self, now: f64, hidden: bool, asset: &str, api: &str, out: &mut Vec<Req>) {
        if asset != self.asset { self.reset_data(asset); }
        if !self.on { return; }
        if self.busy_t.is_none() && !hidden && !self.none {
            let last = self.rows.last().map_or(0.0, |r| r[0]);
            let since = if self.full && last != 0.0 { Some(last - 15.0) } else { None };
            self.busy_t = Some(since);
            out.push(Req::Get { kind: Kind::BbmTape, url: format!("{api}/api/bubble-tape?asset={asset}&sec={MAX}{}", since.map_or(String::new(), |s| format!("&since={s}"))) });
        }
        let fine = self.back + self.span <= 290.0;
        let (busy, t, gap) = if fine { (self.busy_f, self.fine_t, 2000.0) } else { (self.busy_c, self.coarse_t, 10000.0) };
        if busy || hidden || now - t < gap { return; }
        if fine { (self.busy_f, self.fine_t) = (true, now); } else { (self.busy_c, self.coarse_t) = (true, now); }
        out.push(Req::Get { kind: if fine { Kind::BbmHeatF } else { Kind::BbmHeatC }, url: format!("{api}/api/flow/heatmap?symbol={asset}usdt{}", if fine { "&cols=300&agg=1" } else { "&cols=900&agg=2" }) });
    }
    /// 응답 -- body "400" = 이 코인은 안 모음(접착이 400 을 따로 넘긴다) · None = 실패(직전 값 유지)
    pub fn on_get(&mut self, kind: Kind, body: Option<&str>) {
        let j: Option<Value> = match body { Some("400") => Some(serde_json::json!({ "none": true, "rows": [] })), Some(b) => serde_json::from_str(b).ok(), None => None };
        match kind {
            Kind::BbmTape => {
                let since = self.busy_t.take().flatten();
                let Some(j) = j else { return };
                if j["none"] == true { self.none = true; return; }
                let new: Vec<[f64; 4]> = j["rows"].as_array().map(|a| a.iter().filter_map(|r| { let r = r.as_array()?; Some([0, 1, 2, 3].map(|i| r.get(i).and_then(Value::as_f64).unwrap_or(0.0))) }).collect()).unwrap_or_default();
                let end = j["end"].as_f64().unwrap_or(0.0);
                let lo = end - MAX - 5.0;
                let mut keep: Vec<[f64; 4]> = if let Some(s) = since { self.rows.iter().filter(|r| r[0] <= s).copied().collect() } else { vec![] };
                keep.extend(new);
                self.rows = keep.into_iter().filter(|r| r[0] >= lo).collect();
                self.bucket = j["bucket"].as_f64().unwrap_or(0.0); self.end = end; self.full = true;
                self.sc = j["whale_usd"].as_f64().filter(|v| *v != 0.0).unwrap_or(1e5) / 1e5;
            }
            Kind::BbmHeatF | Kind::BbmHeatC => {
                let fine = kind == Kind::BbmHeatF;
                if fine { self.busy_f = false; } else { self.busy_c = false; }
                let Some(j) = j else { return };
                let r = if j["none"] == true { None } else { ras(&j) };
                if fine { self.fine = r; } else { self.coarse = r; }
            }
            _ => {}
        }
    }
}
pub(crate) fn b64(s: &str) -> Vec<u8> {
    let v = |c: u8| match c { b'A'..=b'Z' => c - b'A', b'a'..=b'z' => c - b'a' + 26, b'0'..=b'9' => c - b'0' + 52, b'+' => 62, _ => 63 };
    let bs: Vec<u8> = s.bytes().filter(|c| *c != b'=' && !c.is_ascii_whitespace()).map(v).collect();
    bs.chunks(4).flat_map(|c| { let n = c.iter().enumerate().fold(0u32, |a, (i, &x)| a | (x as u32) << (18 - 6 * i)); [(n >> 16) as u8, (n >> 8) as u8, n as u8].into_iter().take(c.len() - 1) }).collect()
}
pub(crate) fn ras(j: &Value) -> Option<Ras> {
    let q: Vec<i8> = b64(j["qty_i8"].as_str()?).into_iter().map(|b| b as i8).collect();
    let mid: Vec<f64> = b64(j["mid_b64"].as_str()?).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect();
    let (cols, nb) = (j["cols"].as_u64()? as usize, j["n_bins"].as_u64()? as usize);
    if q.len() < cols * nb || mid.len() < cols || cols == 0 { return None; }
    Some(Ras { t0: j["t0_ms"].as_f64()? / 1000.0, dt: j["dt_s"].as_f64()?, cols, bs: j["bin_size"].as_f64()?, blo: j["bin_lo"].as_f64()?, nb, q, mid })
}

// ── 페이지 ──
thread_local! { static ST: RefCell<St> = RefCell::new(St::default()); }
pub fn set_on(on: bool) { ST.with(|s| s.borrow_mut().set_on(on)); }
pub fn on_get(kind: &str, body: Option<&str>) {
    let k = match kind { "BbmTape" => Kind::BbmTape, "BbmHeatF" => Kind::BbmHeatF, _ => Kind::BbmHeatC };
    ST.with(|s| s.borrow_mut().on_get(k, body));
}
/// 풋프린트 차트 자리에 그린다(tabs.rs) -- 상자 = (o, w, h)
pub fn ui(ch: &mut crate::Chart, ui: &mut eframe::egui::Ui, now: f64, o: eframe::egui::Pos2, w: f64, h: f64) {
    use eframe::egui::{Event, MouseWheelUnit, PointerButton};
    let p = ui.painter();
    let measure = |s: &str, z: f64, wt: u16| crate::draw::measure(p, s, z, wt);
    let (events, hover, dbl, down) = ui.input(|i| (i.events.clone(), i.pointer.hover_pos(), i.pointer.button_double_clicked(PointerButton::Primary), i.pointer.primary_down()));
    let sv = |q: eframe::egui::Pos2| ((q.x - o.x) as f64, (q.y - o.y) as f64);
    let inb = |q: eframe::egui::Pos2| { let (x, y) = sv(q); x >= 0.0 && y >= 0.0 && x <= w && y <= h };
    ST.with(|s| {
        let mut st = s.borrow_mut();
        for ev in &events {
            match ev {
                Event::MouseWheel { unit, delta, modifiers, .. } if hover.is_some_and(inb) && st.geo.is_some() => {
                    let k = match unit { MouseWheelUnit::Line => 40.0, MouseWheelUnit::Page => 800.0, _ => 1.0 };
                    let (dx, dy) = (-delta.x as f64 * k, -delta.y as f64 * k);
                    if dx.abs() > dy.abs() || modifiers.shift { st.pan_px(if dx != 0.0 { dx } else { dy }, None); } else { let t = st.time_at(sv(hover.unwrap()).0); st.zoom_at(t, (dy * 0.0015).exp()); }
                }
                Event::PointerButton { pos, button: PointerButton::Primary, pressed: true, .. } if inb(*pos) && st.geo.is_some() => { let b = st.back; st.drag = Some((pos.x as f64, b, false)); }
                Event::PointerButton { button: PointerButton::Primary, pressed: false, .. } => st.drag = None,
                Event::PointerMoved(pos) => if let Some((x0, b0, moved)) = st.drag.filter(|_| down) {
                    let dx = pos.x as f64 - x0;
                    if !moved && dx.abs() < 4.0 { continue; }
                    st.drag = Some((x0, b0, true));
                    st.pan_px(dx, Some(b0));
                },
                _ => {}
            }
        }
        if dbl && hover.is_some_and(inb) && !crate::shielded(ui.ctx()) { st.reset_view(); }
        st.poll(now, false, &ch.feed.asset.clone(), &ch.feed.urls.api, &mut ch.feed.out);
        let (ops, msg) = st.draw(w, h, ch.cfg.tz_off_min, None, &measure);
        crate::fpd::paint_ops(p, &ops, o);
        if !msg.is_empty() { crate::draw::text(p, o + eframe::egui::vec2(12.0, h as f32 - 8.0), &msg, 12.0, 600, crate::draw::rgba(crate::fp::Col::Muted, 1.0), crate::fp::Anchor::Start, false); }
        if hover.is_some_and(inb) { ui.ctx().set_cursor_icon(if st.drag.is_some_and(|d| d.2) { eframe::egui::CursorIcon::Grabbing } else { eframe::egui::CursorIcon::Crosshair }); }
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(1000)); // 361 setInterval 1초
    });
}

#[cfg(test)]
mod t {
    use super::*;
    use crate::fpd::t::{js, near};
    fn fx(f: &str) -> Value { serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }
    fn fw(s: &str, z: f64, wt: u16) -> f64 { s.encode_utf16().count() as f64 * z * 0.55 + wt as f64 / 1000.0 }
    fn rv(v: &Value) -> Option<Ras> {
        if v.is_null() || v["none"] == true { return None; }
        let a = |k: &str| v[k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect::<Vec<_>>();
        Some(Ras { t0: v["t0"].as_f64().unwrap(), dt: v["dt"].as_f64().unwrap(), cols: v["cols"].as_u64().unwrap() as usize, bs: v["bs"].as_f64().unwrap(), blo: v["blo"].as_f64().unwrap(),
                   nb: v["nb"].as_u64().unwrap() as usize, q: a("q").into_iter().map(|x| x as i8).collect(), mid: a("mid") })
    }
    /// 정답지 = 원본 bubble_map.js drawInto 를 가짜 캔버스에서 돌린 명령(compare/bbm_js.mjs) -- 명령 차례·수·글·색 같음 · 수 1e-6 · 상태 글 같음 · 조작(zoomAt·panPx·setView) span·back 1e-9
    #[test]
    fn js_parity() {
        let inp = fx("bbm_in.json");
        let jv = std::env::var("BBM_JS").map(|p| serde_json::from_str::<Value>(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap_or_else(|_| fx("bbm_js.json"));
        let mut n = 0;
        for (k, (s, d)) in inp.as_array().unwrap().iter().zip(jv.as_array().unwrap()).enumerate() {
            let rows = s["rows"].as_array().unwrap().iter().map(|r| [0, 1, 2, 3].map(|i| r[i].as_f64().unwrap())).collect();
            let mut st = St { on: true, asset: s["asset"].as_str().unwrap().into(), rows, bucket: s["bucket"].as_f64().unwrap(), end: s["end"].as_f64().unwrap(), sc: s["sc"].as_f64().unwrap(),
                              none: s["none"] == true, full: s["full"] == true, fine: rv(&s["fine"]), coarse: rv(&s["coarse"]), ..Default::default() };
            st.set_view(s["span"].as_f64().unwrap(), s["back"].as_f64().unwrap());
            let sr = s["sr"].as_object().map(|o| { let side = |k: &str| o[k].as_array().unwrap().iter().map(|l| (l["price"].as_f64().unwrap_or(f64::NAN), l["weight_pct"].as_f64().unwrap_or(0.0))).collect(); Sr { res: side("res"), sup: side("sup") } });
            let (ops, msg) = st.draw(s["W"].as_f64().unwrap(), s["H"].as_f64().unwrap(), -540, sr.as_ref(), &fw);
            assert_eq!(msg, d["status"].as_str().unwrap(), "입력 {k} 상태 글");
            let e = d["ops"].as_array().unwrap();
            let ops: Vec<Value> = ops.iter().map(js).collect();
            for (j, (a, b)) in ops.iter().zip(e).enumerate() { assert!(near(a, b), "입력 {k} 명령 {j}\nrtui {a}\n원본 {b}"); }
            assert_eq!(ops.len(), e.len(), "입력 {k} 명령 수");
            n += e.len();
            for a in s["nav"].as_array().unwrap() {
                let act = &a[0];
                match act[0].as_str().unwrap() {
                    "z" => { let t = st.time_at(act[1].as_f64().unwrap()); st.zoom_at(t, act[2].as_f64().unwrap()); }
                    "p" => st.pan_px(act[1].as_f64().unwrap(), act.get(2).and_then(Value::as_f64)),
                    "v" => st.set_view(act[1].as_f64().unwrap(), act[2].as_f64().unwrap()),
                    _ => st.reset_view(),
                }
                assert!((st.span - a[1].as_f64().unwrap()).abs() < 1e-9 && (st.back - a[2].as_f64().unwrap()).abs() < 1e-9, "입력 {k} 조작 {act}: {} {} vs {a}", st.span, st.back);
            }
        }
        assert!(n > 3000, "{n}");
        eprintln!("bbm js_parity: 명령 {n}");
    }
    /// 12-07: 버린 옛 코인 답 = on_get(None) -- 테이프·래스터 기다림이 풀려 다시 묻는다
    #[test]
    fn stale_reply_releases() {
        let mut st = St::default();
        st.set_on(true);
        let mut o = vec![];
        st.poll(10_000.0, false, "eth", "", &mut o);
        o.clear();
        for k in [Kind::BbmTape, Kind::BbmHeatF] { st.on_get(k, None); }
        st.poll(13_000.0, false, "eth", "", &mut o);
        assert_eq!(o.len(), 2, "테이프·1초판 다시");
    }
    /// 받기: 테이프 30분 → since(마지막 − 15초) 덧붙임 · 래스터 1초판 2초 / 2초판 10초 · 400 = 안 모음(다시 안 묻는다) · 코인이 바뀌면 비움 · base64 래스터
    #[test]
    fn fetch_flow() {
        let gets = |o: &mut Vec<Req>| o.drain(..).map(|r| match r { Req::Get { url, .. } => url, _ => panic!() }).collect::<Vec<_>>();
        let mut st = St::default();
        st.set_on(true);
        let mut o = vec![];
        st.poll(10_000.0, false, "eth", "", &mut o);
        assert_eq!(gets(&mut o), ["/api/bubble-tape?asset=eth&sec=1800", "/api/flow/heatmap?symbol=ethusdt&cols=300&agg=1"]);
        st.poll(11_000.0, false, "eth", "", &mut o);
        assert!(o.is_empty(), "받는 중");
        st.on_get(Kind::BbmTape, Some(r#"{"rows":[[100,60000,1,2],[200,60001,3,4]],"bucket":0.05,"end":200,"whale_usd":50000}"#));
        st.on_get(Kind::BbmHeatF, Some(r#"{"t0_ms":100000,"dt_s":1,"cols":2,"bin_size":0.5,"bin_lo":6000,"n_bins":2,"qty_i8":"AX+Agw==","mid_b64":"AAC4RQAAyEU="}"#));
        assert_eq!((st.sc, st.full, st.end), (0.5, true, 200.0));
        let f = st.fine.as_ref().unwrap();
        assert_eq!((f.q.clone(), f.mid.clone()), (vec![1, 127, -128, -125], vec![5888.0, 6400.0]));
        st.poll(11_500.0, false, "eth", "", &mut o);
        assert_eq!(gets(&mut o), ["/api/bubble-tape?asset=eth&sec=1800&since=185"], "래스터는 2초 안 됨");
        st.on_get(Kind::BbmTape, Some(r#"{"rows":[[190,60002,1,1],[201,60003,1,1]],"bucket":0.05,"end":201}"#));
        assert_eq!(st.rows.iter().map(|r| r[0]).collect::<Vec<_>>(), [100.0, 190.0, 201.0], "since 뒤는 갈아 끼움");
        st.set_view(600.0, 0.0);
        st.poll(12_500.0, false, "eth", "", &mut o);
        assert_eq!(gets(&mut o), ["/api/bubble-tape?asset=eth&sec=1800&since=186", "/api/flow/heatmap?symbol=ethusdt&cols=900&agg=2"], "넓은 창 = 2초판");
        st.on_get(Kind::BbmTape, Some("400"));
        assert!(st.none);
        st.poll(30_000.0, false, "eth", "", &mut o);
        assert!(!gets(&mut o).iter().any(|u| u.contains("bubble-tape")), "안 모으는 코인은 다시 안 묻는다");
        st.poll(30_000.0, false, "xrp", "", &mut o);
        assert!(!st.none && st.rows.is_empty() && st.fine.is_none());
        assert_eq!(gets(&mut o)[0], "/api/bubble-tape?asset=xrp&sec=1800");
        assert_eq!(hms(1_700_000_000.0, -540, 8), "07:13:20");
    }
}
