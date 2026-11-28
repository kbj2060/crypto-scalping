//! 풋프린트 차트 겹침(데스크톱 2단 · 지표 스위치 기본값) -- app.js renderCandleSvg «③ 일봉 SMA50 · 1h·30m 큰 스윙» 조각 · renderDirMarks(dirCalc · 뉴욕 개장 · CCI 1h · RSI2) · dirPill ·
//! 그리고 그 결과로 채운 «지표 방향» 판(renderDirBoard = dirb::board). 자료 = 원본과 같은 주소·주기: /api/trend?asset= 60초 · /api/swing-lines?asset= 60초(ETH·BTC·SOL·XRP · 실패면 마지막 정상값) ·
//! /api/situation 1초(판 «지금 읽기» · ETH) · 캔들 = chartFull(5분봉 1주일).
//! 안 옮김(ponytail: 기본 켜짐인데 아직 없는 것 -- 옮길 때 같은 Out 에 더한다): 오더블록·FVG(renderObFvg -- 판 줄·알약 자리 피하기도) · 세션 VWAP·추세 veto · «레벨 5분» 표식(renderSrLean) ·
//!   선 이름 꼬리표 칸(fpNotes · 위 범례 · 색 눈금) · 툴팁(fpTipOn) · 기본 끔(EMA·VWMA·SMMA·볼린저·주간 VWAP·RSI 다이버전스 그림 · rdiv 사건 계산은 한다) · 스위치·선 모양 설정(mcLine.st).
use crate::data::{to_fixed, Candle};
use crate::dirb::{Cond, Row};
use crate::feed::{Kind, Req};
use crate::fp::{Anchor, Clip, Col, Geo, Prim};
use serde_json::Value;
use std::cell::RefCell;

pub type Measure<'a> = &'a dyn Fn(&str, f64, u16) -> f64;
const BG: Col = Col::Rgb(0x16, 0x1a, 0x22); // --bg
pub const OB_ASSETS: [&str; 4] = ["eth", "btc", "sol", "xrp"];

// ── dirCalc (DIRCALC-BEGIN ~ END 그대로) ──
/// 사건 하나 -- 없는 칸 = NaN(뉴욕 범위가 72봉 안에 안 뚫리면 d 0 · tk NaN)
#[derive(Clone, Debug)]
pub struct Ev { pub k: &'static str, pub d: i8, pub t: f64, pub tk: f64, pub p: f64, pub s0: f64, pub l: f64, pub hi: f64, pub lo: f64, pub w: f64, pub t_end: f64, pub t_race: f64,
                pub bh: f64, pub bl: f64, pub tq: f64, pub xq: f64, pub tp: f64, pub xp: f64 }
const NO: Ev = Ev { k: "", d: 0, t: f64::NAN, tk: f64::NAN, p: f64::NAN, s0: f64::NAN, l: f64::NAN, hi: f64::NAN, lo: f64::NAN, w: f64::NAN, t_end: f64::NAN, t_race: f64::NAN,
                    bh: f64::NAN, bl: f64::NAN, tq: f64::NAN, xq: f64::NAN, tp: f64::NAN, xp: f64::NAN };
struct B { t: i64, h: f64, l: f64, c: f64, n: i64 }
/// dirBars: 5분봉 → M초 봉 · 마지막 묶음(형성 중) 빼고 · 5분봉이 빠진 묶음 버림
fn bars(c5: &[Candle], m: i64) -> Vec<B> {
    let mut v: Vec<B> = vec![];
    for c in c5 {
        let t = c.time - c.time % m;
        match v.last_mut() { Some(b) if b.t == t => { b.h = b.h.max(c.high); b.l = b.l.min(c.low); b.c = c.close; b.n += 1; } _ => v.push(B { t, h: c.high, l: c.low, c: c.close, n: 1 }) }
    }
    v.pop();
    v.retain(|b| b.n == m / 300);
    v
}
/// dirRsi(Wilder · 첫 차분 0)
fn rsi(c: &[f64], n: usize) -> Vec<f64> {
    let (mut up, mut dn, nf) = (0.0, 0.0, n as f64);
    (0..c.len()).map(|i| {
        let d = if i > 0 { c[i] - c[i - 1] } else { 0.0 };
        let (u, w) = (d.max(0.0), (-d).max(0.0));
        if i == 0 { up = u; dn = w; } else { up += (u - up) / nf; dn += (w - dn) / nf; }
        if i + 1 >= n { if dn == 0.0 { 100.0 } else { 100.0 - 100.0 / (1.0 + up / dn) } } else { f64::NAN }
    }).collect()
}
fn cross(a: &[f64], i: usize, lv: f64) -> i8 { if a[i - 1] <= lv && a[i] > lv { 1 } else if a[i - 1] >= lv && a[i] < lv { -1 } else { 0 } }
/// nyOpens: 평일 뉴욕 09:30 = 서머타임(3월 둘째 일요일 ~ 11월 첫 일요일)이면 13:30 UTC · 아니면 14:30 -- 평일엔 바뀌는 순간(일요일 새벽)이 없어 날짜만 본다
fn ny_opens(t0: i64, t1: i64) -> Vec<i64> {
    let mut out = vec![];
    let mut d = t0.div_euclid(86_400) - 1;
    while d * 86_400 <= t1 {
        let wd = (d + 4).rem_euclid(7); // 0 = 일요일
        let (m, day) = crate::fp::month_day(d);
        let dst = match m { 4..=10 => true, 3 => day - wd >= 8, 11 => day - wd <= 0, _ => false };
        let s = d * 86_400 + if dst { 13 } else { 14 } * 3600 + 1800;
        if (1..=5).contains(&wd) && s >= t0 && s <= t1 { out.push(s); }
        d += 1;
    }
    out
}
/// dirCalc(c5, now) -- 마감 봉만
pub fn dir_calc(c5: &[Candle], now: i64) -> Vec<Ev> {
    let mut ev = vec![];
    let b5 = bars(c5, 300);
    if b5.is_empty() { return ev; } // 원본은 t0 = 0 부터 날마다 돌지만 사건이 없다
    let idx = |t: i64| b5.binary_search_by_key(&t, |b| b.t).ok();
    for s0 in ny_opens(b5[0].t, now) {
        let Some(i0) = idx(s0) else { continue };
        for l in [30usize, 60] {
            let m = l / 5;
            if i0 + m > b5.len() || b5[i0 + m - 1].t != s0 + (m as i64 - 1) * 300 { continue; }
            let (mut hi, mut lo) = (f64::NEG_INFINITY, f64::INFINITY);
            for b in &b5[i0..i0 + m] { hi = hi.max(b.h); lo = lo.min(b.l); }
            let w = hi - lo;
            if !(w > 0.0) { continue; }
            let br = (i0 + m..(i0 + m + 72).min(b5.len())).find(|&j| b5[j].c > hi || b5[j].c < lo);
            let mut e = Ev { k: if l == 30 { "orb30" } else { "orb60" }, s0: s0 as f64, l: l as f64, hi, lo, w, t_end: (s0 + l as i64 * 60 + 72 * 300) as f64, ..NO };
            if let Some(j) = br { (e.d, e.t, e.tk, e.p, e.t_race) = (if b5[j].c > hi { 1 } else { -1 }, b5[j].t as f64, (b5[j].t + 300) as f64, b5[j].c, (b5[j].t + 73 * 300) as f64); }
            ev.push(e);
        }
    }
    let b60 = bars(c5, 3600);
    let tp: Vec<f64> = b60.iter().map(|b| (b.h + b.l + b.c) / 3.0).collect();
    let cci: Vec<f64> = (0..tp.len()).map(|i| {
        if i < 19 { return f64::NAN; }
        let mut m = 0.0; for v in &tp[i - 19..=i] { m += v / 20.0; }
        let mut a = 0.0; for v in &tp[i - 19..=i] { a += (v - m).abs() / 20.0; }
        if a > 0.0 { (tp[i] - m) / (0.015 * a) } else { f64::NAN }
    }).collect();
    for i in 40..b60.len() {
        let d = if cross(&cci, i, 100.0) == 1 { 1 } else if cross(&cci, i, -100.0) == -1 { -1 } else { 0 };
        if d != 0 { ev.push(Ev { k: "cci", d, t: b60[i].t as f64, tk: (b60[i].t + 3600) as f64, p: b60[i].c, bh: b60[i].h, bl: b60[i].l, ..NO }); }
    }
    let b15 = bars(c5, 900);
    let c15: Vec<f64> = b15.iter().map(|b| b.c).collect();
    let (r2, r14) = (rsi(&c15, 2), rsi(&c15, 14));
    for i in 250..b15.len() {
        let mut s = 0.0; for v in &c15[i - 199..=i] { s += v / 200.0; }
        let x = c15[i] - s;
        let tr = if x > 0.0 { 1 } else if x < 0.0 { -1 } else { 0 };
        let d = if tr == 1 && cross(&r2, i, 10.0) == -1 { 1 } else if tr == -1 && cross(&r2, i, 90.0) == 1 { -1 } else { 0 };
        if d != 0 { ev.push(Ev { k: "rsi2", d, t: b15[i].t as f64, tk: (b15[i].t + 900) as f64, p: c15[i], bh: b15[i].h, bl: b15[i].l, ..NO }); }
    }
    for hi_side in [true, false] {
        let x: Vec<f64> = b15.iter().map(|b| if hi_side { b.h } else { b.l }).collect();
        let sg = if hi_side { 1.0 } else { -1.0 };
        let mut q: Option<usize> = None;
        let mut p = 5;
        while p + 5 < b15.len() {
            if (p - 5..=p + 5).all(|j| sg * (x[j] - x[p]) <= 0.0) {
                if let Some(q) = q.filter(|&q| p >= 100 && p - q <= 60 && r14[p].is_finite() && r14[q].is_finite() && sg * (x[p] - x[q]) > 0.0 && sg * (r14[p] - r14[q]) < 0.0) {
                    let kk = p + 5;
                    ev.push(Ev { k: "rdiv", d: -sg as i8, t: b15[kk].t as f64, tk: (b15[kk].t + 900) as f64, p: c15[kk], bh: b15[kk].h, bl: b15[kk].l, tq: b15[q].t as f64, xq: x[q], tp: b15[p].t as f64, xp: x[p], ..NO });
                }
                q = Some(p);
            }
            p += 1;
        }
    }
    ev
}

// ── 그리기 요소(svg 요소 하나씩 · 문서 차례) ──
#[derive(Debug, Clone)]
pub enum E {
    /// polyline · line
    Poly { pts: Vec<[f64; 2]>, c: Col, a: f64, w: f64, dash: Option<[f64; 2]> },
    Rect { x: f64, y: f64, w: f64, h: f64, rx: f64, fill: Col, fa: f64, stroke: Option<(Col, f64)>, dash: Option<[f64; 2]> },
    /// 삼각형(닫힌 세 점) · 테 = 선(굵기)
    Tri { pts: [[f64; 2]; 3], fill: Col, stroke: Option<(Col, f64)> },
    /// dirPill 왼쪽 색 칸(왼쪽만 둥근 5)
    Chip { x: f64, y: f64, w: f64, h: f64, c: Col },
    /// mid = dominant-baseline middle
    Text { x: f64, y: f64, s: String, size: f64, wt: u16, c: Col, anchor: Anchor, mid: bool },
}

/// 판 줄·조건과 svg 요소 -- lines = 겹침 선 묶음(플롯 자르기) · pills = svg 바로 밑(구조 돌파 알약) · body = #dirmk 자른 몸 · marks = #dirmk 알약
#[derive(Default)]
pub struct Out { pub rows: Vec<Row>, pub cond: Vec<Cond>, pub lines: Vec<E>, pub pills: Vec<E>, pub body: Vec<E>, pub marks: Vec<E> }

pub struct In<'a> {
    pub g: &'a Geo,
    /// 보이는 봉(G.bars · 지금 tf) · chartFull(5분봉) · chartTfK 1·6·12
    pub bars: &'a [Candle], pub c5: &'a [Candle], pub tf_k: i64,
    pub asset: &'a str, pub panned: bool, /** latestLivePriceByAsset(0 = 없음) */ pub price: f64, pub dp: usize,
    pub trend: Option<&'a Value>, pub swing: Option<&'a Value>,
    /// 판 자리(fpBoardBox) -- [x, y, 폭, 높이]
    pub board: [f64; 4],
}

/// measDur(초) -- 25분 · 1시간 30분 · 2일 3시간
pub fn meas_dur(s: f64) -> String {
    let m = (s / 60.0 + 0.5).floor() as i64; // Math.round
    let (d, h, mi) = (m / 1440, (m % 1440) / 60, m % 60);
    if d > 0 { if h > 0 { format!("{d}일 {h}시간") } else { format!("{d}일") } } else if h > 0 { if mi > 0 { format!("{h}시간 {mi}분") } else { format!("{h}시간") } } else { format!("{mi}분") }
}
/// measIdx(봉, 시각) -- 화면 밖은 봉 간격으로 연장
fn meas_idx(b: &[Candle], t: f64) -> f64 {
    let n = b.len();
    let step = if n > 1 { let s = b[n - 1].time - b[n - 2].time; if s != 0 { s as f64 } else { 300.0 } } else { 300.0 };
    if t <= b[0].time as f64 { return (t - b[0].time as f64) / step; }
    if t >= b[n - 1].time as f64 { return (n - 1) as f64 + (t - b[n - 1].time as f64) / step; }
    let (mut lo, mut hi) = (0, n - 1);
    while hi - lo > 1 { let mid = (lo + hi) >> 1; if b[mid].time as f64 <= t { lo = mid } else { hi = mid } }
    lo as f64 + (t - b[lo].time as f64) / (b[hi].time - b[lo].time) as f64
}
fn num(s: String) -> f64 { s.parse().unwrap() }
fn dcol(d: i8) -> Col { if d > 0 { Col::Good } else if d < 0 { Col::Bad } else { Col::Muted } }
/// dirTri 점(바닥 왼 · 바닥 오른 · 꼭지)
fn tri(cx: f64, cy: f64, d: i8, r: f64) -> [[f64; 2]; 3] { crate::dirb::tri_pts(cx, cy, d, r) }

/// 판 자리(G) -- dirPill 이 쓰는 것
struct Pg { ml: f64, mt: f64, cw: f64, pb: f64 }
/// dirPill -- placed 가 있으면 겹치면 한 줄씩 비킨다(q[3] 0 = 없음 → 알약 높이)
#[allow(clippy::too_many_arguments)]
fn pill(out: &mut Vec<E>, g: &Pg, placed: Option<&mut Vec<[f64; 4]>>, x: f64, y: f64, d: i8, name: &str, sub: &str, anchor: Anchor, small: bool, m: Measure) {
    let (fs, h, hw, c) = if small { (10.0, 17.0, 16.0, dcol(d)) } else { (11.5, 20.0, 20.0, dcol(d)) };
    let nw = m(name, fs, 700);
    let sw = if sub.is_empty() { 0.0 } else { m(sub, fs - 1.0, 600) + 6.0 };
    let w = (if d != 0 { hw } else { 4.0 }) + nw + sw + 12.0;
    let xr = g.ml + g.cw;
    let l = (g.ml + 2.0).max((xr - 2.0 - w).min(match anchor { Anchor::Start => x, Anchor::End => x - w, Anchor::Middle => x - w / 2.0 }));
    let cl = |t: f64| (g.mt + 1.0).max((g.pb - 1.0 - h).min(t));
    let t0 = cl(y - h / 2.0);
    let mut t = t0;
    if let Some(pl) = placed {
        let hit = |t: f64| pl.iter().any(|q| l < q[0] + q[2] && q[0] < l + w && t < q[1] + (if q[3] != 0.0 { q[3] } else { h }) + 2.0 && q[1] < t + h + 2.0);
        for o in [h + 2.0, -(h + 2.0), 2.0 * (h + 2.0), -2.0 * (h + 2.0), 3.0 * (h + 2.0), -3.0 * (h + 2.0)] { if !hit(t) { break; } t = cl(t0 + o); }
        pl.push([l, t, w, h]);
    }
    out.push(E::Rect { x: l, y: t, w, h, rx: 5.0, fill: Col::ChartBg, fa: 0.94, stroke: Some((c, 0.6)), dash: None });
    if d != 0 {
        out.push(E::Chip { x: l, y: t, w: hw, h, c });
        out.push(E::Tri { pts: tri(l + hw / 2.0, t + h / 2.0, d, if small { 4.0 } else { 5.0 }), fill: Col::OnFill, stroke: None });
    }
    let tx = l + (if d != 0 { hw } else { 4.0 }) + 6.0;
    out.push(E::Text { x: tx, y: t + h / 2.0 + 0.5, s: name.into(), size: fs, wt: 700, c: Col::Text, anchor: Anchor::Start, mid: true });
    if !sub.is_empty() { out.push(E::Text { x: tx + nw + 6.0, y: t + h / 2.0 + 0.5, s: sub.into(), size: fs - 1.0, wt: 600, c: Col::Muted, anchor: Anchor::Start, mid: true }); }
}

/// renderCandleSvg «③ 일봉 SMA50 · 1h·30m 큰 스윙» + renderDirMarks -- 판 줄 차례도 원본대로(SMA50 → 1h 조건·돌파 → 30m → 뉴욕 → CCI → RSI2)
pub fn build(i: &In, m: Measure) -> Out {
    let mut o = Out::default();
    let (g, bars) = (i.g, i.bars);
    if bars.is_empty() { return o; }
    let (ml, mt, cw, pb) = (g.ml, g.mt, g.cw, g.plot_bottom);
    let x_at = |k: usize| g.x_at(k);
    let cx = |k: usize| num(to_fixed(x_at(k) + g.bw / 2.0, 1));
    let f1 = |v: f64| num(to_fixed(v, 1));
    let last = &bars[bars.len() - 1];
    // ── 일봉 SMA50 (/api/trend sma50 = [{t ms, v, c}] · 날 바뀐 곳은 수직) ──
    let s50 = i.trend.filter(|t| t["ok"] == true).and_then(|t| t["sma50"].as_array());
    if let Some(s50) = s50.filter(|s| !s.is_empty() && last.close > 0.0) {
        let ent = |ms: f64| { let mut x = None; for e in s50 { if e["t"].as_f64().is_some_and(|t| t <= ms) { x = Some(e) } else { break } } x };
        let vals: Vec<Option<f64>> = bars.iter().map(|c| ent(c.time as f64 * 1000.0).and_then(|e| e["v"].as_f64())).collect();
        let v50 = vals[vals.len() - 1].unwrap_or(f64::NAN);
        let dc = ent(last.time as f64 * 1000.0).and_then(|e| e["c"].as_f64()).filter(|c| *c > 0.0);
        if v50 > 0.0 {
            let up = dc.unwrap_or(last.close) > v50;
            let mut pts = vec![];
            for (k, v) in vals.iter().enumerate() {
                let Some(v) = v.filter(|v| *v > 0.0) else { continue };
                if let Some(pv) = (k > 0).then(|| vals[k - 1]).flatten().filter(|p| *p > 0.0 && *p != v) { pts.push([f1(x_at(k)), f1(g.y_at(pv))]); pts.push([f1(x_at(k)), f1(g.y_at(v))]); }
                pts.push([cx(k), f1(g.y_at(v))]);
            }
            if pts.len() > 1 { o.lines.push(E::Poly { pts, c: dcol(if up { 1 } else { -1 }), a: 0.8, w: 1.6, dash: Some([10.0, 4.0]) }); }
            o.rows.push(Row { d: if up { 1 } else { -1 }, name: "일봉 추세".into(), sub: format!("SMA50 {} · 오늘 내내", if up { "위" } else { "아래" }) });
        }
    }
    // ── 1h·30m 큰 스윙(/api/swing-lines) -- 판 있으면 이름은 판 «넘으면/깨면» 줄이 대신(차트 안 이름 = 꼬리표 칸 몫 · 안 옮김) ──
    if let Some(sw) = i.swing.filter(|s| s["ok"] == true) {
        let px = if i.price > 0.0 { i.price } else { last.close };
        let idx_at = |ms: f64| bars.iter().position(|c| c.time as f64 * 1000.0 >= ms);
        let pg = Pg { ml, mt, cw, pb };
        for (tf, w, dash) in [("1h", 1.5, [12.0, 4.0]), ("30m", 1.2, [4.0, 3.0])] {
            let st = &sw[tf];
            for (side, d) in [("hi", 1i8), ("lo", -1)] {
                let lv = &st[side];
                let Some(price) = lv["price"].as_f64().filter(|p| *p > 0.0) else { continue };
                let Some(i0) = lv["known_t"].as_f64().and_then(idx_at) else { continue };
                let wait = !i.panned && px > 0.0 && if d > 0 { px > price } else { px < price };
                let y = f1(g.y_at(price));
                o.lines.push(E::Poly { pts: vec![[f1(ml.max(x_at(i0))), y], [ml + cw, y]], c: Col::Ink, a: if wait { 0.9 } else { 0.55 }, w, dash: Some(dash) });
                o.cond.push(Cond { d, tf: tf.into(), v: to_fixed(price, i.dp), wait });
            }
            let lb = &st["last_break"];
            let (Some(t), Some(dir), Some(level)) = (lb["t"].as_f64(), lb["dir"].as_f64(), lb["level"].as_f64()) else { continue };
            let Some(ib) = idx_at(t).filter(|&k| k > 0) else { continue };
            let dir = dir as i8;
            let yb = g.y_at(level);
            o.rows.push(Row { d: dir, name: format!("{tf} 구조 돌파"), sub: format!("{} 전", meas_dur(((last.time as f64 * 1000.0 - t) / 1000.0).max(0.0))) });
            if yb > mt + 8.0 && yb < pb - 2.0 { pill(&mut o.pills, &pg, None, x_at(ib), yb + if dir > 0 { -14.0 } else { 14.0 }, dir, &format!("{tf} 돌파"), "", Anchor::Middle, false, m); }
        }
    }
    marks(i, &mut o, m);
    o
}

/// renderDirMarks -- 사건은 chartFull 로 · 보이는 창(과거로 옮기면 그 끝까지 알려진 것만)
fn marks(i: &In, o: &mut Out, m: Measure) {
    let (g, bars) = (i.g, i.bars);
    let on = |k: &str| match k { "cci" => OB_ASSETS.contains(&i.asset) || i.asset == "soxl", "rdiv" => false, _ => OB_ASSETS.contains(&i.asset) }; // dirOn(mcLine 기본: rdiv 끔)
    if !(on("orb") || on("cci") || on("rsi2")) || i.c5.len() < 300 || !(g.y_max > g.y_min) { return; }
    let ev = dir_calc(i.c5, i.c5[i.c5.len() - 1].time); // ponytail: 매번 센다(원본 dirMemo) -- 2천 봉이라 1ms 밑 · 느리면 (길이, 첫·끝 시각) 열쇠로 기억
    let step = match i.tf_k { 6 => 1800, 12 => 3600, _ => 300 } as f64;
    let (tv0, tv1) = (bars[0].time as f64, bars[bars.len() - 1].time as f64 + step);
    let (ml, mt, cw, pb) = (g.ml, g.mt, g.cw, g.plot_bottom);
    let (slot, xr, ch) = (g.slot, ml + cw, pb - mt);
    let x_t = |t: f64| ml + (meas_idx(bars, t) + g.x0b) * slot;
    let y_p = |v: f64| mt + (g.y_max - v) * ch / (g.y_max - g.y_min);
    let x_c = |t_end: f64| ml + (meas_idx(bars, t_end - 1.0).floor() + g.x0b + 0.5) * slot;
    let in_plot = |x: f64, y: f64| x > ml && x < xr && y > mt && y < pb;
    let mut placed: Vec<[f64; 4]> = vec![i.board];
    let pg = Pg { ml, mt, cw, pb };
    let narrow = cw < 520.0;
    let ago = |t: f64| format!("{} 전", meas_dur((tv1 - t).max(0.0)));
    let tri_d = |x: f64, y: f64, d: i8| if d > 0 { [[x - 5.0, y + 7.0], [x + 5.0, y + 7.0], [x, y]] } else { [[x - 5.0, y - 7.0], [x + 5.0, y - 7.0], [x, y]] };
    let born = |e: &Ev| !e.tk.is_nan() && e.tk <= tv1 && e.tk > tv0;
    // 뉴욕 개장 범위(범위가 끝난 것만) -- 꼬리표·판 줄은 가장 최근 개장 하나
    let orbs: Vec<&Ev> = ev.iter().filter(|e| e.k.starts_with("orb") && e.s0 < tv1 && e.t_end.max(if e.t_race.is_nan() { 0.0 } else { e.t_race }) > tv0 && e.s0 + e.l * 60.0 <= tv1).collect();
    let orb_last = orbs.iter().map(|e| e.s0).fold(f64::NEG_INFINITY, f64::max);
    if on("orb") { for e in orbs {
        let big = e.l == 60.0;
        let (x0, xm, x1) = (ml.max(x_t(e.s0)), x_t(e.s0 + e.l * 60.0), xr.min(x_t(e.t_end.min(tv1))));
        o.body.push(E::Rect { x: x0, y: y_p(e.hi), w: (x1 - x0).max(0.0), h: (y_p(e.lo) - y_p(e.hi)).max(1.0), rx: 0.0, fill: Col::Neutral, fa: if big { 0.05 } else { 0.04 }, stroke: Some((Col::Muted, 0.7)), dash: Some(if big { [6.0, 3.0] } else { [2.0, 3.0] }) });
        if xm > ml && xm < xr { o.body.push(E::Poly { pts: vec![[xm, y_p(e.hi)], [xm, y_p(e.lo)]], c: Col::Muted, a: 0.6, w: 1.0, dash: None }); }
        let lab = e.s0 == orb_last;
        if e.tk.is_nan() || e.tk > tv1 { // 아직 안 뚫림 -- 이름만(OB 꼬리표 pill 모양)
            if lab && y_p(e.hi) > mt && y_p(e.hi) < pb {
                let tag = if narrow { format!("뉴욕 {}분", e.l) } else { format!("뉴욕 개장 {}분 범위", e.l) };
                let (w, h) = (m(&tag, 11.0, 650) + 10.0, 17.0);
                let l = (ml + 2.0).max((xr - 2.0 - w).min(x0 + 6.0 - 5.0));
                let cl = |t: f64| (mt + 1.0).max((pb - 1.0 - h).min(t));
                let t0 = cl(y_p(e.hi) - if big { 11.0 } else { -11.0 } - h / 2.0);
                let hit = |t: f64| placed.iter().any(|q| l < q[0] + q[2] && q[0] < l + w && t < q[1] + h + 2.0 && q[1] < t + h + 2.0);
                let mut t = t0;
                for of in [19.0, -19.0, 38.0, -38.0, 57.0, -57.0] { if !hit(t) { break; } t = cl(t0 + of); }
                placed.push([l, t, w, 0.0]);
                o.marks.push(E::Rect { x: l, y: t, w, h, rx: 4.0, fill: BG, fa: 0.94, stroke: Some((Col::Muted, 0.85)), dash: None });
                o.marks.push(E::Text { x: l + w / 2.0, y: t + h / 2.0 + 0.5, s: tag, size: 11.0, wt: 650, c: Col::Muted, anchor: Anchor::Middle, mid: true });
            }
            continue;
        }
        let (x, c, tgt, opp, xe) = (x_c(e.tk), dcol(e.d), e.p + e.d as f64 * e.w, e.p - e.d as f64 * e.w, xr.min(x_t(e.t_race.min(tv1))));
        for (v, op) in [(tgt, 0.75), (opp, 0.35)] { o.body.push(E::Poly { pts: vec![[x, y_p(v)], [xe, y_p(v)]], c, a: op, w: 1.0, dash: Some([3.0, 3.0]) }); }
        o.body.push(E::Tri { pts: tri_d(x, if e.d > 0 { y_p(e.lo) + 4.0 } else { y_p(e.hi) - 4.0 }, e.d), fill: c, stroke: Some((BG, 1.0)) });
        if lab { o.rows.push(Row { d: e.d, name: format!("뉴욕 {}분 돌파", e.l), sub: ago(e.tk) }); }
        if lab && y_p(tgt) > mt && y_p(tgt) < pb {
            let nm = if narrow { format!("뉴욕 {}분", e.l) } else { format!("뉴욕 {}분 돌파", e.l) };
            pill(&mut o.marks, &pg, Some(&mut placed), ml.max(x) + 10.0, y_p(tgt), e.d, &nm, "목표선", Anchor::Start, narrow, m);
        }
    } }
    for (k, short) in [("cci", "CCI 1h"), ("rsi2", "RSI2 눌림")] {
        if !on(k) { continue; }
        let vis: Vec<&Ev> = ev.iter().filter(|e| e.k == k && born(e)).collect();
        for (n, e) in vis.iter().enumerate() {
            let (x, y, c) = (x_c(e.tk), if e.d > 0 { y_p(e.bl) + 5.0 } else { y_p(e.bh) - 5.0 }, dcol(e.d));
            o.body.push(E::Tri { pts: tri_d(x, y, e.d), fill: c, stroke: Some((BG, 1.0)) });
            if n != vis.len() - 1 { continue; } // 꼬리표·판 줄은 그 종류 가장 최근 것 하나
            o.rows.push(Row { d: e.d, name: short.into(), sub: ago(e.tk) });
            if in_plot(x, y) { pill(&mut o.marks, &pg, Some(&mut placed), x, if e.d > 0 { y + 20.0 } else { y - 20.0 }, e.d, short, "", Anchor::Middle, narrow, m); }
        }
    }
}

/// 요소 → 그리기 목록. clip = 자르기(겹침 선·#dirmk 몸 = 플롯 · 알약 = 없음)
pub fn prims(v: &[E], clip: Clip) -> Vec<Prim> {
    let mut out = vec![];
    let line = |pts: Vec<[f64; 2]>, c, a, lw, dash: Option<[f64; 2]>| match dash {
        Some([on, off]) => Prim::Dashed { pts, c, a, lw, on, off, clip },
        None => Prim::Line { pts, c, a, lw, dash: None, clip },
    };
    for e in v {
        match e {
            E::Poly { pts, c, a, w, dash } => out.push(line(pts.clone(), *c, *a, *w, *dash)),
            &E::Rect { x, y, w, h, rx, fill, fa, stroke, dash } => {
                out.push(Prim::Rect { x, y, w, h, c: fill, a: fa, rx, clip });
                if let Some((c, a)) = stroke { out.push(line(crate::mt::rr_pts(x, y, w, h, rx), c, a, 1.0, dash)); }
            }
            &E::Tri { pts: p, fill, stroke } => {
                out.push(Prim::Area { pts: vec![p[0], p[2], p[1]], base: p[0][1], c: fill, a: 1.0 });
                if let Some((c, lw)) = stroke { out.push(line(vec![p[0], p[1], p[2], p[0]], c, 1.0, lw, None)); }
            }
            &E::Chip { x, y, w, h, c } => { out.push(Prim::Rect { x, y, w, h, c, a: 1.0, rx: 5.0, clip }); out.push(Prim::Rect { x: x + w / 2.0, y, w: w / 2.0, h, c, a: 1.0, rx: 0.0, clip }); }
            E::Text { x, y, s, size, wt, c, anchor, mid } => out.push(Prim::Text { x: *x, y: if *mid { y + size * 0.35 } else { *y }, s: s.clone(), size: *size, wt: *wt, c: *c, a: 1.0, anchor: *anchor, halo: false, clip }),
        }
    }
    out
}

// ── 받기(트렌드 60초 · 스윙 60초 · 상황 1초) ──
// ponytail: 상태를 스레드 지역에 둔다(dirb.rs 와 같은 까닭 -- 공용 Feed 줄을 안 고치려고) · 코인은 페이지마다 하나라 코인 확인을 안 한다
#[derive(Default)]
struct Store { trend: Option<Value>, swing: Option<Value>, sit: Option<Value>, at: [f64; 3] }
thread_local! { static ST: RefCell<Store> = RefCell::new(Store { at: [f64::NEG_INFINITY; 3], ..Default::default() }); }
/// refreshTrend · refreshSwing(OB_ASSETS 만) · refreshSituation(ETH 만 -- 판 «지금 읽기»가 ETH 만) -- 숨으면 안 묻는다
pub fn tick(now: f64, hidden: bool, asset: &str, api: &str, out: &mut Vec<Req>) {
    if hidden { return; }
    ST.with(|s| {
        let mut s = s.borrow_mut();
        for (k, (kind, gap, on, path)) in [(Kind::OvlTrend, 60e3, true, format!("/api/trend?asset={asset}")), (Kind::OvlSwing, 60e3, OB_ASSETS.contains(&asset), format!("/api/swing-lines?asset={asset}")),
                                          (Kind::OvlSit, 1e3, asset == "eth", "/api/situation".into())].into_iter().enumerate() {
            if on && now - s.at[k] >= gap { s.at[k] = now; out.push(Req::Get { kind, url: format!("{api}{path}") }); }
        }
    });
}
/// 추세 실패 = {ok: false} · 스윙 실패 = 마지막 정상값 그대로 · 상황 실패 = 없음
pub fn on_get(kind: &str, body: Option<&str>) {
    let v: Option<Value> = body.and_then(|b| serde_json::from_str(b).ok());
    ST.with(|s| {
        let mut s = s.borrow_mut();
        match kind {
            "OvlTrend" => s.trend = Some(v.unwrap_or_else(|| serde_json::json!({"ok": false}))),
            "OvlSwing" => if v.as_ref().is_some_and(|v| v["ok"] == true) || !s.swing.as_ref().is_some_and(|w| w["ok"] == true) { s.swing = v; },
            _ => s.sit = v,
        }
    });
}

/// 장면에 얹기(층 = 알약 뒤: 겹침 선 → 돌파 알약 → #dirmk → 판) -- c5 = chartFull · now = Date.now()
#[allow(clippy::too_many_arguments)]
pub fn add(mut sc: crate::fp::Scene, c5: &[Candle], tf_k: i64, panned: bool, price: f64, asset: &str, now: f64, m: Measure) -> crate::fp::Scene {
    let (o, read) = ST.with(|s| {
        let s = s.borrow();
        let read = crate::dirb::read_now(s.sit.as_ref(), asset, now);
        let g = &sc.g;
        let board = [g.ml + 6.0, g.mt + 6.0, crate::dirb::W, 210.0 + crate::dirb::read_h(read.as_ref())]; // fpBoardBox(접힘 = 48 · 늘 펼침)
        let i = In { g, bars: &sc.candles, c5, tf_k, asset, panned, price, dp: sc.dp, trend: s.trend.as_ref(), swing: s.swing.as_ref(), board };
        (build(&i, m), read)
    });
    sc.add("ovl_lines", prims(&o.lines, Clip::Plot));
    sc.add("ovl_pills", prims(&o.pills, Clip::No));
    sc.add("dirmk", prims(&o.body, Clip::Plot).into_iter().chain(prims(&o.marks, Clip::No)).collect());
    let b = crate::dirb::board(&o.rows, &o.cond, read.as_ref(), false, sc.g.ml + 6.0, sc.g.mt + 6.0, m).map_or(vec![], |(v, _)| crate::dirb::prims(&v));
    sc.add("board", b);
    sc
}

#[cfg(test)]
mod t {
    use super::*;
    fn fx(f: &str) -> Value { serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }
    /// 정답지와 같은 지어낸 글 폭
    fn fw(s: &str, z: f64, wt: u16) -> f64 { s.encode_utf16().count() as f64 * z * 0.55 + wt as f64 / 1000.0 }
    fn candles(v: &Value) -> Vec<Candle> { serde_json::from_value(v.clone()).unwrap() }
    fn geo(g: &Value) -> Geo {
        let f = |k: &str| g[k].as_f64().unwrap();
        let (ml, cw, n, mt, ch, lo, hi, x0b) = (f("ml"), f("cw"), f("n"), f("mt"), f("ch"), f("ymin"), f("ymax"), f("x0b"));
        let slot = cw / n;
        Geo { w: 0.0, h: 0.0, ml, mr: 0.0, mt, mb: 0.0, cw, ch, plot_bottom: mt + ch, quad_y: 0.0, lane_top: 0.0, y_min: lo, y_max: hi, y_span: (hi - lo).max(1e-5), slot, x0b, bw: slot * 0.86,
              row_size: 1.0, off: 0.0, row_px: 1.0, current: 0.0, draw_cells: false, trade_x0: 0.0, trade_w: 0.0, dt_w: 0.0, c_tpo: 0.0, c_del: 0.0, t_anc: 0.0, x_rr: 0.0 }
    }
    fn nm(c: Col) -> &'static str {
        match c { Col::Good => "good", Col::Bad => "bad", Col::Muted => "muted", Col::Neutral => "neutral", Col::Text => "text", Col::OnFill => "on-fill", Col::ChartBg => "chart-bg", Col::Ink => "ink", BG => "bg", _ => "?" }
    }
    /// 요소 → [종류, 수, 글](정답지 ovl_js.mjs flat 과 같은 모양)
    fn norm(e: &E) -> (String, Vec<f64>, String) {
        let ds = |d: &Option<[f64; 2]>| d.map_or(vec![], |d| d.to_vec());
        match e {
            E::Poly { pts, c, a, w, dash } => ("poly".into(), [pts.concat(), vec![*a, *w], ds(dash)].concat(), nm(*c).into()),
            E::Rect { x, y, w, h, rx, fill, fa, stroke, dash } => ("rect".into(), [vec![*x, *y, *w, *h, *rx, *fa, stroke.map_or(0.0, |s| s.1)], ds(dash)].concat(), format!("{}|{}", nm(*fill), stroke.map_or("", |s| nm(s.0)))),
            E::Tri { pts, fill, stroke } => ("path".into(), [pts.concat(), vec![stroke.map_or(1.0, |s| s.1)]].concat(), format!("{}|{}", nm(*fill), stroke.map_or("", |s| nm(s.0)))),
            E::Chip { x, y, w, h, c } => ("chip".into(), vec![*x, *y, *w, *h], format!("{}|none", nm(*c))),
            E::Text { x, y, s, size, wt, c, anchor, mid } => ("text".into(), vec![*x, *y, *size, *wt as f64],
                format!("{s}|{}|{}|{}", match anchor { Anchor::Start => "start", Anchor::Middle => "middle", Anchor::End => "end" }, if *mid { "middle" } else { "" }, nm(*c))),
        }
    }
    fn same(k: usize, what: &str, a: &[E], e: &Value) {
        let e = e.as_array().unwrap();
        assert_eq!(a.len(), e.len(), "입력 {k} {what} 요소 수\nrtui {:#?}\n원본 {e:?}", a.iter().map(norm).collect::<Vec<_>>());
        for (j, (x, y)) in a.iter().map(norm).zip(e).enumerate() {
            let yn: Vec<f64> = y[1].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            let ok = x.0 == y[0].as_str().unwrap() && x.2 == y[2].as_str().unwrap() && x.1.len() == yn.len() && x.1.iter().zip(&yn).all(|(p, q)| (p - q).abs() < 1e-6);
            assert!(ok, "입력 {k} {what} {j}\nrtui {x:?}\n원본 {y:?}");
        }
    }

    /// 정답지 = 원본 dirCalc · SMA50·스윙 조각 · renderDirMarks · dirPill 을 가짜 전역에서 돌린 것(compare/ovl_js.mjs) -- 사건 1e-9 · 판 줄·조건 같음 · svg 요소 차례·수·글·색 · 자리 1e-6
    #[test]
    fn js_parity() {
        let (inp, js) = (fx("ovl_in.json"), std::env::var("OVL_JS").map(|p| serde_json::from_str::<Value>(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap_or_else(|_| fx("ovl_js.json")));
        let mut n_ev = 0;
        for (k, (s, d)) in inp.as_array().unwrap().iter().zip(js.as_array().unwrap()).enumerate() {
            let (c5, bars, g) = (candles(&s["c5"]), candles(&s["bars"]), geo(&s["G"]));
            // 사건
            let ev = dir_calc(&c5, c5[c5.len() - 1].time);
            let je = d["ev"].as_array().unwrap();
            assert_eq!(ev.len(), je.len(), "입력 {k} 사건 수");
            for (a, b) in ev.iter().zip(je) {
                let f = |q: &str| b[q].as_f64().unwrap_or(f64::NAN);
                assert_eq!(a.k, b["k"].as_str().unwrap());
                assert_eq!(a.d as f64, b["d"].as_f64().unwrap_or(0.0), "{a:?}");
                for (x, q) in [(a.t, "t"), (a.tk, "tk"), (a.p, "p"), (a.s0, "s0"), (a.l, "L"), (a.hi, "hi"), (a.lo, "lo"), (a.w, "W"), (a.t_end, "tEnd"), (a.t_race, "tRace"), (a.bh, "bh"), (a.bl, "bl"), (a.tq, "tq"), (a.xq, "xq"), (a.tp, "tp"), (a.xp, "xp")] {
                    assert!((x.is_nan() && f(q).is_nan()) || (x - f(q)).abs() < 1e-9, "입력 {k} 사건 {} {q}: {x} vs {}", a.k, f(q));
                }
            }
            n_ev += ev.len();
            // 판 줄·그림
            let sit = Some(&s["sit"]).filter(|v| !v.is_null());
            let read = crate::dirb::read_now(sit, s["asset"].as_str().unwrap(), s["now"].as_f64().unwrap());
            let board = [g.ml + 6.0, g.mt + 6.0, crate::dirb::W, 210.0 + crate::dirb::read_h(read.as_ref())];
            let nn = |q: &str| Some(&s[q]).filter(|v| !v.is_null());
            let i = In { g: &g, bars: &bars, c5: &c5, tf_k: s["tfK"].as_i64().unwrap(), asset: s["asset"].as_str().unwrap(), panned: s["panned"].as_bool().unwrap(), price: s["price"].as_f64().unwrap(),
                         dp: 1, trend: nn("trend"), swing: nn("swing"), board };
            let o = build(&i, &fw);
            let rows: Vec<Row> = serde_json::from_value(d["rows"].clone()).unwrap();
            let cond: Vec<Cond> = serde_json::from_value(d["cond"].clone()).unwrap();
            assert_eq!(format!("{:?}", o.rows), format!("{rows:?}"), "입력 {k} 판 줄");
            assert_eq!(format!("{:?}", o.cond), format!("{cond:?}"), "입력 {k} 판 조건");
            same(k, "선", &o.lines, &d["lines"]);
            same(k, "돌파 알약", &o.pills, &d["pills"]);
            same(k, "표식", &[o.body.clone(), o.marks.clone()].concat(), &d["dirmk"]);
            assert!(!prims(&o.body, Clip::Plot).is_empty() || o.body.is_empty());
        }
        assert!(n_ev > 200, "{n_ev}");
    }

    #[test]
    fn helpers() {
        assert_eq!((meas_dur(0.0), meas_dur(89.9), meas_dur(3600.0), meas_dur(5430.0), meas_dur(90_000.0), meas_dur(86_400.0)), ("0분".into(), "1분".into(), "1시간".into(), "1시간 31분".into(), "1일 1시간".into(), "1일".into()));
        // 뉴욕 개장: 2026-10-30(금) 13:30 UTC(서머타임) · 11-02(월) 14:30 UTC · 주말 없음 · 3월 둘째 일요일(2026-03-08) 앞 금요일 14:30 · 뒤 월요일 13:30
        assert_eq!(ny_opens(1_793_318_400, 1_793_750_400), vec![1_793_367_000, 1_793_629_800, 1_793_716_200]);
        assert_eq!(ny_opens(1_772_755_200, 1_773_100_800), vec![1_772_807_400, 1_773_063_000]);
        assert_eq!(rsi(&[1.0, 2.0, 1.0], 2)[1..], [100.0, 100.0 - 100.0 / 1.5]); // 둘째: 위 .25 · 아래 .5
    }

    /// 묻기: 트렌드·스윙 60초 · 상황 1초 · 스윙은 4코인만 · 상황은 ETH 만 · 스윙 실패 = 마지막 정상값
    #[test]
    fn poll() {
        let mut out = vec![];
        tick(1e6, false, "soxl", "", &mut out);
        assert_eq!(out, vec![Req::Get { kind: Kind::OvlTrend, url: "/api/trend?asset=soxl".into() }]);
        out.clear();
        tick(1e6 + 60e3, true, "eth", "", &mut out);
        tick(1e6 + 60e3, false, "eth", "", &mut out);
        tick(1e6 + 60.5e3, false, "eth", "", &mut out);
        assert_eq!(out.iter().map(|r| match r { Req::Get { url, .. } => url.as_str(), _ => "" }).collect::<Vec<_>>(), vec!["/api/trend?asset=eth", "/api/swing-lines?asset=eth", "/api/situation"]);
        on_get("OvlSwing", Some(r#"{"ok":true,"1h":{}}"#));
        on_get("OvlSwing", None);
        on_get("OvlSwing", Some(r#"{"ok":false}"#));
        on_get("OvlTrend", None);
        ST.with(|s| { let s = s.borrow(); assert!(s.swing.as_ref().unwrap()["1h"].is_object()); assert_eq!(s.trend.as_ref().unwrap()["ok"], false); });
    }
}
