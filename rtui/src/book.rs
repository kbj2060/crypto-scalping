//! 풋프린트 오른쪽 기둥 맨 왼쪽 칸(옛 청산 기둥 자리 · trade_x0 + 4 부터 체결·델타 칸 6px 앞까지) = 호가 -- 시안 셋(2026-11-29 · ?book=a|b|c · 기본 a).
//! 원천 = rtserve 가 이미 내는 /api/flow/heatmap(새 REST·새 수집 없음):
//!   a·b = mode=rows 1초(app.js refreshFlowHeatmap 과 같은 주소·주기 -- book = 마지막 1초 호가 +매수/−매도 · rows.pers = 창 내내 버틴 양)
//!   c   = 래스터 300열 × 1초(bbm.rs 체결 버블 1초판과 같은 주소·2초 주기 -- 지난 5분 호가 그림)
//! 행 = 풋프린트 행 격자(app.js bookInfo 11177 의 묶기: 칸 가운데로 행을 고른다).
//! a 행별 잔량 막대 = 원본 호가 띠(11256-11367: √ 길이 · 겉 .3 · 심 = 버틴 양 .9 · 벽 = 상위 10% 글자)를 이 칸으로. 빗금(재깔림)·◌(접근행동)은 안 옮김.
//! b 누적 깊이 계단 + 벽 = 현재가에서 화면 끝까지 쌓인 호가(위 = 매도 · 아래 = 매수) · 큰 벽 테두리 · ±0.5% 매수 몫 · 화면 끝까지 합.
//! c 지난 5분 호가 띠 = 가로 시간(오른쪽 끝 = 지금) × 세로 가격 · 농도 4단(풋프린트 칸과 같은 단) · 그 위 중간가 선.
//! ponytail: 시안이라 호버 툴팁 없음 -- 고른 안만 툴팁·정답지를 붙인다.
use crate::bbm::{Ras, ras};
use crate::data::to_fixed;
use crate::feed::{Kind, Req};
use crate::fp::{Anchor, Clip, Col, Geo, Prim};
use serde_json::Value;
use std::cell::RefCell;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode { A, B, C }
struct St { mode: Mode, at: f64, busy: bool, rows: Option<Value>, ras: Option<Ras> }
thread_local! { static ST: RefCell<St> = const { RefCell::new(St { mode: Mode::A, at: f64::NEG_INFINITY, busy: false, rows: None, ras: None }) }; }

pub fn set_mode(s: &str) { ST.with(|t| t.borrow_mut().mode = match s { "b" => Mode::B, "c" => Mode::C, _ => Mode::A }); }
pub fn mode() -> Mode { ST.with(|t| t.borrow().mode) }

/// 묻기: a·b = 1초 rows · c = 2초 래스터 · 숨으면 안 묻는다 · 답이 오기 전엔 다시 안 묻는다
pub fn tick(now: f64, hidden: bool, asset: &str, api: &str, out: &mut Vec<Req>) {
    ST.with(|t| {
        let mut s = t.borrow_mut();
        let gap = if s.mode == Mode::C { 2000.0 } else { 1000.0 };
        if hidden || s.busy || now - s.at < gap { return; }
        (s.busy, s.at) = (true, now);
        let q = if s.mode == Mode::C { "&cols=300&agg=1" } else { "&cols=300&agg=1&mode=rows" };
        out.push(Req::Get { kind: Kind::Book, url: format!("{api}/api/flow/heatmap?symbol={asset}usdt{q}") });
    });
}
/// 답: 실패 = 옛 값 그대로
pub fn on_get(body: Option<&str>) {
    ST.with(|t| {
        let mut s = t.borrow_mut();
        s.busy = false;
        let Some(j) = body.and_then(|b| serde_json::from_str::<Value>(b).ok()) else { return };
        if j.get("qty_i8").is_some() { s.ras = ras(&j); } else if j["book"].is_object() { s.rows = Some(j); }
    });
}
pub fn draw_now(g: &Geo, cur: f64, m: &dyn Fn(&str, f64, u16) -> f64) -> Vec<Prim> {
    ST.with(|t| { let s = t.borrow(); match s.mode { Mode::C => s.ras.as_ref().map_or(vec![], |r| draw_c(g, r, cur, m)), md => s.rows.as_ref().map_or(vec![], |j| draw_ab(g, j, cur, md == Mode::B, m)) } })
}

/// 칸 자리: 왼쪽 끝(바닥선) · 오른쪽 끝(체결·델타 칸 6px 앞 = 옛 청산 기둥 바닥선 anchor)
pub fn span(g: &Geo) -> (f64, f64) { (g.trade_x0 + 4.0, crate::profile::cols(g).0 - 6.0) }

fn f4(s: &str) -> Vec<f64> { crate::bbm::b64(s).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect() }
fn fq(q: f64) -> String { if q >= 1000.0 { format!("{}k", to_fixed(q / 1000.0, 1)) } else if q >= 10.0 { to_fixed(q, 0) } else { to_fixed(q, 1) } } // 11260 fmtQ

/// 한 행(풋프린트 격자): 가운데 가격 · 매수 합 · 매도 합 · 버틴 양(매수, 매도)
struct Row { k: i64, b: f64, a: f64, pb: f64, pa: f64 }
/// 11177-11199: 1초 호가 → 풋프린트 행(칸 가운데로 행 고르기 · 버틴 양 = min(지금, 창 내내))
fn rows_of(g: &Geo, j: &Value) -> (Vec<Row>, f64) {
    let bk = &j["book"];
    let (bin, blo) = (bk["bin_size"].as_f64().unwrap_or(0.0), bk["bin_lo"].as_f64().unwrap_or(0.0));
    let q = bk["q_f4"].as_str().map(f4).unwrap_or_default();
    let acc = &j["rows"];
    let pers = acc["pers_f4"].as_str().map(f4).unwrap_or_default();
    let (abs, alo) = (acc["bin_size"].as_f64().unwrap_or(0.0), acc["bin_lo"].as_f64().unwrap_or(0.0));
    let pers_at = |p: f64| { if !(abs > 0.0) { return 0.0; } let i = (p / abs + 0.5).floor() - alo; if i >= 0.0 && (i as usize) < pers.len() { pers[i as usize] } else { 0.0 } };
    let bs = bin.max(g.row_size);
    let mut out: Vec<Row> = vec![];
    if !(bin > 0.0) { return (out, bs); }
    for (i, &v) in q.iter().enumerate() {
        if v == 0.0 { continue; }
        let p = (blo + i as f64) * bin;
        let k = ((p + bin / 2.0 + g.off + 1e-9) / bs).floor() as i64;
        let ix = match out.iter().position(|r| r.k == k) { Some(ix) => ix, None => { out.push(Row { k, b: 0.0, a: 0.0, pb: 0.0, pa: 0.0 }); out.len() - 1 } };
        let (qa, pp) = (v.abs(), v.abs().min(pers_at(p)));
        if v > 0.0 { out[ix].b += qa; out[ix].pb += pp; } else { out[ix].a += qa; out[ix].pa += pp; }
    }
    out.retain(|r| { let p = (r.k as f64 + 0.5) * bs - g.off; !(p + bs / 2.0 < g.y_min || p - bs / 2.0 > g.y_max) });
    out.sort_by_key(|r| r.k);
    (out, bs)
}

fn txt(x: f64, y: f64, s: String, c: Col, wt: u16, anchor: Anchor) -> Prim { Prim::Mono { x, y, s, size: 9.0, wt, c, a: 1.0, anchor, halo: true, clip: Clip::No } }

fn draw_ab(g: &Geo, j: &Value, cur: f64, depth: bool, _m: &dyn Fn(&str, f64, u16) -> f64) -> Vec<Prim> {
    let (x0, x1) = span(g);
    let l = x1 - x0 - 6.0;
    let (top, bot) = (g.mt, g.plot_bottom);
    let (rows, bs) = rows_of(g, j);
    let mut v = vec![Prim::Line { pts: vec![[x0 - 1.0, top], [x0 - 1.0, bot]], c: Col::SoftLine, a: 1.0, lw: 1.0, dash: None, clip: Clip::No }];
    if rows.is_empty() { return v; }
    let yy = |k: i64| { let p = (k as f64 + 0.5) * bs - g.off; (top.max(g.y_at(p + bs / 2.0)), bot.min(g.y_at(p - bs / 2.0))) };
    let rect = |x: f64, y: f64, w: f64, h: f64, c: Col, a: f64| Prim::Rect { x, y, w: w.max(0.0), h: h.max(1.0), c, a, rx: 0.0, clip: Clip::No };
    // 행마다 큰 쪽(현재가 행은 매수·매도가 섞인다 -- 원본처럼 큰 쪽으로 칠한다)
    let side = |r: &Row| if r.b >= r.a { (true, r.b, r.pb) } else { (false, r.a, r.pa) };
    let mut qs: Vec<f64> = rows.iter().map(|r| side(r).1).collect();
    qs.sort_by(f64::total_cmp);
    let (mx, p90) = (qs[qs.len() - 1], qs[(qs.len() as f64 * 0.9).floor() as usize]);
    if !depth {
        for r in &rows {
            let (y_t, y_b) = yy(r.k);
            if y_b - y_t < 1.0 { continue; }
            let (bid, q, pers) = side(r);
            let (c, rh) = (if bid { Col::Good } else { Col::Bad }, (y_b - y_t - 1.0).max(1.0));
            let len = (q / mx).sqrt().max(0.0) * l;
            v.push(rect(x0, y_t + 0.5, len.max(1.0), rh, c, 0.3));
            if pers > 0.0 { v.push(rect(x0, y_t + 0.5, ((pers / mx).sqrt() * l).max(1.0), rh, c, 0.9)); }
            if q >= p90 { v.push(Prim::Mono { x: (x0 + len + 2.0).min(x0 + l - 12.0), y: (g.mt + 8.0).max((g.plot_bottom - 2.0).min((y_t + y_b) / 2.0 + 3.0)), s: fq(q), size: 9.0, wt: 500, c, a: 1.0, anchor: Anchor::Start, halo: true, clip: Clip::No }); }
        }
        return v;
    }
    // b: 현재가 행에서 바깥으로 누적 -- 위 = 매도(ask) · 아래 = 매수(bid) · 길이 = 화면 끝까지 쌓인 양 중 큰 쪽 기준 직선 눈금
    let ck = ((cur + g.off) / g.row_size).floor() as i64;
    let mut up: Vec<(i64, f64, f64)> = vec![]; // (행, 그 행 양, 누적)
    let mut dn: Vec<(i64, f64, f64)> = vec![];
    let mut acc = 0.0;
    for r in rows.iter().filter(|r| r.k >= ck) { acc += r.a; up.push((r.k, r.a, acc)); }
    acc = 0.0;
    for r in rows.iter().rev().filter(|r| r.k <= ck) { acc += r.b; dn.push((r.k, r.b, acc)); }
    let cmax = up.last().map_or(0.0, |x| x.2).max(dn.last().map_or(0.0, |x| x.2));
    if !(cmax > 0.0) { return v; }
    let near = |s: &[(i64, f64, f64)]| s.iter().filter(|x| ((x.0 as f64 + 0.5) * bs - g.off - cur).abs() <= cur * 0.005).map(|x| x.1).sum::<f64>();
    let (nb, na) = (near(&dn), near(&up));
    for (s, c) in [(&up, Col::Bad), (&dn, Col::Good)] {
        let mut pts: Vec<[f64; 2]> = vec![];
        for &(k, _, cu) in s.iter() {
            let (y_t, y_b) = yy(k);
            if y_b - y_t < 1.0 { continue; }
            let x = x0 + l * cu / cmax;
            v.push(rect(x0, y_t, x - x0, y_b - y_t, c, 0.16));
            let (ya, yb) = if c == Col::Bad { (y_b, y_t) } else { (y_t, y_b) }; // 현재가 쪽 → 바깥쪽 차례로 계단
            pts.push([x, ya]); pts.push([x, yb]);
        }
        if pts.len() > 1 { v.push(Prim::Line { pts, c, a: 1.0, lw: 1.4, dash: None, clip: Clip::No }); }
        // 큰 벽 = 그 쪽 행 양 상위 2개(상위 10% 이상만) · 계단 위 테두리 + 그 행 양
        let mut big: Vec<&(i64, f64, f64)> = s.iter().filter(|x| x.1 >= p90).collect();
        big.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &&(k, q, cu) in big.iter().take(2) {
            let (y_t, y_b) = yy(k);
            if y_b - y_t < 1.0 { continue; }
            let x = x0 + l * cu / cmax;
            v.push(Prim::StrokeRect { x: x0, y: y_t + 0.5, w: x - x0, h: (y_b - y_t - 1.0).max(1.0), c: Col::Ink, a: 0.9, lw: 1.2, clip: Clip::No });
            v.push(txt((x + 2.0).min(x0 + l - 12.0), (top + 8.0).max(bot.min((y_t + y_b) / 2.0 + 3.0)), fq(q), c, 700, Anchor::Start));
        }
    }
    // 위·아래 끝 = 화면 끝까지 합 · 맨 위 둘째 줄 = 현재가 ±0.5% 안 매수 몫
    v.push(txt(x0, top + 10.0, format!("↑ {}", fq(up.last().map_or(0.0, |x| x.2))), Col::Muted, 500, Anchor::Start));
    v.push(txt(x0, bot - 5.0, format!("↓ {}", fq(dn.last().map_or(0.0, |x| x.2))), Col::Muted, 500, Anchor::Start));
    if na + nb > 0.0 {
        let sh = nb / (na + nb);
        v.push(txt(x0, top + 21.0, format!("매수 {}%", to_fixed(sh * 100.0, 0)), if sh >= 0.5 { Col::Good } else { Col::Bad }, 700, Anchor::Start));
    }
    v
}

const SHADES: [f64; 4] = [0.10, 0.22, 0.36, 0.54]; // fp.rs 칸과 같은 단(FOOTPRINT_SHADE_DARK)
/// c: 지난 5분 × 가격 -- 칸 = (화면 1px 열, 풋프린트 행) · 값 = 그 안 호가(int8, ±127 = p97) 평균 · 농도 4단 · 매수 초록 / 매도 빨강 · 중간가 선
fn draw_c(g: &Geo, r: &Ras, _cur: f64, _m: &dyn Fn(&str, f64, u16) -> f64) -> Vec<Prim> {
    let (x0, x1) = span(g);
    let (top, bot) = (g.mt, g.plot_bottom);
    let w = (x1 - x0).floor().max(1.0) as usize;
    let mut v = vec![];
    let bs = r.bs.max(g.row_size);
    let k_of = |i: usize| (((r.blo + i as f64) * r.bs + r.bs / 2.0 + g.off + 1e-9) / bs).floor() as i64;
    let (k_lo, k_hi) = (k_of(0), k_of(r.nb.saturating_sub(1)));
    let nk = (k_hi - k_lo + 1) as usize;
    let mut sum = vec![[0.0f64; 2]; w * nk]; // (합, 칸 수)
    let kk: Vec<usize> = (0..r.nb).map(|i| (k_of(i) - k_lo) as usize).collect();
    for c in 0..r.cols {
        let px = (c * w / r.cols).min(w - 1);
        for i in 0..r.nb { let e = &mut sum[px * nk + kk[i]]; e[0] += r.q[c * r.nb + i] as f64; e[1] += 1.0; }
    }
    for px in 0..w {
        for ki in 0..nk {
            let p = ((k_lo + ki as i64) as f64 + 0.5) * bs - g.off;
            if p + bs / 2.0 < g.y_min || p - bs / 2.0 > g.y_max { continue; }
            let [s, n] = sum[px * nk + ki];
            if n == 0.0 || s == 0.0 { continue; }
            let a = SHADES[(((s / n).abs() / 127.0 * 4.0).floor() as usize).min(3)];
            let (y_t, y_b) = (top.max(g.y_at(p + bs / 2.0)), bot.min(g.y_at(p - bs / 2.0)));
            if y_b - y_t < 0.5 { continue; }
            v.push(Prim::Rect { x: x0 + px as f64, y: y_t, w: 1.0, h: y_b - y_t, c: if s > 0.0 { Col::Good } else { Col::Bad }, a, rx: 0.0, clip: Clip::No });
        }
    }
    // 중간가 = 그 1px 열에 든 초들의 평균(1초 값 그대로면 열마다 튀어 띠를 가린다)
    let pts: Vec<[f64; 2]> = (0..w).filter_map(|px| {
        let ms: Vec<f64> = (0..r.cols).filter(|c| (c * w / r.cols).min(w - 1) == px).map(|c| r.mid[c]).filter(|m| m.is_finite() && *m > 0.0).collect();
        (!ms.is_empty()).then(|| [x0 + px as f64 + 0.5, top.max(bot.min(g.y_at(ms.iter().sum::<f64>() / ms.len() as f64)))])
    }).collect();
    if pts.len() > 1 { v.push(Prim::Line { pts, c: Col::Ink, a: 0.9, lw: 1.2, dash: None, clip: Clip::No }); }
    let mins = (r.cols as f64 * r.dt / 60.0).round();
    v.push(txt(x0, bot - 5.0, format!("{}분 전", mins), Col::Muted, 500, Anchor::Start));
    v.push(txt(x1, bot - 5.0, "지금".into(), Col::Muted, 500, Anchor::End));
    v.push(Prim::Line { pts: vec![[x1 + 0.5, top], [x1 + 0.5, bot]], c: Col::SoftLine, a: 1.0, lw: 1.0, dash: None, clip: Clip::No });
    v
}

#[cfg(test)]
mod t {
    use super::*;
    fn geo() -> Geo {
        Geo { w: 1500.0, h: 800.0, ml: 1.0, mr: 8.0, mt: 58.0, mb: 152.0, cw: 1200.0, ch: 590.0, plot_bottom: 648.0, quad_y: 0.0, lane_top: 0.0,
              y_min: 990.0, y_max: 1010.0, y_span: 20.0, slot: 10.0, x0b: 0.0, bw: 8.0, row_size: 1.0, off: 0.25, row_px: 29.5, current: 1000.0, draw_cells: true,
              trade_x0: 1201.0, trade_w: 66.0, dt_w: 48.0, c_tpo: 1438.0, c_del: 1384.0, t_anc: 1376.0, x_rr: 1490.0 }
    }
    fn b64e(b: &[u8]) -> String {
        const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        b.chunks(3).map(|c| { let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
            (0..4).map(|i| if i <= c.len() { A[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' }).collect::<String>() }).collect()
    }
    fn f4e(v: &[f32]) -> String { b64e(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()) }
    /// 매수 3칸(현재가 아래) · 매도 2칸(위) · 큰 벽 하나 -- 묶기·눈금·쪽
    #[test]
    fn ab_rows() {
        let g = geo();
        // 칸 0.5 · bin_lo 1990 → 995.0 부터 · 매수(+) 995~999.5 · 매도(−) 1000.5~1004
        let mut q = vec![0f32; 20];
        q[4] = 10.0; q[5] = 30.0; q[8] = 400.0; q[11] = -20.0; q[16] = -5.0;
        let j = serde_json::json!({"book": {"bin_lo": 1990, "bin_size": 0.5, "q_f4": f4e(&q)}, "rows": {"bin_lo": 1990, "bin_size": 0.5, "pers_f4": f4e(&vec![100f32; 20])}});
        let (rows, bs) = rows_of(&g, &j);
        assert_eq!(bs, 1.0);
        assert_eq!(rows.iter().map(|r| (r.k, r.b, r.a)).collect::<Vec<_>>(), vec![(997, 10.0, 0.0), (998, 30.0, 0.0), (999, 400.0, 0.0), (1001, 0.0, 20.0), (1003, 0.0, 5.0)], "칸 가운데로 행 고르기(11192)");
        assert_eq!((rows[2].pb, rows[0].pb), (100.0, 10.0), "버틴 양 = min(지금, 창 내내)");
        let m = |_: &str, _: f64, _: u16| 0.0;
        let a = draw_ab(&g, &j, 1000.0, false, &m);
        let bars: Vec<(f64, Col, f64)> = a.iter().filter_map(|p| match p { Prim::Rect { w, c, a, .. } => Some((*w, *c, *a)), _ => None }).collect();
        let l = span(&g).1 - span(&g).0 - 6.0;
        let wide = bars.iter().filter(|b| b.2 == 0.3).fold((0.0, Col::Muted), |m, b| if b.0 > m.0 { (b.0, b.1) } else { m });
        assert!((wide.0 - l).abs() < 1e-9 && wide.1 == Col::Good, "최대 행 = 칸 폭 · 매수 초록");
        assert!(bars.iter().any(|b| b.1 == Col::Bad), "위 = 매도 빨강");
        assert!(a.iter().any(|p| matches!(p, Prim::Mono { s, .. } if s == "400")), "벽 글자");
        let b = draw_ab(&g, &j, 1000.0, true, &m);
        assert!(b.iter().any(|p| matches!(p, Prim::Mono { s, .. } if s == "↓ 440")) && b.iter().any(|p| matches!(p, Prim::Mono { s, .. } if s == "↑ 25")), "화면 끝까지 합");
        assert!(b.iter().any(|p| matches!(p, Prim::Mono { s, c: Col::Good, .. } if s == "매수 95%")), "±0.5% 매수 몫 = 440/(440+25)");
    }
    #[test]
    fn c_strip() {
        let g = geo();
        let (cols, nb) = (300usize, 20usize);
        let mut q = vec![0i8; cols * nb];
        for c in 0..cols { q[c * nb + 8] = 127; if c >= 150 { q[c * nb + 11] = -60; } }
        let r = Ras { t0: 0.0, dt: 1.0, cols, bs: 0.5, blo: 1990.0, nb, q, mid: vec![1000.0; cols] };
        let m = |_: &str, _: f64, _: u16| 0.0;
        let v = draw_c(&g, &r, 1000.0, &m);
        let (x0, x1) = span(&g);
        let red: Vec<f64> = v.iter().filter_map(|p| match p { Prim::Rect { x, c: Col::Bad, .. } => Some(*x), _ => None }).collect();
        assert!(!red.is_empty() && red.iter().all(|x| *x >= x0 + (x1 - x0).floor() / 2.0 - 1.0), "매도 벽은 뒤 절반(오른쪽 = 지금)에만");
        assert!(v.iter().any(|p| matches!(p, Prim::Mono { s, .. } if s == "5분 전")));
    }
}
