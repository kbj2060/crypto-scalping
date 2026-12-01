//! 풋프린트 아래 레인(플롯 안 바닥 · 데스크톱 2단 LANE_IN): 봉 색 줄(리본) · CVD 캔들(11-23) · 거래대금 선 · 범례. app.js 11405-11478.
//! 리본 = 델타 부호 색 · 신규(OI↑) = 꽉 찬 칸(이름 on-fill) · 정리(OI↓) = 옅은 칸 + 둥근 테두리 · OI 모름 = 흐린 칸(«매수/매도 우위»).
//! DENSE(봉 칸 8px 밑): 리본·델타 몸통 = 색·농도별 한 칠(cvUnion 8199) -- 여기선 같은 순서의 사각형 목록(겹치는 1px 밑 델타 몸통은 egui 가 겹쳐 칠해 조금 진하다: 1주일 창만).
use crate::data::{Candle, lv};
use crate::fp::{Anchor, Clip, Col, Geo, Prim};
use std::collections::HashMap;

pub struct Row { pub turn: f64, pub delta: f64, pub dhl: Option<[f64; 3]>, /** 11392 oiByTs 에 그 봉이 있으면 ΔOI(없으면 모름) */ pub oi: Option<f64>, /** OI 수준(바이낸스+OKX 코인 수량 · 시안 MOCK 만 쓴다) */ pub lvl: Option<f64> }

// ponytail: 시안 스위치(?oi=a|b|c · web.rs oi_mock) -- 0 = 지금 화면. 하나로 정하면 이 값과 안 고른 갈래를 지운다.
thread_local! { static MOCK: std::cell::Cell<u8> = const { std::cell::Cell::new(0) }; }
pub fn set_mock(m: &str) { MOCK.with(|c| c.set(match m { "a" => 1, "b" => 2, "c" => 3, _ => 0 })); }

/// laneBarsOf 11134-11147 + supplyFlowOfBar 6852 (더하는 순서까지 같게 -- 델타 = 고래 + 중형 + 리테일)
/// by_t = fpBars 시각 → (칸, 봉 안 델타) -- 부르는 쪽이 같은 시각이면 먼저 온 것으로 만든다(11136)
pub fn rows(by_t: &HashMap<i64, (&Vec<Vec<f64>>, Option<[f64; 3]>)>, oi: &HashMap<i64, [f64; 2]>, candles: &[Candle]) -> Vec<Option<Row>> {
    candles.iter().map(|c| by_t.get(&c.time).map(|&(levels, dhl)| {
        let (mut buy, mut sell, mut wb, mut ws, mut rb, mut rs, mut turn) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for l in levels { buy += lv(l, 1); sell += lv(l, 2); wb += lv(l, 3); ws += lv(l, 4); rb += lv(l, 5); rs += lv(l, 6); }
        for l in levels { turn += lv(l, 0) * (lv(l, 1) + lv(l, 2)); }
        let (whale, retail, mid) = (wb - ws, rb - rs, (buy - wb - rb) - (sell - ws - rs));
        let o = oi.get(&c.time);
        Row { turn, delta: whale + mid + retail, dhl, oi: o.map(|v| v[0]), lvl: o.map(|v| v[1]).filter(|v| v.is_finite()) }
    })).collect()
}

/// cvUnion: 색·농도 키를 처음 넣은 순서대로, 키마다 넣은 순서의 사각형
fn union(v: Vec<(Col, f64, [f64; 4])>, l: Clip) -> Vec<Prim> {
    let mut keys: Vec<(Col, f64)> = vec![];
    for e in &v { if !keys.contains(&(e.0, e.1)) { keys.push((e.0, e.1)); } }
    keys.iter().flat_map(|k| v.iter().filter(move |e| (e.0, e.1) == *k).map(move |e| Prim::Rect { x: e.2[0], y: e.2[1], w: e.2[2], h: e.2[3], c: k.0, a: k.1, rx: 0.0, clip: l })).collect()
}

/// 11377 QNAME
pub fn qname(d: f64, oi: Option<f64>) -> &'static str {
    match oi { None => if d >= 0.0 { "매수 우위" } else { "매도 우위" }, Some(o) => match (d >= 0.0, o >= 0.0) { (true, true) => "신규 롱", (true, false) => "숏 정리", (false, true) => "신규 숏", (false, false) => "롱 정리" } }
}

/// (fg 캔버스 칠하기, svg 글자)
pub fn draw(g: &Geo, rows: &[Option<Row>], measure: &dyn Fn(&str, f64, u16) -> f64) -> (Vec<Prim>, Vec<Prim>) {
    let (mut fg, mut svg) = (vec![], vec![]);
    if !rows.iter().any(Option::is_some) { return (fg, svg); } // 11160
    let l = Clip::Lane;
    let rect = |x, y, w, h, c, a, rx| Prim::Rect { x, y, w, h, c, a, rx, clip: l };
    // 11167-11168 레인 뒤를 차트 바탕색으로 막고 위에 경계선(cvHLine = 폭 1 사각형)
    if g.lin() { // 11414 LANE_IN 만
        fg.push(rect(g.ml, g.quad_y - 8.0, g.cw, g.plot_bottom - g.quad_y + 8.0, Col::ChartBg, 1.0, 0.0));
        fg.push(rect(g.ml, g.quad_y - 8.0 - 0.5, g.cw, 1.0, Col::Line, 1.0, 0.0));
    }
    let (top, bot, rib, gap) = (g.quad_y, if g.lin() { g.plot_bottom - 20.0 } else { g.h - g.mb - 4.0 }, 22.0, 8.0); // 11417
    let chart_top = top + rib + gap;
    // 11176-11189 리본: OI 모름 = 불투명 0.12 · 둥근 3 · 칸 52px 이상이면 이름(svg 12px 700, 레인 자르기)
    let dense = g.slot < 8.0; // 8709 DENSE
    let mut un = vec![];
    let mut rib_col: Vec<(i64, usize)> = vec![]; // 11173 1px 밑: 픽셀 열마다 마지막 봉
    for (i, r) in rows.iter().enumerate() {
        let Some(r) = r else { continue };
        let col = if r.delta >= 0.0 { Col::Good } else { Col::Bad };
        if g.slot < 1.0 {
            let k = (g.x_at(i) + 0.5).floor() as i64;
            match rib_col.iter_mut().find(|e| e.0 == k) { Some(e) => e.1 = i, None => rib_col.push((k, i)) }
            continue;
        }
        let fresh = r.oi.is_some_and(|o| o >= 0.0);
        if dense { un.push((col, match r.oi { None => 0.12, Some(o) if o >= 0.0 => 0.85, _ => 0.4 }, [g.x_at(i), top, g.slot.max(0.6), rib])); continue; }
        let (x, wd) = (g.x_at(i) + 1.0, (g.slot - 2.0).max(1.0));
        fg.push(rect(x, top, wd, rib, col, if r.oi.is_none() { 0.12 } else if fresh { 0.85 } else { 0.14 }, 3.0));
        if r.oi.is_some() && !fresh { fg.push(Prim::Line { pts: round_rect(x, top, wd, rib, 3f64.min(wd / 2.0).min(rib / 2.0)), c: col, a: 0.8, lw: 1.2, dash: None, clip: l }); } // cvStrokeRect 1.2 · .8 · 둥근 3
        if g.slot >= 52.0 {
            svg.push(Prim::Text { x: x + wd / 2.0, y: top + rib / 2.0 + 4.5, s: qname(r.delta, r.oi).into(), size: 12.0, wt: 700, c: if fresh { Col::OnFill } else { col }, a: 1.0, anchor: Anchor::Middle, halo: false, clip: l });
        }
    }
    for (k, i) in rib_col { let r = rows[i].as_ref().unwrap(); un.push((if r.delta >= 0.0 { Col::Good } else { Col::Bad }, match r.oi { None => 0.12, Some(o) if o >= 0.0 => 0.85, _ => 0.4 }, [k as f64, top, 1.0, rib])); }
    fg.extend(union(std::mem::take(&mut un), l));
    // 11443-11467 CVD 캔들(11-23): 창 첫 봉부터 누적 · 시가 = 앞 봉까지 누적 · 종가 = 시가 + 마감 델타 · 꼬리 = 시가 + 봉 안 최고·최저 · 풋프린트 없는 봉은 건너뛰고 누적은 이어 감 · 축 = 보이는 누적 최저~최고(선형)
    let (lg, cx) = (12.0, |i: usize| g.x_at(i) + g.bw / 2.0);
    let mock = MOCK.with(|c| c.get());
    let lh_all = bot - chart_top - lg;
    let lh = if mock == 3 { (lh_all * 0.6).floor() } else { lh_all }; // C: 아래 40% = OI 띠
    let y0 = chart_top + lg;
    // 시안 OI: 창 시작 대비 누적 증감 = 수준 − (첫 수준 − 첫 ΔOI) · 수준 없는 봉 = None(선 끊김)
    let base = rows.iter().flatten().find_map(|r| r.lvl.map(|v| v - r.oi.unwrap_or(0.0)));
    let oc: Vec<Option<f64>> = rows.iter().map(|r| r.as_ref().and_then(|r| r.lvl).zip(base).map(|(v, b)| v - b)).collect();
    let bwid = (g.slot * 0.62).min(g.slot - 2.0).max(1.0);
    let mut cum = 0.0;
    let dh: Vec<Option<[f64; 4]>> = rows.iter().map(|r| r.as_ref().map(|r| { // [시가, 종가, 최저, 최고]
        let (c, o) = (r.dhl.map_or(r.delta, |d| d[2]), cum);
        cum += c;
        match r.dhl { Some(d) => [o, o + c, o + 0f64.min(d[0]).min(c), o + 0f64.max(d[1]).max(c)], None => [o, o + c, o.min(o + c), o.max(o + c)] }
    })).collect();
    let v_lo = dh.iter().flatten().fold(f64::INFINITY, |m, d| m.min(d[2]));
    let v_hi = dh.iter().flatten().fold(f64::NEG_INFINITY, |m, d| m.max(d[3]));
    // B: CVD·OI 각자 |최대|로 나눠 같은 0 선 -- 기본은 hi = v_hi · span 그대로(지금 화면 바이트 그대로)
    let o_lo = oc.iter().flatten().fold(0f64, |m, v| m.min(*v));
    let o_hi = oc.iter().flatten().fold(0f64, |m, v| m.max(*v));
    let os = o_lo.abs().max(o_hi.abs()).max(1e-9);
    let cs = v_lo.abs().max(v_hi.abs()).max(1e-9);
    let (n_hi, span) = if mock == 2 {
        let (hi, lo) = ((v_hi / cs).max(o_hi / os), (v_lo / cs).min(o_lo / os));
        (hi, (hi - lo).max(1e-9))
    } else { (v_hi, (v_hi - v_lo).max(1e-9)) };
    let yn = |n: f64| y0 + 2.0 + (n_hi - n) / span * (lh - 4.0); // B 정규값 자리
    let yd = |v: f64| yn(if mock == 2 { v / cs } else { v });
    if mock == 2 { fg.push(rect(g.ml, yd(0.0) - 0.5, g.cw, 1.0, Col::Muted, 0.55, 0.0)); }
    else if v_lo < 0.0 && v_hi > 0.0 { fg.push(rect(g.ml, yd(0.0) - 0.5, g.cw, 1.0, Col::Muted, 0.35, 0.0)); } // 창 시작 수준(0)
    for (i, d) in dh.iter().enumerate() {
        let Some([o, c, lo, hi]) = *d else { continue };
        let (x, col) = (cx(i), if c >= o { Col::Good } else { Col::Bad });
        let (yb, hb, ww) = (yd(o).min(yd(c)), (yd(c) - yd(o)).abs().max(1.0), (bwid * 0.2).min(3.0).max(1.5));
        if dense { un.push((col, 0.85, [x - bwid / 2.0, yb, bwid, hb])); continue; }
        fg.push(rect(x - ww / 2.0, yd(hi), ww, (yd(lo) - yd(hi)).max(1.0), col, 0.75, 1.0));
        fg.push(rect(x - bwid / 2.0, yb, bwid, hb, col, 0.85, 1.5));
    }
    fg.extend(union(un, l));
    // 11210-11214 거래대금 선(제 축 · 바닥 0) -- 값 없는 봉에서 끊는다 · 점 하나면 2px 사각형
    let u_max = rows.iter().flatten().fold(1e-9f64, |m, r| m.max(r.turn));
    let u_sc = (lh - 2.0) / u_max;
    let mut runs: Vec<Vec<[f64; 2]>> = vec![];
    let mut open = false;
    for (i, r) in rows.iter().enumerate() {
        match r {
            None => open = false,
            Some(r) => {
                if !open { runs.push(vec![]); open = true; }
                runs.last_mut().unwrap().push([cx(i), y0 + lh - 1.0 - r.turn * u_sc]);
            }
        }
    }
    for pts in runs {
        let (ta, tw) = if mock == 0 { (0.9, 1.4) } else { (0.55, 1.0) }; // 시안: 거래대금은 뒤로(OI 선이 앞)
        if pts.len() > 1 { fg.push(Prim::Line { pts, c: Col::Turnover, a: ta, lw: tw, dash: None, clip: l }); }
        else { fg.push(rect(pts[0][0] - 1.0, pts[0][1] - 1.0, 2.0, 2.0, Col::Turnover, ta, 0.0)); }
    }
    let oi_tag = if mock != 0 { oi_mock(g, rows, &oc, mock, &cx, y0, lh, lh_all, [o_lo, o_hi, os], &yn, &mut fg, &mut svg) } else { "" };
    // 11215-11216 범례(svg 10px · 두 tspan -- 겹 빈칸은 하나로 접힌다)
    let (lx, ly, t1) = (g.ml + 4.0, chart_top + 9.0, "▮ CVD 캔들 (창 시작부터 누적 · 시가 = 앞 봉 종가 · 꼬리 = 봉 안 최고·최저)");
    svg.push(Prim::Text { x: lx, y: ly, s: t1.into(), size: 10.0, wt: 400, c: Col::Muted, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No });
    svg.push(Prim::Text { x: lx + measure(t1, 10.0, 400), y: ly, s: " ─ 거래대금".into(), size: 10.0, wt: 400, c: Col::Turnover, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No });
    if !oi_tag.is_empty() { svg.push(Prim::Text { x: lx + measure(t1, 10.0, 400) + measure(" ─ 거래대금", 10.0, 400), y: ly, s: oi_tag.into(), size: 10.0, wt: 700, c: Col::Amber, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No }); }
    (fg, svg)
}

/// 끊긴 줄 조각(값 없는 봉에서 끊는다)
fn runs(v: impl Iterator<Item = Option<[f64; 2]>>) -> Vec<Vec<[f64; 2]>> {
    let mut out: Vec<Vec<[f64; 2]>> = vec![];
    let mut open = false;
    for p in v { match p { None => open = false, Some(p) => { if !open { out.push(vec![]); open = true; } out.last_mut().unwrap().push(p); } } }
    out
}
fn sgn_qty(v: f64) -> String { let a = v.abs(); let s = if v < 0.0 { "−" } else { "+" }; if a >= 1e6 { format!("{s}{:.2}M", a / 1e6) } else if a >= 1e3 { format!("{s}{:.1}K", a / 1e3) } else { format!("{s}{a:.0}") } }

/// 시안 A(겹친 수준 선) · B(같은 0 선 누적 증감) · C(아래 OI 띠: ΔOI 막대 + 누적 선) -- 범례 꼬리 글을 돌려준다
/// o = [누적 최저, 누적 최고, |누적| 최대] · yn = B 정규값 자리(CVD 와 같은 0 선)
#[allow(clippy::too_many_arguments)]
fn oi_mock(g: &Geo, rows: &[Option<Row>], oc: &[Option<f64>], mock: u8, cx: &dyn Fn(usize) -> f64, y0: f64, lh: f64, lh_all: f64, o: [f64; 3], yn: &dyn Fn(f64) -> f64, fg: &mut Vec<Prim>, svg: &mut Vec<Prim>) -> &'static str {
    let l = Clip::Lane;
    let line = |pts: Vec<[f64; 2]>, a: f64, lw: f64| if pts.len() > 1 { Prim::Line { pts, c: Col::Amber, a, lw, dash: None, clip: l } } else { Prim::Rect { x: pts[0][0] - 1.0, y: pts[0][1] - 1.0, w: 2.0, h: 2.0, c: Col::Amber, a, rx: 0.0, clip: l } };
    let last = oc.iter().rev().find_map(|v| *v);
    let tag = |y: f64, s: String, svg: &mut Vec<Prim>| svg.push(Prim::Text { x: g.ml + g.cw - 4.0, y, s, size: 11.0, wt: 700, c: Col::Amber, a: 1.0, anchor: Anchor::End, halo: true, clip: Clip::No });
    let near = |y: f64, top: f64| if y < top + 14.0 { y + 13.0 } else { y - 5.0 }; // 끝 값 글자: 선 위(위 끝이면 아래)
    match mock {
        1 => { // A: 수준 선 · 제 축(보이는 최저~최고) · 끝 값 = 창 시작 대비 %
            let lv: Vec<Option<f64>> = rows.iter().map(|r| r.as_ref().and_then(|r| r.lvl)).collect();
            let (lo, hi) = lv.iter().flatten().fold((f64::INFINITY, f64::NEG_INFINITY), |m, v| (m.0.min(*v), m.1.max(*v)));
            if !lo.is_finite() { return ""; }
            let sp = (hi - lo).max(1e-9);
            let ya = |v: f64| y0 + 3.0 + (hi - v) / sp * (lh - 6.0);
            for pts in runs(lv.iter().enumerate().map(|(i, v)| v.map(|v| [cx(i), ya(v)]))) { fg.push(line(pts, 0.95, 1.6)); }
            let first = lv.iter().flatten().next().copied().unwrap_or(lo);
            if let Some(v) = lv.iter().rev().find_map(|v| *v) { tag(near(ya(v), y0), format!("OI {:+.2}%", (v / first - 1.0) * 100.0), svg); }
            " ─ OI 수준(제 축 · 끝 = 창 시작 대비)"
        }
        2 => { // B: 창 시작 = 0 · CVD 와 같은 0 선(각자 |최대| 눈금) · 0 위 옅은 면 = 창 시작보다 늘었다
            let z = yn(0.0);
            for pts in runs(oc.iter().enumerate().map(|(i, v)| v.map(|v| [cx(i), yn(v / o[2])]))) {
                fg.push(Prim::Area { pts: pts.clone(), base: z, c: Col::Amber, a: 0.10 });
                fg.push(line(pts, 0.95, 1.6));
            }
            if let Some(v) = last { let y = yn(v / o[2]); tag(if v >= 0.0 { near(y, y0) } else { y + 13.0 }, format!("OI {}", sgn_qty(v)), svg); }
            " ─ OI 누적 증감(창 시작 = 0 · CVD 와 같은 0 선 · 각자 눈금)"
        }
        _ => { // C: 아래 띠 -- ΔOI 막대(늘면 주황 · 줄면 회색) + 누적 선(제 축) · 위 CVD 판과 1px 선으로 나눔
            let (b0, b1) = (y0 + lh + 8.0, y0 + lh_all);
            fg.push(Prim::Rect { x: g.ml, y: b0 - 4.5, w: g.cw, h: 1.0, c: Col::Line, a: 1.0, rx: 0.0, clip: l });
            let d_max = rows.iter().flatten().filter_map(|r| r.oi).fold(1e-9f64, |m, v| m.max(v.abs()));
            let (zm, hh) = ((b0 + b1) / 2.0, (b1 - b0) / 2.0 - 1.0);
            fg.push(Prim::Rect { x: g.ml, y: zm - 0.5, w: g.cw, h: 1.0, c: Col::Muted, a: 0.3, rx: 0.0, clip: l });
            let bw = (g.slot * 0.62).min(g.slot - 2.0).max(0.8);
            for (i, r) in rows.iter().enumerate() {
                let Some(d) = r.as_ref().and_then(|r| r.oi) else { continue };
                let h = (d.abs() / d_max * hh).max(1.0);
                fg.push(Prim::Rect { x: cx(i) - bw / 2.0, y: if d >= 0.0 { zm - h } else { zm }, w: bw, h, c: if d >= 0.0 { Col::Amber } else { Col::Muted }, a: if d >= 0.0 { 0.5 } else { 0.4 }, rx: 0.0, clip: l });
            }
            let sp = (o[1] - o[0]).max(1e-9);
            let yc = |v: f64| b0 + 2.0 + (o[1] - v) / sp * (b1 - b0 - 4.0);
            for pts in runs(oc.iter().enumerate().map(|(i, v)| v.map(|v| [cx(i), yc(v)]))) { fg.push(line(pts, 1.0, 1.6)); }
            if let Some(v) = last { tag(near(yc(v), b0), format!("OI {}", sgn_qty(v)), svg); }
            " · 아래 띠 OI: ▮ 봉 증감(주황 늘고 · 회색 줄고) ─ 창 시작부터 누적" // 띠 안 왼쪽 글은 지지·저항 꼬리표에 가려져 위 범례로
        }
    }
}

/// 둥근 사각형 테두리 길(캔버스 roundRect 와 같은 모양 · 모서리 4 마디) -- 닫힌 선
fn round_rect(x: f64, y: f64, w: f64, h: f64, r: f64) -> Vec<[f64; 2]> {
    let mut v = vec![];
    for (cx, cy, a0) in [(x + w - r, y + r, -90.0f64), (x + w - r, y + h - r, 0.0), (x + r, y + h - r, 90.0), (x + r, y + r, 180.0)] {
        for k in 0..=4 { let a = (a0 + 22.5 * k as f64).to_radians(); v.push([cx + r * a.cos(), cy + r * a.sin()]); }
    }
    v.push(v[0]);
    v
}
