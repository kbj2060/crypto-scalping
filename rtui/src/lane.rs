//! 풋프린트 아래 레인(플롯 안 바닥 · 데스크톱 2단 LANE_IN): CVD 캔들(11-23 · 12-09 몸통 꽉 참/테두리 = OI↑/↓) · 거래대금 상위 15% 봉 띠·이름표 · OBV 선(12-14 · 바닥 거래대금 막대 대신) · 범례. 12-09 전까지는 app.js 11405-11478(색 줄 리본 · 거래대금 선)과 같았다.
//! 12-01 겹친 OI 선(사용자 시안 A · 원본 없음): OI 수준 주황 선(제 축) + 끝 값 «OI ±x.xx%» -- 있으면 거래대금 선은 흐리게.
//! 캔들 몸통 = 델타 부호 색 · 신규(OI↑)·OI 모름 = 꽉 참 · 정리(OI↓) = 차트 바탕 + 둥근 테두리 -- 사분면 이름은 qname(띠 이름표·툴팁).
//! DENSE(봉 칸 8px 밑): 델타 몸통 = 색·농도별 한 칠(정리 = 옅게)(cvUnion 8199) -- 여기선 같은 순서의 사각형 목록(겹치는 1px 밑 델타 몸통은 egui 가 겹쳐 칠해 조금 진하다: 1주일 창만).
use crate::data::{Candle, lv};
use crate::fp::{Anchor, Clip, Col, Geo, Prim};
use std::collections::HashMap;

pub struct Row { pub turn: f64, pub delta: f64, pub dhl: Option<[f64; 3]>, /** 11392 oiByTs 에 그 봉이 있으면 ΔOI(없으면 모름) */ pub oi: Option<f64>, /** OI 수준(바이낸스+OKX 코인 수량 -- 겹친 OI 선) */ pub lvl: Option<f64>, /** OBV(보이는 첫 봉 = 0 · 종가 오르면 +거래량 · 내리면 −) */ pub obv: f64 }

/// laneBarsOf 11134-11147 + supplyFlowOfBar 6852 (더하는 순서까지 같게 -- 델타 = 고래 + 중형 + 리테일)
/// by_t = fpBars 시각 → (칸, 봉 안 델타) -- 부르는 쪽이 같은 시각이면 먼저 온 것으로 만든다(11136)
pub fn rows(by_t: &HashMap<i64, (&Vec<Vec<f64>>, Option<[f64; 3]>)>, oi: &HashMap<i64, [f64; 2]>, candles: &[Candle]) -> Vec<Option<Row>> {
    let (mut obv, mut pc) = (0.0, f64::NAN);
    candles.iter().map(|c| { if c.close > pc { obv += c.volume } else if c.close < pc { obv -= c.volume } pc = c.close; (c, obv) }).collect::<Vec<_>>().into_iter().map(|(c, obv)| by_t.get(&c.time).map(|&(levels, dhl)| {
        let (mut buy, mut sell, mut wb, mut ws, mut rb, mut rs, mut turn) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for l in levels { buy += lv(l, 1); sell += lv(l, 2); wb += lv(l, 3); ws += lv(l, 4); rb += lv(l, 5); rs += lv(l, 6); }
        for l in levels { turn += lv(l, 0) * (lv(l, 1) + lv(l, 2)); }
        let (whale, retail, mid) = (wb - ws, rb - rs, (buy - wb - rb) - (sell - ws - rs));
        let o = oi.get(&c.time);
        Row { turn, delta: whale + mid + retail, dhl, oi: o.map(|v| v[0]), lvl: o.map(|v| v[1]).filter(|v| v.is_finite()), obv }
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
/// zz = (받은 봉 전체 행, 보이는 첫 봉 차례) -- 지그재그만 쓴다(꼭지·문턱이 보이는 창에 따라 바뀌지 않게)
pub fn draw(g: &Geo, rows: &[Option<Row>], zz: (&[Option<Row>], usize), measure: &dyn Fn(&str, f64, u16) -> f64) -> (Vec<Prim>, Vec<Prim>) {
    let (mut fg, mut svg) = (vec![], vec![]);
    if !rows.iter().any(Option::is_some) { return (fg, svg); } // 11160
    let l = Clip::Lane;
    let rect = |x, y, w, h, c, a, rx| Prim::Rect { x, y, w, h, c, a, rx, clip: l };
    // 11167-11168 레인 뒤를 차트 바탕색으로 막고 위에 경계선(cvHLine = 폭 1 사각형)
    if g.lin() { // 11414 LANE_IN 만
        fg.push(rect(g.ml, g.quad_y - 8.0, g.cw, g.plot_bottom - g.quad_y + 8.0, Col::ChartBg, 1.0, 0.0));
        fg.push(rect(g.ml, g.quad_y - 8.0 - 0.5, g.cw, 1.0, Col::Line, 1.0, 0.0));
    }
    let (top, bot) = (g.quad_y, if g.lin() { g.plot_bottom - 20.0 } else { g.h - g.mb - 4.0 }); // 11417
    // 12-09 사용자 «3+5 합친 안»(시안 artifact RXg8ybdrttnnWvam2GGzVe): 색 줄(리본) 없앰 → 봉마다의 사분면은 CVD 캔들 몸통(꽉 참 = OI↑ 신규 · 테두리 = OI↓ 정리)
    //   + 창 안 거래대금 상위 15% 봉만 옅은 세로 띠와 위 이름·금액 · 거래대금 = 바닥 옅은 막대 · 맨 위 줄 = 범례(top+9) · 이름표 줄(top+23)
    let band_top = top + 27.0;
    let dense = g.slot < 8.0; // 8709 DENSE
    let mut un = vec![];
    let mut turns: Vec<f64> = rows.iter().flatten().map(|r| r.turn).collect();
    turns.sort_by(|a, b| b.total_cmp(a));
    let cut = turns.get(((turns.len() as f64 * 0.15) as usize).max(1) - 1).copied().unwrap_or(f64::INFINITY).max(f64::MIN_POSITIVE);
    let mut lab_r = f64::NEG_INFINITY; // 앞 이름표 오른쪽 끝 -- 겹치면 띠만 두고 글은 뺀다
    for (i, r) in rows.iter().enumerate() {
        let Some(r) = r else { continue };
        if r.turn < cut { continue; }
        let col = if r.delta >= 0.0 { Col::Good } else { Col::Bad };
        let (x, wd) = (g.x_at(i) + 1.0, (g.slot - 2.0).max(1.0));
        fg.push(rect(x, band_top, wd, bot - band_top, col, 0.08, 0.0));
        fg.push(rect(x, band_top, wd, 2.0, col, 0.9, 0.0));
        let s = format!("{} {}", qname(r.delta, r.oi), crate::hover::usd(r.turn));
        let w = measure(&s, 11.0, 700);
        let cx = (x + wd / 2.0).clamp(g.ml + w / 2.0 + 2.0, g.ml + g.cw - w / 2.0 - 2.0);
        if cx - w / 2.0 > lab_r + 8.0 {
            svg.push(Prim::Text { x: cx, y: top + 23.0, s, size: 11.0, wt: 700, c: col, a: 1.0, anchor: Anchor::Middle, halo: false, clip: Clip::No });
            lab_r = cx + w / 2.0;
        }
    }
    let raw0 = fg.len(); // 지그재그 보기에서 흐리게 할 몫(CVD·거래대금·OI -- 큰 봉 띠는 그대로)
    // 11443-11467 CVD 캔들(11-23): 창 첫 봉부터 누적 · 시가 = 앞 봉까지 누적 · 종가 = 시가 + 마감 델타 · 꼬리 = 시가 + 봉 안 최고·최저 · 풋프린트 없는 봉은 건너뛰고 누적은 이어 감 · 축 = 보이는 누적 최저~최고(선형)
    let cx = |i: usize| g.x_at(i) + g.bw / 2.0;
    let y0 = band_top + 4.0;
    let lh = bot - y0;
    let bwid = (g.slot * 0.62).min(g.slot - 2.0).max(1.0);
    let mut cum = 0.0;
    let dh: Vec<Option<[f64; 4]>> = rows.iter().map(|r| r.as_ref().map(|r| { // [시가, 종가, 최저, 최고]
        let (c, o) = (r.dhl.map_or(r.delta, |d| d[2]), cum);
        cum += c;
        match r.dhl { Some(d) => [o, o + c, o + 0f64.min(d[0]).min(c), o + 0f64.max(d[1]).max(c)], None => [o, o + c, o.min(o + c), o.max(o + c)] }
    })).collect();
    let v_lo = dh.iter().flatten().fold(f64::INFINITY, |m, d| m.min(d[2]));
    let v_hi = dh.iter().flatten().fold(f64::NEG_INFINITY, |m, d| m.max(d[3]));
    let span = (v_hi - v_lo).max(1e-9);
    let yd = |v: f64| y0 + 2.0 + (v_hi - v) / span * (lh - 4.0);
    if v_lo < 0.0 && v_hi > 0.0 { fg.push(rect(g.ml, yd(0.0) - 0.5, g.cw, 1.0, Col::Muted, 0.35, 0.0)); } // 창 시작 수준(0)
    for (i, d) in dh.iter().enumerate() {
        let Some([o, c, lo, hi]) = *d else { continue };
        let (x, col) = (cx(i), if c >= o { Col::Good } else { Col::Bad });
        let (yb, hb, ww) = (yd(o).min(yd(c)), (yd(c) - yd(o)).abs().max(1.0), (bwid * 0.2).min(3.0).max(1.5));
        let closing = rows[i].as_ref().is_some_and(|r| r.oi.is_some_and(|o| o < 0.0)); // 테두리 몸통 = OI↓(정리) · OI 모름은 꽉 참(지금처럼)
        if dense { un.push((col, if closing { 0.35 } else { 0.85 }, [x - bwid / 2.0, yb, bwid, hb])); continue; }
        fg.push(rect(x - ww / 2.0, yd(hi), ww, (yd(lo) - yd(hi)).max(1.0), col, 0.75, 1.0));
        if closing {
            fg.push(rect(x - bwid / 2.0, yb, bwid, hb, Col::ChartBg, 1.0, 1.5));
            fg.push(Prim::Line { pts: round_rect(x - bwid / 2.0, yb, bwid, hb, 1.5f64.min(bwid / 2.0).min(hb / 2.0)), c: col, a: 0.9, lw: 1.2, dash: None, clip: l });
        } else { fg.push(rect(x - bwid / 2.0, yb, bwid, hb, col, 0.85, 1.5)); }
    }
    fg.extend(union(un, l));
    // 12-14 사용자 «거래량 대신 OBV» 시안 A: 바닥 거래대금 막대를 빼고 OBV 선(레인 전체 높이 · 제 축)
    let obv_tag = match obv_line(g, rows, &cx, (y0, lh), &mut fg, &mut svg) { t if g.cw < 560.0 && !t.is_empty() => " ─ OBV", t => t }; // 좁은 플롯(휴대폰 세로)은 풀이를 뺀다
    let oi_tag = oi_line(g, rows, &cx, y0, lh, &mut fg, &mut svg);
    let (zr, s0) = zz;
    let zz = crate::zz::cur();
    if let Some([_, zk, h]) = zz { // 지표 팝업 «지그재그»(zz.rs): 원래 선·캔들은 흐리게 · CVD·OBV·OI 를 지난 h 봉 평균 위에서 꼭지 찾기(문턱 = 봉마다 지난 하루 평균 변동 × 레인 배수) · 거래대금 자체 지그재그는 뺌(12-08 사용자) · OBV 는 12-14 사용자 «OBV 도 지그재그»
        crate::zz::fade(&mut fg[raw0..], 0.25);
        // CVD 누적은 받은 첫 봉부터 · 화면 축(보이는 첫 봉 앞까지 = 0)에 맞춰 보이는 첫 봉 앞 누적(base)을 뺀다
        let (mut cum, mut base, mut cvd) = (0.0, 0.0, vec![]);
        for (i, r) in zr.iter().enumerate() {
            if i == s0 { base = cum; }
            cvd.push(r.as_ref().map(|r| { cum += r.dhl.map_or(r.delta, |d| d[2]); cum }));
        }
        let cvd: Vec<Option<f64>> = cvd.into_iter().map(|v| v.map(|v| v - base)).collect();
        let lv: Vec<Option<f64>> = zr.iter().map(|r| r.as_ref().and_then(|r| r.lvl)).collect();
        // OBV 도 받은 첫 봉부터 누적 → 보이는 행과 같은 봉에서 차이(= 보이는 첫 봉 앞 누적)를 뺀다 · 축 = obv_line 과 같은 축(0 포함)
        let ob = rows.iter().enumerate().find_map(|(j, r)| Some(zr.get(s0 + j)?.as_ref()?.obv - r.as_ref()?.obv)).unwrap_or(0.0);
        let obv: Vec<Option<f64>> = zr.iter().map(|r| r.as_ref().map(|r| r.obv - ob)).collect();
        let (olo, ohi) = rows.iter().flatten().fold((0f64, 0f64), |m, r| (m.0.min(r.obv), m.1.max(r.obv)));
        let yo = |v: f64| y0 + 2.0 + (ohi - v) / (ohi - olo).max(1e-9) * (lh - 4.0);
        let fx = |i: usize| g.ml + (i as f64 - s0 as f64 + g.x0b) * g.slot + g.bw / 2.0; // = cx(i − s0)
        let (lo, hi) = rows.iter().flatten().filter_map(|r| r.lvl).fold((f64::INFINITY, f64::NEG_INFINITY), |m, v| (m.0.min(v), m.1.max(v))); // oi_line 과 같은 축
        let ya = |v: f64| y0 + 3.0 + (hi - v) / (hi - lo).max(1e-9) * (lh - 6.0);
        for (v, c, y) in [(&cvd, Col::Ink, &yd as &dyn Fn(f64) -> f64), (&obv, Col::Turnover, &yo), (&lv, Col::Amber, &ya)] {
            let k = crate::zz::lane_thr(v, zk, crate::zz::LANE_N); // 봉마다 지난 하루 원래 값의 봉 평균 변동 -- 평균 낸 값으로 재면 문턱도 같이 줄어 평균이 꼭지를 못 줄인다
            let s = crate::zz::smooth(v, h as usize);
            fg.extend(crate::zz::lines(v, &s, h as usize, |i, _| k[i], |i, x| [fx(i), y(x)], c, 1.8, l));
        }
    }
    // 11215-11216 범례(svg 10px · 두 tspan -- 겹 빈칸은 하나로 접힌다)
    let (lx, ly) = (g.ml + 4.0, top + 9.0);
    let t1: &str = &match zz { Some([p, k, h]) => format!("▮ 지그재그 (가격 {p}%·ATR · 레인 = 지난 하루 봉 평균 변동 ×{k} · {h}봉 평균 · 곡선 · 점선 = 미확정)"), None if g.cw < 560.0 => "▮ CVD 캔들".into(), None => "▮ CVD 캔들 (창 시작부터 누적 · 꽉 참 = OI↑ 신규 · 테두리 = OI↓ 정리 · 띠 = 거래대금 상위 15% 봉)".into() }; // 좁은 플롯(휴대폰 세로)은 풀이를 뺀다
    svg.push(Prim::Text { x: lx, y: ly, s: t1.into(), size: 10.0, wt: 400, c: Col::Muted, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No });
    svg.push(Prim::Text { x: lx + measure(t1, 10.0, 400), y: ly, s: obv_tag.into(), size: 10.0, wt: 400, c: Col::Turnover, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No });
    if !oi_tag.is_empty() { svg.push(Prim::Text { x: lx + measure(t1, 10.0, 400) + measure(obv_tag, 10.0, 400), y: ly, s: oi_tag.into(), size: 10.0, wt: 700, c: Col::Amber, a: 1.0, anchor: Anchor::Start, halo: false, clip: Clip::No }); }
    (fg, svg)
}

/// 끊긴 줄 조각(값 없는 봉에서 끊는다)
fn runs(v: impl Iterator<Item = Option<[f64; 2]>>) -> Vec<Vec<[f64; 2]>> {
    let mut out: Vec<Vec<[f64; 2]>> = vec![];
    let mut open = false;
    for p in v { match p { None => open = false, Some(p) => { if !open { out.push(vec![]); open = true; } out.last_mut().unwrap().push(p); } } }
    out
}

/// 겹친 OI 선(12-01 사용자 시안 A): OI 수준(바이낸스+OKX) · 제 축(보이는 최저~최고) · 끝 값 = 창 시작 대비 % · 수준 없는 봉에서 끊음 -- 범례 꼬리 글(없으면 "")
fn oi_line(g: &Geo, rows: &[Option<Row>], cx: &dyn Fn(usize) -> f64, y0: f64, lh: f64, fg: &mut Vec<Prim>, svg: &mut Vec<Prim>) -> &'static str {
    let lv: Vec<Option<f64>> = rows.iter().map(|r| r.as_ref().and_then(|r| r.lvl)).collect();
    let (lo, hi) = lv.iter().flatten().fold((f64::INFINITY, f64::NEG_INFINITY), |m, v| (m.0.min(*v), m.1.max(*v)));
    if !lo.is_finite() { return ""; }
    let sp = (hi - lo).max(1e-9);
    let ya = |v: f64| y0 + 3.0 + (hi - v) / sp * (lh - 6.0);
    for pts in runs(lv.iter().enumerate().map(|(i, v)| v.map(|v| [cx(i), ya(v)]))) {
        fg.push(if pts.len() > 1 { Prim::Line { pts, c: Col::Amber, a: 0.95, lw: 1.6, dash: None, clip: Clip::Lane } } else { Prim::Rect { x: pts[0][0] - 1.0, y: pts[0][1] - 1.0, w: 2.0, h: 2.0, c: Col::Amber, a: 0.95, rx: 0.0, clip: Clip::Lane } });
    }
    let first = lv.iter().flatten().next().copied().unwrap_or(lo);
    if let Some(v) = lv.iter().rev().find_map(|v| *v) {
        let y = ya(v);
        svg.push(Prim::Text { x: g.ml + g.cw - 4.0, y: if y < y0 + 14.0 { y + 13.0 } else { y - 5.0 }, s: format!("OI {:+.2}%", (v / first - 1.0) * 100.0), size: 11.0, wt: 700, c: Col::Amber, a: 1.0, anchor: Anchor::End, halo: true, clip: Clip::No });
    }
    " ─ OI 수준(제 축 · 끝 = 창 시작 대비)"
}

/// OBV 선(거래대금 색 · 제 축 = 보이는 최저~최고 · 0 수준 점선 · 끝 값 = 창 시작부터 순거래량) -- 범례 글
fn obv_line(g: &Geo, rows: &[Option<Row>], cx: &dyn Fn(usize) -> f64, (y0, lh): (f64, f64), fg: &mut Vec<Prim>, svg: &mut Vec<Prim>) -> &'static str {
    let v: Vec<Option<f64>> = rows.iter().map(|r| r.as_ref().map(|r| r.obv)).collect();
    let (lo, hi) = v.iter().flatten().fold((0f64, 0f64), |m, v| (m.0.min(*v), m.1.max(*v))); // 0 을 늘 넣는다(창 시작 수준)
    let sp = (hi - lo).max(1e-9);
    let y = |x: f64| y0 + 2.0 + (hi - x) / sp * (lh - 4.0);
    fg.push(Prim::Rect { x: g.ml, y: y(0.0) - 0.5, w: g.cw, h: 1.0, c: Col::Turnover, a: 0.35, rx: 0.0, clip: Clip::Lane });
    for pts in runs(v.iter().enumerate().map(|(i, x)| x.map(|x| [cx(i), y(x)]))) {
        if pts.len() > 1 { fg.push(Prim::Line { pts, c: Col::Turnover, a: 0.95, lw: 1.8, dash: None, clip: Clip::Lane }); }
    }
    if let Some(x) = v.iter().rev().find_map(|x| *x) {
        let yy = y(x);
        let s = format!("OBV {}{}", if x >= 0.0 { "+" } else { "−" }, crate::fp::tnum(&if x.abs() >= 1000.0 { format!("{:.1}k", x.abs() / 1000.0) } else { format!("{:.0}", x.abs()) }));
        svg.push(Prim::Text { x: g.ml + g.cw - 4.0, y: if yy < y0 + 14.0 { yy + 13.0 } else { yy - 5.0 }, s, size: 11.0, wt: 700, c: Col::Turnover, a: 1.0, anchor: Anchor::End, halo: true, clip: Clip::No });
    }
    " ─ OBV(창 시작부터 · 종가↑ +거래량 · ↓ −)"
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

#[cfg(test)]
mod t {
    use super::*;
    /// 겹친 OI 선: 수준 없는 봉에서 끊는다(2점 선 + 1점 사각형) · 끝 값 = 창 시작 대비 % · 수준이 하나도 없으면 아무것도 안 그림
    /// 12-09 합친 안: 거래대금 상위 15% 봉만 띠(20봉 → 3개) · 이름표는 겹치면 뺀다 · 정리(OI↓) 봉 몸통 = 바탕 + 테두리 · 색 줄 없음
    #[test]
    fn big_bar_bands_and_hollow_closing() {
        let g = Geo { w: 400.0, h: 300.0, ml: 0.0, mr: 0.0, mt: 0.0, mb: 0.0, cw: 400.0, ch: 300.0, plot_bottom: 300.0, quad_y: 100.0, lane_top: 92.0, y_min: 0.0, y_max: 1.0, y_span: 1.0,
            slot: 20.0, x0b: 0.0, bw: 14.0, row_size: 1.0, off: 0.0, row_px: 3.0, current: 0.0, draw_cells: false, trade_x0: 0.0, trade_w: 0.0, dt_w: 0.0, c_tpo: 0.0, c_del: 0.0, t_anc: 0.0, x_rr: 400.0 };
        // 거래대금 1..20 · 짝수 봉 = OI↓(정리) · 큰 셋 = 17·18·19 번(붙어 있어 이름표는 하나만 들어갈 폭)
        let rows: Vec<Option<Row>> = (0..20).map(|i| Some(Row { turn: (i + 1) as f64, delta: if i % 3 == 0 { -1.0 } else { 1.0 }, dhl: None, oi: Some(if i % 2 == 0 { -1.0 } else { 1.0 }), lvl: None, obv: 0.0 })).collect();
        let m = |s: &str, size: f64, _: u16| s.chars().count() as f64 * size * 0.6;
        let (fg, svg) = draw(&g, &rows, (&[], 0), &m);
        let bands = fg.iter().filter(|p| matches!(p, Prim::Rect { a, .. } if *a == 0.08)).count();
        assert_eq!(bands, 3, "상위 15% = 3봉");
        let labs: Vec<&Prim> = svg.iter().filter(|p| matches!(p, Prim::Text { size, wt, .. } if *size == 11.0 && *wt == 700)).collect();
        assert!(!labs.is_empty() && labs.len() < 3, "붙은 큰 봉은 이름표가 겹치지 않게 일부만: {}", labs.len());
        let hollow = fg.iter().filter(|p| matches!(p, Prim::Rect { c: Col::ChartBg, a, .. } if *a == 1.0)).count();
        assert_eq!(hollow, 10 + 1, "정리 10봉 몸통 + 레인 바탕 1");
        assert!(!fg.iter().any(|p| matches!(p, Prim::Rect { y, h, .. } if *y == g.quad_y && *h == 22.0)), "색 줄 없음");
    }

    #[test]
    fn oi_line_breaks_and_tags() {
        let g = Geo { w: 400.0, h: 300.0, ml: 0.0, mr: 0.0, mt: 0.0, mb: 0.0, cw: 400.0, ch: 200.0, plot_bottom: 300.0, quad_y: 200.0, lane_top: 200.0, y_min: 0.0, y_max: 1.0, y_span: 1.0,
            slot: 10.0, x0b: 0.0, bw: 6.0, row_size: 1.0, off: 0.0, row_px: 3.0, current: 0.0, draw_cells: false, trade_x0: 0.0, trade_w: 0.0, dt_w: 0.0, c_tpo: 0.0, c_del: 0.0, t_anc: 0.0, x_rr: 400.0 };
        let r = |lvl: Option<f64>| Some(Row { turn: 1.0, delta: 1.0, dhl: None, oi: Some(0.0), lvl, obv: 0.0 });
        let cx = |i: usize| i as f64 * 10.0;
        let (mut fg, mut svg) = (vec![], vec![]);
        let tag = oi_line(&g, &[r(Some(100.0)), r(Some(101.0)), r(None), r(Some(102.0))], &cx, 0.0, 100.0, &mut fg, &mut svg);
        assert!(!tag.is_empty());
        assert!(matches!(&fg[0], Prim::Line { pts, .. } if pts.len() == 2) && matches!(fg[1], Prim::Rect { .. }) && fg.len() == 2, "끊긴 두 조각");
        assert!(matches!(&svg[0], Prim::Text { s, .. } if s == "OI +2.00%"), "끝 값");
        let (mut fg, mut svg) = (vec![], vec![]);
        assert_eq!(oi_line(&g, &[r(None), r(None)], &cx, 0.0, 100.0, &mut fg, &mut svg), "");
        assert!(fg.is_empty() && svg.is_empty());
    }

    /// OBV: 종가 오르면 +거래량 · 내리면 − · 같으면 그대로 · 보이는 첫 봉 = 0 · 끝 값 글
    #[test]
    fn obv_accumulates_and_tags() {
        let c = |t: i64, close: f64, volume: f64| Candle { time: t, close, volume, ..Default::default() };
        let cs = [c(1, 10.0, 5.0), c(2, 11.0, 3.0), c(3, 11.0, 7.0), c(4, 9.0, 2000.0)];
        let lv: Vec<Vec<f64>> = vec![];
        let by_t: HashMap<i64, (&Vec<Vec<f64>>, Option<[f64; 3]>)> = cs.iter().map(|c| (c.time, (&lv, None))).collect();
        let obv: Vec<f64> = rows(&by_t, &HashMap::new(), &cs).into_iter().map(|r| r.unwrap().obv).collect();
        assert_eq!(obv, vec![0.0, 3.0, 3.0, -1997.0]);
        let g = Geo { w: 400.0, h: 300.0, ml: 0.0, mr: 0.0, mt: 0.0, mb: 0.0, cw: 400.0, ch: 200.0, plot_bottom: 300.0, quad_y: 200.0, lane_top: 200.0, y_min: 0.0, y_max: 1.0, y_span: 1.0,
            slot: 10.0, x0b: 0.0, bw: 6.0, row_size: 1.0, off: 0.0, row_px: 3.0, current: 0.0, draw_cells: false, trade_x0: 0.0, trade_w: 0.0, dt_w: 0.0, c_tpo: 0.0, c_del: 0.0, t_anc: 0.0, x_rr: 400.0 };
        let rs: Vec<Option<Row>> = obv.iter().map(|&obv| Some(Row { turn: 1.0, delta: 1.0, dhl: None, oi: None, lvl: None, obv })).collect();
        let (mut fg, mut svg) = (vec![], vec![]);
        assert!(!obv_line(&g, &rs, &|i| i as f64 * 10.0, (0.0, 100.0), &mut fg, &mut svg).is_empty());
        assert!(matches!(&svg[0], Prim::Text { s, .. } if *s == format!("OBV −{}", crate::fp::tnum("2.0k"))), "{svg:?}");
    }
    /// 12-14 «OBV 도 지그재그»: 지그재그 켜면 OBV 선(흐림) 위에 진한 OBV 지그재그 · 받은 봉 전체 누적을 보이는 첫 봉 수준으로 옮겨 레인 축 안에 놓인다(옮기지 않으면 +100 이라 축 밖)
    #[test]
    fn obv_zigzag_on_lane_axis() {
        let g = Geo { w: 400.0, h: 300.0, ml: 0.0, mr: 0.0, mt: 0.0, mb: 0.0, cw: 400.0, ch: 300.0, plot_bottom: 300.0, quad_y: 100.0, lane_top: 92.0, y_min: 0.0, y_max: 1.0, y_span: 1.0,
            slot: 10.0, x0b: 0.0, bw: 6.0, row_size: 1.0, off: 0.0, row_px: 3.0, current: 0.0, draw_cells: false, trade_x0: 0.0, trade_w: 0.0, dt_w: 0.0, c_tpo: 0.0, c_del: 0.0, t_anc: 0.0, x_rr: 400.0 };
        let row = |obv: f64| Some(Row { turn: 1.0, delta: 0.0, dhl: None, oi: None, lvl: None, obv });
        let full: Vec<Option<Row>> = (0..30).map(|i| row(100.0 + if i % 4 < 2 { 0.0 } else { 10.0 })).collect(); // 받은 봉 전체 = 100 위에서 0·10 물결
        let vis: Vec<Option<Row>> = full[10..].iter().map(|r| row(r.as_ref().unwrap().obv - 100.0)).collect(); // 보이는 첫 봉 = 0 기준
        let m = |s: &str, size: f64, _: u16| s.chars().count() as f64 * size * 0.6;
        crate::zz::set(Some([1.0, 1.0, 1.0]));
        let (fg, _) = draw(&g, &vis, (&full, 10), &m);
        crate::zz::set(None);
        let zz: Vec<_> = fg.iter().filter_map(|p| match p { Prim::Line { c: Col::Turnover, a, pts, .. } if *a > 0.5 => Some(pts), _ => None }).collect();
        assert!(!zz.is_empty(), "OBV 지그재그 없음");
        assert!(zz.iter().all(|pts| pts.iter().all(|p| (100.0..=300.0).contains(&p[1]))), "축 밖: {zz:?}");
        assert!(fg.iter().any(|p| matches!(p, Prim::Line { c: Col::Turnover, a, .. } if *a < 0.5)), "원래 OBV 선은 흐리게");
    }
}
