//! 풋프린트 오른쪽 기둥 «청산»(app.js renderCandleSvg 9423-9479 청산 기둥 + liq_tab.js fpLiqCurve 403-441 + 호버 11058-11072) -- **원본과 자리만 다름**:
//!   원본 = 기둥 맨 왼쪽 칸(colX0 = tradeX0 + 4 · colW = LIQ_C) · 여기 = 옛 TPO 칸(colX0 = c_tpo · colW = dt_w -- 2026-11-29 사용자 «TPO 를 없애고 그 자리에 청산»).
//!   그리는 식·값은 원본 그대로(compare/liqcol_js.mjs 가 원본 함수를 colX0·colW 만 바꿔 돌린 정답지와 1e-6).
//! 자료 = 같은 출처·주기: 1일 /api/liquidation-map(30초) · 7·30일 /api/liquidation-map/tiers?days=(60초) · /api/liq-tab(10분 · 실측 탄력 beta) ·
//!   /api/market-context(1초 · 호가 sweep · HL 고래 · mid) · 지나간 칸 = 지도 뒤 5분봉 고저 + 허브 가격(liq.rs live_tp).
//! 기간 단추(1d·7d·30d · win_btns): 원본 자리 그대로(체결 기둥 왼쪽 위 -- 기둥은 오른쪽으로 옮겼어도 단추는 원본 화면과 같은 곳) · ponytail: 고른 기간을 안 기억(원본 localStorage liqDays) -- 새로 열면 1일.
use crate::fp::{Anchor, Clip, Col, Geo, Prim};
use crate::liq::{self, Map, Tp, round, usd};
use serde_json::Value;

const F4: usize = 400;
const LEV: [Col; 4] = [Col::Lev10, Col::Lev25, Col::Lev50, Col::Amber];
pub const DAYS: [u32; 3] = [1, 7, 30];
thread_local! { static WIN: std::cell::Cell<u32> = const { std::cell::Cell::new(1) }; }
/// 막대 기간(app.js fpLiqWin · 기본 1일)
pub fn win() -> u32 { WIN.with(|w| w.get()) }
pub fn set_win(d: u32) { WIN.with(|w| w.set(d)); }
// 12-05 사용자 «구간분석 옆에 청산맵 켜고 끄는 그림 단추»: 끄면 청산맵(밀도 층·가격축 자)만 안 그린다 -- 청산 프로파일 기둥·기간 단추는 그대로(12-05 사용자 «청산 프로파일까지는 제거하지 말고») · 12-07 펜 메모 «디폴트 값을 청산맵 끄기로» = 새로 열면 끔 · ponytail: 안 기억 -- 기억하려면 localStorage
thread_local! { static SHOW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
pub fn shown() -> bool { SHOW.with(|s| s.get()) }
pub fn set_shown(v: bool) { SHOW.with(|s| s.set(v)); }
/// 기간 단추 [1d][7d][30d](app.js fpColTogEl · placeFpColTog 9316 · styles.css 2593-2603 .fp-col-tog · 원본 1920 실측 1029·176 26/28/35×15):
///   오른쪽 끝 = colX0 − 2(원본 청산 기둥 왼쪽 = trade_x0 + 4) − 빈 «SLTP» 묶음 앞 간격 6 · 위 = mt − 16 · 높이 15 · 사이 2 · 안쪽 6 · 테 1 · 반지름 4 ·
///   글 10px · 고른 것 = 800 on-fill · muted 바탕 / 나머지 = 600 muted · 차트 바탕 + 선 테. 반환 (그리기, 누르기 상자 [x, y, w, h] · 날)
pub fn win_btns(g: &Geo, measure: &dyn Fn(&str, f64, u16) -> f64) -> (Vec<Prim>, Vec<([f64; 4], u32)>) {
    let cur = win();
    let lab = |d: u32| format!("{d}d");
    let ws: Vec<f64> = DAYS.iter().map(|&d| measure(&lab(d), 10.0, if d == cur { 800 } else { 600 }) + 14.0).collect();
    // 12-03 펜 메모 «청산 데이터 구분 단추 자리가 안 맞다 → 청산 프로파일 쪽으로»: 기둥이 왼쪽(시안 B)이면 기둥 머리 줄에 «청산 [1d][7d][30d]»
    //   (처음엔 머리 위 줄(mt − 32)에 뒀다가 전체화면 왼쪽 위 떠 있는 도구 줄(ETH ▾)과 겹쳤다 -- 12-03 저녁 펜 메모) · «청산» 머리 글은 profile.rs 대신 여기서
    let (mut v, mut hits) = (vec![], vec![]);
    let (y, mut x) = match g.cols_left() {
        Some((x0, _)) => {
            v.push(Prim::Text { x: x0, y: g.mt - 4.0, s: "청산".into(), size: 9.0, wt: 700, c: Col::Muted, a: 1.0, anchor: Anchor::Start, halo: true, clip: Clip::No });
            (g.mt - 16.0, x0 + measure("청산", 9.0, 700) + 5.0)
        }
        None => (g.mt - 16.0, g.trade_x0 + 4.0 - 2.0 - 6.0 - ws.iter().sum::<f64>() - 4.0),
    };
    for (k, &d) in DAYS.iter().enumerate() {
        let (w, on) = (ws[k], d == cur);
        v.push(Prim::Rect { x, y, w, h: 15.0, c: if on { Col::Muted } else { Col::ChartBg }, a: 1.0, rx: 4.0, clip: Clip::No });
        if !on { v.push(Prim::StrokeRect { x: x + 0.5, y: y + 0.5, w: w - 1.0, h: 14.0, c: Col::Line, a: 1.0, lw: 1.0, clip: Clip::No }); }
        v.push(Prim::Text { x: x + w / 2.0, y: y + 7.5 + 3.6, s: lab(d), size: 10.0, wt: if on { 800 } else { 600 }, c: if on { Col::OnFill } else { Col::Muted }, a: 1.0, anchor: Anchor::Middle, halo: false, clip: Clip::No });
        hits.push(([x, y, w, 15.0], d));
        x += w + 2.0;
    }
    (v, hits)
}

/// 기둥 칸: 왼쪽 끝 · 폭(app.js colX0·colW) -- 자리만 옛 TPO 칸
pub fn col(g: &Geo) -> (f64, f64) { (g.c_tpo, g.dt_w) }

/// 그릴 때 받는 것(원본 전역): tp = fpLiqColTp(win) · maps = mapOf(1·7·30) · p = liq_tab.js price() · beta = S.data.beta(dn, up) · mc = latestMarketCtx(같은 코인)
pub struct In<'a> { pub tp: Option<&'a Tp>, pub maps: [Option<&'a Map>; 3], pub p: f64, pub beta: Option<(f64, f64)>, pub mc: Option<&'a Value>, pub win: u32 }

/// 호버(liqInfo): 행 → 배수 구간별 값 · 이름 · 단위 · 곡선 자료
pub struct Info { pub rows: Vec<(i64, Vec<f64>)>, pub names: Vec<String>, pub share: bool, pub x0: f64, pub x1: f64, pub win: u32, pub curve: Option<Curve> }
pub struct Curve { p: f64, n: [Option<[Vec<f64>; 2]>; 3], beta: Option<(f64, f64)> }

/// liq_tab.js price(): 허브 → 시장 맥락 mid → liq-tab 가격
pub fn price(live: f64, mc: Option<&Value>, tab: Option<&Value>) -> f64 {
    if live > 0.0 { return live; }
    let mid = mc.and_then(|m| m["mid"].as_f64()).unwrap_or(0.0);
    if mid > 0.0 { mid } else { liq::price(0.0, tab) }
}

/// 청산 기둥 막대 값 글(fu)
fn fu(share: bool, v: f64) -> String {
    if share { format!("{}%", crate::data::to_fixed(v * 100.0, if v >= 0.1 { 0 } else { 1 })) }
    else if v >= 1e9 { format!("${}B", crate::data::to_fixed(v / 1e9, 2)) } else { crate::hover::usd(v) }
}

/// 9427-9479: (그리기, 호버) -- cur = 차트 currentPrice
pub fn draw(g: &Geo, i: &In, cur: f64) -> (Vec<Prim>, Option<Info>) {
    let (x0, cw) = col(g);
    let (anchor, lw) = (x0 + cw + 4.0, cw - 10.0);
    let (top, bot, rs) = (g.mt, g.plot_bottom, g.row_size);
    let (y_min, y_max) = (g.y_min, g.y_max);
    let mut v = vec![];
    let rect = |x: f64, y: f64, w: f64, h: f64, c: Col, a: f64| Prim::Rect { x, y, w: w.max(0.0), h: h.max(1.0), c, a, rx: 0.0, clip: Clip::No };
    let mut rows: Option<Vec<(i64, Vec<f64>)>> = None;
    let (mut names, mut share) = (vec![], false);
    if let Some(tp) = i.tp.filter(|t| !t.tiers.is_empty() && cur > 0.0) {
        let (bw, nt) = (tp.bw, tp.tiers.len());
        (names, share) = (tp.names.clone(), tp.share);
        let mut r: Vec<(i64, Vec<f64>)> = vec![];
        for (ti, t) in tp.tiers.iter().enumerate() {
            for (j, &val) in t.iter().enumerate() {
                let p0 = (tp.lo as f64 + j as f64 - 0.5) * bw;
                let p1 = p0 + bw;
                if !(val > 0.0) || p1 <= y_min - rs || p0 >= y_max + rs { continue; }
                let mut k = g.row_of(p0);
                while g.row_lo(k) < p1 {
                    let ov = p1.min(g.row_lo(k + 1)) - p0.max(g.row_lo(k));
                    if ov > 0.0 {
                        let ix = match r.iter().position(|q| q.0 == k) { Some(ix) => ix, None => { r.push((k, vec![0.0; nt])); r.len() - 1 } };
                        r[ix].1[ti] += val * ov / bw;
                    }
                    k += 1;
                }
            }
        }
        r.retain(|(k, _)| !(g.row_lo(k + 1) <= y_min || g.row_lo(*k) >= y_max));
        let (mut mx, mut top_up, mut top_dn): (f64, Option<(i64, f64)>, Option<(i64, f64)>) = (0.0, None, None);
        for (k, a) in &r {
            let q: f64 = a.iter().sum();
            let up = g.row_lo(*k) + rs / 2.0 > cur;
            if q > mx { mx = q; }
            if up && top_up.is_none_or(|t| q > t.1) { top_up = Some((*k, q)); }
            if !up && top_dn.is_none_or(|t| q > t.1) { top_dn = Some((*k, q)); }
        }
        for (k, a) in &r {
            let y_t = top.max(g.y_at(g.row_lo(k + 1)));
            let y_b = bot.min(g.y_at(g.row_lo(*k)));
            if y_b - y_t < 1.0 || !(mx > 0.0) { continue; }
            let mut c = 0.0;
            for (ti, &val) in a.iter().enumerate() {
                let wd = lw * val / mx;
                if wd > 0.0 { v.push(rect(anchor - c - wd, y_t + 0.5, wd, y_b - y_t - 1.0, LEV[ti.min(3)], 0.9)); c += wd; }
            }
            if top_up.is_some_and(|t| t.0 == *k) || top_dn.is_some_and(|t| t.0 == *k) {
                v.push(Prim::StrokeRect { x: anchor - c, y: y_t + 0.5, w: c.max(0.0), h: (y_b - y_t - 1.0).max(1.0), c: Col::Ink, a: 1.0, lw: 1.2, clip: Clip::No });
            }
        }
        rows = Some(r);
    }
    let curve = curve(g, i, x0, anchor, &mut v);
    let info = if rows.is_some() || curve.is_some() { Some(Info { rows: rows.unwrap_or_default(), names, share, x0, x1: anchor, win: i.win, curve }) } else {
        v.push(Prim::Text { x: anchor - 4.0, y: top + 14.0, s: "청산맵 불러오는 중…".into(), size: 10.0, wt: 700, c: Col::Muted, a: 1.0, anchor: Anchor::End, halo: false, clip: Clip::No });
        None
    };
    v.push(Prim::Line { pts: vec![[anchor + 1.0, top], [anchor + 1.0, bot]], c: Col::SoftLine, a: 1.0, lw: 1.0, dash: None, clip: Clip::No });
    (v, info)
}

/// toFixed(1) 좌표(svg path 글자 그대로)
fn f1(x: f64) -> f64 { liq::f1(x) }

/// fpLiqCurve(x0, x1, top, bot, yAt, yMin, yMax, win) 403-441 -- 그림은 v 에 · 돌려주는 것 = hit 자료
fn curve(g: &Geo, i: &In, x0: f64, x1: f64, v: &mut Vec<Prim>) -> Option<Curve> {
    let (p, m) = (i.p, &i.maps);
    let mut mx = 0f64;
    for q in m.iter().flatten() { mx = mx.max(q.dn[F4]).max(q.up[F4]); }
    if !(p > 0.0) || !(mx > 0.0) { return None; }
    let (top, bot, y_min, y_max) = (g.mt, g.plot_bottom, g.y_min, g.y_max);
    let hi = 10f64.powf(mx.log10().ceil());
    let lo = hi / 1e4;
    let (l, w) = (x0 + 2.0, x1 - x0 - 8.0);
    let xf = |val: f64| x1 - w * (val.max(lo) / lo).log10() / 4.0;
    let yf = |q: f64| top.max(bot.min(g.y_at(q)));
    let in_view = |q: f64| q >= y_min && q <= y_max;
    let ax = |x: f64, y: f64, s: String, anchor: Anchor, t: bool| Prim::Mono { x, y, s, size: 10.0, wt: if t { 700 } else { 500 }, c: if t { Col::Text } else { Col::Muted }, a: 1.0, anchor, halo: true, clip: Clip::No };
    for val in [lo, lo * 100.0, hi] { v.push(Prim::Line { pts: vec![[xf(val), top], [xf(val), bot]], c: Col::SoftLine, a: 1.0, lw: 1.0, dash: None, clip: Clip::No }); }
    v.push(ax(l, top + 10.0, usd(hi), Anchor::Start, false));
    if w >= 60.0 { v.push(ax(x1 - 2.0, top + 10.0, usd(lo), Anchor::End, false)); }
    for (k, lw, dash) in [(2, 1.2, true), (1, 1.4, false), (0, 2.2, false)] {
        let Some(mk) = m[k] else { continue };
        for (s, c) in [(-1.0, Col::Bad), (1.0, Col::Good)] {
            let mut a: Vec<[f64; 2]> = vec![];
            for n in 1..=F4 {
                let dd = s * n as f64 / 10.0;
                let q = p * (1.0 + dd / 100.0);
                if if s > 0.0 { q < y_min } else { q > y_max } { continue; }
                a.push([xf(cum(mk, dd)), yf(q)]);
                if !in_view(q) { break; }
            }
            while a.len() > 1 && a[1][0] >= x1 { a.remove(0); }
            if a.len() > 1 {
                let pts: Vec<[f64; 2]> = a.iter().map(|q| [f1(q[0]), f1(q[1])]).collect();
                v.push(if dash { Prim::Dashed { pts, c, a: 1.0, lw, on: 3.0, off: 3.0, clip: Clip::No } } else { Prim::Line { pts, c, a: 1.0, lw, dash: None, clip: Clip::No } });
            }
        }
    }
    let k0 = DAYS.iter().position(|&d| d == i.win).filter(|&ix| m[ix].is_some()).or_else(|| (0..3).find(|&ix| m[ix].is_some())).unwrap();
    let (b_dn, b_up) = (i.beta.map(|b| b.0), i.beta.map(|b| b.1));
    for (s, b, span, y3, y4, arrow) in [(-1.0, b_dn, (1.0 - y_min / p) * 100.0, bot - 16.0, bot - 5.0, "↓"), (1.0, b_up, (y_max / p - 1.0) * 100.0, top + 34.0, top + 22.0, "↑")] {
        if !(span > 0.0) { continue; }
        v.push(ax(l, y4, format!("{arrow} {}일 {}", DAYS[k0], usd(cum(m[k0].unwrap(), s * span.min(F4 as f64 / 10.0)))), Anchor::Start, true));
        let Some(b) = b.filter(|b| *b != 0.0 && !b.is_nan()) else { continue };
        if span > 0.5 {
            let pts = vec![[f1(xf(b * 0.5)), f1(yf(p * (1.0 + s * 0.005)))], [f1(xf(b * span)), f1(yf(p * (1.0 + s * span / 100.0)))]];
            v.push(Prim::Line { pts, c: Col::Accent, a: 1.0, lw: 1.8, dash: None, clip: Clip::No });
        }
        v.push(ax(l, y3, format!("1%당 {}", usd(b)), Anchor::Start, false));
    }
    let mc = i.mc;
    let num = |x: &Value| x.as_f64().unwrap_or(f64::NAN);
    if let Some(bk) = mc.map(|c| &c["book"]).filter(|b| b["sweep"].is_object() && b["bps"].is_array()) {
        for (j, bp) in bk["bps"].as_array().unwrap().iter().enumerate() {
            for (s, side) in [(-1.0, "bid"), (1.0, "ask")] {
                let q = p * (1.0 + s * num(bp) / 1e4);
                let (x, y) = (xf(num(&bk["sweep"][side][j]) * p), yf(q));
                if in_view(q) { v.push(Prim::Diamond { x, y, r: 2.5, c: Col::Amber, edge: Col::ChartBg }); }
            }
        }
    }
    if let Some(hl) = mc.map(|c| &c["hl_liq"]).filter(|h| h.is_object()) {
        for l in hl["below"].as_array().into_iter().flatten().chain(hl["above"].as_array().into_iter().flatten()) {
            if in_view(num(&l["px"])) { v.push(Prim::Ring { x: xf(num(&l["usd"])), y: yf(num(&l["px"])), r: 3.5, c: Col::Accent, lw: 1.3, clip: Clip::No }); }
        }
    }
    Some(Curve { p, n: [0, 1, 2].map(|k| m[k].map(|q| [q.dn.clone(), q.up.clone()])), beta: i.beta })
}

fn cum(m: &Map, d: f64) -> f64 { liq::cum_at(m, d) }
fn cum_n(n: &[Vec<f64>; 2], d: f64) -> f64 { let ix = 1000usize.min(round(d.abs() / 0.1) as usize); if d < 0.0 { n[0][ix] } else { n[1][ix] } }

/// 11059-11071 청산 기둥 위 툴팁 줄(빈 = 숨김) -- (글, 색, 굵기) 줄들
pub fn tip(f: &Info, price_at: f64, g: &Geo, cur: f64, dp: usize) -> Vec<Vec<(String, Option<(Col, f64)>, u16)>> {
    use crate::data::to_fixed;
    let k = ((price_at + g.off) / g.row_size).floor() as i64;
    let a = f.rows.iter().find(|r| r.0 == k).map(|r| &r.1);
    let q: f64 = a.map_or(0.0, |a| a.iter().sum());
    let mut out: Vec<Vec<(String, Option<(Col, f64)>, u16)>> = vec![];
    let w = |s: String| (s, None, 400);
    if q > 0.0 {
        let lo = k as f64 * g.row_size - g.off;
        let hi = lo + g.row_size;
        let up = (lo + hi) / 2.0 > cur;
        let d = dp.max(format!("{}", g.off).split('.').nth(1).map_or(0, str::len));
        out.push(vec![(format!("{} 청산 {}", if up { "숏" } else { "롱" }, fu(f.share, q)), Some((if up { Col::Good } else { Col::Bad }, 1.0)), 700),
                      w(format!(" · {}–{} · 지도 {}일 막대", to_fixed(lo, d), to_fixed(hi, d), f.win))]);
        out.push(vec![w(a.unwrap().iter().enumerate().map(|(ix, val)| format!("{}배 {}", f.names.get(ix).map_or("", |s| s.as_str()), fu(f.share, *val))).collect::<Vec<_>>().join(" · "))]);
    }
    if let Some(c) = &f.curve {
        let dd = round((price_at / c.p - 1.0) * 1000.0) / 10.0;
        if dd != 0.0 && dd.abs() <= F4 as f64 / 10.0 {
            let val = |ix: usize| c.n[ix].as_ref().map_or("—".into(), |n| usd(cum_n(n, dd)));
            out.push(vec![w(format!("{} · {}{}%까지 누적 청산", liq::px(price_at), if dd >= 0.0 { "+" } else { "−" }, to_fixed(dd.abs(), 1)))]);
            out.push(vec![w(format!("지도 1일 {} · 7일 {} · 30일 {}", val(0), val(1), val(2)))]);
            if let Some(b) = c.beta { out.push(vec![w(format!("실측 탄력으로는 {}", usd((if dd < 0.0 { b.0 } else { b.1 }) * dd.abs())))]); }
            let dim = |s: &str| vec![(s.to_string(), Some((Col::White, 0.7)), 400)];
            out.push(dim("굵은 선 1일 · 가는 선 7일 · 점선 30일 · 흰 선 실측 탄력 · 마름모 호가 · 원 HL 고래"));
            out.push(dim("추정 지도(세 거래소 OI×2 눈금) · 절대액 아님 · 지도로만"));
        }
    }
    out
}

// ── 청산 밀도 층 + 가격축 자(1일 지도 heatmap_history) ──
/// liquidationDensityHistory(app.js 8484) + renderCandleSvg 9035-9060 의 자료 몫: 스냅숏(시각순 · ms, 칸 [가격, 무게%]) · 칸 폭 · clip(양수 무게 90 분위) · 가격 합집합(처음 나온 차례)
pub struct Dens { snaps: Vec<(f64, Vec<(f64, f64)>)>, bw: f64, clip: f64, union: Vec<f64> }
/// 지도 응답 → 밀도 자료(warmed_up · bin_width 없으면 None = 층 없음)
fn dens_of(map: &Value) -> Option<Dens> {
    let bw = map["bin_width"].as_f64().filter(|&b| b != 0.0)?;
    if !map["warmed_up"].as_bool().unwrap_or(false) { return None; }
    let mut snaps: Vec<(f64, Vec<(f64, f64)>)> = map["heatmap_history"].as_array()?.iter().map(|s| (
        s["ts_utc"].as_str().and_then(crate::data::iso_ms).unwrap_or(f64::NAN),
        s["bins"].as_array().map_or(vec![], |b| b.iter().map(|b| (b["price"].as_f64().unwrap_or(f64::NAN), b["weight_pct"].as_f64().unwrap_or(0.0))).collect()))).collect();
    if snaps.is_empty() { return None; }
    let mut pos: Vec<f64> = snaps.iter().flat_map(|s| s.1.iter().map(|b| b.1)).filter(|&v| v > 0.0).collect();
    pos.sort_by(f64::total_cmp);
    let clip = if pos.is_empty() { 1.0 } else { pos[((pos.len() as f64 * 0.9).floor() as usize).min(pos.len() - 1)] };
    snaps.sort_by(|a, b| a.0.total_cmp(&b.0)); // JS sort((a, b) => a.tsMs − b.tsMs) -- 안정 정렬
    let (mut union, mut seen) = (vec![], std::collections::HashSet::new());
    for s in &snaps { for b in &s.1 { if seen.insert(b.0.to_bits()) { union.push(b.0); } } }
    Some(Dens { snaps, bw, clip, union })
}
/// (bg 캔버스 칸 = 9062-9161 · 가격축 자 svg = 10551-10585): k = tf 배수(tfT) · cur = 차트 currentPrice · dp = pxDp
pub fn dens_draw(g: &Geo, candles: &[crate::data::Candle], d: &Dens, k: i64, cur: f64, dp: usize) -> (Vec<Prim>, Vec<Prim>) {
    let n = candles.len();
    let last = d.snaps.len() - 1;
    // 9104-9113 마지막 스냅숏이 모르는 구간(그 시각이 든 tf 봉부터)에 가격이 지나간 칸 → 그 봉에서 끊는다
    let tft = |t: i64| if k > 1 { t - t.rem_euclid(300 * k) } else { t };
    let since = tft(((d.snaps[last].0) / 1000.0).floor() as i64);
    let sweep: std::collections::HashMap<u64, usize> = d.snaps[last].1.iter().filter(|b| b.1 > 0.0)
        .filter_map(|b| candles.iter().position(|c| c.time >= since && c.low <= b.0 && b.0 <= c.high).map(|i| (b.0.to_bits(), i))).collect();
    // 9092-9098 스냅숏 경계 = 그 시각 이상인 첫 봉
    let mut dbi = 0;
    let bnd: Vec<usize> = d.snaps.iter().map(|s| { let ts = (s.0 / 1000.0).floor() as i64; while dbi < n && candles[dbi].time < ts { dbi += 1; } dbi }).collect();
    // 9076-9086 같은 줄 · 같은 농도(64단)로 바로 이어지는 칸은 하나로(Map 넣은 차례 = 처음 나온 줄 차례)
    let mut runs: Vec<(u64, [f64; 5])> = vec![]; // (줄 키, [x0, x1, q, 위, 아래])
    let mut rects: Vec<[f64; 5]> = vec![];
    let mut seg = |x0: f64, x1: f64, top: f64, bot: f64, t: f64| {
        if x1 <= x0 || !(t > 0.0) { return; }
        let (q, key) = ((t * 64.0).round(), top.to_bits() ^ bot.to_bits().rotate_left(17));
        match runs.iter_mut().find(|r| r.0 == key && r.1[3] == top && r.1[4] == bot) {
            Some(r) if r.1[2] == q && (r.1[1] - x0).abs() < 0.01 => r.1[1] = x1,
            Some(r) => { rects.push(r.1); r.1 = [x0, x1, q, top, bot]; }
            None => runs.push((key, [x0, x1, q, top, bot])),
        }
    };
    let mut gx0: Option<f64> = None;
    for (si, s) in d.snaps.iter().enumerate() {
        let (xs, xe) = (bnd[si], if si + 1 < bnd.len() { bnd[si + 1] } else { n });
        if xe <= xs { continue; }
        let x0 = *gx0.get_or_insert(g.x_at(xs));
        let x1 = g.x_at(xe);
        if x1 - x0 < 1.5 && si < last { continue; }
        gx0 = None;
        let w: std::collections::HashMap<u64, f64> = s.1.iter().map(|b| (b.0.to_bits(), b.1)).collect();
        for &p in &d.union {
            let half = d.bw / 2.0;
            let (top, bot) = (g.y_at(p + half).max(g.mt), g.y_at(p - half).min(g.plot_bottom));
            if bot <= top { continue; }
            let pct = w.get(&p.to_bits()).copied().unwrap_or(0.0).clamp(0.0, 1.0); // clamp01(weight || 0)
            let t = if d.clip > 0.0 { (pct / d.clip).min(1.0) } else { 0.0 };
            match (si == last).then(|| sweep.get(&p.to_bits())).flatten() {
                Some(&cut) if cut >= xs => { let xc = x1.min(x0.max(g.x_at(cut) + g.bw / 2.0)); seg(x0, xc, top, bot, t); seg(xc, x1, top, bot, 0.0); }
                _ => seg(x0, x1, top, bot, t),
            }
        }
    }
    rects.extend(runs.into_iter().map(|r| r.1));
    // 9151-9160 bg 캔버스: 불투명 0.85 · 가장자리 = 장치 px 반올림(crispEdges) · 플롯 자르기
    let bg = rects.iter().filter_map(|r| { let (x0, x1, y0, y1) = (r[0].round(), r[1].round(), r[3].round(), r[4].round());
        (x1 > x0 && y1 > y0).then(|| Prim::Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0, c: crate::rem::density(r[2] / 64.0), a: 0.85, rx: 0.0, clip: Clip::Plot }) }).collect();
    // 10551-10585 가격축 자: 마지막 스냅숏에서 보이는 칸(무게/clip ≥ 0.25 · 안 쓸림)의 위·아래 첫 가장자리까지 세로 자 + 거리 글(체결 기둥 왼쪽 끝)
    let mut svg = vec![];
    if cur > 0.0 {
        let (mut up, mut dn): (Option<f64>, Option<f64>) = (None, None);
        for b in &d.snaps[last].1 {
            if !(d.clip > 0.0) || !(b.1 / d.clip >= 0.25) || sweep.contains_key(&b.0.to_bits()) { continue; }
            let (lo, hi) = (b.0 - d.bw / 2.0, b.0 + d.bw / 2.0);
            if lo > cur && up.is_none_or(|u| lo < u) { up = Some(lo); }
            if hi < cur && dn.is_none_or(|v| hi > v) { dn = Some(hi); }
        }
        let (du, dd) = (up.map_or(f64::INFINITY, |u| u - cur), dn.map_or(f64::INFINITY, |v| cur - v));
        let (bx, cy) = (g.trade_x0 + 3.0, g.y_at(cur));
        for (is_up, edge, dist) in [(true, up, du), (false, dn, dd)] {
            let Some(edge) = edge else { continue };
            let near = if is_up { du <= dd } else { dd < du };
            let col = if is_up { Col::Bad } else { Col::Good }; // --liq-resistance = --bad · --liq-support = --good
            let y_raw = g.y_at(edge);
            let ye = y_raw.clamp(g.mt, g.plot_bottom);
            svg.push(Prim::Line { pts: vec![[bx, cy], [bx, ye]], c: col, a: 1.0, lw: if near { 2.5 } else { 1.5 }, dash: None, clip: Clip::No });
            if ye == y_raw { svg.push(Prim::Line { pts: vec![[bx - 7.0, ye], [bx + 4.0, ye]], c: col, a: 1.0, lw: 2.0, dash: None, clip: Clip::No }); }
            let ty = if is_up { (cy - 8.0).min((cy + ye) / 2.0 + 4.0) } else { (cy + 16.0).max((cy + ye) / 2.0 + 4.0) };
            let s = format!("{}{} · {}%", if is_up { "+" } else { "−" }, crate::data::to_fixed(dist, dp), crate::data::to_fixed(dist / cur * 100.0, 2));
            svg.push(Prim::Text { x: g.trade_x0 + 4.0, y: ty, s: crate::fp::tnum(&s), size: 11.5, wt: if near { 700 } else { 600 }, c: col, a: if near { 1.0 } else { 0.62 }, anchor: Anchor::Start, halo: true, clip: Clip::No });
        }
    }
    (bg, svg)
}
thread_local! { static DC: std::cell::RefCell<Option<(String, std::rc::Rc<Dens>)>> = const { std::cell::RefCell::new(None) }; }
/// 지도 신원(생성 시각 · 스냅숏 수)이 같으면 지난 자료(원본 renderCandleSvg._dens 의 payload 신원 기억과 같은 몫)
pub fn dens(map: &Value) -> Option<std::rc::Rc<Dens>> {
    let key = format!("{}|{}", map["generated_at"], map["heatmap_history"].as_array().map_or(0, |a| a.len()));
    DC.with(|c| {
        let mut c = c.borrow_mut();
        if let Some((k, d)) = c.as_ref() { if *k == key { return Some(d.clone()); } }
        let d = std::rc::Rc::new(dens_of(map)?);
        *c = Some((key, d.clone()));
        Some(d)
    })
}

#[cfg(test)]
mod t {
    use super::*;
    use crate::data::Candle;
    use serde_json::json;

    fn fx(f: &str) -> Value { serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }
    fn geo(g: &Value) -> Geo {
        let n = |k: &str| g[k].as_f64().unwrap();
        let (y_min, y_max) = (n("ymin"), n("ymax"));
        Geo { w: 1500.0, h: 800.0, ml: 1.0, mr: 8.0, mt: n("mt"), mb: 152.0, cw: 1200.0, ch: n("ch"), plot_bottom: n("mt") + n("ch"), quad_y: 0.0, lane_top: 0.0,
              y_min, y_max, y_span: y_max - y_min, slot: 10.0, x0b: 0.0, bw: 8.0, row_size: n("row"), off: n("off"), row_px: 10.0, current: 0.0, draw_cells: true,
              trade_x0: 1201.0, trade_w: 66.0, dt_w: n("dtw"), c_tpo: n("ctpo"), c_del: 0.0, t_anc: 0.0, x_rr: 1490.0 }
    }
    fn cname(c: Col) -> &'static str {
        match c { Col::SoftLine => "soft-line", Col::Accent => "accent", Col::Muted => "muted", Col::Text => "text", Col::Ink => "ink", Col::Bad => "bad", Col::Good => "good",
                  Col::Lev10 => "lev10", Col::Lev25 => "lev25", Col::Lev50 => "lev50", Col::Amber => "lev100", _ => "?" }
    }
    /// 그리기 목록 → 정답지 모양(compare/liqcol_js.mjs flat · curve 와 같은)
    fn norm(v: &[Prim]) -> Value {
        Value::Array(v.iter().map(|p| match p {
            Prim::Rect { x, y, w, h, c, a, .. } => json!(["R", x, y, w, h, cname(*c), a]),
            Prim::StrokeRect { x, y, w, h, c, lw, .. } => json!(["S", x, y, w, h, cname(*c), lw]),
            Prim::Line { pts, c: Col::SoftLine, lw, .. } if *lw == 1.0 => json!(["L", pts[0][0], pts[0][1], pts[1][0], pts[1][1], "soft-line"]),
            Prim::Line { pts, c, lw, .. } => json!(["P", pts, cname(*c), lw, ""]),
            Prim::Dashed { pts, c, lw, on, off, .. } => json!(["P", pts, cname(*c), lw, format!("{on} {off}")]),
            Prim::Mono { x, y, s, wt, c, anchor, .. } | Prim::Text { x, y, s, wt, c, anchor, .. } => json!(["T", x, y, s, wt, cname(*c), match anchor { Anchor::Start => "start", Anchor::Middle => "middle", Anchor::End => "end" }]),
            Prim::Diamond { x, y, .. } => json!(["D", x, y]),
            Prim::Ring { x, y, r, .. } => json!(["C", x, y, r]),
            _ => json!(["?"]),
        }).collect())
    }
    fn same(a: &Value, b: &Value, at: &str) {
        match (a, b) {
            (Value::Number(x), Value::Number(y)) => assert!((x.as_f64().unwrap() - y.as_f64().unwrap()).abs() < 1e-6, "{at}: {x} 대 {y}"),
            (Value::Array(x), Value::Array(y)) => { assert_eq!(x.len(), y.len(), "{at}: 길이 {a} 대 {b}"); for (i, (p, q)) in x.iter().zip(y).enumerate() { same(p, q, &format!("{at}/{i}")); } }
            _ => assert_eq!(a, b, "{at}"),
        }
    }
    fn candles(v: &Value) -> Vec<Candle> {
        v.as_array().into_iter().flatten().map(|c| Candle { time: c["time"].as_i64().unwrap(), high: c["high"].as_f64().unwrap(), low: c["low"].as_f64().unwrap(), ..Default::default() }).collect()
    }
    /// lib.rs Chart::ui 와 같은 흐름: 가격 표본마다 지도 셋의 지나간 범위를 쌓고 마지막 그림 · knob = 양성 대조용 한 갈래 끄기
    fn run(c: &Value, knob: &str) -> (Vec<Prim>, Option<Info>, Geo) {
        let g = geo(&c["g"]);
        let mut cs = candles(&c["candles"]);
        if knob == "late_candles" { for k in &mut cs { k.time += 1200; } } // 지도 앞 봉(1500~2600)을 지도 뒤로 밀면 그 고저가 칸을 지운다
        let tab = Some(&c["tab"]).filter(|t| t["ok"] == true);
        let mc = Some(&c["mc"]).filter(|m| m["asset"] == "eth" && knob != "no_mc");
        let maps: Vec<Option<&Value>> = ["m1", "m7", "m30"].iter().map(|k| Some(&c[*k]).filter(|m| !m.is_null())).collect();
        let (mut sw, mut out) = ([None; 3], None);
        let prices: Vec<f64> = c["prices"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let prices = if knob == "last_price" { vec![*prices.last().unwrap()] } else { prices };
        for live in prices {
            let p = price(live, mc, tab);
            let tps: Vec<Option<Tp>> = (0..3).map(|ix| maps[ix].and_then(|m| liq::live_tp(m, &mut sw[ix], live, &cs))).collect();
            let ms: Vec<Option<Map>> = tps.iter().map(|t| t.as_ref().and_then(|t| liq::map_of(t, p))).collect();
            let beta = tab.map(|t| &t["beta"]).filter(|b| b.is_object()).map(|b| (b["dn"].as_f64().unwrap_or(0.0), b["up"].as_f64().unwrap_or(0.0)));
            let i = In { tp: tps[0].as_ref(), maps: [ms[0].as_ref(), ms[1].as_ref(), ms[2].as_ref()], p, beta, mc, win: 1 };
            out = Some(draw(&g, &i, c["cur"].as_f64().unwrap()));
        }
        let (v, info) = out.unwrap();
        (v, info, g)
    }
    fn tips(info: &Info, g: &Geo, cur: f64, qs: &Value) -> Value {
        Value::Array(qs.as_array().unwrap().iter().map(|q| {
            let p = q[0].as_f64().unwrap();
            json!([p, tip(info, p, g, cur, 2).iter().map(|r| r.iter().map(|x| x.0.as_str()).collect::<String>()).collect::<Vec<_>>()])
        }).collect())
    }

    /// 원본과 자리만 다름: 원본 청산 기둥 코드를 colX0 = c_tpo · colW = dt_w 로 돌린 정답지와 그리기 요소·호버 글 1e-6
    #[test]
    fn js_parity_moved_to_tpo_slot() {
        let (inp, js) = (fx("liqcol_in.json"), fx("liqcol_js.json"));
        let mut bars = 0;
        for (k, (c, j)) in inp.as_array().unwrap().iter().zip(js.as_array().unwrap()).enumerate() {
            let (v, info, g) = run(c, "");
            same(&norm(&v), &j["prims"], &format!("입력 {k}"));
            assert_eq!(info.is_some(), j["info"] == true, "입력 {k} 호버 자료");
            if let Some(info) = &info { same(&tips(info, &g, c["cur"].as_f64().unwrap(), &j["tips"]), &j["tips"], &format!("입력 {k} 툴팁")); }
            bars += v.iter().filter(|p| matches!(p, Prim::Rect { .. })).count();
        }
        assert!(inp.as_array().unwrap().len() >= 9 && bars > 1000, "{bars}");
    }

    /// 양성 대조(자리만 다름 시험이 실제로 무는지): 입력 갈래를 하나씩 빼면 정답지와 어긋난다
    #[test]
    fn controls() {
        let (inp, js) = (fx("liqcol_in.json"), fx("liqcol_js.json"));
        let bad = |k: usize, knob: &str| { let (v, _, _) = run(&inp[k], knob); std::panic::catch_unwind(|| same(&norm(&v), &js[k]["prims"], "")).is_err() };
        assert!(bad(1, "last_price"), "① 가격 표본을 안 쌓으면(지나간 칸) 막대가 다르다");
        assert!(bad(1, "late_candles"), "② 1일 지도 뒤(known_until 이후) 5분봉만 고저에 넣는다 -- 앞 봉을 넣으면 다르다");
        assert!(bad(0, "no_mc"), "③ 시장 맥락(호가 마름모·HL 원)을 빼면 다르다");
        // ④ 자리: 원본 자리(옛 청산 칸 = tradeX0 + 4 · LIQ_C 54)로 그리면 정답지(옛 TPO 칸)와 어긋난다
        let mut c0 = inp[0].clone();
        c0["g"]["ctpo"] = json!(1201.0 + 4.0); c0["g"]["dtw"] = json!(54.0);
        let (v, _, _) = run(&c0, "");
        assert!(std::panic::catch_unwind(|| same(&norm(&v), &js[0]["prims"], "")).is_err(), "④ 원본 자리");
        let (v, _, _) = run(&inp[0], "");
        same(&norm(&v), &js[0]["prims"], "⑤ 같은 입력은 맞는다");
    }
}
