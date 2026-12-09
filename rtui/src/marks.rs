//! 차트 안 표식(fg 캔버스 · 가격 플롯 자르기): 스택 불균형 막대 · 청산 동그라미(청산 5분봉 응답).
use crate::data::Candle;
use crate::fp::{Clip, Col, Geo, Prim};
use std::collections::BTreeMap;

/// 9769-9791 스택 불균형: 같은 봉에서 반대편의 3배 넘는 줄(FOOTPRINT_IMBALANCE_RATIO 150)이 같은 쪽으로 3줄 이상 이어지면 바깥에 굵은 막대(매수 = 봉 오른쪽 · 매도 = 왼쪽)
pub fn stack(g: &Geo, bar_rows: &[BTreeMap<i64, [f64; 2]>]) -> Vec<Prim> {
    let mut v = vec![];
    for (i, rows) in bar_rows.iter().enumerate() {
        let x = g.x_at(i);
        for (s, o, ex, col) in [(0, 1, x + g.bw + 3.0, Col::Good), (1, 0, x - 5.0, Col::Bad)] {
            let mut run: Vec<i64> = vec![];
            let mut flush = |run: &mut Vec<i64>| {
                if run.len() >= 3 {
                    let y_top = g.mt.max(g.y_at(g.row_lo(run[run.len() - 1] + 1)));
                    let y_bot = g.plot_bottom.min(g.y_at(g.row_lo(run[0])));
                    if y_bot - y_top > 2.0 { v.push(Prim::Rect { x: ex, y: y_top, w: 2.0, h: y_bot - y_top, c: col, a: 1.0, rx: 1.0, clip: Clip::Plot }); }
                }
                run.clear();
            };
            for (&k, c) in rows { // BTreeMap = 키 오름차순(9773 sort)
                let imb = c[s] > 0.0 && c[s] > c[o] * 3.0;
                if imb && !run.is_empty() && k != run[run.len() - 1] + 1 { flush(&mut run); }
                if imb { run.push(k); } else { flush(&mut run); }
            }
            flush(&mut run);
        }
    }
    v
}

/// 11226-11289 청산 동그라미: 봉이 그린 가장 높은 가격(고가 · 서버 봉 칸 맨 위 가격) 위 14px · 반지름 √(금액/창 안 최대) · 숏 청산이 같거나 크면 초록 · 불투명 0.9
/// lane = 서버 봉 칸(fpBars = tfFpBars(fpBarsNow())) · by_ts = 봉 시각(초) → 청산 봉
/// DENSE(1주일 창) = 지금 화면은 색별 한 칠(cvUnion 8199 · 처음 본 색 순서) -- 같은 순서로 낸다. ponytail: 한 칠이라 겹친 원이 진해지지 않는 것은 못 맞춤(좌표는 같고 겹친 곳 픽셀만 다름) -- 필요하면 색별 메시로 묶는다
pub fn liq(g: &Geo, candles: &[Candle], lane: &std::collections::HashMap<i64, (&Vec<Vec<f64>>, Option<[f64; 3]>)>, by_ts: &std::collections::HashMap<i64, &crate::data::LiqBar>, dense: bool) -> Vec<Prim> {
    let usd = |c: &Candle| by_ts.get(&c.time).map(|b| (b.long_usd, b.short_usd));
    let peak = candles.iter().filter_map(usd).fold(0.0f64, |m, (l, s)| m.max(l + s));
    if !(peak > 0.0) { return vec![]; }
    let r_max = 13.0; // 데스크톱(mobileChart 거짓)
    let (r0, r1) = if g.slot < 4.0 { (1.5, r_max * 0.6) } else { (3.0, r_max) };
    let mut v = vec![];
    for (i, c) in candles.iter().enumerate() {
        let Some((lo, sh)) = usd(c) else { continue };
        if !(lo + sh > 0.0) { continue; }
        let r = r0 + ((lo + sh) / peak).sqrt() * (r1 - r0);
        let top_lv = lane.get(&c.time).map(|(lv, _)| lv.iter().map(|l| lv0(l)).fold(f64::NEG_INFINITY, f64::max)).filter(|t| t.is_finite());
        let top = c.high.max(top_lv.unwrap_or(f64::NEG_INFINITY));
        let cy = (g.mt + r + 1.0).max(g.y_at(top) - r - 14.0);
        v.push(Prim::Circle { x: g.x_at(i) + g.bw / 2.0, y: cy, r, c: if sh >= lo { Col::Good } else { Col::Bad }, a: 0.9, clip: Clip::Plot });
    }
    if dense {
        let col = |p: &Prim| if let Prim::Circle { c, .. } = p { *c } else { Col::Good };
        if let Some(first) = v.first().map(col) { v.sort_by_key(|p| col(p) != first); } // 안정 정렬 = 색마다 봉 순서 그대로
    }
    v
}
/// Number(l[0]) -- NaN 이면 최댓값 후보에서 빠진다(pz > top 이 거짓)
fn lv0(l: &[f64]) -> f64 { l.first().copied().filter(|x| !x.is_nan()).unwrap_or(f64::NEG_INFINITY) }

/// 12-09 «고래 체결 버블»(사용자 사진 = Deepchart 식): 봉 안 가격 줄마다 고래 체결 합(서버 칸 [3] 매수 · [4] 매도 = 한 주문 ≥ 시장별 whaleMinUsd)이
/// 문턱 = WHALE_K × whaleMinUsd × max(1, 칸 폭 ÷ 가격 ÷ WHALE_REF) 이상이면 그 줄·봉 가운데에 반투명 원 + 테. 문턱 = 시장 기준값 × 칸 폭(확대하면 칸이 좁아져 문턱도 내려간다) -- 고래 하한은 시장마다 거래량 몫이 같게 맞춘 표(테이프 수집기 SIZE_BANDS_USD).
/// 반지름 = 4·√(금액/문턱) 4~16px · 큰 것 먼저 그려 작은 것이 위 · 같은 칸 매수·매도는 겹쳐 그린다(반투명이라 둘 다 보임).
pub const WHALE_K: f64 = 5.0;
/// 12-10 칸 폭 맞춤: 화면 칸(row_size)이 넓을수록 한 칸에 모이는 체결이 늘어(SOXL 칸 ≈ 가격의 0.34% · ETH 0.16%) 문턱을 칸 폭에 비례해 올린다.
/// 기준 5bp(12-10 사용자 «2bp 는 너무 줄였다 · 고치기 전 절반만»): 5종목 서버 4시간(12-10 01시 · 거래량 많은 날) 봉당 버블 데스크톱 ETH 3.2 · BTC 5.0 · SOXL 4.0 · QQQ 0.7 · SPY 0.8
///   (고치기 전 5.7 · 7.2 · 8.2 · 0.7 · 0.8 · 2bp 1.1 · 1.9 · 1.2 · 0.1 · 0.5) · 휴대폰 ETH 1.9 · BTC 3.1 · SOXL 2.2
pub const WHALE_REF: f64 = 5e-4;
/// phone = 휴대폰 앱(봉 칸 ~10px): 반지름 2~7px(같은 문턱 · 데스크톱 크기는 그대로)
pub fn whale(g: &Geo, candles: &[Candle], by_time: &BTreeMap<i64, &Vec<Vec<f64>>>, whale_min: f64, phone: bool) -> Vec<Prim> {
    if !(whale_min > 0.0) { return vec![]; }
    let base = WHALE_K * whale_min;
    let mut cand: Vec<(usize, i64, bool, f64)> = vec![]; // 봉, 줄, 매수, 문턱 배수
    for (i, c) in candles.iter().enumerate() {
        let mut rows: BTreeMap<(i64, bool), f64> = BTreeMap::new();
        for l in by_time.get(&c.time).into_iter().flat_map(|v| v.iter()).filter(|l| l.len() >= 5) {
            for (j, buy) in [(3, true), (4, false)] { if l[j] > 0.0 { *rows.entry((g.row_of(l[0]), buy)).or_default() += l[j] * l[0]; } }
        }
        let th = base * (g.row_size / c.close / WHALE_REF).max(1.0); // 칸 폭 맞춤(봉 종가 기준)
        cand.extend(rows.into_iter().filter(|e| e.1 >= th).map(|((k, b), u)| (i, k, b, u / th))); // 금액 → 문턱 배수
    }
    cand.sort_by(|a, b| b.3.total_cmp(&a.3));
    cand.truncate(300); // ponytail: 1주일 창 같은 넓은 창의 그리기 상한 -- 큰 것부터 300
    let mut v = vec![];
    for &(i, k, buy, m) in &cand { // m = 문턱 배수
        let r = if phone { (2.0 * m.sqrt()).clamp(2.0, 7.0) } else { (4.0 * m.sqrt()).clamp(4.0, 16.0) };
        let (x, y) = (g.x_at(i) + g.bw / 2.0, g.y_at(g.row_lo(k)) - g.row_px / 2.0);
        let col = if buy { Col::Good } else { Col::Bad };
        v.push(Prim::Circle { x, y, r, c: col, a: 0.28, clip: Clip::Plot });
        v.push(Prim::Ring { x, y, r, c: col, lw: 1.5, clip: Clip::Plot });
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn whale_threshold_and_size() {
        let g = Geo { w: 1000.0, h: 600.0, ml: 0.0, mr: 0.0, mt: 0.0, mb: 0.0, cw: 1000.0, ch: 600.0, plot_bottom: 600.0, quad_y: 600.0, lane_top: 600.0,
            y_min: 90.0, y_max: 110.0, y_span: 20.0, slot: 20.0, x0b: 0.0, bw: 16.0, row_size: 0.02, off: 0.0, row_px: 30.0, current: 100.0, draw_cells: true,
            trade_x0: 0.0, trade_w: 0.0, dt_w: 0.0, c_tpo: 0.0, c_del: 0.0, t_anc: 0.0, x_rr: 0.0 };
        let c = Candle { time: 60, open: 100.0, high: 101.0, low: 99.0, close: 100.0, ..Default::default() };
        // 100 가격 줄: 고래 매수 $600(문턱 5 × 100 = $500 넘음) · 매도 $400(못 넘음) · 같은 줄 두 칸 합 = $2,000 매수
        let lv = vec![vec![100.0, 0.0, 0.0, 6.0, 4.0], vec![100.01, 0.0, 0.0, 14.0 * 100.0 / 100.01, 0.0]];
        let bt: BTreeMap<i64, &Vec<Vec<f64>>> = [(60, &lv)].into_iter().collect();
        let v = whale(&g, &[c.clone()], &bt, 100.0, false);
        assert_eq!(v.len(), 2); // 매수 한 개(원 + 테) -- 매도는 문턱 밑
        let Prim::Ring { x, r, c: col, .. } = v[1] else { panic!() };
        assert_eq!((x, col), (8.0, Col::Good));
        assert!((r - 8.0).abs() < 1e-9); // 4·√(2000/500)
        let Prim::Ring { r, .. } = whale(&g, &[c.clone()], &bt, 100.0, true)[1] else { panic!() };
        assert!((r - 4.0).abs() < 1e-9); // 휴대폰 = 2·√4
        let wide = Geo { row_size: 0.2, ..g.clone() }; // 칸 폭 20bp = 기준 4배 → 문턱 $2,000: 합 $2,000 매수만 · 반지름 4
        let v = whale(&wide, &[c.clone()], &bt, 100.0, false);
        let Prim::Ring { r, .. } = v[1] else { panic!() };
        assert_eq!(v.len(), 2);
        assert!((r - 4.0).abs() < 1e-9);
        assert!(whale(&g, &[c], &bt, 0.0, false).is_empty()); // 고래 하한 모름 = 없음
    }
}
