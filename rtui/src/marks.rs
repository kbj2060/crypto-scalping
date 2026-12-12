//! 차트 안 표식(fg 캔버스 · 가격 플롯 자르기): 대각 불균형 점·스택 연장 · 청산 동그라미(청산 5분봉 응답).
use crate::data::Candle;
use crate::fp::{Clip, Col, Geo, Prim};
use std::collections::BTreeMap;

/// 12-13 사용자 «불균형 B 시안»: 대각 불균형(StrixCharts footprint.ts 규칙) -- 칸 k 매수 ≥ 3배 × 한 칸 아래(k−1) 매도 · 칸 k 매도 ≥ 3배 × 한 칸 위(k+1) 매수.
/// 상대가 봉 최대 칸의 1% 밑이면 그 1%와 견준다(먼지와 견줘 «무한 배»가 되지 않게). 값 = [매수, 매도] 배수(상대 0 = 무한) · 불균형 아니면 None.
pub const IMB_K: f64 = 3.0;
pub fn diag(rows: &BTreeMap<i64, [f64; 2]>, k: i64) -> [Option<f64>; 2] {
    let fl = rows.values().flat_map(|v| v.iter()).fold(0.0f64, |a, &b| a.max(b)) * 0.01;
    let c = rows.get(&k).copied().unwrap_or([0.0; 2]);
    let opp = [rows.get(&(k - 1)).map_or(0.0, |v| v[1]), rows.get(&(k + 1)).map_or(0.0, |v| v[0])];
    std::array::from_fn(|s| (c[s] > 0.0 && c[s] >= IMB_K * opp[s].max(fl)).then(|| if opp[s] > 0.0 { c[s] / opp[s] } else { f64::INFINITY }))
}

/// 스택(가격 [lo, hi)) 뒤에 그 띠에 처음 닿는 봉 -- 고저가 띠와 겹치면 닿음
pub fn zone_hit(candles: &[Candle], i: usize, lo: f64, hi: f64) -> Option<usize> {
    (i + 1..candles.len()).find(|&j| candles[j].low < hi && candles[j].high > lo)
}

/// 불균형 칸 = 봉 바깥 작은 점(매수 = 오른쪽 초록 · 매도 = 왼쪽 빨강) · 같은 쪽 3칸 이상 이어지면(스택) 바깥 세로 막대 + 그 가격 띠를 오른쪽으로 연장:
/// 뒤 봉이 띠에 닿으면 그 봉에서 끊고 흐린 점선 · 끝까지 안 닿으면 진하게 + «스택 · 미회귀» 이름표.
/// ponytail: 닿음은 보이는 봉만 본다 -- 과거로 끌어 본 창에서는 창 오른쪽 밖에서 닿았어도 «미회귀»로 보인다(필요하면 받은 봉 전체로).
pub fn stack(g: &Geo, candles: &[Candle], bar_rows: &[BTreeMap<i64, [f64; 2]>]) -> Vec<Prim> {
    let (mut v, mut zones) = (vec![], vec![]);
    let right = g.ml + g.cw;
    for (i, rows) in bar_rows.iter().enumerate() {
        let x = g.x_at(i);
        for (s, col, dx, ex) in [(0, Col::Good, x + g.bw + 5.0, x + g.bw + 3.0), (1, Col::Bad, x - 5.0, x - 5.0)] {
            let ks: Vec<i64> = rows.keys().copied().filter(|&k| diag(rows, k)[s].is_some()).collect();
            for &k in &ks { v.push(Prim::Circle { x: dx, y: g.y_at(g.row_lo(k) + g.row_size / 2.0), r: 1.8, c: col, a: 0.95, clip: Clip::Plot }); }
            let mut st = 0;
            for j in 1..=ks.len() {
                if j < ks.len() && ks[j] == ks[j - 1] + 1 { continue; }
                if j - st >= 3 {
                    let (lo, hi) = (g.row_lo(ks[st]), g.row_lo(ks[j - 1] + 1));
                    let (yt, yb) = (g.y_at(hi), g.y_at(lo));
                    v.push(Prim::Rect { x: ex, y: yt, w: 2.0, h: yb - yt, c: col, a: 1.0, rx: 1.0, clip: Clip::Plot });
                    let hit = zone_hit(candles, i, lo, hi);
                    let end = hit.map_or(right, |j| g.x_at(j) + g.bw / 2.0);
                    zones.push((x + g.bw + 6.0, end, yt, yb, col, hit.is_some(), s));
                }
                st = j;
            }
        }
    }
    for (x0, x1, yt, yb, col, hit, s) in zones {
        if x1 <= x0 { continue; }
        v.push(Prim::Rect { x: x0, y: yt, w: x1 - x0, h: yb - yt, c: col, a: if hit { 0.05 } else { 0.13 }, rx: 0.0, clip: Clip::Plot });
        if hit {
            for y in [yt, yb] { v.push(Prim::Dashed { pts: vec![[x0, y], [x1, y]], c: col, a: 0.4, lw: 1.0, on: 3.0, off: 3.0, clip: Clip::Plot }); }
        } else {
            v.push(Prim::StrokeRect { x: x0, y: yt, w: x1 - x0, h: yb - yt, c: col, a: 0.7, lw: 1.0, clip: Clip::Plot });
            v.push(Prim::Text { x: x1 - 4.0, y: yt - 3.0, s: format!("{} 스택 · 미회귀", if s == 0 { "매수" } else { "매도" }), size: 10.0, wt: 700, c: col, a: 1.0, anchor: crate::fp::Anchor::End, halo: true, clip: Clip::Plot });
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

/// 12-09 «고래 체결 버블»(사용자 사진 = Deepchart 식) · 12-10 주문 단위: 고래 주문 하나(서버 FpBar.big = 같은 가격 되묶음 · 명목 ≥ 시장별 whaleMinUsd)의
/// 명목이 문턱 = WHALE_K × whaleMinUsd 이상이면 그 가격 줄·봉 가운데에 반투명 원 + 테(매수 초록 · 매도 빨강). 고래 하한은 시장마다 거래량 몫이 같게 맞춘 표(테이프 수집기 SIZE_BANDS_USD).
/// × 5 = 12-10 서버 최근 고래 주문 2000건(가장 붐빈 시간)에서 봉당 ETH 5.1 · BTC 3.5 · SOXL 7.8 · QQQ 0.2 · SPY 0.1(× 10 = 2.0 · 1.3 · 2.1).
/// 반지름 = 4·√(배수) 4~16px(휴대폰 2·√ 2~7px) · 큰 것 먼저 그려 작은 것이 위 · 큰 것부터 300 상한.
pub const WHALE_K: f64 = 5.0;
pub fn whale(g: &Geo, candles: &[Candle], big: &std::collections::HashMap<i64, Vec<[f64; 3]>>, whale_min: f64, phone: bool) -> Vec<Prim> {
    if !(whale_min > 0.0) { return vec![]; }
    let th = WHALE_K * whale_min;
    let mut cand: Vec<(usize, f64, bool, f64)> = vec![]; // 봉, 가격, 매수, 문턱 배수
    for (i, c) in candles.iter().enumerate() {
        cand.extend(big.get(&c.time).into_iter().flatten().filter(|o| o[1] >= th).map(|o| (i, o[0], o[2] == 0.0, o[1] / th)));
    }
    cand.sort_by(|a, b| b.3.total_cmp(&a.3));
    cand.truncate(300); // ponytail: 1주일 창 같은 넓은 창의 그리기 상한 -- 큰 것부터 300
    let mut v = vec![];
    for &(i, px, buy, m) in &cand {
        let r = if phone { (2.0 * m.sqrt()).clamp(2.0, 7.0) } else { (4.0 * m.sqrt()).clamp(4.0, 16.0) };
        let k = g.row_of(px);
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
    fn diag_imbalance_and_stack_zone() {
        // 칸 [매수, 매도]: 칸 1 매수 30 vs 칸 0 매도 10 = 3배(경계 포함) · 칸 2 매수 31 vs 칸 1 매도 11 → 2.8배 아님 · 칸 0 매도 10 vs 칸 1 매수 30 아님
        let rows: BTreeMap<i64, [f64; 2]> = [(0, [5.0, 10.0]), (1, [30.0, 11.0]), (2, [31.0, 0.0]), (3, [0.0, 40.0])].into_iter().collect();
        assert_eq!(diag(&rows, 1)[0], Some(3.0));
        assert_eq!(diag(&rows, 2)[0], None);
        assert_eq!(diag(&rows, 3)[1], Some(f64::INFINITY)); // 칸 3 매도 40 vs 칸 4 매수 없음 → 바닥(최대 칸 40 의 1%)과 견줌 = 일방
        assert_eq!(diag(&rows, 0)[1], None); // 칸 0 매도 10 vs 칸 1 매수 30
        let r2: BTreeMap<i64, [f64; 2]> = [(0, [0.0, 50.0]), (1, [1.0, 0.0])].into_iter().collect();
        assert_eq!(diag(&r2, 1)[1], None);
        assert_eq!(diag(&r2, 0)[1], Some(50.0)); // 칸 0 매도 50 vs 칸 1 매수 1(바닥 0.5 보다 큼) = 50배
        // 같은 줄 규칙이면 칸 2(매수 31 vs 매도 0)가 불균형이지만 대각은 아님 -- 위 칸 2 None 이 그 차이
        let cs = |l: f64, h: f64| Candle { low: l, high: h, ..Default::default() };
        let c = [cs(100.0, 103.0), cs(104.0, 106.0), cs(101.5, 104.5), cs(99.0, 100.0)];
        assert_eq!(zone_hit(&c, 0, 101.0, 102.0), Some(2)); // 봉 1 은 띠 위 · 봉 2 저가 101.5 가 띠 안
        assert_eq!(zone_hit(&c, 0, 107.0, 108.0), None);
        assert_eq!(zone_hit(&c, 2, 101.0, 102.0), None); // 자기 뒤만 본다
    }
    #[test]
    fn whale_threshold_and_size() {
        let g = Geo { w: 1000.0, h: 600.0, ml: 0.0, mr: 0.0, mt: 0.0, mb: 0.0, cw: 1000.0, ch: 600.0, plot_bottom: 600.0, quad_y: 600.0, lane_top: 600.0,
            y_min: 90.0, y_max: 110.0, y_span: 20.0, slot: 20.0, x0b: 0.0, bw: 16.0, row_size: 1.0, off: 0.0, row_px: 30.0, current: 100.0, draw_cells: true,
            trade_x0: 0.0, trade_w: 0.0, dt_w: 0.0, c_tpo: 0.0, c_del: 0.0, t_anc: 0.0, x_rr: 0.0 };
        let c = Candle { time: 60, open: 100.0, high: 101.0, low: 99.0, close: 100.0, ..Default::default() };
        // 고래 하한 $100 → 문턱 $500: 매수 주문 $2,000(배수 4) 그림 · 매도 $400·$300 은 합이 $700 이어도 주문마다 문턱 밑 = 안 그림
        let big: std::collections::HashMap<i64, Vec<[f64; 3]>> = [(60, vec![[100.2, 2000.0, 0.0], [100.4, 400.0, 1.0], [100.4, 300.0, 1.0]])].into_iter().collect();
        let v = whale(&g, &[c.clone()], &big, 100.0, false);
        assert_eq!(v.len(), 2);
        let Prim::Ring { x, y, r, c: col, .. } = v[1] else { panic!() };
        assert_eq!((x, col), (8.0, Col::Good));
        assert!((r - 8.0).abs() < 1e-9 && (y - g.y_at(100.5)).abs() < 1e-9); // 4·√4 · 줄 [100, 101) 가운데
        let Prim::Ring { r, .. } = whale(&g, &[c.clone()], &big, 100.0, true)[1] else { panic!() };
        assert!((r - 4.0).abs() < 1e-9); // 휴대폰 = 2·√4
        assert!(whale(&g, &[c], &big, 0.0, false).is_empty()); // 고래 하한 모름 = 없음
    }
}
