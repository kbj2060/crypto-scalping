//! 지그재그 보기(12-08 사용자 «ML 정답지 만들 때 쓴 지그재그를 가격·CVD·거래대금·OI 에 · 바로 말고 단추로») -- 지표 팝업 칩 «지그재그»(inp.rs mcLine.zz · 기본 꺼짐).
//! 꼭지 규칙 = scripts/build_wave3_action_labels_20260531.py::_zigzag_pivots 그대로: 진행 중 극값에서 문턱 이상 반대로 꺾여야 그 극값이 꼭지로 확정.
//! 마지막 확정 꼭지 → 진행 중 극값 → 마지막 값 = 점선(다음 봉에 바뀔 수 있다 -- 확정은 늘 문턱만큼 늦다).
//! 12-08 사용자 «거래대금 지그재그보다 다른 지그재그에 거래량 가중 · 스무딩»: 꼭지 찾기 전에 값을 앞뒤 h 봉 거래량 가중 평균(smooth)으로 매끈하게 -- 거래대금 자체 지그재그는 뺐다.
use crate::fp::{Clip, Col, Prim};

thread_local! { static CUR: std::cell::Cell<Option<[f64; 3]>> = const { std::cell::Cell::new(None) }; }
/// lib.rs 가 차트를 그리기 직전에: 칩이 켜졌으면 그 차트 코인의 (가격 꺾임 %, 레인 배수, 스무딩 ±봉 -- ovl::Par.zz · 지표 팝업 조절 칸) · 꺼졌으면 None
pub fn set(v: Option<[f64; 3]>) { CUR.with(|c| c.set(v)); }
pub fn cur() -> Option<[f64; 3]> { CUR.with(|c| c.get()) }

/// 봉 i 값 = 앞뒤 h 봉(값 있는 봉만)의 거래량 가중 평균 · 무게 합 0 이면 단순 평균 · 값 없는 봉은 그대로 None · h = 0 이면 원래 값.
/// ponytail: 가운데 창이라 마지막 h 봉은 새 봉이 오면 바뀐다(지그재그 꼬리는 원래도 점선 = 미확정) -- 뒤처짐 없는 대신 실시간 신호로 쓰면 미래참조.
pub fn smooth(v: &[Option<f64>], w: &[f64], h: usize) -> Vec<Option<f64>> {
    (0..v.len()).map(|i| {
        v[i]?;
        let js = i.saturating_sub(h)..(i + h + 1).min(v.len());
        let (mut sw, mut sx, mut n, mut sp) = (0.0, 0.0, 0.0, 0.0);
        for j in js { if let Some(x) = v[j].filter(|x| x.is_finite()) { let wj = w[j].max(0.0); sw += wj; sx += wj * x; n += 1.0; sp += x; } }
        Some(if sw > 0.0 { sx / sw } else { sp / n })
    }).collect()
}

/// v = 값(None·NaN = 건너뜀) · thr(i, 작은 쪽 값) = 봉 i 에서 꺾임 문턱(값 단위) → (확정 꼭지 [(i, 값)], 진행 중 극값)
/// 원본은 비율(큰/작은 − 1 ≥ t) -- 세 갈래 모두 «작은 쪽» 이 분모라 thr = t × 작은 쪽 이면 같은 판정이다.
pub fn pivots(v: &[Option<f64>], thr: impl Fn(usize, f64) -> f64) -> (Vec<(usize, f64)>, Option<(usize, f64)>) {
    let mut it = v.iter().enumerate().filter_map(|(i, x)| x.filter(|x| x.is_finite()).map(|x| (i, x)));
    let Some(first) = it.next() else { return (vec![], None) };
    let (mut lo, mut hi, mut trend, mut out) = (first, first, 0i8, vec![]);
    for (i, p) in it {
        match trend {
            0 => {
                if p < lo.1 { lo = (i, p); }
                if p > hi.1 { hi = (i, p); }
                if hi.1 - lo.1 >= thr(i, lo.1) {
                    if lo.0 < hi.0 { out.push(lo); trend = 1; hi = (i, p); } else { out.push(hi); trend = -1; lo = (i, p); }
                }
            }
            1 => { if p > hi.1 { hi = (i, p); } if hi.1 - p >= thr(i, p) { out.push(hi); trend = -1; lo = (i, p); } }
            _ => { if p < lo.1 { lo = (i, p); } if p - lo.1 >= thr(i, lo.1) { out.push(lo); trend = 1; hi = (i, p); } }
        }
    }
    (out, match trend { 1 => Some(hi), -1 => Some(lo), _ => None })
}

/// 12-08 사용자 «스무딩 = 직선이 아니라 곡선»: 꼭지 사이를 반 코사인으로(꼭지에서 기울기 0 -- 고점·저점이 둥근 물결 · 꼭지를 넘치지 않는다) · 화면 3px 마다 한 점(조각당 64 상한)
fn curve(p: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut out = vec![p[0]];
    for w in p.windows(2) {
        let ([x0, y0], [x1, y1]) = (w[0], w[1]);
        let n = ((x1 - x0).abs() / 3.0).ceil().clamp(1.0, 64.0) as usize;
        out.extend((1..=n).map(|k| { let t = k as f64 / n as f64; [x0 + (x1 - x0) * t, y0 + (y1 - y0) * (1.0 - (std::f64::consts::PI * t).cos()) / 2.0] }));
    }
    out
}

/// 꼭지 → 곡선(확정 = 실선 · 마지막 확정 꼭지 → 진행 극값 → 마지막 값 = 점선) · xy(i, 값) = 화면 좌표
pub fn lines(v: &[Option<f64>], thr: impl Fn(usize, f64) -> f64, xy: impl Fn(usize, f64) -> [f64; 2], c: Col, lw: f64, clip: Clip) -> Vec<Prim> {
    let (piv, ext) = pivots(v, thr);
    let Some(&last_piv) = piv.last() else { return vec![] };
    let mut out = vec![];
    if piv.len() > 1 { out.push(Prim::Line { pts: curve(&piv.iter().map(|&(i, y)| xy(i, y)).collect::<Vec<_>>()), c, a: 0.95, lw, dash: None, clip }); }
    let last = v.iter().enumerate().rev().find_map(|(i, x)| x.filter(|x| x.is_finite()).map(|x| (i, x)));
    let mut tail = vec![xy(last_piv.0, last_piv.1)];
    for (i, y) in ext.into_iter().chain(last) { let p = xy(i, y); if *tail.last().unwrap() != p { tail.push(p); } }
    if tail.len() > 1 { out.push(Prim::Line { pts: curve(&tail), c, a: 0.8, lw, dash: Some(4.0), clip }); }
    out
}

/// 레인 문턱 = 보이는 봉의 «봉당 평균 변동» × k (기본 5 = 가격 1% ≈ 5분봉 ATR 0.2% × 5 와 같은 비) -- 값이 2개 미만이면 무한(꼭지 없음)
pub fn lane_thr(v: &[Option<f64>], k: f64) -> f64 {
    let d: Vec<f64> = v.windows(2).filter_map(|w| Some((w[1]? - w[0]?).abs())).filter(|x| x.is_finite()).collect();
    if d.is_empty() { f64::INFINITY } else { k * d.iter().sum::<f64>() / d.len() as f64 }
}

/// 지그재그를 켜면 원래 그림은 흐리게(차트 바탕 덮개는 그대로 -- 흐리면 뒤가 비친다)
pub fn fade(v: &mut [Prim], k: f64) {
    for p in v {
        match p {
            Prim::Rect { c: Col::ChartBg, .. } => {}
            Prim::Rect { a, .. } | Prim::StrokeRect { a, .. } | Prim::Line { a, .. } | Prim::Text { a, .. } | Prim::Circle { a, .. } | Prim::Dashed { a, .. }
            | Prim::Area { a, .. } | Prim::Mono { a, .. } | Prim::Fill { a, .. } => *a *= k,
            Prim::Diamond { .. } | Prim::Ring { .. } => {}
        }
    }
}

#[cfg(test)]
mod t {
    use super::*;
    /// 1% 문턱: 100 → 101.2(+1.2% 확정 저점 100) → 100.1(−1.09% 확정 고점 101.2) → 99 → 99.5(+0.5% 미확정) → 101(+2% 확정 저점 99) · None 건너뜀 · 진행 극값 101
    #[test]
    fn pivots_one_pct() {
        let v = [Some(100.0), Some(100.5), Some(101.2), None, Some(100.1), Some(99.0), Some(99.5), Some(101.0)];
        let (p, e) = pivots(&v, |_, s| 0.01 * s);
        assert_eq!(p, vec![(0, 100.0), (2, 101.2), (5, 99.0)]);
        assert_eq!(e, Some((7, 101.0)));
        // 문턱 3% 면 전체 폭 2.2% 라 꼭지가 없다(양성 대조 -- 문턱이 판정에 들어간다)
        assert_eq!(pivots(&v, |_, s| 0.03 * s), (vec![], None));
        // 선: 확정 3꼭지 실선 곡선 + 점선(99 → 101) -- 곡선은 꼭지를 지나고 · 꼭지 사이 값 범위를 넘지 않고 · 가운데에서 두 꼭지의 중간
        let l = lines(&v, |_, s| 0.01 * s, |i, y| [i as f64 * 30.0, y], Col::Ink, 2.0, Clip::Plot);
        let Prim::Line { pts, dash: None, .. } = &l[0] else { panic!() };
        assert!(pts.len() > 3 && pts[0] == [0.0, 100.0] && pts.contains(&[60.0, 101.2]) && *pts.last().unwrap() == [150.0, 99.0]);
        assert!(pts.iter().all(|p| (99.0..=101.2).contains(&p[1])));
        assert!(pts.iter().any(|p| p[0] == 30.0 && (p[1] - 100.6).abs() < 1e-9));
        let Prim::Line { pts, dash: Some(_), .. } = &l[1] else { panic!() };
        assert!(pts[0] == [150.0, 99.0] && *pts.last().unwrap() == [210.0, 101.0]);
        assert_eq!(lane_thr(&[Some(0.0), Some(2.0), None, Some(1.0), Some(0.0)], 5.0), 7.5);
        // 스무딩: ±1 봉 거래량 가중(무게 3 인 봉 쪽으로 끌림) · 끝은 있는 봉만 · None 유지 · 무게 0 = 단순 평균 · h 0 = 그대로
        let s = smooth(&[Some(0.0), Some(4.0), Some(8.0), None], &[1.0, 1.0, 2.0, 5.0], 1);
        assert_eq!(s, vec![Some(2.0), Some(5.0), Some(20.0 / 3.0), None]);
        assert_eq!(smooth(&[Some(1.0), Some(3.0)], &[0.0, 0.0], 1), vec![Some(2.0), Some(2.0)]);
        assert_eq!(smooth(&v, &[1.0; 8], 0), v.to_vec());
        // 양성 대조: 1% 문턱에서 꼭지 3개였던 v 가 ±2 봉 스무딩 뒤엔 꺾임이 줄어 꼭지가 줄어든다
        assert!(pivots(&smooth(&v, &[1.0; 8], 2), |_, s| 0.01 * s).0.len() < 3);
    }
}
