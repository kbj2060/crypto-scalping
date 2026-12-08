//! 지그재그 보기(12-08 사용자 «ML 정답지 만들 때 쓴 지그재그를 가격·CVD·거래대금·OI 에 · 바로 말고 단추로») -- 지표 팝업 칩 «지그재그»(inp.rs mcLine.zz · 기본 꺼짐).
//! 꼭지 규칙 = scripts/build_wave3_action_labels_20260531.py::_zigzag_pivots 그대로: 진행 중 극값에서 문턱 이상 반대로 꺾여야 그 극값이 꼭지로 확정.
//! 마지막 확정 꼭지 → 진행 중 극값 → 마지막 값 = 점선(다음 봉에 바뀔 수 있다 -- 확정은 늘 문턱만큼 늦다).
use crate::fp::{Clip, Col, Prim};

thread_local! { static CUR: std::cell::Cell<Option<[f64; 2]>> = const { std::cell::Cell::new(None) }; }
/// lib.rs 가 차트를 그리기 직전에: 칩이 켜졌으면 그 차트 코인의 (가격 꺾임 %, 레인 배수 -- ovl::Par.zz · 지표 팝업 조절 칸) · 꺼졌으면 None
pub fn set(v: Option<[f64; 2]>) { CUR.with(|c| c.set(v)); }
pub fn cur() -> Option<[f64; 2]> { CUR.with(|c| c.get()) }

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

/// 꼭지 → 선(확정 = 실선 · 마지막 확정 꼭지 → 진행 극값 → 마지막 값 = 점선) · xy(i, 값) = 화면 좌표
pub fn lines(v: &[Option<f64>], thr: impl Fn(usize, f64) -> f64, xy: impl Fn(usize, f64) -> [f64; 2], c: Col, lw: f64, clip: Clip) -> Vec<Prim> {
    let (piv, ext) = pivots(v, thr);
    let Some(&last_piv) = piv.last() else { return vec![] };
    let mut out = vec![];
    if piv.len() > 1 { out.push(Prim::Line { pts: piv.iter().map(|&(i, y)| xy(i, y)).collect(), c, a: 0.95, lw, dash: None, clip }); }
    let last = v.iter().enumerate().rev().find_map(|(i, x)| x.filter(|x| x.is_finite()).map(|x| (i, x)));
    let mut tail = vec![xy(last_piv.0, last_piv.1)];
    for (i, y) in ext.into_iter().chain(last) { let p = xy(i, y); if *tail.last().unwrap() != p { tail.push(p); } }
    if tail.len() > 1 { out.push(Prim::Line { pts: tail, c, a: 0.8, lw, dash: Some(4.0), clip }); }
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
        // 선: 확정 3점 실선 + 점선(99 → 101)
        let l = lines(&v, |_, s| 0.01 * s, |i, y| [i as f64, y], Col::Ink, 2.0, Clip::Plot);
        assert!(matches!(&l[0], Prim::Line { pts, dash: None, .. } if pts.len() == 3));
        assert!(matches!(&l[1], Prim::Line { pts, dash: Some(_), .. } if pts == &vec![[5.0, 99.0], [7.0, 101.0]]));
        assert_eq!(lane_thr(&[Some(0.0), Some(2.0), None, Some(1.0), Some(0.0)], 5.0), 7.5);
    }
}
