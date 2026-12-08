//! 지그재그 보기(12-08 사용자 «ML 정답지 만들 때 쓴 지그재그를 가격·CVD·거래대금·OI 에 · 바로 말고 단추로») -- 지표 팝업 칩 «지그재그»(inp.rs mcLine.zz · 기본 꺼짐).
//! 꼭지 규칙 = scripts/build_wave3_action_labels_20260531.py::_zigzag_pivots 그대로: 진행 중 극값에서 문턱 이상 반대로 꺾여야 그 극값이 꼭지로 확정.
//! 마지막 확정 꼭지 → 진행 중 극값 → 마지막 값 = 점선(다음 봉에 바뀔 수 있다 -- 확정은 늘 문턱만큼 늦다).
//! 12-08 사용자 «거래대금 지그재그보다 다른 지그재그에 거래량 가중»: 꼭지는 지난 n 봉 거래량 가중 평균(smooth) 위에서 찾고 · 자리는 실제 값의 최고·최저(lines) -- 거래대금 자체 지그재그는 뺐다.
//! 12-08 사용자 «만들어지는 봉 때문에 움직이는 건 괜찮지만 과거·미래 때문에 전체가 바뀌면 안 된다»: 봉 i 의 판정은 봉 i 까지의 값만 쓴다(평균 = 지난 봉만 · 레인 문턱 = 지난 LANE_N 봉) → 새 봉은 꼭지를 덧붙일 뿐 확정된 꼭지를 바꾸지 못한다(시험 t::add_bar_keeps_past).
use crate::fp::{Clip, Col, Prim};

thread_local! { static CUR: std::cell::Cell<Option<[f64; 3]>> = const { std::cell::Cell::new(None) }; }
/// lib.rs 가 차트를 그리기 직전에: 칩이 켜졌으면 그 차트 코인의 (가격 꺾임 %, 레인 배수, 거래량 가중 봉 수 -- ovl::Par.zz · 지표 팝업 조절 칸) · 꺼졌으면 None
pub fn set(v: Option<[f64; 3]>) { CUR.with(|c| c.set(v)); }
pub fn cur() -> Option<[f64; 3]> { CUR.with(|c| c.get()) }

/// 봉 i 값 = 봉 i 까지 지난 n 봉(값 있는 봉만)의 거래량 가중 평균(VWMA) · 무게 합 0 이면 단순 평균 · 값 없는 봉은 그대로 None · n ≤ 1 이면 원래 값.
/// 지난 봉만 써서 뒤처진다(n 7 ≈ 3 봉) -- 꼭지 자리는 lines 가 실제 최고·최저로 옮긴다.
pub fn smooth(v: &[Option<f64>], w: &[f64], n: usize) -> Vec<Option<f64>> {
    (0..v.len()).map(|i| {
        v[i]?;
        let js = (i + 1).saturating_sub(n.max(1))..=i;
        let (mut sw, mut sx, mut m, mut sp) = (0.0, 0.0, 0.0, 0.0);
        for j in js { if let Some(x) = v[j].filter(|x| x.is_finite()) { let wj = w[j].max(0.0); sw += wj; sx += wj * x; m += 1.0; sp += x; } }
        Some(if sw > 0.0 { sx / sw } else { sp / m })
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

/// 꼭지 찾기(평균 선 s · thr) → 꼭지 자리 = 평균 꼭지 봉에서 거꾸로 n 봉 안(앞 꼭지 다음 봉부터)의 실제 값(raw) 최고·최저 -- 평균이 뒤처진 만큼 되돌려 놓는다.
/// 찾는 봉이 전부 평균 꼭지 봉 이하(= 확정 봉 이전)라 미래를 보지 않는다 → (확정 꼭지, 진행 중 극값)
fn placed(raw: &[Option<f64>], s: &[Option<f64>], n: usize, thr: impl Fn(usize, f64) -> f64) -> (Vec<(usize, f64)>, Option<(usize, f64)>) {
    let (piv, ext) = pivots(s, thr);
    let mut from = 0;
    let mut at = |i: usize, hi: bool| {
        let lo = from.max((i + 1).saturating_sub(n.max(1))).min(i);
        let best = (lo..=i).filter_map(|j| raw[j].filter(|x| x.is_finite()).map(|x| (j, x)))
            .reduce(|a, b| if (hi && b.1 > a.1) || (!hi && b.1 < a.1) { b } else { a }).unwrap_or((i, s[i].unwrap_or(f64::NAN)));
        from = best.0 + 1;
        best
    };
    let mut out = vec![];
    for (k, &(i, y)) in piv.iter().enumerate() {
        let next = piv.get(k + 1).or(ext.as_ref()).map(|e| e.1);
        out.push(at(i, next.is_some_and(|nv| y > nv))); // 꼭지는 번갈아(고·저) -- 다음 꼭지(마지막이면 진행 극값)보다 높으면 고점
    }
    let ext = ext.map(|(i, y)| at(i, piv.last().is_some_and(|p| y > p.1)));
    (out, ext)
}

/// 꼭지 → 곡선(확정 = 실선 · 마지막 확정 꼭지 → 진행 극값 → 마지막 실제 값 = 점선) · raw = 실제 값 · s = 꼭지 찾는 평균 선(smooth · 같은 n) · xy(i, 값) = 화면 좌표
pub fn lines(raw: &[Option<f64>], s: &[Option<f64>], n: usize, thr: impl Fn(usize, f64) -> f64, xy: impl Fn(usize, f64) -> [f64; 2], c: Col, lw: f64, clip: Clip) -> Vec<Prim> {
    let (piv, ext) = placed(raw, s, n, thr);
    let Some(&last_piv) = piv.last() else { return vec![] };
    let mut out = vec![];
    if piv.len() > 1 { out.push(Prim::Line { pts: curve(&piv.iter().map(|&(i, y)| xy(i, y)).collect::<Vec<_>>()), c, a: 0.95, lw, dash: None, clip }); }
    let last = raw.iter().enumerate().rev().find_map(|(i, x)| x.filter(|x| x.is_finite()).map(|x| (i, x)));
    let mut tail = vec![xy(last_piv.0, last_piv.1)];
    for (i, y) in ext.into_iter().chain(last) { let p = xy(i, y); if *tail.last().unwrap() != p { tail.push(p); } }
    if tail.len() > 1 { out.push(Prim::Line { pts: curve(&tail), c, a: 0.8, lw, dash: Some(4.0), clip }); }
    out
}

/// 레인 문턱 지난 봉 수(5분봉 하루) -- ponytail: 고정값 · 30m/1h 봉이면 6·12 일
pub const LANE_N: usize = 288;
/// 봉 i 레인 문턱 = k × 봉 i 까지 지난 n 봉의 «봉당 평균 변동»(앞 봉과 둘 다 값 있을 때 |Δ|) · 그 안에 변동이 없으면 무한(꼭지 없음).
/// 기본 k 5 = 가격 1% ≈ 5분봉 ATR 0.2% × 5 와 같은 비 · 지난 봉만 써서 급등락 봉이 과거 문턱을 못 바꾼다(단순 평균 = n 봉 뒤엔 받기 시작점 영향도 없음).
pub fn lane_thr(v: &[Option<f64>], k: f64, n: usize) -> Vec<f64> {
    let d: Vec<Option<f64>> = (0..v.len()).map(|i| if i == 0 { None } else { v[i].zip(v[i - 1]).map(|(a, b)| (a - b).abs()).filter(|x| x.is_finite()) }).collect();
    let (mut sum, mut cnt) = (0.0, 0usize);
    (0..v.len()).map(|i| {
        if let Some(x) = d[i] { sum += x; cnt += 1; }
        if i >= n { if let Some(x) = d[i - n] { sum -= x; cnt -= 1; } }
        if cnt == 0 { f64::INFINITY } else { k * sum / cnt as f64 }
    }).collect()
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
        // 선(평균 없음 n 1): 확정 3꼭지 실선 곡선 + 점선(99 → 101) -- 곡선은 꼭지를 지나고 · 꼭지 사이 값 범위를 넘지 않고 · 가운데에서 두 꼭지의 중간
        let l = lines(&v, &v, 1, |_, s| 0.01 * s, |i, y| [i as f64 * 30.0, y], Col::Ink, 2.0, Clip::Plot);
        let Prim::Line { pts, dash: None, .. } = &l[0] else { panic!() };
        assert!(pts.len() > 3 && pts[0] == [0.0, 100.0] && pts.contains(&[60.0, 101.2]) && *pts.last().unwrap() == [150.0, 99.0]);
        assert!(pts.iter().all(|p| (99.0..=101.2).contains(&p[1])));
        assert!(pts.iter().any(|p| p[0] == 30.0 && (p[1] - 100.6).abs() < 1e-9));
        let Prim::Line { pts, dash: Some(_), .. } = &l[1] else { panic!() };
        assert!(pts[0] == [150.0, 99.0] && *pts.last().unwrap() == [210.0, 101.0]);
        // 레인 문턱: 지난 2 봉 안 |Δ| 평균 × 5 (None 이웃 = 변동 없음 → 무한)
        assert_eq!(lane_thr(&[Some(0.0), Some(2.0), None, Some(1.0), Some(0.0)], 5.0, 2), vec![f64::INFINITY, 10.0, 10.0, f64::INFINITY, 5.0]);
        // 평균: 지난 2 봉 거래량 가중(무게 2 인 봉 쪽으로 끌림) · 첫 봉은 저 혼자 · None 유지 · 무게 0 = 단순 평균 · n 1 = 그대로
        assert_eq!(smooth(&[Some(0.0), Some(4.0), Some(8.0), None], &[1.0, 1.0, 2.0, 5.0], 2), vec![Some(0.0), Some(2.0), Some(20.0 / 3.0), None]);
        assert_eq!(smooth(&[Some(1.0), Some(3.0)], &[0.0, 0.0], 2), vec![Some(1.0), Some(2.0)]);
        assert_eq!(smooth(&v, &[1.0; 8], 1), v.to_vec());
    }

    /// 평균(n 3)이 뒤처져 평균 꼭지는 봉 3(102.67) · 진행 저점 봉 7(97.33) → 그리는 자리는 실제 고점 봉 2(106) · 실제 저점 봉 6(94) · 꼬리 끝 = 마지막 실제 값
    #[test]
    fn pivot_at_real_extreme() {
        let raw: Vec<Option<f64>> = [100.0, 101.0, 106.0, 101.0, 100.0, 99.0, 94.0, 99.0, 100.0].map(Some).to_vec();
        let s = smooth(&raw, &[1.0; 9], 3);
        assert_eq!(pivots(&s, |_, x| 0.02 * x).0.iter().map(|p| p.0).collect::<Vec<_>>(), vec![0, 3]);
        assert_eq!(placed(&raw, &s, 3, |_, x| 0.02 * x), (vec![(0, 100.0), (2, 106.0)], Some((6, 94.0))));
        let l = lines(&raw, &s, 3, |_, x| 0.02 * x, |i, y| [i as f64 * 30.0, y], Col::Ink, 2.0, Clip::Plot);
        let Prim::Line { pts, .. } = &l[1] else { panic!() };
        assert!(pts[0] == [60.0, 106.0] && pts.contains(&[180.0, 94.0]) && *pts.last().unwrap() == [240.0, 100.0]);
    }

    /// 12-08 사용자 «과거·미래 때문에 전체가 바뀌면 안 된다»: 봉을 하나씩 더할 때(중간에 평소 10배 급등 봉 · 거래량 50배) 확정 꼭지는 덧붙기만 하고 바뀌지 않는다.
    /// 양성 대조: 예전 레인 문턱(전체 평균 × k)이면 같은 시험에서 과거 꼭지가 바뀐다.
    #[test]
    fn add_bar_keeps_past() {
        let (mut x, mut seed) = (100.0, 7u64);
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 11) as f64 / (1u64 << 53) as f64 };
        let (mut raw, mut w) = (vec![], vec![]);
        for i in 0..700 {
            x += (rnd() - 0.5) * 0.6 + if i == 400 { 25.0 } else { 0.0 };
            raw.push(if i % 97 == 50 { None } else { Some(x) });
            w.push(if i == 400 { 50.0 } else { 0.5 + rnd() });
        }
        let run = |t: usize, global: bool| {
            let (r, s) = (&raw[..t], smooth(&raw[..t], &w[..t], 7));
            let k = if global { let g = lane_thr(r, 5.0, usize::MAX); vec![*g.last().unwrap(); t] } else { lane_thr(r, 5.0, LANE_N) };
            placed(r, &s, 7, |i, _| k[i]).0
        };
        let (mut moved, mut grew) = (0, 0);
        for t in 30..raw.len() {
            let (a, b) = (run(t, false), run(t + 1, false));
            assert_eq!(&b[..a.len()], &a[..], "봉 {t} 더했을 때 확정 꼭지가 바뀜");
            grew += (b.len() > a.len()) as usize;
            let (a, b) = (run(t, true), run(t + 1, true));
            moved += (b.len() < a.len() || b[..a.len()] != a[..]) as usize;
        }
        eprintln!("봉 더하기 670번 · 꼭지 늘어난 횟수 {grew} · 대조군(전체 평균) 과거 바뀐 횟수 {moved}");
        assert!(grew > 5, "꼭지가 거의 안 생기면 시험이 헛돈다: {grew}");
        assert!(moved > 0, "양성 대조(전체 평균 문턱)가 바뀌지 않으면 시험이 못 잡는다");
    }
}
