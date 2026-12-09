//! 앞 4시간 MFE(최고 이익) 크기 모델 — 피쳐·예측(12-09 · docs/experiments/mfe4h_walkforward_20261209.md · 5종목 재현 mfe_rescore_x_20261209.md).
//! 피쳐 = rtresearch zzentry feats4 와 **같은 함수**(연구 쪽이 이것을 부른다 → 학습·서빙 파리티). 학습은 rtresearch `zzentry mfe4h-fit`, 여기는 예측만.
//! 입력 = 5분봉 격자(봉 시작 ms · 빈 봉 NaN) · tb = 테이커 매수량 · oi = 봉 시작 시각까지 알려진 OI.
//! 🔴 roll_q 가 «색인 % 12 == 0» 에서만 다시 계산하므로 격자 0번 봉은 정시(UTC 시 경계)여야 연구와 같은 값이 나온다.
use serde::{Deserialize, Serialize};

pub const N: usize = 24;
pub const NAMES: [&str; N] = ["r12", "r48", "r144", "r288", "r864", "r2016", "−SMA288", "−SMA2016", "위치288", "σ48/σ288", "σ288/30일", "압축",
    "cvd12", "cvd48", "cvd288", "oi48", "oi288", "oi/7일", "거래량48", "상대48", "상대288", "자기−상대288", "UTC시", "주말"];
const TW: usize = 2016;
const DAY: i64 = 86_400_000;
const HOUR: i64 = 3_600_000;
const M5: i64 = 300_000;

#[derive(Clone, Default)]
pub struct Bars { pub t: Vec<i64>, pub h: Vec<f64>, pub l: Vec<f64>, pub c: Vec<f64>, pub v: Vec<f64>, pub tb: Vec<f64>, pub oi: Vec<f64> }

/// 5분 격자(정시 시작 · 빈 봉 NaN) · kl = (봉 시작, [h, l, c, v, 테이커 매수]) 오름차순 · oi = (값이 알려진 시각, 값) 오름차순.
/// 봉 t 의 OI = 알려진 시각 ≤ t(봉 시작) 중 마지막 · 1시간 넘게 낡으면 NaN -- 연구 zzentry build 와 같은 규칙(REST openInterestHist 시각 = vision 행 + 5분 = 알려진 시각).
pub fn grid(kl: &[(i64, [f64; 5])], oi: &[(i64, f64)]) -> Bars {
    let mut b = Bars::default();
    let (Some(f), Some(l)) = (kl.first(), kl.last()) else { return b };
    let (mut t, mut i) = ((f.0 + HOUR - 1).div_euclid(HOUR) * HOUR, 0);
    while t <= l.0 {
        while kl.get(i).is_some_and(|r| r.0 < t) { i += 1 }
        let r = if kl.get(i).is_some_and(|r| r.0 == t) { kl[i].1 } else { [f64::NAN; 5] };
        let j = oi.partition_point(|x| x.0 <= t);
        let o = if j > 0 && t - oi[j - 1].0 <= HOUR { oi[j - 1].1 } else { f64::NAN };
        b.t.push(t); b.h.push(r[0]); b.l.push(r[1]); b.c.push(r[2]); b.v.push(r[3]); b.tb.push(r[4]); b.oi.push(o);
        t += M5;
    }
    b
}

/// 봉 t 포함 지난 w 개 표본 표준편차(NaN 뺌 · 절반 미만이면 NaN)
fn roll_sd(x: &[f64], w: usize) -> Vec<f64> {
    let (mut s1, mut s2, mut k) = (0.0, 0.0, 0usize);
    (0..x.len()).map(|t| {
        if x[t].is_finite() { s1 += x[t]; s2 += x[t] * x[t]; k += 1 }
        if t >= w && x[t - w].is_finite() { s1 -= x[t - w]; s2 -= x[t - w] * x[t - w]; k -= 1 }
        if t + 1 < w || 2 * k < w || k < 2 { f64::NAN } else { ((s2 - s1 * s1 / k as f64) / (k as f64 - 1.0)).max(0.0).sqrt() }
    }).collect()
}
fn roll_mean(x: &[f64], w: usize) -> Vec<f64> {
    let (mut s1, mut k) = (0.0, 0usize);
    (0..x.len()).map(|t| {
        if x[t].is_finite() { s1 += x[t]; k += 1 }
        if t >= w && x[t - w].is_finite() { s1 -= x[t - w]; k -= 1 }
        if t + 1 < w || 2 * k < w { f64::NAN } else { s1 / k as f64 }
    }).collect()
}
/// 지난 w 개의 q 분위 -- ponytail: 12봉(1시간)마다 다시 계산하고 그 사이는 앞 값(과거만 봄) · 매 봉 정확히 하려면 순서 통계 트리
fn roll_q(x: &[f64], w: usize, q: f64) -> Vec<f64> {
    let mut out = vec![f64::NAN; x.len()];
    let mut cur = f64::NAN;
    for t in 0..x.len() {
        if t + 1 >= w && t % 12 == 0 {
            let mut v: Vec<f64> = x[t + 1 - w..=t].iter().copied().filter(|v| v.is_finite()).collect();
            cur = if 2 * v.len() < w { f64::NAN } else { let k = ((v.len() - 1) as f64 * q) as usize; *v.select_nth_unstable_by(k, f64::total_cmp).1 };
        }
        out[t] = cur;
    }
    out
}
/// 접두 합(유한 값만)과 유한 개수 -- 창 [t+1-k, t] 평균은 유한 90% 이상일 때만
fn pref(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut s, mut c) = (vec![0.0; x.len() + 1], vec![0.0; x.len() + 1]);
    for i in 0..x.len() { let ok = x[i].is_finite(); s[i + 1] = s[i] + if ok { x[i] } else { 0.0 }; c[i + 1] = c[i] + ok as u8 as f64 }
    (s, c)
}
fn wmean(p: &(Vec<f64>, Vec<f64>), t: usize, k: usize) -> f64 {
    if t + 1 < k { return f64::NAN }
    let c = p.1[t + 1] - p.1[t + 1 - k];
    if c < 0.9 * k as f64 { f64::NAN } else { (p.0[t + 1] - p.0[t + 1 - k]) / c }
}

/// 24 피쳐(봉마다) · me = 이 자산 · ot = 짝 자산(ETH↔BTC · QQQ↔SPY · SOXL→QQQ)
pub fn feats(s: &Bars, ot: &Bars) -> Vec<[f64; N]> {
    let n = s.c.len();
    let back = |k: usize, g: &dyn Fn(usize) -> f64| -> Vec<f64> { (0..n).map(|t| if t < k { f64::NAN } else { g(t) }).collect() };
    let f: Vec<f64> = (0..n).map(|t| 2.0 * s.tb[t] - s.v[t]).collect();
    let r12 = back(12, &|t| s.c[t] / s.c[t - 12] - 1.0);
    let d48 = back(48, &|t| s.oi[t] / s.oi[t - 48] - 1.0);
    let rng48: Vec<f64> = (0..n).map(|t| if t < 47 { f64::NAN } else { let w = t + 1 - 48..=t; (s.h[w.clone()].iter().copied().fold(f64::MIN, f64::max) - s.l[w].iter().copied().fold(f64::MAX, f64::min)) / s.c[t] }).collect();
    let (sd_r12, sd_d48, rq20) = (roll_sd(&r12, TW), roll_sd(&d48, TW), roll_q(&rng48, TW, 0.2));
    let om: std::collections::HashMap<i64, usize> = ot.t.iter().enumerate().map(|(i, t)| (*t, i)).collect();
    let pc = pref(&s.c);
    let lr2: Vec<f64> = (0..n).map(|i| if i == 0 { f64::NAN } else { (s.c[i] / s.c[i - 1]).ln().powi(2) }).collect();
    let pr2 = pref(&lr2);
    let rv288: Vec<f64> = (0..n).map(|t| wmean(&pr2, t, 288).sqrt()).collect();
    let prv = pref(&rv288);
    let pf = pref(&f);
    let pv = pref(&s.v);
    let poi = pref(&s.oi);
    let d288: Vec<f64> = (0..n).map(|t| if t >= 288 { s.oi[t] / s.oi[t - 288] - 1.0 } else { f64::NAN }).collect();
    let sd288 = roll_sd(&d288, TW);
    let v48: Vec<f64> = (0..n).map(|t| wmean(&pv, t, 48) * 48.0).collect();
    let vb48 = roll_mean(&v48, TW);
    let ret = |c: &[f64], t: usize, k: usize| if t >= k { c[t] / c[t - k] - 1.0 } else { f64::NAN };
    (0..n).map(|t| {
        let sd = sd_r12[t];
        let z = |k: usize| ret(&s.c, t, k) / (sd * (k as f64 / 12.0).sqrt());
        let sma = |k: usize| (s.c[t] / wmean(&pc, t, k) - 1.0) / (sd * 12f64.sqrt());
        let pos = if t >= 287 { let w = t + 1 - 288..=t; let (hi, lo) = (s.h[w.clone()].iter().copied().fold(f64::MIN, f64::max), s.l[w].iter().copied().fold(f64::MAX, f64::min)); (s.c[t] - lo) / (hi - lo) } else { f64::NAN };
        let cvd = |k: usize| wmean(&pf, t, k) / wmean(&pv, t, k);
        let j = om.get(&s.t[t]).copied();
        let orr = |k: usize| j.map_or(f64::NAN, |j| ret(&ot.c, j, k));
        let hr = ((s.t[t] / 3_600_000) % 24) as f64;
        let wk = (((s.t[t] / DAY) + 3) % 7 >= 5) as u8 as f64;
        [z(12), z(48), z(144), z(288), z(864), z(2016), sma(288), sma(2016), pos,
         wmean(&pr2, t, 48).sqrt() / rv288[t], rv288[t] / wmean(&prv, t, 8640), rng48[t] / rq20[t],
         cvd(12), cvd(48), cvd(288), d48[t] / sd_d48[t], d288[t] / sd288[t], s.oi[t] / wmean(&poi, t, 2016) - 1.0,
         v48[t] / vb48[t], orr(48), orr(288), ret(&s.c, t, 288) - orr(288), hr, wk]
    }).collect()
}

/// 회귀 나무 마디: 가르기(피쳐, 칸 ≤ b 면 왼쪽, 왼, 오) · 잎(값)
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Node { Sp(usize, u8, usize, usize), Lf(f64) }
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Side { pub base: f64, pub trees: Vec<Vec<Node>> }
/// 자산 하나의 모델(롱·숏 ln(MFE + 1bp) 두 회귀) · cuts = 피쳐별 학습 분위 경계(칸 0 = NaN)
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Model { pub sym: String, pub pair: String, pub train_from_ms: i64, pub train_to_ms: i64, pub rows: usize, pub lr: f64, pub cuts: Vec<Vec<f64>>, pub long: Side, pub short: Side }

pub fn bin_of(x: f64, c: &[f64]) -> u8 { if x.is_finite() { 1 + c.partition_point(|v| *v < x) as u8 } else { 0 } }
pub fn pred_tree(tr: &[Node], x: &[u8]) -> f64 {
    let mut k = 0;
    loop { match tr[k] { Node::Lf(v) => return v, Node::Sp(f, b, l, r) => k = if x[f] <= b { l } else { r } } }
}
impl Model {
    /// (ln MFE_롱 + 1bp, ln MFE_숏 + 1bp) 예측
    pub fn predict(&self, x: &[f64; N]) -> (f64, f64) {
        let b: Vec<u8> = (0..N).map(|f| bin_of(x[f], &self.cuts[f])).collect();
        let side = |s: &Side| s.trees.iter().fold(s.base, |p, t| p + self.lr * pred_tree(t, &b));
        (side(&self.long), side(&self.short))
    }
}
/// ln(MFE + 1bp) → bp
pub fn to_bp(lnm: f64) -> f64 { ((lnm.exp() - 1e-4) * 1e4).max(0.0) }
pub fn pair_of(sym: &str) -> &'static str { match sym { "ETHUSDT" => "BTCUSDT", "BTCUSDT" => "ETHUSDT", "QQQUSDT" => "SPYUSDT", _ => "QQQUSDT" } }

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grid_rules() {
        let k = |t: i64| (t, [1.0, 1.0, t as f64, 1.0, 0.5]);
        // 첫 봉 00:55 → 01:00 부터 · 01:10 빈 봉 NaN · OI 01:00 알려짐 → 01:00·01:05 에 · 02:05 는 1시간 넘어 NaN
        let b = grid(&[k(HOUR - M5), k(HOUR), k(HOUR + M5), k(HOUR + 3 * M5), k(2 * HOUR + M5)], &[(HOUR, 7.0)]);
        assert_eq!(b.t[0], HOUR);
        assert_eq!(b.t.len(), 14);
        assert!(b.c[2].is_nan() && b.c[3] == (HOUR + 3 * M5) as f64);
        assert_eq!((b.oi[0], b.oi[12]), (7.0, 7.0));
        assert!(b.oi[13].is_nan());
    }
    #[test]
    fn predict_and_bins() {
        assert_eq!(bin_of(f64::NAN, &[1.0]), 0);
        assert_eq!((bin_of(0.5, &[1.0, 2.0]), bin_of(1.5, &[1.0, 2.0]), bin_of(9.0, &[1.0, 2.0])), (1, 2, 3));
        let tr = vec![Node::Sp(0, 1, 1, 2), Node::Lf(-1.0), Node::Lf(1.0)];
        let mut cuts = vec![vec![]; N];
        cuts[0] = vec![0.0];
        let m = Model { sym: "X".into(), pair: "Y".into(), train_from_ms: 0, train_to_ms: 0, rows: 0, lr: 0.5, cuts,
            long: Side { base: 2.0, trees: vec![tr.clone()] }, short: Side { base: 0.0, trees: vec![tr.clone(), tr] } };
        let mut x = [f64::NAN; N];
        x[0] = -1.0; // 칸 1 → 왼쪽 −1
        assert_eq!(m.predict(&x), (1.5, -1.0));
        x[0] = 1.0; // 칸 2 → 오른쪽 +1
        assert_eq!(m.predict(&x), (2.5, 1.0));
        let j = serde_json::to_string(&m).unwrap();
        assert_eq!(serde_json::from_str::<Model>(&j).unwrap(), m);
        assert!((to_bp((0.01f64 + 1e-4).ln()) - 100.0).abs() < 1e-9);
    }
}
