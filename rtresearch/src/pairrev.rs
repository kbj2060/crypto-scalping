//! 짝 잔차 되돌림 (docs/prereg/pair_residual_reversion_20261213.md)
//!   rtresearch pairrev <m1t 폴더>   → 표 출력 · <m1t 폴더>/pairrev.md
//! 매 정시: 7일 1h β 잔차 24시간 합 z → 다음 h 잔차 y · E_k = mean_{|z|≥thr}[−sign(z)·y] / sd(y) · + = 되돌림
use crate::fundset::holm2;
use crate::mfex::M;
use crate::Rng;
use std::collections::BTreeMap;
use std::fmt::Write as _;

const PAIRS: [(&str, &str, &str); 3] = [("ETHUSDT", "BTCUSDT", "ETH–BTC"), ("SOXLUSDT", "QQQUSDT", "SOXL–QQQ"), ("QQQUSDT", "SPYUSDT", "QQQ–SPY")];
const HOUR: i64 = 3_600_000;
const HS: [usize; 3] = [4, 24, 1]; // 0·1 = 주 · 2 = 보조
const END: i64 = 1_796_601_600_000; // 2026-12-07 00:00 UTC

pub(crate) struct Ev { day: i64, z: f64, y: [f64; 3], hr: u8 }
pub(crate) struct Pair { ev: Vec<Ev>, sd: [f64; 3] }

/// 정시 가격 열 → 사건 열(모든 정시 · z 는 |z| 거르기 전) + y sd
fn build(pa: &[f64], pb: &[f64], h0: i64) -> Pair {
    let n = pa.len();
    let r = |p: &[f64], i: usize| (p[i] / p[i - 1]).ln();
    let (ra, rb): (Vec<f64>, Vec<f64>) = (1..n).map(|i| (r(pa, i), r(pb, i))).map(|(a, b)| (a, b)).unzip();
    let mut ev = vec![];
    let mut all: [Vec<f64>; 3] = [vec![], vec![], vec![]];
    for i in 168..ra.len() {
        let w: Vec<(f64, f64)> = (i - 167..=i).map(|j| (ra[j], rb[j])).filter(|(a, b)| a.is_finite() && b.is_finite()).collect();
        if w.len() < 135 { continue }
        let k = w.len() as f64;
        let (ma, mb) = (w.iter().map(|x| x.0).sum::<f64>() / k, w.iter().map(|x| x.1).sum::<f64>() / k);
        let vb = w.iter().map(|x| (x.1 - mb).powi(2)).sum::<f64>();
        if vb <= 0.0 { continue }
        let beta = w.iter().map(|x| (x.0 - ma) * (x.1 - mb)).sum::<f64>() / vb;
        let alpha = ma - beta * mb;
        let se = (w.iter().map(|x| (x.0 - alpha - beta * x.1).powi(2)).sum::<f64>() / (k - 2.0)).sqrt();
        if se <= 0.0 { continue }
        let s24: f64 = (i - 23..=i).map(|j| ra[j] - beta * rb[j]).sum();
        let z = s24 / (se * 24f64.sqrt());
        if !z.is_finite() { continue }
        // ra[i] = 정시 i+1 의 1시간 수익 → 결정 정시 인덱스 = i+1
        let t = i + 1;
        let y = HS.map(|h| if t + h < n { (pa[t + h] / pa[t]).ln() - beta * (pb[t + h] / pb[t]).ln() } else { f64::NAN });
        for q in 0..3 { if y[q].is_finite() { all[q].push(y[q]) } }
        ev.push(Ev { day: (h0 + t as i64 * HOUR) / 86_400_000, z, y, hr: ((h0 + t as i64 * HOUR).rem_euclid(86_400_000) / HOUR) as u8 });
    }
    let sd = [0, 1, 2].map(|q| { let v = &all[q]; let m = v.iter().sum::<f64>() / v.len().max(1) as f64; (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64).sqrt() });
    Pair { ev, sd }
}

struct St { e: f64, p: f64, per: Vec<Option<f64>>, bp: Vec<Option<f64>>, n: Vec<usize> }
fn stat(ps: &[Pair], q: usize, thr: f64, keep: &dyn Fn(usize, &Ev) -> bool, plant: &[f64], nb: usize, rng: &mut Rng) -> St {
    let mut by: BTreeMap<i64, Vec<[f64; 3]>> = BTreeMap::new();
    for (k, p) in ps.iter().enumerate() {
        for e in p.ev.iter().filter(|e| e.z.abs() >= thr && e.y[q].is_finite() && keep(k, e)) {
            let v = -e.z.signum() * e.y[q] / p.sd[q] + plant[k];
            let a = &mut by.entry(e.day).or_insert_with(|| vec![[0.0; 3]; ps.len()])[k];
            a[0] += v; a[1] += 1.0; a[2] += v * p.sd[q] * 1e4;
        }
    }
    let days: Vec<Vec<[f64; 3]>> = by.into_values().collect();
    let sum = |pick: &mut dyn FnMut() -> usize| { let mut acc = vec![[0.0; 3]; ps.len()]; for _ in 0..days.len() { let d = &days[pick()]; for k in 0..ps.len() { for j in 0..3 { acc[k][j] += d[k][j] } } } acc };
    let mut ix = 0usize;
    let all = sum(&mut || { ix += 1; ix - 1 });
    let elig: Vec<bool> = all.iter().map(|a| a[1] >= 60.0).collect();
    let est = |a: &[[f64; 3]]| -> f64 { let v: Vec<f64> = a.iter().zip(&elig).filter(|(x, &ok)| ok && x[1] > 0.0).map(|(x, _)| x[0] / x[1]).collect(); if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 } };
    let e = est(&all);
    let le = if days.is_empty() { nb } else { (0..nb).filter(|_| !(est(&sum(&mut || rng.next(days.len()))) > 0.0)).count() };
    St {
        e, p: le as f64 / nb as f64,
        per: all.iter().zip(&elig).map(|(a, &ok)| (ok && a[1] > 0.0).then(|| a[0] / a[1])).collect(),
        bp: all.iter().zip(&elig).map(|(a, &ok)| (ok && a[1] > 0.0).then(|| a[2] / a[1])).collect(),
        n: all.iter().map(|a| a[1] as usize).collect(),
    }
}
fn npos(s: &St) -> (usize, usize) { (s.per.iter().flatten().filter(|x| **x > 0.0).count(), s.per.iter().flatten().count()) }

pub fn run(a: &[String]) {
    let mut ms: BTreeMap<&str, M> = BTreeMap::new();
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] { ms.insert(s, M::load(&format!("{}/m1t_{s}.txt", a[0]))); }
    let ps: Vec<Pair> = PAIRS.iter().map(|&(x, y, nm)| {
        let h0 = crate::zzentry::t0_of(x).max(crate::zzentry::t0_of(y));
        let hrs: Vec<i64> = (0..).map(|k| h0 + k * HOUR).take_while(|&t| t <= END).collect();
        let px = |m: &M| hrs.iter().map(|&t| m.at(t).map_or(f64::NAN, |i| m.c[i])).collect::<Vec<_>>();
        let p = build(&px(&ms[x]), &px(&ms[y]), h0);
        eprintln!("{nm}: 정시 {} · |z|≥1.5 {} · sd 4h {:.1}bp 24h {:.1}bp", p.ev.len(), p.ev.iter().filter(|e| e.z.abs() >= 1.5).count(), p.sd[0] * 1e4, p.sd[1] * 1e4);
        p
    }).collect();
    let md = report(&ps, &["ETH–BTC", "SOXL–QQQ", "QQQ–SPY"], "# 짝 잔차 되돌림 결과 원표 (사전등록 docs/prereg/pair_residual_reversion_20261213.md)", 0x9a12_0e5e_2026_1213, &[]);
    std::fs::write(format!("{}/pairrev.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 단일 종목: 정시 신호 sig → 직전 30일(720개, 자기 제외) z · 저장 z = flip ? −z : z (stat 는 −sign(z)·y 를 셈)
fn from_signal(pa: &[f64], sig: &[f64], h0: i64, flip: bool, d0: i64) -> Pair { from_signal_min(pa, sig, h0, flip, d0, 576) }
fn from_signal_min(pa: &[f64], sig: &[f64], h0: i64, flip: bool, d0: i64, min: usize) -> Pair {
    let n = pa.len();
    let mut ev = vec![];
    let mut all: [Vec<f64>; 3] = [vec![], vec![], vec![]];
    for t in 720..n {
        if !sig[t].is_finite() || !pa[t].is_finite() || (h0 + t as i64 * HOUR) / 86_400_000 < d0 { continue }
        let w: Vec<f64> = sig[t - 720..t].iter().copied().filter(|x| x.is_finite()).collect();
        if w.len() < min { continue }
        let m = w.iter().sum::<f64>() / w.len() as f64;
        let sd = (w.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (w.len() - 1) as f64).sqrt();
        if sd <= 0.0 { continue }
        let z = (sig[t] - m) / sd;
        let y = HS.map(|h| if t + h < n { (pa[t + h] / pa[t]).ln() } else { f64::NAN });
        for q in 0..3 { if y[q].is_finite() { all[q].push(y[q]) } }
        ev.push(Ev { day: (h0 + t as i64 * HOUR) / 86_400_000, z: if flip { -z } else { z }, y, hr: ((h0 + t as i64 * HOUR).rem_euclid(86_400_000) / HOUR) as u8 });
    }
    let sd = [0, 1, 2].map(|q| { let v = &all[q]; let m = v.iter().sum::<f64>() / v.len().max(1) as f64; (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64).sqrt() });
    Pair { ev, sd }
}

/// 상위 트레이더 vs 군중 롱숏비 엇갈림 (docs/prereg/smart_retail_divergence_20261213.md)
///   rtresearch smartdiv <m1t 폴더> <metrics 폴더>
pub fn run_smartdiv(a: &[String]) {
    const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    let (mut ps, mut rv) = (vec![], vec![]);
    for s in SYMS {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let [_, crowd, top, _] = crate::mfex::metrics(&a[1], s);
        let h0 = crate::zzentry::t0_of(s) - 31 * 86_400_000; // z 창 30일 + 24h 변화 적재(사건은 t0 부터)
        let hrs: Vec<i64> = (0..).map(|k| h0 + k * HOUR).take_while(|&t| t <= END).collect();
        let pa: Vec<f64> = hrs.iter().map(|&t| m.at(t).map_or(f64::NAN, |i| m.c[i])).collect();
        let lv = |x: &[(i64, f64)], t: i64| crate::mfex::asof(x, t, 30 * 60_000).filter(|v| *v > 0.0).map_or(f64::NAN, f64::ln);
        let d: Vec<f64> = hrs.iter().map(|&t| (lv(&top, t) - lv(&top, t - 24 * HOUR)) - (lv(&crowd, t) - lv(&crowd, t - 24 * HOUR))).collect();
        let r24: Vec<f64> = (0..pa.len()).map(|i| if i >= 24 { (pa[i] / pa[i - 24]).ln() } else { f64::NAN }).collect();
        let t0 = crate::zzentry::t0_of(s) / 86_400_000;
        let p = from_signal(&pa, &d, h0, true, t0);
        eprintln!("{s}: 정시 {} · |z|≥1.5 {}", p.ev.len(), p.ev.iter().filter(|e| e.z.abs() >= 1.5).count());
        ps.push(p);
        rv.push(from_signal(&pa, &r24, h0, false, t0));
    }
    let md = report(&ps, &["ETH", "BTC", "SOXL", "QQQ", "SPY"], "# 상위 vs 군중 롱숏비 엇갈림 결과 원표 (사전등록 docs/prereg/smart_retail_divergence_20261213.md)", 0x5a42_7d17_2026_1213, &[("되돌림 대리(지난 24h 수익 z 반대)".into(), rv)]);
    std::fs::write(format!("{}/smartdiv.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 30일 고점 근접도 (docs/prereg/high_anchor_20261213.md)
///   rtresearch hianchor <m1t 폴더>
pub fn run_hianchor(a: &[String]) {
    let (mut ps, mut mo) = (vec![], vec![]);
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let h0 = crate::zzentry::t0_of(s) - 61 * 86_400_000; // 고점 창 30일 + z 창 30일 적재
        let pa: Vec<f64> = (0..).map(|k| h0 + k * HOUR).take_while(|&t| t <= END).map(|t| m.at(t).map_or(f64::NAN, |i| m.c[i])).collect();
        let anc: Vec<f64> = (0..pa.len()).map(|i| {
            if i < 719 || !pa[i].is_finite() { return f64::NAN }
            let w: Vec<f64> = pa[i - 719..=i].iter().copied().filter(|x| x.is_finite()).collect();
            if w.len() < 576 { return f64::NAN }
            (pa[i] / w.iter().copied().fold(f64::MIN, f64::max)).ln()
        }).collect();
        let r7: Vec<f64> = (0..pa.len()).map(|i| if i >= 168 { (pa[i] / pa[i - 168]).ln() } else { f64::NAN }).collect();
        let t0 = crate::zzentry::t0_of(s) / 86_400_000;
        let p = from_signal(&pa, &anc, h0, true, t0);
        eprintln!("{s}: 정시 {} · |z|≥1.5 {}", p.ev.len(), p.ev.iter().filter(|e| e.z.abs() >= 1.5).count());
        ps.push(p);
        mo.push(from_signal(&pa, &r7, h0, true, t0));
    }
    let md = report(&ps, &["ETH", "BTC", "SOXL", "QQQ", "SPY"], "# 30일 고점 근접도 결과 원표 (사전등록 docs/prereg/high_anchor_20261213.md)", 0x41c4_0a9c_2026_1213, &[("모멘텀 대리(지난 7일 수익 z · + 이어짐)".into(), mo)]);
    std::fs::write(format!("{}/hianchor.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 거래대금 충격 (docs/prereg/volume_shock_premium_20261213.md)
///   rtresearch volprem <m1t 폴더>
pub fn run_volprem(a: &[String]) {
    let (mut ps, mut p4) = (vec![], vec![]);
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        // 분 거래대금 누적합 · 실제 봉 수 누적합
        let mut cq = vec![0.0f64; m.n() + 1];
        let mut cr = vec![0usize; m.n() + 1];
        for i in 0..m.n() { let ok = m.real[i] && m.c[i].is_finite(); cq[i + 1] = cq[i] + if ok { m.v[i] * m.c[i] } else { 0.0 }; cr[i + 1] = cr[i] + ok as usize }
        let h0 = crate::zzentry::t0_of(s) - 31 * 86_400_000;
        let hrs: Vec<i64> = (0..).map(|k| h0 + k * HOUR).take_while(|&t| t <= END).collect();
        let pa: Vec<f64> = hrs.iter().map(|&t| m.at(t).map_or(f64::NAN, |i| m.c[i])).collect();
        // 분 [t−L, t) = 인덱스 at(t)+1−L ..= at(t)
        let vol = |t: i64, l: usize| -> f64 {
            let Some(e) = m.at(t) else { return f64::NAN };
            if e + 1 < l { return f64::NAN }
            let b = e + 1 - l;
            if (cr[e + 1] - cr[b]) * 5 < l * 4 { return f64::NAN }
            let q = cq[e + 1] - cq[b];
            if q > 0.0 { q.ln() } else { f64::NAN }
        };
        let t0 = crate::zzentry::t0_of(s) / 86_400_000;
        let p = from_signal(&pa, &hrs.iter().map(|&t| vol(t, 1440)).collect::<Vec<_>>(), h0, true, t0);
        eprintln!("{s}: 정시 {} · |z|≥1.5 {}", p.ev.len(), p.ev.iter().filter(|e| e.z.abs() >= 1.5).count());
        ps.push(p);
        p4.push(from_signal(&pa, &hrs.iter().map(|&t| vol(t, 240)).collect::<Vec<_>>(), h0, true, t0));
    }
    let md = report(&ps, &["ETH", "BTC", "SOXL", "QQQ", "SPY"], "# 거래대금 충격 결과 원표 (사전등록 docs/prereg/volume_shock_premium_20261213.md)", 0x7a1b_9e3d_2026_1213, &[("4시간 거래대금".into(), p4)]);
    std::fs::write(format!("{}/volprem.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 장중 주기성 (docs/prereg/intraday_periodicity_20261213.md)
///   rtresearch periodic <m1t 폴더> -- 부호를 y 에 접어 넣음: z = −2(상수) · y[q] = sign(S_L)·r/sd_칸 · sd = 1
pub fn run_periodic(a: &[String]) {
    let mut ps = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let d0 = crate::zzentry::t0_of(s) / 86_400_000;
        let d1 = END / 86_400_000; // 배타
        let nd = (d1 - d0) as usize;
        let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
        // r[d][k]
        let r: Vec<[f64; 48]> = (0..nd).map(|j| { let base = (d0 + j as i64) * 86_400_000; std::array::from_fn(|k| { let t = base + k as i64 * 1_800_000; (px(t + 1_800_000) / px(t)).ln() }) }).collect();
        let sdk: [f64; 48] = std::array::from_fn(|k| { let v: Vec<f64> = r.iter().map(|x| x[k]).filter(|x| x.is_finite()).collect(); let mu = v.iter().sum::<f64>() / v.len() as f64; (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt() });
        let sig = |j: usize, k: usize, l: usize| -> f64 {
            if j < l { return f64::NAN }
            let v: Vec<f64> = (1..=l).map(|q| r[j - q][k]).filter(|x| x.is_finite()).collect();
            if v.len() * 4 < l * 3 { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
        };
        let mut ev = vec![];
        for j in 0..nd { for k in 0..48 {
            let y = r[j][k] / sdk[k];
            if !y.is_finite() || sdk[k] <= 0.0 { continue }
            let f = |l: usize| { let s = sig(j, k, l); if s.is_finite() && s != 0.0 { s.signum() * y } else { f64::NAN } };
            let yy = [f(5), f(20), f(1)];
            if yy.iter().all(|x| x.is_nan()) { continue }
            ev.push(Ev { day: d0 + j as i64, z: -2.0, y: yy, hr: (k / 2) as u8 });
        } }
        eprintln!("{s}: 칸-날 {}", ev.len());
        ps.push(Pair { ev, sd: [1.0; 3] });
    }
    let md = report(&ps, &["ETH", "BTC", "SOXL", "QQQ", "SPY"], "# 장중 주기성 결과 원표 (사전등록 docs/prereg/intraday_periodicity_20261213.md) -- «4시간» = L5 · «24시간» = L20 · 보조 «1h» = L1 · bp 열은 sd×1e4", 0x3c51_b0d2_2026_1213, &[]);
    std::fs::write(format!("{}/periodic.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 장중 모멘텀 (docs/prereg/market_intraday_momentum_20261213.md)
///   rtresearch imom <m1t 폴더> <VIX.csv> -- y[q] = sign(P_q)·y/sd(y) · z = −2 · sd = 1
pub fn run_imom(a: &[String]) {
    use crate::optfree::et_ms;
    let cal: Vec<i64> = std::fs::read_to_string(&a[1]).unwrap().lines().skip(1).filter_map(|l| {
        let s = l.split(',').next()?;
        let n = |x: usize, y: usize| s.get(x..y)?.parse::<i64>().ok();
        Some(rtbase::days_from_civil(n(6, 10)?, n(0, 2)?, n(3, 5)?))
    }).collect();
    let dend = END / 86_400_000; // 2026-12-07 배타
    let mut ps = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
        let ret = |x: i64, y: i64| (px(y) / px(x)).ln();
        let d0 = crate::zzentry::t0_of(s) / 86_400_000;
        let stock = !matches!(s, "ETHUSDT" | "BTCUSDT");
        // (날, P1, P2, y)
        let rows: Vec<(i64, f64, f64, f64)> = if stock {
            cal.windows(2).filter(|w| w[1] >= d0 && w[1] < dend).map(|w| { let (p, d) = (w[0], w[1]); (d, ret(et_ms(p, 16, 0), et_ms(d, 10, 0)), ret(et_ms(d, 15, 0), et_ms(d, 15, 30)), ret(et_ms(d, 15, 30), et_ms(d, 16, 0))) }).collect()
        } else {
            (d0..dend).map(|d| { let b = d * 86_400_000; let hm = |h: i64, mi: i64| b + h * 3_600_000 + mi * 60_000; (d, ret(b, hm(0, 30)), ret(hm(23, 0), hm(23, 30)), ret(hm(23, 30), hm(24, 0))) }).collect()
        };
        let ys: Vec<f64> = rows.iter().map(|r| r.3).filter(|x| x.is_finite()).collect();
        let mu = ys.iter().sum::<f64>() / ys.len() as f64;
        let sd = (ys.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (ys.len() - 1) as f64).sqrt();
        let f = |p: f64, y: f64| if p.is_finite() && p != 0.0 && y.is_finite() { p.signum() * y / sd } else { f64::NAN };
        let ev: Vec<Ev> = rows.iter().map(|&(d, p1, p2, y)| Ev { day: d, z: -2.0, y: [f(p1, y), f(p2, y), f(p1 + p2, y)], hr: 0 }).collect();
        eprintln!("{s}: 날 {} · y sd {:.1}bp", ev.len(), sd * 1e4);
        ps.push(Pair { ev, sd: [1.0; 3] });
    }
    let md = report(&ps, &["ETH", "BTC", "SOXL", "QQQ", "SPY"], "# 장중 모멘텀 결과 원표 (사전등록 docs/prereg/market_intraday_momentum_20261213.md) -- «4시간» = P1 · «24시간» = P2 · 보조 «1h» = P1+P2 · bp 열은 sd×1e4", 0x1e0e_7c55_2026_1213, &[]);
    std::fs::write(format!("{}/imom.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 실현 왜도 (docs/prereg/realized_skewness_20261213.md)
///   rtresearch rskew <m1t 폴더>
pub fn run_rskew(a: &[String]) {
    let ps = rskew_pairs(&a[0], false, 0, END);
    let md = report(&ps, &["ETH", "BTC", "SOXL", "QQQ", "SPY"], "# 실현 왜도 결과 원표 (사전등록 docs/prereg/realized_skewness_20261213.md)", 0x5e3e_4a11_2026_1213, &[]);
    std::fs::write(format!("{}/rskew.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 통과 뒤 다른 경로 점검(사후 · 판정 바꾸지 않음): ① 왜도 독립 재계산 ② 주 블록 재표집 ③ 하루 한 시각만(겹침 없음) ④ 크립토·주식 따로
pub fn run_rskew_check(a: &[String]) {
    let ps = rskew_pairs(&a[0], true, 0, END);
    let all = |_: usize, _: &Ev| true;
    let z0 = vec![0.0; 5];
    let mut rng = Rng(0xc4ec_0001);
    let mut md = String::from("# 실현 왜도 사후 점검 (판정 바꾸지 않음)\n\n| 판 | 24h 묶음 E (단측 p) · 종목 E · 사건 |\n|---|---|\n");
    let mut row = |nm: String, s: St| { writeln!(md, "| {nm} | {:+.3} ({:.3}) · {} · {} |", s.e, s.p, s.per.iter().map(|x| x.map_or("—".into(), |v| format!("{v:+.3}"))).collect::<Vec<_>>().join("/"), s.n.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("/")).unwrap() };
    row("원판(날 블록)".into(), stat(&ps, 1, 1.5, &all, &z0, 2000, &mut rng));
    let wk: Vec<Pair> = ps.iter().map(|p| Pair { ev: p.ev.iter().map(|e| Ev { day: e.day.div_euclid(7), z: e.z, y: e.y, hr: e.hr }).collect(), sd: p.sd }).collect();
    row("주 블록 재표집".into(), stat(&wk, 1, 1.5, &all, &z0, 2000, &mut rng));
    let mo: Vec<Pair> = ps.iter().map(|p| Pair { ev: p.ev.iter().map(|e| Ev { day: e.day.div_euclid(28), z: e.z, y: e.y, hr: e.hr }).collect(), sd: p.sd }).collect();
    row("4주 블록 재표집".into(), stat(&mo, 1, 1.5, &all, &z0, 2000, &mut rng));
    for h in [0u32, 6, 12, 15, 18, 21] {
        let one: Vec<Pair> = ps.iter().map(|p| Pair { ev: p.ev.iter().filter(|e| e.hr as u32 == h).map(|e| Ev { day: e.day, z: e.z, y: e.y, hr: e.hr }).collect(), sd: p.sd }).collect();
        row(format!("하루 한 번 {h:02}시 UTC(겹침 없음)"), stat(&one, 1, 1.5, &all, &z0, 2000, &mut rng));
    }
    let only = |keep: [bool; 5]| -> Vec<Pair> { ps.iter().zip(keep).map(|(p, k)| Pair { ev: if k { p.ev.iter().map(|e| Ev { day: e.day, z: e.z, y: e.y, hr: e.hr }).collect() } else { vec![] }, sd: p.sd }).collect() };
    row("크립토만(ETH·BTC)".into(), stat(&only([true, true, false, false, false]), 1, 1.5, &all, &z0, 2000, &mut rng));
    row("주식만(SOXL·QQQ·SPY)".into(), stat(&only([false, false, true, true, true]), 1, 1.5, &all, &z0, 2000, &mut rng));
    std::fs::write(format!("{}/rskew_check.md", a[0]), &md).unwrap();
    println!("{md}");
}

fn rskew_pairs(dir: &str, check: bool, d_from: i64, end: i64) -> Vec<Pair> {
    let mut ps = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{dir}/m1t_{s}.txt"));
        // 분 로그수익 누적합(2·3제곱·개수) -- r_i = ln c_i / c_{i−1}, 둘 다 실제 봉일 때만
        let n = m.n();
        let (mut c2, mut c3, mut cn) = (vec![0.0f64; n + 1], vec![0.0f64; n + 1], vec![0usize; n + 1]);
        for i in 0..n {
            let r = if i > 0 && m.real[i] && m.real[i - 1] { (m.c[i] / m.c[i - 1]).ln() } else { f64::NAN };
            let ok = r.is_finite();
            c2[i + 1] = c2[i] + if ok { r * r } else { 0.0 };
            c3[i + 1] = c3[i] + if ok { r * r * r } else { 0.0 };
            cn[i + 1] = cn[i] + ok as usize;
        }
        let h0 = crate::zzentry::t0_of(s) - 31 * 86_400_000;
        let hrs: Vec<i64> = (0..).map(|k| h0 + k * HOUR).take_while(|&t| t <= end).collect();
        let pa: Vec<f64> = hrs.iter().map(|&t| m.at(t).map_or(f64::NAN, |i| m.c[i])).collect();
        let sk: Vec<f64> = hrs.iter().map(|&t| {
            let Some(e) = m.at(t) else { return f64::NAN };
            if e + 1 < 1440 { return f64::NAN }
            let b = e + 1 - 1440;
            let k = cn[e + 1] - cn[b];
            let (s2, s3) = (c2[e + 1] - c2[b], c3[e + 1] - c3[b]);
            if k * 5 < 1440 * 4 || s2 <= 0.0 { return f64::NAN }
            (k as f64).sqrt() * s3 / s2.powf(1.5)
        }).collect();
        if check {
            // ① 독립 재계산: 다른 경로(분 하나씩 at() 로 직접) 50 시각
            let mut rg = Rng(0x5eed ^ s.len() as u64);
            let (mut nchk, mut worst) = (0, 0.0f64);
            for _ in 0..200 {
                let j = rg.next(hrs.len());
                if !sk[j].is_finite() { continue }
                let t = hrs[j];
                let mut v = vec![];
                for k in 0..1440i64 {
                    let (a1, a0) = (m.at(t - k * 60_000), m.at(t - (k + 1) * 60_000));
                    if let (Some(x), Some(y)) = (a1, a0) { if m.real[x] && m.real[y] { v.push((m.c[x] / m.c[y]).ln()) } }
                }
                let (q2, q3): (f64, f64) = (v.iter().map(|r| r * r).sum(), v.iter().map(|r| r * r * r).sum());
                let alt = (v.len() as f64).sqrt() * q3 / q2.powf(1.5);
                worst = worst.max((alt - sk[j]).abs());
                nchk += 1;
                if nchk == 50 { break }
            }
            eprintln!("{s}: 왜도 독립 재계산 {nchk}개 · 최대 차 {worst:.2e}");
        }
        let t0 = (crate::zzentry::t0_of(s) / 86_400_000).max(d_from);
        let p = from_signal(&pa, &sk, h0, false, t0);
        eprintln!("{s}: 정시 {} · |z|≥1.5 {}", p.ev.len(), p.ev.iter().filter(|e| e.z.abs() >= 1.5).count());
        ps.push(p);
    }
    ps
}

/// 실현 왜도 전진 판정(docs/prereg/realized_skewness_fwd_20261213.md · 동결)
///   rtresearch rskew-fwd <m1t 폴더(새로 받은 1분봉)> <끝 YYYY-MM-DD(배타)>
/// 사건 = 결정 정시 ≥ 2026-12-07 · y 는 끝 전에 완결된 것만(from_signal 이 끝 밖 y 를 NaN 으로) · 주 = 주식 3종 24h 묶음
pub fn run_rskew_fwd(a: &[String]) {
    let w: Vec<i64> = a[1].split('-').map(|x| x.parse().unwrap()).collect();
    let end = rtbase::days_from_civil(w[0], w[1], w[2]) * 86_400_000;
    let ps = rskew_pairs(&a[0], false, rtbase::days_from_civil(2026, 12, 7), end);
    let all = |_: usize, _: &Ev| true;
    let stocks: Vec<Pair> = ps.iter().enumerate().map(|(i, p)| Pair { ev: if i >= 2 { p.ev.iter().map(|e| Ev { day: e.day, z: e.z, y: e.y, hr: e.hr }).collect() } else { vec![] }, sd: p.sd }).collect();
    let mut rng = Rng(0xf0d5_4e3e_2026_1213);
    let z0 = vec![0.0; 5];
    let (st, al) = (stat(&stocks, 1, 1.5, &all, &z0, 2000, &mut rng), stat(&ps, 1, 1.5, &all, &z0, 2000, &mut rng));
    let f = |s: &St| format!("{:+.3} (단측 p {:.3}) · 종목 {} · 사건 {}", s.e, s.p, s.per.iter().map(|x| x.map_or("—".into(), |v| format!("{v:+.3}"))).collect::<Vec<_>>().join("/"), s.n.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("/"));
    println!("# 실현 왜도 전진 (결정 2026-12-07 ~ {})\n\n- 주(주식 3종 24h): {}\n- 참고(5종목 24h): {}", a[1], f(&st), f(&al));
}

/// 1분 점프 되돌림 (docs/prereg/minute_jump_reversal_20261213.md)
///   rtresearch jumprev <m1t 폴더> -- y = [15분, 60분, 5분] · 기준가 c_{i+1}
pub fn run_jumprev(a: &[String]) {
    let mut ps = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let n = m.n();
        let r: Vec<f64> = (0..n).map(|i| if i > 0 && m.real[i] && m.real[i - 1] { (m.c[i] / m.c[i - 1]).ln() } else { f64::NAN }).collect();
        let (mut c2, mut cn) = (vec![0.0f64; n + 1], vec![0usize; n + 1]);
        for i in 0..n { let ok = r[i].is_finite(); c2[i + 1] = c2[i] + if ok { r[i] * r[i] } else { 0.0 }; cn[i + 1] = cn[i] + ok as usize; }
        let i0 = ((crate::zzentry::t0_of(s) - m.t0) / 60_000).max(1440) as usize;
        let iend = ((END - m.t0) / 60_000) as usize; // c_j 는 [t0+j분, +1분) 봉 → 종가가 END 이전인 j < iend
        let mut ev = vec![];
        for i in i0..n.saturating_sub(62).min(iend.saturating_sub(62)) {
            if !r[i].is_finite() || r[i] == 0.0 { continue }
            let k = cn[i] - cn[i - 1440];
            if k * 5 < 1440 * 4 { continue }
            let sg = ((c2[i] - c2[i - 1440]) / k as f64).sqrt();
            if sg <= 0.0 { continue }
            let kk = r[i].abs() / sg;
            if kk < 4.0 * 1.0 / 1.5 { continue } // 가장 낮은 보조 문턱(|z|≥1 ⇔ k≥2.67)
            let b = m.c[i + 1];
            let y = [15usize, 60, 5].map(|h| (m.c[i + 1 + h] / b).ln());
            let t = m.t0 + (i as i64 + 2) * 60_000; // 결정 시각 = 분 i+1 종가
            ev.push(Ev { day: t.div_euclid(86_400_000), z: r[i].signum() * kk * 1.5 / 4.0, y, hr: (t.rem_euclid(86_400_000) / HOUR) as u8 });
        }
        let main: Vec<&Ev> = ev.iter().filter(|e| e.z.abs() >= 1.5).collect();
        let sd = [0, 1, 2].map(|q| { let v: Vec<f64> = main.iter().map(|e| e.y[q]).filter(|x| x.is_finite()).collect(); let mu = v.iter().sum::<f64>() / v.len().max(1) as f64; (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64).sqrt() });
        eprintln!("{s}: 사건 k≥2.67 {} · k≥4 {} · sd 15m {:.1}bp 60m {:.1}bp", ev.len(), main.len(), sd[0] * 1e4, sd[1] * 1e4);
        ps.push(Pair { ev, sd });
    }
    let md = report(&ps, &["ETH", "BTC", "SOXL", "QQQ", "SPY"], "# 1분 점프 되돌림 결과 원표 (사전등록 docs/prereg/minute_jump_reversal_20261213.md) -- «4시간» = 15분 · «24시간» = 60분 · 보조 «1h» = 5분 · |z| 1/1.5/2 = k 2.67/4/5.33", 0x1a3b_0e7e_2026_1213, &[]);
    std::fs::write(format!("{}/jumprev.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 코인↔주식 선물 5분 선행 (docs/prereg/cross_market_leadlag_20261213.md)
///   rtresearch leadlag <m1t 폴더> -- y = [5분, 15분, 60분] · 기준가 P_F(τ+1분) · 저장 z = −z_L (stat 는 −sign(z)·y)
pub fn run_leadlag(a: &[String]) {
    use crate::optfree::et_ms;
    let mut ms: BTreeMap<&str, M> = BTreeMap::new();
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] { ms.insert(s, M::load(&format!("{}/m1t_{s}.txt", a[0]))); }
    // σ5 용 1분 수익 제곱 누적합
    let cum = |m: &M| { let n = m.n(); let (mut c2, mut cn) = (vec![0.0f64; n + 1], vec![0usize; n + 1]); for i in 0..n { let r = if i > 0 && m.real[i] && m.real[i - 1] { (m.c[i] / m.c[i - 1]).ln() } else { f64::NAN }; let ok = r.is_finite(); c2[i + 1] = c2[i] + if ok { r * r } else { 0.0 }; cn[i + 1] = cn[i] + ok as usize; } (c2, cn) };
    let cs: BTreeMap<&str, (Vec<f64>, Vec<usize>)> = ms.iter().map(|(k, m)| (*k, cum(m))).collect();
    // z_X(τ) = r5/σ5 -- τ 에 끝나는 봉 e = at(τ) · τ−5분 봉 b = at(τ−5분) · 둘 다 실제 봉
    let z5 = |s: &str, t: i64| -> f64 {
        let (m, (c2, cn)) = (&ms[s], &cs[s]);
        let (Some(e), Some(b)) = (m.at(t), m.at(t - 300_000)) else { return f64::NAN };
        if !m.real[e] || !m.real[b] || e < 1440 { return f64::NAN }
        let w0 = b + 1 - 1440; // 창 = r 인덱스 [b+1−1440, b+1) -- 자기 5분 창 이전
        let k = cn[b + 1] - cn[w0];
        if k * 5 < 1440 * 4 { return f64::NAN }
        let s5 = (5.0 * (c2[b + 1] - c2[w0]) / k as f64).sqrt();
        if s5 > 0.0 { (m.c[e] / m.c[b]).ln() / s5 } else { f64::NAN }
    };
    let units = [("ETHUSDT", "QQQUSDT"), ("BTCUSDT", "QQQUSDT"), ("SOXLUSDT", "BTCUSDT"), ("QQQUSDT", "BTCUSDT"), ("SPYUSDT", "BTCUSDT")];
    let (mut main, mut own, mut rth, mut off) = (vec![], vec![], vec![], vec![]);
    for (f, l) in units {
        let t0 = crate::zzentry::t0_of(f).max(crate::zzentry::t0_of(l)) + 2 * 86_400_000; // σ 창 하루 + 여유
        let mf = &ms[f];
        let (mut el, mut eo, mut ein, mut eout) = (vec![], vec![], vec![], vec![]);
        let mut t = t0 - t0.rem_euclid(300_000);
        while t + 62 * 60_000 <= END {
            let ok = mf.at(t).is_some_and(|i| mf.real[i]);
            if ok {
                let p0 = mf.at(t + 60_000).map(|i| mf.c[i]);
                let y = [5i64, 15, 60].map(|h| match (p0, mf.at(t + 60_000 + h * 60_000)) { (Some(b), Some(j)) => (mf.c[j] / b).ln(), _ => f64::NAN });
                let (day, hr) = (t.div_euclid(86_400_000), (t.rem_euclid(86_400_000) / HOUR) as u8);
                let d = day; let wd = (d + 4).rem_euclid(7); let in_rth = (1..=5).contains(&wd) && t >= et_ms(d, 9, 30) && t < et_ms(d, 16, 0); // ponytail: 미국 휴일은 무시(보조 칸만)
                let zl = z5(l, t);
                if zl.is_finite() && zl.abs() >= 1.0 { let e = Ev { day, z: -zl, y, hr }; if in_rth { ein.push(Ev { ..e }) } else { eout.push(Ev { ..e }) } el.push(e); }
                let zo = z5(f, t);
                if zo.is_finite() && zo.abs() >= 1.0 { eo.push(Ev { day, z: -zo, y, hr }) }
            }
            t += 300_000;
        }
        let sd = |ev: &[Ev]| [0, 1, 2].map(|q| { let v: Vec<f64> = ev.iter().filter(|e| e.z.abs() >= 1.5).map(|e| e.y[q]).filter(|x| x.is_finite()).collect(); let mu = v.iter().sum::<f64>() / v.len().max(1) as f64; (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64).sqrt() });
        let sl = sd(&el);
        eprintln!("{f}←{l}: 사건 |z|≥1 {} · ≥1.5 {} · 정규장 {} · 장외 {} · sd 5m {:.1}bp 15m {:.1}bp", el.len(), el.iter().filter(|e| e.z.abs() >= 1.5).count(), ein.len(), eout.len(), sl[0] * 1e4, sl[1] * 1e4);
        main.push(Pair { ev: el, sd: sl });
        own.push(Pair { sd: sd(&eo), ev: eo });
        rth.push(Pair { ev: ein, sd: sl });
        off.push(Pair { ev: eout, sd: sl });
    }
    let md = report(&main, &["ETH←QQQ", "BTC←QQQ", "SOXL←BTC", "QQQ←BTC", "SPY←BTC"], "# 코인↔주식 선물 5분 선행 결과 원표 (사전등록 docs/prereg/cross_market_leadlag_20261213.md) -- «4시간» = 5분 · «24시간» = 15분 · 보조 «1h» = 60분 · extra 4h/24h = 5분/15분", 0x1ead_1a90_2026_1213, &[("위약: 자기 5분 수익".into(), own), ("정규장 안".into(), rth), ("정규장 밖".into(), off)]);
    std::fs::write(format!("{}/leadlag.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 시간가변 자기상관 (docs/prereg/adaptive_autocorr_20261213.md)
///   rtresearch acreg <m1t 폴더> -- y = [1h, 4h, 24h] · 저장 z = −d·|r|/σ (stat 는 −sign(z)·y)
pub fn run_acreg(a: &[String]) {
    let (mut main, mut fixed, mut zero) = (vec![], vec![], vec![]);
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let h0 = m.t0 + HOUR;
        let hrs: Vec<i64> = (0..).map(|k| h0 + k * HOUR).take_while(|&t| t <= END).collect();
        let pa: Vec<f64> = hrs.iter().map(|&t| m.at(t).map_or(f64::NAN, |i| m.c[i])).collect();
        let n = pa.len();
        let r: Vec<f64> = (0..n).map(|t| if t > 0 { (pa[t] / pa[t - 1]).ln() } else { f64::NAN }).collect();
        let d0 = crate::zzentry::t0_of(s) / 86_400_000;
        let (mut rho_sum, mut rho_n) = (0.0f64, 0usize);
        let (mut em, mut ef, mut ez) = (vec![], vec![], vec![]);
        for t in 720..n {
            // ρ: 짝 (r[j−1], r[j]), j ∈ (t−720, t]
            let pr: Vec<(f64, f64)> = ((t - 718)..=t).map(|j| (r[j - 1], r[j])).filter(|(x, y)| x.is_finite() && y.is_finite()).collect();
            if pr.len() < 576 { continue }
            let k = pr.len() as f64;
            let (mx, my) = (pr.iter().map(|p| p.0).sum::<f64>() / k, pr.iter().map(|p| p.1).sum::<f64>() / k);
            let (sxy, sxx, syy) = pr.iter().fold((0.0, 0.0, 0.0), |a, p| (a.0 + (p.0 - mx) * (p.1 - my), a.1 + (p.0 - mx).powi(2), a.2 + (p.1 - my).powi(2)));
            let rho = sxy / (sxx * syy).sqrt();
            if !rho.is_finite() { continue }
            let (bar, ok) = (if rho_n > 0 { rho_sum / rho_n as f64 } else { f64::NAN }, rho_n >= 720);
            rho_sum += rho; rho_n += 1; // ρ̄ 는 τ 이전 ρ 의 평균(자기 제외)
            if !ok || !r[t].is_finite() || (h0 + t as i64 * HOUR) / 86_400_000 < d0 { continue }
            let w: Vec<f64> = r[t - 720..t].iter().copied().filter(|x| x.is_finite()).collect();
            let mu = w.iter().sum::<f64>() / w.len() as f64;
            let sg = (w.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (w.len() - 1) as f64).sqrt();
            let mag = r[t].abs() / sg;
            if !(mag >= 1.0) { continue }
            let y = [1usize, 4, 24].map(|h| if t + h < n { (pa[t + h] / pa[t]).ln() } else { f64::NAN });
            let tt = h0 + t as i64 * HOUR;
            let ev = |d: f64| Ev { day: tt / 86_400_000, z: -d * mag, y, hr: (tt.rem_euclid(86_400_000) / HOUR) as u8 };
            let sr = r[t].signum();
            em.push(ev((rho - bar).signum() * sr));
            ef.push(ev(sr));
            ez.push(ev(rho.signum() * sr));
        }
        let sd = |ev: &[Ev]| [0, 1, 2].map(|q| { let v: Vec<f64> = ev.iter().filter(|e| e.z.abs() >= 1.5).map(|e| e.y[q]).filter(|x| x.is_finite()).collect(); let mu = v.iter().sum::<f64>() / v.len().max(1) as f64; (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64).sqrt() });
        let sdm = sd(&em);
        let up = em.iter().filter(|e| e.z.abs() >= 1.5).count();
        eprintln!("{s}: 사건 ≥1σ {} · ≥1.5σ {} · ρ̄ 끝 {:+.3} · sd 1h {:.1}bp 4h {:.1}bp", em.len(), up, rho_sum / rho_n.max(1) as f64, sdm[0] * 1e4, sdm[1] * 1e4);
        main.push(Pair { ev: em, sd: sdm });
        fixed.push(Pair { ev: ef, sd: sdm });
        zero.push(Pair { ev: ez, sd: sdm });
    }
    let md = report(&main, &["ETH", "BTC", "SOXL", "QQQ", "SPY"], "# 시간가변 자기상관 결과 원표 (사전등록 docs/prereg/adaptive_autocorr_20261213.md) -- «4시간» = 1h · «24시간» = 4h · 보조 «1h» = 24h · extra 4h/24h = 1h/4h", 0xac7e_6000_2026_1213, &[("고정 이어짐(ρ 무시)".into(), fixed), ("0 기준 sign(ρ)".into(), zero)]);
    std::fs::write(format!("{}/acreg.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 실현 왜도 기제 분해 (docs/prereg/rskew_mechanism_20261213.md · 판정 없음)
///   rtresearch rskew-mech <m1t 폴더>
pub fn run_rskew_mech(a: &[String]) {
    use crate::optfree::et_ms;
    const NV: usize = 5;
    let names = ["V0 전체 분", "V1 정규장 분만", "V2 장외 분만", "V3 RSJ", "V4 최대 분 제외"];
    let mut ps: Vec<Vec<Pair>> = (0..NV).map(|_| vec![]).collect();
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let n = m.n();
        let r: Vec<f64> = (0..n).map(|i| if i > 0 && m.real[i] && m.real[i - 1] { (m.c[i] / m.c[i - 1]).ln() } else { f64::NAN }).collect();
        let rth: Vec<bool> = (0..n).map(|i| { let t = m.t0 + i as i64 * 60_000; let d = t.div_euclid(86_400_000); let wd = (d + 4).rem_euclid(7); (1..=5).contains(&wd) && t >= et_ms(d, 9, 30) && t < et_ms(d, 16, 0) }).collect();
        let h0 = crate::zzentry::t0_of(s) - 31 * 86_400_000;
        let hrs: Vec<i64> = (0..).map(|k| h0 + k * HOUR).take_while(|&t| t <= END).collect();
        let pa: Vec<f64> = hrs.iter().map(|&t| m.at(t).map_or(f64::NAN, |i| m.c[i])).collect();
        let mut sig: Vec<Vec<f64>> = (0..NV).map(|_| vec![f64::NAN; hrs.len()]).collect();
        for (j, &t) in hrs.iter().enumerate() {
            let Some(e) = m.at(t) else { continue };
            if e + 1 < 1440 { continue }
            // [합2, 합3, 개수] × {전체, 정규장, 장외} + 양 제곱합 + 최대 |r|
            let (mut acc, mut pos2, mut big) = ([[0.0f64; 3]; 3], 0.0f64, 0.0f64);
            for i in e + 1 - 1440..=e {
                let x = r[i];
                if !x.is_finite() { continue }
                for g in [0, if rth[i] { 1 } else { 2 }] { acc[g][0] += x * x; acc[g][1] += x * x * x; acc[g][2] += 1.0 }
                if x > 0.0 { pos2 += x * x }
                if x.abs() > big.abs() { big = x }
            }
            let sk = |s2: f64, s3: f64, k: f64| if s2 > 0.0 { k.sqrt() * s3 / s2.powf(1.5) } else { f64::NAN };
            let [all, on, off] = acc;
            if all[2] * 5.0 < 1440.0 * 4.0 { continue }
            sig[0][j] = sk(all[0], all[1], all[2]);
            if on[2] >= 200.0 { sig[1][j] = sk(on[0], on[1], on[2]) }
            if off[2] >= 600.0 { sig[2][j] = sk(off[0], off[1], off[2]) }
            if all[0] > 0.0 { sig[3][j] = (2.0 * pos2 - all[0]) / all[0] }
            sig[4][j] = sk(all[0] - big * big, all[1] - big.powi(3), all[2] - 1.0);
        }
        let d0 = crate::zzentry::t0_of(s) / 86_400_000;
        // 이탈(공개): V1 은 주말·장 전 시각이 비어 z 창 유효 80% 를 못 채움 → V1 만 50%(360)
        for v in 0..NV { ps[v].push(from_signal_min(&pa, &sig[v], h0, false, d0, if v == 1 { 360 } else { 576 })) }
        eprintln!("{s}: 정시 {} · 사건(V0..V4) {:?}", hrs.len(), (0..NV).map(|v| ps[v].last().unwrap().ev.iter().filter(|e| e.z.abs() >= 1.5).count()).collect::<Vec<_>>());
    }
    let all = |_: usize, _: &Ev| true;
    let z0 = vec![0.0; 5];
    let mut rng = Rng(0x3ec4_0001_2026_1213);
    let only = |p: &[Pair], keep: [bool; 5]| -> Vec<Pair> { p.iter().zip(keep).map(|(p, k)| Pair { ev: if k { p.ev.iter().map(|e| Ev { ..*e }).collect() } else { vec![] }, sd: p.sd }).collect() };
    let mut md = String::from("# 실현 왜도 기제 분해 (판정 없음 · 24h · |z|≥1.5)\n\n| 변형 | 주식 3종 E (p) | 크립토 2종 E (p) | 5종목 E (p) | 종목 E (ETH/BTC/SOXL/QQQ/SPY) | 사건 |\n|---|---|---|---|---|---|\n");
    for v in 0..NV {
        let st = stat(&only(&ps[v], [false, false, true, true, true]), 1, 1.5, &all, &z0, 2000, &mut rng);
        let cr = stat(&only(&ps[v], [true, true, false, false, false]), 1, 1.5, &all, &z0, 2000, &mut rng);
        let a5 = stat(&ps[v], 1, 1.5, &all, &z0, 2000, &mut rng);
        writeln!(md, "| {} | {:+.3} ({:.3}) | {:+.3} ({:.3}) | {:+.3} ({:.3}) | {} | {} |", names[v], st.e, st.p, cr.e, cr.p, a5.e, a5.p, a5.per.iter().map(|x| x.map_or("—".into(), |v| format!("{v:+.3}"))).collect::<Vec<_>>().join("/"), a5.n.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("/")).unwrap();
    }
    std::fs::write(format!("{}/rskew_mech.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 선물 프리미엄 (docs/prereg/perp_premium_20261213.md)
///   rtresearch prem <m1t 폴더> <prem 폴더(심볼별 하위 · daily 하위 포함)>
pub fn run_prem(a: &[String]) {
    let mut ps = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        // open_time → 종가 (월별 + 일별, 겹치면 하나)
        let mut pm: BTreeMap<i64, f64> = BTreeMap::new();
        let dir = format!("{}/{s}", a[1]);
        for f in crate::mfex::files(&dir, ".zip").into_iter().chain(crate::mfex::files(&format!("{dir}/daily"), ".zip")) {
            crate::mfex::zip_lines(&f, |l| { let v: Vec<&str> = l.split(',').collect(); if let (Some(Ok(t)), Some(Ok(c))) = (v.first().map(|x| x.parse::<i64>()), v.get(4).map(|x| x.parse::<f64>())) { pm.insert(t, c); } });
        }
        let h0 = crate::zzentry::t0_of(s) - 31 * 86_400_000;
        let hrs: Vec<i64> = (0..).map(|k| h0 + k * HOUR).take_while(|&t| t <= END).collect();
        let pa: Vec<f64> = hrs.iter().map(|&t| m.at(t).map_or(f64::NAN, |i| m.c[i])).collect();
        let sig: Vec<f64> = hrs.iter().map(|&t| pm.get(&(t - HOUR)).copied().unwrap_or(f64::NAN)).collect();
        let p = from_signal(&pa, &sig, h0, false, crate::zzentry::t0_of(s) / 86_400_000);
        eprintln!("{s}: 프리미엄 시각 {} · 사건 정시 {} · |z|≥1.5 {} · 첫 사건 날 {:?}", pm.len(), p.ev.len(), p.ev.iter().filter(|e| e.z.abs() >= 1.5).count(), p.ev.first().map(|e| e.day));
        ps.push(p);
    }
    let md = report(&ps, &["ETH", "BTC", "SOXL", "QQQ", "SPY"], "# 선물 프리미엄 결과 원표 (사전등록 docs/prereg/perp_premium_20261213.md)", 0x9e31_0000_2026_1213, &[]);
    std::fs::write(format!("{}/prem.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 정보 이산성 (docs/prereg/info_discreteness_20261213.md)
///   rtresearch frog <m1t 폴더> -- 저장 z = z_ID·sign(PRET) (stat 는 −sign(z)·y = d·y)
pub fn run_frog(a: &[String]) {
    let [main, cont, disc, mom] = frog_pairs(&a[0], false, 0, END);
    let md = report(&main, &["ETH", "BTC", "SOXL", "QQQ", "SPY"], "# 정보 이산성 결과 원표 (사전등록 docs/prereg/info_discreteness_20261213.md)", 0xf0e9_0000_2026_1213, &[("연속 쪽만(이어짐)".into(), cont), ("이산 쪽만(되돌림)".into(), disc), ("고정 모멘텀(같은 사건)".into(), mom)]);
    std::fs::write(format!("{}/frog.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 통과 뒤 다른 경로 점검(사후 · 판정 바꾸지 않음)
pub fn run_frog_check(a: &[String]) {
    let [main, ..] = frog_pairs(&a[0], true, 0, END);
    let rs = rskew_pairs(&a[0], false, 0, END);
    let all = |_: usize, _: &Ev| true;
    let z0 = vec![0.0; 5];
    let mut rng = Rng(0xf0e9_c4ec);
    let mut md = String::from("# 정보 이산성 사후 점검 (판정 바꾸지 않음 · |z|≥1.5)\n\n| 판 | 4h E (p) · 종목 | 24h E (p) · 종목 |\n|---|---|---|\n");
    let fmt = |s: &St| format!("{:+.3} ({:.3}) · {}", s.e, s.p, s.per.iter().map(|x| x.map_or("—".into(), |v| format!("{v:+.3}"))).collect::<Vec<_>>().join("/"));
    let mut row = |nm: &str, ps: &[Pair], rng: &mut Rng| { let (x, y) = (stat(ps, 0, 1.5, &all, &z0, 2000, rng), stat(ps, 1, 1.5, &all, &z0, 2000, rng)); writeln!(md, "| {nm} | {} | {} |", fmt(&x), fmt(&y)).unwrap() };
    let remap = |ps: &[Pair], f: &dyn Fn(usize, &Ev) -> Option<Ev>| -> Vec<Pair> { ps.iter().enumerate().map(|(k, p)| Pair { ev: p.ev.iter().filter_map(|e| f(k, e)).collect(), sd: p.sd }).collect() };
    row("원판(날 블록)", &main, &mut rng);
    row("주 블록", &remap(&main, &|_, e| Some(Ev { day: e.day.div_euclid(7), ..*e })), &mut rng);
    row("4주 블록", &remap(&main, &|_, e| Some(Ev { day: e.day.div_euclid(28), ..*e })), &mut rng);
    row("크립토만(ETH·BTC)", &remap(&main, &|k, e| (k < 2).then_some(Ev { ..*e })), &mut rng);
    row("주식만(SOXL·QQQ·SPY)", &remap(&main, &|k, e| (k >= 2).then_some(Ev { ..*e })), &mut rng);
    row("QQQ 빼고", &remap(&main, &|k, e| (k != 3).then_some(Ev { ..*e })), &mut rng);
    // 실현 왜도 사건(같은 종목·같은 정시 |z|≥1.5)을 뺀 판
    let skset: std::collections::HashSet<(usize, i64, u8)> = rs.iter().enumerate().flat_map(|(k, p)| p.ev.iter().filter(|e| e.z.abs() >= 1.5).map(move |e| (k, e.day, e.hr))).collect();
    row("왜도 사건 시각 빼고", &remap(&main, &|k, e| (!skset.contains(&(k, e.day, e.hr))).then_some(Ev { ..*e })), &mut rng);
    std::fs::write(format!("{}/frog_check.md", a[0]), &md).unwrap();
    println!("{md}");
}

fn frog_pairs(dir: &str, check: bool, d_from: i64, end: i64) -> [Vec<Pair>; 4] {
    let (mut main, mut cont, mut disc, mut mom) = (vec![], vec![], vec![], vec![]);
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{dir}/m1t_{s}.txt"));
        let n = m.n();
        // 분 부호 누적합(양·음·0 아님)
        let (mut cp, mut cm) = (vec![0usize; n + 1], vec![0usize; n + 1]);
        for i in 0..n {
            let r = if i > 0 && m.real[i] && m.real[i - 1] { (m.c[i] / m.c[i - 1]).ln() } else { f64::NAN };
            cp[i + 1] = cp[i] + (r > 0.0) as usize; cm[i + 1] = cm[i] + (r < 0.0) as usize;
        }
        let h0 = crate::zzentry::t0_of(s) - 32 * 86_400_000;
        let hrs: Vec<i64> = (0..).map(|k| h0 + k * HOUR).take_while(|&t| t <= end).collect();
        let pa: Vec<f64> = hrs.iter().map(|&t| m.at(t).map_or(f64::NAN, |i| m.c[i])).collect();
        let nh = hrs.len();
        let pret: Vec<f64> = (0..nh).map(|t| if t >= 24 { (pa[t] / pa[t - 24]).ln() } else { f64::NAN }).collect();
        let id: Vec<f64> = (0..nh).map(|t| {
            let Some(e) = m.at(hrs[t]) else { return f64::NAN };
            if e + 1 < 1440 || !pret[t].is_finite() || pret[t] == 0.0 { return f64::NAN }
            let b = e + 1 - 1440;
            let (p, q) = ((cp[e + 1] - cp[b]) as f64, (cm[e + 1] - cm[b]) as f64);
            if p + q < 1152.0 { return f64::NAN }
            pret[t].signum() * (q - p) / (p + q)
        }).collect();
        if check {
            // 독립 재계산: 분마다 at() 로 직접 센 ID 와 누적합 ID 대조(유효 정시 50개)
            let (mut k, mut worst) = (0, 0.0f64);
            let mut rg = Rng(0xf0e9 ^ s.len() as u64);
            while k < 50 {
                let t = 24 + rg.next(nh - 24);
                if !id[t].is_finite() { continue }
                let (mut p, mut q) = (0.0, 0.0);
                for j in 0..1440i64 {
                    if let (Some(x), Some(y)) = (m.at(hrs[t] - j * 60_000), m.at(hrs[t] - (j + 1) * 60_000)) { if m.real[x] && m.real[y] { let r = (m.c[x] / m.c[y]).ln(); if r > 0.0 { p += 1.0 } else if r < 0.0 { q += 1.0 } } }
                }
                let pr = (m.c[m.at(hrs[t]).unwrap()] / m.c[m.at(hrs[t] - 24 * HOUR).unwrap()]).ln();
                worst = worst.max((pr.signum() * (q - p) / (p + q) - id[t]).abs());
                k += 1;
            }
            eprintln!("{s}: ID 독립 재계산 50개 · 최대 차 {worst:.2e}");
        }
        let d0 = (crate::zzentry::t0_of(s) / 86_400_000).max(d_from);
        let (mut em, mut ec, mut ed, mut eo) = (vec![], vec![], vec![], vec![]);
        for t in 720..nh {
            if !id[t].is_finite() || !pa[t].is_finite() || (h0 + t as i64 * HOUR) / 86_400_000 < d0 { continue }
            let w: Vec<f64> = id[t - 720..t].iter().copied().filter(|x| x.is_finite()).collect();
            if w.len() < 576 { continue }
            let mu = w.iter().sum::<f64>() / w.len() as f64;
            let sd = (w.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (w.len() - 1) as f64).sqrt();
            if !(sd > 0.0) { continue }
            let z = (id[t] - mu) / sd;
            let y = HS.map(|h| if t + h < nh { (pa[t + h] / pa[t]).ln() } else { f64::NAN });
            let tt = h0 + t as i64 * HOUR;
            let sg = pret[t].signum();
            let ev = |zz: f64| Ev { day: tt / 86_400_000, z: zz, y, hr: (tt.rem_euclid(86_400_000) / HOUR) as u8 };
            em.push(ev(z * sg));
            if z <= 0.0 { ec.push(ev(z * sg)) } else { ed.push(ev(z * sg)) }
            eo.push(ev(-z.abs() * sg)); // 고정 모멘텀: d = sign(PRET), 같은 |z| 사건
        }
        let sdv = |ev: &[Ev]| [0, 1, 2].map(|q| { let v: Vec<f64> = ev.iter().filter(|e| e.z.abs() >= 1.5).map(|e| e.y[q]).filter(|x| x.is_finite()).collect(); let mu = v.iter().sum::<f64>() / v.len().max(1) as f64; (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64).sqrt() });
        let sm = sdv(&em);
        eprintln!("{s}: 정시 {} · |z|≥1.5 {} (연속 {} · 이산 {}) · sd 4h {:.1}bp 24h {:.1}bp", em.len(), em.iter().filter(|e| e.z.abs() >= 1.5).count(), ec.iter().filter(|e| e.z.abs() >= 1.5).count(), ed.iter().filter(|e| e.z.abs() >= 1.5).count(), sm[0] * 1e4, sm[1] * 1e4);
        main.push(Pair { ev: em, sd: sm }); cont.push(Pair { ev: ec, sd: sm }); disc.push(Pair { ev: ed, sd: sm }); mom.push(Pair { ev: eo, sd: sm });
    }
    [main, cont, disc, mom]
}

/// 정보 이산성 전진 판정(docs/prereg/info_discreteness_fwd_20261213.md · 동결)
///   rtresearch frog-fwd <m1t 폴더(새로 받은 1분봉)> <끝 YYYY-MM-DD(배타)> -- 주 = 5종목 24h 묶음(자격 단위)
pub fn run_frog_fwd(a: &[String]) {
    let w: Vec<i64> = a[1].split('-').map(|x| x.parse().unwrap()).collect();
    let end = rtbase::days_from_civil(w[0], w[1], w[2]) * 86_400_000;
    let [main, ..] = frog_pairs(&a[0], false, rtbase::days_from_civil(2026, 12, 7), end);
    let all = |_: usize, _: &Ev| true;
    let mut rng = Rng(0xf0e9_f0d5_2026_1213);
    let z0 = vec![0.0; 5];
    let (y, x) = (stat(&main, 1, 1.5, &all, &z0, 2000, &mut rng), stat(&main, 0, 1.5, &all, &z0, 2000, &mut rng));
    let f = |s: &St| format!("{:+.3} (단측 p {:.3}) · 종목 {} · 사건 {}", s.e, s.p, s.per.iter().map(|x| x.map_or("—".into(), |v| format!("{v:+.3}"))).collect::<Vec<_>>().join("/"), s.n.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("/"));
    println!("# 정보 이산성 전진 (결정 2026-12-07 ~ {})\n\n- 주(5종목 24h): {}\n- 참고(5종목 4h): {}", a[1], f(&y), f(&x));
}

/// 거래량 × 수익 상호작용 (docs/prereg/volume_return_interaction_20261213.md)
///   rtresearch volret <m1t 폴더> -- 저장 z = −zV·sign(r) (stat 는 −sign(z)·y = d·y)
pub fn run_volret(a: &[String]) {
    let (mut main, mut hi, mut lo, mut mom) = (vec![], vec![], vec![], vec![]);
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let n = m.n();
        let mut cq = vec![0.0f64; n + 1];
        for i in 0..n { cq[i + 1] = cq[i] + if m.real[i] { m.v[i] * m.c[i] } else { 0.0 } }
        let h0 = crate::zzentry::t0_of(s) - 32 * 86_400_000;
        let hrs: Vec<i64> = (0..).map(|k| h0 + k * HOUR).take_while(|&t| t <= END).collect();
        let pa: Vec<f64> = hrs.iter().map(|&t| m.at(t).map_or(f64::NAN, |i| m.c[i])).collect();
        let nh = hrs.len();
        let lq: Vec<f64> = hrs.iter().map(|&t| { let Some(e) = m.at(t) else { return f64::NAN }; if e + 1 < 1440 { return f64::NAN } let q = cq[e + 1] - cq[e + 1 - 1440]; if q > 0.0 { q.ln() } else { f64::NAN } }).collect();
        let d0 = crate::zzentry::t0_of(s) / 86_400_000;
        let (mut em, mut eh, mut el, mut eo) = (vec![], vec![], vec![], vec![]);
        for t in 720..nh {
            if !lq[t].is_finite() || !pa[t].is_finite() || !pa[t - 24].is_finite() || (h0 + t as i64 * HOUR) / 86_400_000 < d0 { continue }
            let r = (pa[t] / pa[t - 24]).ln();
            if r == 0.0 { continue }
            let w: Vec<f64> = lq[t - 720..t].iter().copied().filter(|x| x.is_finite()).collect();
            if w.len() < 576 { continue }
            let mu = w.iter().sum::<f64>() / w.len() as f64;
            let sd = (w.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (w.len() - 1) as f64).sqrt();
            if !(sd > 0.0) { continue }
            let zv = (lq[t] - mu) / sd;
            let y = HS.map(|h| if t + h < nh { (pa[t + h] / pa[t]).ln() } else { f64::NAN });
            let tt = h0 + t as i64 * HOUR;
            let ev = |zz: f64| Ev { day: tt / 86_400_000, z: zz, y, hr: (tt.rem_euclid(86_400_000) / HOUR) as u8 };
            em.push(ev(-zv * r.signum()));
            if zv >= 0.0 { eh.push(ev(-zv * r.signum())) } else { el.push(ev(-zv * r.signum())) }
            eo.push(ev(-zv.abs() * r.signum()));
        }
        let sdv = |ev: &[Ev]| [0, 1, 2].map(|q| { let v: Vec<f64> = ev.iter().filter(|e| e.z.abs() >= 1.5).map(|e| e.y[q]).filter(|x| x.is_finite()).collect(); let mu = v.iter().sum::<f64>() / v.len().max(1) as f64; (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64).sqrt() });
        let sm = sdv(&em);
        eprintln!("{s}: 정시 {} · |zV|≥1.5 {} (많음 {} · 적음 {}) · sd 4h {:.1}bp 24h {:.1}bp", em.len(), em.iter().filter(|e| e.z.abs() >= 1.5).count(), eh.iter().filter(|e| e.z.abs() >= 1.5).count(), el.iter().filter(|e| e.z.abs() >= 1.5).count(), sm[0] * 1e4, sm[1] * 1e4);
        main.push(Pair { ev: em, sd: sm }); hi.push(Pair { ev: eh, sd: sm }); lo.push(Pair { ev: el, sd: sm }); mom.push(Pair { ev: eo, sd: sm });
    }
    let md = report(&main, &["ETH", "BTC", "SOXL", "QQQ", "SPY"], "# 거래량 × 수익 상호작용 결과 원표 (사전등록 docs/prereg/volume_return_interaction_20261213.md)", 0x7e1e_0000_2026_1213, &[("많은 쪽만(이어짐)".into(), hi), ("적은 쪽만(되돌림)".into(), lo), ("고정 모멘텀(같은 사건)".into(), mom)]);
    std::fs::write(format!("{}/volret.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 순위(같은 값은 평균 순위). 12-13 전엔 같은 값을 입력 순서(=시간순)로 갈라 이산 라벨·0 수익에서 Spearman 이 틀렸다.
fn rk(v: &[f64]) -> Vec<f64> {
    let mut ix: Vec<usize> = (0..v.len()).collect();
    ix.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0.0; v.len()];
    let mut k = 0;
    while k < ix.len() {
        let mut e = k + 1;
        while e < ix.len() && v[ix[e]] == v[ix[k]] { e += 1 }
        for &i in &ix[k..e] { r[i] = (k + e - 1) as f64 / 2.0 }
        k = e;
    }
    r
}
fn spear(p: &[(f64, f64)]) -> f64 {
    if p.len() < 3 { return f64::NAN }
    let (a, b): (Vec<f64>, Vec<f64>) = p.iter().cloned().unzip();
    let (ra, rb) = (rk(&a), rk(&b));
    let n = ra.len() as f64; let (ma, mb) = (ra.iter().sum::<f64>() / n, rb.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for i in 0..ra.len() { let (x, y) = (ra[i] - ma, rb[i] - mb); sab += x * y; saa += x * x; sbb += y * y }
    sab / (saa * sbb).sqrt()
}
#[test]
fn rk_ties_average() {
    assert_eq!(rk(&[1.0, 0.0, 1.0, 0.0]), vec![2.5, 0.5, 2.5, 0.5]);
    // 이산 라벨이 시간순 피쳐와 상관 0 이어야 함(옛 버그는 정렬 순서 따라 치우쳤다)
    let p: Vec<(f64, f64)> = (0..1000).map(|i| (i as f64, if i % 2 == 0 { 1.0 } else { -1.0 })).collect();
    assert!(spear(&p).abs() < 0.01, "{}", spear(&p));
}
fn erf(x: f64) -> f64 { let t = 1.0 / (1.0 + 0.3275911 * x.abs()); let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp(); if x >= 0.0 { y } else { -y } }

/// 묶음 IC(종목 Spearman 평균 × sg) · 날 블록 공동 재표집 2000 · 자격 = 행 500+ → (E, 단측 p, se, 종목 IC, 자격 종목, 앞 반, 뒤 반)
fn pool_ic(obs: &[Vec<(i64, f64, f64)>], units: &[usize], sg: f64, rng: &mut Rng) -> (f64, f64, f64, Vec<f64>, Vec<usize>, f64, f64) {
    let el: Vec<usize> = units.iter().copied().filter(|&k| obs[k].len() >= 500).collect();
    let bd: Vec<BTreeMap<i64, Vec<(f64, f64)>>> = el.iter().map(|&k| { let mut d: BTreeMap<i64, Vec<(f64, f64)>> = BTreeMap::new(); for &(dy, x, y) in &obs[k] { d.entry(dy).or_default().push((x, y)) } d }).collect();
    let days: Vec<i64> = { let mut v: Vec<i64> = bd.iter().flat_map(|m| m.keys().copied()).collect(); v.sort(); v.dedup(); v };
    let ic_of = |pick: &[i64]| -> f64 { let v: Vec<f64> = bd.iter().map(|m| { let p: Vec<(f64, f64)> = pick.iter().filter_map(|d| m.get(d)).flatten().copied().collect(); sg * spear(&p) }).collect(); v.iter().sum::<f64>() / v.len().max(1) as f64 };
    let per: Vec<f64> = bd.iter().map(|m| sg * spear(&m.values().flatten().copied().collect::<Vec<_>>())).collect();
    let e = ic_of(&days);
    let bs: Vec<f64> = (0..2000).map(|_| { let pick: Vec<i64> = (0..days.len()).map(|_| days[rng.next(days.len())]).collect(); ic_of(&pick) }).collect();
    let p = bs.iter().filter(|x| !(**x > 0.0)).count() as f64 / bs.len() as f64;
    let mu = bs.iter().sum::<f64>() / bs.len() as f64;
    let se = (bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (bs.len() - 1) as f64).sqrt();
    let mid = days.get(days.len() / 2).copied().unwrap_or(0);
    let (a, b): (Vec<i64>, Vec<i64>) = days.iter().partition(|&&d| d < mid);
    (e, p, se, per, el, ic_of(&a), ic_of(&b))
}

/// 24h 가치영역 위치 확인 검정 (docs/prereg/value_area_position_confirm_20261213.md)
///   rtresearch vaconf <m1t 폴더>
pub fn run_vaconf(a: &[String]) {
    const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    let p1_from = rtbase::days_from_civil(2026, 8, 23) * 86_400_000;
    // 행 = (τ, 날, 가치영역 위치, POC 거리, 직전 24h 수익, [y1, y4, y12])
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, [f64; 3])>> = vec![];
    for (k, s) in SYMS.iter().enumerate() {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
        let t_from = if k < 2 { p1_from } else { crate::zzentry::t0_of(s) };
        let mut o = vec![];
        let mut tau = t_from - t_from.rem_euclid(HOUR);
        while tau + 12 * HOUR <= END {
            if let Some(i) = m.at(tau).filter(|&i| i >= 1440) {
                let mut prof: std::collections::HashMap<i64, f64> = std::collections::HashMap::new();
                let mut s2 = 0.0;
                for j in i - 1439..=i {
                    if m.real[j] && m.v[j] > 0.0 { *prof.entry((m.c[j].ln() / 1.001f64.ln()).floor() as i64).or_default() += m.v[j] }
                    s2 += (m.c[j] / m.c[j - 1]).ln().powi(2);
                }
                let p0 = m.c[i];
                if let (Some((lo, hi)), Some((&poc, _))) = (crate::ind::value_area(&prof), prof.iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap().then(b.0.cmp(a.0)))) {
                    let (val, vah) = (1.001f64.powi(lo as i32), 1.001f64.powi(hi as i32 + 1));
                    let sig = (s2 / 24.0).sqrt();
                    let x = (p0 - val) / (vah - val);
                    let pd = (p0 - 1.001f64.powf(poc as f64 + 0.5)) / p0 / (sig * 24f64.sqrt());
                    let y = [1i64, 4, 12].map(|h| px(tau + h * HOUR) / p0 - 1.0);
                    if x.is_finite() && p0.is_finite() { o.push((tau, tau.div_euclid(86_400_000), x, if sig > 0.0 { pd } else { f64::NAN }, p0 / px(tau - 24 * HOUR) - 1.0, y)) }
                }
            }
            tau += HOUR;
        }
        eprintln!("{s}: 유효 정시 {} · 첫 날 {:?}", o.len(), o.first().map(|r| r.1));
        rows.push(o);
    }
    let pick = |f: &dyn Fn(&(i64, i64, f64, f64, f64, [f64; 3])) -> (f64, f64)| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().map(|r| { let (x, y) = f(r); (r.1, x, y) }).filter(|r| r.1.is_finite() && r.2.is_finite()).collect()).collect() };
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let lab = |el: &[usize], per: &[f64]| el.iter().zip(per).map(|(k, v)| format!("{} {v:+.4}", &SYMS[*k][..3])).collect::<Vec<_>>().join(" · ");
    let mut rng = Rng(0x7a_c0f1_2026_1213);
    let mut md = String::from("# 24h 가치영역 위치 확인 검정 결과 원표 (사전등록 docs/prereg/value_area_position_confirm_20261213.md)\n\n## 주 판정 (4h · 주장 IC<0 → 표는 −IC)\n\n| 판정 | 묶음 −IC | 단측 p | se | 검정력 .030 · .015 | 종목 −IC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|---|\n");
    let main = pick(&|r| (r.2, r.5[1]));
    let mut ps = vec![];
    for (nm, u) in [("P1 ETH·BTC(08-23~)", vec![0usize, 1]), ("P2 SOXL·QQQ·SPY", vec![2, 3, 4])] {
        let (e, p, se, per, el, h1, h2) = pool_ic(&main, &u, -1.0, &mut rng);
        ps.push(p);
        writeln!(md, "| {nm} | {e:+.4} | {p:.4} | {se:.4} | {:.0}% · {:.0}% | {} | {h1:+.4} · {h2:+.4} |", phi(0.030 / se - 1.2816) * 100.0, phi(0.015 / se - 1.2816) * 100.0, lab(&el, &per)).unwrap();
    }
    let (lo, hi) = if ps[0] <= ps[1] { (0, 1) } else { (1, 0) };
    let mut sv = [false; 2]; sv[lo] = ps[lo] < 0.05; sv[hi] = ps[lo] < 0.05 && ps[hi] < 0.10;
    writeln!(md, "\nHolm 2(α .10): P1 {} · P2 {}\n\n## 보조 (판정에 안 씀 · −IC)\n\n| 판 | 묶음 −IC (p) · 종목 |\n|---|---|", if sv[0] { "생존" } else { "—" }, if sv[1] { "생존" } else { "—" }).unwrap();
    for (nm, u) in [("ETH·BTC", vec![0usize, 1]), ("주식 3", vec![2, 3, 4])] {
        for (vn, ser) in [("POC 거리 4h", pick(&|r| (r.3, r.5[1]))), ("가치영역 1h", pick(&|r| (r.2, r.5[0]))), ("가치영역 12h", pick(&|r| (r.2, r.5[2]))), ("직전 24h 수익 4h", pick(&|r| (r.4, r.5[1])))] {
            let (e, p, _, per, el, _, _) = pool_ic(&ser, &u, -1.0, &mut rng);
            writeln!(md, "| {nm} {vn} | {e:+.4} ({p:.3}) · {} |", lab(&el, &per)).unwrap();
        }
    }
    md += "\n## 사후 점검 — 직전 24h 수익 통제 (미리 지정 · 판정 바꾸지 않음)\n\n| 종목 | IC(x, y4) | IC(x, r24) | IC(r24, y4) | 편 IC |\n|---|---|---|---|---|\n";
    for k in 0..5 {
        let t: Vec<(f64, f64, f64)> = rows[k].iter().filter(|r| r.4.is_finite() && r.5[1].is_finite()).map(|r| (r.2, r.4, r.5[1])).collect();
        let c = |f: &dyn Fn(&(f64, f64, f64)) -> (f64, f64)| spear(&t.iter().map(f).collect::<Vec<_>>());
        let (xy, xz, zy) = (c(&|t| (t.0, t.2)), c(&|t| (t.0, t.1)), c(&|t| (t.1, t.2)));
        writeln!(md, "| {} | {xy:+.4} | {xz:+.4} | {zy:+.4} | {:+.4} |", SYMS[k], (xy - xz * zy) / ((1.0 - xz * xz) * (1.0 - zy * zy)).sqrt()).unwrap();
    }
    std::fs::write(format!("{}/vaconf.md", a[0]), &md).unwrap();
    println!("{md}");
}


/// 호가 ±5% 불균형 → 5~60분 (docs/prereg/bookdepth_imbalance_short_horizon_20261213.md)
///   rtresearch bdshort <m1t 폴더> <옛 parquet 폴더> <새 zip 폴더>
pub fn run_bdshort(a: &[String]) { bdshort(a, None) }

/// 전진 판정(docs/prereg/bookdepth_imbalance_fwd_20261213.md 덧붙임) -- 확인 구간 = 2026-12-07 ~ 끝 · h = 60분 고정 · 주 표만 본다
///   rtresearch bdshort-fwd <m1t> <옛 parquet> <새 zip> <끝 YYYY-MM-DD(배타)>
pub fn run_bdshort_fwd(a: &[String]) {
    let w: Vec<i64> = a[3].split('-').map(|x| x.parse().unwrap()).collect();
    bdshort(a, Some((rtbase::days_from_civil(2026, 12, 7) * 86_400_000, rtbase::days_from_civil(w[0], w[1], w[2]) * 86_400_000)))
}

fn bdshort(a: &[String], fwd: Option<(i64, i64)>) {
    const SYMS: [&str; 2] = ["ETHUSDT", "BTCUSDT"];
    const HS: [i64; 4] = [5, 15, 30, 60];
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), fwd.map_or(d(2026, 8, 23), |f| f.0));
    let end = fwd.map_or(END, |f| f.1);
    // 행 = (τ, 날, imb, 직전 60분 수익, [y5, y15, y30, y60])
    let mut rows: Vec<Vec<(i64, i64, f64, f64, [f64; 4])>> = vec![];
    for s in SYMS {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let (ts, n_old) = bd_snaps(&a[1], &a[2], s);
        let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
        let mut o = vec![];
        let mut tau = d0;
        while tau + 60 * MINUTE <= end {
            let k = ts.partition_point(|x| x.0 <= tau - MINUTE);
            if k > 0 && ts[k - 1].0 >= tau - 10 * MINUTE {
                let p0 = px(tau);
                let y = HS.map(|h| px(tau + h * MINUTE) / p0 - 1.0);
                if p0.is_finite() { o.push((tau, tau.div_euclid(86_400_000), ts[k - 1].1, p0 / px(tau - 60 * MINUTE) - 1.0, y)) }
            }
            tau += 15 * MINUTE;
        }
        eprintln!("{s}: 스냅숏 옛 {n_old} · 합 {} · 행 {}", ts.len(), o.len());
        rows.push(o);
    }
    let ser = |lo: i64, hi: i64, q: usize| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().filter(|r| r.0 >= lo && r.0 < hi && r.4[q].is_finite()).map(|r| (r.1, r.2, r.4[q])).collect()).collect() };
    let ic1 = |v: &[(i64, f64, f64)]| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let mut md = String::from("# 호가 ±5% 불균형 → 5~60분 결과 원표 (사전등록 docs/prereg/bookdepth_imbalance_short_horizon_20261213.md)\n\n## 설계 (2024-07-23 ~ 2026-08-22) — 점 IC\n\n| 지평 | 묶음 | ETH | BTC | 2024H2 | 2025 | 2026~08 |\n|---|---|---|---|---|---|---|\n");
    let (mut best, mut hq) = (f64::MIN, 0);
    for (q, h) in HS.iter().enumerate().filter(|_| fwd.is_none()) {
        let s = ser(d0, d1, q);
        let per: Vec<f64> = s.iter().map(|u| ic1(u)).collect();
        let e = (per[0] + per[1]) / 2.0;
        let yr = |lo, hi| { let v: Vec<f64> = ser(lo, hi, q).iter().map(|u| ic1(u)).collect(); (v[0] + v[1]) / 2.0 };
        writeln!(md, "| {h}분 | {e:+.4} | {:+.4} | {:+.4} | {:+.4} | {:+.4} | {:+.4} |", per.first().copied().unwrap_or(f64::NAN), per.get(1).copied().unwrap_or(f64::NAN), yr(d0, d(2025, 1, 1)), yr(d(2025, 1, 1), d(2026, 1, 1)), yr(d(2026, 1, 1), d1)).unwrap();
        if e > best { best = e; hq = q }
    }
    if fwd.is_some() { (best, hq) = (0.0298, 3) } // 설계 h* = 60분 · 설계 IC 동결
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let mut rng = Rng(0xbd5_0f1e_2026_1213);
    let conf = ser(d1, end, hq);
    let (e, p, se, per, _, h1, h2) = pool_ic(&conf, &[0, 1], 1.0, &mut rng);
    writeln!(md, "\nh* = {}분 (설계 IC {best:+.4})\n\n## 주 판정 — 확인 (2026-08-23 ~ 12-06) h*\n\n| 묶음 IC | 단측 p | se | 검정력 설계IC · 절반 | ETH · BTC | 앞 반 · 뒤 반 | 행 |\n|---|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% · {:.0}% | {:+.4} · {:+.4} | {h1:+.4} · {h2:+.4} | {} · {} |", HS[hq], phi(best / se - 1.2816) * 100.0, phi(best / 2.0 / se - 1.2816) * 100.0, per.first().copied().unwrap_or(f64::NAN), per.get(1).copied().unwrap_or(f64::NAN), conf[0].len(), conf[1].len()).unwrap();
    md += "\n## 보조 — 확인 구간 네 지평 (판정에 안 씀)\n\n| 지평 | 묶음 IC (p) | ETH · BTC |\n|---|---|---|\n";
    for (q, h) in HS.iter().enumerate() {
        let (e, p, _, per, _, _, _) = pool_ic(&ser(d1, end, q), &[0, 1], 1.0, &mut rng);
        writeln!(md, "| {h}분 | {e:+.4} ({p:.3}) | {:+.4} · {:+.4} |", per.first().copied().unwrap_or(f64::NAN), per.get(1).copied().unwrap_or(f64::NAN)).unwrap();
    }
    md += "\n## 사후(미리 지정) — 직전 60분 수익 통제 편 IC, 확인 구간 h*\n\n| 종목 | IC(x,y) | IC(x,r60) | IC(r60,y) | 편 IC |\n|---|---|---|---|---|\n";
    for (k, s) in SYMS.iter().enumerate() {
        let t: Vec<(f64, f64, f64)> = rows[k].iter().filter(|r| r.0 >= d1 && r.3.is_finite() && r.4[hq].is_finite()).map(|r| (r.2, r.3, r.4[hq])).collect();
        let c = |f: &dyn Fn(&(f64, f64, f64)) -> (f64, f64)| spear(&t.iter().map(f).collect::<Vec<_>>());
        let (xy, xz, zy) = (c(&|t| (t.0, t.2)), c(&|t| (t.0, t.1)), c(&|t| (t.1, t.2)));
        writeln!(md, "| {s} | {xy:+.4} | {xz:+.4} | {zy:+.4} | {:+.4} |", (xy - xz * zy) / ((1.0 - xz * xz) * (1.0 - zy * zy)).sqrt()).unwrap();
    }
    if fwd.is_none() { std::fs::write(format!("{}/bdshort.md", a[0]), &md).unwrap() }
    println!("{md}");
}


/// bookDepth 누적 명목 [N(−1..−5), N(+1..+5)] -- 옛 parquet + 새 일별 zip(겹치면 zip) → (계열, 옛 스냅숏 수)
fn bd_levels(old: &str, new: &str, s: &str) -> (Vec<(i64, [f64; 10])>, usize) {
    let mut snap: BTreeMap<i64, [f64; 10]> = BTreeMap::new();
    let has_old = std::fs::read_dir(old).map_or(false, |d| d.flatten().any(|e| e.file_name().to_string_lossy().starts_with(&format!("{s}_bookDepth_"))));
    if has_old {
    let db = duckdb::Connection::open_in_memory().unwrap();
    let mut st = db.prepare(&format!("select epoch_ms(timestamp), \"n-1\", \"n-2\", \"n-3\", \"n-4\", \"n-5\", \"n1\", \"n2\", \"n3\", \"n4\", \"n5\" from read_parquet('{old}/{s}_bookDepth_*.parquet', union_by_name=true)")).unwrap();
    let mut rs = st.query([]).unwrap();
    while let Some(r) = rs.next().unwrap() { let g = |q: usize| r.get::<_, Option<f64>>(q).unwrap().unwrap_or(f64::NAN); snap.insert(r.get(0).unwrap(), std::array::from_fn(|q| g(q + 1))); }
    }
    let n_old = snap.len();
    for f in crate::mfex::files(&format!("{new}/{s}"), ".zip") {
        crate::mfex::zip_lines(&f, |l| {
            let v: Vec<&str> = l.split(',').collect();
            if v.len() < 4 { return }
            let (Some(t), Ok(pc), Ok(no)) = (crate::mfex::ts_of(v[0]), v[1].parse::<f64>(), v[3].parse::<f64>()) else { return };
            let k = pc.round() as i64;
            let j = match k { -5..=-1 => (-k - 1) as usize, 1..=5 => (k + 4) as usize, _ => return };
            snap.entry(t).or_insert([f64::NAN; 10])[j] = no;
        });
    }
    (snap.into_iter().collect(), n_old)
}

/// bookDepth ±5% 불균형 시계열(시각 ms, imb5)
fn bd_snaps(old: &str, new: &str, s: &str) -> (Vec<(i64, f64)>, usize) {
    let (lv, n_old) = bd_levels(old, new, s);
    (lv.iter().map(|(t, q)| (*t, (q[4] - q[9]) / (q[4] + q[9]))).filter(|x| x.1.is_finite()).collect(), n_old)
}

/// 순위 잔차 편 계열: y·x 를 c 에 선형 회귀(순위)한 잔차 → (날, x잔차, y잔차)
fn partial_ser(r: &[(i64, f64, f64, f64)]) -> Vec<(i64, f64, f64)> {
    let col = |f: &dyn Fn(&(i64, f64, f64, f64)) -> f64| rk(&r.iter().map(f).collect::<Vec<_>>());
    let (x, c, y) = (col(&|t| t.1), col(&|t| t.2), col(&|t| t.3));
    let res = |v: &[f64]| -> Vec<f64> {
        let n = v.len() as f64; let (mc, mv) = (c.iter().sum::<f64>() / n, v.iter().sum::<f64>() / n);
        let (mut scv, mut scc) = (0.0, 0.0); for i in 0..v.len() { scv += (c[i] - mc) * (v[i] - mv); scc += (c[i] - mc).powi(2) }
        let b = scv / scc; (0..v.len()).map(|i| v[i] - mv - b * (c[i] - mc)).collect()
    };
    let (xr, yr) = (res(&x), res(&y));
    (0..r.len()).map(|i| (r[i].0, xr[i], yr[i])).collect()
}

/// 호가 불균형 정보 위치: near(±1%) vs far(1~5%) (docs/prereg/bookdepth_far_ring_20261213.md)
///   rtresearch bdring <m1t> <옛 parquet> <새 zip>
pub fn run_bdring(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let imb = |b: f64, x: f64| (b - x) / (b + x);
    // 행 = (τ, 날, [near, far, ring2..5, cum5], y60)
    let mut rows: Vec<Vec<(i64, i64, [f64; 7], f64)>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lv: Vec<(i64, [f64; 10])> = bd_levels(&a[1], &a[2], s).0.into_iter().filter(|x| x.1.iter().all(|v| v.is_finite() && *v > 0.0)).collect();
        let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
        let mut o = vec![];
        let mut tau = d0;
        while tau + 60 * MINUTE <= END {
            let j = lv.partition_point(|x| x.0 <= tau - MINUTE);
            if j > 0 && lv[j - 1].0 >= tau - 10 * MINUTE {
                let q = lv[j - 1].1;
                let ring = |k: usize| imb(q[k - 1] - q[k - 2], q[k + 4] - q[k + 3]); // k−1% ~ k%
                let f = [imb(q[0], q[5]), imb(q[4] - q[0], q[9] - q[5]), ring(2), ring(3), ring(4), ring(5), imb(q[4], q[9])];
                let y = px(tau + 60 * MINUTE) / px(tau) - 1.0;
                if y.is_finite() && f.iter().all(|v| v.is_finite()) { o.push((tau, tau.div_euclid(86_400_000), f, y)) }
            }
            tau += 15 * MINUTE;
        }
        eprintln!("{s}: 스냅숏 {} · 행 {}", lv.len(), o.len());
        rows.push(o);
    }
    let sl = |k: usize, lo: i64, hi: i64| rows[k].iter().filter(move |r| r.0 >= lo && r.0 < hi);
    let ic = |k: usize, lo: i64, hi: i64, j: usize| spear(&sl(k, lo, hi).map(|r| (r.2[j], r.3)).collect::<Vec<_>>());
    let part = |k: usize, lo: i64, hi: i64, x: usize, c: usize| partial_ser(&sl(k, lo, hi).map(|r| (r.1, r.2[x], r.2[c], r.3)).collect::<Vec<_>>());
    let ic3 = |v: &[(i64, f64, f64)]| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let names = ["near ±1%", "far 1~5%", "띠 1~2%", "띠 2~3%", "띠 3~4%", "띠 4~5%", "누적 ±5%"];
    let mut md = String::from("# 호가 불균형 정보 위치 결과 원표 (사전등록 docs/prereg/bookdepth_far_ring_20261213.md)\n\n## 설계 (2024-07-23 ~ 2026-08-22) · 60분 점 IC · ETH·BTC 평균\n\n| 재료 | 전체 | 2024H2 | 2025 | 2026~08 | 확인 구간(보조) |\n|---|---|---|---|---|---|\n");
    let yrs = [(d0, d1), (d0, d(2025, 1, 1)), (d(2025, 1, 1), d(2026, 1, 1)), (d(2026, 1, 1), d1), (d1, END)];
    for (j, nm) in names.iter().enumerate() {
        let v: Vec<String> = yrs.iter().map(|&(lo, hi)| format!("{:+.4}", (ic(0, lo, hi, j) + ic(1, lo, hi, j)) / 2.0)).collect();
        writeln!(md, "| {nm} | {} |", v.join(" | ")).unwrap();
    }
    md += "\n| 편 IC (설계) | 전체 | 2024H2 | 2025 | 2026~08 |\n|---|---|---|---|---|\n";
    let mut design = 0.0;
    for (nm, x, c) in [("far | near (주)", 1usize, 0usize), ("near | far", 0, 1)] {
        let v: Vec<f64> = yrs[..4].iter().map(|&(lo, hi)| (ic3(&part(0, lo, hi, x, c)) + ic3(&part(1, lo, hi, x, c))) / 2.0).collect();
        if x == 1 { design = v[0] }
        writeln!(md, "| {nm} | {} |", v.iter().map(|z| format!("{z:+.4}")).collect::<Vec<_>>().join(" | ")).unwrap();
    }
    if design <= 0.0 { md += "\n설계 far|near 편 IC ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0xbd_7146_2026_1213);
        let (pe, pb) = (part(0, d1, END, 1, 0), part(1, d1, END, 1, 0));
        let (ie, ib) = (ic3(&pe), ic3(&pb));
        let (est, p, se, _, _, h1, h2) = pool_ic(&[pe, pb], &[0, 1], 1.0, &mut rng);
        writeln!(md, "\n## 주 판정 — 확인 (2026-08-23 ~ 12-06) · far | near 편 IC\n\n| 묶음 | 단측 p | se | 검정력 설계 · 절반 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {est:+.4} | {p:.4} | {se:.4} | {:.0}% · {:.0}% | {ie:+.4} · {ib:+.4} | {h1:+.4} · {h2:+.4} |", phi(design / se - 1.2816) * 100.0, phi(design / 2.0 / se - 1.2816) * 100.0).unwrap();
        let (ne, nb) = (ic3(&part(0, d1, END, 0, 1)), ic3(&part(1, d1, END, 0, 1)));
        writeln!(md, "\n보조: 확인 near | far 편 IC ETH {ne:+.4} · BTC {nb:+.4}").unwrap();
    }
    std::fs::write(format!("{}/bdring.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 호가 불균형 신선도: τ−30분 호가 통제 τ−1분 호가 (docs/prereg/bookdepth_freshness_20261213.md)
///   rtresearch bdfresh <m1t> <옛 parquet> <새 zip>
pub fn run_bdfresh(a: &[String]) {
    const MINUTE: i64 = 60_000;
    const LAGS: [i64; 6] = [1, 5, 15, 30, 60, 120];
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let imb = |b: f64, x: f64| (b - x) / (b + x);
    // 행 = (τ, 날, [±5% 지연별 6], [±1% 지연별 6], y60)
    let mut rows: Vec<Vec<(i64, i64, [f64; 6], [f64; 6], f64)>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lv: Vec<(i64, [f64; 10])> = bd_levels(&a[1], &a[2], s).0;
        let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
        let snap = |t: i64| { let j = lv.partition_point(|x| x.0 <= t); (j > 0 && lv[j - 1].0 >= t - 9 * MINUTE).then(|| lv[j - 1].1) };
        let mut o = vec![];
        let mut tau = d0;
        while tau + 60 * MINUTE <= END {
            let q: Vec<Option<[f64; 10]>> = LAGS.iter().map(|l| snap(tau - l * MINUTE)).collect();
            let f5: [f64; 6] = std::array::from_fn(|k| q[k].map_or(f64::NAN, |q| imb(q[4], q[9])));
            let f1: [f64; 6] = std::array::from_fn(|k| q[k].map_or(f64::NAN, |q| imb(q[0], q[5])));
            let y = px(tau + 60 * MINUTE) / px(tau) - 1.0;
            if y.is_finite() && f5.iter().chain(&f1).all(|v| v.is_finite()) { o.push((tau, tau.div_euclid(86_400_000), f5, f1, y)) }
            tau += 15 * MINUTE;
        }
        eprintln!("{s}: 행 {}", o.len());
        rows.push(o);
    }
    let sl = |k: usize, lo: i64, hi: i64| rows[k].iter().filter(move |r| r.0 >= lo && r.0 < hi);
    let ic3 = |v: &[(i64, f64, f64)]| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let part = |k: usize, lo: i64, hi: i64, b1: bool| partial_ser(&sl(k, lo, hi).map(|r| { let f = if b1 { &r.3 } else { &r.2 }; (r.1, f[0], f[3], r.4) }).collect::<Vec<_>>());
    let lagic = |lo: i64, hi: i64, b1: bool, j: usize| (0..2).map(|k| spear(&sl(k, lo, hi).map(|r| (if b1 { r.3[j] } else { r.2[j] }, r.4)).collect::<Vec<_>>())).sum::<f64>() / 2.0;
    let yrs = [("설계 전체", d0, d1), ("2024H2", d0, d(2025, 1, 1)), ("2025", d(2025, 1, 1), d(2026, 1, 1)), ("2026~08", d(2026, 1, 1), d1), ("확인(보조)", d1, END)];
    let mut md = String::from("# 호가 불균형 신선도 결과 원표 (사전등록 docs/prereg/bookdepth_freshness_20261213.md)\n\n## 지연별 단독 IC (60분 · ETH·BTC 평균)\n\n| 띠 · 구간 | 1분 | 5분 | 15분 | 30분 | 60분 | 120분 |\n|---|---|---|---|---|---|---|\n");
    for b1 in [false, true] { for &(nm, lo, hi) in &[yrs[0], yrs[4]] {
        writeln!(md, "| {} {nm} | {} |", if b1 { "±1%" } else { "±5%" }, (0..6).map(|j| format!("{:+.4}", lagic(lo, hi, b1, j))).collect::<Vec<_>>().join(" | ")).unwrap();
    } }
    md += "\n## 편 IC — 30분 전 호가 통제 1분 전 호가\n\n| 구간 | ±5% (주) | ±1% (보조) |\n|---|---|---|\n";
    let mut design = 0.0;
    for &(nm, lo, hi) in &yrs[..4] {
        let v5 = (ic3(&part(0, lo, hi, false)) + ic3(&part(1, lo, hi, false))) / 2.0;
        let v1 = (ic3(&part(0, lo, hi, true)) + ic3(&part(1, lo, hi, true))) / 2.0;
        if nm == "설계 전체" { design = v5 }
        writeln!(md, "| {nm} | {v5:+.4} | {v1:+.4} |").unwrap();
    }
    if design <= 0.0 { md += "\n설계 편 IC ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0xbdf_7e54_2026_1213);
        let (pe, pb) = (part(0, d1, END, false), part(1, d1, END, false));
        let (ie, ib) = (ic3(&pe), ic3(&pb));
        let (est, p, se, _, _, h1, h2) = pool_ic(&[pe, pb], &[0, 1], 1.0, &mut rng);
        let i1 = (ic3(&part(0, d1, END, true)) + ic3(&part(1, d1, END, true))) / 2.0;
        writeln!(md, "\n## 주 판정 — 확인 (2026-08-23 ~ 12-06) · ±5% 편 IC\n\n| 묶음 | 단측 p | se | 검정력 설계 · 절반 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {est:+.4} | {p:.4} | {se:.4} | {:.0}% · {:.0}% | {ie:+.4} · {ib:+.4} | {h1:+.4} · {h2:+.4} |\n\n보조: 확인 ±1% 편 IC {i1:+.4}", phi(design / se - 1.2816) * 100.0, phi(design / 2.0 / se - 1.2816) * 100.0).unwrap();
    }
    std::fs::write(format!("{}/bdfresh.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// bookDepth 시각표 누수 점검 (docs/prereg/bookdepth_timestamp_audit_20261213.md)
///   rtresearch bdstamp <m1t> <새 zip 폴더>
pub fn run_bdstamp(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let from = rtbase::days_from_civil(2026, 8, 23) * 86_400_000;
    let mut md = String::from("# bookDepth 시각표 누수 점검 원표 (사전등록 docs/prereg/bookdepth_timestamp_audit_20261213.md)\n\n| 종목 | 스냅숏 | k=−3 | −2 | −1 | 0 | +1 | +2 | +3 | 가장 가까운 k 비율(−3..+3) |\n|---|---|---|---|---|---|---|---|---|---|\n");
    // 선택 a[2] = 쉼표 종목 목록(USDC 는 같은 코인 USDT 가격으로 대조 · 출력 bdstamp_usdc.md)
    let syms: Vec<String> = a.get(2).map_or(["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"].map(String::from).to_vec(), |x| x.split(',').map(String::from).collect());
    for s in &syms {
        let m = M::load(&format!("{}/m1t_{}.txt", a[0], s.replace("USDC", "USDT")));
        let mut snap: BTreeMap<i64, [f64; 4]> = BTreeMap::new(); // [매수 명목, 매수 수량, 매도 명목, 매도 수량] ±0.2%
        for f in crate::mfex::files(&format!("{}/{s}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| {
                let v: Vec<&str> = l.split(',').collect();
                if v.len() < 4 { return }
                let (Some(t), Ok(pc), Ok(dq), Ok(no)) = (crate::mfex::ts_of(v[0]), v[1].parse::<f64>(), v[2].parse::<f64>(), v[3].parse::<f64>()) else { return };
                let j = if (pc + 0.2).abs() < 1e-6 { 0 } else if (pc - 0.2).abs() < 1e-6 { 2 } else { return };
                let e = snap.entry(t).or_insert([f64::NAN; 4]); e[j] = no; e[j + 1] = dq;
            });
        }
        let mut dev: Vec<Vec<f64>> = vec![vec![]; 7];
        let mut best = [0usize; 7];
        for (&t, q) in snap.range(from..END) {
            if !(q[1] > 0.0 && q[3] > 0.0) { continue }
            let mid = ((q[0] / q[1]) * (q[2] / q[3])).sqrt();
            let f = t - t.rem_euclid(MINUTE);
            let d: Vec<f64> = (-3i64..=3).map(|k| m.at(f + k * MINUTE).filter(|&i| m.real[i]).map_or(f64::NAN, |i| (mid.ln() - m.c[i].ln()).abs() * 1e4)).collect();
            if !d.iter().all(|x| x.is_finite()) || !mid.is_finite() { continue }
            for k in 0..7 { dev[k].push(d[k]) }
            best[(0..7).min_by(|&x, &y| d[x].total_cmp(&d[y])).unwrap()] += 1;
        }
        let n = dev[0].len();
        let med = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
        let meds: Vec<String> = dev.iter_mut().map(|v| if v.is_empty() { "—".into() } else { format!("{:.2}", med(v)) }).collect();
        writeln!(md, "| {s} | {n} | {} | {} |", meds.join(" | "), best.iter().map(|b| format!("{:.0}%", *b as f64 * 100.0 / n.max(1) as f64)).collect::<Vec<_>>().join(" ")).unwrap();
    }
    md += "\n값 = |ln 내재중간가 − ln P_k| 중앙값(bp) · P_k = (스냅숏 분 시작 + k분)에 끝나는 1분봉 종가 · 실제 봉만\n";
    std::fs::write(format!("{}/bdstamp{}.md", a[0], if a.len() > 2 { "_usdc" } else { "" }), &md).unwrap();
    println!("{md}");
}

/// 호가 ±5% → 4h 위 폭·아래 폭 (docs/prereg/bookdepth_excursion_20261213.md)
///   rtresearch bdexc <m1t> <옛 parquet> <새 zip>
pub fn run_bdexc(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 행 = (τ, 날, imb, rv24, U, D, r4)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64, f64)>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let ts = bd_snaps(&a[1], &a[2], s).0;
        let mut cs = vec![0.0; m.n() + 1];
        for i in 1..m.n() { cs[i + 1] = cs[i] + (m.c[i] / m.c[i - 1]).ln().powi(2) }
        let mut o = vec![];
        let mut tau = d0;
        while tau + 240 * MINUTE <= END {
            let k = ts.partition_point(|x| x.0 <= tau - MINUTE);
            if let (true, Some(i)) = (k > 0 && ts[k - 1].0 >= tau - 10 * MINUTE, m.at(tau).filter(|&i| i >= 1440 && i + 240 < m.n())) {
                let p0 = m.c[i];
                let (mut hi, mut lo) = (f64::MIN, f64::MAX);
                for j in i + 1..=i + 240 { hi = hi.max(m.h[j]); lo = lo.min(m.l[j]) }
                let rv = cs[i + 1] - cs[i + 1 - 1440];
                let r = (hi / p0 - 1.0, 1.0 - lo / p0, m.c[i + 240] / p0 - 1.0);
                if [p0, rv, r.0, r.1, r.2].iter().all(|v| v.is_finite()) { o.push((tau, tau.div_euclid(86_400_000), ts[k - 1].1, rv, r.0, r.1, r.2)) }
            }
            tau += 15 * MINUTE;
        }
        eprintln!("{s}: 행 {}", o.len());
        rows.push(o);
    }
    // 판 j: 0 = −D(받침) · 1 = U(끌어올림) · 2 = U−D(보조)
    let yv = |r: &(i64, i64, f64, f64, f64, f64, f64), j: usize| match j { 0 => -r.5, 1 => r.4, _ => r.4 - r.5 };
    let part = |k: usize, lo: i64, hi: i64, j: usize| partial_ser(&rows[k].iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.1, r.2, r.3, yv(r, j))).collect::<Vec<_>>());
    let ic3 = |v: &[(i64, f64, f64)]| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let both = |lo: i64, hi: i64, j: usize| (ic3(&part(0, lo, hi, j)) + ic3(&part(1, lo, hi, j))) / 2.0;
    let r4ic = |lo: i64, hi: i64| (0..2).map(|k| spear(&rows[k].iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.6)).collect::<Vec<_>>())).sum::<f64>() / 2.0;
    let yrs = [("설계 전체", d0, d1), ("2024H2", d0, d(2025, 1, 1)), ("2025", d(2025, 1, 1), d(2026, 1, 1)), ("2026~08", d(2026, 1, 1), d1)];
    let mut md = String::from("# 호가 ±5% → 4h 위·아래 폭 결과 원표 (사전등록 docs/prereg/bookdepth_excursion_20261213.md)\n\n## 설계 · rv24 통제 편 IC (ETH·BTC 평균)\n\n| 구간 | P1 받침(−D) | P2 끌어올림(U) | 비대칭 U−D(보조) | 4h 수익 IC(대조) |\n|---|---|---|---|---|\n");
    let mut des = [0.0; 2];
    for &(nm, lo, hi) in &yrs {
        let v = [both(lo, hi, 0), both(lo, hi, 1), both(lo, hi, 2)];
        if nm == "설계 전체" { des = [v[0], v[1]] }
        writeln!(md, "| {nm} | {:+.4} | {:+.4} | {:+.4} | {:+.4} |", v[0], v[1], v[2], r4ic(lo, hi)).unwrap();
    }
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let mut rng = Rng(0xbde_c5_2026_1213);
    md += "\n## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 판정 | 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|---|\n";
    let mut ps = [1.0f64; 2];
    for (j, nm) in ["P1 받침(−D)", "P2 끌어올림(U)"].iter().enumerate() {
        if des[j] <= 0.0 { writeln!(md, "| {nm} | 설계 ≤ 0 → 확인 생략 · 불통과 | | | | | |").unwrap(); continue }
        let (pe, pb) = (part(0, d1, END, j), part(1, d1, END, j));
        let (ie, ib) = (ic3(&pe), ic3(&pb));
        let (e, p, se, _, _, h1, h2) = pool_ic(&[pe, pb], &[0, 1], 1.0, &mut rng);
        ps[j] = p;
        writeln!(md, "| {nm} | {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {ie:+.4} · {ib:+.4} | {h1:+.4} · {h2:+.4} |", phi(des[j] / se - 1.2816) * 100.0).unwrap();
    }
    let (lo, hi) = if ps[0] <= ps[1] { (0, 1) } else { (1, 0) };
    let mut sv = [false; 2]; sv[lo] = ps[lo] < 0.05; sv[hi] = ps[lo] < 0.05 && ps[hi] < 0.10;
    writeln!(md, "\nHolm 2(α .10): P1 {} · P2 {}\n\n보조(확인): 비대칭 편 IC {:+.4} · 4h 수익 IC {:+.4}", if sv[0] { "생존" } else { "—" }, if sv[1] { "생존" } else { "—" }, both(d1, END, 2), r4ic(d1, END)).unwrap();
    std::fs::write(format!("{}/bdexc.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 내재 변동성 지수(BVOL) → 방향, 2026 만 (docs/prereg/implied_vol_direction_2026_20261213.md)
///   rtresearch ivdir <m1t> <bvol 폴더(심볼별 하위 · 일별 zip)>
pub fn run_ivdir(a: &[String]) {
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (w0, t0, t1) = (d(2025, 12, 1), d(2026, 1, 1), d(2026, 12, 6) + 86_400_000);
    let nh = ((t1 + 25 * HOUR - w0) / HOUR) as usize;
    // 행 = (τ, 날, z(S1), e(S2), y4, y24, r24)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64, f64)>> = vec![];
    for (s, b) in [("ETHUSDT", "ETHBVOLUSDT"), ("BTCUSDT", "BTCBVOLUSDT")] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let mut mins: BTreeMap<i64, (i64, f64)> = BTreeMap::new(); // 분 시작 → (마지막 계산 시각, 값)
        for f in crate::mfex::files(&format!("{}/{b}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| {
                let v: Vec<&str> = l.split(',').collect();
                if v.len() < 5 { return }
                let (Ok(t), Ok(x)) = (v[0].parse::<i64>(), v[4].parse::<f64>()) else { return };
                let e = mins.entry(t - t.rem_euclid(60_000)).or_insert((i64::MIN, f64::NAN));
                if t > e.0 { *e = (t, x) }
            });
        }
        let iv: Vec<f64> = (0..nh).map(|k| { let tau = w0 + k as i64 * HOUR; mins.range(tau - 600_000..=tau - 120_000).next_back().map_or(f64::NAN, |(_, v)| v.1) }).collect();
        let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
        let p: Vec<f64> = (0..nh).map(|k| px(w0 + k as i64 * HOUR)).collect();
        let x: Vec<f64> = (0..nh).map(|k| if k >= 4 { (iv[k] / iv[k - 4]).ln() } else { f64::NAN }).collect();
        let r4: Vec<f64> = (0..nh).map(|k| if k >= 4 { (p[k] / p[k - 4]).ln() } else { f64::NAN }).collect();
        let mut o = vec![];
        for k in 720..nh - 24 {
            let tau = w0 + k as i64 * HOUR;
            if tau < t0 || tau >= t1 { continue }
            let past: Vec<usize> = (k - 720..k).collect();
            let lv: Vec<f64> = past.iter().map(|&j| iv[j]).filter(|v| v.is_finite()).collect();
            let z = if lv.len() >= 576 { let mu = lv.iter().sum::<f64>() / lv.len() as f64; let sd = (lv.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / (lv.len() - 1) as f64).sqrt(); (iv[k] - mu) / sd } else { f64::NAN };
            let pr: Vec<(f64, f64)> = past.iter().filter(|&&j| x[j].is_finite() && r4[j].is_finite()).map(|&j| (r4[j], x[j])).collect();
            let e = if pr.len() >= 576 {
                let n = pr.len() as f64; let (mr, mx) = (pr.iter().map(|q| q.0).sum::<f64>() / n, pr.iter().map(|q| q.1).sum::<f64>() / n);
                let (mut sxy, mut sxx) = (0.0, 0.0); for q in &pr { sxy += (q.0 - mr) * (q.1 - mx); sxx += (q.0 - mr).powi(2) }
                let bb = sxy / sxx; x[k] - (mx - bb * mr) - bb * r4[k]
            } else { f64::NAN };
            o.push((tau, tau.div_euclid(86_400_000), z, e, p[k + 4] / p[k] - 1.0, p[k + 24] / p[k] - 1.0, p[k] / p[k - 24] - 1.0));
        }
        eprintln!("{s}: 정시 {} · iv 유효 {} · z 유효 {} · e 유효 {}", o.len(), iv.iter().filter(|v| v.is_finite()).count(), o.iter().filter(|r| r.2.is_finite()).count(), o.iter().filter(|r| r.3.is_finite()).count());
        rows.push(o);
    }
    let ser = |f: &dyn Fn(&(i64, i64, f64, f64, f64, f64, f64)) -> (f64, f64)| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().map(|r| { let (x, y) = f(r); (r.1, x, y) }).filter(|r| r.1.is_finite() && r.2.is_finite()).collect()).collect() };
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let mut rng = Rng(0x1fd1_2026_1213);
    let mut md = String::from("# BVOL 내재 변동성 → 방향 결과 원표 (사전등록 docs/prereg/implied_vol_direction_2026_20261213.md)\n\n## 주 판정 (주장 방향으로 부호 맞춤)\n\n| 판정 | 묶음 IC | 단측 p | se | 검정력 .05 · .03 | ETH · BTC | 앞 반 · 뒤 반 | 행 |\n|---|---|---|---|---|---|---|---|\n");
    let mut ps = [1.0f64; 2];
    let mains: [(&str, f64, Vec<Vec<(i64, f64, f64)>>); 2] = [("S1 수준 z → 24h (IC>0)", 1.0, ser(&|r| (r.2, r.5))), ("S2 설명 안 된 상승 → 4h (IC<0)", -1.0, ser(&|r| (r.3, r.4)))];
    for (j, (nm, sg, sr)) in mains.iter().enumerate() {
        let (e, p, se, per, _, h1, h2) = pool_ic(sr, &[0, 1], *sg, &mut rng);
        ps[j] = p;
        writeln!(md, "| {nm} | {e:+.4} | {p:.4} | {se:.4} | {:.0}% · {:.0}% | {:+.4} · {:+.4} | {h1:+.4} · {h2:+.4} | {} |", phi(0.05 / se - 1.2816) * 100.0, phi(0.03 / se - 1.2816) * 100.0, per.first().copied().unwrap_or(f64::NAN), per.get(1).copied().unwrap_or(f64::NAN), sr[0].len()).unwrap();
    }
    let (lo, hi) = if ps[0] <= ps[1] { (0, 1) } else { (1, 0) };
    let mut sv = [false; 2]; sv[lo] = ps[lo] < 0.05; sv[hi] = ps[lo] < 0.05 && ps[hi] < 0.10;
    writeln!(md, "\nHolm 2(α .10): S1 {} · S2 {}\n\n## 보조 (판정에 안 씀 · 주장 방향 부호)\n", if sv[0] { "생존" } else { "—" }, if sv[1] { "생존" } else { "—" }).unwrap();
    for (nm, sg, sr) in [("S1 → 4h", 1.0, ser(&|r| (r.2, r.4))), ("S2 → 24h", -1.0, ser(&|r| (r.3, r.5)))] {
        let (e, p, _, per, _, _, _) = pool_ic(&sr, &[0, 1], sg, &mut rng);
        writeln!(md, "- {nm}: {e:+.4} (p {p:.3}) · ETH {:+.4} · BTC {:+.4}", per.first().copied().unwrap_or(f64::NAN), per.get(1).copied().unwrap_or(f64::NAN)).unwrap();
    }
    for k in 0..2 {
        let t: Vec<(i64, f64, f64, f64)> = rows[k].iter().filter(|r| r.2.is_finite() && r.6.is_finite() && r.5.is_finite()).map(|r| (r.1, r.2, r.6, r.5)).collect();
        let pz = partial_ser(&t);
        writeln!(md, "- S1 직전 24h 수익 통제 편 IC({}): {:+.4} · IC(z, 직전 24h) {:+.4}", ["ETH", "BTC"][k], spear(&pz.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>()), spear(&t.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).unwrap();
    }
    std::fs::write(format!("{}/ivdir.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 선물 vs 지수 15분 괴리 변화 → 60분 (docs/prereg/perp_index_lead_20261213.md)
///   rtresearch pxlead <m1t> <idx 폴더(심볼별 하위 · 월·일 zip)>
pub fn run_pxlead(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 행 = (τ, 날, g, r15, lvl, [y15, y60, y240])
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, [f64; 3])>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let mut ix: std::collections::HashMap<i64, f64> = std::collections::HashMap::new(); // 분 끝 → 지수 종가
        for f in crate::mfex::files(&format!("{}/{s}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| {
                let v: Vec<&str> = l.split(',').collect();
                if v.len() < 5 { return }
                if let (Ok(t), Ok(c)) = (v[0].parse::<i64>(), v[4].parse::<f64>()) { ix.insert(t + MINUTE, c); }
            });
        }
        let px = |t: i64| m.at(t).filter(|&i| m.real[i]).map_or(f64::NAN, |i| m.c[i].ln());
        let ii = |t: i64| ix.get(&t).map_or(f64::NAN, |c| c.ln());
        let mut o = vec![];
        let mut tau = d0;
        while tau + 240 * MINUTE <= END {
            let (p0, p15, i0, i15) = (px(tau), px(tau - 15 * MINUTE), ii(tau), ii(tau - 15 * MINUTE));
            let g = (p0 - p15) - (i0 - i15);
            if g.is_finite() { o.push((tau, tau.div_euclid(86_400_000), g, p0 - p15, p0 - i0, [15i64, 60, 240].map(|h| px(tau + h * MINUTE) - p0))) }
            tau += 15 * MINUTE;
        }
        eprintln!("{s}: 지수 분 {} · 행 {}", ix.len(), o.len());
        rows.push(o);
    }
    let part = |k: usize, lo: i64, hi: i64, q: usize| partial_ser(&rows[k].iter().filter(|r| r.0 >= lo && r.0 < hi && r.5[q].is_finite()).map(|r| (r.1, r.2, r.3, r.5[q])).collect::<Vec<_>>());
    let ic3 = |v: &[(i64, f64, f64)]| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let both = |lo: i64, hi: i64, q: usize| (ic3(&part(0, lo, hi, q)) + ic3(&part(1, lo, hi, q))) / 2.0;
    let raw = |lo: i64, hi: i64, q: usize, f: &dyn Fn(&(i64, i64, f64, f64, f64, [f64; 3])) -> f64| (0..2).map(|k| spear(&rows[k].iter().filter(|r| r.0 >= lo && r.0 < hi && r.5[q].is_finite()).map(|r| (f(r), r.5[q])).collect::<Vec<_>>())).sum::<f64>() / 2.0;
    let yrs = [("설계 전체", d0, d1), ("2024H2", d0, d(2025, 1, 1)), ("2025", d(2025, 1, 1), d(2026, 1, 1)), ("2026~08", d(2026, 1, 1), d1), ("확인(보조 열만)", d1, END)];
    let mut md = String::from("# 선물 vs 지수 15분 괴리 → 60분 결과 원표 (사전등록 docs/prereg/perp_index_lead_20261213.md)\n\n| 구간 | 편 IC(g,y60\\|r15) | g 단독 60분 | 괴리 수준 60분 | 편 15분 | 편 4h |\n|---|---|---|---|---|---|\n");
    for &(nm, lo, hi) in &yrs {
        let main = if hi == END { "(주 판정 아래)".to_string() } else { format!("{:+.4}", both(lo, hi, 1)) };
        writeln!(md, "| {nm} | {main} | {:+.4} | {:+.4} | {:+.4} | {:+.4} |", raw(lo, hi, 1, &|r| r.2), raw(lo, hi, 1, &|r| r.4), both(lo, hi, 0), both(lo, hi, 2)).unwrap();
    }
    let des = both(d0, d1, 1);
    if des.abs() < 0.005 { writeln!(md, "\n설계 |편 IC| {:.4} < .005 → 사전등록대로 불통과(확인 생략)", des.abs()).unwrap() } else {
        let sg = des.signum();
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x9f1e_ad_2026_1213);
        let (pe, pb) = (part(0, d1, END, 1), part(1, d1, END, 1));
        let (ie, ib) = (sg * ic3(&pe), sg * ic3(&pb));
        let (e, p, se, _, _, h1, h2) = pool_ic(&[pe, pb], &[0, 1], sg, &mut rng);
        writeln!(md, "\n## 주 판정 — 확인 (2026-08-23 ~ 12-06) · 부호 s = {sg:+} (설계 {des:+.4})\n\n| s×편 IC | 단측 p | se | 검정력 |설계| | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {ie:+.4} · {ib:+.4} | {h1:+.4} · {h2:+.4} |", phi(des.abs() / se - 1.2816) * 100.0).unwrap();
    }
    std::fs::write(format!("{}/pxlead.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 코인 합친 호가 ±5% → 주식 선물 60분 (docs/prereg/crypto_book_to_stocks_20261213.md)
///   rtresearch bdstk <m1t> <옛 parquet> <새 zip>
pub fn run_bdstk(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let d1 = d(2026, 8, 23);
    let books: Vec<Vec<(i64, f64)>> = ["ETHUSDT", "BTCUSDT"].iter().map(|s| bd_snaps(&a[1], &a[2], s).0).collect();
    let bk = |k: usize, tau: i64| { let v = &books[k]; let j = v.partition_point(|x| x.0 <= tau - MINUTE); (j > 0 && v[j - 1].0 >= tau - 10 * MINUTE).then(|| v[j - 1].1) };
    let cm: Vec<M> = ["ETHUSDT", "BTCUSDT"].iter().map(|s| M::load(&format!("{}/m1t_{s}.txt", a[0]))).collect();
    let cr15 = |tau: i64| (0..2).map(|k| { let p = |t: i64| cm[k].at(t).map_or(f64::NAN, |i| cm[k].c[i].ln()); p(tau) - p(tau - 15 * MINUTE) }).sum::<f64>() / 2.0;
    let stk = ["SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    // 행 = (τ, 날, x, 코인 r15, [y15, y60, y240], 정규장?)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, [f64; 3], bool)>> = vec![];
    for s in stk {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let px = |t: i64| m.at(t).filter(|&i| m.real[i]).map_or(f64::NAN, |i| m.c[i].ln());
        let t0 = crate::zzentry::t0_of(s);
        let mut o = vec![];
        let mut tau = t0 - t0.rem_euclid(15 * MINUTE) + 15 * MINUTE;
        while tau + 240 * MINUTE <= END {
            if let (Some(e), Some(b)) = (bk(0, tau), bk(1, tau)) {
                let p0 = px(tau);
                let day = tau.div_euclid(86_400_000);
                let ms = tau.rem_euclid(86_400_000);
                let rth = (1..=5).contains(&(day + 4).rem_euclid(7)) && ms >= 13 * HOUR + 30 * MINUTE && ms < 20 * HOUR; // ponytail: 미국 휴장일·서머타임 무시(UTC 13:30~20:00 고정) · 12-13 요일 고침(전엔 일~목)
                if p0.is_finite() { o.push((tau, day, (e + b) / 2.0, cr15(tau), [15i64, 60, 240].map(|h| px(tau + h * MINUTE) - p0), rth)) }
            }
            tau += 15 * MINUTE;
        }
        eprintln!("{s}: 행 {}", o.len());
        rows.push(o);
    }
    let ser = |lo: i64, hi: i64, q: usize, f: &dyn Fn(bool) -> bool| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().filter(|r| r.0 >= lo && r.0 < hi && r.4[q].is_finite() && f(r.5)).map(|r| (r.1, r.2, r.4[q])).collect()).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let all = |_: bool| true;
    let (des, dper) = pt(&ser(0, d1, 1, &all));
    let mut md = String::from("# 코인 합친 호가 → 주식 선물 결과 원표 (사전등록 docs/prereg/crypto_book_to_stocks_20261213.md)\n\n");
    writeln!(md, "## 설계 (상장 ~ 2026-08-22) · 60분 점 IC\n\n묶음 {des:+.4} · SOXL {:+.4} · QQQ {:+.4} · SPY {:+.4}\n", dper[0], dper[1], dper[2]).unwrap();
    if des <= 0.0 { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0xbd57_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&ser(d1, END, 1, &all), &[0, 1, 2], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06) · 60분\n\n| 묶음 IC | 단측 p | se | 검정력 설계 | SOXL · QQQ · SPY | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, per.iter().map(|v| format!("{v:+.4}")).collect::<Vec<_>>().join(" · ")).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 묶음 점 IC)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    let rth = |b: bool| b; let off = |b: bool| !b;
    for (nm, q, f) in [("60분 정규장", 1usize, &rth as &dyn Fn(bool) -> bool), ("60분 장외", 1, &off), ("15분", 0, &all), ("4h", 2, &all)] {
        writeln!(md, "| {nm} | {:+.4} | {:+.4} |", pt(&ser(0, d1, q, f)).0, pt(&ser(d1, END, q, f)).0).unwrap();
    }
    for (nm, lo, hi) in [("설계", 0, d1), ("확인", d1, END)] {
        let v: Vec<f64> = rows.iter().map(|u| { let t: Vec<(i64, f64, f64, f64)> = u.iter().filter(|r| r.0 >= lo && r.0 < hi && r.4[1].is_finite() && r.3.is_finite()).map(|r| (r.1, r.2, r.3, r.4[1])).collect(); let ps = partial_ser(&t); spear(&ps.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>()) }).collect();
        writeln!(md, "| 코인 15분 수익 통제 편 60분({nm}) | {:+.4} | (SOXL {:+.4} · QQQ {:+.4} · SPY {:+.4}) |", v.iter().sum::<f64>() / 3.0, v[0], v[1], v[2]).unwrap();
    }
    std::fs::write(format!("{}/bdstk.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 주식 선물 자기 호가 ±1% → 60분 (docs/prereg/stock_own_near_book_20261213.md)
///   rtresearch bdstk1 <m1t> <옛 parquet> <새 zip>
pub fn run_bdstk1(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d1 = rtbase::days_from_civil(2026, 8, 23) * 86_400_000;
    // 행 = (τ, 날, imb1, imb5, r60, y60, 정규장?)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64, bool)>> = vec![];
    for s in ["SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let lv: Vec<(i64, [f64; 10])> = bd_levels(&a[1], &a[2], s).0.into_iter().filter(|x| x.1.iter().all(|v| v.is_finite() && *v > 0.0)).collect();
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let px = |t: i64| m.at(t).filter(|&i| m.real[i]).map_or(f64::NAN, |i| m.c[i].ln());
        let t0 = crate::zzentry::t0_of(s);
        let mut o = vec![];
        let mut tau = t0 - t0.rem_euclid(15 * MINUTE) + 15 * MINUTE;
        while tau + 60 * MINUTE <= END {
            let j = lv.partition_point(|x| x.0 <= tau - MINUTE);
            if j > 0 && lv[j - 1].0 >= tau - 10 * MINUTE {
                let q = &lv[j - 1].1;
                let p0 = px(tau);
                let ms = tau.rem_euclid(86_400_000);
                let day = tau.div_euclid(86_400_000);
                let rth = (1..=5).contains(&(day + 4).rem_euclid(7)) && ms >= 13 * HOUR + 30 * MINUTE && ms < 20 * HOUR; // ponytail: 휴장·서머타임 무시 · 12-13 요일 고침(전엔 일~목)
                let y = px(tau + 60 * MINUTE) - p0;
                if y.is_finite() { o.push((tau, day, (q[0] - q[5]) / (q[0] + q[5]), (q[4] - q[9]) / (q[4] + q[9]), p0 - px(tau - 60 * MINUTE), y, rth)) }
            }
            tau += 15 * MINUTE;
        }
        eprintln!("{s}: 스냅숏 {} · 행 {}", lv.len(), o.len());
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64, bool);
    let ser = |lo: i64, hi: i64, f: &dyn Fn(&R) -> Option<f64>| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().filter(|r| r.0 >= lo && r.0 < hi).filter_map(|r| f(r).map(|x| (r.1, x, r.5))).collect()).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let x1 = |r: &R| Some(r.2);
    let (des, dper) = pt(&ser(0, d1, &x1));
    let mut md = format!("# 주식 선물 자기 호가 ±1% → 60분 결과 원표 (사전등록 docs/prereg/stock_own_near_book_20261213.md)\n\n## 설계 (상장 ~ 2026-08-22)\n\n묶음 {des:+.4} · SOXL {:+.4} · QQQ {:+.4} · SPY {:+.4}\n\n", dper[0], dper[1], dper[2]);
    if des <= 0.0 { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0xbd51_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&ser(d1, END, &x1), &[0, 1, 2], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 IC | 단측 p | se | 검정력 설계 | SOXL · QQQ · SPY | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, per.iter().map(|v| format!("{v:+.4}")).collect::<Vec<_>>().join(" · ")).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 묶음 점 IC)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    let rth = |r: &R| r.6.then_some(r.2); let off = |r: &R| (!r.6).then_some(r.2); let x5 = |r: &R| Some(r.3);
    for (nm, f) in [("±1% 정규장", &rth as &dyn Fn(&R) -> Option<f64>), ("±1% 장외", &off), ("±5% 60분", &x5)] {
        writeln!(md, "| {nm} | {:+.4} | {:+.4} |", pt(&ser(0, d1, f)).0, pt(&ser(d1, END, f)).0).unwrap();
    }
    let parts = |lo: i64, hi: i64| -> f64 { rows.iter().map(|u| { let t: Vec<(i64, f64, f64, f64)> = u.iter().filter(|r| r.0 >= lo && r.0 < hi && r.4.is_finite()).map(|r| (r.1, r.2, r.4, r.5)).collect(); spear(&partial_ser(&t).iter().map(|r| (r.1, r.2)).collect::<Vec<_>>()) }).sum::<f64>() / 3.0 };
    writeln!(md, "| ±1% 직전 60분 수익 통제 편 | {:+.4} | {:+.4} |", parts(0, d1), parts(d1, END)).unwrap();
    std::fs::write(format!("{}/bdstk1.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 평균 체결 크기 × 4h 움직임 → 다음 4h (docs/prereg/avg_trade_size_continuation_20261213.md)
///   rtresearch tsize <출력 폴더> <kl 폴더(심볼별 1분 klines zip)>
pub fn run_tsize(a: &[String]) {
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 행 = (τ, 날, x=r4·s, r4, s, y4, y24)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64, f64)>> = vec![];
    for sy in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let mut mins: BTreeMap<i64, (f64, f64, f64)> = BTreeMap::new(); // 분 시작 → (종가, 대금, 건수)
        for f in crate::mfex::files(&format!("{}/{sy}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| {
                let v: Vec<&str> = l.split(',').collect();
                if v.len() < 9 { return }
                if let (Ok(t), Ok(c), Ok(q), Ok(n)) = (v[0].parse::<i64>(), v[4].parse::<f64>(), v[7].parse::<f64>(), v[8].parse::<f64>()) { mins.insert(t, (c, q, n)); }
            });
        }
        let (h0, h1) = (*mins.keys().next().unwrap() / HOUR + 1, *mins.keys().next_back().unwrap() / HOUR);
        let nh = (h1 - h0) as usize;
        let mut c = vec![f64::NAN; nh]; let mut q = vec![0.0; nh]; let mut n = vec![0.0; nh];
        for (&t, &(cc, qq, nn)) in &mins { let k = t / HOUR - h0; if k >= 0 && (k as usize) < nh { let k = k as usize; c[k] = cc; q[k] += qq; n[k] += nn; } } // c = 그 시간 마지막 분 종가
        // 칸 k = [h0+k, h0+k+1) 시간 · τ = 칸 k 끝 → 창 [k-3, k]
        let la: Vec<f64> = (0..nh).map(|k| if k >= 3 { let (sq, sn): (f64, f64) = (k - 3..=k).fold((0.0, 0.0), |a, j| (a.0 + q[j], a.1 + n[j])); if sn > 0.0 { (sq / sn).ln() } else { f64::NAN } } else { f64::NAN }).collect();
        let mut o = vec![];
        for k in 724..nh.saturating_sub(24) {
            let tau = (h0 + k as i64 + 1) * HOUR;
            if tau < d0 { continue }
            let past: Vec<f64> = (k - 720..k).map(|j| la[j]).filter(|v| v.is_finite()).collect();
            if past.len() < 576 || !la[k].is_finite() { continue }
            let s = la[k] - past.iter().sum::<f64>() / past.len() as f64;
            let r4 = (c[k] / c[k - 4]).ln();
            o.push((tau, tau.div_euclid(86_400_000), r4 * s, r4, s, (c[k + 4] / c[k]).ln(), (c[k + 24] / c[k]).ln()));
        }
        o.retain(|r| r.3.is_finite() && r.5.is_finite() && r.0 + 4 * HOUR <= END);
        eprintln!("{sy}: 분 {} · 행 {}", mins.len(), o.len());
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| { let t: Vec<(i64, f64, f64, f64)> = u.iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.1, r.2, r.3, yf(r))).collect(); partial_ser(&t) }).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let y4 = |r: &R| r.5; let y24 = |r: &R| r.6;
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let (des, dper) = pt(&part(0, d1, &y4));
    let mut md = format!("# 평균 체결 크기 × 4h → 4h 결과 원표 (사전등록 docs/prereg/avg_trade_size_continuation_20261213.md)\n\n## 설계 (ETF 이후·상장 ~ 2026-08-22) · 편 IC(r4·s, y4 | r4)\n\n묶음 {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dper));
    if des <= 0.0 { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x75_12e_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(d1, END, &y4), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH·BTC·SOXL·QQQ·SPY | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 5종목 평균)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 편 IC 24h | {:+.4} | {:+.4} |", pt(&part(0, d1, &y24)).0, pt(&part(d1, END, &y24)).0).unwrap();
    let split = |lo: i64, hi: i64, top: bool| -> f64 { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && (r.4 > 0.0) == top).map(|r| (r.3, r.5)).collect::<Vec<_>>())).sum::<f64>() / 5.0 };
    writeln!(md, "| IC(r4,y4) 큰 체결 반 | {:+.4} | {:+.4} |\n| IC(r4,y4) 작은 체결 반 | {:+.4} | {:+.4} |", split(0, d1, true), split(d1, END, true), split(0, d1, false), split(d1, END, false)).unwrap();
    let sol = |lo: i64, hi: i64| rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.4, r.5)).collect::<Vec<_>>())).sum::<f64>() / 5.0;
    writeln!(md, "| s 단독 IC 4h | {:+.4} | {:+.4} |", sol(0, d1), sol(d1, END)).unwrap();
    std::fs::write(format!("{}/tsize.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 매수·매도 체결 가격 충격 비대칭 → 다음 4h (docs/prereg/impact_asymmetry_20261213.md)
///   rtresearch impasym <출력 폴더> <kl 폴더> <옛 bookDepth parquet> <새 bookDepth zip>
pub fn run_impasym(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 행 = (τ, 날, A, r4, y4, y60)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64)>> = vec![];
    let mut bookc = vec![];
    for (si, sy) in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"].iter().enumerate() {
        let mut mins: BTreeMap<i64, (f64, f64)> = BTreeMap::new(); // 분 시작 → (종가, 순 테이커 대금)
        for f in crate::mfex::files(&format!("{}/{sy}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| {
                let v: Vec<&str> = l.split(',').collect();
                if v.len() < 11 { return }
                if let (Ok(t), Ok(c), Ok(q), Ok(tb)) = (v[0].parse::<i64>(), v[4].parse::<f64>(), v[7].parse::<f64>(), v[10].parse::<f64>()) { mins.insert(t, (c, 2.0 * tb - q)); }
            });
        }
        let m0 = *mins.keys().next().unwrap();
        let nm = ((*mins.keys().next_back().unwrap() - m0) / MINUTE + 1) as usize;
        let mut c = vec![f64::NAN; nm]; let mut fl = vec![f64::NAN; nm];
        for (&t, &(cc, ff)) in &mins { let k = ((t - m0) / MINUTE) as usize; c[k] = cc; fl[k] = ff; }
        let at = |t: i64| { let k = (t - m0) / MINUTE; if k >= 0 && (k as usize) < nm { c[k as usize] } else { f64::NAN } }; // 분 시작 t 의 종가 = t+1분 시각 가격
        let mut o = vec![];
        let mut tau = (m0 / HOUR + 5) * HOUR;
        while tau + 4 * HOUR <= END {
            if tau >= d0 {
                let (mut np, mut dp, mut nn, mut dn, mut cp, mut cn) = (0.0, 0.0, 0.0, 0.0, 0, 0);
                for t in (tau - 240 * MINUTE..tau).step_by(MINUTE as usize) {
                    let k = ((t - m0) / MINUTE) as usize;
                    if k == 0 { continue }
                    let (r, f) = ((c[k] / c[k - 1]).ln(), fl[k]);
                    if !r.is_finite() || !f.is_finite() || f == 0.0 { continue }
                    if f > 0.0 { np += r * f; dp += f * f; cp += 1 } else { nn += r * f; dn += f * f; cn += 1 }
                }
                if cp >= 30 && cn >= 30 {
                    let (lp, ln) = (np / dp, nn / dn);
                    let aa = (lp - ln) / (lp.abs() + ln.abs());
                    let p0 = at(tau - MINUTE);
                    o.push((tau, tau.div_euclid(86_400_000), aa, (p0 / at(tau - 4 * HOUR - MINUTE)).ln(), (at(tau + 4 * HOUR - MINUTE) / p0).ln(), (at(tau + HOUR - MINUTE) / p0).ln()));
                }
            }
            tau += HOUR;
        }
        o.retain(|r| r.2.is_finite() && r.3.is_finite() && r.4.is_finite());
        eprintln!("{sy}: 분 {} · 행 {}", mins.len(), o.len());
        if si < 2 {
            let bk = bd_snaps(&a[2], &a[3], sy).0;
            let pr: Vec<(f64, f64)> = o.iter().filter(|r| r.0 < d1).filter_map(|r| { let j = bk.partition_point(|x| x.0 <= r.0 - MINUTE); (j > 0 && bk[j - 1].0 >= r.0 - 10 * MINUTE).then(|| (r.2, bk[j - 1].1)) }).collect();
            bookc.push((spear(&pr), pr.len()));
        }
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| { let t: Vec<(i64, f64, f64, f64)> = u.iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.1, r.2, r.3, yf(r))).collect(); partial_ser(&t) }).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let y4 = |r: &R| r.4; let y60 = |r: &R| r.5;
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let (des, dper) = pt(&part(0, d1, &y4));
    let mut md = format!("# 체결 가격 충격 비대칭 → 4h 결과 원표 (사전등록 docs/prereg/impact_asymmetry_20261213.md)\n\n## 설계 (ETF 이후·상장 ~ 2026-08-22) · 편 IC(A, y4 | r4)\n\n묶음 {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dper));
    if des <= 0.0 { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x1a5_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(d1, END, &y4), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH·BTC·SOXL·QQQ·SPY | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 5종목 평균)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 편 IC 60분 | {:+.4} | {:+.4} |", pt(&part(0, d1, &y60)).0, pt(&part(d1, END, &y60)).0).unwrap();
    let sol = |lo: i64, hi: i64| rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect::<Vec<_>>())).sum::<f64>() / 5.0;
    writeln!(md, "| A 단독 IC 4h | {:+.4} | {:+.4} |", sol(0, d1), sol(d1, END)).unwrap();
    writeln!(md, "\n설계 구간 A ↔ 호가 ±5% 불균형 Spearman: ETH {:+.4}(n {}) · BTC {:+.4}(n {})", bookc[0].0, bookc[0].1, bookc[1].0, bookc[1].1).unwrap();
    std::fs::write(format!("{}/impasym.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 업비트 김치 프리미엄 4h 변화 → 바이낸스 다음 4h (docs/prereg/kimchi_premium_intraday_20261213.md)
///   rtresearch kimp <출력 폴더> <kl 폴더> <업비트 폴더(KRW-*.tsv)>
pub fn run_kimp(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let up = |m: &str| -> std::collections::HashMap<i64, f64> { // 봉 끝 시각 → 종가
        std::fs::read_to_string(format!("{}/{m}.tsv", a[2])).unwrap().lines().filter_map(|l| {
            let (t, p) = l.split_once('\t')?;
            let g = |i: usize, j: usize| t.get(i..j)?.parse::<i64>().ok();
            Some((d(g(0, 4)?, g(5, 7)?, g(8, 10)?) + g(11, 13)? * HOUR + HOUR, p.parse().ok()?))
        }).collect()
    };
    let pre = a.get(3).map_or("KRW", |x| x.as_str()); // 거래소 접두어: KRW(업비트) · CB(코인베이스)
    let usdt = up(&format!("{pre}-USDT"));
    // 행 = (τ, 날, x, r4, K, y4, y1, y24, 한국 낮?)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64, f64, f64, bool)>> = vec![];
    for (sy, um) in [("ETHUSDT", "ETH"), ("BTCUSDT", "BTC")] {
        let um = format!("{pre}-{um}");
        let mut cl: std::collections::HashMap<i64, f64> = std::collections::HashMap::new(); // 분 끝 → 종가
        for f in crate::mfex::files(&format!("{}/{sy}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| { let v: Vec<&str> = l.split(',').collect(); if v.len() > 4 { if let (Ok(t), Ok(c)) = (v[0].parse::<i64>(), v[4].parse::<f64>()) { cl.insert(t + MINUTE, c); } } });
        }
        let kc = up(&um);
        let px = |t: i64| cl.get(&t).map_or(f64::NAN, |c| c.ln());
        let kk = |t: i64| match (kc.get(&t), usdt.get(&t)) { (Some(k), Some(u)) => (k / u).ln() - px(t), _ => f64::NAN };
        let mut o = vec![];
        let mut tau = d0;
        while tau + 24 * HOUR <= END {
            let x = kk(tau) - kk(tau - 4 * HOUR);
            let p0 = px(tau);
            let kst = (tau.rem_euclid(86_400_000) / HOUR + 9) % 24; // τ 의 KST 시
            if x.is_finite() && p0.is_finite() { o.push((tau, tau.div_euclid(86_400_000), x, p0 - px(tau - 4 * HOUR), kk(tau), px(tau + 4 * HOUR) - p0, px(tau + HOUR) - p0, px(tau + 24 * HOUR) - p0, (9..18).contains(&kst))) }
            tau += HOUR;
        }
        o.retain(|r| r.3.is_finite() && r.5.is_finite());
        eprintln!("{sy}: 바이낸스 분 {} · 업비트 시 {} · 행 {}", cl.len(), kc.len(), o.len());
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64, f64, f64, bool);
    let part = |k: usize, lo: i64, hi: i64, xf: &dyn Fn(&R) -> Option<f64>, yf: &dyn Fn(&R) -> f64| partial_ser(&rows[k].iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).filter_map(|r| xf(r).map(|x| (r.1, x, r.3, yf(r)))).collect::<Vec<_>>());
    let ic3 = |v: &[(i64, f64, f64)]| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let both = |lo: i64, hi: i64, xf: &dyn Fn(&R) -> Option<f64>, yf: &dyn Fn(&R) -> f64| (ic3(&part(0, lo, hi, xf, yf)) + ic3(&part(1, lo, hi, xf, yf))) / 2.0;
    let xg = |r: &R| Some(r.2); let lv = |r: &R| Some(r.4); let day = |r: &R| r.8.then_some(r.2); let night = |r: &R| (!r.8).then_some(r.2);
    let y4 = |r: &R| r.5; let y1 = |r: &R| r.6; let y24 = |r: &R| r.7;
    let des = both(0, d1, &xg, &y4);
    let mut md = format!("# 김치 프리미엄 4h 변화 → 4h 결과 원표 (사전등록 docs/prereg/kimchi_premium_intraday_20261213.md)\n\n## 설계 (2024-07-23 ~ 2026-08-22) · 편 IC(ΔK4h, y4 | r4)\n\n묶음 {des:+.4} · ETH {:+.4} · BTC {:+.4}\n\n", ic3(&part(0, 0, d1, &xg, &y4)), ic3(&part(1, 0, d1, &xg, &y4)));
    if des.abs() < 0.005 { writeln!(md, "|설계| {:.4} < .005 → 사전등록대로 불통과(확인 생략)", des.abs()).unwrap() } else {
        let sg = des.signum();
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x41_3_2026_1213);
        let (pe, pb) = (part(0, d1, END, &xg, &y4), part(1, d1, END, &xg, &y4));
        let (ie, ib) = (sg * ic3(&pe), sg * ic3(&pb));
        let (e, p, se, _, _, h1, h2) = pool_ic(&[pe, pb], &[0, 1], sg, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06) · 부호 s = {sg:+}\n\n| s×편 IC | 단측 p | se | 검정력 \\|설계\\| | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {ie:+.4} · {ib:+.4} | {h1:+.4} · {h2:+.4} |\n", phi(des.abs() / se - 1.2816) * 100.0).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · ETH·BTC 평균 편 IC | r4)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    for (nm, xf, yf) in [("ΔK → 1h", &xg as &dyn Fn(&R) -> Option<f64>, &y1 as &dyn Fn(&R) -> f64), ("ΔK → 24h", &xg, &y24), ("K 수준 → 4h", &lv, &y4), ("ΔK 한국 낮 → 4h", &day, &y4), ("ΔK 한국 밤 → 4h", &night, &y4)] {
        writeln!(md, "| {nm} | {:+.4} | {:+.4} |", both(0, d1, xf, yf), both(d1, END, xf, yf)).unwrap();
    }
    std::fs::write(if pre == "KRW" { format!("{}/kimp.md", a[0]) } else { format!("{}/kimp_{pre}.md", a[0]) }, &md).unwrap();
    println!("{md}");
}

/// 한국 개인 거래 비중(업비트/바이낸스 대금) → 다음 4h (docs/prereg/korean_volume_share_20261213.md)
///   rtresearch krvol <출력 폴더> <kl 폴더> <업비트 폴더(KRW-*_v.tsv)>
pub fn run_krvol(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let up = |m: &str| -> std::collections::HashMap<i64, (f64, f64)> { // 봉 시작 → (종가, KRW 대금)
        std::fs::read_to_string(format!("{}/{m}_v.tsv", a[2])).unwrap().lines().filter_map(|l| {
            let v: Vec<&str> = l.split('\t').collect();
            let t = v.first()?; let g = |i: usize, j: usize| t.get(i..j)?.parse::<i64>().ok();
            Some((d(g(0, 4)?, g(5, 7)?, g(8, 10)?) + g(11, 13)? * HOUR, (v.get(1)?.parse().ok()?, v.get(2)?.parse().ok()?)))
        }).collect()
    };
    let usdt = up("KRW-USDT");
    // 행 = (τ, 날, x, r4, y4, y24, 한국 낮?)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64, bool)>> = vec![];
    for (sy, um) in [("ETHUSDT", "KRW-ETH"), ("BTCUSDT", "KRW-BTC")] {
        let mut cl: std::collections::HashMap<i64, f64> = std::collections::HashMap::new(); // 분 끝 → 종가
        let mut bq: std::collections::HashMap<i64, f64> = std::collections::HashMap::new(); // 시 시작 → 대금
        for f in crate::mfex::files(&format!("{}/{sy}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| { let v: Vec<&str> = l.split(',').collect(); if v.len() > 7 { if let (Ok(t), Ok(c), Ok(q)) = (v[0].parse::<i64>(), v[4].parse::<f64>(), v[7].parse::<f64>()) { if cl.insert(t + MINUTE, c).is_none() { *bq.entry(t - t.rem_euclid(HOUR)).or_insert(0.0) += q; } } } });
        }
        let kc = up(um);
        let px = |t: i64| cl.get(&t).map_or(f64::NAN, |c| c.ln());
        let vs = |tau: i64| -> f64 { // 창 [τ−4h, τ) 비중
            let (mut u, mut b, mut n) = (0.0, 0.0, 0);
            for h in 1..=4 { let hs = tau - h * HOUR; if let (Some(k), Some(us)) = (kc.get(&hs), usdt.get(&hs)) { u += k.1 / us.0; n += 1; } b += bq.get(&hs).copied().unwrap_or(0.0); }
            if n >= 3 && b > 0.0 && u > 0.0 { (u / b).ln() } else { f64::NAN }
        };
        let t0 = d0 - 31 * 86_400_000;
        let nh = ((END - t0) / HOUR) as usize;
        let v: Vec<f64> = (0..nh).map(|k| vs(t0 + k as i64 * HOUR)).collect();
        let mut o = vec![];
        for k in 720..nh {
            let tau = t0 + k as i64 * HOUR;
            if tau < d0 || tau + 24 * HOUR > END || !v[k].is_finite() { continue }
            let past: Vec<f64> = v[k - 720..k].iter().copied().filter(|x| x.is_finite()).collect();
            if past.len() < 576 { continue }
            let x = v[k] - past.iter().sum::<f64>() / past.len() as f64;
            let p0 = px(tau);
            let kst = (tau.rem_euclid(86_400_000) / HOUR + 9) % 24;
            o.push((tau, tau.div_euclid(86_400_000), x, p0 - px(tau - 4 * HOUR), px(tau + 4 * HOUR) - p0, px(tau + 24 * HOUR) - p0, (9..18).contains(&kst)));
        }
        o.retain(|r| r.3.is_finite() && r.4.is_finite());
        eprintln!("{sy}: 업비트 시 {} · 행 {}", kc.len(), o.len());
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64, bool);
    let part = |k: usize, lo: i64, hi: i64, xf: &dyn Fn(&R) -> Option<f64>, yf: &dyn Fn(&R) -> f64| partial_ser(&rows[k].iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).filter_map(|r| xf(r).map(|x| (r.1, x, r.3, yf(r)))).collect::<Vec<_>>());
    let ic3 = |v: &[(i64, f64, f64)]| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let both = |lo: i64, hi: i64, xf: &dyn Fn(&R) -> Option<f64>, yf: &dyn Fn(&R) -> f64| (ic3(&part(0, lo, hi, xf, yf)) + ic3(&part(1, lo, hi, xf, yf))) / 2.0;
    let xg = |r: &R| Some(r.2); let day = |r: &R| r.6.then_some(r.2); let night = |r: &R| (!r.6).then_some(r.2);
    let y4 = |r: &R| r.4; let y24 = |r: &R| r.5;
    let des = -both(0, d1, &xg, &y4);
    let mut md = format!("# 한국 거래 비중 → 4h 결과 원표 (사전등록 docs/prereg/korean_volume_share_20261213.md)\n\n## 설계 (2024-07-23 ~ 2026-08-22) · 주장 방향(−편 IC)\n\n묶음 {des:+.4} · ETH {:+.4} · BTC {:+.4}\n\n", -ic3(&part(0, 0, d1, &xg, &y4)), -ic3(&part(1, 0, d1, &xg, &y4)));
    if des <= 0.0 { md += "설계 주장 방향 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x4b_7_2026_1213);
        let (pe, pb) = (part(0, d1, END, &xg, &y4), part(1, d1, END, &xg, &y4));
        let (ie, ib) = (-ic3(&pe), -ic3(&pb));
        let (e, p, se, _, _, h1, h2) = pool_ic(&[pe, pb], &[0, 1], -1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06) · 주장 방향\n\n| −편 IC | 단측 p | se | 검정력 설계 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {ie:+.4} · {ib:+.4} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · ETH·BTC 평균 · 주장 방향 −부호)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    for (nm, xf, yf) in [("→ 24h", &xg as &dyn Fn(&R) -> Option<f64>, &y24 as &dyn Fn(&R) -> f64), ("한국 낮 → 4h", &day, &y4), ("한국 밤 → 4h", &night, &y4)] {
        writeln!(md, "| {nm} | {:+.4} | {:+.4} |", -both(0, d1, xf, yf), -both(d1, END, xf, yf)).unwrap();
    }
    let sol = |lo: i64, hi: i64| -(0..2).map(|k| spear(&rows[k].iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect::<Vec<_>>())).sum::<f64>() / 2.0;
    writeln!(md, "| x 단독 → 4h | {:+.4} | {:+.4} |", sol(0, d1), sol(d1, END)).unwrap();
    std::fs::write(format!("{}/krvol.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 호가 ±5% 극단 10% → 4h 보유 매매 (docs/prereg/bookdepth_trade_4h_20261213.md)
///   rtresearch bdtrade <m1t> <옛 parquet> <새 zip>
pub fn run_bdtrade(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 거래 = (진입 τ, 날, 종목, 방향, 총 bp)
    let mut tr: Vec<(i64, i64, usize, f64, f64)> = vec![];
    for (si, sy) in ["ETHUSDT", "BTCUSDT"].iter().enumerate() {
        let bk = bd_snaps(&a[1], &a[2], sy).0;
        let m = M::load(&format!("{}/m1t_{sy}.txt", a[0]));
        let px = |t: i64| m.at(t).filter(|&i| m.real[i]).map_or(f64::NAN, |i| m.c[i]);
        let t0 = d0 - 31 * 86_400_000;
        let nh = ((END - t0) / HOUR) as usize;
        let im: Vec<f64> = (0..nh).map(|k| { let tau = t0 + k as i64 * HOUR; let j = bk.partition_point(|x| x.0 <= tau - MINUTE); if j > 0 && bk[j - 1].0 >= tau - 10 * MINUTE { bk[j - 1].1 } else { f64::NAN } }).collect();
        let mut busy_until = i64::MIN;
        for k in 720..nh {
            let tau = t0 + k as i64 * HOUR;
            if tau < d0 || tau + 4 * HOUR > END || tau < busy_until || !im[k].is_finite() { continue }
            let past: Vec<f64> = im[k - 720..k].iter().copied().filter(|v| v.is_finite()).collect();
            if past.len() < 576 { continue }
            let q = past.iter().filter(|&&v| v < im[k]).count() as f64 / past.len() as f64;
            let dir = if q >= 0.9 { 1.0 } else if q <= 0.1 { -1.0 } else { continue };
            let (p0, p1) = (px(tau), px(tau + 4 * HOUR));
            if !(p0.is_finite() && p1.is_finite()) { continue }
            tr.push((tau, tau.div_euclid(86_400_000), si, dir, dir * (p1 / p0 - 1.0) * 1e4));
            busy_until = tau + 4 * HOUR;
        }
    }
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let mut rng = Rng(0xbd7_2026_1213);
    let boot = |sel: &[&(i64, i64, usize, f64, f64)], cost: f64, rng: &mut Rng| -> (f64, f64, f64, f64) { // (평균, 하한, 상한, se)
        let mut by: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
        for t in sel { by.entry(t.1).or_default().push(t.4 - cost); }
        let days: Vec<&Vec<f64>> = by.values().collect();
        let all: Vec<f64> = days.iter().flat_map(|v| v.iter().copied()).collect();
        let mut bs: Vec<f64> = (0..2000).map(|_| { let (mut s, mut n) = (0.0, 0usize); for _ in 0..days.len() { let v = days[rng.next(days.len())]; s += v.iter().sum::<f64>(); n += v.len(); } s / n as f64 }).collect();
        bs.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let mu = mean(&bs); let se = (bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 1999.0).sqrt();
        (mean(&all), bs[50], bs[1949], se)
    };
    let mut md = String::from("# 호가 ±5% 극단 10% → 4h 매매 결과 원표 (사전등록 docs/prereg/bookdepth_trade_4h_20261213.md)\n\n| 묶음 | 거래 | 총 bp/거래 | 순 bp (10bp) | 95% 구간 | 승률(순) |\n|---|---|---|---|---|---|\n");
    let groups: Vec<(String, Box<dyn Fn(&(i64, i64, usize, f64, f64)) -> bool>)> = vec![
        ("전체".into(), Box::new(|_| true)), ("ETH".into(), Box::new(|t| t.2 == 0)), ("BTC".into(), Box::new(|t| t.2 == 1)),
        ("설계 ~08-22".into(), Box::new(move |t| t.0 < d1)), ("확인 08-23~".into(), Box::new(move |t| t.0 >= d1)),
        ("2024H2".into(), Box::new(move |t| t.0 < d(2025, 1, 1))), ("2025".into(), Box::new(move |t| t.0 >= d(2025, 1, 1) && t.0 < d(2026, 1, 1))), ("2026".into(), Box::new(move |t| t.0 >= d(2026, 1, 1))),
        ("롱만".into(), Box::new(|t| t.3 > 0.0)), ("숏만".into(), Box::new(|t| t.3 < 0.0))];
    let mut se_all = f64::NAN;
    for (nm, f) in &groups {
        let sel: Vec<&(i64, i64, usize, f64, f64)> = tr.iter().filter(|t| f(t)).collect();
        if sel.is_empty() { continue }
        let (mu, lo, hi, se) = boot(&sel, 10.0, &mut rng);
        if nm == "전체" { se_all = se }
        let w = sel.iter().filter(|t| t.4 > 10.0).count();
        writeln!(md, "| {nm} | {} | {:+.1} | {mu:+.1} | [{lo:+.1}, {hi:+.1}] | {w}/{} = {:.1}% |", sel.len(), mu + 10.0, sel.len(), 100.0 * w as f64 / sel.len() as f64).unwrap();
    }
    let g: Vec<f64> = tr.iter().map(|t| t.4).collect();
    let actual = mean(&g);
    let mut cnt = 0; for _ in 0..1000 { let r: Vec<f64> = tr.iter().map(|t| if rng.next(2) == 0 { t.4 } else { -t.4 }).collect(); if mean(&r) < actual { cnt += 1 } }
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    writeln!(md, "\n- 무작위 방향 대조(같은 시각 · 1000번): 실제 총손익이 {:.1}% 분위\n- 검정력(참 순 +5bp/거래 · 양측 95%): {:.0}% (se {se_all:.2}bp)", cnt as f64 / 10.0, phi(5.0 / se_all - 1.96) * 100.0).unwrap();
    std::fs::write(format!("{}/bdtrade.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 호가 ±5% 부호대로 늘 보유 · 4h·12h 재조정 (docs/prereg/bookdepth_sign_position_20261213.md)
///   rtresearch bdsign <m1t> <옛 parquet> <새 zip>
pub fn run_bdsign(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let d0 = d(2024, 7, 23);
    let syms = ["ETHUSDT", "BTCUSDT"];
    let bks: Vec<Vec<(i64, f64)>> = syms.iter().map(|s| bd_snaps(&a[1], &a[2], s).0).collect();
    let ms: Vec<M> = syms.iter().map(|s| M::load(&format!("{}/m1t_{s}.txt", a[0]))).collect();
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let mut rng = Rng(0xb5_2026_1213);
    let mut md = String::from("# 호가 부호 보유 매매 결과 원표 (사전등록 docs/prereg/bookdepth_sign_position_20261213.md)\n");
    let mut ps = vec![];
    for hh in [4i64, 12] {
        // 구간 = (시작 τ, 날, 종목, 방향, 총 bp, 비용 bp, 늘 롱 bp)
        let mut pr: Vec<(i64, i64, usize, f64, f64, f64, f64)> = vec![];
        for k in 0..2 {
            let (bk, m) = (&bks[k], &ms[k]);
            let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
            let mut pos = 0.0;
            let mut tau = d0;
            while tau + hh * HOUR <= END {
                let j = bk.partition_point(|x| x.0 <= tau - MINUTE);
                let np = if j > 0 && bk[j - 1].0 >= tau - 10 * MINUTE && bk[j - 1].1 != 0.0 { bk[j - 1].1.signum() } else { pos };
                let (p0, p1) = (px(tau), px(tau + hh * HOUR));
                if np != 0.0 && p0.is_finite() && p1.is_finite() {
                    let cost = if pos == 0.0 { 5.0 } else if np != pos { 10.0 } else { 0.0 };
                    let r = (p1 / p0 - 1.0) * 1e4;
                    pr.push((tau, tau.div_euclid(86_400_000), k, np, np * r, cost, r));
                    pos = np;
                }
                tau += hh * HOUR;
            }
        }
        type P = (i64, i64, usize, f64, f64, f64, f64);
        let boot = |sel: &[&P], cost_on: bool, rng: &mut Rng| -> (f64, f64, f64, f64, f64) {
            let mut by: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
            for t in sel { by.entry(t.1).or_default().push(t.4 - if cost_on { t.5 } else { 0.0 }); }
            let days: Vec<&Vec<f64>> = by.values().collect();
            let all: Vec<f64> = days.iter().flat_map(|v| v.iter().copied()).collect();
            let mut bs: Vec<f64> = (0..2000).map(|_| { let (mut s, mut n) = (0.0, 0usize); for _ in 0..days.len() { let v = days[rng.next(days.len())]; s += v.iter().sum::<f64>(); n += v.len(); } s / n as f64 }).collect();
            bs.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let mu = mean(&bs); let se = (bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 1999.0).sqrt();
            let p = 2.0 * bs.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
            (mean(&all), bs[50], bs[1949], se, p.min(1.0))
        };
        let flips = pr.iter().filter(|t| t.5 == 10.0).count();
        writeln!(md, "\n## {hh}h 판 · 구간 {} · 뒤집기 {} ({:.0}%)\n\n| 묶음 | 구간 | 총 bp | 순 bp | 95% 구간 | 늘 롱 bp | 모델−롱 · 모델−숏 |\n|---|---|---|---|---|---|---|", pr.len(), flips, 100.0 * flips as f64 / pr.len() as f64).unwrap();
        let groups: Vec<(&str, Box<dyn Fn(&P) -> bool>)> = vec![("전체", Box::new(|_| true)), ("ETH", Box::new(|t| t.2 == 0)), ("BTC", Box::new(|t| t.2 == 1)),
            ("2024H2", Box::new(move |t| t.0 < d(2025, 1, 1))), ("2025", Box::new(move |t| t.0 >= d(2025, 1, 1) && t.0 < d(2026, 1, 1))), ("2026", Box::new(move |t| t.0 >= d(2026, 1, 1)))];
        for (nm, f) in &groups {
            let sel: Vec<&P> = pr.iter().filter(|t| f(t)).collect();
            let (mu, lo, hi, se, p) = boot(&sel, true, &mut rng);
            let g = mean(&sel.iter().map(|t| t.4).collect::<Vec<_>>());
            let bh = mean(&sel.iter().map(|t| t.6).collect::<Vec<_>>());
            writeln!(md, "| {nm} | {} | {g:+.2} | {mu:+.2} | [{lo:+.2}, {hi:+.2}] | {bh:+.2} | {:+.2} · {:+.2} |", sel.len(), mu - bh, mu + bh).unwrap();
            if *nm == "전체" {
                ps.push(p);
                let (gm, glo, ghi, _, _) = boot(&sel, false, &mut rng);
                let mut cnt = 0; for _ in 0..1000 { let r: Vec<f64> = sel.iter().map(|t| if rng.next(2) == 0 { t.6 } else { -t.6 }).collect(); if mean(&r) < g { cnt += 1 } }
                writeln!(md, "|  ↳ 전체 판정 | 양측 p {p:.4} · 검정력(+5bp) {:.0}% · 비용 0 통과 후보 {gm:+.2} [{glo:+.2}, {ghi:+.2}] · 무작위 방향 {:.1}% 분위 | | | | | |", phi(5.0 / se - 1.96) * 100.0, cnt as f64 / 10.0).unwrap();
            }
        }
    }
    let (lo, hi) = if ps[0] <= ps[1] { (0, 1) } else { (1, 0) };
    let mut sv = [false; 2]; sv[lo] = ps[lo] < 0.025; sv[hi] = sv[lo] && ps[hi] < 0.05;
    writeln!(md, "\nHolm 2(양측 α .05): 4h {} · 12h {}", if sv[0] { "생존" } else { "—" }, if sv[1] { "생존" } else { "—" }).unwrap();
    std::fs::write(format!("{}/bdsign.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 호가 ±5% → 4h 안 ±1% 먼저 닿기 (docs/prereg/bookdepth_first_touch_20261213.md)
///   rtresearch bdtouch <m1t> <옛 parquet> <새 zip>
pub fn run_bdtouch(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let bars = [0.01, 0.005, 0.02];
    // 행 = (τ, 날, imb, [라벨 ±1 · 0 = 안 닿음 · NaN = 같은 분])
    let mut rows: Vec<Vec<(i64, i64, f64, [f64; 3])>> = vec![];
    for sy in ["ETHUSDT", "BTCUSDT"] {
        let bk = bd_snaps(&a[1], &a[2], sy).0;
        let m = M::load(&format!("{}/m1t_{sy}.txt", a[0]));
        let mut o = vec![];
        let mut tau = d0;
        while tau + 4 * HOUR <= END {
            let j = bk.partition_point(|x| x.0 <= tau - MINUTE);
            if let (true, Some(i0)) = (j > 0 && bk[j - 1].0 >= tau - 10 * MINUTE, m.at(tau)) {
                let p0 = m.c[i0];
                let lab = bars.map(|b| {
                    for i in i0 + 1..=(i0 + 240).min(m.c.len() - 1) {
                        if !m.real[i] { continue }
                        let (u, dn) = (m.h[i] >= p0 * (1.0 + b), m.l[i] <= p0 * (1.0 - b));
                        if u && dn { return f64::NAN } if u { return 1.0 } if dn { return -1.0 }
                    }
                    0.0
                });
                o.push((tau, tau.div_euclid(86_400_000), bk[j - 1].1, lab));
            }
            tau += HOUR;
        }
        eprintln!("{sy}: 행 {}", o.len());
        rows.push(o);
    }
    let ser = |lo: i64, hi: i64, q: usize| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().filter(|r| r.0 >= lo && r.0 < hi && r.3[q].is_finite() && r.3[q] != 0.0).map(|r| (r.1, r.2, r.3[q])).collect()).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let (des, dper) = pt(&ser(0, d1, 0));
    let mut md = format!("# 호가 → 4h 안 ±1% 먼저 닿기 결과 원표 (사전등록 docs/prereg/bookdepth_first_touch_20261213.md)\n\n## 설계 (2024-07-23 ~ 2026-08-22)\n\nSpearman 묶음 {des:+.4} · ETH {:+.4} · BTC {:+.4}\n\n", dper[0], dper[1]);
    for (nm, lo, hi) in [("설계", 0, d1), ("확인", d1, END)] {
        let all: Vec<&(i64, i64, f64, [f64; 3])> = rows.iter().flatten().filter(|r| r.0 >= lo && r.0 < hi).collect();
        writeln!(md, "{nm} ±1%: 전체 {} · 안 닿음 {} · 같은 분 {}", all.len(), all.iter().filter(|r| r.3[0] == 0.0).count(), all.iter().filter(|r| r.3[0].is_nan()).count()).unwrap();
    }
    if des <= 0.0 { md += "\n설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x70_c4_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&ser(d1, END, 0), &[0, 1], 1.0, &mut rng);
        writeln!(md, "\n## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| Spearman | 단측 p | se | 검정력 설계 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {:+.4} · {:+.4} | {h1:+.4} · {h2:+.4} |", phi(des / se - 1.2816) * 100.0, per.first().copied().unwrap_or(f64::NAN), per.get(1).copied().unwrap_or(f64::NAN)).unwrap();
    }
    md += "\n## 5분위별 «위 1% 먼저» 비율 (두 종목 합침 · 분위는 종목별 설계 구간 경계)\n\n| 분위 | 설계 | 확인 |\n|---|---|---|\n";
    let cuts: Vec<Vec<f64>> = rows.iter().map(|u| { let mut v: Vec<f64> = u.iter().filter(|r| r.0 < d1).map(|r| r.2).collect(); v.sort_by(|x, y| x.partial_cmp(y).unwrap()); (1..5).map(|q| v[v.len() * q / 5]).collect() }).collect();
    let qof = |k: usize, x: f64| cuts[k].iter().filter(|&&c| x >= c).count();
    for qq in 0..5 {
        let cell = |lo: i64, hi: i64| { let (mut up, mut n) = (0, 0); for (k, u) in rows.iter().enumerate() { for r in u { if r.0 >= lo && r.0 < hi && r.3[0].is_finite() && r.3[0] != 0.0 && qof(k, r.2) == qq { n += 1; if r.3[0] > 0.0 { up += 1 } } } } format!("{:.1}% ({up}/{n})", 100.0 * up as f64 / n.max(1) as f64) };
        writeln!(md, "| Q{} | {} | {} |", qq + 1, cell(0, d1), cell(d1, END)).unwrap();
    }
    md += "\n## 보조 문턱 (Spearman 묶음)\n\n| 문턱 | 설계 | 확인 |\n|---|---|---|\n";
    for (q, nm) in [(1usize, "±0.5%"), (2, "±2%")] { writeln!(md, "| {nm} | {:+.4} | {:+.4} |", pt(&ser(0, d1, q)).0, pt(&ser(d1, END, q)).0).unwrap(); }
    std::fs::write(format!("{}/bdtouch.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 호가 불균형 차이(ETH − BTC) → ETH/BTC 상대 수익 (docs/prereg/bookdepth_relative_eth_btc_20261213.md)
///   rtresearch bdrel <m1t> <옛 parquet> <새 zip>
pub fn run_bdrel(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let syms = ["ETHUSDT", "BTCUSDT"];
    let ms: Vec<M> = syms.iter().map(|s| M::load(&format!("{}/m1t_{s}.txt", a[0]))).collect();
    let ts: Vec<Vec<(i64, f64)>> = syms.iter().map(|s| bd_snaps(&a[1], &a[2], s).0).collect();
    let at = |k: usize, tau: i64| { let v = &ts[k]; let j = v.partition_point(|x| x.0 <= tau - MINUTE); (j > 0 && v[j - 1].0 >= tau - 10 * MINUTE).then(|| v[j - 1].1) };
    // 행 = (τ, 날, imbE, imbB, [rE60, rB60, rE240, rB240])
    let mut rows = vec![];
    let mut tau = d0;
    while tau + 240 * MINUTE <= END {
        if let (Some(e), Some(b)) = (at(0, tau), at(1, tau)) {
            let y = |k: usize, h: i64| { let px = |t: i64| ms[k].at(t).map_or(f64::NAN, |i| ms[k].c[i]); (px(tau + h * MINUTE) / px(tau)).ln() };
            let r = [y(0, 60), y(1, 60), y(0, 240), y(1, 240)];
            if r.iter().all(|v| v.is_finite()) { rows.push((tau, tau.div_euclid(86_400_000), e, b, r)) }
        }
        tau += 15 * MINUTE;
    }
    eprintln!("행 {}", rows.len());
    type Row = (i64, i64, f64, f64, [f64; 4]);
    let ser = |lo: i64, hi: i64, f: &dyn Fn(&Row) -> (f64, f64)| -> Vec<(i64, f64, f64)> { rows.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| { let (x, y) = f(r); (r.1, x, y) }).collect() };
    let ic = |v: &[(i64, f64, f64)]| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let main = |r: &Row| (r.2 - r.3, r.4[2] - r.4[3]);
    let des = ic(&ser(d0, d1, &main));
    let mut md = format!("# 호가 차이 → ETH/BTC 상대 수익 결과 원표 (사전등록 docs/prereg/bookdepth_relative_eth_btc_20261213.md)\n\n## 설계 (2024-07-23 ~ 2026-08-22) · Spearman(imbE − imbB, rE − rB 4h) · 행 {}\n\n{des:+.4}\n\n", ser(d0, d1, &main).len());
    if des <= 0.0 { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let mut rng = Rng(0xbd2e_2026_1213);
        let (e, p, se, _, _, h1, h2) = pool_ic(&[ser(d1, END, &main)], &[0], 1.0, &mut rng);
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| IC | 단측 p | se | 검정력 설계 | 앞 반 · 뒤 반 | 행 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {h1:+.4} · {h2:+.4} | {} |\n", phi(des / se - 1.2816) * 100.0, ser(d1, END, &main).len()).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    let aux: [(&str, &dyn Fn(&Row) -> (f64, f64)); 4] = [
        ("60분 차이 → 상대", &|r: &Row| (r.2 - r.3, r.4[0] - r.4[1])),
        ("차이 → ETH 4h", &|r: &Row| (r.2 - r.3, r.4[2])),
        ("차이 → −BTC 4h", &|r: &Row| (r.2 - r.3, -r.4[3])),
        ("공통 평균 → 평균 4h", &|r: &Row| ((r.2 + r.3) / 2.0, (r.4[2] + r.4[3]) / 2.0)),
    ];
    for (nm, f) in aux { writeln!(md, "| {nm} | {:+.4} | {:+.4} |", ic(&ser(d0, d1, f)), ic(&ser(d1, END, f))).unwrap() }
    std::fs::write(format!("{}/bdrel.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 아미후드 비유동성 충격 → 다음 24h (docs/prereg/amihud_illiquidity_20261213.md)
///   rtresearch illiq <출력 폴더> <kl 폴더> [전진 끝 YYYY-MM-DD(배타) -- 결정 ≥ 2026-12-07 · 주 판정만]
pub fn run_illiq(a: &[String]) {
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let fwd: Option<i64> = a.get(2).map(|e| { let w: Vec<i64> = e.split('-').map(|x| x.parse().unwrap()).collect(); d(w[0], w[1], w[2]) });
    let end = fwd.unwrap_or(END);
    // 행 = (τ, 날, x, z=r24 과거, y24, y4)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64)>> = vec![];
    for sy in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let mut mins: BTreeMap<i64, (f64, f64)> = BTreeMap::new(); // 분 시작 → (종가, 대금)
        for f in crate::mfex::files(&format!("{}/{sy}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| {
                let v: Vec<&str> = l.split(',').collect();
                if v.len() < 9 { return }
                if let (Ok(t), Ok(c), Ok(q)) = (v[0].parse::<i64>(), v[4].parse::<f64>(), v[7].parse::<f64>()) { mins.insert(t, (c, q)); }
            });
        }
        let (h0, h1) = (*mins.keys().next().unwrap() / HOUR + 1, *mins.keys().next_back().unwrap() / HOUR);
        let nh = (h1 - h0) as usize;
        let mut c = vec![f64::NAN; nh]; let mut q = vec![0.0; nh];
        for (&t, &(cc, qq)) in &mins { let k = t / HOUR - h0; if k >= 0 && (k as usize) < nh { let k = k as usize; c[k] = cc; q[k] += qq; } }
        // 칸 k = [h0+k, h0+k+1) · τ = 칸 k 끝 · 창 [k-23, k]
        let li: Vec<f64> = (0..nh).map(|k| {
            if k < 24 { return f64::NAN }
            let (mut sr, mut sq) = (0.0, 0.0);
            for j in k - 23..=k { sr += (c[j] / c[j - 1]).ln().abs(); sq += q[j] }
            if sq > 0.0 && sr.is_finite() && sr > 0.0 { (sr / sq).ln() } else { f64::NAN }
        }).collect();
        let mut o = vec![];
        for k in 744..nh.saturating_sub(24) {
            let tau = (h0 + k as i64 + 1) * HOUR;
            if tau < d0 || tau + 24 * HOUR > end { continue }
            let past: Vec<f64> = (k - 720..k).map(|j| li[j]).filter(|v| v.is_finite()).collect();
            if past.len() < 576 || !li[k].is_finite() { continue }
            let x = li[k] - past.iter().sum::<f64>() / past.len() as f64;
            let (z, y24, y4) = ((c[k] / c[k - 24]).ln(), (c[k + 24] / c[k]).ln(), (c[k + 4] / c[k]).ln());
            if z.is_finite() && y24.is_finite() { o.push((tau, tau.div_euclid(86_400_000), x, z, y24, y4)) }
        }
        eprintln!("{sy}: 분 {} · 행 {}", mins.len(), o.len());
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.1, r.2, r.3, yf(r))).collect::<Vec<_>>())).collect() };
    let raw = |lo: i64, hi: i64, f: &dyn Fn(&R) -> (f64, f64)| -> f64 { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(f).filter(|p| p.1.is_finite()).collect::<Vec<_>>())).sum::<f64>() / rows.len() as f64 };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let y24 = |r: &R| r.4; let y4 = |r: &R| r.5;
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    if let Some(e) = fwd {
        let f0 = d(2026, 12, 7);
        let mut rng = Rng(0xf111_9_2026_1213);
        let (est, p, se, per, el, h1, h2) = pool_ic(&part(f0, e, &y24), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        println!("# 아미후드 비유동성 전진 (결정 2026-12-07 ~ {})\n\n묶음 편 IC {est:+.4} · 단측 p {p:.4} · se {se:.4} · 종목(행 ≥ 500 인 것만 {el:?}) {} · 앞/뒤 반 {h1:+.4} · {h2:+.4}", a[2], fm(&per));
        return;
    }
    let (des, dper) = pt(&part(0, d1, &y24));
    let mut md = format!("# 아미후드 비유동성 → 다음 24h 결과 원표 (사전등록 docs/prereg/amihud_illiquidity_20261213.md)\n\n## 설계 (ETF 이후·상장 ~ 2026-08-22) · 편 IC(x, y24 | r24 과거)\n\n묶음 {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dper));
    if des <= 0.0 { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x111_9_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(d1, END, &y24), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH·BTC·SOXL·QQQ·SPY | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 5종목 평균)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 4h 편 IC | {:+.4} | {:+.4} |", pt(&part(0, d1, &y4)).0, pt(&part(d1, END, &y4)).0).unwrap();
    writeln!(md, "| 24h 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1, &|r| (r.2, r.4)), raw(d1, END, &|r| (r.2, r.4))).unwrap();
    writeln!(md, "| 동시 corr(x, 지난 24h 수익) | {:+.4} | {:+.4} |", raw(0, d1, &|r| (r.2, r.3)), raw(d1, END, &|r| (r.2, r.3))).unwrap();
    std::fs::write(format!("{}/illiq.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 호가 총 깊이 얇아짐 → 다음 24h (docs/prereg/book_depth_thinness_20261213.md)
///   rtresearch bddepth <m1t> <옛 parquet> <새 zip>
pub fn run_bddepth(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let h0 = d(2023, 12, 1) / HOUR;
    let nh = ((END - d(2023, 12, 1)) / HOUR) as usize;
    // 행 = (τ, 날, x, z, y24, y4)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64)>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lv: Vec<(i64, f64)> = bd_levels(&a[1], &a[2], s).0.into_iter().filter_map(|(t, q)| { let v = q[4] + q[9]; (v.is_finite() && v > 0.0).then(|| (t, v.ln())) }).collect();
        let at = |tau: i64| { let j = lv.partition_point(|x| x.0 <= tau - MINUTE); (j > 0 && lv[j - 1].0 >= tau - 10 * MINUTE).then(|| lv[j - 1].1).unwrap_or(f64::NAN) };
        let dh: Vec<f64> = (0..nh).map(|k| at((h0 + k as i64) * HOUR)).collect();
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        for k in 720..nh {
            let tau = (h0 + k as i64) * HOUR;
            if tau < d0 || tau + 24 * HOUR > END || !dh[k].is_finite() { continue }
            let past: Vec<f64> = dh[k - 720..k].iter().copied().filter(|v| v.is_finite()).collect();
            if past.len() < 400 { continue }
            let x = -(dh[k] - past.iter().sum::<f64>() / past.len() as f64);
            let (z, y24, y4) = (lp(tau) - lp(tau - 24 * HOUR), lp(tau + 24 * HOUR) - lp(tau), lp(tau + 4 * HOUR) - lp(tau));
            if z.is_finite() && y24.is_finite() { o.push((tau, tau.div_euclid(86_400_000), x, z, y24, y4)) }
        }
        eprintln!("{s}: 스냅샷 {} · 행 {}", lv.len(), o.len());
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.1, r.2, r.3, yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { v.iter().map(|u| if u.len() >= 500 { spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>()) } else { f64::NAN }).collect() };
    let mean = |v: &[f64]| { let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect(); f.iter().sum::<f64>() / f.len() as f64 };
    let raw = |lo: i64, hi: i64| -> f64 { mean(&rows.iter().map(|u| { let p: Vec<(f64, f64)> = u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect(); if p.len() >= 500 { spear(&p) } else { f64::NAN } }).collect::<Vec<_>>()) };
    let y24 = |r: &R| r.4; let y4 = |r: &R| r.5;
    let fm = |v: &[f64]| v.iter().map(|x| if x.is_finite() { format!("{x:+.4}") } else { "—".into() }).collect::<Vec<_>>().join(" · ");
    let dz = part(0, d1, &y24);
    let dper = el(&dz);
    let des = mean(&dper);
    let mut md = format!("# 호가 총 깊이 얇아짐 → 다음 24h 결과 원표 (사전등록 docs/prereg/book_depth_thinness_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(−깊이 편차, y24 | r24 과거) · 행 {}\n\n묶음(행 ≥ 500) {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dz.iter().map(|u| u.len() as f64).collect::<Vec<_>>()), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0xde9_2026_1213);
        let (e, p, se, per, u, h1, h2) = pool_ic(&part(d1, END, &y24), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | 종목 {u:?} | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 행 ≥ 500 종목 평균)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 4h 편 IC | {:+.4} | {:+.4} |", mean(&el(&part(0, d1, &y4))), mean(&el(&part(d1, END, &y4)))).unwrap();
    writeln!(md, "| 24h 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, END)).unwrap();
    std::fs::write(format!("{}/bddepth.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// FOMC 발표 전 24h 흐름 (docs/prereg/pre_fomc_drift_20261213.md)
///   rtresearch prefomc <m1t>
pub fn run_prefomc(a: &[String]) {
    const DAYMS: i64 = 86_400_000;
    let dd = |y, m, d| rtbase::days_from_civil(y, m, d);
    let ev: Vec<i64> = [(2024, 7, 31), (2024, 9, 18), (2024, 11, 7), (2024, 12, 18), (2025, 1, 29), (2025, 3, 19), (2025, 5, 7), (2025, 6, 18), (2025, 7, 30), (2025, 9, 17), (2025, 10, 29), (2025, 12, 10), (2026, 1, 28), (2026, 3, 18), (2026, 4, 29), (2026, 6, 17), (2026, 7, 29), (2026, 9, 16), (2026, 10, 28)].iter().map(|&(y, m, d)| dd(y, m, d)).collect();
    let (d0, d1) = (dd(2024, 7, 23), dd(2026, 12, 7));
    let wk = |d: i64| (1..=5).contains(&(d + 4).rem_euclid(7));
    let syms = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    let wins: [(i64, i64, &str); 3] = [(-24, 0, "발표 전 24h(주)"), (0, 24, "발표 뒤 24h"), (-2, 0, "발표 직전 2h")];
    // z[창][종목][날 − d0]
    let nd = (d1 - d0) as usize;
    let mut z = vec![vec![vec![f64::NAN; nd]; syms.len()]; wins.len()];
    for (k, s) in syms.iter().enumerate() {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        for (w, &(h0, h1, _)) in wins.iter().enumerate() {
            let r = |d: i64| { let t = crate::optfree::et_ms(d, 14, 0); if t + h1 * HOUR > d1 * DAYMS { return f64::NAN } lp(t + h1 * HOUR) - lp(t + h0 * HOUR) };
            for d in d0..d1 {
                if !wk(d) { continue }
                let past: Vec<f64> = (d - 60..d).filter(|&e| wk(e) && !ev.contains(&e)).map(r).filter(|v| v.is_finite()).collect();
                if past.len() < 30 { continue }
                let mu = past.iter().sum::<f64>() / past.len() as f64;
                let sd = (past.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / (past.len() - 1) as f64).sqrt();
                z[w][k][(d - d0) as usize] = r(d) / sd;
            }
        }
    }
    let score = |w: usize, d: i64, ks: &[usize]| { let v: Vec<f64> = ks.iter().map(|&k| z[w][k][(d - d0) as usize]).filter(|x| x.is_finite()).collect(); if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 } };
    let mean = |v: &[f64]| { let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect(); (f.iter().sum::<f64>() / f.len() as f64, f.len()) };
    let stat = |w: usize, ks: &[usize]| -> (f64, f64, f64, Vec<f64>, usize) {
        let e: Vec<f64> = ev.iter().map(|&d| score(w, d, ks)).collect();
        let (m0, n0) = mean(&(d0..d1).filter(|&d| wk(d) && !ev.contains(&d)).map(|d| score(w, d, ks)).collect::<Vec<_>>());
        let x: Vec<f64> = e.iter().copied().filter(|v| v.is_finite()).map(|v| v - m0).collect();
        let obs: f64 = x.iter().sum();
        let n = x.len();
        let ge = (0u32..1 << n).filter(|&mask| (0..n).map(|i| if mask >> i & 1 == 1 { -x[i] } else { x[i] }).sum::<f64>() >= obs - 1e-12).count();
        (obs / n as f64, ge as f64 / (1u64 << n) as f64, m0, e, n0)
    };
    let fm = |v: &[f64]| v.iter().map(|x| if x.is_finite() { format!("{x:+.2}") } else { "—".into() }).collect::<Vec<_>>().join(" ");
    let all = [0, 1, 2, 3, 4];
    let (est, p, m0, e, n0) = stat(0, &all);
    let sd = { let x: Vec<f64> = e.iter().copied().filter(|v| v.is_finite()).collect(); let mu = x.iter().sum::<f64>() / x.len() as f64; (x.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / (x.len() - 1) as f64).sqrt() };
    let se = sd / (e.iter().filter(|v| v.is_finite()).count() as f64).sqrt();
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let (ec, pc, _, _, _) = stat(0, &[0, 1]);
    let (es, ps, _, es_v, _) = stat(0, &[2, 3, 4]);
    let mut md = format!("# FOMC 발표 전 24h 결과 원표 (사전등록 docs/prereg/pre_fomc_drift_20261213.md)\n\n## 주 판정 — ETF 이후 19사건 · 발표 전 24h(전날 14:00 → 당일 14:00 ET)\n\n| 사건 평균 − 위약 (sd) | 단측 p(부호 뒤집기 전수) | 위약 m₀(비사건 평일 {n0}) | se | 검정력 +0.5sd · +0.25sd | 코인 평균(p) | 주식 선물 평균(p · 사건 {}) |\n|---|---|---|---|---|---|---|\n| {est:+.3} | {p:.4} | {m0:+.3} | {se:.3} | {:.0}% · {:.0}% | {ec:+.3} ({pc:.3}) | {es:+.3} ({ps:.3}) |\n\n사건 점수(5종목 평균 z, 시간순): {}\n\n", es_v.iter().filter(|v| v.is_finite()).count(), phi(0.5 / se - 1.2816) * 100.0, phi(0.25 / se - 1.2816) * 100.0, fm(&e));
    md += "## 보조 (판정에 안 씀)\n\n| 창 | 사건 − 위약 | 단측 p |\n|---|---|---|\n";
    for w in 1..wins.len() { let (x, pp, _, _, _) = stat(w, &all); writeln!(md, "| {} | {x:+.3} | {pp:.4} |", wins[w].2).unwrap() }
    md += "\n| 종목(발표 전 24h) | 사건 − 위약 | 단측 p |\n|---|---|---|\n";
    for (k, s) in syms.iter().enumerate() { let (x, pp, _, _, _) = stat(0, &[k]); writeln!(md, "| {s} | {x:+.3} | {pp:.4} |").unwrap() }
    std::fs::write(format!("{}/prefomc.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 레버리지 쏠림(OI ÷ 24h 대금) → 다음 24h (docs/prereg/leverage_ratio_oi_volume_20261213.md)
///   rtresearch oivol <출력 폴더> <kl 폴더> <metrics 폴더>
pub fn run_oivol(a: &[String]) {
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 행 = (τ, 날, x, z, y24, y4, x_oi만)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64, f64)>> = vec![];
    for sy in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let oi = crate::mfex::metrics(&a[2], sy)[0].clone();
        let mut mins: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
        for f in crate::mfex::files(&format!("{}/{sy}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| {
                let v: Vec<&str> = l.split(',').collect();
                if v.len() < 9 { return }
                if let (Ok(t), Ok(c), Ok(q)) = (v[0].parse::<i64>(), v[4].parse::<f64>(), v[7].parse::<f64>()) { mins.insert(t, (c, q)); }
            });
        }
        let (h0, h1) = (*mins.keys().next().unwrap() / HOUR + 1, *mins.keys().next_back().unwrap() / HOUR);
        let nh = (h1 - h0) as usize;
        let mut c = vec![f64::NAN; nh]; let mut q = vec![0.0; nh];
        for (&t, &(cc, qq)) in &mins { let k = t / HOUR - h0; if k >= 0 && (k as usize) < nh { let k = k as usize; c[k] = cc; q[k] += qq; } }
        // 칸 k = [h0+k, h0+k+1) · τ = 칸 k 끝
        let tau_of = |k: usize| (h0 + k as i64 + 1) * HOUR;
        let lo: Vec<f64> = (0..nh).map(|k| crate::mfex::asof(&oi, tau_of(k), 30 * 60_000).filter(|v| *v > 0.0).map_or(f64::NAN, |v| (v * c[k]).ln())).collect();
        let lr: Vec<f64> = (0..nh).map(|k| { if k < 24 { return f64::NAN } let s: f64 = q[k - 23..=k].iter().sum(); if s > 0.0 { lo[k] - s.ln() } else { f64::NAN } }).collect();
        let dev = |v: &[f64], k: usize| -> f64 { let past: Vec<f64> = v[k - 720..k].iter().copied().filter(|x| x.is_finite()).collect(); if past.len() < 400 || !v[k].is_finite() { return f64::NAN } v[k] - past.iter().sum::<f64>() / past.len() as f64 };
        let mut o = vec![];
        for k in 744..nh.saturating_sub(24) {
            let tau = tau_of(k);
            if tau < d0 || tau + 24 * HOUR > END { continue }
            let x = -dev(&lr, k);
            let (z, y24, y4) = ((c[k] / c[k - 24]).ln(), (c[k + 24] / c[k]).ln(), (c[k + 4] / c[k]).ln());
            if x.is_finite() && z.is_finite() && y24.is_finite() { o.push((tau, tau.div_euclid(86_400_000), x, z, y24, y4, -dev(&lo, k))) }
        }
        eprintln!("{sy}: OI {} · 분 {} · 행 {}", oi.len(), mins.len(), o.len());
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, xf: &dyn Fn(&R) -> f64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite() && xf(r).is_finite()).map(|r| (r.1, xf(r), r.3, yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { v.iter().map(|u| if u.len() >= 500 { spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>()) } else { f64::NAN }).collect() };
    let mean = |v: &[f64]| { let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect(); f.iter().sum::<f64>() / f.len() as f64 };
    let raw = |lo: i64, hi: i64| -> f64 { mean(&rows.iter().map(|u| { let p: Vec<(f64, f64)> = u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect(); if p.len() >= 500 { spear(&p) } else { f64::NAN } }).collect::<Vec<_>>()) };
    let x = |r: &R| r.2; let xo = |r: &R| r.6; let y24 = |r: &R| r.4; let y4 = |r: &R| r.5;
    let fm = |v: &[f64]| v.iter().map(|x| if x.is_finite() { format!("{x:+.4}") } else { "—".into() }).collect::<Vec<_>>().join(" · ");
    let dz = part(0, d1, &x, &y24);
    let dper = el(&dz);
    let des = mean(&dper);
    let mut md = format!("# 레버리지 쏠림 → 다음 24h 결과 원표 (사전등록 docs/prereg/leverage_ratio_oi_volume_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(−쏠림 편차, y24 | r24 과거) · 행 {}\n\n묶음(행 ≥ 500) {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dz.iter().map(|u| u.len() as f64).collect::<Vec<_>>()), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x01_0e_2026_1213);
        let (e, p, se, per, u, h1, h2) = pool_ic(&part(d1, END, &x, &y24), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | 종목 {u:?} | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 행 ≥ 500 종목 평균)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 4h 편 IC | {:+.4} | {:+.4} |", mean(&el(&part(0, d1, &x, &y4))), mean(&el(&part(d1, END, &x, &y4)))).unwrap();
    writeln!(md, "| 24h 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, END)).unwrap();
    writeln!(md, "| OI 수준만(−편차) 24h 편 | {:+.4} | {:+.4} |", mean(&el(&part(0, d1, &xo, &y24))), mean(&el(&part(d1, END, &xo, &y24)))).unwrap();
    std::fs::write(format!("{}/oivol.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 24h 테이커 순매수 비율 → 다음 24h (docs/prereg/taker_imbalance_24h_20261213.md)
///   rtresearch toi <출력 폴더> <kl 폴더>
pub fn run_toi(a: &[String]) {
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 행 = (τ, 날, x, z, y24, y4)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64)>> = vec![];
    for sy in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let mut mins: BTreeMap<i64, (f64, f64, f64)> = BTreeMap::new(); // 분 → (종가, 대금, 테이커 매수 대금)
        for f in crate::mfex::files(&format!("{}/{sy}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| {
                let v: Vec<&str> = l.split(',').collect();
                if v.len() < 11 { return }
                if let (Ok(t), Ok(c), Ok(q), Ok(b)) = (v[0].parse::<i64>(), v[4].parse::<f64>(), v[7].parse::<f64>(), v[10].parse::<f64>()) { mins.insert(t, (c, q, b)); }
            });
        }
        let (h0, h1) = (*mins.keys().next().unwrap() / HOUR + 1, *mins.keys().next_back().unwrap() / HOUR);
        let nh = (h1 - h0) as usize;
        let mut c = vec![f64::NAN; nh]; let mut q = vec![0.0; nh]; let mut b = vec![0.0; nh];
        for (&t, &(cc, qq, bb)) in &mins { let k = t / HOUR - h0; if k >= 0 && (k as usize) < nh { let k = k as usize; c[k] = cc; q[k] += qq; b[k] += bb; } }
        let oi: Vec<f64> = (0..nh).map(|k| { if k < 23 { return f64::NAN } let (sq, sb): (f64, f64) = (k - 23..=k).fold((0.0, 0.0), |s, j| (s.0 + q[j], s.1 + b[j])); if sq > 0.0 { (2.0 * sb - sq) / sq } else { f64::NAN } }).collect();
        let mut o = vec![];
        for k in 744..nh.saturating_sub(24) {
            let tau = (h0 + k as i64 + 1) * HOUR;
            if tau < d0 || tau + 24 * HOUR > END || !oi[k].is_finite() { continue }
            let past: Vec<f64> = oi[k - 720..k].iter().copied().filter(|v| v.is_finite()).collect();
            if past.len() < 400 { continue }
            let x = oi[k] - past.iter().sum::<f64>() / past.len() as f64;
            let (z, y24, y4) = ((c[k] / c[k - 24]).ln(), (c[k + 24] / c[k]).ln(), (c[k + 4] / c[k]).ln());
            if z.is_finite() && y24.is_finite() { o.push((tau, tau.div_euclid(86_400_000), x, z, y24, y4)) }
        }
        eprintln!("{sy}: 분 {} · 행 {}", mins.len(), o.len());
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.1, r.2, r.3, yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { v.iter().map(|u| if u.len() >= 500 { spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>()) } else { f64::NAN }).collect() };
    let mean = |v: &[f64]| { let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect(); f.iter().sum::<f64>() / f.len() as f64 };
    let raw = |lo: i64, hi: i64, f: &dyn Fn(&R) -> (f64, f64)| -> f64 { mean(&rows.iter().map(|u| { let p: Vec<(f64, f64)> = u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(f).filter(|p| p.1.is_finite()).collect(); if p.len() >= 500 { spear(&p) } else { f64::NAN } }).collect::<Vec<_>>()) };
    let y24 = |r: &R| r.4; let y4 = |r: &R| r.5;
    let fm = |v: &[f64]| v.iter().map(|x| if x.is_finite() { format!("{x:+.4}") } else { "—".into() }).collect::<Vec<_>>().join(" · ");
    let dz = part(0, d1, &y24);
    let dper = el(&dz);
    let des = mean(&dper);
    let mut md = format!("# 24h 테이커 순매수 → 다음 24h 결과 원표 (사전등록 docs/prereg/taker_imbalance_24h_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(x, y24 | r24 과거) · 행 {}\n\n묶음(행 ≥ 500) {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dz.iter().map(|u| u.len() as f64).collect::<Vec<_>>()), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x7015_2026_1213);
        let (e, p, se, per, u, h1, h2) = pool_ic(&part(d1, END, &y24), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | 종목 {u:?} | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 행 ≥ 500 종목 평균)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 4h 편 IC | {:+.4} | {:+.4} |", mean(&el(&part(0, d1, &y4))), mean(&el(&part(d1, END, &y4)))).unwrap();
    writeln!(md, "| 24h 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1, &|r| (r.2, r.4)), raw(d1, END, &|r| (r.2, r.4))).unwrap();
    writeln!(md, "| 동시 corr(x, 지난 24h) | {:+.4} | {:+.4} |", raw(0, d1, &|r| (r.2, r.3)), raw(d1, END, &|r| (r.2, r.3))).unwrap();
    std::fs::write(format!("{}/toi.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 아시아 세션 → 그날 나머지 (docs/prereg/asia_session_continuation_20261213.md)
///   rtresearch asiacont <m1t>
pub fn run_asiacont(a: &[String]) {
    const DAY: i64 = 86_400_000;
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * DAY;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 판[0 = 주(아시아→나머지), 1 = 유럽→미국][종목] = (날, x, z, y)
    let mut rows: Vec<Vec<Vec<(i64, f64, f64, f64)>>> = vec![vec![], vec![]];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let (mut r0, mut r1) = (vec![], vec![]);
        let mut t = d0;
        while t + DAY <= END {
            let z = lp(t) - lp(t - DAY);
            let (x, y) = (lp(t + 8 * HOUR) - lp(t), lp(t + DAY) - lp(t + 8 * HOUR));
            if [x, y, z].iter().all(|v| v.is_finite()) { r0.push((t / DAY, x, z, y)) }
            let (xe, ye) = (lp(t + 13 * HOUR + 30 * MINUTE) - lp(t + 8 * HOUR), lp(t + 20 * HOUR) - lp(t + 13 * HOUR + 30 * MINUTE));
            if [xe, ye, z].iter().all(|v| v.is_finite()) { r1.push((t / DAY, xe, z, ye)) }
            t += DAY;
        }
        eprintln!("{s}: 날 {}", r0.len());
        rows[0].push(r0); rows[1].push(r1);
    }
    let part = |v: usize, ks: &[usize], lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> { ks.iter().map(|&k| partial_ser(&rows[v][k].iter().filter(|r| r.0 * DAY >= lo && r.0 * DAY < hi).copied().collect::<Vec<_>>())).collect() };
    let pt = |c: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = c.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let raw = |ks: &[usize], lo: i64, hi: i64| ks.iter().map(|&k| spear(&rows[0][k].iter().filter(|r| r.0 * DAY >= lo && r.0 * DAY < hi).map(|r| (r.1, r.3)).collect::<Vec<_>>())).sum::<f64>() / ks.len() as f64;
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let all = [0, 1, 2, 3, 4];
    let dz = part(0, &all, 0, d1);
    let (des, dper) = pt(&dz);
    let mut md = format!("# 아시아 세션 → 그날 나머지 결과 원표 (사전등록 docs/prereg/asia_session_continuation_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(x 00~08, y 08~24 | 전날) · 날 {}\n\n묶음 {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dz.iter().map(|u| u.len() as f64).collect::<Vec<_>>()), fm(&dper));
    if des <= 0.0 { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let (e, p, se, per, h1, h2, nd) = day_pool(&part(0, &all, d1, END), 0xa51a_2026_1213);
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06) · 날 {nd}\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH·BTC·SOXL·QQQ·SPY | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 코인 2종 편 IC | {:+.4} | {:+.4} |", pt(&part(0, &[0, 1], 0, d1)).0, pt(&part(0, &[0, 1], d1, END)).0).unwrap();
    writeln!(md, "| 유럽 08~13:30 → 미국 13:30~20 (5종목 편) | {:+.4} | {:+.4} |", pt(&part(1, &all, 0, d1)).0, pt(&part(1, &all, d1, END)).0).unwrap();
    writeln!(md, "| 통제 없음 5종목 | {:+.4} | {:+.4} |", raw(&all, 0, d1), raw(&all, d1, END)).unwrap();
    std::fs::write(format!("{}/asiacont.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 실현 첨도 → 다음 24h (docs/prereg/realized_kurtosis_20261213.md)
///   rtresearch rkurt <출력 폴더> <kl 폴더>
pub fn run_rkurt(a: &[String]) {
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 행 = (τ, 날, x, z, y24, y4, 왜도)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64, f64)>> = vec![];
    for sy in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let mut mins: BTreeMap<i64, f64> = BTreeMap::new();
        for f in crate::mfex::files(&format!("{}/{sy}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| {
                let v: Vec<&str> = l.split(',').collect();
                if v.len() < 5 { return }
                if let (Ok(t), Ok(c)) = (v[0].parse::<i64>(), v[4].parse::<f64>()) { mins.insert(t, c); }
            });
        }
        let (h0, h1) = (*mins.keys().next().unwrap() / HOUR + 1, *mins.keys().next_back().unwrap() / HOUR);
        let nh = (h1 - h0) as usize;
        let mut c = vec![f64::NAN; nh];
        let mut s = vec![[0.0f64; 4]; nh]; // Σr² Σr³ Σr⁴ n
        let mut prev: Option<(i64, f64)> = None;
        for (&t, &cc) in &mins {
            let k = t / HOUR - h0;
            if k >= 0 && (k as usize) < nh {
                let k = k as usize; c[k] = cc;
                if let Some((pt, pc)) = prev { if pt == t - 60_000 && pc > 0.0 && cc > 0.0 { let r = (cc / pc).ln(); s[k][0] += r * r; s[k][1] += r * r * r; s[k][2] += r * r * r * r; s[k][3] += 1.0 } }
            }
            prev = Some((t, cc));
        }
        let win = |k: usize| -> [f64; 4] { let mut w = [0.0; 4]; for j in k - 23..=k { for q in 0..4 { w[q] += s[j][q] } } w };
        let lk: Vec<f64> = (0..nh).map(|k| { if k < 23 { return f64::NAN } let w = win(k); if w[3] >= 1000.0 && w[0] > 0.0 { (w[3] * w[2] / (w[0] * w[0])).ln() } else { f64::NAN } }).collect();
        let mut o = vec![];
        for k in 744..nh.saturating_sub(24) {
            let tau = (h0 + k as i64 + 1) * HOUR;
            if tau < d0 || tau + 24 * HOUR > END || !lk[k].is_finite() { continue }
            let past: Vec<f64> = lk[k - 720..k].iter().copied().filter(|v| v.is_finite()).collect();
            if past.len() < 400 { continue }
            let x = lk[k] - past.iter().sum::<f64>() / past.len() as f64;
            let w = win(k);
            let sk = w[3].sqrt() * w[1] / w[0].powf(1.5);
            let (z, y24, y4) = ((c[k] / c[k - 24]).ln(), (c[k + 24] / c[k]).ln(), (c[k + 4] / c[k]).ln());
            if z.is_finite() && y24.is_finite() { o.push((tau, tau.div_euclid(86_400_000), x, z, y24, y4, sk)) }
        }
        eprintln!("{sy}: 분 {} · 행 {}", mins.len(), o.len());
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, cf: &dyn Fn(&R) -> f64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite() && cf(r).is_finite()).map(|r| (r.1, r.2, cf(r), yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { v.iter().map(|u| if u.len() >= 500 { spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>()) } else { f64::NAN }).collect() };
    let mean = |v: &[f64]| { let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect(); f.iter().sum::<f64>() / f.len() as f64 };
    let raw = |lo: i64, hi: i64| -> f64 { mean(&rows.iter().map(|u| { let p: Vec<(f64, f64)> = u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect(); if p.len() >= 500 { spear(&p) } else { f64::NAN } }).collect::<Vec<_>>()) };
    let z = |r: &R| r.3; let sk = |r: &R| r.6; let y24 = |r: &R| r.4; let y4 = |r: &R| r.5;
    let fm = |v: &[f64]| v.iter().map(|x| if x.is_finite() { format!("{x:+.4}") } else { "—".into() }).collect::<Vec<_>>().join(" · ");
    let dz = part(0, d1, &z, &y24);
    let dper = el(&dz);
    let des = mean(&dper);
    let mut md = format!("# 실현 첨도 → 다음 24h 결과 원표 (사전등록 docs/prereg/realized_kurtosis_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(x, y24 | r24 과거) · 행 {}\n\n묶음(행 ≥ 500) {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dz.iter().map(|u| u.len() as f64).collect::<Vec<_>>()), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x4b07_2026_1213);
        let (e, p, se, per, u, h1, h2) = pool_ic(&part(d1, END, &z, &y24), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | 종목 {u:?} | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 행 ≥ 500 종목 평균)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 4h 편 IC | {:+.4} | {:+.4} |", mean(&el(&part(0, d1, &z, &y4))), mean(&el(&part(d1, END, &z, &y4)))).unwrap();
    writeln!(md, "| 24h 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, END)).unwrap();
    writeln!(md, "| 24h 왜도 통제(지난 수익 대신) | {:+.4} | {:+.4} |", mean(&el(&part(0, d1, &sk, &y24))), mean(&el(&part(d1, END, &sk, &y24)))).unwrap();
    std::fs::write(format!("{}/rkurt.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 1분 수익 되튐(Roll) → 다음 24h (docs/prereg/roll_bounce_illiquidity_20261213.md)
///   rtresearch roll <출력 폴더> <kl 폴더>
pub fn run_roll(a: &[String]) {
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64)>> = vec![];
    for sy in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let mut mins: BTreeMap<i64, f64> = BTreeMap::new();
        for f in crate::mfex::files(&format!("{}/{sy}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| {
                let v: Vec<&str> = l.split(',').collect();
                if v.len() < 5 { return }
                if let (Ok(t), Ok(c)) = (v[0].parse::<i64>(), v[4].parse::<f64>()) { mins.insert(t, c); }
            });
        }
        let (h0, h1) = (*mins.keys().next().unwrap() / HOUR + 1, *mins.keys().next_back().unwrap() / HOUR);
        let nh = (h1 - h0) as usize;
        let mut c = vec![f64::NAN; nh];
        let mut s = vec![[0.0f64; 3]; nh]; // Σ r r₋₁ · Σ r² · n
        let (mut pc, mut pr): (Option<(i64, f64)>, Option<(i64, f64)>) = (None, None);
        for (&t, &cc) in &mins {
            let k = t / HOUR - h0;
            let r = pc.and_then(|(pt, p)| (pt == t - 60_000 && p > 0.0 && cc > 0.0).then(|| (cc / p).ln()));
            if k >= 0 && (k as usize) < nh {
                let k = k as usize; c[k] = cc;
                if let (Some(r), Some((rt, rp))) = (r, pr) { if rt == t - 60_000 { s[k][0] += r * rp; s[k][1] += r * r; s[k][2] += 1.0 } }
            }
            pr = r.map(|r| (t, r));
            pc = Some((t, cc));
        }
        let nr: Vec<f64> = (0..nh).map(|k| { if k < 23 { return f64::NAN } let mut w = [0.0; 3]; for j in k - 23..=k { for q in 0..3 { w[q] += s[j][q] } } if w[2] >= 1000.0 && w[1] > 0.0 { -w[0] / w[1] } else { f64::NAN } }).collect();
        let mut o = vec![];
        for k in 744..nh.saturating_sub(24) {
            let tau = (h0 + k as i64 + 1) * HOUR;
            if tau < d0 || tau + 24 * HOUR > END || !nr[k].is_finite() { continue }
            let past: Vec<f64> = nr[k - 720..k].iter().copied().filter(|v| v.is_finite()).collect();
            if past.len() < 400 { continue }
            let x = nr[k] - past.iter().sum::<f64>() / past.len() as f64;
            let (z, y24, y4) = ((c[k] / c[k - 24]).ln(), (c[k + 24] / c[k]).ln(), (c[k + 4] / c[k]).ln());
            if z.is_finite() && y24.is_finite() { o.push((tau, tau.div_euclid(86_400_000), x, z, y24, y4)) }
        }
        let mean_rho = { let f: Vec<f64> = nr.iter().copied().filter(|v| v.is_finite()).collect(); -f.iter().sum::<f64>() / f.len() as f64 };
        eprintln!("{sy}: 분 {} · 행 {} · 평균 ρ1 {mean_rho:+.4}", mins.len(), o.len());
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.1, r.2, r.3, yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { v.iter().map(|u| if u.len() >= 500 { spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>()) } else { f64::NAN }).collect() };
    let mean = |v: &[f64]| { let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect(); f.iter().sum::<f64>() / f.len() as f64 };
    let raw = |lo: i64, hi: i64| -> f64 { mean(&rows.iter().map(|u| { let p: Vec<(f64, f64)> = u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect(); if p.len() >= 500 { spear(&p) } else { f64::NAN } }).collect::<Vec<_>>()) };
    let y24 = |r: &R| r.4; let y4 = |r: &R| r.5;
    let fm = |v: &[f64]| v.iter().map(|x| if x.is_finite() { format!("{x:+.4}") } else { "—".into() }).collect::<Vec<_>>().join(" · ");
    let dz = part(0, d1, &y24);
    let dper = el(&dz);
    let des = mean(&dper);
    let mut md = format!("# 1분 되튐(Roll) → 다음 24h 결과 원표 (사전등록 docs/prereg/roll_bounce_illiquidity_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(x, y24 | r24 과거) · 행 {}\n\n묶음(행 ≥ 500) {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dz.iter().map(|u| u.len() as f64).collect::<Vec<_>>()), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x2011_2026_1213);
        let (e, p, se, per, u, h1, h2) = pool_ic(&part(d1, END, &y24), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | 종목 {u:?} | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 행 ≥ 500 종목 평균)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 4h 편 IC | {:+.4} | {:+.4} |", mean(&el(&part(0, d1, &y4))), mean(&el(&part(d1, END, &y4)))).unwrap();
    writeln!(md, "| 24h 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, END)).unwrap();
    std::fs::write(format!("{}/roll.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 월말·월초(TOM) 효과 (docs/prereg/turn_of_month_20261213.md)
///   rtresearch tom <m1t 폴더> <출력 폴더>
pub fn run_tom(a: &[String]) {
    const DAY: i64 = 86_400_000;
    let d0 = rtbase::days_from_civil(2024, 7, 23);
    // 날 행 = (날, 달 키, TOM 종류 0 = 아님 · 1 = 마지막 날 · 2..4 = 1~3일, r)
    let mut rows: Vec<Vec<(i64, i64, usize, f64)>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let start = d0.max(m.t0.div_euclid(DAY) + 31);
        let mut o = vec![];
        let mut dd = start;
        while (dd + 1) * DAY <= END {
            let r = lp((dd + 1) * DAY) - lp(dd * DAY);
            let (y, mo, da) = rtbase::civil_from_days(dd);
            let (y1, mo1, da1) = rtbase::civil_from_days(dd + 1);
            let (kind, key) = if da1 == 1 { (1, y1 * 12 + mo1) } else if da <= 3 { (da as usize + 1, y * 12 + mo) } else { (0, y * 12 + mo) };
            if r.is_finite() { o.push((dd, key, kind, r)) }
            dd += 1;
        }
        rows.push(o);
    }
    let sd: Vec<f64> = rows.iter().map(|u| { let n = u.len() as f64; let mu = u.iter().map(|r| r.3).sum::<f64>() / n; (u.iter().map(|r| (r.3 - mu).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() }).collect();
    let nwin: Vec<usize> = rows.iter().map(|u| { let mut k: Vec<i64> = u.iter().filter(|r| r.2 > 0).map(|r| r.1).collect(); k.sort(); k.dedup(); k.len() }).collect();
    let use_: Vec<usize> = (0..5).filter(|&i| nwin[i] >= 4).collect();
    // 종목 i 의 d (달 키 → 곱수)
    let dof = |i: usize, w: &dyn Fn(i64) -> f64, sel: &dyn Fn(usize) -> bool| -> f64 {
        let (mut st, mut nt, mut so, mut no) = (0.0, 0.0, 0.0, 0.0);
        for r in &rows[i] { let k = w(r.1); if k == 0.0 { continue } if r.2 > 0 && sel(r.2) { st += k * r.3; nt += k } else if r.2 == 0 { so += k * r.3; no += k } }
        if nt > 0.0 && no > 0.0 { (st / nt - so / no) / sd[i] } else { f64::NAN }
    };
    let all = |_k: i64| 1.0;
    let anyk = |_: usize| true;
    let per: Vec<f64> = (0..5).map(|i| dof(i, &all, &anyk)).collect();
    let mean = |v: &[f64]| { let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect(); f.iter().sum::<f64>() / f.len() as f64 };
    let pool = |w: &dyn Fn(i64) -> f64, sel: &dyn Fn(usize) -> bool, ix: &[usize]| mean(&ix.iter().map(|&i| dof(i, w, sel)).collect::<Vec<_>>());
    let e = pool(&all, &anyk, &use_);
    let keys: Vec<i64> = { let mut v: Vec<i64> = rows.iter().flatten().map(|r| r.1).collect(); v.sort(); v.dedup(); v };
    let mut rng = Rng(0x70_2026_1213);
    let bs: Vec<f64> = (0..2000).map(|_| { let mut cnt: BTreeMap<i64, f64> = BTreeMap::new(); for _ in 0..keys.len() { *cnt.entry(keys[rng.next(keys.len())]).or_default() += 1.0 } pool(&|k| cnt.get(&k).copied().unwrap_or(0.0), &anyk, &use_) }).collect();
    let mu = bs.iter().sum::<f64>() / 2000.0;
    let se = (bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 1999.0).sqrt();
    let p = bs.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
    let half = { let mut d: Vec<i64> = rows.iter().flatten().map(|r| r.0).collect(); d.sort(); d[d.len() / 2] };
    let hk = |lo: i64, hi: i64| { let rs = &rows; mean(&use_.iter().map(|&i| { let (mut st, mut nt, mut so, mut no) = (0.0, 0.0, 0.0, 0.0); for r in rs[i].iter().filter(|r| r.0 >= lo && r.0 < hi) { if r.2 > 0 { st += r.3; nt += 1.0 } else { so += r.3; no += 1.0 } } (st / nt - so / no) / sd[i] }).collect::<Vec<_>>()) };
    let (h1, h2) = (hk(i64::MIN, half), hk(half, i64::MAX));
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let fm = |v: &[f64]| v.iter().map(|x| if x.is_finite() { format!("{x:+.4}") } else { "—".into() }).collect::<Vec<_>>().join(" · ");
    let mut md = format!("# 월말·월초(TOM) 결과 원표 (사전등록 docs/prereg/turn_of_month_20261213.md)\n\n- 날 수 ETH·BTC·SOXL·QQQ·SPY {:?} · TOM 창 수 {nwin:?} · 넣은 종목 {use_:?} · 하루 sd {}\n\n", rows.iter().map(|u| u.len()).collect::<Vec<_>>(), fm(&sd));
    writeln!(md, "## 주 판정 (2024-07-23 ~ 2026-12-06 · 1판정)\n\n| 묶음 d | 단측 p | se | 검정력(0.15 sd) | 종목 d | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(0.15 / se - 1.2816) * 100.0, fm(&per)).unwrap();
    md += "## 보조 (판정에 안 씀)\n\n";
    writeln!(md, "- 코인 2종 {:+.4} · 주식 3종 {:+.4}", pool(&all, &anyk, &[0, 1]), pool(&all, &anyk, &use_.iter().copied().filter(|&i| i >= 2).collect::<Vec<_>>())).unwrap();
    for (nm, kd) in [("마지막 날", 1usize), ("1일", 2), ("2일", 3), ("3일", 4)] { writeln!(md, "- {nm}: 종목 d {}", fm(&(0..5).map(|i| dof(i, &all, &|k| k == kd)).collect::<Vec<_>>())).unwrap(); }
    md += "- 매매 환산(TOM 4일 롱, 창마다 1회, 왕복 10bp 뺌): ";
    for i in 0..5 { let mut w: BTreeMap<i64, f64> = BTreeMap::new(); for r in rows[i].iter().filter(|r| r.2 > 0) { *w.entry(r.1).or_default() += r.3 } let v: Vec<f64> = w.values().map(|x| x * 1e4 - 10.0).collect(); write!(md, "{} {:+.1}bp/{}창 · ", ["ETH", "BTC", "SOXL", "QQQ", "SPY"][i], v.iter().sum::<f64>() / v.len() as f64, v.len()).unwrap(); }
    md += "\n";
    std::fs::write(format!("{}/tom.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// MAX 효과 → 다음 24h (docs/prereg/max_effect_20261213.md)
///   rtresearch maxeff <m1t 폴더> <출력 폴더>
pub fn run_maxeff(a: &[String]) {
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    type R = (i64, i64, f64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let h0 = m.t0.div_euclid(HOUR) + 1;
        let nh = ((END / HOUR) - h0).max(0) as usize;
        let c: Vec<f64> = (0..nh).map(|k| m.at((h0 + k as i64) * HOUR).map_or(f64::NAN, |i| m.c[i])).collect();
        let h: Vec<f64> = (0..nh).map(|k| if k == 0 { f64::NAN } else { (c[k] / c[k - 1]).ln() }).collect();
        let ext = |k: usize, mx: bool| -> f64 { if k < 167 { return f64::NAN } let v: Vec<f64> = h[k - 167..=k].iter().copied().filter(|x| x.is_finite()).collect(); if v.len() < 150 { return f64::NAN } v.iter().copied().fold(if mx { f64::MIN } else { f64::MAX }, |a, b| if mx { a.max(b) } else { a.min(b) }) };
        let mx: Vec<f64> = (0..nh).map(|k| ext(k, true)).collect();
        let mn: Vec<f64> = (0..nh).map(|k| ext(k, false)).collect();
        let dev = |v: &[f64], k: usize| -> f64 { let p: Vec<f64> = v[k - 720..k].iter().copied().filter(|x| x.is_finite()).collect(); if p.len() < 400 || !v[k].is_finite() { return f64::NAN } v[k] - p.iter().sum::<f64>() / p.len() as f64 };
        let start = d0.max((m.t0.div_euclid(86_400_000) + 31) * 86_400_000);
        let mut o = vec![];
        for k in 888..nh.saturating_sub(168) {
            let tau = (h0 + k as i64) * HOUR;
            if tau < start || tau + 24 * HOUR > END { continue }
            let x = -dev(&mx, k);
            let (z, y24) = ((c[k] / c[k - 168]).ln(), (c[k + 24] / c[k]).ln());
            let y168 = if tau + 168 * HOUR <= END { (c[k + 168] / c[k]).ln() } else { f64::NAN };
            if x.is_finite() && z.is_finite() && y24.is_finite() { o.push((tau, tau.div_euclid(86_400_000), x, z, y24, y168, dev(&mn, k))) }
        }
        eprintln!("{s}: 행 {}", o.len());
        rows.push(o);
    }
    let part = |lo: i64, hi: i64, xf: &dyn Fn(&R) -> f64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite() && xf(r).is_finite()).map(|r| (r.1, xf(r), r.3, yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { v.iter().map(|u| if u.len() >= 500 { spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>()) } else { f64::NAN }).collect() };
    let mean = |v: &[f64]| { let f: Vec<f64> = v.iter().copied().filter(|x| x.is_finite()).collect(); f.iter().sum::<f64>() / f.len() as f64 };
    let raw = |lo: i64, hi: i64| -> f64 { mean(&rows.iter().map(|u| { let p: Vec<(f64, f64)> = u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect(); if p.len() >= 500 { spear(&p) } else { f64::NAN } }).collect::<Vec<_>>()) };
    let xm = |r: &R| r.2; let xn = |r: &R| r.6; let y24 = |r: &R| r.4; let y168 = |r: &R| r.5;
    let fm = |v: &[f64]| v.iter().map(|x| if x.is_finite() { format!("{x:+.4}") } else { "—".into() }).collect::<Vec<_>>().join(" · ");
    let dz = part(0, d1, &xm, &y24);
    let dper = el(&dz);
    let des = mean(&dper);
    let mut md = format!("# MAX 효과 → 다음 24h 결과 원표 (사전등록 docs/prereg/max_effect_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(−MAX 편차, y24 | r7d 과거) · 행 {}\n\n묶음(행 ≥ 500) {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dz.iter().map(|u| u.len() as f64).collect::<Vec<_>>()), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x3a7_2026_1213);
        let (e, p, se, per, u, h1, h2) = pool_ic(&part(d1, END, &xm, &y24), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | 종목 {u:?} | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 행 ≥ 500 종목 평균)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 7일 지평 편 IC | {:+.4} | {:+.4} |", mean(&el(&part(0, d1, &xm, &y168))), mean(&el(&part(d1, END, &xm, &y168)))).unwrap();
    writeln!(md, "| 24h 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, END)).unwrap();
    writeln!(md, "| MIN 편차(부호 그대로) 24h 편 IC | {:+.4} | {:+.4} |", mean(&el(&part(0, d1, &xn, &y24))), mean(&el(&part(d1, END, &xn, &y24)))).unwrap();
    std::fs::write(format!("{}/maxeff.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 공포·탐욕 지수 역발상 → 다음 24h (docs/prereg/fear_greed_contrarian_20261213.md)
///   rtresearch fng <m1t 폴더> <fng.tsv> <출력 폴더>
pub fn run_fng(a: &[String]) {
    const DAY: i64 = 86_400_000;
    let d0 = rtbase::days_from_civil(2024, 7, 23);
    let d1 = rtbase::days_from_civil(2026, 8, 23);
    let f: BTreeMap<i64, f64> = std::fs::read_to_string(&a[1]).unwrap().lines().filter_map(|l| { let mut it = l.split('\t'); Some((it.next()?.parse::<i64>().ok()? / 86_400, it.next()?.parse::<f64>().ok()?)) }).collect();
    let dev = |dd: i64| -> f64 { let p: Vec<f64> = (1..=30).filter_map(|k| f.get(&(dd - k)).copied()).collect(); match f.get(&dd) { Some(v) if p.len() == 30 => v - p.iter().sum::<f64>() / 30.0, _ => f64::NAN } };
    // 행 = (날, x 편차, x 수준, z, y24, y7d)
    let mut rows: Vec<Vec<(i64, f64, f64, f64, f64, f64)>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        for dd in d0.max(m.t0.div_euclid(DAY) + 31)..END / DAY {
            let tau = dd * DAY + 6 * HOUR;
            if tau + DAY > END { break }
            let (x, lv) = (-dev(dd), f.get(&dd).map_or(f64::NAN, |v| -v));
            let (z, y) = (lp(tau) - lp(tau - 7 * DAY), lp(tau + DAY) - lp(tau));
            let y7 = if tau + 7 * DAY <= END { lp(tau + 7 * DAY) - lp(tau) } else { f64::NAN };
            if x.is_finite() && z.is_finite() && y.is_finite() { o.push((dd, x, lv, z, y, y7)) }
        }
        eprintln!("{s}: 날 {}", o.len());
        rows.push(o);
    }
    type R = (i64, f64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, xf: &dyn Fn(&R) -> f64, yf: &dyn Fn(&R) -> f64, ix: &[usize]| -> Vec<Vec<(i64, f64, f64)>> { ix.iter().map(|&i| partial_ser(&rows[i].iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.0, xf(r), r.3, yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> f64 { let p: Vec<f64> = v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); p.iter().sum::<f64>() / p.len() as f64 };
    let raw = |lo: i64, hi: i64| -> f64 { (0..5).map(|i| spear(&rows[i].iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.1, r.4)).collect::<Vec<_>>())).sum::<f64>() / 5.0 };
    let xd = |r: &R| r.1; let xl = |r: &R| r.2; let y24 = |r: &R| r.4; let y7 = |r: &R| r.5;
    let all = [0usize, 1, 2, 3, 4];
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let dz = part(0, d1, &xd, &y24, &all);
    let (des, _, dse, dper, _, _, nd) = day_pool(&dz, 0xf9_2026_1213);
    let mut md = format!("# 공포·탐욕 역발상 → 다음 24h 결과 원표 (사전등록 docs/prereg/fear_greed_contrarian_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(−f 30일 편차, y24 | r7d) · 날 {nd} · 종목 날 {:?}\n\n묶음 {des:+.4} (se {dse:.4}) · ETH·BTC·SOXL·QQQ·SPY {}\n\n", dz.iter().map(|u| u.len()).collect::<Vec<_>>(), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let (e, p, se, per, h1, h2, n) = day_pool(&part(d1, END / DAY, &xd, &y24, &all), 0xf9_2026_1214);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06 · 날 {n})\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | 종목 | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    let e = END / DAY;
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 코인 2종 | {:+.4} | {:+.4} |", el(&part(0, d1, &xd, &y24, &[0, 1])), el(&part(d1, e, &xd, &y24, &[0, 1]))).unwrap();
    writeln!(md, "| 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, e)).unwrap();
    writeln!(md, "| 수준(−f) 편 IC | {:+.4} | {:+.4} |", el(&part(0, d1, &xl, &y24, &all)), el(&part(d1, e, &xl, &y24, &all))).unwrap();
    writeln!(md, "| 7일 지평 편 IC(겹침 · 점추정) | {:+.4} | {:+.4} |", el(&part(0, d1, &xd, &y7, &all)), el(&part(d1, e, &xd, &y7, &all))).unwrap();
    std::fs::write(format!("{}/fng.md", a[2]), &md).unwrap();
    println!("{md}");
}

/// 위키백과 관심 급증 → 다음 24h (docs/prereg/wiki_attention_20261213.md)
///   rtresearch wiki <m1t 폴더> <wiki 폴더> <출력 폴더>
pub fn run_wiki(a: &[String]) {
    const DAY: i64 = 86_400_000;
    let d0 = rtbase::days_from_civil(2024, 7, 23);
    let d1 = rtbase::days_from_civil(2026, 8, 23);
    // 행 = (날 D, x, z, y24, y7d, 같은 날 |r|)
    let mut rows: Vec<Vec<(i64, f64, f64, f64, f64, f64)>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let v: BTreeMap<i64, f64> = std::fs::read_to_string(format!("{}/{s}.tsv", a[1])).unwrap().lines().filter_map(|l| { let mut it = l.split('\t'); let d = it.next()?; let n = it.next()?.parse::<f64>().ok()?; let (y, m, dd) = (d[0..4].parse().ok()?, d[4..6].parse().ok()?, d[6..8].parse().ok()?); (n > 0.0).then(|| (rtbase::days_from_civil(y, m, dd), n.ln())) }).collect();
        let ab = |dd: i64| -> f64 { let p: Vec<f64> = (1..=30).filter_map(|k| v.get(&(dd - k)).copied()).collect(); match v.get(&dd) { Some(x) if p.len() == 30 => x - p.iter().sum::<f64>() / 30.0, _ => f64::NAN } };
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        for dd in d0.max(m.t0.div_euclid(DAY) + 31)..END / DAY {
            let tau = (dd + 1) * DAY + 6 * HOUR;
            if tau + DAY > END { break }
            let x = ab(dd);
            let (z, y) = (lp(tau) - lp(tau - 7 * DAY), lp(tau + DAY) - lp(tau));
            let y7 = if tau + 7 * DAY <= END { lp(tau + 7 * DAY) - lp(tau) } else { f64::NAN };
            let ar = (lp((dd + 1) * DAY) - lp(dd * DAY)).abs();
            if x.is_finite() && z.is_finite() && y.is_finite() { o.push((dd, x, z, y, y7, ar)) }
        }
        eprintln!("{s}: 날 {}", o.len());
        rows.push(o);
    }
    type R = (i64, f64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, yf: &dyn Fn(&R) -> f64, ix: &[usize]| -> Vec<Vec<(i64, f64, f64)>> { ix.iter().map(|&i| partial_ser(&rows[i].iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.0, r.1, r.2, yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> f64 { v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).sum::<f64>() / v.len() as f64 };
    let rawc = |lo: i64, hi: i64, f: &dyn Fn(&R) -> (f64, f64)| -> f64 { (0..5).map(|i| spear(&rows[i].iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| f(r)).collect::<Vec<_>>())).sum::<f64>() / 5.0 };
    let y24 = |r: &R| r.3; let y7 = |r: &R| r.4;
    let all = [0usize, 1, 2, 3, 4];
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let e = END / DAY;
    let dz = part(0, d1, &y24, &all);
    let (des, _, dse, dper, _, _, nd) = day_pool(&dz, 0x31c1_2026_1213);
    let mut md = format!("# 위키백과 관심 급증 → 다음 24h 결과 원표 (사전등록 docs/prereg/wiki_attention_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(a_D, y24 | r7d) · 날 {nd} · 종목 날 {:?}\n\n묶음 {des:+.4} (se {dse:.4}) · ETH·BTC·SOXL·QQQ·SPY {}\n\n", dz.iter().map(|u| u.len()).collect::<Vec<_>>(), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let (e2, p, se, per, h1, h2, n) = day_pool(&part(d1, e, &y24, &all), 0x31c1_2026_1214);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06 · 날 {n})\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | 종목 | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e2:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 코인 2종 | {:+.4} | {:+.4} |", el(&part(0, d1, &y24, &[0, 1])), el(&part(d1, e, &y24, &[0, 1]))).unwrap();
    writeln!(md, "| 통제 없음 | {:+.4} | {:+.4} |", rawc(0, d1, &|r| (r.1, r.3)), rawc(d1, e, &|r| (r.1, r.3))).unwrap();
    writeln!(md, "| 7일 지평(겹침 · 점추정) | {:+.4} | {:+.4} |", el(&part(0, d1, &y7, &all)), el(&part(d1, e, &y7, &all))).unwrap();
    writeln!(md, "| 관심 ↔ 같은 날 \\|수익\\| | {:+.4} | {:+.4} |", rawc(0, d1, &|r| (r.1, r.5)), rawc(d1, e, &|r| (r.1, r.5))).unwrap();
    std::fs::write(format!("{}/wiki.md", a[2]), &md).unwrap();
    println!("{md}");
}

/// BTC 온체인 활동 → 다음 24h (docs/prereg/btc_onchain_activity_20261213.md)
///   rtresearch chain <m1t 폴더> <addr.tsv> <출력 폴더>
pub fn run_chain(a: &[String]) {
    const DAY: i64 = 86_400_000;
    let d0 = rtbase::days_from_civil(2024, 7, 23);
    let d1 = rtbase::days_from_civil(2026, 8, 23);
    let u: BTreeMap<i64, f64> = std::fs::read_to_string(&a[1]).unwrap().lines().filter_map(|l| { let mut it = l.split('\t'); let d = it.next()?.parse::<i64>().ok()? / 86_400; let v = it.next()?.parse::<f64>().ok()?; (v > 0.0).then(|| (d, v.ln())) }).collect();
    let avg = |lo: i64, hi: i64| -> f64 { let v: Vec<f64> = (lo..=hi).filter_map(|d| u.get(&d).copied()).collect(); if v.len() as f64 >= 0.8 * (hi - lo + 1) as f64 { v.iter().sum::<f64>() / v.len() as f64 } else { f64::NAN } };
    let xof = |dd: i64| avg(dd - 6, dd) - avg(dd - 36, dd - 7);
    let mut rows: Vec<Vec<(i64, f64, f64, f64, f64)>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        for dd in d0.max(m.t0.div_euclid(DAY) + 31) - 6..END / DAY {
            let tau = (dd + 6) * DAY;
            if tau + DAY > END { break }
            let x = xof(dd);
            let (z, y) = (lp(tau) - lp(tau - 7 * DAY), lp(tau + DAY) - lp(tau));
            let y7 = if tau + 7 * DAY <= END { lp(tau + 7 * DAY) - lp(tau) } else { f64::NAN };
            if x.is_finite() && z.is_finite() && y.is_finite() { o.push((tau / DAY, x, z, y, y7)) }
        }
        eprintln!("{s}: 날 {}", o.len());
        rows.push(o);
    }
    type R = (i64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, yf: &dyn Fn(&R) -> f64, ix: &[usize]| -> Vec<Vec<(i64, f64, f64)>> { ix.iter().map(|&i| partial_ser(&rows[i].iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.0, r.1, r.2, yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> f64 { v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).sum::<f64>() / v.len() as f64 };
    let raw = |lo: i64, hi: i64| -> f64 { (0..5).map(|i| spear(&rows[i].iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.1, r.3)).collect::<Vec<_>>())).sum::<f64>() / 5.0 };
    let y24 = |r: &R| r.3; let y7 = |r: &R| r.4;
    let all = [0usize, 1, 2, 3, 4];
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let e = END / DAY;
    let dz = part(0, d1, &y24, &all);
    let (des, _, dse, dper, _, _, nd) = day_pool(&dz, 0xc4a1_2026_1213);
    let mut md = format!("# BTC 온체인 활동 → 다음 24h 결과 원표 (사전등록 docs/prereg/btc_onchain_activity_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(x, y24 | r7d) · 날 {nd} · 종목 날 {:?}\n\n묶음 {des:+.4} (se {dse:.4}) · ETH·BTC·SOXL·QQQ·SPY {}\n\n", dz.iter().map(|u| u.len()).collect::<Vec<_>>(), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let (e2, p, se, per, h1, h2, n) = day_pool(&part(d1, e, &y24, &all), 0xc4a1_2026_1214);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06 · 날 {n})\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | 종목 | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e2:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 코인 2종 | {:+.4} | {:+.4} |", el(&part(0, d1, &y24, &[0, 1])), el(&part(d1, e, &y24, &[0, 1]))).unwrap();
    writeln!(md, "| 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, e)).unwrap();
    writeln!(md, "| 7일 지평(겹침 · 점추정) | {:+.4} | {:+.4} |", el(&part(0, d1, &y7, &all)), el(&part(d1, e, &y7, &all))).unwrap();
    std::fs::write(format!("{}/chain.md", a[2]), &md).unwrap();
    println!("{md}");
}

/// 호가 ±5% 불균형 60분 — USDC 선물 호가 재현 (docs/prereg/bookdepth_usdc_replication_20261213.md)
///   rtresearch bdusdc <m1t> <옛 parquet> <새 zip(USDT·USDC 하위 폴더)> <출력 폴더>
pub fn run_bdusdc(a: &[String]) { bdalt(a, ["ETHUSDC", "BTCUSDC"], "bdusdc") }

/// 호가 ±5% 불균형 60분 — 코인 증거금 선물 호가 재현 (docs/prereg/bookdepth_coinm_replication_20261213.md)
///   rtresearch bdcm <m1t> <옛 parquet> <새 zip(USDT·CM 하위 폴더)> <출력 폴더> [끝 날짜]
pub fn run_bdcm(a: &[String]) { bdalt(a, ["ETHUSD_PERP", "BTCUSD_PERP"], "bdcm") }

fn bdalt(a: &[String], alt: [&str; 2], tag: &str) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    // 선택 a[4] = 끝 YYYY-MM-DD → 전진 판정(2026-12-07 ~ 끝 · 주 표만 · 파일 안 씀)
    let fwd = a.get(4).map(|x| { let w: Vec<i64> = x.split('-').map(|v| v.parse().unwrap()).collect(); d(w[0], w[1], w[2]) });
    let (d0, end) = fwd.map_or((d(2024, 7, 23), END), |e| (d(2026, 12, 7), e));
    let pick = |ts: &[(i64, f64)], tau: i64| -> f64 { let k = ts.partition_point(|x| x.0 <= tau - MINUTE); if k > 0 && ts[k - 1].0 >= tau - 10 * MINUTE { ts[k - 1].1 } else { f64::NAN } };
    // 행 = (τ, 날, imb USDC, imb USDT, y60, y240)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64)>> = vec![];
    for (s, c) in [("ETHUSDT", alt[0]), ("BTCUSDT", alt[1])] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
        let (tu, _) = bd_snaps(&a[1], &a[2], s);
        let (tc, _) = bd_snaps(&a[1], &a[2], c);
        let mut o = vec![];
        let mut tau = d0;
        while tau + 240 * MINUTE <= end {
            let (xc, xu, p0) = (pick(&tc, tau), pick(&tu, tau), px(tau));
            if xc.is_finite() && p0.is_finite() { o.push((tau, tau.div_euclid(86_400_000), xc, xu, px(tau + 60 * MINUTE) / p0 - 1.0, px(tau + 240 * MINUTE) / p0 - 1.0)) }
            tau += 15 * MINUTE;
        }
        eprintln!("{c}: 스냅숏 {} · {s} {} · 행 {}", tc.len(), tu.len(), o.len());
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64);
    let ser = |lo: i64, hi: i64, xf: &dyn Fn(&R) -> f64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().filter(|r| r.0 >= lo && r.0 < hi && xf(r).is_finite() && yf(r).is_finite()).map(|r| (r.1, xf(r), yf(r))).collect()).collect() };
    let p2s: Vec<Vec<(i64, f64, f64)>> = rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.3.is_finite() && r.4.is_finite()).map(|r| (r.1, r.2, r.3, r.4)).collect::<Vec<_>>())).collect();
    let xc = |r: &R| r.2; let xu = |r: &R| r.3; let y60 = |r: &R| r.4; let y240 = |r: &R| r.5;
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let mut rng = Rng(0xbd_05dc_2026_1213);
    let (e1, p1, se1, per1, _, a1, b1) = pool_ic(&ser(d0, end, &xc, &y60), &[0, 1], 1.0, &mut rng);
    let (e2, p2, se2, per2, _, a2, b2) = pool_ic(&p2s, &[0, 1], 1.0, &mut rng);
    let (lo, hi) = (p1.min(p2), p1.max(p2));
    let holm = lo < 0.05 && hi < 0.10;
    let mut md = format!("# 호가 불균형 60분 — USDC 호가 재현 결과 원표 (사전등록 docs/prereg/bookdepth_usdc_replication_20261213.md)\n\n- 행 ETH·BTC {} · {} · P2 행 {} · {}\n\n## 주 판정 (2024-07-23 ~ 2026-12-06 · Holm 2)\n\n| 판정 | 묶음 IC | 단측 p | se | 검정력(+.030) | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|---|\n", rows[0].len(), rows[1].len(), p2s[0].len(), p2s[1].len());
    writeln!(md, "| P1 USDC 단독 | {e1:+.4} | {p1:.4} | {se1:.4} | {:.0}% | {:+.4} · {:+.4} | {a1:+.4} · {b1:+.4} |", phi(0.030 / se1 - 1.645) * 100.0, per1[0], per1[1]).unwrap();
    writeln!(md, "| P2 USDT 통제 편 | {e2:+.4} | {p2:.4} | {se2:.4} | {:.0}% | {:+.4} · {:+.4} | {a2:+.4} · {b2:+.4} |", phi(0.030 / se2 - 1.645) * 100.0, per2[0], per2[1]).unwrap();
    writeln!(md, "\nHolm 2(작은 p < .05 · 큰 p < .10) 둘 다: {holm} · p<.05 단독 통과(Holm 첫 단): P1 {} · P2 {}\n", p1 < 0.05 && lo == p1, p2 < 0.05 && lo == p2).unwrap();
    md += "## 보조 (판정에 안 씀)\n\n";
    let corr: Vec<f64> = rows.iter().map(|u| spear(&u.iter().filter(|r| r.3.is_finite()).map(|r| (r.2, r.3)).collect::<Vec<_>>())).collect();
    writeln!(md, "- USDC·USDT 불균형 상관 ETH {:+.4} · BTC {:+.4}", corr[0], corr[1]).unwrap();
    let el = |v: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect() };
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    writeln!(md, "- 같은 행 USDT IC(60분) ETH · BTC {}", fm(&el(&ser(d0, END, &xu, &y60)))).unwrap();
    for (nm, lo, hi) in [("2024H2", d0, d(2025, 1, 1)), ("2025", d(2025, 1, 1), d(2026, 1, 1)), ("2026", d(2026, 1, 1), END)] { writeln!(md, "- P1 {nm}: ETH · BTC {}", fm(&el(&ser(lo, hi, &xc, &y60)))).unwrap(); }
    writeln!(md, "- 4시간 P1: ETH · BTC {}", fm(&el(&ser(d0, END, &xc, &y240)))).unwrap();
    if tag == "bdcm" { md = md.replace("USDC 호가 재현", "코인 증거금 호가 재현").replace("bookdepth_usdc_replication", "bookdepth_coinm_replication").replace("USDC", "CM") }
    if fwd.is_none() { std::fs::write(format!("{}/{tag}.md", a[3]), &md).unwrap() }
    println!("{md}");
}

/// 거래소 순유입 → 다음 24h (docs/prereg/exchange_netflow_20261213.md)
///   rtresearch exflow <m1t 폴더> <exflow 폴더(btc.tsv·eth.tsv)> <출력 폴더>
pub fn run_exflow(a: &[String]) {
    const DAY: i64 = 86_400_000;
    let d0 = rtbase::days_from_civil(2024, 7, 23);
    let d1 = rtbase::days_from_civil(2026, 8, 23);
    let load = |f: &str| -> BTreeMap<i64, f64> {
        let raw: BTreeMap<i64, (f64, f64, f64)> = std::fs::read_to_string(format!("{}/{f}", a[1])).unwrap().lines().filter_map(|l| { let v: Vec<&str> = l.split('\t').collect(); let d: Vec<i64> = v.first()?.split('-').filter_map(|x| x.parse().ok()).collect(); Some((rtbase::days_from_civil(*d.first()?, *d.get(1)?, *d.get(2)?), (v.get(1)?.parse().ok()?, v.get(2)?.parse().ok()?, v.get(3)?.parse().ok()?))) }).collect();
        raw.iter().filter_map(|(&d, &(i, o, _))| { let s = raw.get(&(d - 1))?.2; (s > 0.0).then(|| (d, (i - o) / s)) }).collect()
    };
    let (fb, fe) = (load("btc.tsv"), load("eth.tsv"));
    let dev = |f: &BTreeMap<i64, f64>, dd: i64| -> f64 { let p: Vec<f64> = (1..=30).filter_map(|k| f.get(&(dd - k)).copied()).collect(); match f.get(&dd) { Some(v) if p.len() == 30 => -(v - p.iter().sum::<f64>() / 30.0), _ => f64::NAN } };
    let mut rows: Vec<Vec<(i64, f64, f64, f64, f64)>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let f = if s == "ETHUSDT" { &fe } else { &fb };
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        for dd in d0.max(m.t0.div_euclid(DAY) + 31) - 2..END / DAY {
            let tau = (dd + 2) * DAY;
            if tau + DAY > END { break }
            let x = dev(f, dd);
            let (z, y) = (lp(tau) - lp(tau - 7 * DAY), lp(tau + DAY) - lp(tau));
            let y7 = if tau + 7 * DAY <= END { lp(tau + 7 * DAY) - lp(tau) } else { f64::NAN };
            if x.is_finite() && z.is_finite() && y.is_finite() { o.push((tau / DAY, x, z, y, y7)) }
        }
        eprintln!("{s}: 날 {}", o.len());
        rows.push(o);
    }
    type R = (i64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, yf: &dyn Fn(&R) -> f64, ix: &[usize]| -> Vec<Vec<(i64, f64, f64)>> { ix.iter().map(|&i| partial_ser(&rows[i].iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.0, r.1, r.2, yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> f64 { v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).sum::<f64>() / v.len() as f64 };
    let raw = |lo: i64, hi: i64| -> f64 { (0..5).map(|i| spear(&rows[i].iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.1, r.3)).collect::<Vec<_>>())).sum::<f64>() / 5.0 };
    let y24 = |r: &R| r.3; let y7 = |r: &R| r.4;
    let all = [0usize, 1, 2, 3, 4];
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let e = END / DAY;
    let dz = part(0, d1, &y24, &all);
    let (des, _, dse, dper, _, _, nd) = day_pool(&dz, 0xef10_2026_1213);
    let mut md = format!("# 거래소 순유입 → 다음 24h 결과 원표 (사전등록 docs/prereg/exchange_netflow_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(−순유입 편차, y24 | r7d) · 날 {nd} · 종목 날 {:?}\n\n묶음 {des:+.4} (se {dse:.4}) · ETH·BTC·SOXL·QQQ·SPY {}\n\n", dz.iter().map(|u| u.len()).collect::<Vec<_>>(), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let (e2, p, se, per, h1, h2, n) = day_pool(&part(d1, e, &y24, &all), 0xef10_2026_1214);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06 · 날 {n})\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | 종목 | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e2:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 코인 2종 | {:+.4} | {:+.4} |", el(&part(0, d1, &y24, &[0, 1])), el(&part(d1, e, &y24, &[0, 1]))).unwrap();
    writeln!(md, "| BTC 만(확인 = 당시 값) | {:+.4} | {:+.4} |", el(&part(0, d1, &y24, &[1])), el(&part(d1, e, &y24, &[1]))).unwrap();
    writeln!(md, "| 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, e)).unwrap();
    writeln!(md, "| 7일 지평(겹침 · 점추정) | {:+.4} | {:+.4} |", el(&part(0, d1, &y7, &all)), el(&part(d1, e, &y7, &all))).unwrap();
    std::fs::write(format!("{}/exflow.md", a[2]), &md).unwrap();
    println!("{md}");
}

/// 세 장부 합친 호가 불균형 vs USDT 단독 (docs/prereg/bookdepth_combined_books_20261213.md)
///   rtresearch bdcomb <m1t> <옛 parquet> <새 zip(USDT·USDC·CM 하위 폴더)> <출력 폴더>
pub fn run_bdcomb(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d0 = rtbase::days_from_civil(2024, 7, 23) * 86_400_000;
    let pick = |ts: &[(i64, f64)], tau: i64| -> f64 { let k = ts.partition_point(|x| x.0 <= tau - MINUTE); if k > 0 && ts[k - 1].0 >= tau - 10 * MINUTE { ts[k - 1].1 } else { f64::NAN } };
    // 행 = (날, xU, xUC, x3, y60, y240)
    let mut rows: Vec<Vec<(i64, f64, f64, f64, f64, f64)>> = vec![];
    for (s, c, m_) in [("ETHUSDT", "ETHUSDC", "ETHUSD_PERP"), ("BTCUSDT", "BTCUSDC", "BTCUSD_PERP")] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
        let (tu, tc, tm) = (bd_snaps(&a[1], &a[2], s).0, bd_snaps(&a[1], &a[2], c).0, bd_snaps(&a[1], &a[2], m_).0);
        let mut o = vec![];
        let mut tau = d0;
        while tau + 240 * MINUTE <= END {
            let (u, c, k, p0) = (pick(&tu, tau), pick(&tc, tau), pick(&tm, tau), px(tau));
            let y = px(tau + 60 * MINUTE) / p0 - 1.0;
            if u.is_finite() && c.is_finite() && k.is_finite() && y.is_finite() { o.push((tau.div_euclid(86_400_000), u, (u + c) / 2.0, (u + c + k) / 3.0, y, px(tau + 240 * MINUTE) / p0 - 1.0)) }
            tau += 15 * MINUTE;
        }
        eprintln!("{s}: 행 {}", o.len());
        rows.push(o);
    }
    type R = (i64, f64, f64, f64, f64, f64);
    let ic = |v: &[&R], xf: &dyn Fn(&R) -> f64, yf: &dyn Fn(&R) -> f64| spear(&v.iter().filter(|r| yf(r).is_finite()).map(|r| (xf(r), yf(r))).collect::<Vec<_>>());
    let xu = |r: &R| r.1; let xuc = |r: &R| r.2; let x3 = |r: &R| r.3; let y60 = |r: &R| r.4; let y240 = |r: &R| r.5;
    let byd: Vec<BTreeMap<i64, Vec<&R>>> = rows.iter().map(|u| { let mut m: BTreeMap<i64, Vec<&R>> = BTreeMap::new(); for r in u { m.entry(r.0).or_default().push(r) } m }).collect();
    let days: Vec<i64> = { let mut v: Vec<i64> = byd.iter().flat_map(|m| m.keys().copied()).collect(); v.sort(); v.dedup(); v };
    let dic = |pick: &[i64], xa: &dyn Fn(&R) -> f64, yf: &dyn Fn(&R) -> f64| -> Vec<f64> { byd.iter().map(|m| { let v: Vec<&R> = pick.iter().filter_map(|d| m.get(d)).flatten().copied().collect(); ic(&v, xa, yf) - ic(&v, &xu, yf) }).collect() };
    let per = dic(&days, &x3, &y60);
    let e = (per[0] + per[1]) / 2.0;
    let mut rng = Rng(0xbdc0_2026_1213);
    let bs: Vec<f64> = (0..2000).map(|_| { let p: Vec<i64> = (0..days.len()).map(|_| days[rng.next(days.len())]).collect(); let d = dic(&p, &x3, &y60); (d[0] + d[1]) / 2.0 }).collect();
    let mu = bs.iter().sum::<f64>() / 2000.0;
    let se = (bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 1999.0).sqrt();
    let p = bs.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
    let half = days[days.len() / 2];
    let (h1, h2) = { let a: Vec<i64> = days.iter().copied().filter(|&d| d < half).collect(); let b: Vec<i64> = days.iter().copied().filter(|&d| d >= half).collect(); let (x, y) = (dic(&a, &x3, &y60), dic(&b, &x3, &y60)); ((x[0] + x[1]) / 2.0, (y[0] + y[1]) / 2.0) };
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let lv = |xf: &dyn Fn(&R) -> f64, yf: &dyn Fn(&R) -> f64| -> Vec<f64> { rows.iter().map(|u| ic(&u.iter().collect::<Vec<_>>(), xf, yf)).collect() };
    let mut md = format!("# 세 장부 합친 호가 불균형 결과 원표 (사전등록 docs/prereg/bookdepth_combined_books_20261213.md)\n\n- 행 ETH·BTC {} · {} · 날 {}\n\n## 주 판정 — ΔIC = IC(세 장부 평균) − IC(USDT), 60분\n\n| 묶음 ΔIC | 단측 p | se | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {} | {h1:+.4} · {h2:+.4} |\n\n", rows[0].len(), rows[1].len(), days.len(), fm(&per));
    md += "## 보조 (판정에 안 씀)\n\n";
    writeln!(md, "- ΔIC(USDT+USDC − USDT) 60분 ETH · BTC {}", fm(&dic(&days, &xuc, &y60))).unwrap();
    writeln!(md, "- ΔIC(세 장부 − USDT) 4시간 ETH · BTC {}", fm(&dic(&days, &x3, &y240))).unwrap();
    writeln!(md, "- IC 수준 60분: USDT {} · 두 장부 {} · 세 장부 {}", fm(&lv(&xu, &y60)), fm(&lv(&xuc, &y60)), fm(&lv(&x3, &y60))).unwrap();
    writeln!(md, "- IC 수준 4시간: USDT {} · 세 장부 {}", fm(&lv(&xu, &y240)), fm(&lv(&x3, &y240))).unwrap();
    std::fs::write(format!("{}/bdcomb.md", a[3]), &md).unwrap();
    println!("{md}");
}

/// 현물 − 선물 테이커 매수 비중 → 다음 60분 (docs/prereg/spot_perp_aggression_20261213.md)
///   rtresearch spotagg <m1t> <선물 kl 폴더> <현물 kl 폴더> <출력 폴더>
pub fn run_spotagg(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let load = |dir: &str| -> BTreeMap<i64, (f64, f64)> {
        let mut m: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
        for f in crate::mfex::files(dir, ".zip") {
            crate::mfex::zip_lines(&f, |l| {
                let v: Vec<&str> = l.split(',').collect();
                if v.len() < 11 { return }
                let (Ok(mut t), Ok(q), Ok(b)) = (v[0].parse::<i64>(), v[7].parse::<f64>(), v[10].parse::<f64>()) else { return };
                if t > 100_000_000_000_000 { t /= 1000 }
                m.insert(t, (q, b));
            });
        }
        m
    };
    let share = |m: &BTreeMap<i64, (f64, f64)>, tau: i64| -> f64 { let (mut q, mut b, mut n) = (0.0, 0.0, 0); for (_, v) in m.range(tau - 60 * MINUTE..tau) { q += v.0; b += v.1; n += 1 } if n >= 50 && q > 0.0 { b / q } else { f64::NAN } };
    // 행 = (τ, 날, x, z, y60, y240, s_spot, s_perp)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, f64, f64, f64)>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT"] {
        let (pm, sm) = (load(&format!("{}/{s}", a[1])), load(&format!("{}/{s}", a[2])));
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        let mut tau = d0;
        while tau + 240 * MINUTE <= END {
            let (ss, sp) = (share(&sm, tau), share(&pm, tau));
            let (z, y) = (lp(tau) - lp(tau - 60 * MINUTE), lp(tau + 60 * MINUTE) - lp(tau));
            if ss.is_finite() && sp.is_finite() && z.is_finite() && y.is_finite() { o.push((tau, tau.div_euclid(86_400_000), ss - sp, z, y, lp(tau + 240 * MINUTE) - lp(tau), ss, sp)) }
            tau += 15 * MINUTE;
        }
        eprintln!("{s}: 현물 분 {} · 선물 분 {} · 행 {}", sm.len(), pm.len(), o.len());
        rows.push(o);
    }
    type R = (i64, i64, f64, f64, f64, f64, f64, f64);
    let part = |lo: i64, hi: i64, xf: &dyn Fn(&R) -> f64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.1, xf(r), r.3, yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> f64 { v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).sum::<f64>() / v.len() as f64 };
    let raw = |lo: i64, hi: i64| -> f64 { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect::<Vec<_>>())).sum::<f64>() / 2.0 };
    let x = |r: &R| r.2; let xs = |r: &R| r.6; let xp = |r: &R| r.7; let y60 = |r: &R| r.4; let y240 = |r: &R| r.5;
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let dz = part(0, d1, &x, &y60);
    let dper: Vec<f64> = dz.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect();
    let des = (dper[0] + dper[1]) / 2.0;
    let mut md = format!("# 현물 − 선물 테이커 매수 비중 → 다음 60분 결과 원표 (사전등록 docs/prereg/spot_perp_aggression_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(x, y60 | r60 과거) · 행 {} · {}\n\n묶음 {des:+.4} · ETH · BTC {}\n\n", dz[0].len(), dz[1].len(), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x5a91_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(d1, END, &x, &y60), &[0, 1], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · ETH·BTC 평균)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, END)).unwrap();
    writeln!(md, "| 4시간 편 IC | {:+.4} | {:+.4} |", el(&part(0, d1, &x, &y240)), el(&part(d1, END, &x, &y240))).unwrap();
    writeln!(md, "| 현물 비중 단독 편 IC | {:+.4} | {:+.4} |", el(&part(0, d1, &xs, &y60)), el(&part(d1, END, &xs, &y60))).unwrap();
    writeln!(md, "| 선물 비중 단독 편 IC | {:+.4} | {:+.4} |", el(&part(0, d1, &xp, &y60)), el(&part(d1, END, &xp, &y60))).unwrap();
    std::fs::write(format!("{}/spotagg.md", a[3]), &md).unwrap();
    println!("{md}");
}

/// 분기물 연율 기저 → 다음 24h (docs/prereg/quarterly_basis_carry_20261213.md)
///   rtresearch qbasis <m1t 폴더> <qtr 폴더(SYM_YYMMDD 하위)> <출력 폴더>
pub fn run_qbasis(a: &[String]) {
    const DAY: i64 = 86_400_000;
    let d0 = rtbase::days_from_civil(2024, 7, 23);
    let d1 = rtbase::days_from_civil(2026, 8, 23);
    type R = (i64, f64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT"] {
        // 계약별 (만기 ms, 봉 끝 시각 → 종가)
        let mut ks: Vec<(i64, BTreeMap<i64, f64>)> = vec![];
        for e in std::fs::read_dir(&a[1]).unwrap().flatten() {
            let n = e.file_name().to_string_lossy().to_string();
            let Some(c) = n.strip_prefix(&format!("{s}_")) else { continue };
            let p = |i: usize| c[i..i + 2].parse::<i64>().unwrap();
            let exp = rtbase::days_from_civil(2000 + p(0), p(2), p(4)) * DAY + 8 * 3_600_000;
            let mut m = BTreeMap::new();
            for f in crate::mfex::files(&e.path().to_string_lossy(), ".zip") {
                crate::mfex::zip_lines(&f, |l| { let v: Vec<&str> = l.split(',').collect(); if let (Some(Ok(mut t)), Some(Ok(c))) = (v.first().map(|x| x.parse::<i64>()), v.get(4).map(|x| x.parse::<f64>())) { if t > 100_000_000_000_000 { t /= 1000 } m.insert(t + 3_600_000, c); } });
            }
            ks.push((exp, m));
        }
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut b: BTreeMap<i64, f64> = BTreeMap::new();
        for dd in d0 - 40..END / DAY {
            let tau = dd * DAY;
            let best = ks.iter().filter(|k| k.0 - tau >= 14 * DAY && k.1.contains_key(&tau)).min_by_key(|k| k.0);
            if let Some(k) = best { let v = (k.1[&tau].ln() - lp(tau)) * 365.0 * DAY as f64 / (k.0 - tau) as f64; if v.is_finite() { b.insert(dd, v); } }
        }
        let mut o = vec![];
        for (&dd, &v) in b.range(d0..) {
            let tau = dd * DAY;
            if tau + DAY > END { break }
            let (z, y) = (lp(tau) - lp(tau - 7 * DAY), lp(tau + DAY) - lp(tau));
            let y7 = if tau + 7 * DAY <= END { lp(tau + 7 * DAY) - lp(tau) } else { f64::NAN };
            let p: Vec<f64> = (1..=30).filter_map(|k| b.get(&(dd - k)).copied()).collect();
            let xd = if p.len() >= 25 { -(v - p.iter().sum::<f64>() / p.len() as f64) } else { f64::NAN };
            if z.is_finite() && y.is_finite() { o.push((dd, -v, z, y, y7, xd)) }
        }
        let bs: Vec<f64> = o.iter().map(|r| -r.1).collect();
        eprintln!("{s}: 계약 {} · 날 {} · 기저 중앙 {:.4}", ks.len(), o.len(), { let mut v = bs.clone(); v.sort_by(|a, b| a.total_cmp(b)); v[v.len() / 2] });
        rows.push(o);
    }
    let part = |lo: i64, hi: i64, xf: &dyn Fn(&R) -> f64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && xf(r).is_finite() && yf(r).is_finite()).map(|r| (r.0, xf(r), r.2, yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> f64 { v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).sum::<f64>() / v.len() as f64 };
    let raw = |lo: i64, hi: i64| -> f64 { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.1, r.3)).collect::<Vec<_>>())).sum::<f64>() / 2.0 };
    let x = |r: &R| r.1; let xd = |r: &R| r.5; let y24 = |r: &R| r.3; let y7 = |r: &R| r.4;
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let e = END / DAY;
    let dz = part(0, d1, &x, &y24);
    let (des, _, dse, dper, _, _, nd) = day_pool(&dz, 0x9ba5_2026_1213);
    let mut md = format!("# 분기물 기저 → 다음 24h 결과 원표 (사전등록 docs/prereg/quarterly_basis_carry_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(−연율 기저, y24 | r7d) · 날 {nd}\n\n묶음 {des:+.4} (se {dse:.4}) · ETH · BTC {}\n\n", fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let (e2, p, se, per, h1, h2, n) = day_pool(&part(d1, e, &x, &y24), 0x9ba5_2026_1214);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06 · 날 {n})\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e2:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, e)).unwrap();
    writeln!(md, "| 30일 편차판 | {:+.4} | {:+.4} |", el(&part(0, d1, &xd, &y24)), el(&part(d1, e, &xd, &y24))).unwrap();
    writeln!(md, "| 7일 지평(겹침 · 점추정) | {:+.4} | {:+.4} |", el(&part(0, d1, &x, &y7)), el(&part(d1, e, &x, &y7))).unwrap();
    std::fs::write(format!("{}/qbasis.md", a[2]), &md).unwrap();
    println!("{md}");
}

/// 가격 가속도 → 다음 24h (docs/prereg/price_acceleration_20261213.md)
///   rtresearch accel <m1t 폴더> <출력 폴더>
pub fn run_accel(a: &[String]) {
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 행 = (τ, 날, x, z, y24, y4, x7, z7, y7)
    type R = (i64, i64, f64, f64, f64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        let mut tau = (d0.max(m.t0) / HOUR + 1) * HOUR;
        while tau + 24 * HOUR <= END {
            let (p0, pa, pb) = (lp(tau), lp(tau - 24 * HOUR), lp(tau - 48 * HOUR));
            let (ra, rb) = (p0 - pa, pa - pb);
            let y = lp(tau + 24 * HOUR) - p0;
            if ra.is_finite() && rb.is_finite() && y.is_finite() {
                let (a7, b7) = (p0 - lp(tau - 168 * HOUR), lp(tau - 168 * HOUR) - lp(tau - 336 * HOUR));
                let y7 = if tau + 168 * HOUR <= END { lp(tau + 168 * HOUR) - p0 } else { f64::NAN };
                o.push((tau, tau.div_euclid(86_400_000), ra - rb, ra + rb, y, lp(tau + 4 * HOUR) - p0, a7 - b7, a7 + b7, y7));
            }
            tau += HOUR;
        }
        eprintln!("{s}: 행 {}", o.len());
        rows.push(o);
    }
    let part = |lo: i64, hi: i64, f: &dyn Fn(&R) -> (f64, f64, f64)| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| { let (x, z, y) = f(r); (r.1, x, z, y) }).filter(|q| q.1.is_finite() && q.2.is_finite() && q.3.is_finite()).collect::<Vec<_>>())).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let raw = |lo: i64, hi: i64| -> f64 { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect::<Vec<_>>())).sum::<f64>() / 5.0 };
    let m24 = |r: &R| (r.2, r.3, r.4); let m4 = |r: &R| (r.2, r.3, r.5); let m7 = |r: &R| (r.6, r.7, r.8);
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let (des, dper) = pt(&part(0, d1, &m24));
    let mut md = format!("# 가격 가속도 → 다음 24h 결과 원표 (사전등록 docs/prereg/price_acceleration_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(r24 최근 − r24 그 전, y24 | r48)\n\n묶음 {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0xacce_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(d1, END, &m24), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH·BTC·SOXL·QQQ·SPY | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 5종목 평균)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 4h 편 IC | {:+.4} | {:+.4} |", pt(&part(0, d1, &m4)).0, pt(&part(d1, END, &m4)).0).unwrap();
    writeln!(md, "| 24h 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, END)).unwrap();
    let (s7, p7) = pt(&part(0, d1, &m7));
    writeln!(md, "| 7일 판(겹침 · 점추정) | {:+.4} ({}) | {:+.4} |", s7, fm(&p7), pt(&part(d1, END, &m7)).0).unwrap();
    std::fs::write(format!("{}/accel.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 비트파이넥스 마진 롱 증가 → 다음 24h (docs/prereg/bitfinex_margin_longs_20261213.md)
///   rtresearch bfx <m1t 폴더> <bfx 폴더> <출력 폴더>
pub fn run_bfx(a: &[String]) {
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let load = |f: &str| -> BTreeMap<i64, f64> { std::fs::read_to_string(format!("{}/{f}", a[1])).unwrap().lines().filter_map(|l| { let (t, v) = l.split_once('\t')?; Some((t.parse().ok()?, v.parse().ok()?)) }).collect() };
    let (lb, le) = (load("tBTCUSD_long.tsv"), load("tETHUSD_long.tsv"));
    let at = |m: &BTreeMap<i64, f64>, t: i64| -> f64 { m.range(..=t).next_back().filter(|e| *e.0 > t - 3 * HOUR).map_or(f64::NAN, |e| e.1.ln()) };
    // 행 = (τ, 날, x, z, y24, y4, x7, z7, y7)
    type R = (i64, i64, f64, f64, f64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let l = if s == "ETHUSDT" { &le } else { &lb };
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        let mut tau = (d0.max(m.t0 + 2 * 86_400_000) / HOUR + 1) * HOUR;
        while tau + 24 * HOUR <= END {
            let x = at(l, tau - HOUR) - at(l, tau - 25 * HOUR);
            let (p0, z) = (lp(tau), lp(tau) - lp(tau - 24 * HOUR));
            let y = lp(tau + 24 * HOUR) - p0;
            if x.is_finite() && z.is_finite() && y.is_finite() {
                let y7 = if tau + 168 * HOUR <= END { lp(tau + 168 * HOUR) - p0 } else { f64::NAN };
                o.push((tau, tau.div_euclid(86_400_000), x, z, y, lp(tau + 4 * HOUR) - p0, at(l, tau - HOUR) - at(l, tau - 169 * HOUR), p0 - lp(tau - 168 * HOUR), y7));
            }
            tau += HOUR;
        }
        eprintln!("{s}: 행 {}", o.len());
        rows.push(o);
    }
    let part = |lo: i64, hi: i64, ix: &[usize], f: &dyn Fn(&R) -> (f64, f64, f64)| -> Vec<Vec<(i64, f64, f64)>> { ix.iter().map(|&i| partial_ser(&rows[i].iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| { let (x, z, y) = f(r); (r.1, x, z, y) }).filter(|q| q.1.is_finite() && q.2.is_finite() && q.3.is_finite()).collect::<Vec<_>>())).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let raw = |lo: i64, hi: i64, f: &dyn Fn(&R) -> (f64, f64)| -> f64 { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(f).collect::<Vec<_>>())).sum::<f64>() / 5.0 };
    let all = [0usize, 1, 2, 3, 4];
    let m24 = |r: &R| (r.2, r.3, r.4); let m4 = |r: &R| (r.2, r.3, r.5); let m7 = |r: &R| (r.6, r.7, r.8);
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let (des, dper) = pt(&part(0, d1, &all, &m24));
    let mut md = format!("# 비트파이넥스 마진 롱 → 다음 24h 결과 원표 (사전등록 docs/prereg/bitfinex_margin_longs_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(롱 24h 증가율, y24 | r24 과거)\n\n묶음 {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0xbf10_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(d1, END, &all, &m24), &all, 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH·BTC·SOXL·QQQ·SPY | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 코인 2종 | {:+.4} | {:+.4} |", pt(&part(0, d1, &[0, 1], &m24)).0, pt(&part(d1, END, &[0, 1], &m24)).0).unwrap();
    writeln!(md, "| 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1, &|r| (r.2, r.4)), raw(d1, END, &|r| (r.2, r.4))).unwrap();
    writeln!(md, "| 4h 편 IC | {:+.4} | {:+.4} |", pt(&part(0, d1, &all, &m4)).0, pt(&part(d1, END, &all, &m4)).0).unwrap();
    writeln!(md, "| 7일 판(겹침 · 점추정) | {:+.4} | {:+.4} |", pt(&part(0, d1, &all, &m7)).0, pt(&part(d1, END, &all, &m7)).0).unwrap();
    writeln!(md, "| 동시 corr(x, 지난 24h 수익) | {:+.4} | {:+.4} |", raw(0, d1, &|r| (r.2, r.3)), raw(d1, END, &|r| (r.2, r.3))).unwrap();
    std::fs::write(format!("{}/bfx.md", a[2]), &md).unwrap();
    println!("{md}");
}

/// USDC 테이커 흐름 → 다음 60분 (docs/prereg/usdc_taker_flow_20261213.md)
///   rtresearch usdcflow <m1t> <USDT kl 폴더> <USDC kl 폴더> <출력 폴더>
pub fn run_usdcflow(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let load = |dir: &str| -> BTreeMap<i64, (f64, f64)> {
        let mut m = BTreeMap::new();
        for f in crate::mfex::files(dir, ".zip") {
            crate::mfex::zip_lines(&f, |l| { let v: Vec<&str> = l.split(',').collect(); if v.len() < 11 { return } if let (Ok(mut t), Ok(q), Ok(b)) = (v[0].parse::<i64>(), v[7].parse::<f64>(), v[10].parse::<f64>()) { if t > 100_000_000_000_000 { t /= 1000 } m.insert(t, (q, b)); } });
        }
        m
    };
    let ti = |m: &BTreeMap<i64, (f64, f64)>, tau: i64| -> f64 { let (mut q, mut b, mut n) = (0.0, 0.0, 0); for (_, v) in m.range(tau - 60 * MINUTE..tau) { q += v.0; b += v.1; n += 1 } if n >= 50 && q > 0.0 { (2.0 * b - q) / q } else { f64::NAN } };
    // 행 = (τ, 날, xC, xU, r60 과거, y60, y240)
    type R = (i64, i64, f64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    for (s, c) in [("ETHUSDT", "ETHUSDC"), ("BTCUSDT", "BTCUSDC")] {
        let (um, cm) = (load(&format!("{}/{s}", a[1])), load(&format!("{}/{c}", a[2])));
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        let mut tau = d0;
        while tau + 240 * MINUTE <= END {
            let (xc, xu) = (ti(&cm, tau), ti(&um, tau));
            let (z, y) = (lp(tau) - lp(tau - 60 * MINUTE), lp(tau + 60 * MINUTE) - lp(tau));
            if xc.is_finite() && xu.is_finite() && z.is_finite() && y.is_finite() { o.push((tau, tau.div_euclid(86_400_000), xc, xu, z, y, lp(tau + 240 * MINUTE) - lp(tau))) }
            tau += 15 * MINUTE;
        }
        eprintln!("{s}: USDC 분 {} · 행 {}", cm.len(), o.len());
        rows.push(o);
    }
    let part = |lo: i64, hi: i64, f: &dyn Fn(&R) -> (f64, f64, f64)| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| { let (x, z, y) = f(r); (r.1, x, z, y) }).filter(|q| q.3.is_finite()).collect::<Vec<_>>())).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let main = |r: &R| (r.2, r.3, r.5);
    let (des, dper) = pt(&part(0, d1, &main));
    let mut md = format!("# USDC 테이커 흐름 → 다음 60분 결과 원표 (사전등록 docs/prereg/usdc_taker_flow_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(TI_USDC, y60 | TI_USDT) · 행 {} · {}\n\n묶음 {des:+.4} · ETH · BTC {}\n\n", rows[0].iter().filter(|r| r.0 < d1).count(), rows[1].iter().filter(|r| r.0 < d1).count(), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0xc0f1_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(d1, END, &main), &[0, 1], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · ETH · BTC)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    let row = |name: &str, f: &dyn Fn(&R) -> (f64, f64, f64)| format!("| {name} | {} | {} |\n", fm(&pt(&part(0, d1, f)).1), fm(&pt(&part(d1, END, f)).1));
    md += &row("USDT TI 단독(r60 통제) 60분", &|r| (r.3, r.4, r.5));
    md += &row("USDC TI(r60 통제) 60분", &|r| (r.2, r.4, r.5));
    md += &row("주 판정식 4시간", &|r| (r.2, r.3, r.6));
    let cor = |lo: i64, hi: i64| -> Vec<f64> { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.3)).collect::<Vec<_>>())).collect() };
    writeln!(md, "| 두 TI 상관 | {} | {} |", fm(&cor(0, d1)), fm(&cor(d1, END))).unwrap();
    std::fs::write(format!("{}/usdcflow.md", a[3]), &md).unwrap();
    println!("{md}");
}

/// 미국 본장 수익 → 그날 밤 장외 (docs/prereg/intraday_to_overnight_20261213.md)
///   rtresearch i2o <m1t 폴더> <VIX.csv> <출력 폴더> [전진 끝 YYYY-MM-DD -- 본장 날 ≥ 2026-12-07 · 다음 개장 ≤ 끝 · 주 판정만 출력]
pub fn run_i2o(a: &[String]) {
    use crate::optfree::et_ms;
    let d0 = rtbase::days_from_civil(2024, 7, 23);
    let d1 = rtbase::days_from_civil(2026, 8, 23);
    let fwd: Option<i64> = a.get(3).map(|e| { let w: Vec<i64> = e.split('-').map(|x| x.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) });
    let dend = fwd.unwrap_or(rtbase::days_from_civil(2026, 12, 4));
    let cal: Vec<i64> = std::fs::read_to_string(&a[1]).unwrap().lines().skip(1).filter_map(|l| {
        let s = l.split(',').next()?;
        let n = |x: usize, y: usize| s.get(x..y)?.parse::<i64>().ok();
        Some(rtbase::days_from_civil(n(6, 10)?, n(0, 2)?, n(3, 5)?))
    }).filter(|&d| d >= d0 - 10).collect();
    // 행 = (d, x, z, y, 주말 넘김)
    type R = (i64, f64, f64, f64, bool);
    let mut rows: Vec<Vec<R>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let t0 = crate::zzentry::t0_of(s);
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        for w in cal.windows(3) {
            let (pd, d, nd) = (w[0], w[1], w[2]);
            if d < d0 || nd > dend || et_ms(pd, 16, 0) < t0 { continue }
            let (c_pd, o_d, c_d, o_nd) = (lp(et_ms(pd, 16, 0)), lp(et_ms(d, 9, 30)), lp(et_ms(d, 16, 0)), lp(et_ms(nd, 9, 30)));
            let (x, z, y) = (-(c_d - o_d), o_d - c_pd, o_nd - c_d);
            if x.is_finite() && z.is_finite() && y.is_finite() && x != 0.0 { o.push((d, x, z, y, nd - d > 1)) }
        }
        eprintln!("{s}: 날 {}", o.len());
        rows.push(o);
    }
    let part = |lo: i64, hi: i64, ix: &[usize], keep: &dyn Fn(&R) -> bool| -> Vec<Vec<(i64, f64, f64)>> { ix.iter().map(|&i| partial_ser(&rows[i].iter().filter(|r| r.0 >= lo && r.0 < hi && keep(r)).map(|r| (r.0, r.1, r.2, r.3)).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> f64 { v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).sum::<f64>() / v.len() as f64 };
    let raw = |lo: i64, hi: i64| -> f64 { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.1, r.3)).collect::<Vec<_>>())).sum::<f64>() / 5.0 };
    let all = [0usize, 1, 2, 3, 4];
    let any = |_: &R| true;
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let e = dend + 1;
    if fwd.is_some() {
        let (e2, p, se, per, h1, h2, n) = day_pool(&part(rtbase::days_from_civil(2026, 12, 7), e, &all, &any), 0x120f_2026_1213);
        println!("# 본장 → 그날 밤 장외 전진 (본장 날 2026-12-07 ~ · 다음 개장 ≤ {})\n\n묶음 편 IC {e2:+.4} · 단측 p {p:.4} · se {se:.4} · 날 {n} · 종목 {} · 앞/뒤 반 {h1:+.4} · {h2:+.4}", a[3], fm(&per));
        return;
    }
    let dz = part(0, d1, &all, &any);
    let (des, _, dse, dper, _, _, nd) = day_pool(&dz, 0x120_2026_1213);
    let mut md = format!("# 본장 → 그날 밤 장외 결과 원표 (사전등록 docs/prereg/intraday_to_overnight_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(−본장, 장외 | 아침 장외) · 날 {nd} · 종목 날 {:?}\n\n묶음 {des:+.4} (se {dse:.4}) · ETH·BTC·SOXL·QQQ·SPY {}\n\n", dz.iter().map(|u| u.len()).collect::<Vec<_>>(), fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let (e2, p, se, per, h1, h2, n) = day_pool(&part(d1, e, &all, &any), 0x120_2026_1214);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-04 · 날 {n})\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | 종목 | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e2:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, e)).unwrap();
    writeln!(md, "| 주식 선물 3종 | {:+.4} | {:+.4} |", el(&part(0, d1, &[2, 3, 4], &any)), el(&part(d1, e, &[2, 3, 4], &any))).unwrap();
    writeln!(md, "| 코인 2종 | {:+.4} | {:+.4} |", el(&part(0, d1, &[0, 1], &any)), el(&part(d1, e, &[0, 1], &any))).unwrap();
    writeln!(md, "| 주말 넘는 밤만 | {:+.4} | {:+.4} |", el(&part(0, d1, &all, &|r| r.4)), el(&part(d1, e, &all, &|r| r.4))).unwrap();
    writeln!(md, "| 평일 밤만 | {:+.4} | {:+.4} |", el(&part(0, d1, &all, &|r| !r.4)), el(&part(d1, e, &all, &|r| !r.4))).unwrap();
    std::fs::write(format!("{}/i2o.md", a[2]), &md).unwrap();
    println!("{md}");
}

/// 테더 프리미엄 → 다음 24h (docs/prereg/usdt_premium_20261213.md)
///   rtresearch usdtprem <m1t 폴더> <USDCUSDT kl 폴더> <출력 폴더>
pub fn run_usdtprem(a: &[String]) {
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 시간 칸(시작 시) → (합, 수)
    let mut hs: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
    for f in crate::mfex::files(&a[1], ".zip") {
        crate::mfex::zip_lines(&f, |l| { let v: Vec<&str> = l.split(',').collect(); if let (Some(Ok(mut t)), Some(Ok(c))) = (v.first().map(|x| x.parse::<i64>()), v.get(4).map(|x| x.parse::<f64>())) { if t > 100_000_000_000_000 { t /= 1000 } let e = hs.entry(t.div_euclid(HOUR)).or_default(); e.0 += c; e.1 += 1.0; } });
    }
    let lh: BTreeMap<i64, f64> = hs.iter().filter(|e| e.1 .1 >= 40.0).map(|(&h, &(s, n))| (h, (s / n).ln())).collect();
    // τ = (h+1)·HOUR 의 x
    let xs: BTreeMap<i64, f64> = lh.iter().filter_map(|(&h, &v)| { let p: Vec<f64> = lh.range(h - 720..h).map(|e| *e.1).collect(); (p.len() >= 576).then(|| ((h + 1) * HOUR, -(v - p.iter().sum::<f64>() / p.len() as f64))) }).collect();
    eprintln!("USDCUSDT 시간 {} · x {}", lh.len(), xs.len());
    type R = (i64, i64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let o: Vec<R> = xs.range(d0.max(m.t0 + 2 * 86_400_000)..END - 24 * HOUR + 1).filter_map(|(&tau, &x)| { let (z, y) = (lp(tau) - lp(tau - 24 * HOUR), lp(tau + 24 * HOUR) - lp(tau)); (z.is_finite() && y.is_finite()).then(|| (tau, tau.div_euclid(86_400_000), x, z, y, lp(tau + 4 * HOUR) - lp(tau))) }).collect();
        eprintln!("{s}: 행 {}", o.len());
        rows.push(o);
    }
    let part = |lo: i64, hi: i64, ix: &[usize], yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { ix.iter().map(|&i| partial_ser(&rows[i].iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.1, r.2, r.3, yf(r))).collect::<Vec<_>>())).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let raw = |lo: i64, hi: i64, f: &dyn Fn(&R) -> (f64, f64)| -> f64 { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(f).collect::<Vec<_>>())).sum::<f64>() / 5.0 };
    let all = [0usize, 1, 2, 3, 4];
    let y24 = |r: &R| r.4; let y4 = |r: &R| r.5;
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let (des, dper) = pt(&part(0, d1, &all, &y24));
    let mut md = format!("# 테더 프리미엄 → 다음 24h 결과 원표 (사전등록 docs/prereg/usdt_premium_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(−USDCUSDT 편차, y24 | r24 과거)\n\n묶음 {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x05d7_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(d1, END, &all, &y24), &all, 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH·BTC·SOXL·QQQ·SPY | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 코인 2종 | {:+.4} | {:+.4} |", pt(&part(0, d1, &[0, 1], &y24)).0, pt(&part(d1, END, &[0, 1], &y24)).0).unwrap();
    writeln!(md, "| 통제 없음 | {:+.4} | {:+.4} |", raw(0, d1, &|r| (r.2, r.4)), raw(d1, END, &|r| (r.2, r.4))).unwrap();
    writeln!(md, "| 4h 편 IC | {:+.4} | {:+.4} |", pt(&part(0, d1, &all, &y4)).0, pt(&part(d1, END, &all, &y4)).0).unwrap();
    writeln!(md, "| 동시 corr(x, 지난 24h 수익) | {:+.4} | {:+.4} |", raw(0, d1, &|r| (r.2, r.3)), raw(d1, END, &|r| (r.2, r.3))).unwrap();
    std::fs::write(format!("{}/usdtprem.md", a[2]), &md).unwrap();
    println!("{md}");
}

/// 본장 → 그날 밤 장외 ETF 25년 재현 (docs/prereg/intraday_to_overnight_etf_replication_20261213.md)
///   rtresearch i2oetf <etfd 폴더(SPY·QQQ·SOXL.tsv)> <출력 폴더>
pub fn run_i2oetf(a: &[String]) {
    let dd = |s: &str| -> Option<i64> { let v: Vec<i64> = s.split('-').filter_map(|x| x.parse().ok()).collect(); Some(rtbase::days_from_civil(*v.first()?, *v.get(1)?, *v.get(2)?)) };
    let (lo, hi, half) = (dd("2000-01-03").unwrap(), dd("2025-01-01").unwrap(), dd("2013-01-01").unwrap());
    // 행 = (d, x, z, y, 다음날 배당락)
    type R = (i64, f64, f64, f64, bool);
    let mut rows: Vec<Vec<R>> = vec![];
    for s in ["SPY", "QQQ", "SOXL"] {
        let v: Vec<(i64, f64, f64, bool)> = std::fs::read_to_string(format!("{}/{s}.tsv", a[0])).unwrap().lines().filter_map(|l| { let f: Vec<&str> = l.split('\t').collect(); Some((dd(f.first()?)?, f.get(1)?.parse().ok()?, f.get(2)?.parse().ok()?, *f.get(3)? == "1")) }).collect();
        let o: Vec<R> = v.windows(3).filter(|w| w[1].0 >= lo && w[2].0 < hi).map(|w| (w[1].0, -(w[1].2 / w[1].1).ln(), (w[1].1 / w[0].2).ln(), (w[2].1 / w[1].2).ln(), w[2].3)).filter(|r| r.1.is_finite() && r.2.is_finite() && r.3.is_finite()).collect();
        eprintln!("{s}: 날 {}", o.len());
        rows.push(o);
    }
    let part = |a0: i64, a1: i64, keep: &dyn Fn(&R) -> bool| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= a0 && r.0 < a1 && keep(r)).map(|r| (r.0, r.1, r.2, r.3)).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> f64 { let w: Vec<f64> = v.iter().filter(|u| u.len() >= 100).map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); w.iter().sum::<f64>() / w.len() as f64 };
    let nodiv = |r: &R| !r.4;
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let (e, p, se, per, h1, h2, n) = day_pool(&part(lo, hi, &nodiv), 0x1e7f_2026_1213);
    let (a1, b1) = (el(&part(lo, half, &nodiv)), el(&part(half, hi, &nodiv)));
    let mut md = format!("# 본장 → 그날 밤 장외 ETF 재현 결과 원표 (사전등록 docs/prereg/intraday_to_overnight_etf_replication_20261213.md)\n\n## 주 판정 — 2000-01-03 ~ 2024-12-31 · 배당락 밤 제외 · 날 {n}\n\n| 묶음 편 IC | 단측 p | se | SPY · QQQ · SOXL | 2000~2012 · 2013~2024 | (부트 반) |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {} | {a1:+.4} · {b1:+.4} | {h1:+.4} · {h2:+.4} |\n\n## 보조 (판정에 안 씀)\n\n| 판 | 값 |\n|---|---|\n", fm(&per));
    for y in (2000..2025).step_by(5) { writeln!(md, "| {y}~{} | {:+.4} |", y + 4, el(&part(rtbase::days_from_civil(y, 1, 1), rtbase::days_from_civil(y + 5, 1, 1), &nodiv))).unwrap(); }
    let raw: f64 = rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && !r.4).map(|r| (r.1, r.3)).collect::<Vec<_>>())).sum::<f64>() / 3.0;
    writeln!(md, "| 통제 없음 | {raw:+.4} |").unwrap();
    // 큰 본장: 종목별 |x| 상위 20% (전 기간 분위 · 보조라 사후 분위 허용)
    let big: Vec<f64> = rows.iter().map(|u| { let mut v: Vec<f64> = u.iter().map(|r| r.1.abs()).collect(); v.sort_by(f64::total_cmp); v[v.len() * 4 / 5] }).collect();
    let bigv: Vec<Vec<(i64, f64, f64)>> = rows.iter().zip(&big).map(|(u, &b)| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && !r.4 && r.1.abs() >= b).map(|r| (r.0, r.1, r.2, r.3)).collect::<Vec<_>>())).collect();
    writeln!(md, "| 큰 본장(상위 20%)만 | {:+.4} |", el(&bigv)).unwrap();
    writeln!(md, "| 배당락 밤 포함 | {:+.4} |", el(&part(lo, hi, &|_| true))).unwrap();
    std::fs::write(format!("{}/i2oetf.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 아미후드 비유동성 → 다음 날 ETF 25년 재현 (docs/prereg/amihud_etf_replication_20261213.md)
///   rtresearch illiqetf <etfd 폴더(*_vol.tsv)> <출력 폴더>
pub fn run_illiqetf(a: &[String]) {
    let dd = |s: &str| -> Option<i64> { let v: Vec<i64> = s.split('-').filter_map(|x| x.parse().ok()).collect(); Some(rtbase::days_from_civil(*v.first()?, *v.get(1)?, *v.get(2)?)) };
    let (lo, hi, half) = (dd("2000-01-03").unwrap(), dd("2025-01-01").unwrap(), dd("2013-01-01").unwrap());
    // 행 = (d, x, z, y1, y5)
    type R = (i64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    for s in ["SPY", "QQQ", "SOXL"] {
        let v: Vec<(i64, f64, f64, f64)> = std::fs::read_to_string(format!("{}/{s}_vol.tsv", a[0])).unwrap().lines().filter_map(|l| { let f: Vec<&str> = l.split('\t').collect(); Some((dd(f.first()?)?, f.get(1)?.parse().ok()?, f.get(2)?.parse().ok()?, f.get(3)?.parse().ok()?)) }).collect();
        let r: Vec<f64> = (0..v.len()).map(|i| if i == 0 { f64::NAN } else { (v[i].3 / v[i - 1].3).ln() }).collect();
        let li: Vec<f64> = (0..v.len()).map(|i| { let q = v[i].1 * v[i].2; if r[i].is_finite() && r[i] != 0.0 && q > 0.0 { (r[i].abs() / q).ln() } else { f64::NAN } }).collect();
        let mut o = vec![];
        for i in 31..v.len().saturating_sub(1) {
            if v[i].0 < lo || v[i].0 >= hi || !li[i].is_finite() { continue }
            let p: Vec<f64> = li[i - 30..i].iter().copied().filter(|x| x.is_finite()).collect();
            if p.len() < 24 { continue }
            let x = li[i] - p.iter().sum::<f64>() / p.len() as f64;
            let y5 = if i + 5 < v.len() { (v[i + 5].3 / v[i].3).ln() } else { f64::NAN };
            if r[i + 1].is_finite() { o.push((v[i].0, x, r[i], r[i + 1], y5)) }
        }
        eprintln!("{s}: 날 {}", o.len());
        rows.push(o);
    }
    let part = |a0: i64, a1: i64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= a0 && r.0 < a1 && yf(r).is_finite()).map(|r| (r.0, r.1, r.2, yf(r))).collect::<Vec<_>>())).collect() };
    let el = |v: &[Vec<(i64, f64, f64)>]| -> f64 { let w: Vec<f64> = v.iter().filter(|u| u.len() >= 100).map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); w.iter().sum::<f64>() / w.len() as f64 };
    let y1 = |r: &R| r.3; let y5 = |r: &R| r.4;
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let (e, p, se, per, _, _, n) = day_pool(&part(lo, hi, &y1), 0x111e_2026_1213);
    let (a1, b1) = (el(&part(lo, half, &y1)), el(&part(half, hi, &y1)));
    let mut md = format!("# 아미후드 ETF 재현 결과 원표 (사전등록 docs/prereg/amihud_etf_replication_20261213.md)\n\n## 주 판정 — 2000-01-03 ~ 2024-12-31 · 날 {n}\n\n| 묶음 편 IC | 단측 p | se | SPY · QQQ · SOXL | 2000~2012 · 2013~2024 |\n|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {} | {a1:+.4} · {b1:+.4} |\n\n## 보조 (판정에 안 씀)\n\n| 판 | 값 |\n|---|---|\n", fm(&per));
    for y in (2000..2025).step_by(5) { writeln!(md, "| {y}~{} | {:+.4} |", y + 4, el(&part(rtbase::days_from_civil(y, 1, 1), rtbase::days_from_civil(y + 5, 1, 1), &y1))).unwrap(); }
    let raw: f64 = rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.1, r.3)).collect::<Vec<_>>())).sum::<f64>() / 3.0;
    writeln!(md, "| 통제 없음 | {raw:+.4} |").unwrap();
    writeln!(md, "| 5일 지평(겹침 · 점추정) | {:+.4} |", el(&part(lo, hi, &y5))).unwrap();
    std::fs::write(format!("{}/illiqetf.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 월말·월초 ETF 25년 재현 (docs/prereg/turn_of_month_etf_replication_20261213.md)
///   rtresearch tometf <etfd 폴더(*_vol.tsv)> <출력 폴더>
pub fn run_tometf(a: &[String]) {
    let dd = |s: &str| -> Option<i64> { let v: Vec<i64> = s.split('-').filter_map(|x| x.parse().ok()).collect(); Some(rtbase::days_from_civil(*v.first()?, *v.get(1)?, *v.get(2)?)) };
    let (lo, hi) = (dd("2000-01-03").unwrap(), dd("2025-01-01").unwrap());
    let ym = |d: i64| { let (y, m, _) = rtbase::civil_from_days(d); y as i64 * 12 + m as i64 - 1 };
    // 종목별 (날, r, TOM, 묶음 달)
    let mut ss: Vec<Vec<(i64, f64, bool, i64)>> = vec![];
    for s in ["SPY", "QQQ", "SOXL"] {
        let v: Vec<(i64, f64)> = std::fs::read_to_string(format!("{}/{s}_vol.tsv", a[0])).unwrap().lines().filter_map(|l| { let f: Vec<&str> = l.split('\t').collect(); Some((dd(f.first()?)?, f.get(3)?.parse().ok()?)) }).collect();
        let mut o = vec![];
        for i in 1..v.len() {
            let d = v[i].0;
            if d < lo || d >= hi { continue }
            let last = i + 1 < v.len() && ym(v[i + 1].0) != ym(d);
            // 이 달의 몇 번째 거래일
            let k = (0..=i).rev().take_while(|&j| ym(v[j].0) == ym(d)).count();
            let tom = last || k <= 3;
            let grp = if k <= 3 { ym(d) - 1 } else { ym(d) };
            o.push((d, (v[i].1 / v[i - 1].1).ln(), tom, grp));
        }
        eprintln!("{s}: 날 {} · TOM {}", o.len(), o.iter().filter(|x| x.2).count());
        ss.push(o);
    }
    let dstat = |pick: &dyn Fn(i64) -> f64, lo2: i64, hi2: i64| -> Vec<Option<f64>> {
        ss.iter().map(|u| {
            let (mut st, mut nt, mut so, mut no, mut s1, mut s2, mut n) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for &(d, r, t, g) in u { if d < lo2 || d >= hi2 { continue } let w = pick(g); if w == 0.0 { continue } if t { st += w * r; nt += w } else { so += w * r; no += w } s1 += w * r; s2 += w * r * r; n += w; }
            if nt < 16.0 || no < 16.0 { return None }
            let sd = ((s2 - s1 * s1 / n) / (n - 1.0)).sqrt();
            Some((st / nt - so / no) / sd)
        }).collect()
    };
    let mean = |v: &[Option<f64>]| { let w: Vec<f64> = v.iter().flatten().copied().collect(); w.iter().sum::<f64>() / w.len() as f64 };
    let one = |_: i64| 1.0;
    let per = dstat(&one, lo, hi);
    let e = mean(&per);
    let months: Vec<i64> = { let mut m: Vec<i64> = ss.iter().flat_map(|u| u.iter().map(|x| x.3)).collect(); m.sort(); m.dedup(); m };
    let mut rng = Rng(0x7031_2026_1213);
    let bs: Vec<f64> = (0..2000).map(|_| { let mut c: BTreeMap<i64, f64> = BTreeMap::new(); for _ in 0..months.len() { *c.entry(months[rng.next(months.len())]).or_default() += 1.0 } mean(&dstat(&|g| c.get(&g).copied().unwrap_or(0.0), lo, hi)) }).collect();
    let mu = bs.iter().sum::<f64>() / 2000.0;
    let se = (bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 1999.0).sqrt();
    let p = bs.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
    let half = rtbase::days_from_civil(2013, 1, 1);
    let (h1, h2) = (mean(&dstat(&one, lo, half)), mean(&dstat(&one, half, hi)));
    let fo = |v: &[Option<f64>]| v.iter().map(|x| x.map_or("-".into(), |x| format!("{x:+.4}"))).collect::<Vec<_>>().join(" · ");
    let mut md = format!("# 월말·월초 ETF 재현 결과 원표 (사전등록 docs/prereg/turn_of_month_etf_replication_20261213.md)\n\n## 주 판정 — 2000-01-03 ~ 2024-12-31 · 달 {}\n\n| 묶음 d | 단측 p | se | SPY · QQQ · SOXL | 2000~2012 · 2013~2024 |\n|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {} | {h1:+.4} · {h2:+.4} |\n\n## 보조 (판정에 안 씀)\n\n| 판 | 값 |\n|---|---|\n", months.len(), fo(&per));
    for y in (2000..2025).step_by(5) { let v = dstat(&one, rtbase::days_from_civil(y, 1, 1), rtbase::days_from_civil(y + 5, 1, 1)); writeln!(md, "| {y}~{} | {:+.4} ({}) |", y + 4, mean(&v), fo(&v)).unwrap(); }
    for (i, s) in ["SPY", "QQQ", "SOXL"].iter().enumerate() {
        let (t, o): (Vec<f64>, Vec<f64>) = { let u = &ss[i]; (u.iter().filter(|x| x.2).map(|x| x.1).collect(), u.iter().filter(|x| !x.2).map(|x| x.1).collect()) };
        writeln!(md, "| {s} 평균 bp TOM · 나머지 | {:+.1} · {:+.1} |", t.iter().sum::<f64>() / t.len() as f64 * 1e4, o.iter().sum::<f64>() / o.len() as f64 * 1e4).unwrap();
    }
    std::fs::write(format!("{}/tometf.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 호가 불균형 24h 평균 → 다음 24h (docs/prereg/bookdepth_24h_20261213.md)
///   rtresearch bd24 <m1t> <옛 parquet> <새 zip> <출력 폴더> [전진 끝 YYYY-MM-DD -- τ ≥ 2026-12-07 · τ+24h ≤ 끝 · 주 판정만 출력]
pub fn run_bd24(a: &[String]) {
    const MINUTE: i64 = 60_000;
    const DAY: i64 = 86_400_000;
    let (d0, d1) = (rtbase::days_from_civil(2024, 7, 23) * DAY, rtbase::days_from_civil(2026, 8, 23) * DAY);
    let fwd: Option<i64> = a.get(4).map(|e| { let w: Vec<i64> = e.split('-').map(|x| x.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) * DAY });
    let end = fwd.unwrap_or(END);
    // 행 = (τ, 날, x평균, z, y24, x스냅)
    type R = (i64, i64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT"] {
        let ts = bd_snaps(&a[1], &a[2], s).0;
        let cs: Vec<f64> = std::iter::once(0.0).chain(ts.iter().scan(0.0, |acc, x| { *acc += x.1; Some(*acc) })).collect();
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        let mut tau = d0;
        while tau + DAY <= end {
            let (i0, i1) = (ts.partition_point(|x| x.0 < tau - DAY), ts.partition_point(|x| x.0 <= tau - MINUTE));
            if i1 >= i0 + 200 {
                let x = (cs[i1] - cs[i0]) / (i1 - i0) as f64;
                let xs = if ts[i1 - 1].0 >= tau - 10 * MINUTE { ts[i1 - 1].1 } else { f64::NAN };
                let (z, y) = (lp(tau) - lp(tau - DAY), lp(tau + DAY) - lp(tau));
                if z.is_finite() && y.is_finite() { o.push((tau, tau.div_euclid(DAY), x, z, y, xs)) }
            }
            tau += HOUR;
        }
        eprintln!("{s}: 스냅숏 {} · 행 {}", ts.len(), o.len());
        rows.push(o);
    }
    let part = |lo: i64, hi: i64, xf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && xf(r).is_finite()).map(|r| (r.1, xf(r), r.3, r.4)).collect::<Vec<_>>())).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let raw = |lo: i64, hi: i64| -> f64 { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect::<Vec<_>>())).sum::<f64>() / 2.0 };
    let xa = |r: &R| r.2; let xs = |r: &R| r.5;
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    if fwd.is_some() {
        let mut rng = Rng(0xbd24_f_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(rtbase::days_from_civil(2026, 12, 7) * DAY, end, &xa), &[0, 1], 1.0, &mut rng);
        println!("# 호가 불균형 24h 전진 (τ 2026-12-07 ~ · τ+24h ≤ {})\n\n묶음 편 IC {e:+.4} · 단측 p {p:.4} · se {se:.4} · ETH · BTC {} · 앞/뒤 반 {h1:+.4} · {h2:+.4}", a[4], fm(&per));
        return;
    }
    let (des, dper) = pt(&part(0, d1, &xa));
    let mut md = format!("# 호가 불균형 24h → 다음 24h 결과 원표 (사전등록 docs/prereg/bookdepth_24h_20261213.md)\n\n## 설계 (~ 2026-08-22) · 편 IC(imb5 24h 평균, y24 | r24 과거)\n\n묶음 {des:+.4} · ETH · BTC {}\n\n", fm(&dper));
    if !(des > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0xbd24_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(d1, END, &xa), &[0, 1], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · ETH · BTC)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 스냅숏판 편 IC | {} | {} |", fm(&pt(&part(0, d1, &xs)).1), fm(&pt(&part(d1, END, &xs)).1)).unwrap();
    writeln!(md, "| 통제 없음(평균) | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, END)).unwrap();
    // 매매 어림: 00:00 UTC 부호 보유
    let trade = |lo: i64, hi: i64| -> String {
        rows.iter().map(|u| {
            let v: Vec<&R> = u.iter().filter(|r| r.0 >= lo && r.0 < hi && r.0 % DAY == 0).collect();
            let (mut net, mut lg, mut sh, mut nl, mut ns, mut prev) = (0.0, 0.0, 0.0, 0, 0, 0.0);
            for r in &v { let sg = r.2.signum(); net += sg * r.4 - if sg != prev { 0.001 } else { 0.0 }; prev = sg; if sg > 0.0 { lg += r.4; nl += 1 } else { sh -= r.4; ns += 1 } }
            format!("{:+.1}bp/날({}일) · 롱 {:+.1}({}) · 숏 {:+.1}({})", net / v.len() as f64 * 1e4, v.len(), lg / nl.max(1) as f64 * 1e4, nl, sh / ns.max(1) as f64 * 1e4, ns)
        }).collect::<Vec<_>>().join(" / ")
    };
    writeln!(md, "| 매일 부호 보유(비용 뒤) | {} | {} |", trade(0, d1), trade(d1, END)).unwrap();
    std::fs::write(format!("{}/bd24.md", a[3]), &md).unwrap();
    println!("{md}");
}

/// 호가 24h 30일 편차 부호 매매 (docs/prereg/bookdepth_24h_trade_20261213.md)
///   rtresearch bd24t <m1t> <옛 parquet> <새 zip> <출력 폴더>
pub fn run_bd24t(a: &[String]) {
    const MINUTE: i64 = 60_000;
    const DAY: i64 = 86_400_000;
    let (d0, d1) = (rtbase::days_from_civil(2024, 7, 23), rtbase::days_from_civil(2026, 8, 23));
    // 날 → 종목별 (순수익, 비용 전, 롱?, y)
    let mut per: Vec<BTreeMap<i64, (f64, f64, bool, f64)>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT"] {
        let ts = bd_snaps(&a[1], &a[2], s).0;
        let cs: Vec<f64> = std::iter::once(0.0).chain(ts.iter().scan(0.0, |acc, x| { *acc += x.1; Some(*acc) })).collect();
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut xs: BTreeMap<i64, f64> = BTreeMap::new();
        for dd in d0 - 40..END / DAY {
            let tau = dd * DAY;
            let (i0, i1) = (ts.partition_point(|x| x.0 < tau - DAY), ts.partition_point(|x| x.0 <= tau - MINUTE));
            if i1 >= i0 + 200 { xs.insert(dd, (cs[i1] - cs[i0]) / (i1 - i0) as f64); }
        }
        let mut o = BTreeMap::new();
        let mut prev = 0.0;
        for (&dd, &x) in xs.range(d0..) {
            let tau = dd * DAY;
            if tau + DAY > END { break }
            let p: Vec<f64> = xs.range(dd - 30..dd).map(|e| *e.1).collect();
            let y = lp(tau + DAY) - lp(tau);
            if p.len() < 25 || !y.is_finite() { prev = 0.0; continue }
            let sg = if x - p.iter().sum::<f64>() / p.len() as f64 >= 0.0 { 1.0 } else { -1.0 };
            let g = sg * y;
            o.insert(dd, (g - if sg != prev { 0.001 } else { 0.0 }, g, sg > 0.0, y));
            prev = sg;
        }
        eprintln!("{s}: 날 {} · 롱 비율 {:.2}", o.len(), o.values().filter(|v| v.2).count() as f64 / o.len() as f64);
        per.push(o);
    }
    let days = |lo: i64, hi: i64| -> Vec<i64> { per[0].keys().copied().filter(|d| *d >= lo && *d < hi && per[1].contains_key(d)).collect() };
    let avg = |ds: &[i64], f: &dyn Fn(&(f64, f64, bool, f64)) -> f64| -> Vec<f64> { ds.iter().map(|d| (f(&per[0][d]) + f(&per[1][d])) / 2.0 * 1e4).collect() };
    let mn = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let net = |v: &(f64, f64, bool, f64)| v.0; let gross = |v: &(f64, f64, bool, f64)| v.1; let lg = |v: &(f64, f64, bool, f64)| v.3 - 0.0;
    let boot = |v: &[f64], seed: u64| -> (f64, f64) { let mut rng = Rng(seed); let bs: Vec<f64> = (0..2000).map(|_| mn(&(0..v.len()).map(|_| v[rng.next(v.len())]).collect::<Vec<_>>())).collect(); let mu = mn(&bs); let se = (bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 1999.0).sqrt(); let lo = bs.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0; (se, (2.0 * lo.min(1.0 - lo)).min(1.0)) };
    let (dd_, cd) = (days(d0, d1), days(d1, END / DAY + 1));
    let dn = avg(&dd_, &net);
    let mut md = format!("# 호가 24h 편차 부호 매매 결과 원표 (사전등록 docs/prereg/bookdepth_24h_trade_20261213.md)\n\n## 관문 — 설계 (~ 2026-08-22 · {}일)\n\n날 평균 순수익 {:+.2}bp · 비용 전 {:+.2}bp · 롱만 {:+.2}bp\n\n", dd_.len(), mn(&dn), mn(&avg(&dd_, &gross)), mn(&avg(&dd_, &lg)));
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    if !(mn(&dn) > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let cn = avg(&cd, &net);
        let (se, p) = boot(&cn, 0xbd24_7_2026_1213);
        let mut rng = Rng(0xbd24_8_2026_1213);
        let rnd: Vec<f64> = (0..1000).map(|_| mn(&cd.iter().map(|d| { let s0 = if rng.next(2) == 0 { 1.0 } else { -1.0 }; let s1 = if rng.next(2) == 0 { 1.0 } else { -1.0 }; (s0 * per[0][d].3 + s1 * per[1][d].3) / 2.0 * 1e4 - 10.0 * 0.5 }).collect::<Vec<_>>())).collect();
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06 · {}일)\n\n| 날 평균 순수익 | 양측 p | se | 검정력(+10bp/날 심음) | 비용 전 | 롱만 | 숏만 | 무작위 부호 평균(뒤집힘 비용 ½ 어림) |\n|---|---|---|---|---|---|---|---|\n| {:+.2}bp | {p:.3} | {se:.2} | {:.0}% | {:+.2} | {:+.2} | {:+.2} | {:+.2} |\n", cd.len(), mn(&cn), phi(10.0 / se - 1.96) * 100.0, mn(&avg(&cd, &gross)), mn(&avg(&cd, &lg)), -mn(&avg(&cd, &lg)), mn(&rnd)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀) · 종목별 순수익 bp/날 · 롱 날 비율\n\n| 종목 | 설계 | 확인 |\n|---|---|---|\n";
    for (i, s) in ["ETH", "BTC"].iter().enumerate() {
        let f = |ds: &[i64]| -> String { let v: Vec<&(f64, f64, bool, f64)> = ds.iter().map(|d| &per[i][d]).collect(); format!("{:+.2} · 롱 {:.0}%", v.iter().map(|x| x.0).sum::<f64>() / v.len() as f64 * 1e4, v.iter().filter(|x| x.2).count() as f64 / v.len() as f64 * 100.0) };
        writeln!(md, "| {s} | {} | {} |", f(&dd_), f(&cd)).unwrap();
    }
    std::fs::write(format!("{}/bd24t.md", a[3]), &md).unwrap();
    println!("{md}");
}

/// 호가 불균형 24h → 다음 24h · USDC 호가 재현 (docs/prereg/bookdepth_24h_usdc_20261213.md)
///   rtresearch bd24u <m1t> <옛 parquet> <새 zip> <출력 폴더>
pub fn run_bd24u(a: &[String]) {
    const MINUTE: i64 = 60_000;
    const DAY: i64 = 86_400_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * DAY;
    let avg = |ts: &[(i64, f64)], cs: &[f64], tau: i64| -> f64 { let (i0, i1) = (ts.partition_point(|x| x.0 < tau - DAY), ts.partition_point(|x| x.0 <= tau - MINUTE)); if i1 >= i0 + 200 { (cs[i1] - cs[i0]) / (i1 - i0) as f64 } else { f64::NAN } };
    let csum = |ts: &[(i64, f64)]| -> Vec<f64> { std::iter::once(0.0).chain(ts.iter().scan(0.0, |acc, x| { *acc += x.1; Some(*acc) })).collect() };
    // 행 = (τ, 날, x_c, x_u, z, y)
    type R = (i64, i64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    for (s, c) in [("ETHUSDT", "ETHUSDC"), ("BTCUSDT", "BTCUSDC")] {
        let tu = bd_snaps(&a[1], &a[2], s).0; let tc = bd_snaps(&a[1], &a[2], c).0;
        let (cu, cc) = (csum(&tu), csum(&tc));
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        let mut tau = d(2024, 7, 23);
        while tau + DAY <= END {
            let xc = avg(&tc, &cc, tau);
            let (z, y) = (lp(tau) - lp(tau - DAY), lp(tau + DAY) - lp(tau));
            if xc.is_finite() && z.is_finite() && y.is_finite() { o.push((tau, tau.div_euclid(DAY), xc, avg(&tu, &cu, tau), z, y)) }
            tau += HOUR;
        }
        eprintln!("{c}: 스냅숏 {} · 행 {}", tc.len(), o.len());
        rows.push(o);
    }
    let p1 = |lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.1, r.2, r.4, r.5)).collect::<Vec<_>>())).collect() };
    let p2: Vec<Vec<(i64, f64, f64)>> = rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.3.is_finite()).map(|r| (r.1, r.2, r.3, r.5)).collect::<Vec<_>>())).collect();
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let mut rng = Rng(0xbd24_5dc_2026_1213);
    let (e1, q1, se1, per1, _, a1, b1) = pool_ic(&p1(0, END), &[0, 1], 1.0, &mut rng);
    let (e2, q2, se2, per2, _, a2, b2) = pool_ic(&p2, &[0, 1], 1.0, &mut rng);
    let pass = e1 > 0.0 && e2 > 0.0 && q1.min(q2) < 0.05 && q1.max(q2) < 0.10;
    let mut md = format!("# 호가 24h → 다음 24h · USDC 호가 재현 결과 원표 (사전등록 docs/prereg/bookdepth_24h_usdc_20261213.md)\n\n- 행 ETH·BTC {} · {} · P2 행 {} · {}\n\n## 주 판정 (2024-07-23 ~ 2026-12-06 · Holm 2) → {}\n\n| 판정 | 묶음 편 IC | 단측 p | se | 검정력(+.041) | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|---|\n", rows[0].len(), rows[1].len(), p2[0].len(), p2[1].len(), if pass { "통과" } else { "불통과" });
    writeln!(md, "| P1 · 지난 24h 통제 | {e1:+.4} | {q1:.4} | {se1:.4} | {:.0}% | {} | {a1:+.4} · {b1:+.4} |", phi(0.041 / se1 - 1.2816) * 100.0, fm(&per1)).unwrap();
    writeln!(md, "| P2 · USDT 장부 통제 | {e2:+.4} | {q2:.4} | {se2:.4} | {:.0}% | {} | {a2:+.4} · {b2:+.4} |", phi(0.041 / se2 - 1.2816) * 100.0, fm(&per2)).unwrap();
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 값 (묶음 · ETH · BTC) |\n|---|---|\n";
    for (lab, lo, hi) in [("2024H2", d(2024, 7, 23), d(2025, 1, 1)), ("2025", d(2025, 1, 1), d(2026, 1, 1)), ("2026", d(2026, 1, 1), END), ("확인 구간 08-23~", d(2026, 8, 23), END)] {
        let per: Vec<f64> = p1(lo, hi).iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect();
        writeln!(md, "| P1 {lab} | {:+.4} · {} |", (per[0] + per[1]) / 2.0, fm(&per)).unwrap();
    }
    let rc: Vec<f64> = rows.iter().map(|u| spear(&u.iter().filter(|r| r.3.is_finite()).map(|r| (r.2, r.3)).collect::<Vec<_>>())).collect();
    writeln!(md, "| x_c ↔ x_u 순위 상관 | {} |", fm(&rc)).unwrap();
    std::fs::write(format!("{}/bd24u.md", a[3]), &md).unwrap();
    println!("{md}");
}

/// 주식 본장 → 그날 밤 코인 (docs/prereg/stock_session_to_crypto_night_20261213.md)
///   rtresearch s2c <m1t> <etfd2> <출력 폴더>
pub fn run_s2c(a: &[String]) {
    let rd = |s: &str| -> Vec<(i64, f64)> { std::fs::read_to_string(format!("{}/{s}.tsv", a[1])).unwrap().lines().map(|l| { let f: Vec<&str> = l.split('\t').collect(); let w: Vec<i64> = f[0].split('-').map(|x| x.parse().unwrap()).collect(); (rtbase::days_from_civil(w[0], w[1], w[2]), (f[2].parse::<f64>().unwrap() / f[1].parse::<f64>().unwrap()).ln()) }).collect() };
    let (lo, hi) = (rtbase::days_from_civil(2024, 7, 23), rtbase::days_from_civil(2026, 12, 7));
    let (q, sp) = (rd("QQQ"), rd("SPY"));
    let spm: BTreeMap<i64, f64> = sp.iter().copied().collect();
    // 행 = (날, x QQQ, x SPY, z, y, 금요일?)
    let mut rows: Vec<Vec<(i64, f64, f64, f64, f64, bool)>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT"] {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        for w in q.windows(2) {
            let (d, d2) = (w[0].0, w[1].0);
            if d < lo || d2 > hi { continue }
            let (p0, p1, p2) = (lp(crate::optfree::et_ms(d, 9, 30)), lp(crate::optfree::et_ms(d, 16, 0)), lp(crate::optfree::et_ms(d2, 9, 30)));
            let (z, y) = (p1 - p0, p2 - p1);
            if z.is_finite() && y.is_finite() { o.push((d, w[0].1, spm.get(&d).copied().unwrap_or(f64::NAN), z, y, d2 - d >= 3)) }
        }
        eprintln!("{s}: 날 {}", o.len());
        rows.push(o);
    }
    type R = (i64, f64, f64, f64, f64, bool);
    let ps = |xf: &dyn Fn(&R) -> f64, keep: &dyn Fn(&R) -> bool| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| keep(r) && xf(r).is_finite()).map(|r| (r.0, xf(r), r.3, r.4)).collect::<Vec<_>>())).collect() };
    let raw = |xf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().map(|r| (r.0, xf(r), r.4)).collect()).collect() };
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let xq = |r: &R| r.1; let xs = |r: &R| r.2; let all = |_: &R| true;
    let (e, p, se, per, h1, h2, n) = day_pool(&ps(&xq, &all), 0x52c_2026_1213);
    let pass = p < 0.10 && per.iter().all(|x| *x > 0.0) && h1 > 0.0 && h2 > 0.0;
    let mut md = format!("# 주식 본장 → 그날 밤 코인 결과 원표 (사전등록 docs/prereg/stock_session_to_crypto_night_20261213.md)\n\n## 주 판정 (2024-07-23 ~ 2026-12-04 · 날 {n}) → {}\n\n| 묶음 편 IC | 단측 p | se | 검정력(+.10) | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n\n## 보조 (판정에 안 씀)\n\n| 판 | 묶음 · ETH · BTC |\n|---|---|\n", if pass { "통과" } else { "불통과" }, phi(0.10 / se - 1.2816) * 100.0, fm(&per));
    for (lab, v) in [("SPY 편 IC", day_pool(&ps(&xs, &all), 1).3), ("통제 없음(QQQ)", day_pool(&raw(&xq), 2).3), ("금요일 → 월요일만(QQQ 편)", day_pool(&ps(&xq, &|r: &R| r.5), 3).3)] {
        writeln!(md, "| {lab} | {:+.4} · {} |", (v[0] + v[1]) / 2.0, fm(&v)).unwrap();
    }
    for (i, s) in ["ETH", "BTC"].iter().enumerate() {
        let mut v: Vec<(f64, f64)> = rows[i].iter().map(|r| (r.1, r.4)).collect();
        v.sort_by(|x, y| x.0.total_cmp(&y.0));
        let k = v.len() / 5;
        let qs: Vec<String> = (0..5).map(|j| { let c = &v[j * k..if j == 4 { v.len() } else { (j + 1) * k }]; format!("{:+.1}", c.iter().map(|x| x.1).sum::<f64>() / c.len() as f64 * 1e4) }).collect();
        writeln!(md, "| {s} QQQ 5분위 평균 밤 수익 bp | {} |", qs.join(" · ")).unwrap();
    }
    std::fs::write(format!("{}/s2c.md", a[2]), &md).unwrap();
    println!("{md}");
}

/// HL − 바이낸스 펀딩 차이 → 다음 24h (docs/prereg/hl_binance_funding_spread_20261213.md)
///   rtresearch hlfs <fwd_mfe6 폴더(repro · hlfund · fund)> <출력 폴더>
pub fn run_hlfs(a: &[String]) {
    const MINUTE: i64 = 60_000;
    const DAY: i64 = 86_400_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * DAY;
    let d1 = d(2026, 8, 23);
    // 행 = (τ, 날, x 차이, z, y24, HL 단독, 바이낸스 단독, 프리미엄−바이낸스, y4)
    type R = (i64, i64, f64, f64, f64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    for (c, s) in [("ETH", "ETHUSDT"), ("BTC", "BTCUSDT")] {
        let hl: Vec<(i64, f64, f64)> = std::fs::read_to_string(format!("{}/hlfund/{c}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (w[0].parse().unwrap(), w[1].parse().unwrap(), w[2].parse().unwrap()) }).collect();
        let bf = crate::mfex::funding(&a[0], s);
        let m = M::load(&format!("{}/repro/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        let mut tau = d(2024, 7, 23);
        while tau + DAY <= END {
            let (h0, h1) = (hl.partition_point(|x| x.0 < tau - DAY), hl.partition_point(|x| x.0 <= tau - MINUTE));
            let (b0, b1) = (bf.partition_point(|x| x.0 < tau - DAY), bf.partition_point(|x| x.0 <= tau - MINUTE));
            if h1 >= h0 + 18 && b1 >= b0 + 2 {
                let hm = hl[h0..h1].iter().map(|x| x.1).sum::<f64>() / (h1 - h0) as f64;
                let pm = hl[h0..h1].iter().map(|x| x.2).sum::<f64>() / (h1 - h0) as f64;
                let bm = bf[b0..b1].iter().map(|x| x.1).sum::<f64>() / (b1 - b0) as f64 / 8.0;
                let (z, y, y4) = (lp(tau) - lp(tau - DAY), lp(tau + DAY) - lp(tau), lp(tau + 4 * HOUR) - lp(tau));
                if z.is_finite() && y.is_finite() { o.push((tau, tau.div_euclid(DAY), hm - bm, z, y, hm, bm, pm - bm, y4)) }
            }
            tau += HOUR;
        }
        eprintln!("{c}: HL {} · 바이낸스 {} · 행 {}", hl.len(), bf.len(), o.len());
        rows.push(o);
    }
    // 주장 < 0 → x 부호를 뒤집어 > 0 으로 판정
    let part = |lo: i64, hi: i64, xf: &dyn Fn(&R) -> f64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.1, -xf(r), r.3, yf(r))).collect::<Vec<_>>())).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect() };
    let fm = |v: &[f64]| format!("{:+.4} ({})", v.iter().sum::<f64>() / v.len() as f64, v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · "));
    let xd = |r: &R| r.2; let xh = |r: &R| r.5; let xb = |r: &R| r.6; let xp = |r: &R| r.7; let y24 = |r: &R| r.4; let y4 = |r: &R| r.8;
    let des = pt(&part(0, d1, &xd, &y24));
    let dm = (des[0] + des[1]) / 2.0;
    let mut md = format!("# HL − 바이낸스 펀딩 차이 → 다음 24h 결과 원표 (사전등록 docs/prereg/hl_binance_funding_spread_20261213.md)\n\n값은 모두 −IC(주장 방향 = 양수)\n\n## 설계 (~ 2026-08-22)\n\n묶음 · ETH · BTC {}\n\n", fm(&des));
    if !(dm > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x41f5_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(d1, END, &xd, &y24), &[0, 1], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 −IC | 단측 p | se | 검정력 설계 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {:+.4} · {:+.4} | {h1:+.4} · {h2:+.4} |\n", phi(dm / se - 1.2816) * 100.0, per[0], per[1]).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · −IC · 지난 24h 통제)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    for (lab, xf, yf) in [("HL 단독", &xh as &dyn Fn(&R) -> f64, &y24 as &dyn Fn(&R) -> f64), ("바이낸스 단독", &xb, &y24), ("HL 프리미엄 − 바이낸스", &xp, &y24), ("차이 → 4h", &xd, &y4)] {
        writeln!(md, "| {lab} | {} | {} |", fm(&pt(&part(0, d1, xf, yf))), fm(&pt(&part(d1, END, xf, yf)))).unwrap();
    }
    let xs: Vec<f64> = rows.iter().map(|u| { let mut v: Vec<f64> = u.iter().map(|r| r.2 * 1e6).collect(); v.sort_by(|a, b| a.total_cmp(b)); v[v.len() / 2] }).collect();
    writeln!(md, "| 차이 중앙값(시간당 ppm) | {:.2} · {:.2} | |", xs[0], xs[1]).unwrap();
    std::fs::write(format!("{}/hlfs.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 코인베이스 거래대금 비중 → 다음 24h (docs/prereg/coinbase_volume_share_20261213.md)
///   rtresearch cbshare <fwd_mfe6 폴더(repro · cbvol · spotkl)> <출력 폴더>
pub fn run_cbshare(a: &[String]) {
    const DAY: i64 = 86_400_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * DAY;
    let d1 = d(2026, 8, 23);
    // 행 = (τ, 날, x 편차, z, y, share 수준)
    type R = (i64, i64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    for (c, s) in [("ETH", "ETHUSDT"), ("BTC", "BTCUSDT")] {
        let cb: BTreeMap<i64, f64> = std::fs::read_to_string(format!("{}/cbvol/{c}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (w[0].parse::<i64>().unwrap() * 1000, w[1].parse::<f64>().unwrap() * w[2].parse::<f64>().unwrap()) }).collect();
        let mut bn: Vec<(i64, f64)> = vec![];
        for f in crate::mfex::files(&format!("{}/spotkl/{s}", a[0]), ".zip") {
            crate::mfex::zip_lines(&f, |l| { let v: Vec<&str> = l.split(',').collect(); if v.len() < 8 { return } let (Ok(mut t), Ok(q)) = (v[0].parse::<i64>(), v[7].parse::<f64>()) else { return }; if t > 100_000_000_000_000 { t /= 1000 } bn.push((t, q)) });
        }
        bn.sort_by_key(|x| x.0);
        let bc: Vec<f64> = std::iter::once(0.0).chain(bn.iter().scan(0.0, |acc, x| { *acc += x.1; Some(*acc) })).collect();
        let share = |tau: i64| -> f64 {
            let (mut cv, mut n) = (0.0, 0); for (_, v) in cb.range(tau - DAY..=tau - HOUR) { cv += v; n += 1 }
            let (i0, i1) = (bn.partition_point(|x| x.0 < tau - DAY), bn.partition_point(|x| x.0 < tau));
            if n >= 20 && i1 >= i0 + 1200 { cv / (cv + bc[i1] - bc[i0]) } else { f64::NAN }
        };
        let m = M::load(&format!("{}/repro/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut sh: BTreeMap<i64, f64> = BTreeMap::new();
        let mut tau = d(2024, 6, 15);
        while tau + DAY <= END { let v = share(tau); if v.is_finite() { sh.insert(tau, v); } tau += HOUR; }
        let mut o = vec![];
        for (&tau, &v) in sh.range(d(2024, 7, 23)..) {
            let p: Vec<f64> = (1..=30).filter_map(|k| sh.get(&(tau - k * DAY)).copied()).collect();
            let (z, y) = (lp(tau) - lp(tau - DAY), lp(tau + DAY) - lp(tau));
            if p.len() >= 25 && z.is_finite() && y.is_finite() { o.push((tau, tau.div_euclid(DAY), v - p.iter().sum::<f64>() / p.len() as f64, z, y, v)) }
        }
        eprintln!("{c}: CB 봉 {} · 바이낸스 분 {} · 행 {} · 비중 중앙 {:.3}", cb.len(), bn.len(), o.len(), { let mut q: Vec<f64> = o.iter().map(|r| r.5).collect(); q.sort_by(|a, b| a.total_cmp(b)); q[q.len() / 2] });
        rows.push(o);
    }
    let part = |lo: i64, hi: i64, xf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.1, xf(r), r.3, r.4)).collect::<Vec<_>>())).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect() };
    let fm = |v: &[f64]| format!("{:+.4} ({})", v.iter().sum::<f64>() / v.len() as f64, v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · "));
    let xd = |r: &R| r.2; let xl = |r: &R| r.5;
    let des = pt(&part(0, d1, &xd));
    let dm = (des[0] + des[1]) / 2.0;
    let mut md = format!("# 코인베이스 거래대금 비중 → 다음 24h 결과 원표 (사전등록 docs/prereg/coinbase_volume_share_20261213.md)\n\n## 설계 (~ 2026-08-22)\n\n묶음 (ETH · BTC) {}\n\n", fm(&des));
    if !(dm > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0xcb5_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(d1, END, &xd), &[0, 1], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {:+.4} · {:+.4} | {h1:+.4} · {h2:+.4} |\n", phi(dm / se - 1.2816) * 100.0, per[0], per[1]).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 수준(편 IC) | {} | {} |", fm(&pt(&part(0, d1, &xl))), fm(&pt(&part(d1, END, &xl)))).unwrap();
    let raw = |lo: i64, hi: i64| -> Vec<f64> { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect::<Vec<_>>())).collect() };
    let co = |lo: i64, hi: i64| -> Vec<f64> { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.3)).collect::<Vec<_>>())).collect() };
    writeln!(md, "| 통제 없음 | {} | {} |", fm(&raw(0, d1)), fm(&raw(d1, END))).unwrap();
    writeln!(md, "| x ↔ 지난 24h 수익 | {} | {} |", fm(&co(0, d1)), fm(&co(d1, END))).unwrap();
    std::fs::write(format!("{}/cbshare.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 지정가 60분 스캘핑 체결 모의(bdmk·bdmk2): 사건(τ, 방향) → (거래(날, 비용 전 bp, 후보 비용 bp), 시도 수)
/// maker=false 면 P0 시장가 진입(5bp)
fn mk_sim(m: &M, ev: &[(i64, f64)], maker: bool) -> (Vec<(i64, f64, f64)>, usize) {
    const MINUTE: i64 = 60_000;
    const DAY: i64 = 86_400_000;
    let (mut out, mut busy, mut tried) = (vec![], i64::MIN, 0);
    for &(tau, dr) in ev {
        if tau < busy { continue }
        let Some(k0) = m.at(tau) else { continue };
        if k0 + 75 >= m.n() { continue }
        tried += 1;
        // 진입: 메이커 = P0∓2bp 지정가 5분 관통 체결 · 시장가 = P0 즉시(5bp)
        let (lim, j, c_in) = if maker {
            let lim = m.c[k0] * (1.0 - dr * 2e-4);
            let Some(j) = (k0 + 1..=k0 + 5).find(|&j| m.real[j] && if dr > 0.0 { m.l[j] < lim } else { m.h[j] > lim }) else { busy = tau + 5 * MINUTE; continue };
            (lim, j, 0.0)
        } else { (m.c[k0], k0, 5.0) };
        let e = j + 60;
        let xl = m.c[e];
        let mk = (e + 1..=e + 5).any(|k| m.real[k] && if dr > 0.0 { m.h[k] > xl } else { m.l[k] < xl });
        let (xp, cost, ex) = if mk { (xl, 0.0, e + 5) } else { (m.c[e + 5], 5.0, e + 5) };
        out.push((tau.div_euclid(DAY), dr * (xp / lim - 1.0) * 1e4, cost + c_in));
        busy = m.t0 + (ex as i64 + 1) * MINUTE;
    }
    (out, tried)
}

/// 호가 ±1% 극단 → 지정가 60분 스캘핑 (docs/prereg/bookdepth_maker_scalp_60m_20261213.md)
///   rtresearch bdmk <m1t> <옛 parquet> <새 zip> <출력 폴더>
pub fn run_bdmk(a: &[String]) {
    const MINUTE: i64 = 60_000;
    const DAY: i64 = 86_400_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * DAY;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let mut per: Vec<(String, M, Vec<(i64, f64)>)> = vec![];
    for s in ["ETHUSDT", "BTCUSDT"] {
        let lv = bd_levels(&a[1], &a[2], s).0;
        let ts: Vec<(i64, f64)> = lv.iter().map(|(t, q)| (*t, (q[0] - q[5]) / (q[0] + q[5]))).filter(|x| x.1.is_finite()).collect();
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let mut xs: Vec<(i64, f64)> = vec![];
        let mut tau = d0 - 31 * DAY;
        while tau + 2 * HOUR <= END {
            let k = ts.partition_point(|x| x.0 <= tau - MINUTE);
            if k > 0 && ts[k - 1].0 >= tau - 10 * MINUTE { xs.push((tau, ts[k - 1].1)) }
            tau += 15 * MINUTE;
        }
        let mut ev = vec![];
        for i in 0..xs.len() {
            if xs[i].0 < d0 { continue }
            let lo = xs.partition_point(|x| x.0 < xs[i].0 - 30 * DAY);
            let w = &xs[lo..i];
            if w.len() < 2300 { continue }
            let q = w.iter().filter(|x| x.1 < xs[i].1).count() as f64 / w.len() as f64;
            if q >= 0.8 { ev.push((xs[i].0, 1.0)) } else if q <= 0.2 { ev.push((xs[i].0, -1.0)) }
        }
        eprintln!("{s}: 스냅숏 {} · 15분 표본 {} · 신호 {}", ts.len(), xs.len(), ev.len());
        per.push((s.to_string(), m, ev));
    }
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let boot = |tr: &[(i64, f64)], seed: u64| -> (f64, f64, f64) {
        let mut byd: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
        for &(dd, x) in tr { byd.entry(dd).or_default().push(x) }
        let ds: Vec<&Vec<f64>> = byd.values().collect();
        let mut rng = Rng(seed);
        let mut bs: Vec<f64> = (0..2000).map(|_| { let (mut s, mut n) = (0.0, 0usize); for _ in 0..ds.len() { let v = ds[rng.next(ds.len())]; s += v.iter().sum::<f64>(); n += v.len() } s / n.max(1) as f64 }).collect();
        bs.sort_by(|x, y| x.total_cmp(y));
        let mu = mean(&bs);
        ((bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 1999.0).sqrt(), bs[50], bs[1949])
    };
    let mut md = String::from("# 호가 ±1% 극단 → 지정가 60분 스캘핑 결과 원표 (사전등록 docs/prereg/bookdepth_maker_scalp_60m_20261213.md)\n\n## 종목 · 구간별 (bp/거래)\n\n| 종목 | 구간 | 시도 · 체결(체결률) | 비용 전 | 후보 순(메이커 0·시장가 5) | 엄격 순(10bp) | 청산 메이커 비율 | 롱만 · 숏만 비용 전 |\n|---|---|---|---|---|---|---|---|\n");
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let mut all_tr: Vec<(i64, f64, f64)> = vec![];
    let mut lens: Vec<[f64; 2]> = vec![];
    let mut stricts: Vec<f64> = vec![];
    let mut actual_len = 0.0; let mut n_all = 0usize;
    for (s, m, ev) in &per {
        let mut row = [0.0; 2];
        for (gi, (lab, lo, hi)) in [("설계", d0, d1), ("확인", d1, END), ("전체", d0, END)].iter().enumerate() {
            let evs: Vec<(i64, f64)> = ev.iter().copied().filter(|x| x.0 >= *lo && x.0 < *hi).collect();
            let (tr, tried) = mk_sim(m, &evs, true);
            let g: Vec<f64> = tr.iter().map(|x| x.1).collect();
            let ln: Vec<f64> = tr.iter().map(|x| x.1 - x.2).collect();
            let st: Vec<f64> = tr.iter().map(|x| x.1 - 10.0).collect();
            // 롱만·숏만: 같은 사건을 방향 고정으로
            let lg = mk_sim(m, &evs.iter().map(|x| (x.0, 1.0)).collect::<Vec<_>>(), true).0; let sh = mk_sim(m, &evs.iter().map(|x| (x.0, -1.0)).collect::<Vec<_>>(), true).0;
            writeln!(md, "| {s} | {lab} | {tried} · {} ({:.0}%) | {:+.2} | {:+.2} | {:+.2} | {:.0}% | {:+.2} · {:+.2} |", tr.len(), tr.len() as f64 / tried.max(1) as f64 * 100.0, mean(&g), mean(&ln), mean(&st), tr.iter().filter(|x| x.2 == 0.0).count() as f64 / tr.len().max(1) as f64 * 100.0, mean(&lg.iter().map(|x| x.1).collect::<Vec<_>>()), mean(&sh.iter().map(|x| x.1).collect::<Vec<_>>())).unwrap();
            if gi < 2 { row[gi] = mean(&ln) }
            if gi == 2 { stricts.push(mean(&st)); actual_len += ln.iter().sum::<f64>(); n_all += ln.len(); all_tr.extend(tr) }
        }
        lens.push(row);
    }
    // 엄격: 전 구간 두 종목 합친 순(10bp) 날 블록 양측 95%
    let st_tr: Vec<(i64, f64)> = all_tr.iter().map(|x| (x.0, x.1 - 10.0)).collect();
    let ln_tr: Vec<(i64, f64)> = all_tr.iter().map(|x| (x.0, x.1 - x.2)).collect();
    let (se_s, lo_s, hi_s) = boot(&st_tr, 0xb0d_2026_1213);
    let (se_l, lo_l, hi_l) = boot(&ln_tr, 0xb0e_2026_1213);
    let st_mean = mean(&st_tr.iter().map(|x| x.1).collect::<Vec<_>>());
    let conf_ok = lens.iter().all(|r| r[1] - 0.0 > -1e9);
    let _ = conf_ok;
    // 무작위 방향 대조(후보 비용, 전 구간 합친 평균)
    let actual = actual_len / n_all as f64;
    let mut rng = Rng(0xb0f_2026_1213);
    let mut below = 0;
    for _ in 0..1000 {
        let (mut s, mut n) = (0.0, 0usize);
        for (_, m, ev) in &per { let r: Vec<(i64, f64)> = ev.iter().map(|x| (x.0, if rng.next(2) == 0 { 1.0 } else { -1.0 })).collect(); let (tr, _) = mk_sim(m, &r, true); s += tr.iter().map(|x| x.1 - x.2).sum::<f64>(); n += tr.len() }
        if s / (n.max(1) as f64) < actual { below += 1 }
    }
    let strict_pass = st_mean > 0.0 && lo_s > 0.0 && stricts.iter().all(|x| *x > 0.0);
    let cand_pass = lens.iter().map(|r| r[0]).sum::<f64>() > 0.0 && lens.iter().map(|r| r[1]).sum::<f64>() > 0.0 && lens.iter().filter(|r| r[0] > 0.0 && r[1] > 0.0).count() >= 1 && below >= 500;
    writeln!(md, "\n## 판정\n\n| 등급 | 전 구간 평균 | 95% 구간 | se | 결과 |\n|---|---|---|---|---|\n| 엄격(10bp · 양측 95% · 두 종목 · 확인 >0) | {st_mean:+.2} | [{lo_s:+.2}, {hi_s:+.2}] | {se_s:.2} | {} |\n| 통과 후보(메이커 0 · 시장가 5 · 설계·확인 묶음 >0 · 종목 절반 · 무작위 분위 ≥50) | {actual:+.2} | [{lo_l:+.2}, {hi_l:+.2}] | {se_l:.2} | {} (무작위 방향 분위 {:.0}) |\n\n- 검정력(참 순 +2bp/거래, 엄격 양측): {:.0}%\n- 설계·확인 묶음 후보 순: 설계 {:+.2} · 확인 {:+.2} (종목 평균)", if strict_pass { "통과" } else { "불통과" }, if cand_pass { "통과" } else { "불통과" }, below as f64 / 10.0, phi(2.0 / se_s - 1.96) * 100.0, lens.iter().map(|r| r[0]).sum::<f64>() / 2.0, lens.iter().map(|r| r[1]).sum::<f64>() / 2.0).unwrap();
    std::fs::write(format!("{}/bdmk.md", a[3]), &md).unwrap();
    println!("{md}");
}

/// 두 장부 같은 쪽 ±1% 극단 10% → 지정가 60분 스캘핑 (docs/prereg/bookdepth_maker_scalp_agree_20261213.md)
///   rtresearch bdmk2 <m1t> <옛 parquet> <새 zip> <출력 폴더>
pub fn run_bdmk2(a: &[String]) {
    const MINUTE: i64 = 60_000;
    const DAY: i64 = 86_400_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * DAY;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 코인별 τ → 30일 순위 q
    let mut qs: Vec<BTreeMap<i64, f64>> = vec![];
    let mut ms: Vec<M> = vec![];
    for s in ["ETHUSDT", "BTCUSDT"] {
        let lv = bd_levels(&a[1], &a[2], s).0;
        let ts: Vec<(i64, f64)> = lv.iter().map(|(t, q)| (*t, (q[0] - q[5]) / (q[0] + q[5]))).filter(|x| x.1.is_finite()).collect();
        let mut xs: Vec<(i64, f64)> = vec![];
        let mut tau = d0 - 31 * DAY;
        while tau + 2 * HOUR <= END {
            let k = ts.partition_point(|x| x.0 <= tau - MINUTE);
            if k > 0 && ts[k - 1].0 >= tau - 10 * MINUTE { xs.push((tau, ts[k - 1].1)) }
            tau += 15 * MINUTE;
        }
        let mut q = BTreeMap::new();
        for i in 0..xs.len() {
            if xs[i].0 < d0 { continue }
            let lo = xs.partition_point(|x| x.0 < xs[i].0 - 30 * DAY);
            let w = &xs[lo..i];
            if w.len() >= 2300 { q.insert(xs[i].0, w.iter().filter(|x| x.1 < xs[i].1).count() as f64 / w.len() as f64); }
        }
        qs.push(q);
        ms.push(M::load(&format!("{}/m1t_{s}.txt", a[0])));
    }
    let evs: Vec<Vec<(i64, f64)>> = (0..2).map(|c| qs[c].iter().filter_map(|(t, &qc)| { let qo = *qs[1 - c].get(t)?; if qc >= 0.9 && qo >= 0.9 { Some((*t, 1.0)) } else if qc <= 0.1 && qo <= 0.1 { Some((*t, -1.0)) } else { None } }).collect()).collect();
    eprintln!("사건 ETH {} · BTC {}", evs[0].len(), evs[1].len());
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let boot = |tr: &[(i64, f64)], seed: u64| -> (f64, f64, f64) {
        let mut byd: BTreeMap<i64, Vec<f64>> = BTreeMap::new();
        for &(dd, x) in tr { byd.entry(dd).or_default().push(x) }
        let ds: Vec<&Vec<f64>> = byd.values().collect();
        let mut rng = Rng(seed);
        let mut bs: Vec<f64> = (0..2000).map(|_| { let (mut s, mut n) = (0.0, 0usize); for _ in 0..ds.len() { let v = ds[rng.next(ds.len())]; s += v.iter().sum::<f64>(); n += v.len() } s / n.max(1) as f64 }).collect();
        bs.sort_by(|x, y| x.total_cmp(y));
        let mu = mean(&bs);
        ((bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 1999.0).sqrt(), bs[50], bs[1949])
    };
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let mut md = String::from("# 두 장부 같은 쪽 극단 → 지정가 60분 스캘핑 결과 원표 (사전등록 docs/prereg/bookdepth_maker_scalp_agree_20261213.md)\n\n## 종목 · 구간별 (bp/거래)\n\n| 종목 | 구간 | 시도 · 체결 | 비용 전 | 후보 순 | 엄격 순 | 롱만 · 숏만 비용 전 | 보조: 시장가 진입 비용 전 · 후보 순 |\n|---|---|---|---|---|---|---|---|\n");
    let (mut lens, mut stricts, mut all_tr, mut gconf) = (vec![[0.0f64; 2]; 2], vec![0.0; 2], vec![], vec![0.0; 2]);
    for (c, s) in ["ETH", "BTC"].iter().enumerate() {
        for (gi, (lab, lo, hi)) in [("설계", d0, d1), ("확인", d1, END), ("전체", d0, END)].iter().enumerate() {
            let ev: Vec<(i64, f64)> = evs[c].iter().copied().filter(|x| x.0 >= *lo && x.0 < *hi).collect();
            let (tr, tried) = mk_sim(&ms[c], &ev, true);
            let tk = mk_sim(&ms[c], &ev, false).0;
            let lg = mk_sim(&ms[c], &ev.iter().map(|x| (x.0, 1.0)).collect::<Vec<_>>(), true).0; let sh = mk_sim(&ms[c], &ev.iter().map(|x| (x.0, -1.0)).collect::<Vec<_>>(), true).0;
            let f = |v: &[(i64, f64, f64)], k: f64| mean(&v.iter().map(|x| x.1 - k * x.2).collect::<Vec<_>>());
            writeln!(md, "| {s} | {lab} | {tried} · {} | {:+.2} | {:+.2} | {:+.2} | {:+.2} · {:+.2} | {:+.2} · {:+.2} |", tr.len(), f(&tr, 0.0), f(&tr, 1.0), f(&tr, 0.0) - 10.0, f(&lg, 0.0), f(&sh, 0.0), f(&tk, 0.0), f(&tk, 1.0)).unwrap();
            if gi == 1 { gconf[c] = f(&tr, 0.0) }
            if gi < 2 { lens[c][gi] = f(&tr, 1.0) } else { stricts[c] = f(&tr, 0.0) - 10.0; all_tr.extend(tr) }
        }
    }
    let st_tr: Vec<(i64, f64)> = all_tr.iter().map(|x| (x.0, x.1 - 10.0)).collect();
    let ln_tr: Vec<(i64, f64)> = all_tr.iter().map(|x| (x.0, x.1 - x.2)).collect();
    let (se_s, lo_s, hi_s) = boot(&st_tr, 0xb1d_2026_1213);
    let (se_l, lo_l, hi_l) = boot(&ln_tr, 0xb1e_2026_1213);
    let st_mean = mean(&st_tr.iter().map(|x| x.1).collect::<Vec<_>>());
    let actual = mean(&ln_tr.iter().map(|x| x.1).collect::<Vec<_>>());
    let mut rng = Rng(0xb1f_2026_1213);
    let mut below = 0;
    for _ in 0..1000 {
        let (mut s, mut n) = (0.0, 0usize);
        for c in 0..2 { let r: Vec<(i64, f64)> = evs[c].iter().map(|x| (x.0, if rng.next(2) == 0 { 1.0 } else { -1.0 })).collect(); let (tr, _) = mk_sim(&ms[c], &r, true); s += tr.iter().map(|x| x.1 - x.2).sum::<f64>(); n += tr.len() }
        if s / (n.max(1) as f64) < actual { below += 1 }
    }
    let (ds, cs) = ((lens[0][0] + lens[1][0]) / 2.0, (lens[0][1] + lens[1][1]) / 2.0);
    let strict_pass = st_mean > 0.0 && lo_s > 0.0 && stricts.iter().all(|x| *x > 0.0) && (gconf[0] + gconf[1]) / 2.0 - 10.0 > 0.0;
    let cand_pass = ds > 0.0 && cs > 0.0 && lens.iter().filter(|r| r[0] > 0.0 && r[1] > 0.0).count() >= 1 && below >= 500;
    writeln!(md, "\n## 판정\n\n| 등급 | 전 구간 평균 | 95% 구간 | se | 결과 |\n|---|---|---|---|---|\n| 엄격 | {st_mean:+.2} | [{lo_s:+.2}, {hi_s:+.2}] | {se_s:.2} | {} |\n| 통과 후보 | {actual:+.2} | [{lo_l:+.2}, {hi_l:+.2}] | {se_l:.2} | {} (무작위 방향 분위 {:.0} · 설계 {ds:+.2} · 확인 {cs:+.2}) |\n\n- 검정력(참 +2bp/거래, 엄격 양측): {:.0}%", if strict_pass { "통과" } else { "불통과" }, if cand_pass { "통과" } else { "불통과" }, below as f64 / 10.0, phi(2.0 / se_s - 1.96) * 100.0).unwrap();
    std::fs::write(format!("{}/bdmk2.md", a[3]), &md).unwrap();
    println!("{md}");
}

/// 일 단위 신호 3개 합성 → 매일 24h 보유 (docs/prereg/composite_daily_trade_20261213.md)
///   rtresearch combo <m1t> <옛 parquet> <새 zip> <출력 폴더> [전진 끝 YYYY-MM-DD]
pub fn run_combo(a: &[String]) {
    const MINUTE: i64 = 60_000;
    const DAY: i64 = 86_400_000;
    let (d0, d1) = (rtbase::days_from_civil(2024, 7, 23), rtbase::days_from_civil(2026, 8, 23));
    // 선택 a[4] = 끝 YYYY-MM-DD → 전진 판정(τ 2026-12-07 ~ · τ+24h ≤ 끝 · 판정 표만 · 파일 안 씀)
    let fwd: Option<i64> = a.get(4).map(|x| { let w: Vec<i64> = x.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) * DAY });
    let (start, endms) = fwd.map_or((d0, END), |e| (rtbase::days_from_civil(2026, 12, 7), e));
    let dend = endms / DAY;
    let csum = |ts: &[(i64, f64)]| -> Vec<f64> { std::iter::once(0.0).chain(ts.iter().scan(0.0, |acc, x| { *acc += x.1; Some(*acc) })).collect() };
    // 날 → (점수, 재료 3개 순위, y, P0 분 인덱스)
    type Dd = (f64, [f64; 3], f64, usize);
    let mut per: Vec<(M, BTreeMap<i64, Dd>)> = vec![];
    for (s, c) in [("ETHUSDT", "ETHUSDC"), ("BTCUSDT", "BTCUSDC")] {
        let tu = bd_snaps(&a[1], &a[2], s).0; let tc = bd_snaps(&a[1], &a[2], c).0;
        let (cu, cc) = (csum(&tu), csum(&tc));
        let avg = |ts: &[(i64, f64)], cs: &[f64], tau: i64| -> f64 { let (i0, i1) = (ts.partition_point(|x| x.0 < tau - DAY), ts.partition_point(|x| x.0 <= tau - MINUTE)); if i1 >= i0 + 200 { (cs[i1] - cs[i0]) / (i1 - i0) as f64 } else { f64::NAN } };
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        // 시간봉: 끝 시각 → (|수익|, 대금)
        let h0 = (start - 70) * DAY;
        let nh = ((endms - h0) / HOUR) as usize;
        let hc: Vec<f64> = (0..=nh).map(|k| m.at(h0 + k as i64 * HOUR).map_or(f64::NAN, |i| m.c[i])).collect();
        let hq: Vec<f64> = (0..=nh).map(|k| { let Some(i) = m.at(h0 + k as i64 * HOUR) else { return f64::NAN }; if i < 59 { return f64::NAN } (i - 59..=i).map(|j| m.v[j] * m.c[j]).sum() }).collect();
        let lil: Vec<f64> = (0..=nh).map(|k| { if k < 24 { return f64::NAN } let (mut r, mut q) = (0.0, 0.0); for j in k - 23..=k { r += (hc[j] / hc[j - 1]).ln().abs(); q += hq[j] } let v = (r / q).ln(); if v.is_finite() { v } else { f64::NAN } }).collect();
        let illiq = |tau: i64| -> f64 { let k = ((tau - h0) / HOUR) as usize; if k < 720 || k > nh { return f64::NAN } let w: Vec<f64> = lil[k - 720..k].iter().copied().filter(|x| x.is_finite()).collect(); if w.len() < 576 || !lil[k].is_finite() { f64::NAN } else { lil[k] - w.iter().sum::<f64>() / w.len() as f64 } };
        let mut raw: BTreeMap<i64, [f64; 3]> = BTreeMap::new();
        for dd in start - 35..dend { let tau = dd * DAY; raw.insert(dd, [avg(&tu, &cu, tau), avg(&tc, &cc, tau), illiq(tau)]); }
        let mut o = BTreeMap::new();
        for (&dd, v) in raw.range(start..) {
            let tau = dd * DAY;
            if tau + DAY > endms { break }
            let mut r = [f64::NAN; 3];
            for f in 0..3 { let p: Vec<f64> = raw.range(dd - 30..dd).map(|e| e.1[f]).filter(|x| x.is_finite()).collect(); if p.len() >= 25 && v[f].is_finite() { r[f] = p.iter().filter(|&&x| x < v[f]).count() as f64 / p.len() as f64 - 0.5 } }
            let (Some(i0), Some(i1)) = (m.at(tau), m.at(tau + DAY)) else { continue };
            if r.iter().all(|x| x.is_finite()) { o.insert(dd, ((r[0] + r[1] + r[2]) / 3.0, r, (m.c[i1] / m.c[i0]).ln(), i0)); }
        }
        eprintln!("{s}: 날 {} · 롱 비율 {:.2}", o.len(), o.values().filter(|x| x.0 >= 0.0).count() as f64 / o.len() as f64);
        per.push((m, o));
    }
    // 매매 모의: 부호 계열 → 날 → (엄격 bp, 후보 bp)
    let trade = |m: &M, o: &BTreeMap<i64, Dd>, sg: &dyn Fn(i64, &Dd) -> f64| -> BTreeMap<i64, (f64, f64)> {
        let (mut out, mut prev, mut pd) = (BTreeMap::new(), 0.0, i64::MIN);
        for (&dd, x) in o {
            if dd != pd + 1 { prev = 0.0 }
            let s = sg(dd, x);
            let (p0, p1) = (m.c[x.3], m.c[x.3] * x.2.exp());
            let g = s * (p1 / p0 - 1.0) * 1e4;
            let (st, ln) = if s != prev {
                let fill = (x.3 + 1..=x.3 + 30).any(|j| m.real[j] && if s > 0.0 { m.l[j] < p0 } else { m.h[j] > p0 });
                (g - 10.0, if fill { g } else { s * (p1 / m.c[x.3 + 30] - 1.0) * 1e4 - 10.0 })
            } else { (g, g) };
            out.insert(dd, (st, ln));
            prev = s; pd = dd;
        }
        out
    };
    let sgn = |_: i64, x: &Dd| if x.0 >= 0.0 { 1.0 } else { -1.0 };
    let tr: Vec<BTreeMap<i64, (f64, f64)>> = per.iter().map(|(m, o)| trade(m, o, &sgn)).collect();
    if fwd.is_some() {
        let ds: Vec<i64> = tr[0].keys().copied().filter(|d| tr[1].contains_key(d)).collect();
        let mn = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let st: Vec<f64> = ds.iter().map(|d| (tr[0][d].0 + tr[1][d].0) / 2.0).collect();
        let ln: Vec<f64> = ds.iter().map(|d| (tr[0][d].1 + tr[1][d].1) / 2.0).collect();
        let parts: Vec<Vec<(i64, f64, f64)>> = per.iter().map(|(_, o)| o.iter().map(|(d, x)| (*d, x.0, x.2)).collect()).collect();
        let (e, p, se, ic, _, _, n) = day_pool(&parts, 0xc0d_2026_1213);
        println!("# 합성 전진 (τ 2026-12-07 ~ · 끝 {})\n\n날 {} · 후보 순 {:+.2}bp/날 · 엄격 순 {:+.2}bp/날 · 묶음 IC {e:+.4} (단측 p {p:.4} · se {se:.4} · ETH {:+.4} · BTC {:+.4} · 날 {n})", a[4], ds.len(), mn(&ln), mn(&st), ic[0], ic[1]);
        return;
    }
    let days = |lo: i64, hi: i64| -> Vec<i64> { tr[0].keys().copied().filter(|d| *d >= lo && *d < hi && tr[1].contains_key(d)).collect() };
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let pool = |t: &[BTreeMap<i64, (f64, f64)>], ds: &[i64], k: usize| -> Vec<f64> { ds.iter().map(|d| { let f = |x: &(f64, f64)| if k == 0 { x.0 } else { x.1 }; (f(&t[0][d]) + f(&t[1][d])) / 2.0 }).collect() };
    let (dd_, cd, ad) = (days(d0, d1), days(d1, dend + 1), days(d0, dend + 1));
    let boot = |v: &[f64], seed: u64| -> (f64, f64, f64) { let mut rng = Rng(seed); let mut bs: Vec<f64> = (0..2000).map(|_| mean(&(0..v.len()).map(|_| v[rng.next(v.len())]).collect::<Vec<_>>())).collect(); bs.sort_by(|x, y| x.total_cmp(y)); let mu = mean(&bs); ((bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 1999.0).sqrt(), bs[50], bs[1949]) };
    let st_all = pool(&tr, &ad, 0);
    let (se, lo, hi) = boot(&st_all, 0xc0b_2026_1213);
    let coin = |c: usize, ds: &[i64], k: usize| -> f64 { mean(&ds.iter().map(|d| if k == 0 { tr[c][d].0 } else { tr[c][d].1 }).collect::<Vec<_>>()) };
    let (ld, lc) = (mean(&pool(&tr, &dd_, 1)), mean(&pool(&tr, &cd, 1)));
    let actual = mean(&pool(&tr, &ad, 1));
    let mut rng = Rng(0xc0c_2026_1213);
    let mut below = 0;
    for _ in 0..1000 {
        let rs: Vec<BTreeMap<i64, f64>> = per.iter().map(|(_, o)| o.keys().map(|d| (*d, if rng.next(2) == 0 { 1.0 } else { -1.0 })).collect()).collect();
        let rt: Vec<BTreeMap<i64, (f64, f64)>> = per.iter().zip(&rs).map(|((m, o), r)| trade(m, o, &|d, _| r[&d])).collect();
        if mean(&pool(&rt, &ad, 1)) < actual { below += 1 }
    }
    let strict_pass = mean(&st_all) > 0.0 && lo > 0.0 && coin(0, &ad, 0) > 0.0 && coin(1, &ad, 0) > 0.0 && mean(&pool(&tr, &cd, 0)) > 0.0;
    let cand_pass = ld > 0.0 && lc > 0.0 && (0..2).any(|c| coin(c, &dd_, 1) > 0.0 && coin(c, &cd, 1) > 0.0) && below >= 500;
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let mut md = format!("# 일 단위 신호 3개 합성 → 매일 24h 보유 결과 원표 (사전등록 docs/prereg/composite_daily_trade_20261213.md)\n\n## 판정 (bp/날 · 두 종목 평균 · 날 {})\n\n| 등급 | 설계 | 확인 | 전 구간 | 95% 구간 | 결과 |\n|---|---|---|---|---|---|\n", ad.len());
    writeln!(md, "| 엄격(뒤집을 때 10bp) | {:+.2} | {:+.2} | {:+.2} | [{lo:+.2}, {hi:+.2}] (se {se:.2}) | {} |", mean(&pool(&tr, &dd_, 0)), mean(&pool(&tr, &cd, 0)), mean(&st_all), if strict_pass { "통과" } else { "불통과" }).unwrap();
    writeln!(md, "| 통과 후보(P0 지정가 30분 · 미체결 10bp) | {ld:+.2} | {lc:+.2} | {actual:+.2} | 무작위 부호 분위 {:.0} | {} |\n\n- 검정력(참 +10bp/날, 엄격 양측): {:.0}%\n", below as f64 / 10.0, if cand_pass { "통과" } else { "불통과" }, phi(10.0 / se - 1.96) * 100.0).unwrap();
    md += "## 종목별 (엄격 · 후보, bp/날)\n\n| 종목 | 설계 | 확인 |\n|---|---|---|\n";
    for (c, s) in ["ETH", "BTC"].iter().enumerate() { writeln!(md, "| {s} | {:+.2} · {:+.2} | {:+.2} · {:+.2} |", coin(c, &dd_, 0), coin(c, &dd_, 1), coin(c, &cd, 0), coin(c, &cd, 1)).unwrap(); }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    let gross = |f: &dyn Fn(&Dd) -> f64, lo: i64, hi: i64| -> f64 { mean(&per.iter().flat_map(|(_, o)| o.range(lo..hi).map(|(_, x)| f(x).signum() * x.2 * 1e4).collect::<Vec<_>>()).collect::<Vec<_>>()) };
    for (lab, k) in [("A USDT 장부", 0usize), ("B USDC 장부", 1), ("C 아미후드", 2)] { writeln!(md, "| {lab} 부호 비용 전 bp/날 | {:+.2} | {:+.2} |", gross(&|x: &Dd| x.1[k], d0, d1), gross(&|x: &Dd| x.1[k], d1, dend + 1)).unwrap(); }
    writeln!(md, "| 합성 부호 비용 전 bp/날 | {:+.2} | {:+.2} |", gross(&|x: &Dd| x.0, d0, d1), gross(&|x: &Dd| x.0, d1, dend + 1)).unwrap();
    let ic = |lo: i64, hi: i64| -> String { per.iter().map(|(_, o)| format!("{:+.4}", spear(&o.range(lo..hi).map(|(_, x)| (x.0, x.2)).collect::<Vec<_>>()))).collect::<Vec<_>>().join(" · ") };
    writeln!(md, "| 합성 점수 IC (ETH · BTC) | {} | {} |", ic(d0, d1), ic(d1, dend + 1)).unwrap();
    std::fs::write(format!("{}/combo.md", a[3]), &md).unwrap();
    println!("{md}");
}

/// 미국 개장 1시간 코인 하락 (docs/prereg/us_open_crypto_dump_20261213.md)
///   rtresearch usopen <m1t> <etfd2> <출력 폴더> [전진 끝 YYYY-MM-DD]
pub fn run_usopen(a: &[String]) {
    let days: Vec<i64> = std::fs::read_to_string(format!("{}/QQQ.tsv", a[1])).unwrap().lines().map(|l| { let w: Vec<i64> = l.split('\t').next().unwrap().split('-').map(|x| x.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) }).collect();
    // 선택 a[3] = 끝 YYYY-MM-DD → 전진 판정(거래일 2026-12-07 ~ 끝 · 판정 줄만 · 파일 안 씀)
    let fwd: Option<i64> = a.get(3).map(|x| { let w: Vec<i64> = x.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) });
    let (d0, d1, d2) = match fwd { Some(e) => (rtbase::days_from_civil(2026, 12, 7), e + 1, e + 1), None => (rtbase::days_from_civil(2024, 7, 23), rtbase::days_from_civil(2026, 8, 22), rtbase::days_from_civil(2026, 12, 5)) };
    let et = |d: i64, h: i64, m: i64| crate::optfree::et_ms(d, h, m);
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let syms = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    let ms: Vec<M> = syms.iter().map(|s| M::load(&format!("{}/m1t_{s}.txt", a[0]))).collect();
    // 칸: (이름, 시작 h,m, 끝 h,m, 다음 날?)
    let slots: [(&str, i64, i64, i64, i64); 8] = [("09:30–10:30", 9, 30, 10, 30), ("10:30–11:30", 10, 30, 11, 30), ("11:30–12:30", 11, 30, 12, 30), ("12:30–13:30", 12, 30, 13, 30), ("13:30–14:30", 13, 30, 14, 30), ("14:30–15:30", 14, 30, 15, 30), ("15:30–16:00", 15, 30, 16, 0), ("16:00→다음 09:30", 16, 0, 9, 30)];
    let ret = |m: &M, d: i64, k: usize, nd: i64| -> f64 { let (h0, m0, h1, m1) = (slots[k].1, slots[k].2, slots[k].3, slots[k].4); let t1 = if k == 7 { et(nd, h1, m1) } else { et(d, h1, m1) }; match (m.at(et(d, h0, m0)), m.at(t1)) { (Some(i), Some(j)) if m.real[i] && m.real[j] => (m.c[j] / m.c[i]).ln() * 1e4, _ => f64::NAN } };
    let ser = |si: usize, k: usize, lo: i64, hi: i64| -> Vec<(i64, f64)> { days.windows(2).filter(|w| w[0] >= lo && w[0] < hi && w[0] >= crate::zzentry::t0_of(syms[si]) / 86_400_000).map(|w| (w[0], ret(&ms[si], w[0], k, w[1]))).filter(|x| x.1.is_finite()).collect() };
    let dmean = |lo: i64, hi: i64, k: usize| -> (f64, Vec<f64>) { let per: Vec<f64> = (0..2).map(|si| mean(&ser(si, k, lo, hi).iter().map(|x| x.1).collect::<Vec<_>>())).collect(); ((per[0] + per[1]) / 2.0, per) };
    if fwd.is_some() {
        let mut out = String::new();
        for si in 0..2 {
            let v: Vec<f64> = ser(si, 0, d0, d2).iter().map(|x| x.1).collect();
            let mut rng = Rng(0x05_0b_2026_1213 + si as u64);
            let bs: Vec<f64> = (0..2000).map(|_| mean(&(0..v.len()).map(|_| v[rng.next(v.len())]).collect::<Vec<_>>())).collect();
            let m = &ms[si];
            let cand: Vec<f64> = days.iter().filter(|d| **d >= d0 && **d < d2).filter_map(|&d| { let k0 = m.at(et(d, 9, 30))?; let k1 = m.at(et(d, 10, 30))?; let p0 = m.c[k0]; (k0 + 1..=k0 + 5).find(|&j| m.real[j] && m.h[j] > p0)?; let x = m.c[k1]; let mk = (k1 + 1..=k1 + 5).any(|j| m.real[j] && m.l[j] < x); Some(-((if mk { x } else { m.c[k1 + 5] }) / p0 - 1.0) * 1e4 - if mk { 0.0 } else { 5.0 }) }).collect();
            out += &format!("{} 날 {} · 개장 1시간 평균 {:+.2}bp · 단측 p(<0) {:.4} · 숏 후보 순 {:+.2}bp/거래({}건)\n", syms[si], v.len(), mean(&v), bs.iter().filter(|&&x| x >= 0.0).count() as f64 / 2000.0, mean(&cand), cand.len());
        }
        println!("# 미국 개장 1시간 전진 (거래일 2026-12-07 ~ {})\n\n{out}", a[3]);
        return;
    }
    let (des, dper) = dmean(d0, d1, 0);
    let mut md = format!("# 미국 개장 1시간 코인 결과 원표 (사전등록 docs/prereg/us_open_crypto_dump_20261213.md)\n\n## 설계 (~ 2026-08-21) · 09:30→10:30 평균 bp\n\n묶음 {des:+.2} · ETH {:+.2} · BTC {:+.2}\n\n", dper[0], dper[1]);
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    if !(des < 0.0) { md += "설계 ≥ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        // 날 재표집: 두 종목 같은 날 평균
        let (e0, e1) = (ser(0, 0, d1, d2), ser(1, 0, d1, d2));
        let mb: BTreeMap<i64, f64> = e1.iter().copied().collect();
        let v: Vec<(i64, f64)> = e0.iter().filter_map(|x| mb.get(&x.0).map(|b| (x.0, (x.1 + b) / 2.0))).collect();
        let vv: Vec<f64> = v.iter().map(|x| x.1).collect();
        let mut rng = Rng(0x05_09_2026_1213);
        let bs: Vec<f64> = (0..2000).map(|_| mean(&(0..vv.len()).map(|_| vv[rng.next(vv.len())]).collect::<Vec<_>>())).collect();
        let mu = mean(&bs); let se = (bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 1999.0).sqrt();
        let p = bs.iter().filter(|&&x| x >= 0.0).count() as f64 / 2000.0;
        let h = vv.len() / 2;
        writeln!(md, "## 주 판정 — 확인 (2026-08-24 ~ 12-04 · {}일)\n\n| 묶음 평균 bp | 단측 p | se | 검정력(설계 크기) | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {:+.2} | {p:.4} | {se:.2} | {:.0}% | {:+.2} · {:+.2} | {:+.2} · {:+.2} |\n", vv.len(), mean(&vv), phi(des.abs() / se - 1.2816) * 100.0, mean(&e0.iter().map(|x| x.1).collect::<Vec<_>>()), mean(&e1.iter().map(|x| x.1).collect::<Vec<_>>()), mean(&vv[..h]), mean(&vv[h..])).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀) · 칸별 평균 bp (설계 / 확인)\n\n| 칸 | ETH | BTC | SOXL | QQQ | SPY |\n|---|---|---|---|---|---|\n";
    for k in 0..8 {
        let cells: Vec<String> = (0..5).map(|si| format!("{:+.1} / {:+.1}", mean(&ser(si, k, d0, d1).iter().map(|x| x.1).collect::<Vec<_>>()), mean(&ser(si, k, d1, d2).iter().map(|x| x.1).collect::<Vec<_>>()))).collect();
        writeln!(md, "| {} | {} |", slots[k].0, cells.join(" | ")).unwrap();
    }
    md += "\n| 요일(개장 1시간, 전 구간) | ETH | BTC |\n|---|---|---|\n";
    for (wd, nm) in ["목", "금", "토", "일", "월", "화", "수"].iter().enumerate() {
        if *nm == "토" || *nm == "일" { continue }
        let f = |si: usize| mean(&ser(si, 0, d0, d2).iter().filter(|x| (x.0.rem_euclid(7)) as usize == wd).map(|x| x.1).collect::<Vec<_>>());
        writeln!(md, "| {nm} | {:+.1} | {:+.1} |", f(0), f(1)).unwrap();
    }
    // 매매 어림: 09:30 숏 → 10:30
    md += "\n## 매매 어림 (보조 · 숏 09:30→10:30 · bp/거래)\n\n| 종목 | 구간 | 비용 전 | 엄격(10bp) | 후보(지정가 관통·미체결 시 생략/시장가) | 체결 수 | 무작위 방향 분위(후보) |\n|---|---|---|---|---|---|---|\n";
    for si in 0..2 {
        let m = &ms[si];
        for (lab, lo, hi) in [("설계", d0, d1), ("확인", d1, d2)] {
            let sim = |dr: &dyn Fn(i64) -> f64| -> Vec<f64> {
                days.iter().filter(|d| **d >= lo && **d < hi).filter_map(|&d| {
                    let s = dr(d);
                    let k0 = m.at(et(d, 9, 30))?; let k1 = m.at(et(d, 10, 30))?;
                    let p0 = m.c[k0];
                    (k0 + 1..=k0 + 5).find(|&j| m.real[j] && if s < 0.0 { m.h[j] > p0 } else { m.l[j] < p0 })?;
                    let x = m.c[k1];
                    let mk = (k1 + 1..=k1 + 5).any(|j| m.real[j] && if s < 0.0 { m.l[j] < x } else { m.h[j] > x });
                    let xp = if mk { x } else { m.c[k1 + 5] };
                    Some(s * (xp / p0 - 1.0) * 1e4 - if mk { 0.0 } else { 5.0 })
                }).collect()
            };
            let g: Vec<f64> = days.iter().filter(|d| **d >= lo && **d < hi).map(|&d| -ret(m, d, 0, d)).filter(|x| x.is_finite()).collect();
            let cand = sim(&|_| -1.0);
            let mut rng = Rng(0x05_0a_2026_1213 + si as u64);
            let rnd: Vec<f64> = (0..300).map(|_| { let sg: BTreeMap<i64, f64> = days.iter().map(|d| (*d, if rng.next(2) == 0 { 1.0 } else { -1.0 })).collect(); mean(&sim(&|d| sg[&d])) }).collect();
            let q = rnd.iter().filter(|&&x| x < mean(&cand)).count() as f64 / 3.0;
            writeln!(md, "| {} | {lab} | {:+.2} | {:+.2} | {:+.2} | {} | {q:.0} |", syms[si], mean(&g), mean(&g) - 10.0, mean(&cand), cand.len()).unwrap();
        }
    }
    std::fs::write(format!("{}/usopen.md", a[2]), &md).unwrap();
    println!("{md}");
}

/// 현물 ETF 일별 순유입 → 다음 24h (docs/prereg/etf_flow_next_day_20261213.md)
///   rtresearch etfflow <fwd_mfe6 폴더(repro · etfflow_raw)> <출력 폴더> [전진 끝 YYYY-MM-DD]
pub fn run_etfflow(a: &[String]) {
    const DAY: i64 = 86_400_000;
    let d1 = rtbase::days_from_civil(2026, 8, 23) * DAY;
    // 선택 a[2] = 끝 YYYY-MM-DD → 전진 판정(τ 2026-12-07 ~ · τ+24h ≤ 끝 · 판정 줄만 · 파일 안 씀)
    let fwd: Option<i64> = a.get(2).map(|x| { let w: Vec<i64> = x.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) * DAY });
    let endms = fwd.unwrap_or(END);
    let et = |d: i64, h: i64, m: i64| crate::optfree::et_ms(d, h, m);
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    // 행 = (τ, 날, x, z, y, 흐름 날 수익)
    type R = (i64, i64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    let mut ms: Vec<M> = vec![];
    for (c, s) in [("ETH", "ETHUSDT"), ("BTC", "BTCUSDT")] {
        let fl: Vec<(i64, f64)> = std::fs::read_to_string(format!("{}/etfflow_raw/{c}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); let d: Vec<i64> = w[0].split('-').map(|v| v.parse().unwrap()).collect(); (rtbase::days_from_civil(d[0], d[1], d[2]), w[1].parse().unwrap()) }).collect();
        let m = M::load(&format!("{}/repro/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let mut o = vec![];
        for k in 20..fl.len() - 1 {
            let w: Vec<f64> = fl[k - 20..k].iter().map(|x| x.1.abs()).collect();
            let sc = mean(&w);
            if !(sc > 0.0) { continue }
            let tau = et(fl[k + 1].0, 9, 30);
            if tau + DAY > endms { break }
            let (z, y, r) = (lp(tau) - lp(tau - DAY), lp(tau + DAY) - lp(tau), lp(et(fl[k].0, 16, 0)) - lp(et(fl[k - 1].0, 16, 0)));
            if z.is_finite() && y.is_finite() { o.push((tau, tau.div_euclid(DAY), fl[k].1 / sc, z, y, r)) }
        }
        eprintln!("{c}: 흐름 {} · 행 {}", fl.len(), o.len());
        rows.push(o); ms.push(m);
    }
    let part = |lo: i64, hi: i64, ctl: bool| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.1, r.2, if ctl { r.3 } else { 0.0 }, r.4)).collect::<Vec<_>>())).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect() };
    let fm = |v: &[f64]| format!("{:+.4} ({})", mean(v), v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · "));
    if fwd.is_some() {
        let f0 = rtbase::days_from_civil(2026, 12, 7) * DAY;
        let (e, p, se, per, _, _, n) = day_pool(&part(f0, endms, true), 0xe82_2026_1213);
        let mut out = format!("# ETF 순유입 전진 (τ 2026-12-07 ~ · 끝 {})\n\n묶음 편 IC {e:+.4} (단측 p {p:.4} · se {se:.4} · ETH {:+.4} · BTC {:+.4} · 날 {n})\n", a[2], per[0], per[1]);
        for ci in 0..2 {
            let m = &ms[ci];
            let rs: Vec<&R> = rows[ci].iter().filter(|r| r.0 >= f0).collect();
            let c: Vec<f64> = rs.iter().filter_map(|r| { let s = r.2.signum(); let (k0, k1) = (m.at(r.0)?, m.at(r.0 + DAY)?); let p0 = m.c[k0]; let fill = (k0 + 1..=k0 + 30).any(|j| m.real[j] && if s > 0.0 { m.l[j] < p0 } else { m.h[j] > p0 }); let (pin, cin) = if fill { (p0, 0.0) } else { (m.c[k0 + 30], 5.0) }; let x = m.c[k1]; let mk = (k1 + 1..=k1 + 5).any(|j| m.real[j] && if s > 0.0 { m.h[j] > x } else { m.l[j] < x }); Some(s * ((if mk { x } else { m.c[k1 + 5] }) / pin - 1.0) * 1e4 - cin - if mk { 0.0 } else { 5.0 }) }).collect();
            let lg = mean(&rs.iter().map(|r| r.4 * 1e4).collect::<Vec<_>>());
            out += &format!("{} 거래 {} · 후보 순 {:+.2}bp · 비용 전 {:+.2} · 롱만 {lg:+.2} · 숏만 {:+.2}\n", ["ETH", "BTC"][ci], c.len(), mean(&c), mean(&rs.iter().map(|r| r.2.signum() * r.4 * 1e4).collect::<Vec<_>>()), -lg);
        }
        println!("{out}");
        return;
    }
    let des = pt(&part(0, d1, true));
    let dm = mean(&des);
    let mut md = format!("# 현물 ETF 순유입 → 다음 24h 결과 원표 (사전등록 docs/prereg/etf_flow_next_day_20261213.md)\n\n## 설계 (τ ~ 2026-08-22) · 편 IC 묶음 (ETH · BTC)\n\n{} · 행 {} · {}\n\n", fm(&des), rows[0].iter().filter(|r| r.0 < d1).count(), rows[1].iter().filter(|r| r.0 < d1).count());
    if !(dm > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        // pool_ic 는 단위당 500행 이상만 받는다 → 하루 1행 표본은 같은 날 재표집 day_pool
        let (e, p, se, per, h1, h2, _) = day_pool(&part(d1, END, true), 0xe7f_2026_1213);
        writeln!(md, "## 주 판정 — 확인 (τ 2026-08-23 ~)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {:+.4} · {:+.4} | {h1:+.4} · {h2:+.4} |\n", phi(dm / se - 1.2816) * 100.0, per[0], per[1]).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    // 통제 0 상수는 partial_ser 에서 0/0 → 맨 IC 는 직접 (결과 본 뒤 고침 · 보조만)
    let raw = |lo: i64, hi: i64| -> Vec<f64> { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect::<Vec<_>>())).collect() };
    writeln!(md, "| 통제 없는 IC | {} | {} |", fm(&raw(0, d1)), fm(&raw(d1, END))).unwrap();
    let co = |lo: i64, hi: i64| -> Vec<f64> { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && r.5.is_finite()).map(|r| (r.2, r.5)).collect::<Vec<_>>())).collect() };
    writeln!(md, "| 흐름 ↔ 흐름 날 수익(동시) | {} | {} |", fm(&co(0, d1)), fm(&co(d1, END))).unwrap();
    // 매매 어림
    md += "\n## 매매 어림 (sign(x) · τ 에서 24h · bp/거래)\n\n| 종목 | 구간 | 비용 전 | 엄격(10bp) [95%] | 후보 | 무작위 방향 분위(후보) | 대조 |\n|---|---|---|---|---|---|---|\n";
    for ci in 0..2 {
        let m = &ms[ci];
        for (lab, lo, hi) in [("설계", 0, d1), ("확인", d1, END)] {
            let rs: Vec<&R> = rows[ci].iter().filter(|r| r.0 >= lo && r.0 < hi).collect();
            let sim = |sg: &dyn Fn(usize) -> f64| -> Vec<f64> { rs.iter().enumerate().filter_map(|(k, r)| {
                let s = sg(k);
                let (k0, k1) = (m.at(r.0)?, m.at(r.0 + DAY)?);
                let p0 = m.c[k0];
                let fill = (k0 + 1..=k0 + 30).any(|j| m.real[j] && if s > 0.0 { m.l[j] < p0 } else { m.h[j] > p0 });
                let (pin, cin) = if fill { (p0, 0.0) } else { (m.c[k0 + 30], 5.0) };
                let x = m.c[k1];
                let mk = (k1 + 1..=k1 + 5).any(|j| m.real[j] && if s > 0.0 { m.h[j] > x } else { m.l[j] < x });
                Some(s * ((if mk { x } else { m.c[k1 + 5] }) / pin - 1.0) * 1e4 - cin - if mk { 0.0 } else { 5.0 })
            }).collect() };
            let g = mean(&rs.iter().map(|r| r.2.signum() * r.4 * 1e4).collect::<Vec<_>>());
            let cand = mean(&sim(&|k| rs[k].2.signum()));
            let mut rng = Rng(0xe80_2026_1213 + ci as u64);
            let rnd: Vec<f64> = (0..300).map(|_| { let sg: Vec<f64> = (0..rs.len()).map(|_| if rng.next(2) == 0 { 1.0 } else { -1.0 }).collect(); mean(&sim(&|k| sg[k])) }).collect();
            // 결과 본 뒤 더함(보조): 롱만 비용 전 · 롱 비율 · 엄격 95% 구간(거래 재표집)
            let gv: Vec<f64> = rs.iter().map(|r| r.2.signum() * r.4 * 1e4 - 10.0).collect();
            let mut rng2 = Rng(0xe81_2026_1213 + ci as u64);
            let mut bs: Vec<f64> = (0..2000).map(|_| mean(&(0..gv.len()).map(|_| gv[rng2.next(gv.len())]).collect::<Vec<_>>())).collect();
            bs.sort_by(|x, y| x.total_cmp(y));
            writeln!(md, "| {} | {lab} ({}건) | {g:+.2} | {:+.2} [{:+.1}, {:+.1}] | {cand:+.2} | {:.0} | 롱만 {:+.2} · 롱 비율 {:.2} |", ["ETH", "BTC"][ci], rs.len(), g - 10.0, bs[50], bs[1949], rnd.iter().filter(|&&x| x < cand).count() as f64 / 3.0, mean(&rs.iter().map(|r| r.4 * 1e4).collect::<Vec<_>>()), rs.iter().filter(|r| r.2 > 0.0).count() as f64 / rs.len() as f64).unwrap();
        }
    }
    std::fs::write(format!("{}/etfflow.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 선물 ÷ 현물 거래대금 비 → 다음 24h (docs/prereg/perp_spot_volume_ratio_20261213.md)
///   rtresearch pspot <fwd_mfe6 폴더(repro · spotkl)> <출력 폴더>
pub fn run_pspot(a: &[String]) {
    const DAY: i64 = 86_400_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * DAY;
    let d1 = d(2026, 8, 23);
    // 행 = (τ, 날, x 편차, z, y24, v 수준, y4)
    type R = (i64, i64, f64, f64, f64, f64, f64);
    let mut rows: Vec<Vec<R>> = vec![];
    for s in ["ETHUSDT", "BTCUSDT"] {
        let m = M::load(&format!("{}/repro/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let pc: Vec<f64> = std::iter::once(0.0).chain((0..m.n()).scan(0.0, |acc, i| { if m.real[i] { *acc += m.v[i] * m.c[i] } Some(*acc) })).collect();
        let mut bn: Vec<(i64, f64)> = vec![];
        for f in crate::mfex::files(&format!("{}/spotkl/{s}", a[0]), ".zip") {
            crate::mfex::zip_lines(&f, |l| { let v: Vec<&str> = l.split(',').collect(); if v.len() < 8 { return } let (Ok(mut t), Ok(q)) = (v[0].parse::<i64>(), v[7].parse::<f64>()) else { return }; if t > 100_000_000_000_000 { t /= 1000 } bn.push((t, q)) });
        }
        bn.sort_by_key(|x| x.0); bn.dedup_by_key(|x| x.0);
        let bc: Vec<f64> = std::iter::once(0.0).chain(bn.iter().scan(0.0, |acc, x| { *acc += x.1; Some(*acc) })).collect();
        // m.at(t) = t 에 끝난 분 → [τ−24h, τ) 분 = at(τ−24h)+1 ..= at(τ)
        let ratio = |tau: i64| -> f64 {
            let (Some(j0), Some(j1)) = (m.at(tau - DAY), m.at(tau)) else { return f64::NAN };
            let qp = pc[j1 + 1] - pc[j0 + 1];
            let (i0, i1) = (bn.partition_point(|x| x.0 < tau - DAY), bn.partition_point(|x| x.0 < tau));
            if i1 >= i0 + 1200 && qp > 0.0 { (qp / (bc[i1] - bc[i0])).ln() } else { f64::NAN }
        };
        let mut sh: BTreeMap<i64, f64> = BTreeMap::new();
        let mut tau = d(2024, 6, 20);
        while tau + DAY <= END { let v = ratio(tau); if v.is_finite() { sh.insert(tau, v); } tau += HOUR; }
        let mut o = vec![];
        for (&tau, &v) in sh.range(d(2024, 7, 23)..) {
            let p: Vec<f64> = (1..=30).filter_map(|k| sh.get(&(tau - k * DAY)).copied()).collect();
            let (z, y, y4) = (lp(tau) - lp(tau - DAY), lp(tau + DAY) - lp(tau), lp(tau + 4 * HOUR) - lp(tau));
            if p.len() >= 25 && z.is_finite() && y.is_finite() { o.push((tau, tau.div_euclid(DAY), v - p.iter().sum::<f64>() / p.len() as f64, z, y, v, y4)) }
        }
        eprintln!("{s}: 현물 분 {} · 행 {} · 비 중앙 {:.2}배", bn.len(), o.len(), { let mut q: Vec<f64> = o.iter().map(|r| r.5).collect(); q.sort_by(|a, b| a.total_cmp(b)); q[q.len() / 2].exp() });
        rows.push(o);
    }
    // 주장 < 0 → x 부호를 뒤집어 > 0 으로 판정
    let part = |lo: i64, hi: i64, xf: &dyn Fn(&R) -> f64, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && yf(r).is_finite()).map(|r| (r.1, -xf(r), r.3, yf(r))).collect::<Vec<_>>())).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect() };
    let fm = |v: &[f64]| format!("{:+.4} ({})", v.iter().sum::<f64>() / v.len() as f64, v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · "));
    let xd = |r: &R| r.2; let xl = |r: &R| r.5; let y24 = |r: &R| r.4; let y4 = |r: &R| r.6;
    let des = pt(&part(0, d1, &xd, &y24));
    let dm = (des[0] + des[1]) / 2.0;
    let mut md = format!("# 선물 ÷ 현물 거래대금 비 → 다음 24h 결과 원표 (사전등록 docs/prereg/perp_spot_volume_ratio_20261213.md)\n\n값은 모두 −편 IC(주장 방향 = 양수)\n\n## 설계 (~ 2026-08-22)\n\n묶음 (ETH · BTC) {}\n\n", fm(&des));
    if !(dm > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x95b_2026_1213);
        let (e, p, se, per, _, h1, h2) = pool_ic(&part(d1, END, &xd, &y24), &[0, 1], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~)\n\n| 묶음 −편 IC | 단측 p | se | 검정력 설계 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {:+.4} · {:+.4} | {h1:+.4} · {h2:+.4} |\n", phi(dm / se - 1.2816) * 100.0, per[0], per[1]).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · −IC)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 수준 v(편) | {} | {} |", fm(&pt(&part(0, d1, &xl, &y24))), fm(&pt(&part(d1, END, &xl, &y24)))).unwrap();
    writeln!(md, "| 편차 → 4h(편) | {} | {} |", fm(&pt(&part(0, d1, &xd, &y4))), fm(&pt(&part(d1, END, &xd, &y4)))).unwrap();
    let raw = |lo: i64, hi: i64| -> Vec<f64> { rows.iter().map(|u| -spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect::<Vec<_>>())).collect() };
    let co = |lo: i64, hi: i64| -> Vec<f64> { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.3)).collect::<Vec<_>>())).collect() };
    writeln!(md, "| 통제 없음 | {} | {} |", fm(&raw(0, d1)), fm(&raw(d1, END))).unwrap();
    writeln!(md, "| x ↔ 지난 24h 수익(+IC) | {} | {} |", fm(&co(0, d1)), fm(&co(d1, END))).unwrap();
    std::fs::write(format!("{}/pspot.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 요일×시각 계절성 (docs/prereg/hour_of_week_seasonality_20261213.md)
///   rtresearch howseas <m1t 폴더> <출력 폴더>
pub fn run_howseas(a: &[String]) {
    const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    let d1 = rtbase::days_from_civil(2026, 8, 23) * 86_400_000;
    // 종목별 (t, r(t), r(t+1h..t+4h) 4h 합)
    let mut rr: Vec<BTreeMap<i64, f64>> = vec![];
    for s in SYMS {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let px = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i], _ => f64::NAN };
        let mut r = BTreeMap::new();
        let mut t = crate::zzentry::t0_of(s);
        while t + HOUR <= END { let v = (px(t + HOUR) / px(t)).ln(); if v.is_finite() { r.insert(t, v); } t += HOUR; }
        eprintln!("{s}: 시간 {}", r.len());
        rr.push(r);
    }
    // x = 지난 l 번 같은 칸(간격 step) 평균, y = 칸 수익(blk 시간 합)
    let build = |step: i64, l: i64, blk: i64, lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> {
        rr.iter().map(|r| {
            let blkret = |t: i64| -> f64 { let v: Vec<f64> = (0..blk).filter_map(|k| r.get(&(t + k * HOUR)).copied()).collect(); if v.len() as i64 == blk { v.iter().sum() } else { f64::NAN } };
            r.keys().copied().filter(|t| *t >= lo && *t < hi && (t / HOUR) % blk == 0).filter_map(|t| {
                let y = blkret(t); if !y.is_finite() { return None }
                let v: Vec<f64> = (1..=l).map(|k| blkret(t - k * step)).filter(|x| x.is_finite()).collect();
                if (v.len() as i64) * 4 < l * 3 { return None }
                Some((t.div_euclid(86_400_000), v.iter().sum::<f64>() / v.len() as f64, y))
            }).collect()
        }).collect()
    };
    let units = [0usize, 1, 2, 3, 4];
    let ic = |p: &[Vec<(i64, f64, f64)>]| -> Vec<String> { p.iter().map(|u| if u.len() >= 500 { format!("{:+.4}", spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())) } else { format!("— ({})", u.len()) }).collect() };
    let mean_el = |p: &[Vec<(i64, f64, f64)>]| -> f64 { let v: Vec<f64> = p.iter().filter(|u| u.len() >= 500).map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); v.iter().sum::<f64>() / v.len() as f64 };
    let wk = 168 * HOUR;
    let des = build(wk, 8, 1, 0, d1);
    let dm = mean_el(&des);
    let mut md = format!("# 요일×시각 계절성 결과 원표 (사전등록 docs/prereg/hour_of_week_seasonality_20261213.md)\n\n## 설계 (~ 2026-08-22) · 지난 8주 · 1h\n\n묶음 {dm:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", ic(&des).join(" · "));
    if !(dm > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x40e_2026_1213);
        let (e, p, se, per, el, h1, h2) = pool_ic(&build(wk, 8, 1, d1, END), &units, 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~)\n\n| 묶음 IC | 단측 p | se | 검정력 설계 | 종목별(들어간 {:?}) | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", el.iter().map(|&k| &SYMS[k][..3]).collect::<Vec<_>>(), phi(dm / se - 1.2816) * 100.0, per.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ")).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀) · 종목별 IC (ETH·BTC·SOXL·QQQ·SPY)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    for (lab, step, l, blk) in [("4주 · 1h", wk, 4, 1), ("12주 · 1h", wk, 12, 1), ("8주 · 4h 칸", wk, 8, 4), ("같은 시각 지난 8일 · 1h", 24 * HOUR, 8, 1)] {
        writeln!(md, "| {lab} | {} | {} |", ic(&build(step, l, blk, 0, d1)).join(" · "), ic(&build(step, l, blk, d1, END)).join(" · ")).unwrap();
    }
    std::fs::write(format!("{}/howseas.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// ETH − BTC ETF 상대 순유입 → 24h 상대 수익 (docs/prereg/etf_flow_relative_20261213.md)
///   rtresearch etfrel <fwd_mfe6 폴더(repro · etfflow_raw)> <출력 폴더>
pub fn run_etfrel(a: &[String]) {
    const DAY: i64 = 86_400_000;
    let d1 = rtbase::days_from_civil(2026, 8, 23) * DAY;
    let et = |d: i64, h: i64, m: i64| crate::optfree::et_ms(d, h, m);
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let load = |c: &str| -> Vec<(i64, f64)> { std::fs::read_to_string(format!("{}/etfflow_raw/{c}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); let d: Vec<i64> = w[0].split('-').map(|v| v.parse().unwrap()).collect(); (rtbase::days_from_civil(d[0], d[1], d[2]), w[1].parse().unwrap()) }).collect() };
    // 날 → z (20일 |F| 정규화)
    let zs = |fl: &[(i64, f64)]| -> BTreeMap<i64, f64> { (20..fl.len()).filter_map(|k| { let sc = mean(&fl[k - 20..k].iter().map(|x| x.1.abs()).collect::<Vec<_>>()); if sc > 0.0 { Some((fl[k].0, fl[k].1 / sc)) } else { None } }).collect() };
    let (fe, fb) = (load("ETH"), load("BTC"));
    let (ze, zb) = (zs(&fe), zs(&fb));
    let me = M::load(&format!("{}/repro/m1t_ETHUSDT.txt", a[0]));
    let mb = M::load(&format!("{}/repro/m1t_BTCUSDT.txt", a[0]));
    let lp = |m: &M, t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
    let days: Vec<i64> = fe.iter().map(|x| x.0).collect();
    // 행 = (τ, 날, x, 통제, y)
    let mut rows: Vec<(i64, i64, f64, f64, f64)> = vec![];
    for w in days.windows(2) {
        let (Some(a1), Some(b1)) = (ze.get(&w[0]), zb.get(&w[0])) else { continue };
        let tau = et(w[1], 9, 30);
        if tau + DAY > END { break }
        let rel = |t0: i64, t1: i64| (lp(&me, t1) - lp(&me, t0)) - (lp(&mb, t1) - lp(&mb, t0));
        let (z, y) = (rel(tau - DAY, tau), rel(tau, tau + DAY));
        if z.is_finite() && y.is_finite() { rows.push((tau, tau.div_euclid(DAY), a1 - b1, z, y)) }
    }
    eprintln!("행 {}", rows.len());
    let part = |lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> { vec![partial_ser(&rows.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.1, r.2, r.3, r.4)).collect::<Vec<_>>())] };
    let raw = |lo: i64, hi: i64| spear(&rows.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.2, r.4)).collect::<Vec<_>>());
    let dp = part(0, d1);
    let dm = spear(&dp[0].iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let mut md = format!("# ETH − BTC ETF 상대 순유입 → 24h 상대 수익 결과 원표 (사전등록 docs/prereg/etf_flow_relative_20261213.md)\n\n## 설계 (τ ~ 2026-08-22 · {}일)\n\n편 IC {dm:+.4}\n\n", dp[0].len());
    if !(dm > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let (e, p, se, _, h1, h2, n) = day_pool(&part(d1, END), 0xe1e_2026_1213);
        writeln!(md, "## 주 판정 — 확인 (τ 2026-08-23 ~ · {n}일)\n\n| 편 IC | 단측 p | se | 검정력 설계 | 앞 반 · 뒤 반 |\n|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {h1:+.4} · {h2:+.4} |\n", phi(dm / se - 1.2816) * 100.0).unwrap();
    }
    writeln!(md, "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n| 통제 없는 IC | {:+.4} | {:+.4} |\n", raw(0, d1), raw(d1, END)).unwrap();
    // 짝 매매: 다리 하나 모의(방향 s) → (bp, 비용)
    let leg = |m: &M, tau: i64, s: f64| -> Option<f64> {
        let (k0, k1) = (m.at(tau)?, m.at(tau + DAY)?);
        let p0 = m.c[k0];
        let fill = (k0 + 1..=k0 + 30).any(|j| m.real[j] && if s > 0.0 { m.l[j] < p0 } else { m.h[j] > p0 });
        let (pin, cin) = if fill { (p0, 0.0) } else { (m.c[k0 + 30], 5.0) };
        let x = m.c[k1];
        let mk = (k1 + 1..=k1 + 5).any(|j| m.real[j] && if s > 0.0 { m.h[j] > x } else { m.l[j] < x });
        Some(s * ((if mk { x } else { m.c[k1 + 5] }) / pin - 1.0) * 1e4 - cin - if mk { 0.0 } else { 5.0 })
    };
    md += "## 짝 매매 (sign(x): ETH 롱·BTC 숏 또는 반대 · 24h · bp/짝)\n\n| 구간 | 건 | 비용 전 | 엄격(20bp) [95%] | 후보 | 무작위 방향 분위(후보) |\n|---|---|---|---|---|---|\n";
    for (lab, lo, hi) in [("설계", 0, d1), ("확인", d1, END)] {
        let rs: Vec<&(i64, i64, f64, f64, f64)> = rows.iter().filter(|r| r.0 >= lo && r.0 < hi).collect();
        let sim = |sg: &dyn Fn(usize) -> f64| -> Vec<f64> { rs.iter().enumerate().filter_map(|(k, r)| { let s = sg(k); Some(leg(&me, r.0, s)? + leg(&mb, r.0, -s)?) }).collect() };
        let g: Vec<f64> = rs.iter().map(|r| r.2.signum() * r.4 * 1e4 - 20.0).collect();
        let mut rng = Rng(0xe1f_2026_1213);
        let mut bs: Vec<f64> = (0..2000).map(|_| mean(&(0..g.len()).map(|_| g[rng.next(g.len())]).collect::<Vec<_>>())).collect();
        bs.sort_by(|x, y| x.total_cmp(y));
        let cand = mean(&sim(&|k| rs[k].2.signum()));
        let rnd: Vec<f64> = (0..300).map(|_| { let sg: Vec<f64> = (0..rs.len()).map(|_| if rng.next(2) == 0 { 1.0 } else { -1.0 }).collect(); mean(&sim(&|k| sg[k])) }).collect();
        writeln!(md, "| {lab} | {} | {:+.2} | {:+.2} [{:+.1}, {:+.1}] | {cand:+.2} | {:.0} |", rs.len(), mean(&g) + 20.0, mean(&g), bs[50], bs[1949], rnd.iter().filter(|&&x| x < cand).count() as f64 / 3.0).unwrap();
    }
    std::fs::write(format!("{}/etfrel.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 주말 4h 되돌림 (docs/prereg/weekend_reversal_4h_20261213.md)
///   rtresearch wkrev <m1t 폴더> <출력 폴더> [전진 끝 YYYY-MM-DD]
pub fn run_wkrev(a: &[String]) {
    const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    const DAY: i64 = 86_400_000;
    let d1 = rtbase::days_from_civil(2026, 8, 23) * DAY;
    let ms: Vec<M> = SYMS.iter().map(|s| M::load(&format!("{}/m1t_{s}.txt", a[0]))).collect();
    let dow = |t: i64| (t.div_euclid(DAY) + 4).rem_euclid(7); // 0 = 일 · 6 = 토
    // 주말: 토 00:00 ~ τ+h ≤ 월 00:00 · 평일 대조: 화·수·목 같은 시각(τ+h ≤ 금 00:00 은 늘 성립)
    let ok_wk = |t: i64, h: i64| { let d = dow(t); (d == 6 || d == 0) && { let mon = (t.div_euclid(DAY) + if d == 6 { 2 } else { 1 }) * DAY; t + h * HOUR <= mon } };
    let ok_wd = |t: i64, h: i64| { let d = dow(t); (2..=4).contains(&d) && dow(t + h * HOUR - 1) <= 4 };
    let build = |h: i64, wk: bool, lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> {
        ms.iter().enumerate().map(|(k, m)| {
            let px = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN };
            let mut o = vec![];
            let mut t = crate::zzentry::t0_of(SYMS[k]).max(lo).div_euclid(HOUR) * HOUR;
            while t + h * HOUR <= END.min(hi + h * HOUR) && t < hi {
                if if wk { ok_wk(t, h) } else { ok_wd(t, h) } {
                    let (x, y) = (px(t) - px(t - h * HOUR), px(t + h * HOUR) - px(t));
                    if x.is_finite() && y.is_finite() { o.push((t.div_euclid(DAY), -x, y)) }
                }
                t += HOUR;
            }
            o
        }).collect()
    };
    let ic = |p: &[Vec<(i64, f64, f64)>]| -> (f64, String) { let v: Vec<(f64, bool)> = p.iter().map(|u| (spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>()), u.len() >= 500)).collect(); let el: Vec<f64> = v.iter().filter(|x| x.1).map(|x| x.0).collect(); (el.iter().sum::<f64>() / el.len().max(1) as f64, v.iter().zip(p).map(|(x, u)| if x.1 { format!("{:+.4}", x.0) } else { format!("({:+.3} · {}행)", x.0, u.len()) }).collect::<Vec<_>>().join(" · ")) };
    // 선택 a[2] = 끝 YYYY-MM-DD → 전진 판정(τ 2026-12-07 ~ · τ+4h ≤ 끝 · 날 재표집 day_pool · 판정 줄만)
    if let Some(x) = a.get(2) {
        let w: Vec<i64> = x.split('-').map(|v| v.parse().unwrap()).collect();
        let (f0, f1) = (rtbase::days_from_civil(2026, 12, 7) * DAY, rtbase::days_from_civil(w[0], w[1], w[2]) * DAY - 4 * HOUR);
        let (e, p, se, per, h1, h2, n) = day_pool(&build(4, true, f0, f1), 0x3e8_2026_1213);
        println!("# 주말 4h 되돌림 전진 (τ 2026-12-07 ~ · 끝 {x})\n\n묶음 −IC {e:+.4} · 단측 p {p:.4} · se {se:.4} · 종목 {} · 앞 반 {h1:+.4} · 뒤 반 {h2:+.4} · 날 {n}", per.iter().map(|v| format!("{v:+.4}")).collect::<Vec<_>>().join(" · "));
        return;
    }
    let (dm, ds) = ic(&build(4, true, 0, d1));
    let mut md = format!("# 주말 4h 되돌림 결과 원표 (사전등록 docs/prereg/weekend_reversal_4h_20261213.md)\n\n값은 −IC(+ = 되돌림)\n\n## 설계 (~ 2026-08-22)\n\n묶음 {dm:+.4} · ETH·BTC·SOXL·QQQ·SPY {ds}\n\n");
    if !(dm > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x3e7_2026_1213);
        let (e, p, se, per, el, h1, h2) = pool_ic(&build(4, true, d1, END), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~)\n\n| 묶음 −IC | 단측 p | se | 검정력 설계 | 종목별(들어간 {:?}) | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", el.iter().map(|&k| &SYMS[k][..3]).collect::<Vec<_>>(), phi(dm / se - 1.2816) * 100.0, per.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ")).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · −IC · 괄호 = 500행 미만)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    for (lab, h, wk) in [("주말 4h", 4, true), ("평일(화~목) 4h", 4, false), ("주말 1h", 1, true), ("평일 1h", 1, false)] {
        writeln!(md, "| {lab} | {} | {} |", { let (m, s) = ic(&build(h, wk, 0, d1)); format!("{m:+.4} · {s}") }, { let (m, s) = ic(&build(h, wk, d1, END)); format!("{m:+.4} · {s}") }).unwrap();
    }
    // 크기: 겹치지 않게 4시간마다(τ 시가 4의 배수) sign(−x) 비용 전 bp
    md += "\n| 크기(주말 · 4시간마다 · 비용 전 bp/거래) | 설계 | 확인 |\n|---|---|---|\n";
    let sz = |lo: i64, hi: i64| -> String { build(4, true, lo, hi).iter().map(|u| { let v: Vec<f64> = u.iter().map(|r| r.1.signum() * r.2 * 1e4).collect(); format!("{:+.1}", v.iter().sum::<f64>() / v.len().max(1) as f64) }).collect::<Vec<_>>().join(" · ") };
    writeln!(md, "| 전 τ 평균(겹침 포함 · 종목별) | {} | {} |", sz(0, d1), sz(d1, END)).unwrap();
    // 결과 본 뒤 더함(보조 · 판정 무관): ① 간격 대조 — x 끝을 τ−g 로 당겨 공유 끝점(호가 튐) 몫 확인 ② 매매 두 등급
    md += "\n## 결과 본 뒤 더한 보조 (판정 무관)\n\n| 간격 대조: x = P(τ−g)/P(τ−4h) · 주말 −IC | 설계 | 확인 |\n|---|---|---|\n";
    for g in [5i64, 30] {
        let gb = |lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> { ms.iter().enumerate().map(|(k, m)| { let px = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN }; let mut o = vec![]; let mut t = crate::zzentry::t0_of(SYMS[k]).max(lo).div_euclid(HOUR) * HOUR; while t + 4 * HOUR <= END && t < hi { if ok_wk(t, 4) { let (x, y) = (px(t - g * 60_000) - px(t - 4 * HOUR), px(t + 4 * HOUR) - px(t)); if x.is_finite() && y.is_finite() { o.push((t.div_euclid(DAY), -x, y)) } } t += HOUR; } o }).collect() };
        writeln!(md, "| g = {g}분 | {} | {} |", { let (m, s) = ic(&gb(0, d1)); format!("{m:+.4} · {s}") }, { let (m, s) = ic(&gb(d1, END)); format!("{m:+.4} · {s}") }).unwrap();
    }
    md += "\n| 매매(주말 4시간마다 · sign(−x) · 4h 보유 · bp/거래) | 설계 비용 전 · 엄격(10bp) · 후보 · 건 | 확인 |\n|---|---|---|\n";
    for (k, m) in ms.iter().enumerate() {
        let run = |lo: i64, hi: i64| -> String {
            let (mut g, mut c) = (vec![], vec![]);
            let mut t = crate::zzentry::t0_of(SYMS[k]).max(lo).div_euclid(4 * HOUR) * 4 * HOUR;
            while t + 4 * HOUR + 10 * 60_000 <= END && t < hi {
                if ok_wk(t, 4) { if let (Some(i0), Some(ia), Some(i1)) = (m.at(t), m.at(t - 4 * HOUR), m.at(t + 4 * HOUR)) { if m.real[i0] && m.real[ia] {
                    let s = -(m.c[i0] / m.c[ia]).ln().signum();
                    let p0 = m.c[i0];
                    g.push(s * (m.c[i1] / p0 - 1.0) * 1e4);
                    if (i0 + 1..=i0 + 30).any(|j| m.real[j] && if s > 0.0 { m.l[j] < p0 } else { m.h[j] > p0 }) {
                        let x = m.c[i1];
                        let mk = (i1 + 1..=i1 + 5).any(|j| m.real[j] && if s > 0.0 { m.h[j] > x } else { m.l[j] < x });
                        c.push(s * ((if mk { x } else { m.c[i1 + 5] }) / p0 - 1.0) * 1e4 - if mk { 0.0 } else { 5.0 });
                    }
                } } }
                t += 4 * HOUR;
            }
            let mn = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
            format!("{:+.2} · {:+.2} · {:+.2} · {}/{}", mn(&g), mn(&g) - 10.0, mn(&c), c.len(), g.len())
        };
        writeln!(md, "| {} | {} | {} |", &SYMS[k][..SYMS[k].len() - 4], run(0, d1), run(d1, END)).unwrap();
    }
    std::fs::write(format!("{}/wkrev.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 주말 48h → 월요일 24h 되돌림 (docs/prereg/weekend_to_monday_20261213.md)
///   rtresearch wkmon <m1t 폴더> <출력 폴더>
pub fn run_wkmon(a: &[String]) {
    const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    const DAY: i64 = 86_400_000;
    let d1 = rtbase::days_from_civil(2026, 8, 23);
    let ms: Vec<M> = SYMS.iter().map(|s| M::load(&format!("{}/m1t_{s}.txt", a[0]))).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    // 종목별 (월요일 날, x, y, y 개장 전, y 개장 뒤)
    let rows: Vec<Vec<(i64, f64, f64, f64, f64)>> = ms.iter().enumerate().map(|(k, m)| {
        let px = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN };
        let mut o = vec![];
        let mut d = crate::zzentry::t0_of(SYMS[k]) / DAY + 2;
        while (d + 1) * DAY <= END {
            if (d + 4).rem_euclid(7) == 1 {
                let t = d * DAY;
                let (x, y, ya, yb) = (px(t) - px(t - 2 * DAY), px(t + DAY) - px(t), px(t + 13 * HOUR + 1_800_000) - px(t), px(t + DAY) - px(t + 13 * HOUR + 1_800_000));
                if x.is_finite() && y.is_finite() { o.push((d, x, y, ya, yb)) }
            }
            d += 1;
        }
        o
    }).collect();
    let sel = |lo: i64, hi: i64, yi: usize| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.0, -r.1, [r.2, r.3, r.4][yi])).filter(|r| r.2.is_finite()).collect()).collect() };
    let per = |p: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { p.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect() };
    let fm = |v: &[f64], p: &[Vec<(i64, f64, f64)>]| format!("{:+.4} · {}", mean(v), v.iter().zip(p).map(|(x, u)| format!("{x:+.3}({})", u.len())).collect::<Vec<_>>().join(" · "));
    let dp = sel(0, d1, 0);
    let dv = per(&dp);
    let dm = mean(&dv);
    let mut md = format!("# 주말 → 월요일 되돌림 결과 원표 (사전등록 docs/prereg/weekend_to_monday_20261213.md)\n\n값은 −IC(+ = 되돌림) · 괄호 = 주 수\n\n## 설계 (~ 2026-08-22)\n\n묶음 {}\n\n", fm(&dv, &dp));
    if !(dm > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let cp = sel(d1, i64::MAX, 0);
        let (e, p, se, pv, h1, h2, n) = day_pool(&cp, 0x3e9_2026_1213);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ · {n}주)\n\n| 묶음 −IC | 단측 p | se | 검정력 설계 | 종목별 | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(dm / se - 1.2816) * 100.0, pv.iter().map(|x| format!("{x:+.3}")).collect::<Vec<_>>().join(" · ")).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    for (lab, yi) in [("월 00:00 → 13:30 UTC(개장 전)", 1), ("월 13:30 → 화 00:00(개장 뒤)", 2)] {
        let (p0, p1) = (sel(0, d1, yi), sel(d1, i64::MAX, yi));
        writeln!(md, "| {lab} | {} | {} |", fm(&per(&p0), &p0), fm(&per(&p1), &p1)).unwrap();
    }
    md += "\n| 매매(월 00:00 · sign(−x) · 24h · bp/거래) | 설계 비용 전 · 엄격 · 후보 · 체결/건 | 확인 |\n|---|---|---|\n";
    for (k, m) in ms.iter().enumerate() {
        let run = |lo: i64, hi: i64| -> String {
            let (mut g, mut c) = (vec![], vec![]);
            for r in rows[k].iter().filter(|r| r.0 >= lo && r.0 < hi) {
                let t = r.0 * DAY;
                let (Some(i0), Some(i1)) = (m.at(t), m.at(t + DAY)) else { continue };
                let s = -r.1.signum(); let p0 = m.c[i0];
                g.push(s * (m.c[i1] / p0 - 1.0) * 1e4);
                if (i0 + 1..=i0 + 30).any(|j| m.real[j] && if s > 0.0 { m.l[j] < p0 } else { m.h[j] > p0 }) {
                    let x = m.c[i1];
                    let mk = (i1 + 1..=i1 + 5).any(|j| m.real[j] && if s > 0.0 { m.h[j] > x } else { m.l[j] < x });
                    c.push(s * ((if mk { x } else { m.c[i1 + 5] }) / p0 - 1.0) * 1e4 - if mk { 0.0 } else { 5.0 });
                }
            }
            format!("{:+.1} · {:+.1} · {:+.1} · {}/{}", mean(&g), mean(&g) - 10.0, mean(&c), c.len(), g.len())
        };
        writeln!(md, "| {} | {} | {} |", &SYMS[k][..SYMS[k].len() - 4], run(0, d1), run(d1, i64::MAX)).unwrap();
    }
    std::fs::write(format!("{}/wkmon.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 평일 얇은 거래 4h 되돌림 (docs/prereg/thin_volume_reversal_weekday_20261213.md)
///   rtresearch thinrev <m1t 폴더> <출력 폴더> [전진 끝 YYYY-MM-DD]
pub fn run_thinrev(a: &[String]) {
    const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    const DAY: i64 = 86_400_000;
    let d1 = rtbase::days_from_civil(2026, 8, 23) * DAY;
    let dow = |t: i64| (t.div_euclid(DAY) + 4).rem_euclid(7); // 0 = 일
    let wkday = |t: i64| { let d = dow(t); (1..=5).contains(&d) };
    // 행 = (τ, 날, −x, y, 얇음 비, 주말?)
    let mut rows: Vec<Vec<(i64, i64, f64, f64, f64, bool)>> = vec![];
    for s in SYMS {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let pc: Vec<f64> = std::iter::once(0.0).chain((0..m.n()).scan(0.0, |acc, i| { if m.real[i] { *acc += m.v[i] * m.c[i] } Some(*acc) })).collect();
        let vol = |t: i64| -> f64 { match (m.at(t - 4 * HOUR), m.at(t)) { (Some(j0), Some(j1)) => pc[j1 + 1] - pc[j0 + 1], _ => f64::NAN } };
        let px = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN };
        let mut o = vec![];
        let mut t = crate::zzentry::t0_of(s).div_euclid(HOUR) * HOUR + 30 * DAY;
        while t + 4 * HOUR <= END {
            let (a0, b0) = (t - 4 * HOUR, t + 4 * HOUR - 1);
            let is_wd = wkday(a0) && wkday(b0) && a0.div_euclid(DAY) / 7 == b0.div_euclid(DAY) / 7 || (wkday(a0) && wkday(b0) && dow(a0) <= dow(b0));
            let is_we = { let d = dow(t); (d == 6 || d == 0) && { let mon = (t.div_euclid(DAY) + if d == 6 { 2 } else { 1 }) * DAY; t + 4 * HOUR <= mon } };
            if is_wd || is_we {
                let v = vol(t);
                // 기준: 평일 = 직전 20 평일 같은 시각 · 주말 = 직전 8주 같은 요일·시각
                let past: Vec<f64> = if is_wd { (1..=40).map(|k| t - k * DAY).filter(|&u| wkday(u - 4 * HOUR) && wkday(u - 1)).take(20).map(|u| vol(u)).filter(|x| x.is_finite() && *x > 0.0).collect() } else { (1..=8).map(|k| vol(t - k * 7 * DAY)).filter(|x| x.is_finite() && *x > 0.0).collect() };
                let need = if is_wd { 15 } else { 6 };
                let (x, y) = (px(t) - px(t - 4 * HOUR), px(t + 4 * HOUR) - px(t));
                if past.len() >= need && v > 0.0 && x.is_finite() && y.is_finite() { o.push((t, t.div_euclid(DAY), -x, y, v / (past.iter().sum::<f64>() / past.len() as f64), is_we)) }
            }
            t += HOUR;
        }
        eprintln!("{s}: 행 {} (평일 {})", o.len(), o.iter().filter(|r| !r.5).count());
        rows.push(o);
    }
    let sel = |lo: i64, hi: i64, we: bool, f: &dyn Fn(f64) -> bool| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().filter(|r| r.0 >= lo && r.0 < hi && r.5 == we && f(r.4)).map(|r| (r.1, r.2, r.3)).collect()).collect() };
    let ic = |p: &[Vec<(i64, f64, f64)>]| -> (f64, String) { let v: Vec<(f64, bool)> = p.iter().map(|u| (spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>()), u.len() >= 500)).collect(); let el: Vec<f64> = v.iter().filter(|x| x.1).map(|x| x.0).collect(); (el.iter().sum::<f64>() / el.len().max(1) as f64, v.iter().zip(p).map(|(x, u)| if x.1 { format!("{:+.4}", x.0) } else { format!("({:+.3} · {}행)", x.0, u.len()) }).collect::<Vec<_>>().join(" · ")) };
    let thin = |r: f64| r < 0.75; let thick = |r: f64| r > 1.33; let all = |_: f64| true;
    // 선택 a[2] = 끝 YYYY-MM-DD → 전진 판정(τ 2026-12-07 ~ · τ+4h ≤ 끝 · ETH·BTC · day_pool · 판정 줄만)
    if let Some(x) = a.get(2) {
        let w: Vec<i64> = x.split('-').map(|v| v.parse().unwrap()).collect();
        let (f0, f1) = (rtbase::days_from_civil(2026, 12, 7) * DAY, rtbase::days_from_civil(w[0], w[1], w[2]) * DAY - 4 * HOUR);
        let (e, p, se, per, h1, h2, n) = day_pool(&sel(f0, f1, false, &thin)[..2], 0x7e2_2026_1213);
        println!("# 평일 얇은 거래 4h 되돌림 전진 (τ 2026-12-07 ~ · 끝 {x} · ETH·BTC)\n\n묶음 −IC {e:+.4} · 단측 p {p:.4} · se {se:.4} · ETH {:+.4} · BTC {:+.4} · 앞 반 {h1:+.4} · 뒤 반 {h2:+.4} · 날 {n}", per[0], per[1]);
        return;
    }
    let (dm, ds) = ic(&sel(0, d1, false, &thin));
    let mut md = format!("# 평일 얇은 거래 4h 되돌림 결과 원표 (사전등록 docs/prereg/thin_volume_reversal_weekday_20261213.md)\n\n값은 −IC(+ = 되돌림)\n\n## 설계 (~ 2026-08-22) · 평일 얇음 비 < 0.75\n\n묶음 {dm:+.4} · ETH·BTC·SOXL·QQQ·SPY {ds}\n\n");
    if !(dm > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0x7e1_2026_1213);
        let (e, p, se, per, el, h1, h2) = pool_ic(&sel(d1, END, false, &thin), &[0, 1, 2, 3, 4], 1.0, &mut rng);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~)\n\n| 묶음 −IC | 단측 p | se | 검정력 설계 | 종목별(들어간 {:?}) | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", el.iter().map(|&k| &SYMS[k][..3]).collect::<Vec<_>>(), phi(dm / se - 1.2816) * 100.0, per.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ")).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · −IC · 괄호 = 500행 미만)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    for (lab, we, f) in [("평일 얇음 < 0.75", false, &thin as &dyn Fn(f64) -> bool), ("평일 두꺼움 > 1.33", false, &thick), ("평일 전체", false, &all), ("주말 얇음 < 0.75", true, &thin), ("주말 두꺼움 > 1.33", true, &thick), ("주말 전체", true, &all)] {
        writeln!(md, "| {lab} | {} | {} |", { let (m, s) = ic(&sel(0, d1, we, f)); format!("{m:+.4} · {s}") }, { let (m, s) = ic(&sel(d1, END, we, f)); format!("{m:+.4} · {s}") }).unwrap();
    }
    let share: Vec<String> = rows.iter().map(|u| { let w: Vec<_> = u.iter().filter(|r| !r.5).collect(); format!("{:.2}", w.iter().filter(|r| r.4 < 0.75).count() as f64 / w.len().max(1) as f64) }).collect();
    writeln!(md, "\n평일 얇음 비율(종목별): {}", share.join(" · ")).unwrap();
    std::fs::write(format!("{}/thinrev.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 평일 밤 미국 휴장 2h 되돌림 (docs/prereg/us_closed_night_reversal_20261213.md)
///   rtresearch nightrev <m1t 폴더> <출력 폴더>
pub fn run_nightrev(a: &[String]) {
    const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    const DAY: i64 = 86_400_000;
    let d1 = rtbase::days_from_civil(2026, 8, 23);
    let dend = rtbase::days_from_civil(2026, 12, 6);
    let et = |d: i64, h: i64, m: i64| crate::optfree::et_ms(d, h, m);
    let ms: Vec<M> = SYMS.iter().map(|s| M::load(&format!("{}/m1t_{s}.txt", a[0]))).collect();
    let dw = |d: i64| (d + 4).rem_euclid(7); // 0 = 일
    // kind 0 = 평일 밤 · 1 = 정규장 · 2 = 주말
    let build = |kind: u8, lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> {
        ms.iter().enumerate().map(|(k, m)| {
            let px = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN };
            let mut o = vec![];
            for d in (crate::zzentry::t0_of(SYMS[k]) / DAY + 1).max(lo)..hi.min(dend) {
                let taus: Vec<i64> = match kind {
                    0 if (1..=4).contains(&dw(d)) => [22, 23, 24, 25, 26].iter().map(|&h| et(d, h, 0)).collect(),
                    1 if (1..=5).contains(&dw(d)) => [(11, 30), (12, 0), (12, 30), (13, 0), (13, 30), (14, 0)].iter().map(|&(h, mi)| et(d, h, mi)).collect(),
                    2 if dw(d) == 6 || dw(d) == 0 => (if dw(d) == 6 { 2..24 } else { 0..23 }).step_by(2).map(|h| d * DAY + h * HOUR).filter(|t| t + 2 * HOUR <= (d + if dw(d) == 6 { 2 } else { 1 }) * DAY).collect(),
                    _ => vec![],
                };
                for t in taus { let (x, y) = (px(t) - px(t - 2 * HOUR), px(t + 2 * HOUR) - px(t)); if x.is_finite() && y.is_finite() { o.push((d, -x, y)) } }
            }
            o
        }).collect()
    };
    let per = |p: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { p.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect() };
    let fm = |p: &[Vec<(i64, f64, f64)>]| { let v = per(p); format!("{:+.4} · {}", v.iter().sum::<f64>() / v.len() as f64, v.iter().zip(p).map(|(x, u)| format!("{x:+.3}({})", u.len())).collect::<Vec<_>>().join(" · ")) };
    let dp = build(0, 0, d1);
    let dv = per(&dp);
    let dm = dv.iter().sum::<f64>() / dv.len() as f64;
    let mut md = format!("# 평일 밤 미국 휴장 2h 되돌림 결과 원표 (사전등록 docs/prereg/us_closed_night_reversal_20261213.md)\n\n값은 −IC(+ = 되돌림) · 괄호 = 행 수\n\n## 설계 (~ 2026-08-22)\n\n묶음 {}\n\n", fm(&dp));
    if !(dm > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let (e, p, se, pv, h1, h2, n) = day_pool(&build(0, d1, i64::MAX), 0x41e_2026_1213);
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ · 날 {n})\n\n| 묶음 −IC | 단측 p | se | 검정력 설계 | 종목별 | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(dm / se - 1.2816) * 100.0, pv.iter().map(|x| format!("{x:+.3}")).collect::<Vec<_>>().join(" · ")).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 2h → 2h | 설계 | 확인 |\n|---|---|---|\n";
    for (lab, k) in [("평일 밤 휴장", 0u8), ("평일 정규장", 1), ("주말", 2)] { writeln!(md, "| {lab} | {} | {} |", fm(&build(k, 0, d1)), fm(&build(k, d1, i64::MAX))).unwrap(); }
    std::fs::write(format!("{}/nightrev.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 주말 큰 4h 움직임 되돌림 매매 (docs/prereg/weekend_reversal_tail_trade_20261213.md)
///   rtresearch wktail <m1t 폴더> <출력 폴더>
pub fn run_wktail(a: &[String]) {
    const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    const DAY: i64 = 86_400_000;
    const MIN: i64 = 60_000;
    let d1 = rtbase::days_from_civil(2026, 8, 23) * DAY;
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let dow = |t: i64| (t.div_euclid(DAY) + 4).rem_euclid(7);
    let ok_wk = |t: i64| { let d = dow(t); (d == 6 || d == 0) && { let mon = (t.div_euclid(DAY) + if d == 6 { 2 } else { 1 }) * DAY; t + 4 * HOUR <= mon } };
    let ms: Vec<M> = SYMS.iter().map(|s| M::load(&format!("{}/m1t_{s}.txt", a[0]))).collect();
    // 종목별 사건: (τ, x, 큰가)
    let evs: Vec<Vec<(i64, f64)>> = ms.iter().enumerate().map(|(k, m)| {
        let px = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN };
        let mut all: Vec<(i64, f64)> = vec![];
        let mut t = crate::zzentry::t0_of(SYMS[k]).div_euclid(HOUR) * HOUR;
        while t + 4 * HOUR + 10 * MIN <= END { if ok_wk(t) { let x = px(t) - px(t - 4 * HOUR); if x.is_finite() { all.push((t, x)) } } t += HOUR; }
        all.iter().filter_map(|&(t, x)| {
            let lo = all.partition_point(|e| e.0 < t - 8 * 7 * DAY); let hi = all.partition_point(|e| e.0 < t - 2 * DAY);
            if hi < lo + 100 { return None }
            let mut v: Vec<f64> = all[lo..hi].iter().map(|e| e.1.abs()).collect(); v.sort_by(|a, b| a.total_cmp(b));
            if x.abs() >= v[(v.len() * 9) / 10] { Some((t, x)) } else { None }
        }).collect()
    }).collect();
    // 모의: 방향 함수 → 거래 (종목, 날, τ, 비용 전 bp(P0→X), 후보 bp)
    let sim = |sg: &dyn Fn(usize, usize) -> f64| -> Vec<(usize, i64, i64, f64, f64)> {
        let mut out = vec![];
        for (k, m) in ms.iter().enumerate() {
            let mut free = i64::MIN;
            for (q, &(t, _)) in evs[k].iter().enumerate() {
                if t < free { continue }
                let (Some(i0), Some(i1)) = (m.at(t), m.at(t + 4 * HOUR)) else { continue };
                let s = sg(k, q); let p0 = m.c[i0];
                if !(i0 + 1..=i0 + 30).any(|j| m.real[j] && if s > 0.0 { m.l[j] < p0 } else { m.h[j] > p0 }) { continue }
                let x = m.c[i1];
                let mk = (i1 + 1..=i1 + 5).any(|j| m.real[j] && if s > 0.0 { m.h[j] > x } else { m.l[j] < x });
                let g = s * (x / p0 - 1.0) * 1e4;
                out.push((k, t.div_euclid(DAY), t, g, s * ((if mk { x } else { m.c[i1 + 5] }) / p0 - 1.0) * 1e4 - if mk { 0.0 } else { 5.0 }));
                free = t + 4 * HOUR + 5 * MIN;
            }
        }
        out
    };
    let main = sim(&|k, q| -evs[k][q].1.signum());
    let part = |v: &[(usize, i64, i64, f64, f64)], lo: i64, hi: i64| -> Vec<(usize, i64, i64, f64, f64)> { v.iter().filter(|r| r.2 >= lo && r.2 < hi).copied().collect() };
    let (des, con) = (part(&main, 0, d1), part(&main, d1, END));
    let st = |v: &[(usize, i64, i64, f64, f64)]| mean(&v.iter().map(|r| r.3 - 10.0).collect::<Vec<_>>());
    let cd = |v: &[(usize, i64, i64, f64, f64)]| mean(&v.iter().map(|r| r.4).collect::<Vec<_>>());
    // 엄격 날 블록 부트
    let days: Vec<i64> = { let mut d: Vec<i64> = main.iter().map(|r| r.1).collect(); d.sort(); d.dedup(); d };
    let byd: BTreeMap<i64, Vec<f64>> = { let mut b: BTreeMap<i64, Vec<f64>> = BTreeMap::new(); for r in &main { b.entry(r.1).or_default().push(r.3 - 10.0) } b };
    let mut rng = Rng(0x7a1_2026_1213);
    let mut bs: Vec<f64> = (0..2000).map(|_| { let v: Vec<f64> = (0..days.len()).flat_map(|_| byd[&days[rng.next(days.len())]].clone()).collect(); mean(&v) }).collect();
    bs.sort_by(|x, y| x.total_cmp(y));
    let strict_pass = st(&main) > 0.0 && bs[50] > 0.0 && st(&con) > 0.0;
    let per_sym = |v: &[(usize, i64, i64, f64, f64)], k: usize| -> (f64, usize) { let w: Vec<f64> = v.iter().filter(|r| r.0 == k).map(|r| r.4).collect(); (mean(&w), w.len()) };
    let good = (0..5).filter(|&k| per_sym(&des, k).0 > 0.0 && per_sym(&con, k).0 > 0.0).count();
    let actual = cd(&main);
    let rnd: Vec<f64> = (0..300).map(|_| { let sg: Vec<Vec<f64>> = evs.iter().map(|e| e.iter().map(|_| if rng.next(2) == 0 { 1.0 } else { -1.0 }).collect()).collect(); cd(&sim(&|k, q| sg[k][q])) }).collect();
    let qn = rnd.iter().filter(|&&x| x < actual).count() as f64 / 3.0;
    let cand_pass = cd(&des) > 0.0 && cd(&con) > 0.0 && good * 2 >= 5 && qn >= 50.0;
    let lo_only = |v: &[(usize, i64, i64, f64, f64)], s: f64| mean(&v.iter().map(|r| { let m = &ms[r.0]; let (i0, i1) = (m.at(r.2).unwrap(), m.at(r.2 + 4 * HOUR).unwrap()); s * (m.c[i1] / m.c[i0] - 1.0) * 1e4 }).collect::<Vec<_>>());
    let mut md = format!("# 주말 큰 4h 움직임 되돌림 매매 결과 원표 (사전등록 docs/prereg/weekend_reversal_tail_trade_20261213.md)\n\n## 판정 (bp/거래 · 5종목 모음)\n\n| 등급 | 설계 ({}건) | 확인 ({}건) | 전 구간 | 결과 |\n|---|---|---|---|---|\n", des.len(), con.len());
    writeln!(md, "| 엄격(10bp) | {:+.2} | {:+.2} | {:+.2} [{:+.2}, {:+.2}] | {} |", st(&des), st(&con), st(&main), bs[50], bs[1949], if strict_pass { "통과" } else { "불통과" }).unwrap();
    writeln!(md, "| 통과 후보(메이커 0) | {:+.2} | {:+.2} | {actual:+.2} · 무작위 분위 {qn:.0} · 두 구간 + 종목 {good}/5 | {} |\n", cd(&des), cd(&con), if cand_pass { "통과" } else { "불통과" }).unwrap();
    md += "## 종목별 (후보 bp · 건)\n\n| 종목 | 설계 | 확인 |\n|---|---|---|\n";
    for k in 0..5 { let (a1, n1) = per_sym(&des, k); let (a2, n2) = per_sym(&con, k); writeln!(md, "| {} | {a1:+.2} ({n1}) | {a2:+.2} ({n2}) |", &SYMS[k][..SYMS[k].len() - 4]).unwrap(); }
    writeln!(md, "\n## 대조 (같은 τ · 비용 전 bp)\n\n| | 설계 | 확인 |\n|---|---|---|\n| 모델(되돌림) | {:+.2} | {:+.2} |\n| 롱만 | {:+.2} | {:+.2} |\n| 숏만 | {:+.2} | {:+.2} |", mean(&des.iter().map(|r| r.3).collect::<Vec<_>>()), mean(&con.iter().map(|r| r.3).collect::<Vec<_>>()), lo_only(&des, 1.0), lo_only(&con, 1.0), lo_only(&des, -1.0), lo_only(&con, -1.0)).unwrap();
    std::fs::write(format!("{}/wktail.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 현물 ETF 마감 프리미엄 → 24h (docs/prereg/etf_close_premium_20261213.md)
///   rtresearch etfprem <fwd_mfe6 폴더(repro · etfprem_raw · etfflow_raw)> <출력 폴더>
pub fn run_etfprem(a: &[String]) {
    const DAY: i64 = 86_400_000;
    let d1 = rtbase::days_from_civil(2026, 8, 23);
    let fwd = a.get(2).map(|s| s.as_str()) == Some("fwd");
    let et = |d: i64, h: i64, m: i64| crate::optfree::et_ms(d, h, m);
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    // 행 = (날, x, z, y, 흐름 z)
    let mut rows: Vec<Vec<(i64, f64, f64, f64, f64)>> = vec![];
    let mut med_abs = vec![];
    for (etf, s, fc) in [("ETHA", "ETHUSDT", "ETH"), ("IBIT", "BTCUSDT", "BTC")] {
        let px: Vec<(i64, f64)> = std::fs::read_to_string(format!("{}/etfprem_raw/{etf}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[1].parse::<f64>().unwrap()) }).collect();
        let fl: Vec<(i64, f64)> = std::fs::read_to_string(format!("{}/etfflow_raw/{fc}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[1].parse::<f64>().unwrap()) }).collect();
        let fz: BTreeMap<i64, f64> = (20..fl.len()).filter_map(|k| { let sc = fl[k - 20..k].iter().map(|x| x.1.abs()).sum::<f64>() / 20.0; if sc > 0.0 { Some((fl[k].0, fl[k].1 / sc)) } else { None } }).collect();
        let m = M::load(&format!("{}/repro/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        let q: Vec<(i64, f64)> = px.iter().map(|&(d, c)| (d, c.ln() - lp(et(d, 16, 0)))).filter(|x| x.1.is_finite()).collect();
        let mut o = vec![];
        for k in 1..q.len() {
            if (q[k].1 - q[k - 1].1).abs() > 0.05 { continue }
            let mut w: Vec<f64> = q[k.saturating_sub(20)..k].iter().map(|x| x.1).collect();
            if w.len() < 15 { continue }
            w.sort_by(|a, b| a.total_cmp(b));
            let x = q[k].1 - w[w.len() / 2];
            let tau = et(q[k].0, 16, 5);
            if tau + DAY > if fwd { i64::MAX } else { END } { break }
            let (z, y) = (lp(tau) - lp(tau - DAY), lp(tau + DAY) - lp(tau));
            if z.is_finite() && y.is_finite() { o.push((q[k].0, x, z, y, fz.get(&q[k].0).copied().unwrap_or(f64::NAN))) }
        }
        let mut ab: Vec<f64> = o.iter().map(|r| r.1.abs() * 1e4).collect(); ab.sort_by(|a, b| a.total_cmp(b));
        med_abs.push(ab[ab.len() / 2]);
        eprintln!("{etf}: 날 {} · 행 {}", q.len(), o.len());
        rows.push(o);
    }
    let part = |lo: i64, hi: i64, ctl: bool| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| { let v: Vec<(i64, f64, f64, f64)> = u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.0, r.1, r.2, r.3)).collect(); if ctl { partial_ser(&v) } else { v.iter().map(|r| (r.0, r.1, r.3)).collect() } }).collect() };
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { v.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect() };
    if fwd {
        // 전진(docs/prereg/etf_close_premium_reverse_fwd_20261213.md): 반대 부호 가설 · x 뒤집어 day_pool
        if rows.iter().any(|u| u.iter().filter(|r| r.0 >= rtbase::days_from_civil(2026, 12, 7)).count() < 20) { println!("전진 etfprem: 자료 부족(종목당 20일 미만) · 판정 보류"); return }
        let p: Vec<Vec<(i64, f64, f64)>> = part(rtbase::days_from_civil(2026, 12, 7), i64::MAX, true).into_iter().map(|u| u.into_iter().map(|r| (r.0, -r.1, r.2)).collect()).collect();
        let (e, pv, se, per, h1, h2, n) = day_pool(&p, 0xe7b_2027_0307);
        println!("전진 etfprem 반대 부호: −편 IC {e:+.4} · 단측 p {pv:.4} · se {se:.4} · ETH {:+.4} · BTC {:+.4} · 반 {h1:+.4}/{h2:+.4} · {n}일 · 통과 = p<.10 + 두 종목 > 0 + 반 같은 부호 → {}", per[0], per[1], if pv < 0.10 && per[0] > 0.0 && per[1] > 0.0 && h1 * h2 > 0.0 { "통과" } else { "불통과" });
        return;
    }
    let fm = |v: &[f64]| format!("{:+.4} (ETH {:+.4} · BTC {:+.4})", (v[0] + v[1]) / 2.0, v[0], v[1]);
    let des = pt(&part(0, d1, true));
    let dm = (des[0] + des[1]) / 2.0;
    let mut md = format!("# 현물 ETF 마감 프리미엄 → 24h 결과 원표 (사전등록 docs/prereg/etf_close_premium_20261213.md)\n\n## 설계 (~ 2026-08-21) · 편 IC\n\n{}\n\n", fm(&des));
    if !(dm > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let (e, p, se, per, h1, h2, n) = day_pool(&part(d1, i64::MAX, true), 0xe7a_2026_1213);
        writeln!(md, "## 주 판정 — 확인 (2026-08-24 ~ · {n}일)\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH · BTC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {:+.4} · {:+.4} | {h1:+.4} · {h2:+.4} |\n", phi(dm / se - 1.2816) * 100.0, per[0], per[1]).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 통제 없는 IC | {} | {} |", fm(&pt(&part(0, d1, false))), fm(&pt(&part(d1, i64::MAX, false)))).unwrap();
    let fc = |lo: i64, hi: i64| -> Vec<f64> { rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 >= lo && r.0 < hi && r.4.is_finite()).map(|r| (r.1, r.4)).collect::<Vec<_>>())).collect() };
    writeln!(md, "| x ↔ 같은 날 Farside 흐름 | {} | {} |", fm(&fc(0, d1)), fm(&fc(d1, i64::MAX))).unwrap();
    writeln!(md, "| 중앙 |x| (bp) | ETH {:.1} · BTC {:.1} | |", med_abs[0], med_abs[1]).unwrap();
    std::fs::write(format!("{}/etfprem.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 주간 옵션 만기 전후 24h 되돌림 (docs/prereg/option_expiry_reversal_20261213.md)
///   rtresearch opex <m1t 폴더> <출력 폴더>
pub fn run_opex(a: &[String]) {
    const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    const DAY: i64 = 86_400_000;
    let d1 = rtbase::days_from_civil(2026, 8, 23);
    let etf0 = [rtbase::days_from_civil(2024, 7, 23), rtbase::days_from_civil(2024, 1, 11)];
    let ms: Vec<M> = SYMS.iter().map(|s| M::load(&format!("{}/m1t_{s}.txt", a[0]))).collect();
    let dw = |d: i64| (d + 4).rem_euclid(7); // 0 = 일 · 5 = 금
    // sel: 0 = 금(만기) · 1 = 월~목 · 2 = 코인 월간 만기(마지막 금)
    let build = |sel: u8, lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> {
        ms.iter().enumerate().filter(|(k, _)| sel != 2 || *k < 2).map(|(k, m)| {
            let px = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN };
            let start = if k < 2 { etf0[k] } else { crate::zzentry::t0_of(SYMS[k]) / DAY + 1 };
            let mut o = vec![];
            for d in start.max(lo)..hi.min(END / DAY + 1) {
                let ok = match sel { 0 => dw(d) == 5, 1 => (1..=4).contains(&dw(d)), _ => dw(d) == 5 && rtbase::civil_from_days(d + 7).1 != rtbase::civil_from_days(d).1 };
                if !ok { continue }
                let t = if k < 2 { d * DAY + 8 * HOUR } else { crate::optfree::et_ms(d, 16, 0) };
                if t + DAY > END { continue }
                let (x, y) = (px(t) - px(t - DAY), px(t + DAY) - px(t));
                if x.is_finite() && y.is_finite() { o.push((d, -x, y)) }
            }
            o
        }).collect()
    };
    let per = |p: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { p.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect() };
    let mn = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let fm = |p: &[Vec<(i64, f64, f64)>]| { let v = per(p); format!("{:+.4} · {}", mn(&v), v.iter().zip(p).map(|(x, u)| format!("{x:+.3}({})", u.len())).collect::<Vec<_>>().join(" · ")) };
    let dp = build(0, 0, d1);
    let dm = mn(&per(&dp));
    let mut md = format!("# 주간 옵션 만기 전후 24h 되돌림 결과 원표 (사전등록 docs/prereg/option_expiry_reversal_20261213.md)\n\n값은 −IC(+ = 되돌림) · 종목 순서 ETH · BTC · SOXL · QQQ · SPY · 괄호 = 행 수\n\n## 설계 (~ 2026-08-22)\n\n만기(금) {}\n\n월~목 대조 {}\n\n", fm(&dp), fm(&build(1, 0, d1)));
    if !(dm > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let (e, p, se, pv, h1, h2, n) = day_pool(&build(0, d1, i64::MAX), 0x0e5_2026_1213);
        let ctl = mn(&per(&build(1, d1, i64::MAX)));
        let pass = p < 0.10 && pv.iter().filter(|&&x| x > 0.0).count() * 2 >= pv.len() && h1 * h2 > 0.0 && e > ctl;
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ · 날 {n})\n\n| 묶음 −IC | 단측 p | se | 검정력 설계 | 종목별 | 앞 반 · 뒤 반 | 월~목 대조 | 결과 |\n|---|---|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} | {ctl:+.4} | {} |\n", phi(dm / se - 1.2816) * 100.0, pv.iter().map(|x| format!("{x:+.3}")).collect::<Vec<_>>().join(" · "), if pass { "통과" } else { "불통과" }).unwrap();
        writeln!(md, "확인 월~목 대조 {}\n", fm(&build(1, d1, i64::MAX))).unwrap();
    }
    writeln!(md, "\n## 보조 (판정에 안 씀) · 코인 월간 만기\n\n설계 {} · 확인 {}", fm(&build(2, 0, d1)), fm(&build(2, d1, i64::MAX))).unwrap();
    std::fs::write(format!("{}/opex.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 호가 불균형 60분 IC 주말 − 평일 (docs/prereg/bookdepth_weekend_interaction_20261214.md)
///   rtresearch bdwk <m1t> <옛 parquet> <bd 폴더> <출력 폴더>
pub fn run_bdwk(a: &[String]) {
    const SYMS: [&str; 2] = ["ETHUSDT", "BTCUSDT"];
    const MINUTE: i64 = 60_000;
    const DAY: i64 = 86_400_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * DAY;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    // 행 = (τ, 날, imb, y60)
    let mut rows: Vec<Vec<(i64, i64, f64, f64)>> = vec![];
    for s in SYMS {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let (ts, _) = bd_snaps(&a[1], &a[2], s);
        let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
        let mut o = vec![];
        let mut tau = d0;
        while tau + 60 * MINUTE <= END {
            let k = ts.partition_point(|x| x.0 <= tau - MINUTE);
            if k > 0 && ts[k - 1].0 >= tau - 10 * MINUTE {
                let y = px(tau + 60 * MINUTE) / px(tau) - 1.0;
                if y.is_finite() { o.push((tau, tau.div_euclid(DAY), ts[k - 1].1, y)) }
            }
            tau += 15 * MINUTE;
        }
        eprintln!("{s}: 행 {}", o.len());
        rows.push(o);
    }
    let wk = |t: i64| { let w = (t.div_euclid(DAY) + 4).rem_euclid(7); w == 6 || w == 0 };
    let rth = |t: i64| { let h = t.rem_euclid(DAY); h >= 13 * HOUR + 30 * MINUTE && h < 20 * HOUR };
    let ser = |lo: i64, hi: i64, f: &dyn Fn(i64) -> bool| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().filter(|r| r.0 >= lo && r.0 < hi && f(r.0)).map(|r| (r.1, r.2, r.3)).collect()).collect() };
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let mut rng = Rng(0xbd_77c_2026_1214);
    let mut cmp = |lo: i64, hi: i64, f: &dyn Fn(i64) -> bool, g: &dyn Fn(i64) -> bool| {
        let (a1, _, s1, p1, _, _, _) = pool_ic(&ser(lo, hi, f), &[0, 1], 1.0, &mut rng);
        let (a2, _, s2, p2, _, _, _) = pool_ic(&ser(lo, hi, g), &[0, 1], 1.0, &mut rng);
        let sd = (s1 * s1 + s2 * s2).sqrt();
        (a1, a2, a1 - a2, sd, 1.0 - phi((a1 - a2) / sd), p1, p2)
    };
    let fmt = |r: &(f64, f64, f64, f64, f64, Vec<f64>, Vec<f64>)| format!("| {:+.4} | {:+.4} | {:+.4} | {:.4} | {:.4} | ETH {:+.4} · BTC {:+.4} |", r.0, r.1, r.2, r.3, r.4, r.5[0] - r.6[0], r.5[1] - r.6[1]);
    let des = cmp(d0, d1, &wk, &|t| !wk(t));
    let mut md = String::from("# 호가 불균형 60분 IC 주말 − 평일 결과 원표 (사전등록 docs/prereg/bookdepth_weekend_interaction_20261214.md)\n\n| 구간 | IC 주말 | IC 평일 | D | se_D | 단측 p | 종목별 D |\n|---|---|---|---|---|---|---|\n");
    writeln!(md, "{}", fmt(&des).replacen("| ", "| 설계 | ", 1)).unwrap();
    if !(des.2 > 0.0) { md += "\n설계 D ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let c = cmp(d1, END, &wk, &|t| !wk(t));
        writeln!(md, "{}", fmt(&c).replacen("| ", "| **확인** | ", 1)).unwrap();
        let pass = c.4 < 0.10 && c.5[0] > c.6[0] && c.5[1] > c.6[1];
        writeln!(md, "\n검정력(설계 D / 확인 se_D) {:.0}% · 결과 {}", phi(des.2 / c.3 - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    md += "\n## 보조 — 평일 안 미국 정규장(13:30~20:00 UTC) − 그 밖 (판정에 안 씀)\n\n| 구간 | IC 정규장 | IC 그 밖 | D | se_D | 단측 p | 종목별 D |\n|---|---|---|---|---|---|---|\n";
    for (lab, lo, hi) in [("설계", d0, d1), ("확인", d1, END)] {
        let r = cmp(lo, hi, &|t| !wk(t) && rth(t), &|t| !wk(t) && !rth(t));
        writeln!(md, "{}", fmt(&r).replacen("| ", &format!("| {lab} | "), 1)).unwrap();
    }
    std::fs::write(format!("{}/bdwk.md", a[3]), &md).unwrap();
    println!("{md}");
}

/// 미국 ETF 밤사이 수익 프리미엄 (docs/prereg/overnight_premium_etf_20261214.md)
///   rtresearch onprem <fwd_mfe6 폴더(etfon_raw · repro)> <출력 폴더>
pub fn run_onprem(a: &[String]) {
    const ETFS: [&str; 3] = ["SPY", "QQQ", "SOXL"];
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let (c0, c9) = (rtbase::days_from_civil(2016, 1, 1), rtbase::days_from_civil(2026, 12, 12));
    // 날 → [ETF 별 (on, id)]
    let mut by: BTreeMap<i64, [Option<(f64, f64)>; 3]> = BTreeMap::new();
    let mut dropped = [0usize; 3];
    for (k, e) in ETFS.iter().enumerate() {
        let rows: Vec<(i64, f64, f64)> = std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[1].parse().unwrap(), w[2].parse().unwrap()) }).collect();
        for i in 1..rows.len() {
            let (on, id) = ((rows[i].1 / rows[i - 1].2).ln() * 1e4, (rows[i].2 / rows[i].1).ln() * 1e4);
            if on.abs() > 2500.0 || id.abs() > 2500.0 || !on.is_finite() || !id.is_finite() { dropped[k] += 1; continue }
            by.entry(rows[i].0).or_insert([None; 3])[k] = Some((on, id));
        }
    }
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    if a.get(2).map(|s| s.as_str()) == Some("fwd") {
        // 전진(docs/prereg/overnight_premium_fwd_20261214.md): 바이낸스 주식 선물 · 2026-12-07 이후 ETF 거래일 · 장외 16:00 → 다음 거래일 09:31 ET · 장중 09:31 → 16:00
        let f0 = rtbase::days_from_civil(2026, 12, 7);
        let (mut on, mut id, mut lines) = (vec![], vec![], String::new());
        for (k, s) in ["SPYUSDT", "QQQUSDT", "SOXLUSDT"].iter().enumerate() {
            let m = M::load(&format!("{}/repro/m1t_{s}.txt", a[0]));
            let lp = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN };
            let ds: Vec<i64> = by.keys().copied().filter(|&d| d >= f0 && by[&d][k].is_some()).collect();
            let et = |d, h, mi| crate::optfree::et_ms(d, h, mi);
            let o: Vec<f64> = ds.windows(2).map(|w| (lp(et(w[1], 9, 31)) - lp(et(w[0], 16, 0))) * 1e4).filter(|x| x.is_finite()).collect();
            let i: Vec<f64> = ds.iter().map(|&d| (lp(et(d, 16, 0)) - lp(et(d, 9, 31))) * 1e4).filter(|x| x.is_finite()).collect();
            lines += &format!("{s} 장외 {:+.2} ({}밤) · 장중 {:+.2} ({}일) · ", mean(&o), o.len(), mean(&i), i.len());
            on.push(mean(&o)); id.push(mean(&i));
        }
        let (po, pi) = (mean(&on), mean(&id));
        let pass = po > 0.0 && po > pi && on.iter().filter(|&&x| x > 0.0).count() >= 2 && on.iter().all(|x| x.is_finite());
        println!("전진 onprem: {lines}묶음 장외 {po:+.2} · 장중 {pi:+.2} → {}", if pass { "통과" } else { "불통과" });
        return;
    }
    // 구간 통계: ETF 별 평균(on 또는 id, 비용 c 뺌) · 묶음 = 같은 가중
    let stat = |days: &[i64], which: u8, cost: f64| -> (f64, [f64; 3]) {
        let mut per = [0.0; 3];
        for k in 0..3 { per[k] = mean(&days.iter().filter_map(|d| by[d][k]).map(|r| if which == 0 { r.0 } else { r.1 } - cost).collect::<Vec<_>>()) }
        let ok: Vec<f64> = per.iter().copied().filter(|x| x.is_finite()).collect();
        (mean(&ok), per)
    };
    let days_in = |lo: i64, hi: i64| -> Vec<i64> { by.range(lo..hi).map(|(d, _)| *d).collect() };
    let (dd, cd) = (days_in(0, c0), days_in(c0, c9));
    // 주 블록 재표집
    let boot = |days: &[i64], f: &dyn Fn(&[i64]) -> f64, seed: u64| -> Vec<f64> {
        let mut wk: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
        for &d in days { wk.entry((d + 3).div_euclid(7)).or_default().push(d) }
        let ws: Vec<&Vec<i64>> = wk.values().collect();
        let mut rng = Rng(seed);
        let mut v: Vec<f64> = (0..2000).map(|_| { let pick: Vec<i64> = (0..ws.len()).flat_map(|_| ws[rng.next(ws.len())].iter().copied()).collect(); f(&pick) }).collect();
        v.sort_by(|x, y| x.total_cmp(y));
        v
    };
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let f3 = |p: [f64; 3]| format!("SPY {:+.2} · QQQ {:+.2} · SOXL {:+.2}", p[0], p[1], p[2]);
    let (don, dpon) = stat(&dd, 0, 0.0);
    let (did, dpid) = stat(&dd, 1, 0.0);
    let mut md = format!("# 미국 ETF 밤사이 수익 프리미엄 결과 원표 (사전등록 docs/prereg/overnight_premium_etf_20261214.md)\n\n빠진 날(|r|>25%): SPY {} · QQQ {} · SOXL {}\n\n## 설계 (2000~2015 · {}일) bp/밤\n\n| | 묶음 | ETF 별 |\n|---|---|---|\n| 장외 | {don:+.2} | {} |\n| 장중 | {did:+.2} | {} |\n\n", dropped[0], dropped[1], dropped[2], dd.len(), f3(dpon), f3(dpid));
    if !(don > 0.0) { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let (con, cpon) = stat(&cd, 0, 0.0);
        let (cid, cpid) = stat(&cd, 1, 0.0);
        let b = boot(&cd, &|p| stat(p, 0, 0.0).0, 0x0b_2026_1214);
        let se = { let m = mean(&b); (b.iter().map(|x| (x - m).powi(2)).sum::<f64>() / b.len() as f64).sqrt() };
        let p = b.iter().filter(|&&x| x <= 0.0).count() as f64 / b.len() as f64;
        let half = cd.len() / 2;
        let (h1, h2) = (stat(&cd[..half], 0, 0.0).0, stat(&cd[half..], 0, 0.0).0);
        let pred = p < 0.10 && cpon.iter().filter(|&&x| x > 0.0).count() >= 2 && h1 * h2 > 0.0 && con > cid;
        writeln!(md, "## 주 판정 — 확인 (2016~ · {}일)\n\n| | 묶음 | ETF 별 |\n|---|---|---|\n| 장외 | **{con:+.2}** | {} |\n| 장중 | {cid:+.2} | {} |\n\n- 예측: 단측 p {p:.4} · se {se:.2} · 앞 반 {h1:+.2} · 뒤 반 {h2:+.2} · 검정력 {:.0}% → **{}**", cd.len(), f3(cpon), f3(cpid), phi(don / se - 1.2816) * 100.0, if pred { "통과" } else { "불통과" }).unwrap();
        let all: Vec<i64> = by.range(..c9).map(|(d, _)| *d).collect();
        let bs = boot(&all, &|p| stat(p, 0, 10.0).0, 0x0c_2026_1214);
        let st = stat(&all, 0, 10.0).0;
        writeln!(md, "- 매매 엄격(10bp · 전 구간): {st:+.2} bp/밤 [{:+.2}, {:+.2}] · 확인 {:+.2} → **{}**", bs[50], bs[1949], con - 10.0, if st > 0.0 && bs[50] > 0.0 && con > 10.0 { "통과" } else { "불통과" }).unwrap();
        let good = (0..3).filter(|&k| dpon[k] > 0.0 && cpon[k] > 0.0).count();
        writeln!(md, "- 매매 후보(비용 0): 설계 {don:+.2} · 확인 {con:+.2} · 두 구간 + ETF {good}/3 · 장중 롱 대조 설계 {did:+.2} · 확인 {cid:+.2} → **{}**\n", if don > 0.0 && con > 0.0 && good >= 2 && don > did && con > cid { "통과" } else { "불통과" }).unwrap();
        md += "## 보조 — 확인 연도별 장외 묶음 (bp/밤)\n\n";
        for y in 2016..=2026 { let ds = days_in(rtbase::days_from_civil(y, 1, 1), rtbase::days_from_civil(y + 1, 1, 1).min(c9)); write!(md, "{y} {:+.1} · ", stat(&ds, 0, 0.0).0).unwrap(); }
        md += "\n";
    }
    // 보조: 바이낸스 주식 선물 장외(16:00 → 다음 거래일 09:30 ET)
    md += "\n## 보조 — 바이낸스 주식 선물 장외 (펀딩 미포함 · bp/밤)\n\n";
    for (k, s) in ["SPYUSDT", "QQQUSDT", "SOXLUSDT"].iter().enumerate() {
        let m = M::load(&format!("{}/repro/m1t_{s}.txt", a[0]));
        let lp = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN };
        let ds: Vec<i64> = by.keys().copied().filter(|&d| d * 86_400_000 > crate::zzentry::t0_of(s) && by[&d][k].is_some()).collect();
        let v: Vec<f64> = ds.windows(2).filter_map(|w| { let r = (lp(crate::optfree::et_ms(w[1], 9, 31)) - lp(crate::optfree::et_ms(w[0], 16, 0))) * 1e4; r.is_finite().then_some(r) }).collect();
        let e: Vec<f64> = ds.windows(2).filter_map(|w| by[&w[1]][k].map(|r| r.0)).collect();
        writeln!(md, "- {s}: {:+.2} ({}밤) · 같은 기간 ETF 장외 {:+.2}", mean(&v), v.len(), mean(&e)).unwrap();
    }
    std::fs::write(format!("{}/onprem.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 코인 미국 정규장/장외 쪼개기 (docs/prereg/crypto_us_session_split_20261214.md)
///   rtresearch cronprem <fwd_mfe6 폴더(etfon_raw · repro)> <출력 폴더>
pub fn run_cronprem(a: &[String]) {
    const SYMS: [&str; 2] = ["ETHUSDT", "BTCUSDT"];
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let et = |d: i64, h: i64, m: i64| crate::optfree::et_ms(d, h, m);
    let td: Vec<i64> = std::fs::read_to_string(format!("{}/etfon_raw/SPY.tsv", a[0])).unwrap().lines().map(|l| pd(l.split('\t').next().unwrap())).collect();
    let etf0 = [rtbase::days_from_civil(2024, 7, 23), rtbase::days_from_civil(2024, 1, 11)];
    let fwd = a.get(2).map(|s| s.as_str()) == Some("fwd");
    let (c0, c9) = (rtbase::days_from_civil(2026, 8, 22), if fwd { i64::MAX } else { rtbase::days_from_civil(2026, 12, 5) });
    // 종목별 날 → (on, id, 평일 밤인가)
    let mut by: Vec<BTreeMap<i64, (f64, f64, bool)>> = vec![];
    for (k, s) in SYMS.iter().enumerate() {
        let m = M::load(&format!("{}/repro/m1t_{s}.txt", a[0]));
        let lp = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN };
        let mut b = BTreeMap::new();
        for w in td.windows(2) {
            if w[0] < etf0[k] || w[1] >= c9 { continue }
            let (on, id) = ((lp(et(w[1], 9, 30)) - lp(et(w[0], 16, 0))) * 1e4, (lp(et(w[1], 16, 0)) - lp(et(w[1], 9, 30))) * 1e4);
            if on.is_finite() && id.is_finite() { b.insert(w[1], (on, id, w[1] - w[0] == 1)); }
        }
        by.push(b);
    }
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    // f: (on, id) → 값 · 날 목록 → [종목 평균] · 묶음
    let st = |days: &[i64], f: &dyn Fn(&(f64, f64, bool)) -> Option<f64>| -> (f64, [f64; 2]) {
        let per = [0, 1].map(|k| mean(&days.iter().filter_map(|d| by[k].get(d)).filter_map(f).collect::<Vec<_>>()));
        (mean(&per.iter().copied().filter(|x| x.is_finite()).collect::<Vec<_>>()), per)
    };
    let all: Vec<i64> = { let mut v: Vec<i64> = by.iter().flat_map(|b| b.keys().copied()).collect(); v.sort(); v.dedup(); v };
    let part = |lo: i64, hi: i64| -> Vec<i64> { all.iter().copied().filter(|&d| d >= lo && d < hi).collect() };
    let (dd, cd) = (part(0, c0), part(c0, c9));
    let boot = |days: &[i64], f: &dyn Fn(&[i64]) -> f64, seed: u64| -> Vec<f64> {
        let mut wk: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
        for &d in days { wk.entry((d + 3).div_euclid(7)).or_default().push(d) }
        let ws: Vec<&Vec<i64>> = wk.values().collect();
        let mut rng = Rng(seed);
        let mut v: Vec<f64> = (0..2000).map(|_| { let p: Vec<i64> = (0..ws.len()).flat_map(|_| ws[rng.next(ws.len())].iter().copied()).collect(); f(&p) }).collect();
        v.sort_by(|x, y| x.total_cmp(y)); v
    };
    if fwd {
        // 전진(docs/prereg/crypto_us_session_split_fwd_20261214.md): 2026-12-07 이후 · 장외 − 장중 > 0
        let fd = part(rtbase::days_from_civil(2026, 12, 7), i64::MAX);
        if fd.len() < 20 { println!("전진 cronprem: 자료 부족({}일) · 판정 보류", fd.len()); return }
        let (e, per) = st(&fd, &|r| Some(r.0 - r.1));
        let b = boot(&fd, &|p| st(p, &|r| Some(r.0 - r.1)).0, 0xc7_2027_0307);
        let p = b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
        let h = fd.len() / 2;
        let (h1, h2) = (st(&fd[..h], &|r| Some(r.0 - r.1)).0, st(&fd[h..], &|r| Some(r.0 - r.1)).0);
        println!("전진 cronprem: 장외 − 장중 {e:+.2} bp/날 (ETH {:+.2} · BTC {:+.2}) · 단측 p {p:.4} · 반 {h1:+.2}/{h2:+.2} · {}일 → {}", per[0], per[1], fd.len(), if p < 0.10 && per.iter().all(|&x| x > 0.0) && h1 * h2 > 0.0 { "통과" } else { "불통과" });
        return;
    }
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let diff = |r: &(f64, f64, bool)| Some(r.0 - r.1);
    let on = |r: &(f64, f64, bool)| Some(r.0);
    let id = |r: &(f64, f64, bool)| Some(r.1);
    let f2 = |p: [f64; 2]| format!("ETH {:+.2} · BTC {:+.2}", p[0], p[1]);
    let (ddf, dpdf) = st(&dd, &diff);
    let mut md = format!("# 코인 미국 정규장/장외 쪼개기 결과 원표 (사전등록 docs/prereg/crypto_us_session_split_20261214.md)\n\nbp/날 · 날 수 설계 {} · 확인 {}\n\n| 구간 | 장외 − 장중 | 장외 | 장중 |\n|---|---|---|---|\n| 설계 | {ddf:+.2} ({}) | {:+.2} ({}) | {:+.2} ({}) |\n", dd.len(), cd.len(), f2(dpdf), st(&dd, &on).0, f2(st(&dd, &on).1), st(&dd, &id).0, f2(st(&dd, &id).1));
    if !(ddf > 0.0) { md += "\n설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let (cdf, cpdf) = st(&cd, &diff);
        writeln!(md, "| **확인** | **{cdf:+.2}** ({}) | {:+.2} ({}) | {:+.2} ({}) |", f2(cpdf), st(&cd, &on).0, f2(st(&cd, &on).1), st(&cd, &id).0, f2(st(&cd, &id).1)).unwrap();
        let b = boot(&cd, &|p| st(p, &diff).0, 0xc5_2026_1214);
        let se = { let m = mean(&b); (b.iter().map(|x| (x - m).powi(2)).sum::<f64>() / b.len() as f64).sqrt() };
        let p = b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
        let h = cd.len() / 2;
        let (h1, h2) = (st(&cd[..h], &diff).0, st(&cd[h..], &diff).0);
        let pass = p < 0.10 && cpdf.iter().all(|&x| x > 0.0) && h1 * h2 > 0.0;
        writeln!(md, "\n- 예측: 단측 p {p:.4} · se {se:.2} · 반 {h1:+.2}/{h2:+.2} · 검정력 {:.0}% → **{}**", phi(ddf / se - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    // 매매 (판정은 설계 관문과 무관하게 사전등록대로 계산)
    let alln = part(0, c9);
    let trade = |lab: &str, f: &dyn Fn(&(f64, f64, bool)) -> Option<f64>, g: &dyn Fn(&(f64, f64, bool)) -> Option<f64>, md: &mut String| {
        let stf = |p: &[i64]| st(p, &|r| f(r).map(|x| x - 10.0)).0;
        let bs = boot(&alln, &stf, 0xc6_2026_1214);
        let (s_all, s_con) = (stf(&alln), stf(&cd));
        let (d0, dp) = st(&dd, f); let (c0v, cp) = st(&cd, f);
        let good = (0..2).filter(|&k| dp[k] > 0.0 && cp[k] > 0.0).count();
        let cand = d0 > 0.0 && c0v > 0.0 && good >= 1 && d0 > st(&dd, g).0 && c0v > st(&cd, g).0;
        writeln!(md, "| {lab} | {s_all:+.2} [{:+.2}, {:+.2}] · 확인 {s_con:+.2} → {} | 설계 {d0:+.2} · 확인 {c0v:+.2} · 두 구간 + {good}/2 · 대조 {:+.2}/{:+.2} → {} |", bs[50], bs[1949], if s_all > 0.0 && bs[50] > 0.0 && s_con > 0.0 { "통과" } else { "불통과" }, st(&dd, g).0, st(&cd, g).0, if cand { "통과" } else { "불통과" }).unwrap();
    };
    md += "\n## 매매 (bp/거래)\n\n| 규칙 | 엄격(10bp · 전 구간) | 후보(비용 0) |\n|---|---|---|\n";
    trade("장외 롱(주 판정)", &on, &id, &mut md);
    trade("장중 숏(보조)", &|r| Some(-r.1), &|r| Some(-r.0), &mut md);
    let wd = |r: &(f64, f64, bool)| if r.2 { Some(r.0 - r.1) } else { None };
    writeln!(md, "\n## 보조 — 평일 밤만 장외 − 장중\n\n설계 {:+.2} ({}) · 확인 {:+.2} ({})", st(&dd, &wd).0, f2(st(&dd, &wd).1), st(&cd, &wd).0, f2(st(&cd, &wd).1)).unwrap();
    std::fs::write(format!("{}/cronprem.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// ETF 밤사이 프리미엄 평일 밤 vs 주말 (docs/prereg/overnight_premium_weekday_vs_weekend_20261214.md)
///   rtresearch onwk <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_onwk(a: &[String]) {
    const ETFS: [&str; 3] = ["SPY", "QQQ", "SOXL"];
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let (c0, c9) = (rtbase::days_from_civil(2016, 1, 1), rtbase::days_from_civil(2026, 12, 12));
    // 날 → [ETF 별 (r_on, 평일 밤인가)]
    let mut by: BTreeMap<i64, [Option<(f64, bool)>; 3]> = BTreeMap::new();
    for (k, e) in ETFS.iter().enumerate() {
        let rows: Vec<(i64, f64, f64)> = std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[1].parse().unwrap(), w[2].parse().unwrap()) }).collect();
        for i in 1..rows.len() {
            let on = (rows[i].1 / rows[i - 1].2).ln() * 1e4;
            let id = (rows[i].2 / rows[i].1).ln() * 1e4;
            if on.abs() > 2500.0 || id.abs() > 2500.0 || !on.is_finite() { continue }
            by.entry(rows[i].0).or_insert([None; 3])[k] = Some((on, rows[i].0 - rows[i - 1].0 == 1));
        }
    }
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let st = |days: &[i64]| -> (f64, [f64; 3]) {
        let per = [0, 1, 2].map(|k| { let g = |wd: bool| mean(&days.iter().filter_map(|d| by[d][k]).filter(|r| r.1 == wd).map(|r| r.0).collect::<Vec<_>>()); g(true) - g(false) });
        (mean(&per.iter().copied().filter(|x| x.is_finite()).collect::<Vec<_>>()), per)
    };
    let side = |days: &[i64], wd: bool| -> [f64; 3] { [0, 1, 2].map(|k| mean(&days.iter().filter_map(|d| by[d][k]).filter(|r| r.1 == wd).map(|r| r.0).collect::<Vec<_>>())) };
    // 연 합계(bp/년): 평일 밤만 vs 모든 밤 — 거래일 수로 나눠 252 곱
    let yearly = |days: &[i64], only_wd: bool| -> f64 { mean(&[0, 1, 2].map(|k| { let v: Vec<f64> = days.iter().filter_map(|d| by[d][k]).map(|r| if only_wd && !r.1 { 0.0 } else { r.0 }).collect(); mean(&v) * 252.0 })) };
    let days_in = |lo: i64, hi: i64| -> Vec<i64> { by.range(lo..hi).map(|(d, _)| *d).collect() };
    let (dd, cd) = (days_in(0, c0), days_in(c0, c9));
    let f3 = |p: [f64; 3]| format!("SPY {:+.2} · QQQ {:+.2} · SOXL {:+.2}", p[0], p[1], p[2]);
    let (de, dp) = st(&dd);
    let mut md = format!("# ETF 밤사이 프리미엄 평일 밤 vs 주말 결과 원표 (사전등록 docs/prereg/overnight_premium_weekday_vs_weekend_20261214.md)\n\nbp/밤\n\n| 구간 | 평일 − 주말 | 평일 밤 | 주말·휴일 밤 |\n|---|---|---|---|\n| 설계 | {de:+.2} ({}) | {} | {} |\n", f3(dp), f3(side(&dd, true)), f3(side(&dd, false)));
    if !(de > 0.0) { md += "\n설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let (ce, cp) = st(&cd);
        writeln!(md, "| **확인** | **{ce:+.2}** ({}) | {} | {} |", f3(cp), f3(side(&cd, true)), f3(side(&cd, false))).unwrap();
        let mut wk: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
        for &d in &cd { wk.entry((d + 3).div_euclid(7)).or_default().push(d) }
        let ws: Vec<&Vec<i64>> = wk.values().collect();
        let mut rng = Rng(0x0d_2026_1214);
        let b: Vec<f64> = (0..2000).map(|_| { let p: Vec<i64> = (0..ws.len()).flat_map(|_| ws[rng.next(ws.len())].iter().copied()).collect(); st(&p).0 }).collect();
        let se = { let m = mean(&b); (b.iter().map(|x| (x - m).powi(2)).sum::<f64>() / b.len() as f64).sqrt() };
        let p = b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
        let h = cd.len() / 2;
        let (h1, h2) = (st(&cd[..h]).0, st(&cd[h..]).0);
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let pass = p < 0.10 && cp.iter().filter(|&&x| x > 0.0).count() >= 2 && h1 * h2 > 0.0;
        writeln!(md, "\n- 예측: 단측 p {p:.4} · se {se:.2} · 반 {h1:+.2}/{h2:+.2} · 검정력 {:.0}% → **{}**", phi(de / se - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    let (yw_d, ya_d, yw_c, ya_c) = (yearly(&dd, true), yearly(&dd, false), yearly(&cd, true), yearly(&cd, false));
    writeln!(md, "- 후보(비용 0, bp/년): 평일 밤만 설계 {yw_d:+.0} · 확인 {yw_c:+.0} vs 모든 밤 설계 {ya_d:+.0} · 확인 {ya_c:+.0} → **{}**", if yw_d > ya_d && yw_c > ya_c { "통과" } else { "불통과" }).unwrap();
    std::fs::write(format!("{}/onwk.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 미국 휴장 전날 효과 (docs/prereg/pre_holiday_effect_20261214.md)
///   rtresearch prehol <fwd_mfe6 폴더(etfon_raw · repro)> <출력 폴더>
pub fn run_prehol(a: &[String]) {
    const ETFS: [&str; 3] = ["SPY", "QQQ", "SOXL"];
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let (c0, c9) = (rtbase::days_from_civil(2016, 1, 1), rtbase::days_from_civil(2026, 12, 12));
    let dw = |d: i64| (d + 4).rem_euclid(7); // 5 = 금
    let spy: Vec<i64> = std::fs::read_to_string(format!("{}/etfon_raw/SPY.tsv", a[0])).unwrap().lines().map(|l| pd(l.split('\t').next().unwrap())).collect();
    let pre: std::collections::BTreeSet<i64> = spy.windows(2).filter(|w| { let g = w[1] - w[0]; g >= 2 && !(dw(w[0]) == 5 && g == 3) }).map(|w| w[0]).collect();
    // 날 → [ETF 별 r]
    let mut by: BTreeMap<i64, [Option<f64>; 3]> = BTreeMap::new();
    for (k, e) in ETFS.iter().enumerate() {
        let rows: Vec<(i64, f64)> = std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[2].parse().unwrap()) }).collect();
        for i in 1..rows.len() { let r = (rows[i].1 / rows[i - 1].1).ln() * 1e4; if r.is_finite() && r.abs() <= 2500.0 { by.entry(rows[i].0).or_insert([None; 3])[k] = Some(r) } }
    }
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let per = |days: &[i64], cost: f64| -> [f64; 3] { [0, 1, 2].map(|k| mean(&days.iter().filter_map(|d| by.get(d).and_then(|r| r[k])).map(|x| x - cost).collect::<Vec<_>>())) };
    let pool = |p: [f64; 3]| mean(&p.iter().copied().filter(|x| x.is_finite()).collect::<Vec<_>>());
    let split = |lo: i64, hi: i64| -> (Vec<i64>, Vec<i64>) { let d: Vec<i64> = by.range(lo..hi).map(|(d, _)| *d).collect(); (d.iter().copied().filter(|x| pre.contains(x)).collect(), d.iter().copied().filter(|x| !pre.contains(x)).collect()) };
    let diff = |e: &[i64], o: &[i64]| -> (f64, [f64; 3]) { let (pe, po) = (per(e, 0.0), per(o, 0.0)); let d = [0, 1, 2].map(|k| pe[k] - po[k]); (pool(d), d) };
    let f3 = |p: [f64; 3]| format!("SPY {:+.2} · QQQ {:+.2} · SOXL {:+.2}", p[0], p[1], p[2]);
    let (de, dn) = split(0, c0);
    let (ce, cn) = split(c0, c9);
    let (dd, dp) = diff(&de, &dn);
    let mut rng = Rng(0x7e_2026_1214);
    let mut md = format!("# 미국 휴장 전날 효과 결과 원표 (사전등록 docs/prereg/pre_holiday_effect_20261214.md)\n\nbp/날 · 휴장 전날 수 설계 {} · 확인 {}\n\n| 구간 | 휴장 전날 − 보통 날 | 휴장 전날 평균 | 보통 날 평균 |\n|---|---|---|---|\n| 설계 | {dd:+.2} ({}) | {:+.2} | {:+.2} |\n", de.len(), ce.len(), f3(dp), pool(per(&de, 0.0)), pool(per(&dn, 0.0)));
    if !(dd > 0.0) { md += "\n설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let (cdv, cp) = diff(&ce, &cn);
        writeln!(md, "| **확인** | **{cdv:+.2}** ({}) | {:+.2} | {:+.2} |", f3(cp), pool(per(&ce, 0.0)), pool(per(&cn, 0.0))).unwrap();
        let b: Vec<f64> = (0..2000).map(|_| { let e: Vec<i64> = (0..ce.len()).map(|_| ce[rng.next(ce.len())]).collect(); let o: Vec<i64> = (0..cn.len()).map(|_| cn[rng.next(cn.len())]).collect(); diff(&e, &o).0 }).collect();
        let se = { let m = mean(&b); (b.iter().map(|x| (x - m).powi(2)).sum::<f64>() / b.len() as f64).sqrt() };
        let p = b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
        let h = ce.len() / 2;
        let (h1, h2) = (diff(&ce[..h], &cn).0, diff(&ce[h..], &cn).0);
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let pass = p < 0.10 && cp.iter().filter(|&&x| x > 0.0).count() >= 2 && h1 * h2 > 0.0;
        writeln!(md, "\n- 예측: 단측 p {p:.4} · se {se:.2} · 반 {h1:+.2}/{h2:+.2} · 검정력 {:.0}% → **{}**", phi(dd / se - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    // 매매
    let (ae, _) = split(0, c9);
    let bs = { let mut v: Vec<f64> = (0..2000).map(|_| { let e: Vec<i64> = (0..ae.len()).map(|_| ae[rng.next(ae.len())]).collect(); pool(per(&e, 10.0)) }).collect(); v.sort_by(|x, y| x.total_cmp(y)); v };
    let (sa, sc) = (pool(per(&ae, 10.0)), pool(per(&ce, 10.0)));
    writeln!(md, "- 매매 엄격(10bp): 전 구간 {sa:+.2} [{:+.2}, {:+.2}] · 확인 {sc:+.2} → **{}**", bs[50], bs[1949], if sa > 0.0 && bs[50] > 0.0 && sc > 0.0 { "통과" } else { "불통과" }).unwrap();
    let (pdp, pcp) = (per(&de, 0.0), per(&ce, 0.0));
    let good = (0..3).filter(|&k| pdp[k] > 0.0 && pcp[k] > 0.0).count();
    let act = pool(pcp);
    let q = (0..300).filter(|_| { let r: Vec<i64> = (0..ce.len()).map(|_| cn[rng.next(cn.len())]).collect(); pool(per(&r, 0.0)) < act }).count() as f64 / 3.0;
    writeln!(md, "- 매매 후보(비용 0): 설계 {:+.2} · 확인 {act:+.2} · 두 구간 + ETF {good}/3 · 무작위 보통 날 분위 {q:.0} → **{}**", pool(pdp), if pool(pdp) > 0.0 && act > 0.0 && good >= 2 && q >= 50.0 { "통과" } else { "불통과" }).unwrap();
    // 보조: 코인
    md += "\n## 보조 — ETH·BTC 휴장 전날 24h(16:00→16:00 ET) − 보통 평일\n\n";
    for (s, t0) in [("ETHUSDT", rtbase::days_from_civil(2024, 7, 23)), ("BTCUSDT", rtbase::days_from_civil(2024, 1, 11))] {
        let m = M::load(&format!("{}/repro/m1t_{s}.txt", a[0]));
        let lp = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN };
        let r = |w: &[i64]| (lp(crate::optfree::et_ms(w[1], 16, 0)) - lp(crate::optfree::et_ms(w[0], 16, 0))) * 1e4;
        let (mut e, mut o) = (vec![], vec![]);
        for w in spy.windows(2).filter(|w| w[0] >= t0 && w[1] < c9) { let v = r(w); if v.is_finite() { if pre.contains(&w[1]) { e.push(v) } else { o.push(v) } } }
        writeln!(md, "- {s}: 휴장 전날 {:+.2} ({}건) · 보통 {:+.2} ({}) · 차이 {:+.2}", mean(&e), e.len(), mean(&o), o.len(), mean(&e) - mean(&o)).unwrap();
    }
    std::fs::write(format!("{}/prehol.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 월말 연기금 리밸런싱 (docs/prereg/month_end_rebalancing_20261214.md)
///   rtresearch rebal <fwd_mfe6 폴더(etfon_raw · repro)> <출력 폴더>
pub fn run_rebal(a: &[String]) {
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let load = |e: &str| -> BTreeMap<i64, f64> { std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[2].parse::<f64>().unwrap().ln()) }).collect() };
    let (spy, tlt) = (load("SPY"), load("TLT"));
    let tgt = [load("SPY"), load("QQQ"), load("SOXL")];
    let ym = |d: i64| { let (y, m, _) = rtbase::civil_from_days(d); y * 12 + m as i64 - 1 };
    let days: Vec<i64> = spy.keys().copied().collect();
    let mut months: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for &d in &days { months.entry(ym(d)).or_default().push(d) }
    let m16 = 2016 * 12;
    let last = ym(rtbase::days_from_civil(2026, 12, 1)); // 2026-12 는 미완
    if a.get(2).map(|s| s.as_str()) == Some("fwd") {
        // 전진(docs/prereg/month_end_rebalancing_fwd_20261214.md): 2026-12 이후 끝난 달 · 바이낸스 주식 선물 · s·월말 16:00 ET · 비용 0
        let ms: Vec<M> = ["SPYUSDT", "QQQUSDT", "SOXLUSDT"].iter().map(|s| M::load(&format!("{}/repro/m1t_{s}.txt", a[0]))).collect();
        let (mut all, mut out) = (vec![], String::new());
        for (&m, ds) in months.range(last..) {
            if !months.contains_key(&(m + 1)) || ds.len() < 10 { continue }
            let prev = months[&(m - 1)].last().copied().unwrap();
            let (s, e) = (ds[ds.len() - 5], *ds.last().unwrap());
            let x = (spy[&s] - spy[&prev]) - (tlt[&s] - tlt[&prev]);
            let pl: Vec<f64> = ms.iter().map(|mm| { let lp = |t: i64| match mm.at(t) { Some(i) if mm.real[i] => mm.c[i].ln(), _ => f64::NAN }; -x.signum() * (lp(crate::optfree::et_ms(e, 16, 0)) - lp(crate::optfree::et_ms(s, 16, 0))) * 1e4 }).collect();
            out += &format!("{}-{:02} x {:+.4} → SPY {:+.1} · QQQ {:+.1} · SOXL {:+.1}\n", m / 12, m % 12 + 1, x, pl[0], pl[1], pl[2]);
            all.extend(pl.into_iter().filter(|v| v.is_finite()));
        }
        let mean = all.iter().sum::<f64>() / all.len().max(1) as f64;
        println!("{out}전진 rebal: 주식 선물 거래 {}건 · 평균 {mean:+.2} bp/거래(비용 0) → {}", all.len(), if all.len() < 12 { "자료 부족·보류" } else if mean > 0.0 { "통과(방향)" } else { "불통과" });
        return;
    }
    // 달 → (s, 월말, x)
    let mut ev: Vec<(i64, i64, i64, f64)> = vec![];
    for (&m, ds) in &months {
        if m >= last || ds.len() < 10 { continue }
        let Some(prev) = months.get(&(m - 1)).and_then(|v| v.last().copied()) else { continue };
        let (s, e) = (ds[ds.len() - 5], *ds.last().unwrap());
        let (Some(a1), Some(a0), Some(b1), Some(b0)) = (spy.get(&s), spy.get(&prev), tlt.get(&s), tlt.get(&prev)) else { continue };
        ev.push((m, s, e, (a1 - a0) - (b1 - b0)));
    }
    let rows = |lo: i64, hi: i64, sg: f64| -> Vec<Vec<(i64, f64, f64)>> { tgt.iter().map(|t| ev.iter().filter(|r| r.0 >= lo && r.0 < hi).filter_map(|r| { let y = t.get(&r.2)? - t.get(&r.1)?; Some((r.0, sg * r.3, y)) }).collect()).collect() };
    let ic = |p: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { p.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect() };
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let f3 = |p: &[f64]| format!("SPY {:+.3} · QQQ {:+.3} · SOXL {:+.3}", p[0], p[1], p[2]);
    let dp = rows(0, m16, -1.0);
    let di = ic(&dp);
    let dm = mean(&di);
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let mut md = format!("# 월말 리밸런싱 결과 원표 (사전등록 docs/prereg/month_end_rebalancing_20261214.md)\n\n달 수: 설계 {} · 확인 {}\n\n| 구간 | 묶음 −IC | ETF 별 |\n|---|---|---|\n| 설계 | {dm:+.4} | {} |\n", dp[0].len(), rows(m16, last, -1.0)[0].len(), f3(&di));
    if !(dm > 0.0) { md += "\n설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let (e, p, se, per, h1, h2, n) = day_pool(&rows(m16, last, -1.0), 0x7eb_2026_1214);
        let pass = p < 0.10 && per.iter().filter(|&&x| x > 0.0).count() >= 2 && h1 * h2 > 0.0;
        writeln!(md, "| **확인** ({n}달) | **{e:+.4}** | {} |\n\n- 예측: 단측 p {p:.4} · se {se:.4} · 반 {h1:+.4}/{h2:+.4} · 검정력 {:.0}% → **{}**", f3(&per), phi(dm / se - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    // 매매: 방향 −sign(x) · bp
    let pnl = |lo: i64, hi: i64, sgn: &dyn Fn(usize) -> f64, cost: f64| -> [f64; 3] { [0, 1, 2].map(|k| mean(&ev.iter().enumerate().filter(|(_, r)| r.0 >= lo && r.0 < hi).filter_map(|(q, r)| Some(sgn(q) * (tgt[k].get(&r.2)? - tgt[k].get(&r.1)?) * 1e4 - cost)).collect::<Vec<_>>())) };
    let pool = |p: [f64; 3]| mean(&p.iter().copied().filter(|x| x.is_finite()).collect::<Vec<_>>());
    let rule = |q: usize| -ev[q].3.signum();
    let mut rng = Rng(0x7ec_2026_1214);
    let allm: Vec<usize> = (0..ev.len()).filter(|&q| ev[q].0 < last).collect();
    let mut bs: Vec<f64> = (0..2000).map(|_| { let pick: Vec<usize> = (0..allm.len()).map(|_| allm[rng.next(allm.len())]).collect(); pool([0, 1, 2].map(|k| mean(&pick.iter().filter_map(|&q| { let r = &ev[q]; Some(rule(q) * (tgt[k].get(&r.2)? - tgt[k].get(&r.1)?) * 1e4 - 10.0) }).collect::<Vec<_>>()))) }).collect();
    bs.sort_by(|x, y| x.total_cmp(y));
    let (sa, sc) = (pool(pnl(0, last, &rule, 10.0)), pool(pnl(m16, last, &rule, 10.0)));
    writeln!(md, "- 매매 엄격(10bp · bp/거래): 전 구간 {sa:+.2} [{:+.2}, {:+.2}] · 확인 {sc:+.2} → **{}**", bs[50], bs[1949], if sa > 0.0 && bs[50] > 0.0 && sc > 0.0 { "통과" } else { "불통과" }).unwrap();
    let (cdp, ccp) = (pnl(0, m16, &rule, 0.0), pnl(m16, last, &rule, 0.0));
    let good = (0..3).filter(|&k| cdp[k] > 0.0 && ccp[k] > 0.0).count();
    let act = pool(ccp);
    let q = (0..300).filter(|_| { let sg: Vec<f64> = (0..ev.len()).map(|_| if rng.next(2) == 0 { 1.0 } else { -1.0 }).collect(); pool(pnl(m16, last, &|q| sg[q], 0.0)) < act }).count() as f64 / 3.0;
    writeln!(md, "- 매매 후보(비용 0): 설계 {:+.2} ({}) · 확인 {act:+.2} ({}) · 두 구간 + {good}/3 · 무작위 방향 분위 {q:.0} → **{}**", pool(cdp), f3(&cdp), f3(&ccp), if pool(cdp) > 0.0 && act > 0.0 && good >= 2 && q >= 50.0 { "통과" } else { "불통과" }).unwrap();
    // 보조: 코인
    md += "\n## 보조 — ETH·BTC (s 16:00 ET → 월말 16:00 ET · ETF 이후 · −IC)\n\n";
    for (s, t0) in [("ETHUSDT", rtbase::days_from_civil(2024, 7, 23)), ("BTCUSDT", rtbase::days_from_civil(2024, 1, 11))] {
        let m = M::load(&format!("{}/repro/m1t_{s}.txt", a[0]));
        let lp = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN };
        let v: Vec<(f64, f64)> = ev.iter().filter(|r| r.1 >= t0 && r.0 < last).map(|r| (-r.3, lp(crate::optfree::et_ms(r.2, 16, 0)) - lp(crate::optfree::et_ms(r.1, 16, 0)))).filter(|r| r.1.is_finite()).collect();
        writeln!(md, "- {s}: −IC {:+.3} ({}달)", spear(&v), v.len()).unwrap();
    }
    std::fs::write(format!("{}/rebal.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 월간 옵션 만기 주 표류 (docs/prereg/opex_week_drift_20261214.md)
///   rtresearch opexwk <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_opexwk(a: &[String]) {
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let load = |e: &str| -> BTreeMap<i64, f64> { std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[2].parse::<f64>().unwrap().ln()) }).collect() };
    let tg = [load("SPY"), load("QQQ"), load("SOXL")];
    let days: Vec<i64> = tg[0].keys().copied().collect();
    let wk = |d: i64| (d + 3).div_euclid(7); // 월요일 시작 주 번호
    let last_of_week = |w: i64| -> Option<i64> { let i = days.partition_point(|&d| wk(d) <= w); (i > 0 && wk(days[i - 1]) == w).then(|| days[i - 1]) };
    let (m16, mend) = (2016 * 12, 2026 * 12 + 11); // 확인 2016-01 ~ 2026-11
    // 달 → (달, 직전 주 끝, F, 다음 주 끝, 분기인가)
    let mut ev: Vec<(i64, i64, i64, i64, bool)> = vec![];
    for m in 2000 * 12..mend {
        let (y, mo) = (m / 12, (m % 12 + 1) as u32);
        let d1 = rtbase::days_from_civil(y, mo as i64, 1);
        let fri = d1 + ((5 - (d1 + 4).rem_euclid(7)) + 7).rem_euclid(7) + 14; // 셋째 금
        let fw = wk(fri);
        let (Some(f), Some(p), Some(n)) = (last_of_week(fw), last_of_week(fw - 1), last_of_week(fw + 1)) else { continue };
        if days.first().map_or(true, |&d0| p < d0) { continue }
        ev.push((m, p, f, n, mo % 3 == 0));
    }
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let r = |k: usize, a: i64, b: i64| -> Option<f64> { Some((tg[k].get(&b)? - tg[k].get(&a)?) * 1e4) };
    // 종류: 0 = A − B · 1 = A · 2 = B
    let per = |ix: &[usize], kind: u8, cost: f64| -> [f64; 3] { [0, 1, 2].map(|k| mean(&ix.iter().filter_map(|&q| { let e = &ev[q]; let (aa, bb) = (r(k, e.1, e.2)?, r(k, e.2, e.3)?); Some(match kind { 0 => aa - bb, 1 => aa, _ => bb } - cost) }).collect::<Vec<_>>())) };
    let pool = |p: [f64; 3]| mean(&p.iter().copied().filter(|x| x.is_finite()).collect::<Vec<_>>());
    let sel = |lo: i64, hi: i64, q_only: bool| -> Vec<usize> { (0..ev.len()).filter(|&q| ev[q].0 >= lo && ev[q].0 < hi && (!q_only || ev[q].4)).collect() };
    let (di, ci) = (sel(0, m16, false), sel(m16, mend, false));
    let f3 = |p: [f64; 3]| format!("SPY {:+.1} · QQQ {:+.1} · SOXL {:+.1}", p[0], p[1], p[2]);
    let dd = pool(per(&di, 0, 0.0));
    let mut rng = Rng(0x0e8_2026_1214);
    let mut md = format!("# 월간 옵션 만기 주 표류 결과 원표 (사전등록 docs/prereg/opex_week_drift_20261214.md)\n\nbp/주 · 달 수 설계 {} · 확인 {}\n\n| 구간 | 만기 주 − 다음 주 | 만기 주(A) | 다음 주(B) |\n|---|---|---|---|\n| 설계 | {dd:+.1} ({}) | {:+.1} | {:+.1} |\n", di.len(), ci.len(), f3(per(&di, 0, 0.0)), pool(per(&di, 1, 0.0)), pool(per(&di, 2, 0.0)));
    if !(dd > 0.0) { md += "\n설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let (cd, cp) = (pool(per(&ci, 0, 0.0)), per(&ci, 0, 0.0));
        writeln!(md, "| **확인** | **{cd:+.1}** ({}) | {:+.1} | {:+.1} |", f3(cp), pool(per(&ci, 1, 0.0)), pool(per(&ci, 2, 0.0))).unwrap();
        let b: Vec<f64> = (0..2000).map(|_| { let p: Vec<usize> = (0..ci.len()).map(|_| ci[rng.next(ci.len())]).collect(); pool(per(&p, 0, 0.0)) }).collect();
        let se = { let m = mean(&b); (b.iter().map(|x| (x - m).powi(2)).sum::<f64>() / b.len() as f64).sqrt() };
        let p = b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
        let h = ci.len() / 2;
        let (h1, h2) = (pool(per(&ci[..h], 0, 0.0)), pool(per(&ci[h..], 0, 0.0)));
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let pass = p < 0.10 && cp.iter().filter(|&&x| x > 0.0).count() >= 2 && h1 * h2 > 0.0;
        writeln!(md, "\n- 예측: 단측 p {p:.4} · se {se:.1} · 반 {h1:+.1}/{h2:+.1} · 검정력 {:.0}% → **{}**", phi(dd / se - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    // 매매
    let ai = sel(0, mend, false);
    let mut bs: Vec<f64> = (0..2000).map(|_| { let p: Vec<usize> = (0..ai.len()).map(|_| ai[rng.next(ai.len())]).collect(); pool(per(&p, 0, 20.0)) }).collect();
    bs.sort_by(|x, y| x.total_cmp(y));
    let (sa, sc) = (pool(per(&ai, 0, 20.0)), pool(per(&ci, 0, 20.0)));
    writeln!(md, "- 매매 엄격(20bp/달): 전 구간 {sa:+.1} [{:+.1}, {:+.1}] · 확인 {sc:+.1} → **{}**", bs[50], bs[1949], if sa > 0.0 && bs[50] > 0.0 && sc > 0.0 { "통과" } else { "불통과" }).unwrap();
    let (pdp, pcp) = (per(&di, 0, 0.0), per(&ci, 0, 0.0));
    let good = (0..3).filter(|&k| pdp[k] > 0.0 && pcp[k] > 0.0).count();
    let act = pool(pcp);
    // 무작위 주 대조: 확인 달마다 그달 안 아무 주 w 를 롱, w+1 을 숏
    let q = (0..300).filter(|_| {
        let v: Vec<f64> = (0..3).map(|k| mean(&ci.iter().filter_map(|&qq| { let m = ev[qq].0; let (y, mo) = (m / 12, m % 12 + 1); let w0 = wk(rtbase::days_from_civil(y, mo, 1)); let w = w0 + rng.next(4) as i64; let (p, f, n) = (last_of_week(w - 1)?, last_of_week(w)?, last_of_week(w + 1)?); Some((tg[k].get(&f)? - tg[k].get(&p)?) * 1e4 - (tg[k].get(&n)? - tg[k].get(&f)?) * 1e4) }).collect::<Vec<_>>())).collect();
        mean(&v) < act
    }).count() as f64 / 3.0;
    writeln!(md, "- 매매 후보(비용 0): 설계 {:+.1} · 확인 {act:+.1} · 두 구간 + {good}/3 · 무작위 주 분위 {q:.0} → **{}**", pool(pdp), if pool(pdp) > 0.0 && act > 0.0 && good >= 2 && q >= 50.0 { "통과" } else { "불통과" }).unwrap();
    let (dq, cq) = (sel(0, m16, true), sel(m16, mend, true));
    writeln!(md, "\n## 보조 — 분기 만기만 (A − B)\n\n설계 {:+.1} ({}) · 확인 {:+.1} ({})", pool(per(&dq, 0, 0.0)), dq.len(), pool(per(&cq, 0, 0.0)), cq.len()).unwrap();
    std::fs::write(format!("{}/opexwk.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// ETF 주간 되돌림 (docs/prereg/etf_weekly_reversal_20261214.md)
///   rtresearch etfwkrev <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_etfwkrev(a: &[String]) {
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let wk = |d: i64| (d + 3).div_euclid(7);
    let (w16, wend) = (wk(rtbase::days_from_civil(2016, 1, 4)), wk(rtbase::days_from_civil(2026, 12, 4)));
    // ETF 별 주 → 주말 로그 종가
    let wl: Vec<BTreeMap<i64, f64>> = ["SPY", "QQQ", "SOXL"].iter().map(|e| { let mut m = BTreeMap::new(); for l in std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines() { let w: Vec<&str> = l.split('\t').collect(); m.insert(wk(pd(w[0])), w[2].parse::<f64>().unwrap().ln()); } m }).collect();
    // 행 (주, x, y)
    let rows: Vec<Vec<(i64, f64, f64)>> = wl.iter().map(|m| m.iter().filter_map(|(&w, &c)| { let (p, n) = (m.get(&(w - 1))?, m.get(&(w + 1))?); Some((w, c - p, n - c)) }).filter(|r| r.0 < wend).collect()).collect();
    let part = |lo: i64, hi: i64, sg: f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.0, sg * r.1, r.2)).collect()).collect() };
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let ic = |p: &[Vec<(i64, f64, f64)>]| -> Vec<f64> { p.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect() };
    let f3 = |p: &[f64]| format!("SPY {:+.3} · QQQ {:+.3} · SOXL {:+.3}", p[0], p[1], p[2]);
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let di = ic(&part(0, w16, -1.0));
    let dm = mean(&di);
    let mut md = format!("# ETF 주간 되돌림 결과 원표 (사전등록 docs/prereg/etf_weekly_reversal_20261214.md)\n\n| 구간 | 묶음 −IC | ETF 별 |\n|---|---|---|\n| 설계 | {dm:+.4} | {} |\n", f3(&di));
    if !(dm > 0.0) { md += "\n설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let (e, p, se, per, h1, h2, n) = day_pool(&part(w16, wend, -1.0), 0x3e_2026_1214);
        let pass = p < 0.10 && per.iter().filter(|&&x| x > 0.0).count() >= 2 && h1 * h2 > 0.0;
        writeln!(md, "| **확인** ({n}주) | **{e:+.4}** | {} |\n\n- 예측: 단측 p {p:.4} · se {se:.4} · 반 {h1:+.4}/{h2:+.4} · 검정력 {:.0}% → **{}**", f3(&per), phi(dm / se - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    // 매매 bp/주
    let pnl = |lo: i64, hi: i64, sg: &dyn Fn(usize, usize) -> f64, cost: f64| -> [f64; 3] { [0, 1, 2].map(|k| mean(&rows[k].iter().enumerate().filter(|(_, r)| r.0 >= lo && r.0 < hi).map(|(q, r)| sg(k, q) * r.2 * 1e4 - cost).collect::<Vec<_>>())) };
    let pool = |p: [f64; 3]| mean(&p.iter().copied().filter(|x| x.is_finite()).collect::<Vec<_>>());
    let rule = |k: usize, q: usize| -rows[k][q].1.signum();
    let mut rng = Rng(0x3f_2026_1214);
    let weeks: Vec<i64> = rows[0].iter().map(|r| r.0).collect();
    let mut bs: Vec<f64> = (0..2000).map(|_| { let pick: std::collections::BTreeMap<i64, usize> = { let mut m = std::collections::BTreeMap::new(); for _ in 0..weeks.len() { *m.entry(weeks[rng.next(weeks.len())]).or_insert(0) += 1 } m }; pool([0, 1, 2].map(|k| { let (mut s, mut c) = (0.0, 0usize); for (q, r) in rows[k].iter().enumerate() { if let Some(&n) = pick.get(&r.0) { s += n as f64 * (rule(k, q) * r.2 * 1e4 - 10.0); c += n } } s / c.max(1) as f64 })) }).collect();
    bs.sort_by(|x, y| x.total_cmp(y));
    let (sa, sc) = (pool(pnl(0, wend, &rule, 10.0)), pool(pnl(w16, wend, &rule, 10.0)));
    writeln!(md, "- 매매 엄격(10bp · bp/주): 전 구간 {sa:+.2} [{:+.2}, {:+.2}] · 확인 {sc:+.2} → **{}**", bs[50], bs[1949], if sa > 0.0 && bs[50] > 0.0 && sc > 0.0 { "통과" } else { "불통과" }).unwrap();
    let (dp, cp) = (pnl(0, w16, &rule, 0.0), pnl(w16, wend, &rule, 0.0));
    let good = (0..3).filter(|&k| dp[k] > 0.0 && cp[k] > 0.0).count();
    let act = pool(cp);
    let q = (0..300).filter(|_| { let sg: Vec<Vec<f64>> = rows.iter().map(|u| u.iter().map(|_| if rng.next(2) == 0 { 1.0 } else { -1.0 }).collect()).collect(); pool(pnl(w16, wend, &|k, q| sg[k][q], 0.0)) < act }).count() as f64 / 3.0;
    let lo = |lo, hi| pool(pnl(lo, hi, &|_, _| 1.0, 0.0));
    writeln!(md, "- 매매 후보(비용 0): 설계 {:+.2} · 확인 {act:+.2} ({}) · 두 구간 + {good}/3 · 무작위 방향 분위 {q:.0} → **{}**\n- 롱만(비용 0): 설계 {:+.2} · 확인 {:+.2}", pool(dp), f3(&cp), if pool(dp) > 0.0 && act > 0.0 && good >= 2 && q >= 50.0 { "통과" } else { "불통과" }, lo(0, w16), lo(w16, wend)).unwrap();
    std::fs::write(format!("{}/etfwkrev.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 월말 리밸런싱 기제 점검 (docs/prereg/month_end_rebalancing_mechanism_20261214.md)
///   rtresearch rebal2 <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_rebal2(a: &[String]) {
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let load = |e: &str| -> BTreeMap<i64, f64> { std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[2].parse::<f64>().unwrap().ln()) }).collect() };
    let (spy, tlt) = (load("SPY"), load("TLT"));
    const EQ: [&str; 4] = ["IWM", "DIA", "EFA", "EEM"];
    let eq: Vec<BTreeMap<i64, f64>> = EQ.iter().map(|e| load(e)).collect();
    let ym = |d: i64| { let (y, m, _) = rtbase::civil_from_days(d); y * 12 + m as i64 - 1 };
    let mut months: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for &d in spy.keys() { months.entry(ym(d)).or_default().push(d) }
    let (m16, last) = (2016 * 12, ym(rtbase::days_from_civil(2026, 12, 1)));
    let mut ev: Vec<(i64, i64, i64, f64)> = vec![];
    for (&m, ds) in &months {
        if m >= last || ds.len() < 10 { continue }
        let Some(prev) = months.get(&(m - 1)).and_then(|v| v.last().copied()) else { continue };
        let (s, e) = (ds[ds.len() - 5], *ds.last().unwrap());
        let (Some(a1), Some(a0), Some(b1), Some(b0)) = (spy.get(&s), spy.get(&prev), tlt.get(&s), tlt.get(&prev)) else { continue };
        ev.push((m, s, e, (a1 - a0) - (b1 - b0)));
    }
    let rows = |t: &BTreeMap<i64, f64>, lo: i64, sg: f64| -> Vec<(i64, f64, f64)> { ev.iter().filter(|r| r.0 >= lo).filter_map(|r| Some((r.0, sg * r.3, t.get(&r.2)? - t.get(&r.1)?))).collect() };
    let ic = |v: &[(i64, f64, f64)]| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    // P1 거울: IC(x, TLT) 그대로(sg +1)
    let (e1, p1, se1, _, h1a, h1b, n1) = day_pool(&[rows(&tlt, 0, 1.0)], 0x7ed_2026_1214);
    let c1 = ic(&rows(&tlt, m16, 1.0));
    // P2 재현: −IC
    let all2: Vec<Vec<(i64, f64, f64)>> = eq.iter().map(|t| rows(t, 0, -1.0)).collect();
    let (e2, p2, se2, per2, h2a, h2b, n2) = day_pool(&all2, 0x7ee_2026_1214);
    let c2: Vec<f64> = eq.iter().map(|t| ic(&rows(t, m16, -1.0))).collect();
    let c2m = c2.iter().sum::<f64>() / 4.0;
    // Holm 2
    let (pa, pb) = if p1 <= p2 { (p1, p2) } else { (p2, p1) };
    let holm = |p: f64| if p == pa { p < 0.05 } else { pa < 0.05 && pb < 0.10 };
    let pass1 = holm(p1) && c1 > 0.0;
    let pass2 = holm(p2) && c2m > 0.0 && per2.iter().filter(|&&x| x > 0.0).count() >= 3;
    let mut md = format!("# 월말 리밸런싱 기제 점검 결과 원표 (사전등록 docs/prereg/month_end_rebalancing_mechanism_20261214.md)\n\n## P1 채권 거울 — IC(x, TLT 월말 4거래일)\n\n| 전체 IC | 단측 p | se | 반 | 달 | 확인(2016~) IC | Holm 결과 |\n|---|---|---|---|---|---|---|\n| {e1:+.4} | {p1:.4} | {se1:.4} | {h1a:+.4}/{h1b:+.4} | {n1} | {c1:+.4} | **{}** |\n\n", if pass1 { "통과" } else { "불통과" });
    writeln!(md, "## P2 다른 주식 ETF — −IC(x, 월말 4거래일)\n\n| 전체 묶음 −IC | 단측 p | se | 반 | 달 | ETF 별(전체) | 확인 묶음 · ETF 별 | Holm 결과 |\n|---|---|---|---|---|---|---|---|\n| {e2:+.4} | {p2:.4} | {se2:.4} | {h2a:+.4}/{h2b:+.4} | {n2} | {} | {c2m:+.4} · {} | **{}** |", EQ.iter().zip(&per2).map(|(n, v)| format!("{n} {v:+.3}")).collect::<Vec<_>>().join(" · "), EQ.iter().zip(&c2).map(|(n, v)| format!("{n} {v:+.3}")).collect::<Vec<_>>().join(" · "), if pass2 { "통과" } else { "불통과" }).unwrap();
    std::fs::write(format!("{}/rebal2.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 월말 리밸런싱 위약 — 월중 대조 (docs/prereg/month_end_rebalancing_placebo_20261214.md)
///   rtresearch rebal3 <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_rebal3(a: &[String]) {
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let load = |e: &str| -> BTreeMap<i64, f64> { std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[2].parse::<f64>().unwrap().ln()) }).collect() };
    let (spy, tlt) = (load("SPY"), load("TLT"));
    let tgt = [load("SPY"), load("QQQ"), load("SOXL")];
    let ym = |d: i64| { let (y, m, _) = rtbase::civil_from_days(d); y * 12 + m as i64 - 1 };
    let days: Vec<i64> = spy.keys().copied().collect();
    let (m16, last) = (2016 * 12, ym(rtbase::days_from_civil(2026, 12, 1)));
    // 달 → (달, 지난달 끝 인덱스, s 인덱스, 월말 인덱스)
    let mut ev: Vec<(i64, usize, usize, usize)> = vec![];
    for i in 1..days.len() {
        if ym(days[i]) != ym(days[i - 1]) { continue }
        if i + 1 < days.len() && ym(days[i + 1]) == ym(days[i]) { continue } // i = 그달 마지막 거래일
        let m = ym(days[i]);
        if m >= last { continue }
        let st = days.partition_point(|&d| ym(d) < m);
        if st == 0 || i - st + 1 < 10 { continue }
        ev.push((m, st - 1, i - 4, i));
    }
    let lr = |t: &BTreeMap<i64, f64>, i: usize, j: usize| -> Option<f64> { Some(t.get(&days[j])? - t.get(&days[i])?) };
    // 사건 하나 → 대상별 (x, y). shift = 앞당길 거래일 수 · xk: 0 = SPY−TLT · 1 = SPY · 2 = −TLT
    let pt = |q: usize, shift: usize, xk: u8| -> Vec<Option<(f64, f64)>> {
        let (_, p, s, _) = ev[q];
        let l = s - p;
        let Some(s2) = s.checked_sub(shift) else { return vec![None; 3] };
        let Some(p2) = s2.checked_sub(l) else { return vec![None; 3] };
        let x = (|| { let (sa, tb) = (lr(&spy, p2, s2)?, lr(&tlt, p2, s2)?); Some(match xk { 0 => sa - tb, 1 => sa, _ => -tb }) })();
        tgt.iter().map(|t| Some((x?, lr(t, s2, s2 + 4)?))).collect()
    };
    let mic = |ix: &[usize], shift: usize, xk: u8| -> [f64; 3] { [0, 1, 2].map(|k| -spear(&ix.iter().filter_map(|&q| pt(q, shift, xk)[k]).collect::<Vec<_>>())) };
    let pool = |p: [f64; 3]| p.iter().sum::<f64>() / 3.0;
    let all: Vec<usize> = (0..ev.len()).filter(|&q| ev[q].0 >= 2002 * 12 + 7).collect();
    let conf: Vec<usize> = all.iter().copied().filter(|&q| ev[q].0 >= m16).collect();
    let d = |ix: &[usize]| pool(mic(ix, 0, 0)) - pool(mic(ix, 10, 0));
    let mut rng = Rng(0x7ef_2026_1214);
    let bs: Vec<f64> = (0..2000).map(|_| { let p: Vec<usize> = (0..all.len()).map(|_| all[rng.next(all.len())]).collect(); d(&p) }).collect();
    let p = bs.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
    let se = { let m = bs.iter().sum::<f64>() / 2000.0; (bs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 2000.0).sqrt() };
    let (da, dc) = (d(&all), d(&conf));
    let f3 = |p: [f64; 3]| format!("{:+.3} (SPY {:+.3} · QQQ {:+.3} · SOXL {:+.3})", pool(p), p[0], p[1], p[2]);
    let mut md = format!("# 월말 리밸런싱 위약 결과 원표 (사전등록 docs/prereg/month_end_rebalancing_placebo_20261214.md)\n\n달 수 전체 {} · 확인 {}\n\n| −IC | 전체 | 확인(2016~) |\n|---|---|---|\n", all.len(), conf.len());
    for (nm, sh) in [("월말(0)", 0), ("**위약 10일 앞**", 10), ("보조 5일 앞", 5), ("보조 15일 앞", 15)] {
        writeln!(md, "| {nm} | {} | {} |", f3(mic(&all, sh, 0)), f3(mic(&conf, sh, 0))).unwrap();
    }
    writeln!(md, "\n- **D = 월말 − 위약10: 전체 {da:+.4} · 단측 p {p:.4} · se {se:.4} · 확인 {dc:+.4} → {}**", if p < 0.10 && dc > 0.0 { "통과" } else { "불통과" }).unwrap();
    writeln!(md, "\n## 보조 — 월말 x 를 나눠서\n\n| x | 전체 | 확인 |\n|---|---|---|\n| SPY 단독 | {} | {} |\n| −TLT 단독 | {} | {} |", f3(mic(&all, 0, 1)), f3(mic(&conf, 0, 1)), f3(mic(&all, 0, 2)), f3(mic(&conf, 0, 2))).unwrap();
    std::fs::write(format!("{}/rebal3.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// ETF 월 단위 시계열 모멘텀 (docs/prereg/etf_tsmom_monthly_20261214.md)
///   rtresearch etftsmom <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_etftsmom(a: &[String]) {
    const E: [&str; 8] = ["SPY", "QQQ", "SOXL", "IWM", "DIA", "EFA", "EEM", "TLT"];
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let ym = |d: i64| { let (y, m, _) = rtbase::civil_from_days(d); y * 12 + m as i64 - 1 };
    // ETF 별 달 → 달 끝 로그 종가 (마지막 거래일이 덮어씀)
    let mc: Vec<BTreeMap<i64, f64>> = E.iter().map(|e| { let mut m = BTreeMap::new(); for l in std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines() { let w: Vec<&str> = l.split('\t').collect(); m.insert(ym(pd(w[0])), w[2].parse::<f64>().unwrap().ln()); } m }).collect();
    let (m0, m16, mend) = (2000 * 12 + 11, 2016 * 12, 2026 * 12 + 10); // 결정 달 [m0, mend)
    let rows: Vec<Vec<(i64, f64, f64)>> = mc.iter().map(|c| (m0..mend).filter_map(|m| Some((m, c.get(&m)? - c.get(&(m - 12))?, c.get(&(m + 1))? - c.get(&m)?))).collect()).collect();
    let part = |lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().filter(|r| r.0 >= lo && r.0 < hi).copied().collect()).collect() };
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let f8 = |p: &[f64], d: usize| E.iter().zip(p).map(|(n, v)| format!("{n} {v:+.d$}")).collect::<Vec<_>>().join(" · ");
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let dp = part(0, m16);
    let di: Vec<f64> = dp.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect();
    let dm = mean(&di);
    let mut md = format!("# ETF 월 단위 시계열 모멘텀 결과 원표 (사전등록 docs/prereg/etf_tsmom_monthly_20261214.md)\n\n| 구간 | IC 평균 | ETF 별 |\n|---|---|---|\n| 설계 | {dm:+.4} | {} |\n", f8(&di, 3));
    if !(dm > 0.0) { md += "\n설계 ≤ 0 → 사전등록대로 확인 생략 · 예측 불통과\n" } else {
        let (_, _, dse, ..) = day_pool(&dp, 0x75_2026_1214);
        let (e, p, se, per, h1, h2, n) = day_pool(&part(m16, mend), 0x76_2026_1214);
        let pass = p < 0.10 && per.iter().filter(|&&x| x > 0.0).count() >= 4 && h1 * h2 > 0.0;
        writeln!(md, "| **확인** ({n}달) | **{e:+.4}** | {} |\n\n- 예측: 단측 p {p:.4} · se {se:.4} · 반 {h1:+.4}/{h2:+.4} · 검정력(설계 se {dse:.4}) {:.0}% → **{}**", f8(&per, 3), phi(dm / dse - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    // 매매: 포지션 함수 pos(k, q) · 비용 = c × |pos_q − pos_{q−1}|
    let pnl = |lo: i64, hi: i64, pos: &dyn Fn(usize, usize) -> f64, c: f64| -> Vec<f64> { (0..8).map(|k| mean(&rows[k].iter().enumerate().filter(|(_, r)| r.0 >= lo && r.0 < hi).map(|(q, r)| pos(k, q) * r.2 * 1e4 - c * (pos(k, q) - if q > 0 { pos(k, q - 1) } else { 0.0 }).abs()).collect::<Vec<_>>())).collect() };
    let sg = |k: usize, q: usize| rows[k][q].1.signum();
    let pool = |v: Vec<f64>| mean(&v.into_iter().filter(|x| x.is_finite()).collect::<Vec<_>>());
    let mut rng = Rng(0x77_2026_1214);
    let ms: Vec<i64> = (m0..mend).collect();
    // 엄격 재표집: 달을 뽑아 그 달의 ETF 평균 손익
    let per_m: BTreeMap<i64, f64> = { let mut s: BTreeMap<i64, (f64, usize)> = BTreeMap::new(); for k in 0..8 { for (q, r) in rows[k].iter().enumerate() { let v = sg(k, q) * r.2 * 1e4 - 10.0 * (sg(k, q) - if q > 0 { sg(k, q - 1) } else { 0.0 }).abs(); let e = s.entry(r.0).or_insert((0.0, 0)); e.0 += v; e.1 += 1 } } s.into_iter().map(|(m, (v, n))| (m, v / n as f64)).collect() };
    let mut bs: Vec<f64> = (0..2000).map(|_| mean(&(0..ms.len()).filter_map(|_| per_m.get(&ms[rng.next(ms.len())]).copied()).collect::<Vec<_>>())).collect();
    bs.sort_by(|x, y| x.total_cmp(y));
    let (sa, sc) = (pool(pnl(0, mend, &sg, 10.0)), pool(pnl(m16, mend, &sg, 10.0)));
    writeln!(md, "- 매매 엄격(10bp × |변화| · bp/달): 전 구간 {sa:+.1} [{:+.1}, {:+.1}] · 확인 {sc:+.1} → **{}**", bs[50], bs[1949], if sa > 0.0 && bs[50] > 0.0 && sc > 0.0 { "통과" } else { "불통과" }).unwrap();
    let (dpn, cpn) = (pnl(0, m16, &sg, 0.0), pnl(m16, mend, &sg, 0.0));
    let good = (0..8).filter(|&k| dpn[k] > 0.0 && cpn[k] > 0.0).count();
    let act = pool(cpn.clone());
    let q = (0..300).filter(|_| { let r: Vec<Vec<f64>> = rows.iter().map(|u| u.iter().map(|_| if rng.next(2) == 0 { 1.0 } else { -1.0 }).collect()).collect(); pool(pnl(m16, mend, &|k, q| r[k][q], 0.0)) < act }).count() as f64 / 3.0;
    writeln!(md, "- 매매 후보(비용 0): 설계 {:+.1} · 확인 {act:+.1} ({}) · 두 구간 + {good}/8 · 무작위 부호 분위 {q:.0} → **{}**", pool(dpn.clone()), f8(&cpn, 1), if pool(dpn) > 0.0 && act > 0.0 && good >= 4 && q >= 50.0 { "통과" } else { "불통과" }).unwrap();
    let lf = |k: usize, q: usize| if rows[k][q].1 > 0.0 { 1.0 } else { 0.0 };
    writeln!(md, "\n## 보조 (비용 0 · bp/달)\n\n| | 설계 | 확인 |\n|---|---|---|\n| 롱만 | {:+.1} | {:+.1} |\n| 롱/현금 | {:+.1} | {:+.1} |", pool(pnl(0, m16, &|_, _| 1.0, 0.0)), pool(pnl(m16, mend, &|_, _| 1.0, 0.0)), pool(pnl(0, m16, &lf, 0.0)), pool(pnl(m16, mend, &lf, 0.0))).unwrap();
    std::fs::write(format!("{}/etftsmom.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// VIX 기간구조 → 다음 주 방향 (docs/prereg/vix_term_structure_direction_20261214.md)
///   rtresearch vixts <fwd_mfe6 폴더(etfon_raw · opt)> <출력 폴더>
pub fn run_vixts(a: &[String]) {
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let wk = |d: i64| (d + 3).div_euclid(7);
    let cboe = |n: &str| -> BTreeMap<i64, f64> { std::fs::read_to_string(format!("{}/opt/{n}_cboe.csv", a[0])).unwrap().lines().skip(1).filter_map(|l| { let w: Vec<&str> = l.split(',').collect(); let m: Vec<i64> = w[0].split('/').map(|v| v.parse().unwrap()).collect(); Some((rtbase::days_from_civil(m[2], m[0], m[1]), w.get(4)?.parse::<f64>().ok()?)) }).collect() };
    let (vix, v3) = (cboe("VIX"), cboe("VIX3M"));
    // 주 → 그 주 마지막 날 ln(VIX/VIX3M)
    let mut xw: BTreeMap<i64, f64> = BTreeMap::new();
    for (&d, &c3) in &v3 { if let Some(&c) = vix.get(&d) { if c > 0.0 && c3 > 0.0 { xw.insert(wk(d), (c / c3).ln()); } } }
    // ETF 주 → (첫 거래일 조정 시가, 마지막 거래일 조정 종가)
    let ow: Vec<BTreeMap<i64, (f64, f64)>> = ["SPY", "QQQ", "SOXL"].iter().map(|e| { let mut m: BTreeMap<i64, (f64, f64)> = BTreeMap::new(); for l in std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines() { let w: Vec<&str> = l.split('\t').collect(); let (d, o, c) = (pd(w[0]), w[1].parse::<f64>().unwrap().ln(), w[2].parse::<f64>().unwrap().ln()); m.entry(wk(d)).and_modify(|v| v.1 = c).or_insert((o, c)); } m }).collect();
    let (w0, w18, wend) = (wk(rtbase::days_from_civil(2009, 10, 1)), wk(rtbase::days_from_civil(2018, 1, 1)), wk(rtbase::days_from_civil(2026, 12, 4)));
    let rows: Vec<Vec<(i64, f64, f64)>> = ow.iter().map(|m| xw.iter().filter(|(&w, _)| w >= w0 && w < wend).filter_map(|(&w, &x)| { let (o, c) = m.get(&(w + 1))?; Some((w, x, (c - o) * 1e4)) }).collect()).collect();
    let part = |lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| u.iter().filter(|r| r.0 >= lo && r.0 < hi).copied().collect()).collect() };
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let f3 = |p: &[f64], dg: usize| format!("SPY {:+.dg$} · QQQ {:+.dg$} · SOXL {:+.dg$}", p[0], p[1], p[2]);
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let (de, _, dse, dper, _, _, dn) = day_pool(&part(0, w18), 0x7a_2026_1214);
    let s = de.signum();
    let mut md = format!("# VIX 기간구조 → 다음 주 결과 원표 (사전등록 docs/prereg/vix_term_structure_direction_20261214.md)\n\n| 구간 | IC 평균 | ETF 별 |\n|---|---|---|\n| 설계 ({dn}주) | {de:+.4} (se {dse:.4}) | {} |\n", f3(&dper, 3));
    let ok = de.abs() >= 0.02;
    if !ok { md += "\n설계 |IC| < .02 → 부호 없음 · 확인 생략 · 예측 불통과\n" } else {
        let cp: Vec<Vec<(i64, f64, f64)>> = part(w18, wend).into_iter().map(|u| u.into_iter().map(|r| (r.0, s * r.1, r.2)).collect()).collect();
        let (e, p, se, per, h1, h2, n) = day_pool(&cp, 0x7b_2026_1214);
        let pass = p < 0.10 && per.iter().filter(|&&x| x > 0.0).count() >= 2 && h1 * h2 > 0.0;
        writeln!(md, "| **확인** ({n}주, 부호 {s:+}) | **{e:+.4}** | {} |\n\n- 예측: 단측 p {p:.4} · se {se:.4} · 반 {h1:+.4}/{h2:+.4} · 검정력 {:.0}% → **{}**", f3(&per, 3), phi(de.abs() / dse - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    // 매매
    let med = { let mut v: Vec<f64> = rows[0].iter().filter(|r| r.0 < w18).map(|r| r.1).collect(); v.sort_by(|x, y| x.total_cmp(y)); v[v.len() / 2] };
    let pos = |x: f64| s * (x - med).signum();
    let pnl = |lo: i64, hi: i64, f: &dyn Fn(usize, usize) -> f64, c: f64| -> Vec<f64> { (0..3).map(|k| mean(&rows[k].iter().enumerate().filter(|(_, r)| r.0 >= lo && r.0 < hi).map(|(q, r)| f(k, q) * r.2 - c).collect::<Vec<_>>())).collect() };
    let rule = |k: usize, q: usize| pos(rows[k][q].1);
    let pool = |v: Vec<f64>| mean(&v);
    let mut rng = Rng(0x7c_2026_1214);
    let pw: BTreeMap<i64, f64> = { let mut t: BTreeMap<i64, (f64, usize)> = BTreeMap::new(); for k in 0..3 { for r in &rows[k] { let e = t.entry(r.0).or_insert((0.0, 0)); e.0 += pos(r.1) * r.2 - 10.0; e.1 += 1 } } t.into_iter().map(|(w, (v, n))| (w, v / n as f64)).collect() };
    let ws: Vec<f64> = pw.values().copied().collect();
    let mut bs: Vec<f64> = (0..2000).map(|_| mean(&(0..ws.len()).map(|_| ws[rng.next(ws.len())]).collect::<Vec<_>>())).collect();
    bs.sort_by(|x, y| x.total_cmp(y));
    let (sa, sc) = (pool(pnl(0, wend, &rule, 10.0)), pool(pnl(w18, wend, &rule, 10.0)));
    writeln!(md, "- 매매 엄격(10bp/주 · bp/주): 전 구간 {sa:+.2} [{:+.2}, {:+.2}] · 확인 {sc:+.2} → **{}**", bs[50], bs[1949], if ok && sa > 0.0 && bs[50] > 0.0 && sc > 0.0 { "통과" } else { "불통과" }).unwrap();
    let cpn = pnl(w18, wend, &rule, 0.0);
    let act = pool(cpn.clone());
    let q = (0..300).filter(|_| { let r: Vec<Vec<f64>> = rows.iter().map(|u| u.iter().map(|_| if rng.next(2) == 0 { 1.0 } else { -1.0 }).collect()).collect(); pool(pnl(w18, wend, &|k, q| r[k][q], 0.0)) < act }).count() as f64 / 3.0;
    let good = cpn.iter().filter(|&&x| x > 0.0).count();
    writeln!(md, "- 매매 후보(비용 0): 설계 {:+.2} · 확인 {act:+.2} ({}) · 확인 + {good}/3 · 무작위 부호 분위 {q:.0} → **{}**\n- 롱만(비용 0): 설계 {:+.2} · 확인 {:+.2} · 설계 x 중앙값 {med:+.4}", pool(pnl(0, w18, &rule, 0.0)), f3(&cpn, 1), if ok && act > 0.0 && good >= 2 && q >= 50.0 { "통과" } else { "불통과" }, pool(pnl(0, w18, &|_, _| 1.0, 0.0)), pool(pnl(w18, wend, &|_, _| 1.0, 0.0))).unwrap();
    std::fs::write(format!("{}/vixts.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// FOMC 발표일 주식 초과수익 (docs/prereg/etf_fomc_day_20261214.md)
///   rtresearch etffomc <fwd_mfe6 폴더(etfon_raw · fomc)> <출력 폴더>
pub fn run_etffomc(a: &[String]) {
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.trim().split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let ev: std::collections::BTreeSet<i64> = std::fs::read_to_string(format!("{}/fomc/fomc_dates.txt", a[0])).unwrap().lines().map(|l| pd(l)).collect();
    // ETF 별 (날, ln 시가, ln 종가)
    let px: Vec<Vec<(i64, f64, f64)>> = ["SPY", "QQQ", "SOXL"].iter().map(|e| std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[1].parse::<f64>().unwrap().ln(), w[2].parse::<f64>().unwrap().ln()) }).collect()).collect();
    let (d16, dend) = (rtbase::days_from_civil(2016, 1, 1), rtbase::days_from_civil(2026, 12, 10));
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    // kind: 0 = 종가→종가 · 1 = 전날 종가→시가 · 2 = 시가→종가 · sh: 사건일에서 밀기(−1 전날 · +1 다음 날)
    let ret = |k: usize, i: usize, kind: u8| -> f64 { let p = &px[k]; (match kind { 0 => p[i].2 - p[i - 1].2, 1 => p[i].1 - p[i - 1].2, _ => p[i].2 - p[i].1 }) * 1e4 };
    // (ETF 별 사건 수익 [(날, r)], 비사건 평균)
    let split = |k: usize, lo: i64, hi: i64, sh: i64, kind: u8| -> (Vec<(i64, f64)>, f64) {
        let p = &px[k];
        let (mut e, mut o) = (vec![], vec![]);
        for i in 2..p.len() - 1 {
            if p[i].0 < lo || p[i].0 >= hi { continue }
            let j = i as i64 - sh; // 사건일 인덱스
            if j < 1 || j as usize >= p.len() { continue }
            if ev.contains(&p[j as usize].0) { e.push((p[j as usize].0, ret(k, i, kind))) } else { o.push(ret(k, i, kind)) }
        }
        (e, mean(&o))
    };
    let stat = |lo: i64, hi: i64, sh: i64, kind: u8| -> ([f64; 3], Vec<Vec<(i64, f64)>>, [f64; 3]) {
        let s: Vec<(Vec<(i64, f64)>, f64)> = (0..3).map(|k| split(k, lo, hi, sh, kind)).collect();
        ([0, 1, 2].map(|k| mean(&s[k].0.iter().map(|r| r.1).collect::<Vec<_>>()) - s[k].1), s.iter().map(|x| x.0.clone()).collect(), [0, 1, 2].map(|k| s[k].1))
    };
    let pool = |p: [f64; 3]| mean(&p.iter().copied().filter(|x| x.is_finite()).collect::<Vec<_>>());
    let f3 = |p: [f64; 3]| format!("SPY {:+.1} · QQQ {:+.1} · SOXL {:+.1}", p[0], p[1], p[2]);
    let mut rng = Rng(0xf0_2026_1214);
    // 사건 날 재표집
    let boot = |es: &Vec<Vec<(i64, f64)>>, base: [f64; 3], rng: &mut Rng| -> Vec<f64> {
        let ds: Vec<i64> = { let mut v: Vec<i64> = es.iter().flatten().map(|r| r.0).collect(); v.sort(); v.dedup(); v };
        let by: Vec<BTreeMap<i64, f64>> = es.iter().map(|u| u.iter().copied().collect()).collect();
        (0..2000).map(|_| { let pick: Vec<i64> = (0..ds.len()).map(|_| ds[rng.next(ds.len())]).collect(); pool([0, 1, 2].map(|k| mean(&pick.iter().filter_map(|d| by[k].get(d).copied()).collect::<Vec<_>>()) - base[k])) }).collect()
    };
    let on = a.get(2).map(|s| s.as_str()) == Some("fwdon"); // 발표 전 밤사이(16:00 → 09:30 ET) 판 · docs/prereg/etf_fomc_overnight_fwd_20261214.md
    if on || a.get(2).map(|s| s.as_str()) == Some("fwd") {
        // 전진(docs/prereg/etf_fomc_day_fwd_20261214.md): 2027 발표일 · 바이낸스 주식 선물 · 전날 16:00 ET → 발표일 16:00 ET 롱 · 비용 0
        let ms: Vec<M> = ["SPYUSDT", "QQQUSDT", "SOXLUSDT"].iter().map(|s| M::load(&format!("{}/repro/m1t_{s}.txt", a[0]))).collect();
        let (mut all, mut out) = (vec![], String::new());
        for l in std::fs::read_to_string(format!("{}/fomc/fomc_2027.txt", a[0])).unwrap().lines() {
            let e = pd(l);
            let pl: Vec<f64> = ms.iter().map(|mm| { let lp = |t: i64| match mm.at(t) { Some(i) if mm.real[i] => mm.c[i].ln(), _ => f64::NAN }; (lp(if on { crate::optfree::et_ms(e, 9, 30) } else { crate::optfree::et_ms(e, 16, 0) }) - lp(crate::optfree::et_ms(e - 1, 16, 0))) * 1e4 }).collect();
            if pl.iter().all(|v| !v.is_finite()) { continue }
            out += &format!("{} → SPY {:+.1} · QQQ {:+.1} · SOXL {:+.1}\n", l.trim(), pl[0], pl[1], pl[2]);
            all.extend(pl.into_iter().filter(|v| v.is_finite()));
        }
        let m = all.iter().sum::<f64>() / all.len().max(1) as f64;
        print!("{out}전진 etffomc{}: ", if on { " 밤사이" } else { "" });
        println!("주식 선물 거래 {}건 · 평균 {m:+.2} bp/거래(비용 0) → {}", all.len(), if all.len() < 12 { "자료 부족·보류" } else if m > 0.0 { "통과(방향)" } else { "불통과" });
        return;
    }
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let (dp, des, dbase) = stat(0, d16, 0, 0);
    let dm = pool(dp);
    let dse = { let b = boot(&des, dbase, &mut rng); let m = mean(&b); (b.iter().map(|x| (x - m).powi(2)).sum::<f64>() / b.len() as f64).sqrt() };
    let mut md = format!("# FOMC 발표일 결과 원표 (사전등록 docs/prereg/etf_fomc_day_20261214.md)\n\nbp/날 · 사건 − 비사건\n\n| 구간 | 사건 수 | 묶음 | ETF 별 |\n|---|---|---|---|\n| 설계 | {} | {dm:+.1} (se {dse:.1}) | {} |\n", des[0].len(), f3(dp));
    if !(dm > 0.0) { md += "\n설계 ≤ 0 → 확인 생략 · 예측 불통과\n" } else {
        let (cp, ces, cbase) = stat(d16, dend, 0, 0);
        let b = boot(&ces, cbase, &mut rng);
        let p = b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
        let h = ces[0].len() / 2;
        let hd = ces[0][h].0;
        let (h1, h2) = (pool(stat(d16, hd, 0, 0).0), pool(stat(hd, dend, 0, 0).0));
        let pass = p < 0.10 && cp.iter().filter(|&&x| x > 0.0).count() >= 2 && h1 * h2 > 0.0;
        writeln!(md, "| **확인** | {} | **{:+.1}** | {} |\n\n- 예측: 단측 p {p:.4} · 반 {h1:+.1}/{h2:+.1} · 검정력 {:.0}% → **{}**", ces[0].len(), pool(cp), f3(cp), phi(dm / dse - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    // 매매: 사건일 롱
    let tr = |lo: i64, hi: i64, c: f64| -> [f64; 3] { let (_, es, _) = stat(lo, hi, 0, 0); [0, 1, 2].map(|k| mean(&es[k].iter().map(|r| r.1 - c).collect::<Vec<_>>())) };
    let (_, aes, _) = stat(0, dend, 0, 0);
    let ab = boot(&aes, [10.0; 3], &mut rng);
    let mut ab = ab; ab.sort_by(|x, y| x.total_cmp(y));
    let (sa, sc) = (pool(tr(0, dend, 10.0)), pool(tr(d16, dend, 10.0)));
    writeln!(md, "- 매매 엄격(10bp · bp/거래): 전 구간 {sa:+.1} [{:+.1}, {:+.1}] · 확인 {sc:+.1} → **{}**", ab[50], ab[1949], if sa > 0.0 && ab[50] > 0.0 && sc > 0.0 { "통과" } else { "불통과" }).unwrap();
    let (td, tc) = (tr(0, d16, 0.0), tr(d16, dend, 0.0));
    let good = (0..3).filter(|&k| td[k] > 0.0 && tc[k] > 0.0).count();
    // 무작위 비사건일 대조(확인 구간)
    let act = pool(tc);
    let nc = stat(d16, dend, 0, 0).1[0].len();
    let pool_days: Vec<Vec<f64>> = (0..3).map(|k| { let p = &px[k]; (1..p.len()).filter(|&i| p[i].0 >= d16 && p[i].0 < dend && !ev.contains(&p[i].0)).map(|i| ret(k, i, 0)).collect() }).collect();
    let q = (0..300).filter(|_| pool([0, 1, 2].map(|k| mean(&(0..nc).map(|_| pool_days[k][rng.next(pool_days[k].len())]).collect::<Vec<_>>()))) < act).count() as f64 / 3.0;
    writeln!(md, "- 매매 후보(비용 0): 설계 {:+.1} · 확인 {act:+.1} ({}) · 두 구간 + {good}/3 · 무작위 날 분위 {q:.0} → **{}**", pool(td), f3(tc), if pool(td) > 0.0 && act > 0.0 && good >= 2 && q >= 50.0 { "통과" } else { "불통과" }).unwrap();
    md += "\n## 보조 (사건 − 비사건, 묶음 bp)\n\n| 날 | 설계 | 확인 |\n|---|---|---|\n";
    for (nm, sh, kd) in [("전날", -1, 0u8), ("발표일 전날 종가→시가", 0, 1), ("발표일 시가→종가", 0, 2), ("다음 날", 1, 0)] {
        writeln!(md, "| {nm} | {:+.1} | {:+.1} |", pool(stat(0, d16, sh, kd).0), pool(stat(d16, dend, sh, kd).0)).unwrap();
    }
    std::fs::write(format!("{}/etffomc.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// FOMC 발표일 효과 재현 (docs/prereg/etf_fomc_day_replication_20261214.md)
///   rtresearch etffomc2 <fwd_mfe6 폴더(etfon_raw · fomc)> <출력 폴더>
pub fn run_etffomc2(a: &[String]) {
    // sec8 모드: docs/prereg/etf_fomc_day_sectors_20261214.md
    let s8 = a.get(2).map(|s| s == "sec8").unwrap_or(false);
    #[allow(non_snake_case)]
    let E: Vec<&str> = if s8 { vec!["XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"] } else { vec!["SMH", "SOXX", "XLK"] };
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.trim().split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let ev: std::collections::BTreeSet<i64> = std::fs::read_to_string(format!("{}/fomc/fomc_dates.txt", a[0])).unwrap().lines().map(|l| pd(l)).collect();
    let px: Vec<Vec<(i64, f64, f64)>> = E.iter().map(|e| std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[1].parse::<f64>().unwrap().ln(), w[2].parse::<f64>().unwrap().ln()) }).collect()).collect();
    let (d16, dend) = (rtbase::days_from_civil(2016, 1, 1), rtbase::days_from_civil(2026, 12, 10));
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    // kind 0 = 종가→종가 · 1 = 전날 종가→시가 · 2 = 시가→종가 → (ETF 별 [(날, r)], 비사건 평균)
    let split = |lo: i64, hi: i64, kind: u8| -> Vec<(Vec<(i64, f64)>, f64)> { px.iter().map(|p| { let (mut e, mut o) = (vec![], vec![]); for i in 1..p.len() { if p[i].0 < lo || p[i].0 >= hi { continue } let r = (match kind { 0 => p[i].2 - p[i - 1].2, 1 => p[i].1 - p[i - 1].2, _ => p[i].2 - p[i].1 }) * 1e4; if ev.contains(&p[i].0) { e.push((p[i].0, r)) } else { o.push(r) } } (e, mean(&o)) }).collect() };
    let diff = |s: &[(Vec<(i64, f64)>, f64)]| -> Vec<f64> { s.iter().map(|(e, b)| mean(&e.iter().map(|r| r.1).collect::<Vec<_>>()) - b).collect() };
    let f3 = |p: &[f64]| format!("{:+.1} ({})", mean(p), E.iter().zip(p).map(|(n, v)| format!("{n} {v:+.1}")).collect::<Vec<_>>().join(" · "));
    let s = split(d16, dend, 0);
    let est = diff(&s);
    let ds: Vec<i64> = { let mut v: Vec<i64> = s.iter().flat_map(|u| u.0.iter().map(|r| r.0)).collect(); v.sort(); v.dedup(); v };
    let by: Vec<BTreeMap<i64, f64>> = s.iter().map(|u| u.0.iter().copied().collect()).collect();
    let mut rng = Rng(0xf2_2026_1214);
    let b: Vec<f64> = (0..2000).map(|_| { let pk: Vec<i64> = (0..ds.len()).map(|_| ds[rng.next(ds.len())]).collect(); mean(&(0..E.len()).map(|k| mean(&pk.iter().filter_map(|d| by[k].get(d).copied()).collect::<Vec<_>>()) - s[k].1).collect::<Vec<_>>()) }).collect();
    let p = b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
    let pass = p < 0.10 && est.iter().filter(|&&x| x > 0.0).count() >= (E.len() + 1) / 2;
    let mut md = if s8 { String::from("# [sec8 모드 · 기술 외 섹터 8개 · docs/prereg/etf_fomc_day_sectors_20261214.md]\n\n") } else { String::new() };
    md += &format!("# FOMC 발표일 재현 결과 원표 (사전등록 docs/prereg/etf_fomc_day_replication_20261214.md)\n\n## 주 판정 — 2016~ · 사건 {} · 사건 − 비사건 bp\n\n{} · 단측 p {p:.4} → **{}**\n\n## 보조\n\n| | 2000~2015 | 2016~ |\n|---|---|---|\n", ds.len(), f3(&est), if pass { "통과" } else { "불통과" });
    for (nm, k) in [("종가→종가", 0u8), ("전날 종가→시가", 1), ("시가→종가", 2)] {
        writeln!(md, "| {nm} | {} | {} |", f3(&diff(&split(0, d16, k))), f3(&diff(&split(d16, dend, k)))).unwrap();
    }
    std::fs::write(format!("{}/{}.md", a[1], if s8 { "etffomc2_sec8" } else { "etffomc2" }), &md).unwrap();
    println!("{md}");
}

/// 월말 리밸런싱 분기말 vs 나머지 (docs/prereg/month_end_rebalancing_quarter_20261214.md)
///   rtresearch rebal4 <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_rebal4(a: &[String]) {
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let load = |e: &str| -> BTreeMap<i64, f64> { std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[2].parse::<f64>().unwrap().ln()) }).collect() };
    let (spy, tlt) = (load("SPY"), load("TLT"));
    let tgt = [load("SPY"), load("QQQ"), load("SOXL")];
    let ym = |d: i64| { let (y, m, _) = rtbase::civil_from_days(d); y * 12 + m as i64 - 1 };
    let mut months: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for &d in spy.keys() { months.entry(ym(d)).or_default().push(d) }
    let (m16, last) = (2016 * 12, ym(rtbase::days_from_civil(2026, 12, 1)));
    let mut ev: Vec<(i64, i64, i64, f64)> = vec![];
    for (&m, ds) in &months {
        if m >= last || ds.len() < 10 { continue }
        let Some(prev) = months.get(&(m - 1)).and_then(|v| v.last().copied()) else { continue };
        let (s, e) = (ds[ds.len() - 5], *ds.last().unwrap());
        let (Some(a1), Some(a0), Some(b1), Some(b0)) = (spy.get(&s), spy.get(&prev), tlt.get(&s), tlt.get(&prev)) else { continue };
        ev.push((m, s, e, (a1 - a0) - (b1 - b0)));
    }
    let q = |m: i64| m % 3 == 2; // 3·6·9·12월
    let mic = |ix: &[usize]| -> f64 { (0..3).map(|k| -spear(&ix.iter().filter_map(|&i| { let r = ev[i]; Some((r.3, tgt[k].get(&r.2)? - tgt[k].get(&r.1)?)) }).collect::<Vec<_>>())).sum::<f64>() / 3.0 };
    let pnl = |ix: &[usize]| -> f64 { let tg = &tgt; let v: Vec<f64> = ix.iter().flat_map(|&i| { let r = ev[i]; (0..3).filter_map(move |k| Some(-r.3.signum() * (tg[k].get(&r.2)? - tg[k].get(&r.1)?) * 1e4)) }).collect(); v.iter().sum::<f64>() / v.len().max(1) as f64 };
    let sel = |lo: i64, qq: bool| -> Vec<usize> { (0..ev.len()).filter(|&i| ev[i].0 >= lo && q(ev[i].0) == qq).collect() };
    let (aq, ao, cq, co) = (sel(0, true), sel(0, false), sel(m16, true), sel(m16, false));
    let d = mic(&aq) - mic(&ao);
    let dc = mic(&cq) - mic(&co);
    let mut rng = Rng(0x7f0_2026_1214);
    let rs = |v: &[usize], rng: &mut Rng| -> Vec<usize> { (0..v.len()).map(|_| v[rng.next(v.len())]).collect() };
    let b: Vec<f64> = (0..2000).map(|_| { let (x, y) = (rs(&aq, &mut rng), rs(&ao, &mut rng)); mic(&x) - mic(&y) }).collect();
    let p = b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
    let md = format!("# 월말 리밸런싱 분기말 결과 원표 (사전등록 docs/prereg/month_end_rebalancing_quarter_20261214.md)\n\n| −IC | 전체 분기말({}) | 전체 나머지({}) | 확인 분기말({}) | 확인 나머지({}) |\n|---|---|---|---|---|\n| | {:+.3} | {:+.3} | {:+.3} | {:+.3} |\n\n- **D = 분기말 − 나머지: 전체 {d:+.4} · 단측 p {p:.4} · 확인 {dc:+.4} → {}**\n\n## 보조 — 비용 0 매매 bp/거래\n\n| | 분기말 | 나머지 |\n|---|---|---|\n| 전체 | {:+.1} | {:+.1} |\n| 확인 | {:+.1} | {:+.1} |\n", aq.len(), ao.len(), cq.len(), co.len(), mic(&aq), mic(&ao), mic(&cq), mic(&co), if p < 0.10 && dc > 0.0 { "통과" } else { "불통과" }, pnl(&aq), pnl(&ao), pnl(&cq), pnl(&co));
    std::fs::write(format!("{}/rebal4.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 밤사이 수익 프리미엄 재현 (docs/prereg/overnight_premium_replication_20261214.md)
///   rtresearch onprem2 <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_onprem2(a: &[String]) {
    const E: [&str; 7] = ["IWM", "DIA", "EFA", "EEM", "SMH", "SOXX", "XLK"];
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    // ETF 별 (날, r_on, r_id) bp
    let rows: Vec<Vec<(i64, f64, f64)>> = E.iter().map(|e| { let v: Vec<(i64, f64, f64)> = std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[1].parse::<f64>().unwrap().ln(), w[2].parse::<f64>().unwrap().ln()) }).collect(); v.windows(2).map(|w| (w[1].0, (w[1].1 - w[0].2) * 1e4, (w[1].2 - w[1].1) * 1e4)).filter(|r| r.1.abs() < 2500.0 && r.2.abs() < 2500.0).collect() }).collect();
    let (d16, dend) = (rtbase::days_from_civil(2016, 1, 1), rtbase::days_from_civil(2026, 12, 12));
    let wk = |d: i64| (d + 3).div_euclid(7);
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let per = |lo: i64, hi: i64, on: bool| -> Vec<f64> { rows.iter().map(|u| mean(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| if on { r.1 } else { r.2 }).collect::<Vec<_>>())).collect() };
    let pool = |v: &[f64]| mean(&v.iter().copied().filter(|x| x.is_finite()).collect::<Vec<_>>());
    let f7 = |p: &[f64]| E.iter().zip(p).map(|(n, v)| format!("{n} {v:+.1}")).collect::<Vec<_>>().join(" · ");
    let (con, cid) = (per(d16, dend, true), per(d16, dend, false));
    // 주 블록 재표집: 주 → ETF 별 (합, 개수)
    let mut wsum: BTreeMap<i64, Vec<(f64, usize)>> = BTreeMap::new();
    for (k, u) in rows.iter().enumerate() { for r in u.iter().filter(|r| r.0 >= d16 && r.0 < dend) { let e = wsum.entry(wk(r.0)).or_insert(vec![(0.0, 0); 7]); e[k].0 += r.1; e[k].1 += 1 } }
    let ws: Vec<&Vec<(f64, usize)>> = wsum.values().collect();
    let mut rng = Rng(0x0e2_2026_1214);
    let b: Vec<f64> = (0..2000).map(|_| { let mut t = vec![(0.0, 0usize); 7]; for _ in 0..ws.len() { let w = ws[rng.next(ws.len())]; for k in 0..7 { t[k].0 += w[k].0; t[k].1 += w[k].1 } } pool(&t.iter().map(|x| x.0 / x.1.max(1) as f64).collect::<Vec<_>>()) }).collect();
    let p = b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
    let (pon, pid) = (pool(&con), pool(&cid));
    let pass = p < 0.10 && con.iter().filter(|&&x| x > 0.0).count() >= 5 && pon > pid;
    let md = format!("# 밤사이 프리미엄 재현 결과 원표 (사전등록 docs/prereg/overnight_premium_replication_20261214.md)\n\nbp/날\n\n## 주 판정 — 확인 2016~\n\n- 장외 묶음 **{pon:+.2}** ({}) · 단측 p {p:.4}\n- 장중 묶음 {pid:+.2} ({})\n- → **{}**\n\n## 보조 — 2000~2015(자료 시작부터)\n\n- 장외 {:+.2} ({})\n- 장중 {:+.2} ({})\n", f7(&con), f7(&cid), if pass { "통과" } else { "불통과" }, pool(&per(0, d16, true)), f7(&per(0, d16, true)), pool(&per(0, d16, false)), f7(&per(0, d16, false)));
    std::fs::write(format!("{}/onprem2.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 현물 ETF 기준가 창 → 4시간 되돌림 (docs/prereg/etf_benchmark_window_reversal_20261214.md)
///   rtresearch brrwin <fwd_mfe6 폴더(repro · etfon_raw)> <출력 폴더>
pub fn run_brrwin(a: &[String]) {
    const DAYMS: i64 = 86_400_000;
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let td: std::collections::BTreeSet<i64> = std::fs::read_to_string(format!("{}/etfon_raw/SPY.tsv", a[0])).unwrap().lines().map(|l| pd(l.split('\t').next().unwrap())).collect();
    let dsplit = rtbase::days_from_civil(2026, 8, 23);
    let syms = ["ETHUSDT", "BTCUSDT"];
    // 종목 → (거래일 행, 주말 행) · 행 = (날, x, y bp)
    let mut tr: Vec<Vec<(i64, f64, f64)>> = vec![vec![]; 2];
    let mut we: Vec<Vec<(i64, f64, f64)>> = vec![vec![]; 2];
    for (k, s) in syms.iter().enumerate() {
        let m = M::load(&format!("{}/repro/m1t_{s}.txt", a[0]));
        let lp = |t: i64| match m.at(t) { Some(i) if m.real[i] => m.c[i].ln(), _ => f64::NAN };
        for d in crate::zzentry::t0_of(s) / DAYMS..END / DAYMS {
            let (p15, p16, p20) = (lp(crate::optfree::et_ms(d, 15, 0)), lp(crate::optfree::et_ms(d, 16, 0)), lp(crate::optfree::et_ms(d, 20, 0)));
            if !(p15 + p16 + p20).is_finite() || crate::optfree::et_ms(d, 20, 0) >= END { continue }
            let r = (d, (p16 - p15) * 1e4, (p20 - p16) * 1e4);
            let wd = (d + 4).rem_euclid(7);
            if td.contains(&d) { tr[k].push(r) } else if wd == 0 || wd == 6 { we[k].push(r) }
        }
    }
    let part = |v: &Vec<Vec<(i64, f64, f64)>>, lo: i64, hi: i64, sg: f64| -> Vec<Vec<(i64, f64, f64)>> { v.iter().map(|u| u.iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| (r.0, sg * r.1, r.2)).collect()).collect() };
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let (dt, _, _, dtp, _, _, dn) = day_pool(&part(&tr, 0, dsplit, -1.0), 0xb0_2026_1214);
    let (dw, _, _, dwp, _, _, dwn) = day_pool(&part(&we, 0, dsplit, -1.0), 0xb1_2026_1214);
    let mut md = format!("# 기준가 창 되돌림 결과 원표 (사전등록 docs/prereg/etf_benchmark_window_reversal_20261214.md)\n\n| −IC(x 15→16시, y 16→20시 ET) | 묶음 | ETH | BTC | 날 |\n|---|---|---|---|---|\n| 설계 거래일 | {dt:+.4} | {:+.3} | {:+.3} | {dn} |\n| 설계 주말 대조 | {dw:+.4} | {:+.3} | {:+.3} | {dwn} |\n", dtp[0], dtp[1], dwp[0], dwp[1]);
    let gate = dt > 0.0 && dt > dw;
    let (ce, cp, cse, cper, ch1, ch2, cn) = day_pool(&part(&tr, dsplit, i64::MAX, -1.0), 0xb2_2026_1214);
    if !gate { md += "\n설계 관문 실패 → 확인 생략 · 예측 불통과\n" } else {
        writeln!(md, "| **확인 거래일** | **{ce:+.4}** | {:+.3} | {:+.3} | {cn} |\n\n- 예측: 단측 p {cp:.4} · se {cse:.4} · 반 {ch1:+.4}/{ch2:+.4} · 검정력 {:.0}% → **{}**", cper[0], cper[1], phi(dt / cse - 1.2816) * 100.0, if cp < 0.10 && cper.iter().all(|&x| x > 0.0) { "통과" } else { "불통과" }).unwrap();
    }
    // 매매: −sign(x) · bp/거래
    let pnl = |lo: i64, hi: i64, c: f64| -> [f64; 2] { [0, 1].map(|k| mean(&tr[k].iter().filter(|r| r.0 >= lo && r.0 < hi).map(|r| -r.1.signum() * r.2 - c).collect::<Vec<_>>())) };
    let pool = |p: [f64; 2]| (p[0] + p[1]) / 2.0;
    let mut rng = Rng(0xb3_2026_1214);
    let days: Vec<i64> = { let mut v: Vec<i64> = tr.iter().flatten().map(|r| r.0).collect(); v.sort(); v.dedup(); v };
    let by: Vec<BTreeMap<i64, f64>> = tr.iter().map(|u| u.iter().map(|r| (r.0, -r.1.signum() * r.2 - 10.0)).collect()).collect();
    let mut bs: Vec<f64> = (0..2000).map(|_| { let pk: Vec<i64> = (0..days.len()).map(|_| days[rng.next(days.len())]).collect(); (0..2).map(|k| mean(&pk.iter().filter_map(|d| by[k].get(d).copied()).collect::<Vec<_>>())).sum::<f64>() / 2.0 }).collect();
    bs.sort_by(|x, y| x.total_cmp(y));
    let (sa, sc) = (pool(pnl(0, i64::MAX, 10.0)), pool(pnl(dsplit, i64::MAX, 10.0)));
    writeln!(md, "- 매매 엄격(10bp · bp/거래): 전 구간 {sa:+.2} [{:+.2}, {:+.2}] · 확인 {sc:+.2} → **{}**", bs[50], bs[1949], if sa > 0.0 && bs[50] > 0.0 && sc > 0.0 { "통과" } else { "불통과" }).unwrap();
    let (pdp, pcp) = (pnl(0, dsplit, 0.0), pnl(dsplit, i64::MAX, 0.0));
    let act = pool(pcp);
    let q = (0..300).filter(|_| pool([0, 1].map(|k| mean(&tr[k].iter().filter(|r| r.0 >= dsplit).map(|r| if rng.next(2) == 0 { r.2 } else { -r.2 }).collect::<Vec<_>>()))) < act).count() as f64 / 3.0;
    let good = (0..2).filter(|&k| pdp[k] > 0.0 && pcp[k] > 0.0).count();
    writeln!(md, "- 매매 후보(비용 0): 설계 {:+.2} (ETH {:+.2} · BTC {:+.2}) · 확인 {act:+.2} (ETH {:+.2} · BTC {:+.2}) · 두 구간 + {good}/2 · 무작위 분위 {q:.0} → **{}**", pool(pdp), pdp[0], pdp[1], pcp[0], pcp[1], if pool(pdp) > 0.0 && act > 0.0 && good == 2 && q >= 50.0 { "통과" } else { "불통과" }).unwrap();
    writeln!(md, "\n## 보조\n\n- 거래일 창 평균 x: ETH {:+.2} · BTC {:+.2} bp · 주말 창 평균: ETH {:+.2} · BTC {:+.2}\n- 거래일 창 |x| 평균: ETH {:.1} · BTC {:.1} · 주말: ETH {:.1} · BTC {:.1}", mean(&tr[0].iter().map(|r| r.1).collect::<Vec<_>>()), mean(&tr[1].iter().map(|r| r.1).collect::<Vec<_>>()), mean(&we[0].iter().map(|r| r.1).collect::<Vec<_>>()), mean(&we[1].iter().map(|r| r.1).collect::<Vec<_>>()), mean(&tr[0].iter().map(|r| r.1.abs()).collect::<Vec<_>>()), mean(&tr[1].iter().map(|r| r.1.abs()).collect::<Vec<_>>()), mean(&we[0].iter().map(|r| r.1.abs()).collect::<Vec<_>>()), mean(&we[1].iter().map(|r| r.1.abs()).collect::<Vec<_>>())).unwrap();
    std::fs::write(format!("{}/brrwin.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 할로윈 효과 (docs/prereg/halloween_effect_20261214.md)
///   rtresearch hallo <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_hallo(a: &[String]) {
    const E: [&str; 10] = ["SPY", "QQQ", "SOXL", "IWM", "DIA", "EFA", "EEM", "SMH", "SOXX", "XLK"];
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let ym = |d: i64| { let (y, m, _) = rtbase::civil_from_days(d); y * 12 + m as i64 - 1 };
    let mc: Vec<BTreeMap<i64, f64>> = E.iter().map(|e| { let mut m = BTreeMap::new(); for l in std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines() { let w: Vec<&str> = l.split('\t').collect(); m.insert(ym(pd(w[0])), w[2].parse::<f64>().unwrap().ln()); } m }).collect();
    // 시작 달 s(0 = 1월)로 나눈 반년: 겨울 = [Y·12 + s − 6, Y·12 + s) 끝 달 기준 · 여름 = 그 다음 6달
    // 11~4월 기본: 겨울 끝 = Y 4월 말(인덱스 Y·12 + 3), 겨울 시작 = Y−1 10월 말(Y·12 − 3), 여름 끝 = Y 10월 말(Y·12 + 9)
    let d_of = |k: usize, y: i64, sh: i64| -> Option<f64> { let c = &mc[k]; let (w0, w1, s1) = (y * 12 - 3 + sh, y * 12 + 3 + sh, y * 12 + 9 + sh); Some(((c.get(&w1)? - c.get(&w0)?) - (c.get(&s1)? - c.get(&w1)?)) * 100.0) };
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let per = |ys: &[i64], sh: i64| -> Vec<f64> { (0..10).map(|k| mean(&ys.iter().filter_map(|&y| d_of(k, y, sh)).collect::<Vec<_>>())).collect() };
    let pool = |v: &[f64]| mean(&v.iter().copied().filter(|x| x.is_finite()).collect::<Vec<_>>());
    // 해별 묶음
    let yr = |y: i64, sh: i64| -> Option<f64> { let v: Vec<f64> = (0..10).filter_map(|k| d_of(k, y, sh)).collect(); (!v.is_empty()).then(|| mean(&v)) };
    let (dy, cy): (Vec<i64>, Vec<i64>) = ((2001..=2012).collect(), (2013..=2026).collect());
    let f10 = |p: &[f64]| E.iter().zip(p).map(|(n, v)| format!("{n} {v:+.1}")).collect::<Vec<_>>().join(" · ");
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let mut rng = Rng(0x4a1_2026_1214);
    let boot = |ys: &[i64], rng: &mut Rng| -> (f64, f64) { let v: Vec<f64> = ys.iter().filter_map(|&y| yr(y, 0)).collect(); let b: Vec<f64> = (0..2000).map(|_| mean(&(0..v.len()).map(|_| v[rng.next(v.len())]).collect::<Vec<_>>())).collect(); let m = mean(&b); ((b.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 2000.0).sqrt(), b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0) };
    let (dp, cp) = (per(&dy, 0), per(&cy, 0));
    let dm = mean(&dy.iter().filter_map(|&y| yr(y, 0)).collect::<Vec<_>>());
    let cm = mean(&cy.iter().filter_map(|&y| yr(y, 0)).collect::<Vec<_>>());
    let mut md = format!("# 할로윈 효과 결과 원표 (사전등록 docs/prereg/halloween_effect_20261214.md)\n\n%/년 · 겨울(11~4월) − 여름(5~10월)\n\n| 구간 | 묶음 | ETF 별 |\n|---|---|---|\n| 설계 2001~12 | {dm:+.2} | {} |\n", f10(&dp));
    if !(dm > 0.0) { md += "\n설계 ≤ 0 → 확인 생략 · 예측 불통과\n" } else {
        let (se, p) = boot(&cy, &mut rng);
        let (h1, h2) = (mean(&cy[..7].iter().filter_map(|&y| yr(y, 0)).collect::<Vec<_>>()), mean(&cy[7..].iter().filter_map(|&y| yr(y, 0)).collect::<Vec<_>>()));
        let pass = p < 0.10 && cp.iter().filter(|&&x| x > 0.0).count() >= 5 && h1 * h2 > 0.0;
        writeln!(md, "| **확인 2013~26** | **{cm:+.2}** | {} |\n\n- 예측: 단측 p {p:.4} · se {se:.2} · 반 {h1:+.2}/{h2:+.2} · 검정력 {:.0}% → **{}**", f10(&cp), phi(dm / se - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    // 매매(해마다 d − 0.2%)
    let all: Vec<f64> = (2001..=2026).filter_map(|y| yr(y, 0)).collect();
    let mut b: Vec<f64> = (0..2000).map(|_| mean(&(0..all.len()).map(|_| all[rng.next(all.len())] - 0.2).collect::<Vec<_>>())).collect();
    b.sort_by(|x, y| x.total_cmp(y));
    let sa = mean(&all) - 0.2;
    writeln!(md, "- 매매 엄격(0.2%/년 · %/년): 전 구간 {sa:+.2} [{:+.2}, {:+.2}] · 확인 {:+.2} → **{}**", b[50], b[1949], cm - 0.2, if sa > 0.0 && b[50] > 0.0 && cm - 0.2 > 0.0 { "통과" } else { "불통과" }).unwrap();
    let good = (0..10).filter(|&k| dp[k] > 0.0 && cp[k] > 0.0).count();
    let shifts: Vec<f64> = (0..12).map(|sh| mean(&cy.iter().filter_map(|&y| yr(y, sh)).collect::<Vec<_>>())).collect();
    let q = shifts.iter().filter(|&&x| x < cm).count() as f64 / 11.0 * 100.0;
    writeln!(md, "- 매매 후보(비용 0): 설계 {dm:+.2} · 확인 {cm:+.2} · 두 구간 + {good}/10 · 반년 나누기 12가지 중 분위 {q:.0} → **{}**\n- 시작 달 밀기별 확인 값(0 = 11~4월): {}", if dm > 0.0 && cm > 0.0 && good >= 5 && q >= 50.0 { "통과" } else { "불통과" }, shifts.iter().enumerate().map(|(i, v)| format!("{i}:{v:+.1}")).collect::<Vec<_>>().join(" ")).unwrap();
    // 보조: 겨울만 · 여름만 평균(확인)
    let leg = |k: usize, y: i64, w: bool| -> Option<f64> { let c = &mc[k]; let (w0, w1, s1) = (y * 12 - 3, y * 12 + 3, y * 12 + 9); Some(if w { c.get(&w1)? - c.get(&w0)? } else { c.get(&s1)? - c.get(&w1)? } * 100.0) };
    writeln!(md, "\n## 보조 — 확인 구간 반년 평균 수익(%)\n\n- 겨울 {:+.2} · 여름 {:+.2}", pool(&(0..10).map(|k| mean(&cy.iter().filter_map(|&y| leg(k, y, true)).collect::<Vec<_>>())).collect::<Vec<_>>()), pool(&(0..10).map(|k| mean(&cy.iter().filter_map(|&y| leg(k, y, false)).collect::<Vec<_>>())).collect::<Vec<_>>())).unwrap();
    std::fs::write(format!("{}/hallo.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// BLS 규칙 고용 보고서 날짜: 기준 주(12일이 든 일~토) 끝난 뒤 세 번째 금요일 (docs/prereg/nfp_day_premium_20261214.md)
fn nfp_rule(y: i64, m: i64) -> i64 {
    let d12 = rtbase::days_from_civil(y, m, 12);
    d12 + (6 - (d12 + 4).rem_euclid(7)) + 20
}

/// 고용 보고서 발표일 주식 초과수익 (docs/prereg/nfp_day_premium_20261214.md)
///   rtresearch nfpday <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_nfpday(a: &[String]) {
    for (y, m, want) in [(2024, 2, (2024, 3, 8)), (2024, 7, (2024, 8, 2)), (2024, 8, (2024, 9, 6)), (2024, 9, (2024, 10, 4)), (2024, 11, (2024, 12, 6)), (2025, 1, (2025, 2, 7))] { assert_eq!(nfp_rule(y, m), rtbase::days_from_civil(want.0, want.1, want.2)) }
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let px: Vec<Vec<(i64, f64, f64)>> = ["SPY", "QQQ", "SOXL"].iter().map(|e| std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[1].parse::<f64>().unwrap().ln(), w[2].parse::<f64>().unwrap().ln()) }).collect()).collect();
    let td: std::collections::BTreeSet<i64> = px[0].iter().map(|r| r.0).collect();
    let skip = [(2013, 10), (2013, 11), (2025, 10), (2025, 11), (2025, 12)];
    let ev: std::collections::BTreeSet<i64> = (1999..=2026).flat_map(|y| (1..=12).map(move |m| (y, m))).map(|(y, m)| nfp_rule(y, m)).filter(|&r| { let (ry, rm, _) = rtbase::civil_from_days(r); td.contains(&r) && !skip.contains(&(ry, rm as i64)) }).collect();
    let (d16, dend) = (rtbase::days_from_civil(2016, 1, 1), rtbase::days_from_civil(2026, 12, 12));
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    // kind 0 종가→종가 · 1 전날 종가→시가 · 2 시가→종가 · ctl: 사건 아닌 금요일만 비교군
    let split = |lo: i64, hi: i64, kind: u8, ctl: bool| -> Vec<(Vec<(i64, f64)>, f64)> { px.iter().map(|p| { let (mut e, mut o) = (vec![], vec![]); for i in 1..p.len() { if p[i].0 < lo || p[i].0 >= hi { continue } let r = (match kind { 0 => p[i].2 - p[i - 1].2, 1 => p[i].1 - p[i - 1].2, _ => p[i].2 - p[i].1 }) * 1e4; if ev.contains(&p[i].0) { e.push((p[i].0, r)) } else if !ctl || (p[i].0 + 4).rem_euclid(7) == 5 { o.push(r) } } (e, mean(&o)) }).collect() };
    let diff = |s: &[(Vec<(i64, f64)>, f64)]| -> Vec<f64> { s.iter().map(|(e, b)| mean(&e.iter().map(|r| r.1).collect::<Vec<_>>()) - b).collect() };
    let f3 = |p: &[f64]| format!("{:+.1} (SPY {:+.1} · QQQ {:+.1} · SOXL {:+.1})", mean(p), p[0], p[1], p[2]);
    let mut rng = Rng(0x0f9_2026_1214);
    let boot = |s: &[(Vec<(i64, f64)>, f64)], c: f64, rng: &mut Rng| -> Vec<f64> { let ds: Vec<i64> = { let mut v: Vec<i64> = s.iter().flat_map(|u| u.0.iter().map(|r| r.0)).collect(); v.sort(); v.dedup(); v }; let by: Vec<BTreeMap<i64, f64>> = s.iter().map(|u| u.0.iter().copied().collect()).collect(); (0..2000).map(|_| { let pk: Vec<i64> = (0..ds.len()).map(|_| ds[rng.next(ds.len())]).collect(); mean(&(0..3).map(|k| mean(&pk.iter().filter_map(|d| by[k].get(d).copied()).collect::<Vec<_>>()) - c * s[k].1 - (1.0 - c) * 0.0).collect::<Vec<_>>()) }).collect() };
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let sd = split(0, d16, 0, false);
    let dp = diff(&sd);
    let dm = mean(&dp);
    let dse = { let b = boot(&sd, 1.0, &mut rng); let m = mean(&b); (b.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 2000.0).sqrt() };
    let mut md = format!("# 고용 보고서 발표일 결과 원표 (사전등록 docs/prereg/nfp_day_premium_20261214.md)\n\n발표일 {}개(규칙 · 휴장·셧다운 제외) · bp/날 · 사건 − 비사건\n\n| 구간 | 사건 | 값 |\n|---|---|---|\n| 설계 2000~15 | {} | {} · se {dse:.1} |\n", ev.len(), sd[0].0.len(), f3(&dp));
    let sc = split(d16, dend, 0, false);
    if !(dm > 0.0) { md += "\n설계 ≤ 0 → 확인 생략 · 예측 불통과\n" } else {
        let cp = diff(&sc);
        let b = boot(&sc, 1.0, &mut rng);
        let p = b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
        let hd = sc[0].0[sc[0].0.len() / 2].0;
        let (h1, h2) = (mean(&diff(&split(d16, hd, 0, false))), mean(&diff(&split(hd, dend, 0, false))));
        let pass = p < 0.10 && cp.iter().filter(|&&x| x > 0.0).count() >= 2 && h1 * h2 > 0.0;
        writeln!(md, "| **확인 2016~** | {} | **{}** |\n\n- 예측: 단측 p {p:.4} · 반 {h1:+.1}/{h2:+.1} · 검정력 {:.0}% → **{}**", sc[0].0.len(), f3(&cp), phi(dm / dse - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    // 매매: 사건일 롱(비교군 빼지 않음)
    let tr = |s: &[(Vec<(i64, f64)>, f64)], c: f64| -> Vec<f64> { s.iter().map(|u| mean(&u.0.iter().map(|r| r.1 - c).collect::<Vec<_>>())).collect() };
    let sa_ = split(0, dend, 0, false);
    let mut ab = boot(&sa_, 0.0, &mut rng).into_iter().map(|x| x - 10.0).collect::<Vec<_>>();
    ab.sort_by(|x, y| x.total_cmp(y));
    let (sa, scc) = (mean(&tr(&sa_, 10.0)), mean(&tr(&sc, 10.0)));
    writeln!(md, "- 매매 엄격(10bp · bp/거래): 전 구간 {sa:+.1} [{:+.1}, {:+.1}] · 확인 {scc:+.1} → **{}**", ab[50], ab[1949], if sa > 0.0 && ab[50] > 0.0 && scc > 0.0 { "통과" } else { "불통과" }).unwrap();
    let (td_, tc_) = (tr(&sd, 0.0), tr(&sc, 0.0));
    let good = (0..3).filter(|&k| td_[k] > 0.0 && tc_[k] > 0.0).count();
    let act = mean(&tc_);
    let nc = sc[0].0.len();
    let poolr: Vec<Vec<f64>> = px.iter().map(|p| (1..p.len()).filter(|&i| p[i].0 >= d16 && p[i].0 < dend && !ev.contains(&p[i].0)).map(|i| (p[i].2 - p[i - 1].2) * 1e4).collect()).collect();
    let q = (0..300).filter(|_| mean(&(0..3).map(|k| mean(&(0..nc).map(|_| poolr[k][rng.next(poolr[k].len())]).collect::<Vec<_>>())).collect::<Vec<_>>()) < act).count() as f64 / 3.0;
    writeln!(md, "- 매매 후보(비용 0): 설계 {} · 확인 {} · 두 구간 + {good}/3 · 무작위 날 분위 {q:.0} → **{}**", f3(&td_), f3(&tc_), if mean(&td_) > 0.0 && act > 0.0 && good >= 2 && q >= 50.0 { "통과" } else { "불통과" }).unwrap();
    md += "\n## 보조 (사건 − 비교군, 묶음 bp)\n\n| | 설계 | 확인 |\n|---|---|---|\n";
    for (nm, k, c) in [("전날 종가→시가", 1u8, false), ("시가→종가", 2, false), ("종가→종가 · 비교군 = 고용 없는 금요일", 0, true)] {
        writeln!(md, "| {nm} | {:+.1} | {:+.1} |", mean(&diff(&split(0, d16, k, c))), mean(&diff(&split(d16, dend, k, c)))).unwrap();
    }
    std::fs::write(format!("{}/nfpday.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// VIX 기간구조 재현 (docs/prereg/vix_term_structure_replication_20261214.md)
///   rtresearch vixts2 <fwd_mfe6 폴더(etfon_raw · opt)> <출력 폴더>
pub fn run_vixts2(a: &[String]) {
    // fwd 모드: 전진 판정(docs/prereg/vix_term_structure_fwd_20261214.md) · 10 ETF · 2026-12-07 주 이후
    let fwd = a.get(2).map(|s| s == "fwd").unwrap_or(false);
    #[allow(non_snake_case)]
    let E: Vec<&str> = if fwd { vec!["SPY", "QQQ", "SOXL", "IWM", "DIA", "EFA", "EEM", "SMH", "SOXX", "XLK"] } else { vec!["IWM", "DIA", "EFA", "EEM", "SMH", "SOXX", "XLK"] };
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let wk = |d: i64| (d + 3).div_euclid(7);
    let cboe = |n: &str| -> BTreeMap<i64, f64> { std::fs::read_to_string(format!("{}/opt/{n}_cboe.csv", a[0])).unwrap().lines().skip(1).filter_map(|l| { let w: Vec<&str> = l.split(',').collect(); let m: Vec<i64> = w[0].split('/').map(|v| v.parse().unwrap()).collect(); Some((rtbase::days_from_civil(m[2], m[0], m[1]), w.get(4)?.parse::<f64>().ok()?)) }).collect() };
    let (vix, v3) = (cboe("VIX"), cboe("VIX3M"));
    let mut xw: BTreeMap<i64, f64> = BTreeMap::new();
    for (&d, &c3) in &v3 { if let Some(&c) = vix.get(&d) { if c > 0.0 && c3 > 0.0 { xw.insert(wk(d), (c / c3).ln()); } } }
    let ow: Vec<BTreeMap<i64, (f64, f64)>> = E.iter().map(|e| { let mut m: BTreeMap<i64, (f64, f64)> = BTreeMap::new(); for l in std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines() { let w: Vec<&str> = l.split('\t').collect(); let (d, o, c) = (pd(w[0]), w[1].parse::<f64>().unwrap().ln(), w[2].parse::<f64>().unwrap().ln()); m.entry(wk(d)).and_modify(|v| v.1 = c).or_insert((o, c)); } m }).collect();
    let (w0, w18, wend) = (wk(rtbase::days_from_civil(2009, 10, 1)), wk(rtbase::days_from_civil(2018, 1, 1)), wk(rtbase::days_from_civil(2026, 12, 4)));
    let part = |lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> { ow.iter().map(|m| xw.iter().filter(|(&w, _)| w >= lo.max(w0) && w < hi).filter_map(|(&w, &x)| { let (o, c) = m.get(&(w + 1))?; Some((w, x, (c - o) * 1e4)) }).collect()).collect() };
    let f7 = |p: &[f64]| E.iter().zip(p).map(|(n, v)| format!("{n} {v:+.3}")).collect::<Vec<_>>().join(" · ");
    if fwd {
        let lo = wk(rtbase::days_from_civil(2026, 12, 7));
        let pt = part(lo, i64::MAX);
        let n0 = pt[0].len();
        if n0 < 20 { println!("vixts fwd: 주 {n0} → 주 부족"); return; }
        let (e, p, se, per, _, _, n) = day_pool(&pt, 0x7f_2026_1214);
        let pass = n0 >= 20 && p < 0.10 && per.iter().filter(|&&x| x > 0.0).count() >= 5;
        println!("vixts fwd: 주 {n} · IC 평균 {e:+.4} · 단측 p {p:.4} · se {se:.4} · {} → {}", f7(&per), if n0 < 20 { "주 부족" } else if pass { "통과" } else { "불통과" });
        return;
    }
    let (de, _, dse, dper, _, _, dn) = day_pool(&part(0, w18), 0x7d_2026_1214);
    let (e, p, se, per, h1, h2, n) = day_pool(&part(w18, wend), 0x7e_2026_1214);
    let pass = p < 0.10 && per.iter().filter(|&&x| x > 0.0).count() >= 5;
    let md = format!("# VIX 기간구조 재현 결과 원표 (사전등록 docs/prereg/vix_term_structure_replication_20261214.md)\n\n## 주 판정 — 확인 2018~ ({n}주)\n\nIC 평균 **{e:+.4}** · 단측 p {p:.4} · se {se:.4} · 반 {h1:+.4}/{h2:+.4} → **{}**\n\n{}\n\n## 보조 — 2009-10~2017 ({dn}주)\n\nIC 평균 {de:+.4} (se {dse:.4}) · {}\n", if pass { "통과" } else { "불통과" }, f7(&per), f7(&dper));
    std::fs::write(format!("{}/vixts2.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// Cboe 주식 풋/콜 비율 → 다음 주 (docs/prereg/equity_put_call_ratio_20261214.md)
///   rtresearch pcr <fwd_mfe6 폴더(etfon_raw · opt)> <출력 폴더>
pub fn run_pcr(a: &[String]) {
    const E: [&str; 10] = ["SPY", "QQQ", "SOXL", "IWM", "DIA", "EFA", "EEM", "SMH", "SOXX", "XLK"];
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let wk = |d: i64| (d + 3).div_euclid(7);
    let mdy = |s: &str| -> Option<i64> { let m: Vec<i64> = s.trim().split('/').map(|v| v.parse().ok()).collect::<Option<_>>()?; (m.len() == 3).then(|| rtbase::days_from_civil(m[2], m[0], m[1])) };
    // 주별 ln(P/C) 평균
    let mut pw: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
    for l in std::fs::read_to_string(format!("{}/opt/pc_equitypc.csv", a[0])).unwrap().lines() { let w: Vec<&str> = l.split(',').collect(); if w.len() < 5 { continue } let (Some(d), Ok(r)) = (mdy(w[0]), w[4].trim().parse::<f64>()) else { continue }; if r > 0.0 { let e = pw.entry(wk(d)).or_insert((0.0, 0.0)); e.0 += r.ln(); e.1 += 1.0; } }
    let pv: Vec<(i64, f64)> = pw.iter().map(|(&w, &(s, n))| (w, s / n)).collect();
    let xw: BTreeMap<i64, f64> = (50..pv.len()).map(|i| (pv[i].0, pv[i].1 - pv[i - 50..i].iter().map(|v| v.1).sum::<f64>() / 50.0)).collect();
    let ow: Vec<BTreeMap<i64, (f64, f64)>> = E.iter().map(|e| { let mut m: BTreeMap<i64, (f64, f64)> = BTreeMap::new(); for l in std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines() { let w: Vec<&str> = l.split('\t').collect(); let (d, o, c) = (pd(w[0]), w[1].parse::<f64>().unwrap().ln(), w[2].parse::<f64>().unwrap().ln()); m.entry(wk(d)).and_modify(|v| v.1 = c).or_insert((o, c)); } m }).collect();
    let (w13, wend) = (wk(rtbase::days_from_civil(2013, 1, 1)), wk(rtbase::days_from_civil(2019, 10, 1)));
    let part = |lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> { ow.iter().map(|m| xw.iter().filter(|(&w, _)| w >= lo && w < hi).filter_map(|(&w, &x)| { let (o, c) = m.get(&(w + 1))?; Some((w, x, (c - o) * 1e4)) }).collect()).collect() };
    let f10 = |p: &[f64], d: usize| E.iter().zip(p).map(|(n, v)| format!("{n} {v:+.*}", d)).collect::<Vec<_>>().join(" · ");
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let (pd_, pc_) = (part(0, w13), part(w13, wend));
    let w0 = xw.keys().next().copied().unwrap();
    let (de, _, dse, dper, _, _, dn) = day_pool(&pd_, 0x9c_2026_1214);
    let mut md = format!("# 풋/콜 비율 결과 원표 (사전등록 docs/prereg/equity_put_call_ratio_20261214.md)\n\n첫 신호 주 시작일 {} · 주 {}개\n\n## 예측\n\n- 설계 ({dn}주): IC 평균 **{de:+.4}** · se {dse:.4} · {}\n", { let (y, m, d) = rtbase::civil_from_days(w0 * 7 - 3); format!("{y}-{m:02}-{d:02}") }, xw.len(), f10(&dper, 3));
    if !(de > 0.0) { md += "- 설계 ≤ 0 → 확인 생략 · **예측 불통과**\n" } else {
        let (e, p, se, per, h1, h2, n) = day_pool(&pc_, 0x9d_2026_1214);
        let pass = p < 0.10 && per.iter().filter(|&&x| x > 0.0).count() >= 5 && h1 * h2 > 0.0;
        writeln!(md, "- 확인 ({n}주): IC 평균 **{e:+.4}** · 단측 p {p:.4} · se {se:.4} · 반 {h1:+.4}/{h2:+.4} · 검정력 {:.0}% → **{}**\n- {}", phi(de / se - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }, f10(&per, 3)).unwrap();
    }
    // 매매: 주별 ETF 평균 sign(x)·y − c
    let wkly = |pt: &[Vec<(i64, f64, f64)>], c: f64, sg: &dyn Fn(i64, f64) -> f64| -> BTreeMap<i64, f64> { let mut m: BTreeMap<i64, (f64, f64)> = BTreeMap::new(); for u in pt { for &(w, x, y) in u { let e = m.entry(w).or_insert((0.0, 0.0)); e.0 += sg(w, x) * y - c; e.1 += 1.0; } } m.into_iter().map(|(w, (s, n))| (w, s / n)).collect() };
    let sgn = |_: i64, x: f64| x.signum();
    let per_etf = |pt: &[Vec<(i64, f64, f64)>], f: &dyn Fn(f64, f64) -> f64| -> Vec<f64> { pt.iter().map(|u| mean(&u.iter().map(|r| f(r.1, r.2)).collect::<Vec<_>>())).collect() };
    let all: Vec<f64> = wkly(&part(0, wend), 10.0, &sgn).into_values().collect();
    let mut rng = Rng(0x9e_2026_1214);
    let mut b: Vec<f64> = (0..2000).map(|_| mean(&(0..all.len()).map(|_| all[rng.next(all.len())]).collect::<Vec<_>>())).collect();
    b.sort_by(|x, y| x.total_cmp(y));
    let (sa, sc) = (mean(&all), mean(&wkly(&pc_, 10.0, &sgn).into_values().collect::<Vec<_>>()));
    writeln!(md, "\n## 매매 (sign(x) 방향 · bp/주)\n\n- 엄격(10bp): 전 구간 {sa:+.1} [{:+.1}, {:+.1}] · 확인 {sc:+.1} → **{}**", b[50], b[1949], if sa > 0.0 && b[50] > 0.0 && sc > 0.0 { "통과" } else { "불통과" }).unwrap();
    let (td, tc) = (per_etf(&pd_, &|x, y| x.signum() * y), per_etf(&pc_, &|x, y| x.signum() * y));
    let (dm, cm) = (mean(&wkly(&pd_, 0.0, &sgn).into_values().collect::<Vec<_>>()), mean(&wkly(&pc_, 0.0, &sgn).into_values().collect::<Vec<_>>()));
    let good = (0..10).filter(|&k| td[k] > 0.0 && tc[k] > 0.0).count();
    let cw: Vec<i64> = { let mut v: Vec<i64> = pc_.iter().flatten().map(|r| r.0).collect(); v.sort(); v.dedup(); v };
    let q = (0..300).filter(|_| { let s: BTreeMap<i64, f64> = cw.iter().map(|&w| (w, if rng.next(2) == 0 { 1.0 } else { -1.0 })).collect(); mean(&wkly(&pc_, 0.0, &|w, _| s[&w]).into_values().collect::<Vec<_>>()) < cm }).count() as f64 / 3.0;
    let lo = |pt: &[Vec<(i64, f64, f64)>]| mean(&wkly(pt, 0.0, &|_, _| 1.0).into_values().collect::<Vec<_>>());
    writeln!(md, "- 후보(비용 0): 설계 {dm:+.1} · 확인 {cm:+.1} · 두 구간 + {good}/10 · 무작위 부호 분위 {q:.0} → **{}**\n- 확인 ETF 별: {}\n- 롱만(비용 0): 설계 {:+.1} · 확인 {:+.1}", if dm > 0.0 && cm > 0.0 && good >= 5 && q >= 50.0 { "통과" } else { "불통과" }, f10(&tc, 1), lo(&pd_), lo(&pc_)).unwrap();
    // 보조: VIX/VIX3M 과 상관
    let cboe = |n: &str| -> BTreeMap<i64, f64> { std::fs::read_to_string(format!("{}/opt/{n}_cboe.csv", a[0])).unwrap().lines().skip(1).filter_map(|l| { let w: Vec<&str> = l.split(',').collect(); Some((mdy(w[0])?, w.get(4)?.parse::<f64>().ok()?)) }).collect() };
    let (vix, v3) = (cboe("VIX"), cboe("VIX3M"));
    let mut vt: BTreeMap<i64, f64> = BTreeMap::new();
    for (&d, &c3) in &v3 { if let Some(&c) = vix.get(&d) { if c > 0.0 && c3 > 0.0 { vt.insert(wk(d), (c / c3).ln()); } } }
    let pr: Vec<(f64, f64)> = xw.iter().filter_map(|(w, &x)| Some((x, *vt.get(w)?))).collect();
    writeln!(md, "\n## 보조\n\n- 같은 주 x 와 ln(VIX/VIX3M) 순위 상관: {:+.3} ({}주)", spear(&pr), pr.len()).unwrap();
    std::fs::write(format!("{}/pcr.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// ETF 급락일 다음 날 장중 반등 (docs/prereg/etf_crash_bounce_20261214.md)
///   rtresearch crashb <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_crashb(a: &[String]) {
    // surge8 모드: docs/prereg/sector_surge_fade_20261214.md · 섹터 8개 · 급등 · 숏(y 부호 뒤집음)
    let s8 = a.get(2).map(|s| s == "surge8").unwrap_or(false);
    #[allow(non_snake_case)]
    let E: Vec<&str> = if s8 { vec!["XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"] } else { vec!["SPY", "QQQ", "SOXL", "IWM", "DIA", "EFA", "EEM", "SMH", "SOXX", "XLK"] };
    let (ne_, dd, sg) = (E.len(), if s8 { 1.0 } else { -1.0 }, if s8 { -1.0 } else { 1.0 });
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let px: Vec<Vec<(i64, f64, f64)>> = E.iter().map(|e| std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[1].parse::<f64>().unwrap().ln(), w[2].parse::<f64>().unwrap().ln()) }).collect()).collect();
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    // (날 t, 사건?, y) · kind 0 다음 날 시가→종가 · 1 종가→다음 날 시가 · 2 다음 날 시가→3일째 종가 · dir −1 급락 · +1 급등
    let rows = |k: usize, kind: u8, dir: f64| -> Vec<(i64, bool, f64)> {
        let p = &px[k];
        let r: Vec<f64> = (0..p.len()).map(|i| if i == 0 { 0.0 } else { p[i].2 - p[i - 1].2 }).collect();
        (61..p.len().saturating_sub(3)).map(|i| {
            let w = &r[i - 60..i]; let m = mean(w); let sd = (w.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 59.0).sqrt();
            let y = match kind { 0 => p[i + 1].2 - p[i + 1].1, 1 => p[i + 1].1 - p[i].2, _ => p[i + 3].2 - p[i + 1].1 } * 1e4 * sg;
            (p[i].0, dir * r[i] > 2.0 * sd, y)
        }).collect()
    };
    let (d16, dend) = (rtbase::days_from_civil(2016, 1, 1), rtbase::days_from_civil(2026, 12, 11));
    let sub = |kind: u8, dir: f64, lo: i64, hi: i64| -> Vec<(Vec<(i64, f64)>, f64)> { (0..ne_).map(|k| { let rs = rows(k, kind, dir); let ev: Vec<(i64, f64)> = rs.iter().filter(|r| r.0 >= lo && r.0 < hi && r.1).map(|r| (r.0, r.2)).collect(); let ne: Vec<f64> = rs.iter().filter(|r| r.0 >= lo && r.0 < hi && !r.1).map(|r| r.2).collect(); (ev, mean(&ne)) }).collect() };
    let diff = |s: &[(Vec<(i64, f64)>, f64)], c: f64| -> Vec<f64> { s.iter().map(|(e, b)| mean(&e.iter().map(|r| r.1).collect::<Vec<_>>()) - c * b).collect() };
    let pool = |v: &[f64]| mean(&v.iter().copied().filter(|x| x.is_finite()).collect::<Vec<_>>());
    let mut rng = Rng(0xc4a_2026_1214);
    let boot = |s: &[(Vec<(i64, f64)>, f64)], c: f64, rng: &mut Rng| -> Vec<f64> {
        let mut ds: Vec<i64> = s.iter().flat_map(|u| u.0.iter().map(|r| r.0)).collect(); ds.sort(); ds.dedup();
        let by: Vec<BTreeMap<i64, f64>> = s.iter().map(|u| u.0.iter().copied().collect()).collect();
        (0..2000).map(|_| { let pk: Vec<i64> = (0..ds.len()).map(|_| ds[rng.next(ds.len())]).collect(); pool(&(0..ne_).map(|k| mean(&pk.iter().filter_map(|d| by[k].get(d).copied()).collect::<Vec<_>>()) - c * s[k].1).collect::<Vec<_>>()) }).collect()
    };
    let sd_ = |b: &[f64]| { let m = mean(b); (b.iter().map(|x| (x - m).powi(2)).sum::<f64>() / b.len() as f64).sqrt() };
    let f10 = |p: &[f64]| E.iter().zip(p).map(|(n, v)| format!("{n} {v:+.1}")).collect::<Vec<_>>().join(" · ");
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let (sd, sc) = (sub(0, dd, 0, d16), sub(0, dd, d16, dend));
    let (dp, cp) = (diff(&sd, 1.0), diff(&sc, 1.0));
    let dm = pool(&dp);
    let dse = sd_(&boot(&sd, 1.0, &mut rng));
    let ne = |s: &[(Vec<(i64, f64)>, f64)]| s.iter().map(|u| u.0.len()).sum::<usize>();
    let mut md = if s8 { String::from("# 섹터 ETF 급등 되밀림 결과 원표 (사전등록 docs/prereg/sector_surge_fade_20261214.md)\n\n아래 «급락» 줄은 surge8 모드에서 «급등 → 숏(부호 뒤집음)» 이다 · 보조 표도 부호 뒤집힘\n") } else { String::new() };
    md += &format!("# ETF 급락 반등 결과 원표 (사전등록 docs/prereg/etf_crash_bounce_20261214.md)\n\nbp · 다음 날 시가→종가 · 사건 − 비사건\n\n| 구간 | 사건(ETF 합) | 묶음 | ETF 별 |\n|---|---|---|---|\n| 설계 2000~15 | {} | {dm:+.1} (se {dse:.1}) | {} |\n", ne(&sd), f10(&dp));
    let cm = pool(&cp);
    if !(dm > 0.0) { md += "\n설계 ≤ 0 → 확인 생략 · **예측 불통과**\n" } else {
        let b = boot(&sc, 1.0, &mut rng);
        let p = b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
        let hd = { let mut v: Vec<i64> = sc.iter().flat_map(|u| u.0.iter().map(|r| r.0)).collect(); v.sort(); v[v.len() / 2] };
        let (h1, h2) = (pool(&diff(&sub(0, dd, d16, hd), 1.0)), pool(&diff(&sub(0, dd, hd, dend), 1.0)));
        let pass = p < 0.10 && cp.iter().filter(|&&x| x > 0.0).count() >= (ne_ + 1) / 2 && h1 * h2 > 0.0;
        writeln!(md, "| **확인 2016~** | {} | **{cm:+.1}** | {} |\n\n- 예측: 단측 p {p:.4} · se {:.1} · 반 {h1:+.1}/{h2:+.1} · 검정력 {:.0}% → **{}**", ne(&sc), f10(&cp), sd_(&b), phi(dm / sd_(&b) - 1.2816) * 100.0, if pass { "통과" } else { "불통과" }).unwrap();
    }
    // 매매: 사건 롱 그대로
    let sa = sub(0, dd, 0, dend);
    let mut ab: Vec<f64> = boot(&sa, 0.0, &mut rng).into_iter().map(|x| x - 10.0).collect();
    ab.sort_by(|x, y| x.total_cmp(y));
    let (ta, tc, td) = (pool(&diff(&sa, 0.0)) - 10.0, diff(&sc, 0.0), diff(&sd, 0.0));
    writeln!(md, "- 매매 엄격(10bp · bp/거래): 전 구간 {ta:+.1} [{:+.1}, {:+.1}] · 확인 {:+.1} → **{}**", ab[50], ab[1949], pool(&tc) - 10.0, if ta > 0.0 && ab[50] > 0.0 && pool(&tc) - 10.0 > 0.0 { "통과" } else { "불통과" }).unwrap();
    let good = (0..ne_).filter(|&k| td[k] > 0.0 && tc[k] > 0.0).count();
    let act = pool(&tc);
    let poolr: Vec<Vec<f64>> = (0..ne_).map(|k| rows(k, 0, dd).into_iter().filter(|r| r.0 >= d16 && r.0 < dend && !r.1).map(|r| r.2).collect()).collect();
    let q = (0..300).filter(|_| pool(&(0..ne_).map(|k| { let n = sc[k].0.len(); if n == 0 || poolr[k].is_empty() { f64::NAN } else { mean(&(0..n).map(|_| poolr[k][rng.next(poolr[k].len())]).collect::<Vec<_>>()) } }).collect::<Vec<_>>()) < act).count() as f64 / 3.0;
    writeln!(md, "- 매매 후보(비용 0): 설계 {:+.1} · 확인 {act:+.1} · 두 구간 + {good}/10 · 무작위 날 분위 {q:.0} → **{}**\n- 확인 ETF 별(사건 수익): {}", pool(&td), if pool(&td) > 0.0 && act > 0.0 && good >= (ne_ + 1) / 2 && q >= 50.0 { "통과" } else { "불통과" }, f10(&tc)).unwrap();
    md += "\n## 보조 (사건 − 비사건, 묶음 bp)\n\n| | 설계 | 확인 |\n|---|---|---|\n";
    for (nm, kind, dir) in [("급락일 종가→다음 날 시가", 1u8, -1.0), ("다음 날 시가→3일째 종가", 2, -1.0), ("급등일 다음 날 시가→종가", 0, 1.0)] {
        writeln!(md, "| {nm} | {:+.1} | {:+.1} |", pool(&diff(&sub(kind, dir, 0, d16), 1.0)), pool(&diff(&sub(kind, dir, d16, dend), 1.0))).unwrap();
    }
    std::fs::write(format!("{}/{}.md", a[1], if s8 { "surge8" } else { "crashb" }), &md).unwrap();
    println!("{md}");
}

/// 섹터 모멘텀 단면 (docs/prereg/sector_momentum_20261214.md)
///   rtresearch secmom <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_secmom(a: &[String]) {
    const E: [&str; 9] = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"];
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let ym = |d: i64| { let (y, m, _) = rtbase::civil_from_days(d); y * 12 + m as i64 - 1 };
    // 달 → (첫 시가, 마지막 종가) 로그
    let mo: Vec<BTreeMap<i64, (f64, f64)>> = E.iter().map(|e| { let mut m: BTreeMap<i64, (f64, f64)> = BTreeMap::new(); for l in std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines() { let w: Vec<&str> = l.split('\t').collect(); let (d, o, c) = (pd(w[0]), w[1].parse::<f64>().unwrap().ln(), w[2].parse::<f64>().unwrap().ln()); m.entry(ym(d)).and_modify(|v| v.1 = c).or_insert((o, c)); } m }).collect();
    // kind 0 = 6개월 · 1 = 12−1 · 2 = 1개월
    let month = |m: i64, kind: u8| -> Option<Vec<(f64, f64)>> { (0..9).map(|k| { let c = |i: i64| mo[k].get(&i).map(|v| v.1); let x = match kind { 0 => c(m)? - c(m - 6)?, 1 => c(m - 1)? - c(m - 12)?, _ => c(m)? - c(m - 1)? }; let (o, cl) = mo[k].get(&(m + 1))?; Some((x, (cl - o) * 1e4)) }).collect() };
    let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
    let ics = |lo: i64, hi: i64, kind: u8| -> Vec<f64> { (lo..=hi).filter_map(|m| month(m, kind).map(|p| spear(&p))).collect() };
    let ls = |p: &[(f64, f64)]| -> f64 { let mut v = p.to_vec(); v.sort_by(|a, b| b.0.total_cmp(&a.0)); (v[..3].iter().map(|r| r.1).sum::<f64>() - v[6..].iter().map(|r| r.1).sum::<f64>()) / 3.0 };
    let lss = |lo: i64, hi: i64| -> Vec<f64> { (lo..=hi).filter_map(|m| month(m, 0).map(|p| ls(&p))).collect() };
    let (d0, d1, c0, c1) = (2000 * 12 + 6, 2012 * 12 + 11, 2013 * 12, 2026 * 12 + 9);
    let mut rng = Rng(0x5ec_2026_1214);
    let bootp = |v: &[f64], rng: &mut Rng| -> (f64, f64, f64, f64) { let mut b: Vec<f64> = (0..2000).map(|_| mean(&(0..v.len()).map(|_| v[rng.next(v.len())]).collect::<Vec<_>>())).collect(); let m = mean(&b); let se = (b.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 2000.0).sqrt(); b.sort_by(|x, y| x.total_cmp(y)); (se, b.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0, b[50], b[1949]) };
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let (di, ci) = (ics(d0, d1, 0), ics(c0, c1, 0));
    let (dm, cm) = (mean(&di), mean(&ci));
    let (dse, ..) = bootp(&di, &mut rng);
    let mut md = format!("# 섹터 모멘텀 결과 원표 (사전등록 docs/prereg/sector_momentum_20261214.md)\n\n## 예측 (달별 9섹터 순위상관 평균)\n\n- 설계 ({}달): IC {dm:+.4} · se {dse:.4}\n", di.len());
    if !(dm > 0.0) { md += "- 설계 ≤ 0 → 확인 생략 · **예측 불통과**\n" } else {
        let (se, p, ..) = bootp(&ci, &mut rng);
        let (h1, h2) = (mean(&ci[..ci.len() / 2]), mean(&ci[ci.len() / 2..]));
        writeln!(md, "- 확인 ({}달): IC **{cm:+.4}** · 단측 p {p:.4} · se {se:.4} · 반 {h1:+.4}/{h2:+.4} · 검정력 {:.0}% → **{}**", ci.len(), phi(dm / se - 1.2816) * 100.0, if cm > 0.0 && p < 0.10 && h1 * h2 > 0.0 { "통과" } else { "불통과" }).unwrap();
    }
    let all: Vec<f64> = lss(d0, c1).into_iter().map(|x| x - 20.0).collect();
    let (_, _, lo, hi) = bootp(&all, &mut rng);
    let (ld, lc) = (lss(d0, d1), lss(c0, c1));
    let (sa, sc) = (mean(&all), mean(&lc) - 20.0);
    writeln!(md, "\n## 매매 (상위3 − 하위3 · bp/달)\n\n- 엄격(20bp/달): 전 구간 {sa:+.1} [{lo:+.1}, {hi:+.1}] · 확인 {sc:+.1} → **{}**", if sa > 0.0 && lo > 0.0 && sc > 0.0 { "통과" } else { "불통과" }).unwrap();
    let (dl, cl) = (mean(&ld), mean(&lc));
    let (h1, h2) = (mean(&lc[..lc.len() / 2]), mean(&lc[lc.len() / 2..]));
    let cms: Vec<Vec<(f64, f64)>> = (c0..=c1).filter_map(|m| month(m, 0)).collect();
    let q = (0..300).filter(|_| mean(&cms.iter().map(|p| { let mut v = p.clone(); for i in (1..9).rev() { let j = rng.next(i + 1); let t = v[i].0; v[i].0 = v[j].0; v[j].0 = t; } ls(&v) }).collect::<Vec<_>>()) < cl).count() as f64 / 3.0;
    writeln!(md, "- 후보(비용 0): 설계 {dl:+.1} · 확인 {cl:+.1} · 확인 반 {h1:+.1}/{h2:+.1} · 무작위 순위 분위 {q:.0} → **{}**", if dl > 0.0 && cl > 0.0 && h1 > 0.0 && h2 > 0.0 && q >= 50.0 { "통과" } else { "불통과" }).unwrap();
    md += "\n## 보조 (IC 평균)\n\n| 신호 | 설계 | 확인 |\n|---|---|---|\n";
    for (nm, k) in [("12−1개월", 1u8), ("1개월", 2)] { writeln!(md, "| {nm} | {:+.4} | {:+.4} |", mean(&ics(d0, d1, k)), mean(&ics(c0, c1, k))).unwrap(); }
    std::fs::write(format!("{}/secmom.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 월말 리밸런싱 재현 — 섹터 9개 (docs/prereg/month_end_rebalancing_sectors_20261214.md)
///   rtresearch rebal5 <fwd_mfe6 폴더(etfon_raw)> <출력 폴더>
pub fn run_rebal5(a: &[String]) {
    const E: [&str; 9] = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"];
    let pd = |s: &str| -> i64 { let w: Vec<i64> = s.split('-').map(|v| v.parse().unwrap()).collect(); rtbase::days_from_civil(w[0], w[1], w[2]) };
    let load = |e: &str| -> BTreeMap<i64, f64> { std::fs::read_to_string(format!("{}/etfon_raw/{e}.tsv", a[0])).unwrap().lines().map(|l| { let w: Vec<&str> = l.split('\t').collect(); (pd(w[0]), w[2].parse::<f64>().unwrap().ln()) }).collect() };
    let (spy, tlt) = (load("SPY"), load("TLT"));
    let sec: Vec<BTreeMap<i64, f64>> = E.iter().map(|e| load(e)).collect();
    let ym = |d: i64| { let (y, m, _) = rtbase::civil_from_days(d); y * 12 + m as i64 - 1 };
    let mut months: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for &d in spy.keys() { months.entry(ym(d)).or_default().push(d) }
    let (m16, last) = (2016 * 12, ym(rtbase::days_from_civil(2026, 12, 1)));
    let mut ev: Vec<(i64, i64, i64, f64)> = vec![];
    for (&m, ds) in &months {
        if m >= last || ds.len() < 10 { continue }
        let Some(prev) = months.get(&(m - 1)).and_then(|v| v.last().copied()) else { continue };
        let (s, e) = (ds[ds.len() - 5], *ds.last().unwrap());
        let (Some(a1), Some(a0), Some(b1), Some(b0)) = (spy.get(&s), spy.get(&prev), tlt.get(&s), tlt.get(&prev)) else { continue };
        ev.push((m, s, e, (a1 - a0) - (b1 - b0)));
    }
    let rows = |t: &BTreeMap<i64, f64>, lo: i64| -> Vec<(i64, f64, f64)> { ev.iter().filter(|r| r.0 >= lo).filter_map(|r| Some((r.0, -r.3, t.get(&r.2)? - t.get(&r.1)?))).collect() };
    let ic = |v: &[(i64, f64, f64)]| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let all: Vec<Vec<(i64, f64, f64)>> = sec.iter().map(|t| rows(t, 0)).collect();
    let (e, p, se, per, h1, h2, n) = day_pool(&all, 0x7ef_2026_1214);
    let c: Vec<f64> = sec.iter().map(|t| ic(&rows(t, m16))).collect();
    let cm = c.iter().sum::<f64>() / 9.0;
    let pass = p < 0.10 && per.iter().filter(|&&x| x > 0.0).count() >= 5 && cm > 0.0;
    let f9 = |v: &[f64]| E.iter().zip(v).map(|(nm, x)| format!("{nm} {x:+.3}")).collect::<Vec<_>>().join(" · ");
    let md = format!("# 월말 리밸런싱 섹터 재현 결과 원표 (사전등록 docs/prereg/month_end_rebalancing_sectors_20261214.md)\n\n## 주 판정 — 전체 2002-08~ ({n}달)\n\n−IC 묶음 **{e:+.4}** · 단측 p {p:.4} · se {se:.4} · 반 {h1:+.4}/{h2:+.4} · 2016~ 묶음 {cm:+.4} → **{}**\n\n- 전체: {}\n- 2016~: {}\n\n## 보조\n\n- 2016~ 방어(XLP·XLU) 평균 {:+.3} · 나머지 7 평균 {:+.3}\n", if pass { "통과" } else { "불통과" }, f9(&per), f9(&c), (c[6] + c[7]) / 2.0, (c.iter().sum::<f64>() - c[6] - c[7]) / 7.0);
    std::fs::write(format!("{}/rebal5.md", a[1]), &md).unwrap();
    println!("{md}");
}

/// 날 단위 표본(종목별 (날, x, y)) 묶음 IC · 날 블록 부트스트랩 2000 → (E, 단측 p(≤0), se, 종목별, 앞 반, 뒤 반, 날 수)
fn day_pool(cf: &[Vec<(i64, f64, f64)>], seed: u64) -> (f64, f64, f64, Vec<f64>, f64, f64, usize) {
    let ic = |v: &[(i64, f64, f64)]| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let per: Vec<f64> = cf.iter().map(|u| ic(u)).collect();
    let e = per.iter().sum::<f64>() / per.len() as f64;
    let days: Vec<i64> = { let mut v: Vec<i64> = cf.iter().flatten().map(|r| r.0).collect(); v.sort(); v.dedup(); v };
    let byd: Vec<BTreeMap<i64, (f64, f64)>> = cf.iter().map(|u| u.iter().map(|r| (r.0, (r.1, r.2))).collect()).collect();
    let mut rng = Rng(seed);
    let bs: Vec<f64> = (0..2000).map(|_| { let pick: Vec<i64> = (0..days.len()).map(|_| days[rng.next(days.len())]).collect(); byd.iter().map(|m| spear(&pick.iter().filter_map(|dd| m.get(dd).copied()).collect::<Vec<_>>())).sum::<f64>() / byd.len() as f64 }).collect();
    let mu = bs.iter().sum::<f64>() / 2000.0;
    let se = (bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 1999.0).sqrt();
    let p = bs.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
    let half = days[days.len() / 2];
    let h = |lo: i64, hi: i64| cf.iter().map(|u| ic(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).copied().collect::<Vec<_>>())).sum::<f64>() / cf.len() as f64;
    (e, p, se, per, h(i64::MIN, half), h(half, i64::MAX), days.len())
}

/// 스테이블코인 하루 공급 증가 → 다음 24h (docs/prereg/stablecoin_issuance_20261213.md)
///   rtresearch stable <m1t> <stable 폴더(sc_1.tsv · sc_2.tsv)>
pub fn run_stable(a: &[String]) {
    const DAY: i64 = 86_400_000;
    let d1 = rtbase::days_from_civil(2026, 8, 23) * DAY;
    let d0 = rtbase::days_from_civil(2024, 7, 23) * DAY;
    let rd = |f: &str| -> BTreeMap<i64, f64> { std::fs::read_to_string(format!("{}/{f}", a[1])).unwrap().lines().filter_map(|l| { let mut it = l.split('\t'); Some((it.next()?.parse::<i64>().ok()? * 1000, it.next()?.parse::<f64>().ok()?)) }).collect() };
    let (ut, uc) = (rd("sc_1.tsv"), rd("sc_2.tsv"));
    let g = |m: &BTreeMap<i64, f64>, dd: i64| -> f64 { match (m.get(&dd), m.get(&(dd - DAY))) { (Some(a), Some(b)) if *a > 0.0 && *b > 0.0 => (a / b).ln(), _ => f64::NAN } };
    let tot = |dd: i64| -> f64 { match (ut.get(&dd), uc.get(&dd)) { (Some(a), Some(b)) => a + b, _ => f64::NAN } };
    let gt = |dd: i64| (tot(dd) / tot(dd - DAY)).ln();
    let gu = |dd: i64| g(&ut, dd);
    let gc = |dd: i64| g(&uc, dd);
    let dev = |f: &dyn Fn(i64) -> f64, dd: i64| -> f64 { let past: Vec<f64> = (1..=30).map(|k| f(dd - k * DAY)).collect(); if past.iter().any(|v| !v.is_finite()) { return f64::NAN } f(dd) - past.iter().sum::<f64>() / 30.0 };
    // 판 0 = 주(합계 − 30일 평균) · 1 = 합계 그대로 · 2 = USDT · 3 = USDC
    let xof = |v: usize, dd: i64| -> f64 { match v { 0 => dev(&gt, dd), 1 => gt(dd), 2 => dev(&gu, dd), _ => dev(&gc, dd) } };
    // 행[판][종목] = (날, x, z, y) · 결정 τ = D + 48h
    let mut rows: Vec<Vec<Vec<(i64, f64, f64, f64)>>> = vec![vec![]; 4];
    let mut rev: Vec<(f64, f64)> = vec![];
    for (k, s) in ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"].iter().enumerate() {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let lp = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
        for r in rows.iter_mut() { r.push(vec![]) }
        let mut dd = d0 - 2 * DAY;
        while dd + 3 * DAY <= END {
            let tau = dd + 2 * DAY;
            let (z, y) = (lp(tau) - lp(tau - DAY), lp(tau + DAY) - lp(tau));
            if z.is_finite() && y.is_finite() {
                for v in 0..4 { let x = xof(v, dd); if x.is_finite() { rows[v][k].push((tau / DAY, x, z, y)) } }
                // 반대 방향(ETH · 설계): 날 D 직전 24h 수익 ↔ x
                let past = lp(dd) - lp(dd - DAY);
                if k == 0 && tau < d1 && past.is_finite() && xof(0, dd).is_finite() { rev.push((past, xof(0, dd))) }
            }
            dd += DAY;
        }
    }
    let part = |v: usize, lo: i64, hi: i64| -> Vec<Vec<(i64, f64, f64)>> { rows[v].iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 * DAY >= lo && r.0 * DAY < hi).copied().collect::<Vec<_>>())).collect() };
    let pt = |c: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = c.iter().map(|u| spear(&u.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>())).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let dz = part(0, 0, d1);
    let (des, dper) = pt(&dz);
    let mut md = format!("# 스테이블코인 발행 → 다음 24h 결과 원표 (사전등록 docs/prereg/stablecoin_issuance_20261213.md)\n\n## 설계 (τ 2024-07-23 ~ 2026-08-22) · 편 IC(x, y | z) · 날 수 {}\n\n묶음 {des:+.4} · ETH·BTC·SOXL·QQQ·SPY {}\n\n", fm(&dz.iter().map(|u| u.len() as f64).collect::<Vec<_>>()), fm(&dper));
    if des <= 0.0 { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let (e, p, se, per, h1, h2, nd) = day_pool(&part(0, d1, END), 0x5ab1_2026_1213);
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06) · 날 {nd}\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | ETH·BTC·SOXL·QQQ·SPY | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {h1:+.4} · {h2:+.4} |\n", phi(des / se - 1.2816) * 100.0, fm(&per)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 5종목 평균 편 IC)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    for (v, nm) in [(1, "추세 안 뺀 g"), (2, "USDT 만"), (3, "USDC 만")] { writeln!(md, "| {nm} | {:+.4} | {:+.4} |", pt(&part(v, 0, d1)).0, pt(&part(v, d1, END)).0).unwrap() }
    writeln!(md, "\n반대 방향(설계 · ETH): 날 D 직전 24h 수익 ↔ x Spearman {:+.4} (n {})", spear(&rev), rev.len()).unwrap();
    std::fs::write(format!("{}/stable.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 미국 장외 코인 수익 → 주식 선물 본장 (docs/prereg/crypto_overnight_to_stock_session_20261213.md)
///   rtresearch onxfer <m1t>
pub fn run_onxfer(a: &[String]) {
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let d1 = d(2026, 8, 23);
    let load = |s: &str| M::load(&format!("{}/m1t_{s}.txt", a[0]));
    let coins = [load("ETHUSDT"), load("BTCUSDT")];
    let lp = |m: &M, t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i].ln());
    let open_of = |day: i64| crate::optfree::et_ms(day, 9, 30); // 뉴욕 09:30 (서머타임 반영) · ponytail: 휴장일 무시
    let wk = |day: i64| (1..=5).contains(&(day + 4).rem_euclid(7)); // 0 = 일요일
    // 행 = (날, x, z, y, y1h, 월요일?)
    let mut rows: Vec<Vec<(i64, f64, f64, f64, f64, bool)>> = vec![];
    for s in ["SOXLUSDT", "QQQUSDT", "SPYUSDT"] {
        let m = load(s);
        let t0 = crate::zzentry::t0_of(s).div_euclid(86_400_000) + 1;
        let mut o = vec![];
        for day in t0..END.div_euclid(86_400_000) {
            if !wk(day) { continue }
            let mut pd = day - 1; while !wk(pd) { pd -= 1 }
            let (o0, c_prev) = (open_of(day), crate::optfree::et_ms(pd, 16, 0));
            let c0 = crate::optfree::et_ms(day, 16, 0);
            if c0 > END { continue }
            let x = coins.iter().map(|c| lp(c, o0) - lp(c, c_prev)).sum::<f64>() / 2.0;
            let (z, y, y1) = (lp(&m, o0) - lp(&m, c_prev), lp(&m, c0) - lp(&m, o0), lp(&m, o0 + HOUR) - lp(&m, o0));
            if [x, z, y].iter().all(|v| v.is_finite()) { o.push((day, x, z, y, y1, (day + 4).rem_euclid(7) == 1)) }
        }
        eprintln!("{s}: 날 {}", o.len());
        rows.push(o);
    }
    type R = (i64, f64, f64, f64, f64, bool);
    let part = |lo: i64, hi: i64, f: &dyn Fn(&R) -> bool, yf: &dyn Fn(&R) -> f64| -> Vec<Vec<(i64, f64, f64)>> { rows.iter().map(|u| partial_ser(&u.iter().filter(|r| r.0 * 86_400_000 >= lo && r.0 * 86_400_000 < hi && f(r) && yf(r).is_finite()).map(|r| (r.0, r.1, r.2, yf(r))).collect::<Vec<_>>())).collect() };
    let ic = |v: &[(i64, f64, f64)]| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let pt = |v: &[Vec<(i64, f64, f64)>]| -> (f64, Vec<f64>) { let per: Vec<f64> = v.iter().map(|u| ic(u)).collect(); (per.iter().sum::<f64>() / per.len() as f64, per) };
    let all = |_: &R| true; let nomon = |r: &R| !r.5;
    let y = |r: &R| r.3; let y1 = |r: &R| r.4;
    let fm = |v: &[f64]| v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" · ");
    let (des, dper) = pt(&part(0, d1, &all, &y));
    let mut md = format!("# 장외 코인 → 주식 선물 본장 결과 원표 (사전등록 docs/prereg/crypto_overnight_to_stock_session_20261213.md)\n\n## 설계 (상장 ~ 2026-08-22) · 편 IC(x, y | z)\n\n묶음 {des:+.4} · SOXL·QQQ·SPY {}\n\n", fm(&dper));
    if des <= 0.0 { md += "설계 ≤ 0 → 사전등록대로 확인 생략 · 불통과\n" } else {
        let cf = part(d1, END, &all, &y);
        let (e, per) = pt(&cf);
        let days: Vec<i64> = { let mut v: Vec<i64> = cf.iter().flatten().map(|r| r.0).collect(); v.sort(); v.dedup(); v };
        let byd: Vec<BTreeMap<i64, (f64, f64)>> = cf.iter().map(|u| u.iter().map(|r| (r.0, (r.1, r.2))).collect()).collect();
        let mut rng = Rng(0x0f_2026_1213);
        let mut bs: Vec<f64> = (0..2000).map(|_| { let pick: Vec<i64> = (0..days.len()).map(|_| days[rng.next(days.len())]).collect(); byd.iter().map(|m| spear(&pick.iter().filter_map(|dd| m.get(dd).copied()).collect::<Vec<_>>())).sum::<f64>() / byd.len() as f64 }).collect();
        bs.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let mu = bs.iter().sum::<f64>() / 2000.0; let se = (bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / 1999.0).sqrt();
        let p = bs.iter().filter(|&&x| x <= 0.0).count() as f64 / 2000.0;
        let half = days[days.len() / 2];
        let h = |lo: i64, hi: i64| cf.iter().map(|u| ic(&u.iter().filter(|r| r.0 >= lo && r.0 < hi).copied().collect::<Vec<_>>())).sum::<f64>() / 3.0;
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        writeln!(md, "## 주 판정 — 확인 (2026-08-23 ~ 12-06) · 날 {}\n\n| 묶음 편 IC | 단측 p | se | 검정력 설계 | SOXL·QQQ·SPY | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|\n| {e:+.4} | {p:.4} | {se:.4} | {:.0}% | {} | {:+.4} · {:+.4} |\n", days.len(), phi(des / se - 1.2816) * 100.0, fm(&per), h(i64::MIN, half), h(half, i64::MAX)).unwrap();
    }
    md += "\n## 보조 (판정에 안 씀 · 세 종목 평균)\n\n| 판 | 설계 | 확인 |\n|---|---|---|\n";
    writeln!(md, "| 개장 첫 1h 편 IC | {:+.4} | {:+.4} |", pt(&part(0, d1, &all, &y1)).0, pt(&part(d1, END, &all, &y1)).0).unwrap();
    writeln!(md, "| 월요일 제외 편 IC | {:+.4} | {:+.4} |", pt(&part(0, d1, &nomon, &y)).0, pt(&part(d1, END, &nomon, &y)).0).unwrap();
    let raw = |lo: i64, hi: i64| rows.iter().map(|u| spear(&u.iter().filter(|r| r.0 * 86_400_000 >= lo && r.0 * 86_400_000 < hi).map(|r| (r.1, r.3)).collect::<Vec<_>>())).sum::<f64>() / 3.0;
    writeln!(md, "| x 단독 IC | {:+.4} | {:+.4} |", raw(0, d1), raw(d1, END)).unwrap();
    std::fs::write(format!("{}/onxfer.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 호가 ±5% 다른 코인 몫 (docs/prereg/bookdepth_cross_asset_20261213.md)
///   rtresearch bdcross <m1t> <옛 parquet> <새 zip>
pub fn run_bdcross(a: &[String]) {
    const MINUTE: i64 = 60_000;
    let d = |y, m, dd| rtbase::days_from_civil(y, m, dd) * 86_400_000;
    let (d0, d1) = (d(2024, 7, 23), d(2026, 8, 23));
    let syms = ["ETHUSDT", "BTCUSDT"];
    let ms: Vec<M> = syms.iter().map(|s| M::load(&format!("{}/m1t_{s}.txt", a[0]))).collect();
    let ts: Vec<Vec<(i64, f64)>> = syms.iter().map(|s| bd_snaps(&a[1], &a[2], s).0).collect();
    let at = |k: usize, tau: i64| { let v = &ts[k]; let j = v.partition_point(|x| x.0 <= tau - MINUTE); (j > 0 && v[j - 1].0 >= tau - 10 * MINUTE).then(|| v[j - 1].1) };
    // 행 = (τ, 날, imbE, imbB, [yE60, yB60, yE240, yB240])
    let mut rows = vec![];
    let mut tau = d0;
    while tau + 240 * MINUTE <= END {
        if let (Some(e), Some(b)) = (at(0, tau), at(1, tau)) {
            let y = |k: usize, h: i64| { let px = |t: i64| ms[k].at(t).map_or(f64::NAN, |i| ms[k].c[i]); px(tau + h * MINUTE) / px(tau) - 1.0 };
            rows.push((tau, tau.div_euclid(86_400_000), e, b, [y(0, 60), y(1, 60), y(0, 240), y(1, 240)]));
        }
        tau += 15 * MINUTE;
    }
    eprintln!("행 {}", rows.len());
    let rkv = |v: &[f64]| -> Vec<f64> { rk(v) };
    let resid = |y: &[f64], x: &[f64]| -> Vec<f64> { // y 를 x 에 선형 회귀한 잔차
        let n = y.len() as f64; let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
        let (mut sxy, mut sxx) = (0.0, 0.0); for i in 0..y.len() { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx).powi(2) }
        let b = sxy / sxx; (0..y.len()).map(|i| y[i] - my - b * (x[i] - mx)).collect()
    };
    // 대상 k(0=ETH,1=BTC) · 지평 q(0=60,1=240) · 구간 → 편 계열 / 자기 / 다른 / 합친 계열
    type Ser = Vec<(i64, f64, f64)>;
    let series = |k: usize, q: usize, lo: i64, hi: i64| -> (Ser, Ser, Ser, Ser) {
        let r: Vec<_> = rows.iter().filter(|r| r.0 >= lo && r.0 < hi && r.4[k + 2 * q].is_finite()).collect();
        let own: Vec<f64> = r.iter().map(|r| if k == 0 { r.2 } else { r.3 }).collect();
        let oth: Vec<f64> = r.iter().map(|r| if k == 0 { r.3 } else { r.2 }).collect();
        let y: Vec<f64> = r.iter().map(|r| r.4[k + 2 * q]).collect();
        let (ro, rt, ry) = (rkv(&own), rkv(&oth), rkv(&y));
        let (xo, yo) = (resid(&rt, &ro), resid(&ry, &ro));
        let mk = |x: &dyn Fn(usize) -> f64, yy: &dyn Fn(usize) -> f64| -> Ser { (0..r.len()).map(|i| (r[i].1, x(i), yy(i))).collect() };
        (mk(&|i| xo[i], &|i| yo[i]), mk(&|i| own[i], &|i| y[i]), mk(&|i| oth[i], &|i| y[i]), mk(&|i| (own[i] + oth[i]) / 2.0, &|i| y[i]))
    };
    let ic1 = |v: &Ser| spear(&v.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    let mut md = String::from("# 호가 ±5% 다른 코인 몫 결과 원표 (사전등록 docs/prereg/bookdepth_cross_asset_20261213.md)\n\n");
    let cr = spear(&rows.iter().filter(|r| r.0 < d1).map(|r| (r.2, r.3)).collect::<Vec<_>>());
    writeln!(md, "두 코인 호가 불균형 순위 상관(설계): {cr:+.3}\n\n## 설계 (2024-07-23 ~ 2026-08-22) · 60분 점 IC\n\n| 구간 | 묶음 편 | BTC호가→ETH 편 | ETH호가→BTC 편 | ETH 자기 · 합친 | BTC 자기 · 합친 |\n|---|---|---|---|---|---|").unwrap();
    let mut design = 0.0;
    for (nm, lo, hi) in [("전체", d0, d1), ("2024H2", d0, d(2025, 1, 1)), ("2025", d(2025, 1, 1), d(2026, 1, 1)), ("2026~08", d(2026, 1, 1), d1)] {
        let (e, b) = (series(0, 0, lo, hi), series(1, 0, lo, hi));
        let (pe, pb) = (ic1(&e.0), ic1(&b.0));
        if nm == "전체" { design = (pe + pb) / 2.0 }
        writeln!(md, "| {nm} | {:+.4} | {pe:+.4} | {pb:+.4} | {:+.4} · {:+.4} | {:+.4} · {:+.4} |", (pe + pb) / 2.0, ic1(&e.1), ic1(&e.3), ic1(&b.1), ic1(&b.3)).unwrap();
    }
    if design <= 0.0 {
        md += "\n설계 묶음 편 IC ≤ 0 → 사전등록대로 확인 생략 · 불통과\n";
    } else {
        let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
        let mut rng = Rng(0xbdc_2055_2026_1213);
        let (e, b) = (series(0, 0, d1, END), series(1, 0, d1, END));
        let (pe, pb) = (ic1(&e.0), ic1(&b.0));
        let (est, p, se, _, _, h1, h2) = pool_ic(&[e.0.clone(), b.0.clone()], &[0, 1], 1.0, &mut rng);
        writeln!(md, "\n## 주 판정 — 확인 (2026-08-23 ~ 12-06) · 60분 묶음 편 IC\n\n| 묶음 편 | 단측 p | se | 검정력 설계 · 절반 | BTC호가→ETH · ETH호가→BTC | 앞 반 · 뒤 반 | 행 |\n|---|---|---|---|---|---|---|\n| {est:+.4} | {p:.4} | {se:.4} | {:.0}% · {:.0}% | {pe:+.4} · {pb:+.4} | {h1:+.4} · {h2:+.4} | {} |", phi(design / se - 1.2816) * 100.0, phi(design / 2.0 / se - 1.2816) * 100.0, e.0.len()).unwrap();
        md += "\n## 보조 — 확인 구간 (판정에 안 씀)\n\n| 지평 | 대상 | 자기 IC | 다른 코인 IC | 합친 IC | 편 IC |\n|---|---|---|---|---|---|\n";
        for (q, hn) in [(0, "60분"), (1, "4h")] { for (k, kn) in [(0usize, "ETH"), (1, "BTC")] {
            let s4 = series(k, q, d1, END);
            writeln!(md, "| {hn} | {kn} | {:+.4} | {:+.4} | {:+.4} | {:+.4} |", ic1(&s4.1), ic1(&s4.2), ic1(&s4.3), ic1(&s4.0)).unwrap();
        } }
    }
    std::fs::write(format!("{}/bdcross.md", a[0]), &md).unwrap();
    println!("{md}");
}

/// 호가 ±5% 불균형 확인 검정 (docs/prereg/bookdepth_imbalance_confirm_20261213.md)
///   rtresearch bdconf <m1t 폴더> <bookDepth 폴더(심볼별 하위 · 일별 zip)>
pub fn run_bdconf(a: &[String]) { bdconf(a, rtbase::days_from_civil(2026, 8, 23) * 86_400_000, END, false) }

/// 전진 판정(docs/prereg/bookdepth_imbalance_fwd_20261213.md · 동결)
///   rtresearch bdconf-fwd <m1t 폴더> <bookDepth 폴더> <끝 YYYY-MM-DD(배타)> -- 결정 ≥ 2026-12-07 · 주 = P1(ETH·BTC) 줄만 본다
pub fn run_bdconf_fwd(a: &[String]) {
    let w: Vec<i64> = a[2].split('-').map(|x| x.parse().unwrap()).collect();
    bdconf(a, rtbase::days_from_civil(2026, 12, 7) * 86_400_000, rtbase::days_from_civil(w[0], w[1], w[2]) * 86_400_000, true)
}

fn bdconf(a: &[String], p1_from: i64, end: i64, fwd: bool) {
    const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
    // obs[k] = (날, [imb5, imb1], [y1, y4, y12])
    let mut obs: Vec<Vec<(i64, [f64; 2], [f64; 3])>> = vec![];
    let mut obs_t: Vec<Vec<(i64, f64, f64)>> = vec![];
    for (k, s) in SYMS.iter().enumerate() {
        let m = M::load(&format!("{}/m1t_{s}.txt", a[0]));
        let mut hb: BTreeMap<i64, [f64; 4]> = BTreeMap::new(); // 시 버킷 → 마지막 스냅숏 [n-5, n5, n-1, n1]
        for f in crate::mfex::files(&format!("{}/{s}", a[1]), ".zip") {
            crate::mfex::zip_lines(&f, |l| {
                let v: Vec<&str> = l.split(',').collect();
                if v.len() < 4 { return }
                let (Some(t), Ok(pc), Ok(no)) = (crate::mfex::ts_of(v[0]), v[1].parse::<f64>(), v[3].parse::<f64>()) else { return };
                let j = match pc.round() as i64 { -5 => 0, 5 => 1, -1 => 2, 1 => 3, _ => return };
                hb.entry(t.div_euclid(HOUR)).or_insert([f64::NAN; 4])[j] = no;
            });
        }
        let t_from = if k < 2 || fwd { p1_from } else { crate::zzentry::t0_of(s) };
        let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
        let imb = |b: f64, x: f64| (b - x) / (b + x);
        let (mut o, mut ot) = (vec![], vec![]);
        let mut tau = t_from - t_from.rem_euclid(HOUR);
        while tau + 12 * HOUR <= end {
            if let Some(q) = hb.get(&(tau / HOUR - 1)) {
                let p0 = px(tau);
                let y = [1i64, 4, 12].map(|h| px(tau + h * HOUR) / p0 - 1.0);
                let x = [imb(q[0], q[1]), imb(q[2], q[3])];
                if p0.is_finite() && x[0].is_finite() { o.push((tau.div_euclid(86_400_000), x, y)); ot.push((tau, x[0], y[1])); }
            }
            tau += HOUR;
        }
        eprintln!("{s}: 호가 시 {} · 유효 정시 {} · 첫 날 {:?}", hb.len(), o.len(), o.first().map(|r| r.0));
        obs_t.push(ot);
        obs.push(o);
    }
    // 묶음 IC: units 의 종목별 Spearman 평균 · 날 블록 재표집(모든 종목 같은 날)
    let pooled = |units: &[usize], xi: usize, q: usize, rng: &mut Rng| -> (f64, f64, f64, Vec<f64>, Vec<usize>, f64, f64) {
        let el: Vec<usize> = units.iter().copied().filter(|&k| obs[k].iter().filter(|r| r.2[q].is_finite()).count() >= 500).collect();
        let byday = |k: usize| { let mut d: BTreeMap<i64, Vec<(f64, f64)>> = BTreeMap::new(); for r in &obs[k] { if r.2[q].is_finite() && r.1[xi].is_finite() { d.entry(r.0).or_default().push((r.1[xi], r.2[q])) } } d };
        let bd: Vec<BTreeMap<i64, Vec<(f64, f64)>>> = el.iter().map(|&k| byday(k)).collect();
        let days: Vec<i64> = { let mut v: Vec<i64> = bd.iter().flat_map(|m| m.keys().copied()).collect(); v.sort(); v.dedup(); v };
        let ic_of = |pick: &[i64]| -> Vec<f64> { bd.iter().map(|m| { let p: Vec<(f64, f64)> = pick.iter().filter_map(|d| m.get(d)).flatten().copied().collect(); spear(&p) }).collect() };
        let per = ic_of(&days);
        let e = per.iter().sum::<f64>() / per.len().max(1) as f64;
        let mut bs = vec![];
        for _ in 0..2000 { let pick: Vec<i64> = (0..days.len()).map(|_| days[rng.next(days.len())]).collect(); let v = ic_of(&pick); bs.push(v.iter().sum::<f64>() / v.len().max(1) as f64) }
        let p = bs.iter().filter(|x| !(**x > 0.0)).count() as f64 / bs.len() as f64;
        let mu = bs.iter().sum::<f64>() / bs.len() as f64;
        let se = (bs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (bs.len() - 1) as f64).sqrt();
        // 앞뒤 반(날 중앙값)
        let mid = days.get(days.len() / 2).copied().unwrap_or(0);
        let half = |f: &dyn Fn(i64) -> bool| { let pk: Vec<i64> = days.iter().copied().filter(|d| f(*d)).collect(); let v = ic_of(&pk); v.iter().sum::<f64>() / v.len().max(1) as f64 };
        (e, p, se, per, el, half(&|d| d < mid), half(&|d| d >= mid))
    };
    let phi = |x: f64| 0.5 * (1.0 + erf(x / 2f64.sqrt()));
    let mut rng = Rng(0xbdc0_f1e5_2026_1213);
    let mut md = String::from("# 호가 ±5% 불균형 확인 검정 결과 원표 (사전등록 docs/prereg/bookdepth_imbalance_confirm_20261213.md)\n\n## 주 판정 (4h · ±5%)\n\n| 판정 | 묶음 IC | 단측 p | se | 검정력 IC.037 · .019 | 종목 IC | 앞 반 · 뒤 반 |\n|---|---|---|---|---|---|---|\n");
    let mut ps = vec![];
    for (nm, u) in [("P1 ETH·BTC(복제 · 08-23~)", vec![0usize, 1]), ("P2 SOXL·QQQ·SPY(확장)", vec![2, 3, 4])] {
        let (e, p, se, per, el, h1, h2) = pooled(&u, 0, 1, &mut rng);
        ps.push(p);
        writeln!(md, "| {nm} | {e:+.4} | {p:.4} | {se:.4} | {:.0}% · {:.0}% | {} | {h1:+.4} · {h2:+.4} |", phi(0.037 / se - 1.2816) * 100.0, phi(0.019 / se - 1.2816) * 100.0, el.iter().zip(&per).map(|(k, v)| format!("{} {v:+.4}", &SYMS[*k][..3])).collect::<Vec<_>>().join(" · ")).unwrap();
    }
    let (lo, hi) = if ps[0] <= ps[1] { (0, 1) } else { (1, 0) };
    let surv = [ps[lo] < 0.05, ps[lo] < 0.05 && ps[hi] < 0.10];
    let mut sv = [false; 2]; sv[lo] = surv[0]; sv[hi] = surv[1];
    writeln!(md, "\nHolm 2(α .10): P1 {} · P2 {}\n\n## 보조 (판정에 안 씀)\n\n| 판 | 묶음 IC (p) · 종목 |\n|---|---|", if sv[0] { "생존" } else { "—" }, if sv[1] { "생존" } else { "—" }).unwrap();
    for (nm, u) in [("ETH·BTC", vec![0usize, 1]), ("주식 3", vec![2, 3, 4])] {
        for (xn, xi, qn, q) in [("±5%", 0, "1h", 0), ("±5%", 0, "12h", 2), ("±1%", 1, "4h", 1), ("±1%", 1, "1h", 0)] {
            let (e, p, _, per, el, _, _) = pooled(&u, xi, q, &mut rng);
            writeln!(md, "| {nm} {xn} {qn} | {e:+.4} ({p:.3}) · {} |", el.iter().zip(&per).map(|(k, v)| format!("{} {v:+.4}", &SYMS[*k][..3])).collect::<Vec<_>>().join(" · ")).unwrap();
        }
    }
    // 사후 점검(판정 바꾸지 않음): 직전 4h 수익 z 통제 편상관 -- 되돌림의 다른 모양인지
    md += "\n## 사후 점검 — 직전 4h 수익 통제 (판정 바꾸지 않음)\n\n| 종목 | IC(imb, y4) | IC(imb, 직전 4h) | IC(직전 4h, y4) | 편 IC |\n|---|---|---|---|---|\n";
    for k in 0..5 {
        let m = M::load(&format!("{}/m1t_{}.txt", a[0], SYMS[k]));
        let px = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
        let trip: Vec<(f64, f64, f64)> = obs_t[k].iter().filter_map(|&(tau, x, y)| { let z = px(tau) / px(tau - 4 * HOUR) - 1.0; (y.is_finite() && z.is_finite()).then_some((x, z, y)) }).collect();
        let c = |f: &dyn Fn(&(f64, f64, f64)) -> (f64, f64)| spear(&trip.iter().map(f).collect::<Vec<_>>());
        let (xy, xz, zy) = (c(&|t| (t.0, t.2)), c(&|t| (t.0, t.1)), c(&|t| (t.1, t.2)));
        let pc = (xy - xz * zy) / ((1.0 - xz * xz) * (1.0 - zy * zy)).sqrt();
        writeln!(md, "| {} | {xy:+.4} | {xz:+.4} | {zy:+.4} | {pc:+.4} |", SYMS[k]).unwrap();
    }
    if !fwd { std::fs::write(format!("{}/bdconf.md", a[0]), &md).unwrap() }
    println!("{md}");
}

fn need(k: usize) -> usize { if k >= 4 { (3 * k).div_ceil(4) } else { k } }
/// 공용 채점 표: ① 영 중심 검정력 ② 주 판정(4h·24h · Holm 2 · 양수 단위 need · 앞뒤 반) ③ 보조(문턱·1h · extra = 같은 틀 비교 묶음)
pub(crate) fn report(ps: &[Pair], names: &[&str], title: &str, seed: u64, extra: &[(String, Vec<Pair>)]) -> String {
    let all = |_: usize, _: &Ev| true;
    let z0 = vec![0.0; ps.len()];
    let mut rng = Rng(seed);
    let main = [stat(ps, 0, 1.5, &all, &z0, 2000, &mut rng), stat(ps, 1, 1.5, &all, &z0, 2000, &mut rng)];
    let mut md = format!("{title}\n\n## 1. 검정력 대조 (영 중심 · 판정 1·2 · 씨앗 20)\n\n| δ (sd) | 4시간 | 24시간 |\n|---|---|---|\n");
    let mut pw10 = [0.0; 2];
    for d in [0.05, 0.10, 0.20] {
        let mut pass = [0usize; 2];
        for seed in 0..20u64 {
            let mut r = Rng(0x2545f4914f6cdd1d ^ (seed + 1) * 0x100000001b3);
            let pl = |k: usize| main[k].per.iter().map(|x| d - x.unwrap_or(0.0)).collect::<Vec<_>>();
            let (x, y) = (stat(ps, 0, 1.5, &all, &pl(0), 500, &mut r), stat(ps, 1, 1.5, &all, &pl(1), 500, &mut r));
            let h = holm2(x.p, y.p);
            for (k, s) in [x, y].iter().enumerate() { let (pp, nn) = npos(s); if h[k] && s.e > 0.0 && pp >= need(nn) { pass[k] += 1 } }
        }
        if d == 0.10 { pw10 = [pass[0] as f64 / 20.0, pass[1] as f64 / 20.0] }
        writeln!(md, "| {d} | {}% | {}% |", pass[0] * 5, pass[1] * 5).unwrap();
    }
    let med: Vec<i64> = ps.iter().map(|p| { let v: Vec<i64> = p.ev.iter().filter(|e| e.z.abs() >= 1.5).map(|e| e.day).collect(); v.get(v.len() / 2).copied().unwrap_or(0) }).collect();
    md += "\n## 2. 주 판정 (E = sd 단위 · + = 가설 방향 · 단측 p)\n\n| 지평 | 묶음 E | 단측 p | Holm | 양수 단위 | 앞 반 · 뒤 반 | 검정력 δ.10 | 판정 | 후보 |\n|---|---|---|---|---|---|---|---|---|\n";
    let h = holm2(main[0].p, main[1].p);
    for k in 0..2 {
        let s = &main[k];
        let h1 = |i: usize, e: &Ev| e.day < med[i];
        let h2 = |i: usize, e: &Ev| e.day >= med[i];
        let (a1, a2) = (stat(ps, k, 1.5, &h1, &z0, 1, &mut rng).e, stat(ps, k, 1.5, &h2, &z0, 1, &mut rng).e);
        let (pp, nn) = npos(s);
        let strict = h[k] && s.e > 0.0 && pp >= need(nn) && a1 > 0.0 && a2 > 0.0;
        let cand = s.p < 0.10 && s.e > 0.0 && pp * 2 > nn;
        let v = if strict { "**통과**" } else if pw10[k] < 0.8 { "불통과(판정 불가 · 검정력 부족)" } else { "불통과" };
        writeln!(md, "| {} | {:+.3} | {:.4} | {} | {pp}/{nn} | {a1:+.3} · {a2:+.3} | {:.0}% | {v} | {} |", ["4시간", "24시간"][k], s.e, s.p, if h[k] { "생존" } else { "—" }, pw10[k] * 100.0, if cand { "○" } else { "✗" }).unwrap();
    }
    writeln!(md, "\n단위별 E (sd) · bp · 사건\n\n| 지평 | {} |\n|---|{}", names.join(" | "), "---|".repeat(names.len())).unwrap();
    for (k, s) in main.iter().enumerate() {
        writeln!(md, "| {} | {} |", ["4시간", "24시간"][k], (0..ps.len()).map(|i| format!("{} · {} · {}", s.per[i].map_or("—".into(), |v| format!("{v:+.3}")), s.bp[i].map_or("—".into(), |v| format!("{v:+.1}")), s.n[i])).collect::<Vec<_>>().join(" | ")).unwrap();
    }
    md += "\n## 3. 보조 (판정에 안 씀 · 묶음 E (p) · 단위 E · 단위 bp)\n\n| 판 | 값 |\n|---|---|\n";
    let mut row = |nm: String, s: St| { writeln!(md, "| {nm} | {:+.3} ({:.3}) · 단위 {} · bp {} |", s.e, s.p, s.per.iter().map(|x| x.map_or("—".into(), |v| format!("{v:+.3}"))).collect::<Vec<_>>().join("/"), s.bp.iter().map(|x| x.map_or("—".into(), |v| format!("{v:+.1}"))).collect::<Vec<_>>().join("/")).unwrap() };
    for (q, hn) in [(0, "4h"), (1, "24h"), (2, "1h")] { for thr in [1.0, 1.5, 2.0] { row(format!("{hn} |z|≥{thr}"), stat(ps, q, thr, &all, &z0, 2000, &mut rng)) } }
    for (nm, xs) in extra { for (q, hn) in [(0, "4h"), (1, "24h")] { row(format!("{nm} {hn} |z|≥1.5"), stat(xs, q, 1.5, &all, &z0, 2000, &mut rng)) } }
    md
}

pub fn selftest() {
    // A = B + 되돌는 잡음(AR 음수 상관) → 벌어짐 뒤 좁혀짐 → E > 0
    let mut rng = Rng(11);
    let n = 2000;
    let (mut pa, mut pb) = (vec![100.0f64; n], vec![100.0f64; n]);
    let mut gap = 0.0f64;
    for i in 1..n {
        let m = (rng.next(1000) as f64 / 1000.0 - 0.5) * 0.02;
        let eps = (rng.next(1000) as f64 / 1000.0 - 0.5) * 0.004;
        gap = 0.8 * gap + eps; // 되돌는 잔차 수준
        pb[i] = pb[i - 1] * m.exp();
        pa[i] = pb[i] * (pa[0] / pb[0]) * gap.exp();
    }
    let p = build(&pa, &pb, 0);
    assert!(p.ev.len() > 1500);
    let s = stat(&[p], 1, 0.5, &|_, _| true, &[0.0], 200, &mut Rng(3));
    assert!(s.e > 0.3 && s.p < 0.01, "E {} p {}", s.e, s.p);
    // 단일 신호: y 가 sign(sig) 방향이면 flip=true 로 E > 0
    let mut r2 = Rng(17);
    let mut px = vec![100.0f64; 3000];
    let sig: Vec<f64> = (0..3000).map(|_| r2.next(1000) as f64 / 500.0 - 1.0).collect();
    for i in 1..3000 { px[i] = px[i - 1] * (0.002 * sig[i - 1] + (r2.next(1000) as f64 / 1000.0 - 0.5) * 0.002).exp() }
    let q = from_signal(&px, &sig, 0, true, 0);
    let s3 = stat(&[q], 2, 1.0, &|_, _| true, &[0.0], 100, &mut Rng(3));
    assert!(s3.e > 0.3, "신호 방향 E {}", s3.e);
    eprintln!("pairrev selftest OK");
}
