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

struct Ev { day: i64, z: f64, y: [f64; 3] }
struct Pair { ev: Vec<Ev>, sd: [f64; 3] }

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
        ev.push(Ev { day: (h0 + t as i64 * HOUR) / 86_400_000, z, y });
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
    let all = |_: usize, _: &Ev| true;
    let z0 = vec![0.0; 3];
    let mut rng = Rng(0x9a12_0e5e_2026_1213);
    let main = [stat(&ps, 0, 1.5, &all, &z0, 2000, &mut rng), stat(&ps, 1, 1.5, &all, &z0, 2000, &mut rng)];
    let mut md = String::from("# 짝 잔차 되돌림 결과 원표 (사전등록 docs/prereg/pair_residual_reversion_20261213.md)\n\n## 1. 검정력 대조 (영 중심 · 판정 1·2 · 씨앗 20)\n\n| δ (sd) | 4시간 | 24시간 |\n|---|---|---|\n");
    let mut pw10 = [0.0; 2];
    for d in [0.05, 0.10, 0.20] {
        let mut pass = [0usize; 2];
        for seed in 0..20u64 {
            let mut r = Rng(0x2545f4914f6cdd1d ^ (seed + 1) * 0x100000001b3);
            let pl = |k: usize| main[k].per.iter().map(|x| d - x.unwrap_or(0.0)).collect::<Vec<_>>();
            let (x, y) = (stat(&ps, 0, 1.5, &all, &pl(0), 500, &mut r), stat(&ps, 1, 1.5, &all, &pl(1), 500, &mut r));
            let h = holm2(x.p, y.p);
            for (k, s) in [x, y].iter().enumerate() { let (pp, nn) = npos(s); if h[k] && s.e > 0.0 && pp == nn { pass[k] += 1 } }
        }
        if d == 0.10 { pw10 = [pass[0] as f64 / 20.0, pass[1] as f64 / 20.0] }
        writeln!(md, "| {d} | {}% | {}% |", pass[0] * 5, pass[1] * 5).unwrap();
    }
    let med: Vec<i64> = ps.iter().map(|p| { let v: Vec<i64> = p.ev.iter().filter(|e| e.z.abs() >= 1.5).map(|e| e.day).collect(); v.get(v.len() / 2).copied().unwrap_or(0) }).collect();
    md += "\n## 2. 주 판정 (E = sd 단위 · + 되돌림 · 단측 p)\n\n| 지평 | 묶음 E | 단측 p | Holm | 양수 짝 | 앞 반 · 뒤 반 | 검정력 δ.10 | 판정 | 후보 |\n|---|---|---|---|---|---|---|---|---|\n";
    let h = holm2(main[0].p, main[1].p);
    for k in 0..2 {
        let s = &main[k];
        let h1 = |i: usize, e: &Ev| e.day < med[i];
        let h2 = |i: usize, e: &Ev| e.day >= med[i];
        let (a1, a2) = (stat(&ps, k, 1.5, &h1, &z0, 1, &mut rng).e, stat(&ps, k, 1.5, &h2, &z0, 1, &mut rng).e);
        let (pp, nn) = npos(s);
        let strict = h[k] && s.e > 0.0 && pp == nn && a1 > 0.0 && a2 > 0.0;
        let cand = s.p < 0.10 && s.e > 0.0 && pp * 2 > nn;
        let v = if strict { "**통과**" } else if pw10[k] < 0.8 { "불통과(판정 불가 · 검정력 부족)" } else { "불통과" };
        writeln!(md, "| {} | {:+.3} | {:.4} | {} | {pp}/{nn} | {a1:+.3} · {a2:+.3} | {:.0}% | {v} | {} |", ["4시간", "24시간"][k], s.e, s.p, if h[k] { "생존" } else { "—" }, pw10[k] * 100.0, if cand { "○" } else { "✗" }).unwrap();
    }
    md += "\n짝별 E (sd) · bp · 사건\n\n| 지평 | ETH–BTC | SOXL–QQQ | QQQ–SPY |\n|---|---|---|---|\n";
    for (k, s) in main.iter().enumerate() {
        writeln!(md, "| {} | {} |", ["4시간", "24시간"][k], (0..3).map(|i| format!("{} · {} · {}", s.per[i].map_or("—".into(), |v| format!("{v:+.3}")), s.bp[i].map_or("—".into(), |v| format!("{v:+.1}")), s.n[i])).collect::<Vec<_>>().join(" | ")).unwrap();
    }
    md += "\n## 3. 보조 (판정에 안 씀 · 묶음 E (p) · 짝 E · 짝 bp)\n\n| 판 | 값 |\n|---|---|\n";
    let mut row = |nm: String, s: St| { writeln!(md, "| {nm} | {:+.3} ({:.3}) · 짝 {} · bp {} |", s.e, s.p, s.per.iter().map(|x| x.map_or("—".into(), |v| format!("{v:+.3}"))).collect::<Vec<_>>().join("/"), s.bp.iter().map(|x| x.map_or("—".into(), |v| format!("{v:+.1}"))).collect::<Vec<_>>().join("/")).unwrap() };
    for (q, hn) in [(0, "4h"), (1, "24h"), (2, "1h")] { for thr in [1.0, 1.5, 2.0] { row(format!("{hn} |z|≥{thr}"), stat(&ps, q, thr, &all, &z0, 2000, &mut rng)) } }
    std::fs::write(format!("{}/pairrev.md", a[0]), &md).unwrap();
    println!("{md}");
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
    eprintln!("pairrev selftest OK");
}
