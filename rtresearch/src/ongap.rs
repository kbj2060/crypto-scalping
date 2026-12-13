//! 미국 장외 수익 → 본장 되돌림/이어짐 (docs/prereg/overnight_intraday_20261213.md)
//!   rtresearch ongap <m1t 폴더> <VIX.csv>   → 표 출력 · <m1t 폴더>/ongap.md
//! E_s = mean[−sign(O)·r] / sd(r) · 양수 = 되돌림 · O = 전 거래일 16:00 → 09:30 ET · 결정 09:30
use crate::mfex::M;
use crate::optfree::{et_ms, ymd};
use crate::Rng;
use std::collections::BTreeMap;
use std::fmt::Write as _;

const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
const END: i64 = 20_791; // 2026-12-04 (days_from_civil) -- run 에서 확인
/// 본장 창 (시작 시·분, 끝 시·분) -- 0 = W1 · 1 = W2 · 나머지 보조
const WIN: [(i64, i64, i64, i64); 4] = [(9, 30, 10, 30), (9, 30, 16, 0), (9, 30, 10, 0), (10, 30, 16, 0)];

#[derive(Clone)]
struct Day { d: i64, o: f64, r: [f64; 4], big: bool }

fn build(m: &M, cal: &[i64], t0: i64) -> Vec<Day> {
    let p = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
    let mut out: Vec<Day> = vec![];
    for w in cal.windows(2) {
        let (pd, d) = (w[0], w[1]);
        if d * 86_400_000 < t0 || d > END { continue }
        let o = (p(et_ms(d, 9, 30)) / p(et_ms(pd, 16, 0))).ln();
        if !o.is_finite() || o == 0.0 { continue }
        let r = WIN.map(|(a, b, c, e)| (p(et_ms(d, c, e)) / p(et_ms(d, a, b))).ln());
        // 큰 장외: 직전 60거래일 |O| 상위 1/3 (그날 제외)
        let prior: Vec<f64> = out.iter().rev().take(60).map(|x| x.o.abs()).collect();
        let big = prior.len() >= 60 && { let mut s = prior.clone(); s.sort_by(f64::total_cmp); o.abs() >= s[39] };
        out.push(Day { d, o, r, big });
    }
    out
}

struct St { e: f64, p: f64, per: Vec<Option<f64>>, bp: Vec<Option<f64>>, n: Vec<usize> }
/// 창 w · 거르개 keep · 종목별 심은 효과 plant(sd 단위, 되돌림 방향)
fn stat(ss: &[Vec<Day>], w: usize, keep: &dyn Fn(usize, &Day) -> bool, plant: &[f64], nb: usize, rng: &mut Rng) -> St {
    let sd: Vec<f64> = ss.iter().map(|ds| {
        let v: Vec<f64> = ds.iter().map(|x| x.r[w]).filter(|x| x.is_finite()).collect();
        let mu = v.iter().sum::<f64>() / v.len().max(1) as f64;
        (v.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / (v.len().max(2) - 1) as f64).sqrt()
    }).collect();
    // 날 → 종목별 [합 z, 수, 합 bp]
    let mut by: BTreeMap<i64, Vec<[f64; 3]>> = BTreeMap::new();
    for (s, ds) in ss.iter().enumerate() {
        for x in ds.iter().filter(|x| keep(s, x) && x.r[w].is_finite()) {
            let z = -x.o.signum() * x.r[w] / sd[s] + plant[s];
            let a = &mut by.entry(x.d).or_insert_with(|| vec![[0.0; 3]; ss.len()])[s];
            a[0] += z; a[1] += 1.0; a[2] += z * sd[s] * 1e4;
        }
    }
    let days: Vec<Vec<[f64; 3]>> = by.into_values().collect();
    let sum = |pick: &mut dyn FnMut() -> usize| { let mut acc = vec![[0.0; 3]; ss.len()]; for _ in 0..days.len() { let d = &days[pick()]; for s in 0..ss.len() { for j in 0..3 { acc[s][j] += d[s][j] } } } acc };
    let mut ix = 0usize;
    let all = sum(&mut || { ix += 1; ix - 1 });
    let elig: Vec<bool> = all.iter().map(|a| a[1] >= 60.0).collect();
    let est = |a: &[[f64; 3]]| -> (Vec<Option<f64>>, f64) {
        let per: Vec<Option<f64>> = a.iter().zip(&elig).map(|(x, &ok)| (ok && x[1] > 0.0).then(|| x[0] / x[1])).collect();
        let v: Vec<f64> = per.iter().flatten().copied().collect();
        (per, if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 })
    };
    let (per, e) = est(&all);
    let (mut le, mut ge) = (0usize, 0usize);
    if !days.is_empty() { for _ in 0..nb { let b = est(&sum(&mut || rng.next(days.len()))).1; if b <= 0.0 { le += 1 } if b >= 0.0 { ge += 1 } } }
    let p = (2.0 * le.min(ge) as f64 / nb as f64).min(1.0);
    St { e, p, bp: all.iter().zip(&elig).map(|(a, &ok)| (ok && a[1] > 0.0).then(|| a[2] / a[1])).collect(), per, n: all.iter().map(|a| a[1] as usize).collect() }
}
fn holm2(a: f64, b: f64) -> [bool; 2] {
    let (lo, hi) = if a <= b { (0, 1) } else { (1, 0) };
    let p = [a, b];
    let mut ok = [false; 2];
    if p[lo] <= 0.05 { ok[lo] = true; if p[hi] <= 0.10 { ok[hi] = true } }
    ok
}
/// 묶음과 같은 부호 종목 수 · 자격 종목 수
fn same(s: &St) -> (usize, usize) { (s.per.iter().flatten().filter(|x| x.signum() == s.e.signum()).count(), s.per.iter().flatten().count()) }
fn need(k: usize) -> usize { if k >= 4 { (3 * k).div_ceil(4) } else { k } }

pub fn run(a: &[String]) {
    assert_eq!(ymd(END), "2026-12-04");
    let cal: Vec<i64> = std::fs::read_to_string(&a[1]).unwrap().lines().skip(1).filter_map(|l| {
        let s = l.split(',').next()?;
        let n = |x: usize, y: usize| s.get(x..y)?.parse::<i64>().ok();
        Some(rtbase::days_from_civil(n(6, 10)?, n(0, 2)?, n(3, 5)?))
    }).filter(|&d| d >= rtbase::days_from_civil(2023, 12, 1)).collect();
    let ss: Vec<Vec<Day>> = SYMS.iter().map(|&s| {
        let d = build(&M::load(&format!("{}/m1t_{s}.txt", a[0])), &cal, crate::zzentry::t0_of(s));
        eprintln!("{s}: 거래일 {} ({} ~ {})", d.len(), d.first().map_or("-".into(), |x| ymd(x.d)), d.last().map_or("-".into(), |x| ymd(x.d)));
        d
    }).collect();
    let all = |_: usize, _: &Day| true;
    let z0 = vec![0.0; 5];
    let mut rng = Rng(0x0a1e_0ff5_2026_1213);
    let main = [stat(&ss, 0, &all, &z0, 2000, &mut rng), stat(&ss, 1, &all, &z0, 2000, &mut rng)];
    let mut md = String::from("# 미국 장외 → 본장 결과 원표 (사전등록 docs/prereg/overnight_intraday_20261213.md)\n\n");
    md += "## 1. 검정력 대조 (영 중심 · 판정 1·2 · 씨앗 20)\n\n| δ (sd) | W1 09:30→10:30 | W2 09:30→16:00 |\n|---|---|---|\n";
    let mut pw10 = [0.0; 2];
    for d in [0.05, 0.10, 0.20] {
        let mut pass = [0usize; 2];
        for seed in 0..20u64 {
            let mut r = Rng(0x2545f4914f6cdd1d ^ (seed + 1) * 0x100000001b3);
            let pl = |k: usize| main[k].per.iter().map(|x| d - x.unwrap_or(0.0)).collect::<Vec<_>>();
            let (x, y) = (stat(&ss, 0, &all, &pl(0), 500, &mut r), stat(&ss, 1, &all, &pl(1), 500, &mut r));
            let h = holm2(x.p, y.p);
            for (k, s) in [x, y].iter().enumerate() { let (sm, nn) = same(s); if h[k] && s.e > 0.0 && sm >= need(nn) { pass[k] += 1 } }
        }
        if d == 0.10 { pw10 = [pass[0] as f64 / 20.0, pass[1] as f64 / 20.0] }
        writeln!(md, "| {d} | {}% | {}% |", pass[0] * 5, pass[1] * 5).unwrap();
    }
    let med: Vec<i64> = ss.iter().map(|ds| ds.get(ds.len() / 2).map_or(0, |x| x.d)).collect();
    md += "\n## 2. 주 판정 (E = sd 단위 · + 되돌림 / − 이어짐 · 양측 p)\n\n| 창 | 묶음 E | 양측 p | Holm | 같은 부호 종목 | 앞 반 · 뒤 반 | 검정력 δ.10 | 판정 | 후보 |\n|---|---|---|---|---|---|---|---|---|\n";
    let h = holm2(main[0].p, main[1].p);
    for k in 0..2 {
        let s = &main[k];
        let h1 = |i: usize, x: &Day| x.d < med[i];
        let h2 = |i: usize, x: &Day| x.d >= med[i];
        let (a1, a2) = (stat(&ss, k, &h1, &z0, 1, &mut rng).e, stat(&ss, k, &h2, &z0, 1, &mut rng).e);
        let (sm, nn) = same(s);
        let strict = h[k] && sm >= need(nn) && a1.signum() == s.e.signum() && a2.signum() == s.e.signum();
        let cand = s.p < 0.10 && sm * 2 > nn;
        let dir = if s.e > 0.0 { "되돌림" } else { "이어짐" };
        let v = if strict { format!("**통과({dir})**") } else if pw10[k] < 0.8 { "불통과(판정 불가 · 검정력 부족)".into() } else { "불통과".into() };
        writeln!(md, "| {} | {:+.3} | {:.4} | {} | {sm}/{nn} | {a1:+.3} · {a2:+.3} | {:.0}% | {v} | {} |", ["W1 09:30→10:30", "W2 09:30→16:00"][k], s.e, s.p, if h[k] { "생존" } else { "—" }, pw10[k] * 100.0, if cand { format!("○({dir})") } else { "✗".into() }).unwrap();
    }
    md += "\n종목별 E (sd) · bp · 거래일\n\n| 창 | ETH | BTC | SOXL | QQQ | SPY |\n|---|---|---|---|---|---|\n";
    for (k, s) in main.iter().enumerate() {
        writeln!(md, "| {} | {} |", ["W1", "W2"][k], (0..5).map(|i| format!("{} · {} · {}", s.per[i].map_or("—".into(), |v| format!("{v:+.3}")), s.bp[i].map_or("—".into(), |v| format!("{v:+.1}")), s.n[i])).collect::<Vec<_>>().join(" | ")).unwrap();
    }
    md += "\n## 3. 보조 (판정에 안 씀 · 묶음 E (양측 p) · 종목 E)\n\n| 판 | 값 |\n|---|---|\n";
    let mut row = |nm: &str, s: St| { writeln!(md, "| {nm} | {:+.3} ({:.3}) · 묶음 bp {:+.1} · 종목 {} |", s.e, s.p, s.bp.iter().flatten().sum::<f64>() / s.bp.iter().flatten().count().max(1) as f64, s.per.iter().map(|x| x.map_or("—".into(), |v| format!("{v:+.2}"))).collect::<Vec<_>>().join("/")).unwrap() };
    row("W1 09:30→10:30", stat(&ss, 0, &all, &z0, 2000, &mut rng));
    row("W2 09:30→16:00", stat(&ss, 1, &all, &z0, 2000, &mut rng));
    row("09:30→10:00", stat(&ss, 2, &all, &z0, 2000, &mut rng));
    row("10:30→16:00", stat(&ss, 3, &all, &z0, 2000, &mut rng));
    let big = |_: usize, x: &Day| x.big;
    row("큰 장외만 W1", stat(&ss, 0, &big, &z0, 2000, &mut rng));
    row("큰 장외만 W2", stat(&ss, 1, &big, &z0, 2000, &mut rng));
    let mon = |_: usize, x: &Day| (x.d + 4).rem_euclid(7) == 1;
    row("월요일만 W1", stat(&ss, 0, &mon, &z0, 2000, &mut rng));
    row("월요일만 W2", stat(&ss, 1, &mon, &z0, 2000, &mut rng));
    std::fs::write(format!("{}/ongap.md", a[0]), &md).unwrap();
    println!("{md}");
}

pub fn selftest() {
    assert_eq!(holm2(0.04, 0.09), [true, true]);
    assert_eq!(need(5), 4);
    // 되돌림 심기: O 부호 교대, r = −sign(O) → E = 1/sd > 0 · 모든 종목 같은 부호
    let mk = |d: i64| { let o = if d % 2 == 0 { 0.01 } else { -0.01 }; Day { d, o, r: [-o.signum() * 0.01 * (1.0 + (d % 3) as f64 * 0.1); 4], big: false } };
    let ds: Vec<Day> = (0..100).map(mk).collect();
    let all = |_: usize, _: &Day| true;
    let s = stat(&[ds.clone()], 0, &all, &[0.0], 200, &mut Rng(3));
    assert!(s.e > 5.0 && s.p == 0.0 && same(&s) == (1, 1), "E {} p {}", s.e, s.p);
    // 영 중심 심기 = δ 그대로
    let s2 = stat(&[ds], 0, &all, &[0.1 - s.per[0].unwrap()], 10, &mut Rng(3));
    assert!((s2.e - 0.1).abs() < 1e-9);
    // 거래일 달력 이웃 + 장외 부호 0 은 뺌은 build 에서 -- 시각: 09:30 ET 겨울 = 14:30 UTC
    assert_eq!(et_ms(rtbase::days_from_civil(2026, 12, 1), 9, 30), (rtbase::days_from_civil(2026, 12, 1) * 86_400 + 14 * 3600 + 1800) * 1000);
    eprintln!("ongap selftest OK");
}
