//! 펀딩 정산 전후 흐름 (docs/prereg/funding_settlement_drift_20261213.md)
//!   rtresearch fundset <m1t 폴더> <fundingRate 폴더(종목/*.zip)>   → 표 출력 · <m1t 폴더>/fundset.md
//! E_pre = −[(높음−낮음) 정산 전 30분 − (높음−낮음) 4시간 앞 30분] · E_post = [(높음−낮음) 정산 후 60분 − 4시간 뒤 60분] (bp)
use crate::mfex::{files, zip_lines, M};
use crate::Rng;
use std::collections::BTreeMap;
use std::fmt::Write as _;

const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
const MIN: i64 = 60_000;
const HOUR: i64 = 3_600_000;
const DAY: i64 = 86_400_000;
/// 창 (길이 분, 정산 전?) -- 0 = 주 정산 전 30분 · 3 = 주 정산 후 60분
const WIN: [(i64, bool); 6] = [(30, true), (15, true), (60, true), (60, false), (30, false), (120, false)];
const MINN: usize = 30;
fn day0(y: i64, m: i64, d: i64) -> i64 { rtbase::days_from_civil(y, m, d) * DAY }

#[derive(Clone)]
struct Ev { day: i64, hour: i64, r: [f64; 6], c: [f64; 6], g: [i8; 2], x: [i8; 2] }

/// 직전 90일 값으로 (33·67% 무리, 10·90% 극단) -- 높음 +1 · 낮음 −1 · 가운데·분위 같음 0
fn groups(prior: &[f64], v: f64) -> (i8, i8) {
    if prior.len() < 30 { return (0, 0) }
    let mut s = prior.to_vec();
    s.sort_by(f64::total_cmp);
    let q = |p: f64| s[((s.len() - 1) as f64 * p).round() as usize];
    let f = |lo: f64, hi: f64| if lo >= hi { 0 } else if v >= hi { 1 } else if v <= lo { -1 } else { 0 };
    (f(q(1.0 / 3.0), q(2.0 / 3.0)), f(q(0.1), q(0.9)))
}

fn build(m: &M, fund: &[(i64, f64)], t0: i64, t1: i64) -> Vec<Ev> {
    let p = |t: i64| m.at(t).map_or(f64::NAN, |i| m.c[i]);
    let ret = |a: i64, b: i64| (p(b) / p(a)).ln() * 1e4;
    let mut out = vec![];
    for j in 1..fund.len() {
        let (t, f) = fund[j];
        if t < t0 || t >= t1 { continue }
        let prior = |end: i64| -> Vec<f64> { fund[..j].iter().filter(|x| x.0 >= end - 90 * DAY && x.0 < end).map(|x| x.1).collect() };
        // 전 창 조건 = 직전 정산 f_prev(직전 정산 이전 90일 분포와 비교) · 후 창 조건 = 이번 f_T(이번 정산 이전 90일)
        let (gp, xp) = groups(&fund[..j - 1].iter().filter(|x| x.0 >= fund[j - 1].0 - 90 * DAY).map(|x| x.1).collect::<Vec<_>>(), fund[j - 1].1);
        let (gq, xq) = groups(&prior(t), f);
        let mut r = [f64::NAN; 6];
        let mut c = [f64::NAN; 6];
        for (k, &(len, pre)) in WIN.iter().enumerate() {
            let l = len * MIN;
            if pre { r[k] = ret(t - l, t); c[k] = ret(t - 4 * HOUR - l, t - 4 * HOUR) } else { r[k] = ret(t, t + l); c[k] = ret(t + 4 * HOUR, t + 4 * HOUR + l) }
        }
        out.push(Ev { day: t / DAY, hour: (t % DAY) / HOUR, r, c, g: [gp, gq], x: [xp, xq] });
    }
    out
}

struct St { e: f64, p: f64, per: Vec<Option<f64>>, n: Vec<(usize, usize)> }
/// 창 w · 극단 ext · 거르개 keep · 심은 효과 plant(bp, E 가 그만큼 커지게)
fn stat(ss: &[Vec<Ev>], w: usize, ext: bool, keep: &dyn Fn(usize, &Ev) -> bool, plant: f64, nb: usize, rng: &mut Rng) -> St { stat_v(ss, w, ext, keep, &vec![plant; ss.len()], nb, rng) }
/// 종목별 심은 효과 -- 영 중심 검정력은 plant_s = δ − 관측 E_s
fn stat_v(ss: &[Vec<Ev>], w: usize, ext: bool, keep: &dyn Fn(usize, &Ev) -> bool, plant: &[f64], nb: usize, rng: &mut Rng) -> St {
    let pre = WIN[w].1;
    let (gi, sg) = (if pre { 0 } else { 1 }, if pre { -1.0 } else { 1.0 });
    // 날 → 종목별 [합 r 높음, 수 높음, 합 r 낮음, 수 낮음, 합 c 높음, 합 c 낮음]
    let mut by: BTreeMap<i64, Vec<[f64; 6]>> = BTreeMap::new();
    for (s, es) in ss.iter().enumerate() {
        for e in es.iter().filter(|e| keep(s, e)) {
            let g = if ext { e.x[gi] } else { e.g[gi] };
            if g == 0 || !e.r[w].is_finite() || !e.c[w].is_finite() { continue }
            let r = e.r[w] + sg * g as f64 * plant[s] / 2.0;
            let a = &mut by.entry(e.day).or_insert_with(|| vec![[0.0; 6]; ss.len()])[s];
            if g > 0 { a[0] += r; a[1] += 1.0; a[4] += e.c[w] } else { a[2] += r; a[3] += 1.0; a[5] += e.c[w] }
        }
    }
    let days: Vec<Vec<[f64; 6]>> = by.into_values().collect();
    let sum = |pick: &mut dyn FnMut() -> usize| -> Vec<[f64; 6]> {
        let mut acc = vec![[0.0; 6]; ss.len()];
        for _ in 0..days.len() { let d = &days[pick()]; for s in 0..ss.len() { for j in 0..6 { acc[s][j] += d[s][j] } } }
        acc
    };
    let mut ix = 0usize;
    let all = sum(&mut || { ix += 1; ix - 1 });
    let elig: Vec<bool> = all.iter().map(|a| a[1] as usize >= MINN && a[3] as usize >= MINN).collect();
    let est = |a: &[[f64; 6]]| -> (Vec<Option<f64>>, f64) {
        let per: Vec<Option<f64>> = a.iter().zip(&elig).map(|(x, &ok)| (ok && x[1] > 0.0 && x[3] > 0.0).then(|| sg * ((x[0] / x[1] - x[2] / x[3]) - (x[4] / x[1] - x[5] / x[3])))).collect();
        let v: Vec<f64> = per.iter().flatten().copied().collect();
        (per, if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 })
    };
    let (per, e) = est(&all);
    let le = if days.is_empty() { nb } else { (0..nb).filter(|_| !(est(&sum(&mut || rng.next(days.len()))).1 > 0.0)).count() };
    St { e, p: le as f64 / nb as f64, per, n: all.iter().map(|a| (a[1] as usize, a[3] as usize)).collect() }
}
pub(crate) fn holm2(a: f64, b: f64) -> [bool; 2] {
    let (lo, hi) = if a <= b { (0, 1) } else { (1, 0) };
    let p = [a, b];
    let mut ok = [false; 2];
    if p[lo] <= 0.05 { ok[lo] = true; if p[hi] <= 0.10 { ok[hi] = true } }
    ok
}
fn npos(s: &St) -> (usize, usize) { (s.per.iter().flatten().filter(|x| **x > 0.0).count(), s.per.iter().flatten().count()) }
fn need(k: usize) -> usize { if k >= 4 { (3 * k).div_ceil(4) } else { k } }

pub fn run(a: &[String]) {
    let (dir, fdir) = (&a[0], &a[1]);
    let ss: Vec<Vec<Ev>> = SYMS.iter().map(|&s| {
        let mut fund: Vec<(i64, f64)> = vec![];
        for f in files(&format!("{fdir}/{s}"), "-fundingRate-") {
            zip_lines(&f, |l| { let w: Vec<&str> = l.split(',').collect(); if let (Ok(t), Ok(r)) = (w[0].parse::<i64>(), w[2].trim().parse::<f64>()) { fund.push((t.div_euclid(MIN) * MIN, r)) } });
        }
        fund.sort_by_key(|x| x.0);
        fund.dedup_by_key(|x| x.0);
        let m = M::load(&format!("{dir}/m1t_{s}.txt"));
        let e = build(&m, &fund, crate::zzentry::t0_of(s), day0(2026, 12, 1));
        eprintln!("{s}: 정산 {} · 사건 {}", fund.len(), e.len());
        e
    }).collect();
    let all = |_: usize, _: &Ev| true;
    let mut rng = Rng(0xf0dd5e7712026121);
    let mut md = String::from("# 펀딩 정산 전후 흐름 결과 원표 (사전등록 docs/prereg/funding_settlement_drift_20261213.md)\n\n");

    // ① 검정력 대조
    md += "## 1. 검정력 대조 (심은 δ · 판정 1·2 · 재표집 씨앗 20)\n\n| δ bp | 정산 전 30분 | 정산 후 60분 |\n|---|---|---|\n";
    let mut pw = [[0.0; 2]; 2];
    for (di, &d) in [2.0, 4.0].iter().enumerate() {
        let mut pass = [0usize; 2];
        for seed in 0..20u64 {
            let mut r = Rng(0x2545f4914f6cdd1d ^ (seed + 1) * 0x100000001b3);
            let (a, b) = (stat(&ss, 0, false, &all, d, 500, &mut r), stat(&ss, 3, false, &all, d, 500, &mut r));
            let h = holm2(a.p, b.p);
            for (k, s) in [a, b].iter().enumerate() { let (pp, nn) = npos(s); if h[k] && s.e > 0.0 && pp >= need(nn) { pass[k] += 1 } }
        }
        pw[di] = [pass[0] as f64 / 20.0, pass[1] as f64 / 20.0];
        writeln!(md, "| {d} | {:.0}% | {:.0}% |", pw[di][0] * 100.0, pw[di][1] * 100.0).unwrap();
    }

    // ② 주 판정
    let main = [stat(&ss, 0, false, &all, 0.0, 2000, &mut rng), stat(&ss, 3, false, &all, 0.0, 2000, &mut rng)];
    // ①' 영 중심 검정력(보조 · 사전등록 뒤 추가): 관측 E 를 빼고 δ 를 심음 -- 위 ① 은 실제 효과가 섞여 부풀 수 있음
    md += "\n### 1'. 영 중심 검정력 (보조 · 사전등록 뒤 추가 · 관측 E_s 를 빼고 δ 를 심음)\n\n| δ bp | 정산 전 30분 | 정산 후 60분 |\n|---|---|---|\n";
    for d in [2.0, 4.0, 8.0] {
        let mut pass = [0usize; 2];
        for seed in 0..20u64 {
            let mut r = Rng(0x2545f4914f6cdd1d ^ (seed + 1) * 0x100000001b3);
            let pl = |k: usize| main[k].per.iter().map(|x| d - x.unwrap_or(0.0)).collect::<Vec<_>>();
            let (a, b) = (stat_v(&ss, 0, false, &all, &pl(0), 500, &mut r), stat_v(&ss, 3, false, &all, &pl(1), 500, &mut r));
            let h = holm2(a.p, b.p);
            for (k, s) in [a, b].iter().enumerate() { let (pp, nn) = npos(s); if h[k] && s.e > 0.0 && pp >= need(nn) { pass[k] += 1 } }
        }
        writeln!(md, "| {d} | {:.0}% | {:.0}% |", pass[0] as f64 * 5.0, pass[1] as f64 * 5.0).unwrap();
    }
    let h = holm2(main[0].p, main[1].p);
    // 앞·뒤 반: 종목별 사건 날짜 중앙
    let med: Vec<i64> = ss.iter().map(|es| { let mut d: Vec<i64> = es.iter().map(|e| e.day).collect(); d.sort(); d.get(d.len() / 2).copied().unwrap_or(0) }).collect();
    let h1 = |s: usize, e: &Ev| e.day < med[s];
    let h2 = |s: usize, e: &Ev| e.day >= med[s];
    md += "\n## 2. 주 판정 (bp · E > 0 = 가설 방향)\n\n| 창 | 묶음 E | 단측 p | Holm | 양수 종목 | 앞 반 · 뒤 반 | 검정력 δ4 | 판정 | 후보 |\n|---|---|---|---|---|---|---|---|---|\n";
    for (k, w) in [0usize, 3].iter().enumerate() {
        let s = &main[k];
        let (a1, a2) = (stat(&ss, *w, false, &h1, 0.0, 1, &mut rng).e, stat(&ss, *w, false, &h2, 0.0, 1, &mut rng).e);
        let (pp, nn) = npos(s);
        let strict = h[k] && s.e > 0.0 && pp >= need(nn) && a1 > 0.0 && a2 > 0.0;
        let cand = s.p < 0.10 && s.e > 0.0 && pp * 2 > nn;
        let v = if strict { "**통과**" } else if pw[1][k] < 0.8 { "불통과(판정 불가 · 검정력 부족)" } else { "불통과" };
        writeln!(md, "| {} | {:+.2} | {:.4} | {} | {pp}/{nn} | {a1:+.2} · {a2:+.2} | {:.0}% | {v} | {} |", if k == 0 { "정산 전 30분" } else { "정산 후 60분" }, s.e, s.p, if h[k] { "생존" } else { "—" }, pw[1][k] * 100.0, if cand { "○" } else { "✗" }).unwrap();
    }
    md += "\n종목별 E bp (높음 건 · 낮음 건)\n\n| 창 | ETH | BTC | SOXL | QQQ | SPY |\n|---|---|---|---|---|---|\n";
    for (k, s) in main.iter().enumerate() {
        writeln!(md, "| {} | {} |", if k == 0 { "전 30분" } else { "후 60분" }, s.per.iter().zip(&s.n).map(|(e, n)| format!("{} ({}·{})", e.map_or("—".into(), |v| format!("{v:+.2}")), n.0, n.1)).collect::<Vec<_>>().join(" | ")).unwrap();
    }

    // ③ 보조
    md += "\n## 3. 보조 (판정에 안 씀 · 묶음 E bp (p))\n\n| 판 | 값 |\n|---|---|\n";
    let mut row = |nm: String, s: St| { writeln!(md, "| {nm} | {:+.2} ({:.3}) · 종목 {} |", s.e, s.p, s.per.iter().map(|x| x.map_or("—".into(), |v| format!("{v:+.1}"))).collect::<Vec<_>>().join("/")).unwrap() };
    for w in 0..6 { row(format!("{} {}분", if WIN[w].1 { "정산 전" } else { "정산 후" }, WIN[w].0), stat(&ss, w, false, &all, 0.0, 2000, &mut rng)) }
    row("극단(10·90%) 정산 전 30분".into(), stat(&ss, 0, true, &all, 0.0, 2000, &mut rng));
    row("극단(10·90%) 정산 후 60분".into(), stat(&ss, 3, true, &all, 0.0, 2000, &mut rng));
    for hr in [0i64, 8, 16] {
        let f = move |_: usize, e: &Ev| e.hour == hr;
        row(format!("{hr:02}시 정산 전 30분"), stat(&ss, 0, false, &f, 0.0, 2000, &mut rng));
        row(format!("{hr:02}시 정산 후 60분"), stat(&ss, 3, false, &f, 0.0, 2000, &mut rng));
    }
    // 원 차이(대조 빼기 전): c 를 0 으로 둔 사본
    let raw: Vec<Vec<Ev>> = ss.iter().map(|es| es.iter().map(|e| Ev { c: e.c.map(|x| if x.is_finite() { 0.0 } else { x }), ..e.clone() }).collect()).collect();
    row("원 차이(대조 없이) 정산 전 30분".into(), stat(&raw, 0, false, &all, 0.0, 2000, &mut rng));
    row("원 차이(대조 없이) 정산 후 60분".into(), stat(&raw, 3, false, &all, 0.0, 2000, &mut rng));
    std::fs::write(format!("{dir}/fundset.md"), &md).unwrap();
    println!("{md}");
}

pub fn selftest() {
    let prior: Vec<f64> = (0..90).map(|i| i as f64).collect();
    assert_eq!(groups(&prior, 70.0), (1, 0));
    assert_eq!(groups(&prior, 85.0), (1, 1));
    assert_eq!(groups(&prior, 5.0), (-1, -1));
    assert_eq!(groups(&[0.0; 40], 0.0), (0, 0), "분위 같으면 뺌");
    assert_eq!(holm2(0.04, 0.09), [true, true]);
    assert_eq!(holm2(0.06, 0.01), [true, true]);
    assert_eq!(holm2(0.06, 0.07), [false, false]);
    assert_eq!(need(5), 4);
    assert_eq!(need(4), 3);
    assert_eq!(need(2), 2);
    // 심은 효과: 높음 r_pre = −1, 낮음 +1, 대조 0 → E_pre = −[(−1 − 1) − 0] = +2
    let mk = |d: i64, g: i8| Ev { day: d, hour: 0, r: [-(g as f64), 0.0, 0.0, g as f64, 0.0, 0.0], c: [0.0; 6], g: [g, g], x: [0, 0] };
    let es: Vec<Ev> = (0..100).flat_map(|d| [mk(d, 1), mk(d, -1)]).collect();
    let all = |_: usize, _: &Ev| true;
    let s = stat(&[es.clone()], 0, false, &all, 0.0, 200, &mut Rng(5));
    assert!((s.e - 2.0).abs() < 1e-9 && s.p == 0.0, "E_pre {}", s.e);
    assert!((stat(&[es.clone()], 3, false, &all, 0.0, 10, &mut Rng(5)).e - 2.0).abs() < 1e-9);
    assert!((stat(&[es], 0, false, &all, 3.0, 10, &mut Rng(5)).e - 5.0).abs() < 1e-9, "심은 3bp 가 E 에 그대로 더해짐");
    let es2: Vec<Ev> = (0..100).flat_map(|d| [mk(d, 1), mk(d, -1)]).collect();
    let s0 = stat(&[es2.clone()], 0, false, &all, 0.0, 10, &mut Rng(5));
    assert!((stat_v(&[es2], 0, false, &all, &[4.0 - s0.per[0].unwrap()], 10, &mut Rng(5)).e - 4.0).abs() < 1e-9, "영 중심 = δ");
    eprintln!("fundset selftest OK");
}
