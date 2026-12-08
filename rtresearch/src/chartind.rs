//! 차트 «지표» 칩 18종 → BTC·SOXL·QQQ·SPY(+ETH 재확인) 재검정(2026-12-08) — 사전등록 docs/prereg/chart_indicators_cross_asset_20261208.md (62e489f7)
//!   chartind build <폴더> <심볼> : <폴더>/raw/<심볼>/*-aggTrades-*.zip → <폴더>/m1_<심볼>.txt(1분 OHLCV · 빈 분 없음)
//!   chartind run <폴더>          : → <폴더>/chartind.md
//! 틀 = ETH 연구(scripts/research_smc_ict_meaning_20261115.py · research_classic_indicator_bundle_20261115.py · 11-15~16) 그대로:
//!   1 ATR 먼저 경주 · P1 = 1분 로그수익 부호 뒤집기 20벌 · P2/P3 = 실제 가격 대조 · 날 재표집 · Holm.
use crate::optfree::et_ms;
use crate::Rng;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader};

const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
const NPL: usize = 20;
const NB: usize = 2000;
pub(crate) const WARM: usize = 250;
pub(crate) const WR: usize = 100; // 경주 창(봉)
pub(crate) const MIN: i64 = 60_000;
pub(crate) const DAY: i64 = 86_400_000;
fn t0() -> i64 { rtbase::days_from_civil(2026, 4, 7) * DAY }
fn t1() -> i64 { rtbase::days_from_civil(2026, 12, 7) * DAY }
const CELLS_A: [&str; 10] = ["A_orb30", "A_orb60", "A_cci", "A_rsi2", "A_rdiv", "A_sw1h", "A_sw30m", "A_ob15", "A_ob5", "A_fvg"];
const CELLS_B: [&str; 8] = ["B_ema5", "B_ema20", "B_smma21", "B_smma50", "B_vwma100", "B_vwap", "B_sma50d", "B_bb"];
/// 칸 → 대조 칸
fn ctrl_of(c: &str) -> &'static str {
    match c {
        "A_orb30" => "P3orb30", "A_orb60" => "P3orb60", "A_cci" => "P3mom", "A_rsi2" => "P3rsi2", "A_rdiv" => "P2rdiv",
        "A_sw1h" => "P3sw1h", "A_sw30m" => "P3sw30m", "A_ob15" => "P2ob15", "A_ob5" => "P2ob5", "A_fvg" => "P2fvg",
        "B_bb" => "P3bb", _ => "P3b5",
    }
}

// ── build: aggTrades → 1분 ────────────────────────────────────────────────────
fn day_min(path: &str) -> Vec<(i64, [f64; 5])> {
    let mut ch = std::process::Command::new("unzip").args(["-p", path]).stdout(std::process::Stdio::piped()).spawn().expect("unzip");
    let rd = BufReader::with_capacity(1 << 20, ch.stdout.take().unwrap());
    let mut m: BTreeMap<i64, [f64; 5]> = BTreeMap::new();
    for line in rd.lines() {
        let line = line.unwrap();
        if !line.as_bytes().first().is_some_and(u8::is_ascii_digit) { continue }
        let f: Vec<&str> = line.split(',').collect();
        let (p, q, t): (f64, f64, i64) = (f[1].parse().unwrap(), f[2].parse().unwrap(), f[5].parse().unwrap());
        let e = m.entry(t - t.rem_euclid(MIN)).or_insert([p, p, p, p, 0.0]);
        e[1] = e[1].max(p); e[2] = e[2].min(p); e[3] = p; e[4] += q;
    }
    ch.wait().unwrap();
    m.into_iter().collect()
}
fn build(dir: &str, sym: &str) {
    let mut files: Vec<String> = std::fs::read_dir(format!("{dir}/raw/{sym}")).unwrap().filter_map(|e| e.ok())
        .map(|e| e.path().to_string_lossy().into_owned()).filter(|p| p.contains("-aggTrades-")).collect();
    files.sort();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: BTreeMap<i64, [f64; 5]> = BTreeMap::new();
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..8).map(|_| sc.spawn(|| {
            let mut out = vec![];
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= files.len() { break out }
                out.extend(day_min(&files[i]));
            }
        })).collect();
        for h in hs { all.extend(h.join().unwrap()) }
    });
    let mut s = String::new();
    for (t, v) in &all { writeln!(s, "{t} {} {} {} {} {}", v[0], v[1], v[2], v[3], v[4]).unwrap() }
    std::fs::write(format!("{dir}/m1_{sym}.txt"), s).unwrap();
    eprintln!("{sym}: 1분 {}", all.len());
}

/// 1분 격자(빈 분 = 직전 종가로 채움 · 거래량 0) → (시각, 시, 고, 저, 종, 량)
pub(crate) struct K { pub t: Vec<i64>, pub h: Vec<f64>, pub l: Vec<f64>, pub c: Vec<f64>, pub v: Vec<f64> }
fn load(dir: &str, sym: &str) -> K { load_file(&format!("{dir}/m1_{sym}.txt"), t0(), t1()) }
pub(crate) fn load_file(path: &str, t0: i64, t1: i64) -> K {
    let s = std::fs::read_to_string(path).unwrap();
    let m: BTreeMap<i64, [f64; 5]> = s.lines().map(|l| { let v: Vec<f64> = l.split(' ').map(|x| x.parse().unwrap()).collect(); (v[0] as i64, [v[1], v[2], v[3], v[4], v[5]]) })
        .filter(|(t, _)| *t >= t0 && *t < t1).collect();
    let first = *m.keys().next().unwrap();
    let start = first - first.rem_euclid(DAY);
    let mut k = K { t: vec![], h: vec![], l: vec![], c: vec![], v: vec![] };
    let mut last = m[&first][0];
    let mut t = start;
    while t < t1 {
        let (h, l, c, v) = match m.get(&t) { Some(x) => (x[1], x[2], x[3], x[4]), None => (last, last, last, 0.0) };
        k.t.push(t); k.h.push(h); k.l.push(l); k.c.push(c); k.v.push(v);
        last = c; t += MIN;
    }
    k
}
/// ETH 연구 placebo: 1분 로그수익 부호를 무작위로 뒤집고 1분 안 위·아래 폭도 같이 뒤집는다(변동성 경로 보존)
pub(crate) fn placebo(k: &K, seed: u64) -> K {
    let mut rng = Rng(seed);
    let n = k.c.len();
    let (mut h, mut l, mut c) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut c2 = k.c[0];
    for i in 0..n {
        let cp = if i == 0 { k.c[0] } else { k.c[i - 1] };
        let (r, up, dn) = ((k.c[i] / cp).ln(), (k.h[i] / cp).ln(), (k.l[i] / cp).ln());
        let s = if rng.next(2) == 0 { -1.0 } else { 1.0 };
        let cp2 = if i == 0 { k.c[0] } else { c2 };
        c2 = cp2 * (s * r).exp();
        let (u2, d2) = if s > 0.0 { (up, dn) } else { (-dn, -up) };
        h[i] = (cp2 * u2.exp()).max(c2); l[i] = (cp2 * d2.exp()).min(c2); c[i] = c2;
    }
    K { t: k.t.clone(), h, l, c, v: k.v.clone() }
}

pub(crate) struct B { pub t: Vec<i64>, pub o: Vec<f64>, pub h: Vec<f64>, pub l: Vec<f64>, pub c: Vec<f64>, pub v: Vec<f64>, pub tpv: Vec<f64>, pub atr: Vec<f64>, pub ms: i64 }
/// m분 봉(격자가 꽉 차 있어 모든 봉이 다 참) · 시가 = 직전 봉 종가 · ATR14 = 참범위 평균 · tpv = Σ(1분 전형가 × 량)
pub(crate) fn bars(k: &K, m: usize) -> B {
    let n = k.c.len() / m;
    let mut b = B { t: vec![], o: vec![], h: vec![], l: vec![], c: vec![], v: vec![], tpv: vec![], atr: vec![], ms: m as i64 * MIN };
    for j in 0..n {
        let s = j * m;
        let (mut h, mut l, mut v, mut tpv) = (f64::MIN, f64::MAX, 0.0, 0.0);
        for i in s..s + m { h = h.max(k.h[i]); l = l.min(k.l[i]); v += k.v[i]; tpv += (k.h[i] + k.l[i] + k.c[i]) / 3.0 * k.v[i] }
        b.t.push(k.t[s]); b.h.push(h); b.l.push(l); b.c.push(k.c[s + m - 1]); b.v.push(v); b.tpv.push(tpv);
    }
    b.o = (0..n).map(|i| if i == 0 { b.c[0] } else { b.c[i - 1] }).collect();
    let tr: Vec<f64> = (0..n).map(|i| if i == 0 { b.h[0] - b.l[0] } else { (b.h[i] - b.l[i]).max((b.h[i] - b.c[i - 1]).abs()).max((b.l[i] - b.c[i - 1]).abs()) }).collect();
    let mut acc = 0.0;
    b.atr = (0..n).map(|i| { acc += tr[i]; if i >= 14 { acc -= tr[i - 14] } if i >= 13 { acc / 14.0 } else { f64::NAN } }).collect();
    b
}

// ── 경주·존·구조(ETH 연구 함수 그대로) ────────────────────────────────────────
/// 봉 s 종가 기준 s+1.. 에서 d 쪽 k·ATR 이 반대 k·ATR 보다 먼저면 1 · 같은 봉 동시·미결 0 · ATR 없으면 None
pub(crate) fn race(b: &B, s: usize, d: i8, k: f64) -> Option<f64> {
    let a = b.atr[s] * k;
    if !(a > 0.0) { return None }
    let r = b.c[s];
    for j in s + 1..=(s + WR).min(b.c.len() - 1) {
        let good = (d == 1 && b.h[j] >= r + a) || (d == -1 && b.l[j] <= r - a);
        let bad = (d == 1 && b.l[j] <= r - a) || (d == -1 && b.h[j] >= r + a);
        if bad { return Some(0.0) }
        if good { return Some(1.0) }
    }
    Some(0.0)
}
/// hold_race: 존 [btm, top] 이 t0 에 알려짐 · d=+1 지지 · 첫 터치(t0+1..t0+100) → 이탈(먼 끝 너머 종가, 터치 봉부터) vs 목표(끝 ± 1 ATR, 터치 다음 봉부터)
pub(crate) fn hold(b: &B, t0: usize, d: i8, btm: f64, top: f64) -> Option<f64> {
    let n = b.c.len();
    let s = (t0 + 1..=(t0 + 100).min(n - 1)).find(|&j| (d == 1 && b.l[j] <= top) || (d == -1 && b.h[j] >= btm))?;
    let a = b.atr[s];
    if !(a > 0.0) { return None }
    for j in s..=(s + WR).min(n - 1) {
        if (d == 1 && b.c[j] < btm) || (d == -1 && b.c[j] > top) { return Some(0.0) }
        if j > s && ((d == 1 && b.h[j] >= top + a) || (d == -1 && b.l[j] <= btm - a)) { return Some(1.0) }
    }
    Some(0.0)
}
/// pivots: 봉 p 가 앞뒤 N 안 최고(최저)
pub(crate) fn pivots(x: &[f64], n: usize, high: bool) -> Vec<bool> {
    (0..x.len()).map(|p| p >= n && p + n < x.len() && (p - n..=p + n).all(|j| if high { x[j] <= x[p] } else { x[j] >= x[p] })).collect()
}
/// LuxAlgo 식 인과 구조 → (돌파 봉, 방향, OB 아래, OB 위)
pub(crate) fn structure(b: &B, n: usize) -> Vec<(usize, i8, f64, f64)> {
    let (ph, pl) = (pivots(&b.h, n, true), pivots(&b.l, n, false));
    let (h, l, c) = (&b.h, &b.l, &b.c);
    let mut ev = vec![];
    let (mut top, mut top_i, mut top_x) = (f64::NAN, 0usize, true);
    let (mut btm, mut btm_i, mut btm_x) = (f64::NAN, 0usize, true);
    for t in 0..c.len() {
        if t >= n {
            let p = t - n;
            if ph[p] { top = h[p]; top_i = p; top_x = false }
            if pl[p] { btm = l[p]; btm_i = p; btm_x = false }
        }
        if !top_x && c[t] > top {
            let mut idx = t - 1;
            if t - top_i > 1 { idx = top_i + 1; for j in top_i + 1..t { if l[j] <= l[idx] { idx = j } } }
            ev.push((t, 1, l[idx], h[idx])); top_x = true;
        }
        if !btm_x && c[t] < btm {
            let mut idx = t - 1;
            if t - btm_i > 1 { idx = btm_i + 1; for j in btm_i + 1..t { if h[j] >= h[idx] { idx = j } } }
            ev.push((t, -1, l[idx], h[idx])); btm_x = true;
        }
    }
    ev
}
/// FVG → (알려진 봉 k = i+1, 방향, 아래, 위)
pub(crate) fn fvgs(b: &B) -> Vec<(usize, i8, f64, f64)> {
    let mut v = vec![];
    for i in 1..b.c.len().saturating_sub(1) {
        if b.h[i - 1] < b.l[i + 1] && b.c[i] > b.o[i] { v.push((i + 1, 1, b.h[i - 1], b.l[i + 1])) }
        if b.l[i - 1] > b.h[i + 1] && b.c[i] < b.o[i] { v.push((i + 1, -1, b.h[i + 1], b.l[i - 1])) }
    }
    v
}
/// dirRsi(Wilder · 첫 차분 0)
pub(crate) fn rsi(c: &[f64], n: usize) -> Vec<f64> {
    let (mut up, mut dn, nf) = (0.0, 0.0, n as f64);
    (0..c.len()).map(|i| {
        let d = if i > 0 { c[i] - c[i - 1] } else { 0.0 };
        let (u, w) = (d.max(0.0), (-d).max(0.0));
        if i == 0 { up = u; dn = w } else { up += (u - up) / nf; dn += (w - dn) / nf }
        if i + 1 >= n { if dn == 0.0 { 100.0 } else { 100.0 - 100.0 / (1.0 + up / dn) } } else { f64::NAN }
    }).collect()
}
/// a 가 선 b 를 봉 i 에서 위로 넘음 +1 · 아래로 −1
pub(crate) fn cross(a: &[f64], b: &[f64], i: usize) -> i8 {
    let (d, dp) = (a[i] - b[i], a[i - 1] - b[i - 1]);
    if dp <= 0.0 && d > 0.0 { 1 } else if dp >= 0.0 && d < 0.0 { -1 } else { 0 }
}
pub(crate) fn ema(c: &[f64], n: usize, wilder: bool) -> Vec<f64> {
    let a = if wilder { 1.0 / n as f64 } else { 2.0 / (n as f64 + 1.0) };
    let mut out = vec![f64::NAN; c.len()];
    if c.len() < n { return out }
    let mut e = c[..n].iter().sum::<f64>() / n as f64;
    out[n - 1] = e;
    for i in n..c.len() { e += a * (c[i] - e); out[i] = e }
    out
}
pub(crate) fn sgn(x: f64) -> i8 { if x > 0.0 { 1 } else if x < 0.0 { -1 } else { 0 } }

/// 사건 하나: (칸, 알려진 시각 ms, 결과 0/1)
type Ev = (&'static str, i64, f64);
fn events(k: &K, real: bool, seed: u64) -> Vec<Ev> {
    let mut out: Vec<Ev> = vec![];
    let mut rng = Rng(seed ^ 0x9E37);
    let (b5, b15, b30, b60) = (bars(k, 5), bars(k, 15), bars(k, 30), bars(k, 60));
    let tk = |b: &B, i: usize| b.t[i] + b.ms;
    let ok = |b: &B, i: usize| i >= WARM && i + 1 < b.c.len() && b.atr[i] > 0.0;
    let push = |out: &mut Vec<Ev>, cell: &'static str, b: &B, i: usize, d: i8, kk: f64| { if ok(b, i) && d != 0 { if let Some(y) = race(b, i, d, kk) { out.push((cell, tk(b, i), y)) } } };
    // ORB(5분) -- 결판 난 경주만 · P3 평일 다른 UTC 정시
    {
        let b = &b5;
        let idx: HashMap<i64, usize> = b.t.iter().enumerate().map(|(i, &t)| (t, i)).collect();
        let d0 = b.t[0].div_euclid(DAY);
        let d1 = b.t[b.t.len() - 1].div_euclid(DAY);
        for day in d0..=d1 {
            let wd = (day + 4).rem_euclid(7);
            if !(1..=5).contains(&wd) { continue }
            let mut starts = vec![(et_ms(day, 9, 30), true)];
            if real { for hh in 0..24 { if ![23, 0, 13, 14].contains(&hh) { starts.push((day * DAY + hh * 3_600_000, false)) } } }
            for (s0, ny) in starts {
                let Some(&i0) = idx.get(&s0) else { continue };
                for (l, cn, cp) in [(30usize, "A_orb30", "P3orb30"), (60, "A_orb60", "P3orb60")] {
                    let m = l / 5;
                    if i0 + m + 1 >= b.c.len() || i0 < WARM { continue }
                    let (mut hi, mut lo) = (f64::MIN, f64::MAX);
                    for j in i0..i0 + m { hi = hi.max(b.h[j]); lo = lo.min(b.l[j]) }
                    let w = hi - lo;
                    if !(w > 0.0) { continue }
                    let Some(j) = (i0 + m..(i0 + m + 72).min(b.c.len())).find(|&j| b.c[j] > hi || b.c[j] < lo) else { continue };
                    let d = if b.c[j] > hi { 1 } else { -1 };
                    let r = b.c[j];
                    let mut y = None;
                    for q in j + 1..=(j + 72).min(b.c.len() - 1) {
                        let good = (d == 1 && b.h[q] >= r + w) || (d == -1 && b.l[q] <= r - w);
                        let bad = (d == 1 && b.l[q] <= r - w) || (d == -1 && b.h[q] >= r + w);
                        if bad { y = Some(0.0); break }
                        if good { y = Some(1.0); break }
                    }
                    if let Some(y) = y { out.push((if ny { cn } else { cp }, tk(b, j), y)) }
                }
            }
        }
    }
    // CCI 1h · P3 = 20봉 모멘텀(매 봉)
    {
        let b = &b60;
        let tp: Vec<f64> = (0..b.c.len()).map(|i| (b.h[i] + b.l[i] + b.c[i]) / 3.0).collect();
        let cci: Vec<f64> = (0..tp.len()).map(|i| {
            if i < 19 { return f64::NAN }
            let m = tp[i - 19..=i].iter().sum::<f64>() / 20.0;
            let a = tp[i - 19..=i].iter().map(|v| (v - m).abs()).sum::<f64>() / 20.0;
            if a > 0.0 { (tp[i] - m) / (0.015 * a) } else { f64::NAN }
        }).collect();
        let (p100, m100) = (vec![100.0; tp.len()], vec![-100.0; tp.len()]);
        for i in WARM..b.c.len() {
            let d = if cross(&cci, &p100, i) == 1 { 1 } else if cross(&cci, &m100, i) == -1 { -1 } else { 0 };
            push(&mut out, "A_cci", b, i, d, 1.0);
            if real { push(&mut out, "P3mom", b, i, sgn(b.c[i] - b.c[i - 20]), 1.0) }
        }
    }
    // RSI2 눌림 · RSI 다이버전스(15분)
    {
        let b = &b15;
        let (r2, r14) = (rsi(&b.c, 2), rsi(&b.c, 14));
        let (l10, l90) = (vec![10.0; b.c.len()], vec![90.0; b.c.len()]);
        for i in WARM..b.c.len() {
            let sma = b.c[i - 199..=i].iter().sum::<f64>() / 200.0;
            let tr = sgn(b.c[i] - sma);
            let d = if tr == 1 && cross(&r2, &l10, i) == -1 { 1 } else if tr == -1 && cross(&r2, &l90, i) == 1 { -1 } else { 0 };
            push(&mut out, "A_rsi2", b, i, d, 1.0);
            if real && i % 4 == 0 && (30.0..=70.0).contains(&r2[i]) { push(&mut out, "P3rsi2", b, i, tr, 1.0) }
        }
        for hi in [true, false] {
            let x = if hi { &b.h } else { &b.l };
            let sg = if hi { 1.0 } else { -1.0 };
            let mut q: Option<usize> = None;
            let mut p = 5;
            while p + 5 < b.c.len() {
                if (p - 5..=p + 5).all(|j| sg * (x[j] - x[p]) <= 0.0) {
                    if let Some(q) = q.filter(|&q| p >= 100 && p - q <= 60 && r14[p].is_finite() && r14[q].is_finite() && sg * (x[p] - x[q]) > 0.0) {
                        let div = sg * (r14[p] - r14[q]) < 0.0;
                        if div { push(&mut out, "A_rdiv", b, p + 5, -sg as i8, 1.0) } else if real && sg * (r14[p] - r14[q]) > 0.0 { push(&mut out, "P2rdiv", b, p + 5, -sg as i8, 1.0) }
                    }
                    q = Some(p);
                }
                p += 1;
            }
        }
    }
    // 큰 스윙 구조 돌파 2 ATR(1h·30m) · OB 버팀(15m·5m) · FVG 15m
    for (b, cell, cp) in [(&b60, "A_sw1h", "P3sw1h"), (&b30, "A_sw30m", "P3sw30m")] {
        for (t, d, _, _) in structure(b, 50) { push(&mut out, cell, b, t, d, 2.0) }
        if real { for i in WARM..b.c.len() { push(&mut out, cp, b, i, sgn(b.c[i] - b.c[i - 20]), 2.0) } }
    }
    let zone = |out: &mut Vec<Ev>, rng: &mut Rng, b: &B, t: usize, d: i8, zb: f64, zt: f64, cell: &'static str, cp: &'static str| {
        if t < WARM { return }
        if let Some(y) = hold(b, t, d, zb, zt) { out.push((cell, tk(b, t), y)) }
        if real {
            let hg = zt - zb;
            let sh = if rng.next(2) == 0 { -hg } else { hg };
            let (b2, t2) = (zb + sh, zt + sh);
            if hg > 0.0 && ((d == 1 && t2 < b.c[t]) || (d == -1 && b2 > b.c[t])) { if let Some(y) = hold(b, t, d, b2, t2) { out.push((cp, tk(b, t), y)) } }
        }
    };
    for (b, cell, cp) in [(&b15, "A_ob15", "P2ob15"), (&b5, "A_ob5", "P2ob5")] {
        for (t, d, zb, zt) in structure(b, 50) { zone(&mut out, &mut rng, b, t, d, zb, zt, cell, cp) }
    }
    for (t, d, zb, zt) in fvgs(&b15) { if t < b15.c.len() { zone(&mut out, &mut rng, &b15, t, d, zb, zt, "A_fvg", "P2fvg") } }
    // 선(5분)
    {
        let b = &b5;
        let n = b.c.len();
        let mut lines: Vec<(&'static str, Vec<f64>)> = vec![("B_ema5", ema(&b.c, 5, false)), ("B_ema20", ema(&b.c, 20, false)), ("B_smma21", ema(&b.c, 21, true)), ("B_smma50", ema(&b.c, 50, true))];
        lines.push(("B_vwma100", (0..n).map(|i| { if i < 99 { return f64::NAN } let (mut a, mut v) = (0.0, 0.0); for j in i - 99..=i { a += b.c[j] * b.v[j]; v += b.v[j] } if v > 0.0 { a / v } else { f64::NAN } }).collect()));
        let (mut a, mut v, mut dd) = (0.0, 0.0, -1);
        lines.push(("B_vwap", (0..n).map(|i| { let d = b.t[i].div_euclid(DAY); if d != dd { dd = d; a = 0.0; v = 0.0 } a += b.tpv[i]; v += b.v[i]; if v > 0.0 { a / v } else { f64::NAN } }).collect()));
        let mut dc: BTreeMap<i64, f64> = BTreeMap::new();
        for i in 0..n { dc.insert(b.t[i].div_euclid(DAY), b.c[i]); }
        let dv: Vec<(i64, f64)> = dc.into_iter().collect();
        let sma50: HashMap<i64, f64> = (50..dv.len()).map(|j| (dv[j].0, dv[j - 50..j].iter().map(|x| x.1).sum::<f64>() / 50.0)).collect();
        lines.push(("B_sma50d", (0..n).map(|i| sma50.get(&b.t[i].div_euclid(DAY)).copied().unwrap_or(f64::NAN)).collect()));
        for (cell, ln) in &lines { for i in WARM..n { if ln[i].is_finite() && ln[i - 1].is_finite() { push(&mut out, cell, b, i, cross(&b.c, ln, i), 1.0) } } }
        let (mut up, mut dn) = (vec![f64::NAN; n], vec![f64::NAN; n]);
        for i in 19..n { let m = b.c[i - 19..=i].iter().sum::<f64>() / 20.0; let sd = (b.c[i - 19..=i].iter().map(|x| (x - m).powi(2)).sum::<f64>() / 20.0).sqrt(); up[i] = m + 2.0 * sd; dn[i] = m - 2.0 * sd }
        for i in WARM..n {
            let d = if cross(&b.c, &up, i) == 1 { -1 } else if cross(&b.c, &dn, i) == -1 { 1 } else { 0 };
            push(&mut out, "B_bb", b, i, d, 1.0);
            if real && i % 4 == 0 { let m = sgn(b.c[i] - b.c[i - 20]); push(&mut out, "P3b5", b, i, m, 1.0); push(&mut out, "P3bb", b, i, -m, 1.0) }
        }
    }
    out
}

// ── 판정 ─────────────────────────────────────────────────────────────────────
pub(crate) fn mean(v: &[f64]) -> f64 { v.iter().sum::<f64>() / v.len().max(1) as f64 }
pub(crate) fn phi(z: f64) -> f64 { 0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2)) }
fn erf(x: f64) -> f64 { // Abramowitz–Stegun 7.1.26 (|오차| < 1.5e-7)
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    if x >= 0.0 { y } else { -y }
}
pub(crate) fn qtile(v: &mut Vec<f64>, p: f64) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * p).round() as usize] }

struct Row { cell: &'static str, n: usize, perday: f64, r: f64, p1: f64, diff: f64, lo: f64, p: f64, prev: f64, c: f64, cn: usize, d2: f64, lo2: f64, h1: f64, h2: f64, holm: bool, verdict: &'static str }

fn asset(dir: &str, sym: &str, rep: &mut String) -> Vec<(&'static str, String)> {
    let k = load(dir, sym);
    let real = events(&k, true, 1);
    // 위약 20벌(병렬) → 칸·반 별 (합, 수)
    let mid = { let d0 = k.t[0] / DAY; let d1 = (k.t[k.t.len() - 1]) / DAY; (d0 + d1) / 2 * DAY + DAY };
    let pl: Vec<HashMap<(&'static str, bool), (f64, f64)>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..NPL).map(|dr| { let k = &k; sc.spawn(move || {
            let kk = placebo(k, 0xC0FFEE + 7919 * dr as u64);
            let mut m: HashMap<(&'static str, bool), (f64, f64)> = HashMap::new();
            for (c, t, y) in events(&kk, false, 2 + dr as u64) { let e = m.entry((c, t >= mid)).or_insert((0.0, 0.0)); e.0 += y; e.1 += 1.0 }
            m
        }) }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let by: HashMap<&str, Vec<(i64, f64)>> = real.iter().fold(HashMap::new(), |mut m, &(c, t, y)| { m.entry(c).or_insert_with(Vec::new).push((t / DAY, y)); m });
    let mut rng = Rng(0xD1CE);
    let mut rows: Vec<Row> = vec![];
    for cell in CELLS_A.iter().chain(CELLS_B.iter()) {
        let empty = vec![];
        let r = by.get(cell).unwrap_or(&empty);
        let cv = by.get(ctrl_of(cell)).unwrap_or(&empty);
        let rate = |m: &HashMap<(&'static str, bool), (f64, f64)>, h: Option<bool>| { let (mut s, mut n) = (0.0, 0.0); for hh in [false, true] { if h.is_none_or(|x| x == hh) { if let Some(e) = m.get(&(*cell, hh)) { s += e.0; n += e.1 } } } s / n };
        let pk: Vec<f64> = pl.iter().map(|m| rate(m, None)).filter(|x| x.is_finite()).collect();
        let pooled = |h: bool| { let (mut s, mut n) = (0.0, 0.0); for m in &pl { if let Some(e) = m.get(&(*cell, h)) { s += e.0; n += e.1 } } s / n };
        let ys: Vec<f64> = r.iter().map(|x| x.1).collect();
        let rr = mean(&ys);
        let p1 = mean(&pk);
        let p1v = pk.iter().map(|x| (x - p1).powi(2)).sum::<f64>() / (pk.len().max(2) - 1) as f64;
        // 날 재표집
        let mut days: BTreeMap<i64, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
        for &(d, y) in r { days.entry(d).or_default().0.push(y) }
        for &(d, y) in cv { days.entry(d).or_default().1.push(y) }
        let dk: Vec<&(Vec<f64>, Vec<f64>)> = days.values().collect();
        let rd: Vec<&(Vec<f64>, Vec<f64>)> = dk.iter().copied().filter(|x| !x.0.is_empty()).collect();
        let (mut bs, mut bs2) = (vec![], vec![]);
        for _ in 0..NB {
            let (mut s, mut n) = (0.0, 0.0);
            for _ in 0..rd.len() { let x = rd[rng.next(rd.len())]; s += x.0.iter().sum::<f64>(); n += x.0.len() as f64 }
            if n > 0.0 { bs.push(s / n) }
            let (mut s1, mut n1, mut s2, mut n2) = (0.0, 0.0, 0.0, 0.0);
            for _ in 0..dk.len() { let x = dk[rng.next(dk.len())]; s1 += x.0.iter().sum::<f64>(); n1 += x.0.len() as f64; s2 += x.1.iter().sum::<f64>(); n2 += x.1.len() as f64 }
            if n1 > 0.0 && n2 > 0.0 { bs2.push(s1 / n1 - s2 / n2) }
        }
        let bm = mean(&bs);
        let se = (bs.iter().map(|x| (x - bm).powi(2)).sum::<f64>() / (bs.len().max(2) - 1) as f64 + p1v / pk.len().max(1) as f64).sqrt();
        let diff = rr - p1;
        let (p, prev) = if se > 0.0 { (1.0 - phi(diff / se), phi(diff / se)) } else { (1.0, 1.0) };
        let c = mean(&cv.iter().map(|x| x.1).collect::<Vec<_>>());
        let lo2 = if bs2.len() > 10 { qtile(&mut bs2, 0.10) } else { f64::NAN };
        let half = |h: bool| { let v: Vec<f64> = r.iter().filter(|x| (x.0 * DAY >= mid) == h).map(|x| x.1).collect(); mean(&v) - pooled(h) };
        let nd = r.iter().map(|x| x.0).collect::<std::collections::BTreeSet<_>>().len();
        rows.push(Row { cell, n: r.len(), perday: r.len() as f64 / nd.max(1) as f64, r: rr, p1, diff, lo: diff - 1.2816 * se, p, prev, c, cn: cv.len(), d2: rr - c, lo2, h1: half(false), h2: half(true), holm: false, verdict: "" });
    }
    for fam in [&CELLS_A[..], &CELLS_B[..]] {
        let mut ix: Vec<usize> = (0..rows.len()).filter(|&i| fam.contains(&rows[i].cell) && rows[i].n > 0).collect();
        ix.sort_by(|&a, &b| rows[a].p.partial_cmp(&rows[b].p).unwrap());
        let m = ix.len();
        for (j, &i) in ix.iter().enumerate() { if rows[i].p <= 0.10 / (m - j) as f64 { rows[i].holm = true } else { break } }
        for &i in &ix {
            let o = &mut rows[i];
            let halves = o.h1 > 0.0 && o.h2 > 0.0;
            o.verdict = if o.holm && o.lo > 0.0 && o.lo2 > 0.0 && halves { "**엄격 통과**" }
                else if o.prev <= 0.10 / m as f64 && o.h1 < 0.0 && o.h2 < 0.0 { "**거꾸로**" }
                else if o.diff > 0.0 && o.d2 > 0.0 && halves { "통과 후보" } else { "불통과" };
        }
    }
    writeln!(rep, "| 칸 | 건수(하루) | 실제 | P1 위약 | 실제−P1 (하한) | p | 대조(건수) | 실제−대조 (하한) | 앞 반 · 뒤 반(−P1) | 판정 |\n|---|---|---|---|---|---|---|---|---|---|").unwrap();
    let pc = |x: f64| format!("{:.1}%", 100.0 * x);
    let pp = |x: f64| format!("{:+.1}", 100.0 * x);
    let mut v = vec![];
    for o in &rows {
        if o.n == 0 { writeln!(rep, "| {} | 0 | – | – | – | – | – | – | – | 사건 없음 |", o.cell).unwrap(); v.push((o.cell, "–".to_string())); continue }
        writeln!(rep, "| {} | {} ({:.1}) | {} | {} | {} ({}) | {:.3} | {} ({}) | {} ({}) | {} · {} | {} |", o.cell, o.n, o.perday, pc(o.r), pc(o.p1), pp(o.diff), pp(o.lo), o.p, pc(o.c), o.cn, pp(o.d2), pp(o.lo2), pp(o.h1), pp(o.h2), o.verdict).unwrap();
        let mark = if o.verdict.contains("엄격") { "✓✓" } else if o.verdict == "통과 후보" { "✓" } else if o.verdict.contains("거꾸로") { "↺" } else { "✗" };
        v.push((o.cell, format!("{} {mark}", pp(o.diff))));
    }
    let _ = sym;
    v
}

pub fn run(a: &[String]) {
    match a.first().map(String::as_str) {
        Some("build") => return build(&a[1], &a[2]),
        Some("run") => {}
        _ => { eprintln!("chartind build <폴더> <심볼> | chartind run <폴더>"); return }
    }
    let dir = &a[1];
    let mut rep = String::from("# 차트 «지표» 칩 18종 자산 간 재검정 결과 (사전등록 62e489f7)\n\n2026-04-07~12-06 UTC · 1분봉(aggTrades, 빈 분 = 직전 종가) · 1 ATR 먼저 경주(스윙 2 ATR · ORB 범위 폭 · 결판만) · P1 = 1분 부호 뒤집기 20벌 · 날 재표집 2000 · 단위 %p\n✓✓ 엄격 · ✓ 후보 · ✗ 불통과 · ↺ 거꾸로\n");
    let mut summary = vec![];
    for sym in SYMS {
        writeln!(rep, "\n## {sym}\n").unwrap();
        let v = asset(dir, sym, &mut rep);
        summary.push((sym, v));
        eprintln!("{sym} 끝");
    }
    let mut s = String::from("\n## 한눈 표(실제−P1 %p · 판정)\n\n| 칸 |");
    for (sym, _) in &summary { write!(s, " {} |", sym.trim_end_matches("USDT")).unwrap() }
    s.push_str("\n|---|");
    for _ in &summary { s.push_str("---|") }
    for k in 0..summary[0].1.len() {
        write!(s, "\n| {} |", summary[0].1[k].0).unwrap();
        for (_, v) in &summary { write!(s, " {} |", v[k].1).unwrap() }
    }
    rep.push_str(&s);
    rep.push('\n');
    std::fs::write(format!("{dir}/chartind.md"), &rep).unwrap();
    println!("{rep}");
}

pub fn selftest() {
    // 경주: 종가 100 · ATR 1 · 다음 봉 고가 101 → 1 · 저가 99 먼저 → 0
    let mk = |h: Vec<f64>, l: Vec<f64>, c: Vec<f64>| { let n = c.len(); B { t: vec![0; n], o: c.clone(), h, l, c, v: vec![1.0; n], tpv: vec![0.0; n], atr: vec![1.0; n], ms: MIN } };
    let b = mk(vec![100.0, 101.0], vec![100.0, 100.5], vec![100.0, 100.8]);
    assert_eq!(race(&b, 0, 1, 1.0), Some(1.0));
    assert_eq!(race(&b, 0, -1, 1.0), Some(0.0));
    let b = mk(vec![100.0, 101.0], vec![100.0, 99.0], vec![100.0, 100.0]); // 같은 봉 동시 = 0
    assert_eq!(race(&b, 0, 1, 1.0), Some(0.0));
    // 존 버팀: 지지 [98,99] · 터치 봉 1 · 다음 봉 고가 100(=99+1) → 1
    let b = mk(vec![101.0, 100.0, 100.0], vec![100.0, 98.5, 99.5], vec![100.5, 99.5, 99.8]);
    assert_eq!(hold(&b, 0, 1, 98.0, 99.0), Some(1.0));
    // RSI: 오르기만 → 100 · 교차
    assert_eq!(rsi(&[1.0, 2.0, 3.0, 4.0], 2)[3], 100.0);
    assert_eq!(cross(&[0.0, 2.0], &[1.0, 1.0], 1), 1);
    // EMA 첫 값 = 단순평균 · Wilder
    let e = ema(&[1.0, 2.0, 3.0, 4.0], 2, true);
    assert!(e[0].is_nan() && (e[1] - 1.5).abs() < 1e-12 && (e[2] - 2.25).abs() < 1e-12);
    // 위약은 종가 절대 수익을 보존
    let k = K { t: vec![0, 1, 2], h: vec![100.0, 102.0, 101.0], l: vec![100.0, 100.0, 99.0], c: vec![100.0, 101.0, 100.0], v: vec![1.0; 3] };
    let p = placebo(&k, 3);
    for i in 1..3 { assert!(((p.c[i] / p.c[i - 1]).ln().abs() - (k.c[i] / k.c[i - 1]).ln().abs()).abs() < 1e-12); assert!(p.h[i] >= p.c[i] && p.l[i] <= p.c[i]) }
    // 구조: 스윙 고점(N=1) 확정 뒤 종가가 넘으면 +1 돌파
    let c = vec![1.0, 3.0, 2.0, 2.5, 4.0];
    let b = mk(c.clone(), c.clone(), c);
    let s = structure(&b, 1);
    assert_eq!(s.first().map(|x| (x.0, x.1)), Some((4, 1)));
    assert!((phi(1.2816) - 0.9).abs() < 1e-4);
    eprintln!("chartind selftest OK");
}
