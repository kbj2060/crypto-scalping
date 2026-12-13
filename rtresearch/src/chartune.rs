//! 차트 «지표» 칩 자산별 튜닝(2026-12-08) — 사전등록 docs/prereg/chart_indicators_tuned_per_asset_20261208.md (c15fd8e8)
//!   chartune kbuild <폴더> <심볼> : <폴더>/kl/<심볼>/*.zip(바이낸스 보관소 1분 klines) → <폴더>/m1l_<심볼>.txt
//!   chartune run <폴더>            : 고르기 구간 z 최대 1개 → 시험 구간 1회 채점 → <폴더>/chartune.md · chartune_params.txt
//! 측정·위약·대조는 chartind(앞 검정)와 같다. 바꾸는 것은 지표 매개변수와 주장 방향(따르기/거스르기)뿐.
use crate::chartind::{bars, cross, ema, fvgs, hold, load_file, mean, phi, placebo, qtile, race, rsi, sgn, structure, B, DAY, K, WARM};
use crate::optfree::et_ms;
use crate::Rng;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader};

const NPL: usize = 20;
const NB: usize = 2000;
const WARM_MIN: usize = 7200; // 화면 5분봉 1주일 안에서 계산되는 예열 한도(분)
const TFS: [usize; 6] = [5, 15, 30, 60, 120, 240];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum C { Orb(usize, usize), Cci(usize, usize, f64), Rsi(usize, usize, f64, usize), Div(usize, usize, usize, usize), Sw(usize, usize), Ob(usize, usize), Fvg(usize, f64), Ema(usize), Smma(usize), Vwma(usize), Bb(usize, f64), Smad(usize) }
fn tfn(tf: usize) -> String { if tf >= 60 { format!("{}h", tf / 60) } else { format!("{tf}m") } }
fn label(c: C) -> String {
    match c {
        C::Orb(l, w) => format!("{l}분 범위·창 {w}봉"), C::Cci(tf, n, th) => format!("{} n{n} ±{th}", tfn(tf)),
        C::Rsi(tf, n, lo, s) => format!("{} RSI{n} {lo}/{} {}", tfn(tf), 100.0 - lo, if s > 0 { format!("SMA{s}") } else { "추세 없음".into() }),
        C::Div(tf, p, lb, rn) => format!("{} 스윙{p} 거리{lb} RSI{rn}", tfn(tf)), C::Sw(tf, n) | C::Ob(tf, n) => format!("{} N{n}", tfn(tf)),
        C::Fvg(tf, g) => format!("{} 갭≥{g}ATR", tfn(tf)), C::Ema(n) => format!("EMA {n}"), C::Smma(n) => format!("SMMA {n}"), C::Vwma(n) => format!("VWMA {n}"),
        C::Bb(n, k) => format!("BB {n}·{k}σ"), C::Smad(n) => format!("일봉 SMA {n}"),
    }
}
fn tf_of(c: C) -> usize { match c { C::Cci(t, ..) | C::Rsi(t, ..) | C::Div(t, ..) | C::Sw(t, _) | C::Ob(t, _) | C::Fvg(t, _) => t, _ => 5 } }
/// 예열(분) -- 서버 계산(스윙·일봉 SMA)은 0
fn warm(c: C) -> usize {
    match c {
        C::Cci(tf, n, _) => tf * 2 * n, C::Rsi(tf, n, _, s) => tf * ((4 * n).max(s) + 50), C::Div(tf, ..) => tf * 100, C::Ob(tf, n) => tf * 2 * n, C::Fvg(tf, _) => tf * 20,
        C::Ema(n) | C::Smma(n) | C::Vwma(n) | C::Bb(n, _) => 5 * n, _ => 0,
    }
}
/// 슬롯(이름 · 방향 고르나 · 가족 A · 기본값 · 격자)
pub(crate) struct Slot { pub name: &'static str, pub signed: bool, pub fam_a: bool, pub def: C, pub grid: Vec<C> }
pub(crate) fn slots() -> Vec<Slot> {
    let mut v = vec![];
    let mut add = |name, signed, fam_a, def, g: Vec<C>| v.push(Slot { name, signed, fam_a, def, grid: g.into_iter().filter(|&c| warm(c) <= WARM_MIN).collect() });
    let w = [24usize, 48, 72, 144];
    add("orb_s", true, true, C::Orb(30, 72), [15usize, 20, 30, 45].iter().flat_map(|&l| w.iter().map(move |&w| C::Orb(l, w))).collect());
    add("orb_l", true, true, C::Orb(60, 72), [60usize, 90, 120].iter().flat_map(|&l| w.iter().map(move |&w| C::Orb(l, w))).collect());
    let mut g = vec![];
    for tf in [15, 30, 60, 120, 240] { for n in [10, 14, 20, 30, 50] { for th in [50.0, 100.0, 150.0, 200.0] { g.push(C::Cci(tf, n, th)) } } }
    add("cci", true, true, C::Cci(60, 20, 100.0), g);
    let mut g = vec![];
    for tf in [5, 15, 30, 60] { for n in [2, 3, 4, 5] { for lo in [5.0, 10.0, 15.0, 20.0, 25.0, 30.0] { for s in [0, 50, 100, 200] { g.push(C::Rsi(tf, n, lo, s)) } } } }
    add("rsi2", true, true, C::Rsi(15, 2, 10.0, 200), g);
    let mut g = vec![];
    for tf in [5, 15, 30, 60] { for p in [3, 5, 8] { for lb in [30, 60, 120] { for rn in [7, 14, 21] { g.push(C::Div(tf, p, lb, rn)) } } } }
    add("rdiv", true, true, C::Div(15, 5, 60, 14), g);
    let ns = [10usize, 20, 30, 50, 100];
    add("sw_h", true, true, C::Sw(60, 50), [60usize, 120, 240].iter().flat_map(|&tf| ns.iter().map(move |&n| C::Sw(tf, n))).collect());
    add("sw_l", true, true, C::Sw(30, 50), [15usize, 30].iter().flat_map(|&tf| ns.iter().map(move |&n| C::Sw(tf, n))).collect());
    add("ob", false, true, C::Ob(15, 50), [15usize, 30, 60].iter().flat_map(|&tf| ns.iter().map(move |&n| C::Ob(tf, n))).collect());
    add("ob5", false, true, C::Ob(5, 50), ns.iter().map(|&n| C::Ob(5, n)).collect());
    add("fvg", false, true, C::Fvg(15, 0.0), [5usize, 15, 30, 60].iter().flat_map(|&tf| [0.0, 0.1, 0.25, 0.5].into_iter().map(move |g| C::Fvg(tf, g))).collect());
    add("ema_f", false, false, C::Ema(5), [3, 5, 8, 10, 13].map(C::Ema).to_vec());
    add("ema_s", false, false, C::Ema(20), [15, 20, 26, 34, 50, 89].map(C::Ema).to_vec());
    add("smma_f", false, false, C::Smma(21), [10, 14, 21, 30].map(C::Smma).to_vec());
    add("smma_s", false, false, C::Smma(50), [40, 50, 75, 100].map(C::Smma).to_vec());
    add("vwma", false, false, C::Vwma(100), [20, 50, 100, 150, 200].map(C::Vwma).to_vec());
    add("bb", false, false, C::Bb(20, 2.0), [10usize, 20, 30, 50].iter().flat_map(|&n| [1.5, 2.0, 2.5, 3.0].into_iter().map(move |k| C::Bb(n, k))).collect());
    add("sma_d", false, false, C::Smad(50), [20, 30, 50, 100].map(C::Smad).to_vec());
    v
}

// ── 사건 ─────────────────────────────────────────────────────────────────────
/// (알려진 시각 ms · 주장 쪽 먼저 · 반대 쪽 먼저(존 = NaN))
type E3 = (i64, f64, f64);
// 12-09 지표 타점 연구(zzentry ind): 결과로 거르기 전 신호(알려진 시각 · 방향 · 존 아래·위)를 같은 gen 에서 받아 간다
// ponytail: 신호 수집은 thread_local 통 -- gen 서명을 안 바꾸려고. gen 을 여러 곳에서 고치게 되면 반환값으로 올릴 것.
thread_local! { static SIG: std::cell::RefCell<Option<Vec<(i64, i8, f64, f64)>>> = const { std::cell::RefCell::new(None) }; }
fn sig(t: i64, d: i8, zb: f64, zt: f64) { SIG.with(|s| if let Some(v) = s.borrow_mut().as_mut() { v.push((t, d, zb, zt)) }) }
pub(crate) fn signals(c: C, bs: &HashMap<usize, B>) -> Vec<(i64, i8, f64, f64)> {
    SIG.with(|s| *s.borrow_mut() = Some(vec![]));
    gen(c, bs, false, &mut Rng(1));
    SIG.with(|s| s.borrow_mut().take().unwrap())
}
fn lvx(a: &[f64], i: usize, lv: f64) -> i8 { if a[i - 1] <= lv && a[i] > lv { 1 } else if a[i - 1] >= lv && a[i] < lv { -1 } else { 0 } }
fn sma(c: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; c.len()];
    let mut s = 0.0;
    for i in 0..c.len() { s += c[i]; if i >= n { s -= c[i - n] } if i + 1 >= n { out[i] = s / n as f64 } }
    out
}
/// ctl = 대조 사건(앞 검정과 같은 종류 · 고른 tf·매개변수에 맞춤)
fn gen(c: C, bs: &HashMap<usize, B>, ctl: bool, rng: &mut Rng) -> Vec<E3> {
    let b = &bs[&tf_of(c)];
    let n = b.c.len();
    let tk = |i: usize| b.t[i] + b.ms;
    let mut out: Vec<E3> = vec![];
    let push = |out: &mut Vec<E3>, i: usize, d: i8, k: f64| {
        if d == 0 || i < WARM || i + 1 >= n || !(b.atr[i] > 0.0) { return }
        sig(tk(i), d, f64::NAN, f64::NAN);
        if let (Some(a), Some(z)) = (race(b, i, d, k), race(b, i, -d, k)) { out.push((tk(i), a, z)) }
    };
    let mom = |i: usize| sgn(b.c[i] - b.c[i - 20]);
    match c {
        C::Orb(l, w) => {
            let idx: HashMap<i64, usize> = b.t.iter().enumerate().map(|(i, &t)| (t, i)).collect();
            for day in b.t[0].div_euclid(DAY)..=b.t[n - 1].div_euclid(DAY) {
                if !(1..=5).contains(&(day + 4).rem_euclid(7)) { continue }
                let starts: Vec<i64> = if ctl { (0..24).filter(|h| ![23, 0, 13, 14].contains(h)).map(|h| day * DAY + h * 3_600_000).collect() } else { vec![et_ms(day, 9, 30)] };
                for s0 in starts {
                    let Some(&i0) = idx.get(&s0) else { continue };
                    let m = l / 5;
                    if i0 < WARM || i0 + m + 1 >= n { continue }
                    let (mut hi, mut lo) = (f64::MIN, f64::MAX);
                    for j in i0..i0 + m { hi = hi.max(b.h[j]); lo = lo.min(b.l[j]) }
                    let wd = hi - lo;
                    if !(wd > 0.0) { continue }
                    let Some(j) = (i0 + m..(i0 + m + w).min(n)).find(|&j| b.c[j] > hi || b.c[j] < lo) else { continue };
                    let d = if b.c[j] > hi { 1 } else { -1 };
                    if !ctl { sig(tk(j), d as i8, f64::NAN, f64::NAN) }
                    let r = b.c[j];
                    for q in j + 1..=(j + 72).min(n - 1) { // 결판만 → 반대 = 1 − 주장
                        let good = (d == 1 && b.h[q] >= r + wd) || (d == -1 && b.l[q] <= r - wd);
                        let bad = (d == 1 && b.l[q] <= r - wd) || (d == -1 && b.h[q] >= r + wd);
                        if bad { out.push((tk(j), 0.0, 1.0)); break }
                        if good { out.push((tk(j), 1.0, 0.0)); break }
                    }
                }
            }
        }
        C::Cci(_, p, th) => {
            let tp: Vec<f64> = (0..n).map(|i| (b.h[i] + b.l[i] + b.c[i]) / 3.0).collect();
            let s = sma(&tp, p);
            let cci: Vec<f64> = (0..n).map(|i| {
                if i + 1 < p { return f64::NAN }
                let a = tp[i + 1 - p..=i].iter().map(|v| (v - s[i]).abs()).sum::<f64>() / p as f64;
                if a > 0.0 { (tp[i] - s[i]) / (0.015 * a) } else { f64::NAN }
            }).collect();
            for i in WARM.max(2 * p)..n {
                let d = if ctl { mom(i) } else if lvx(&cci, i, th) == 1 { 1 } else if lvx(&cci, i, -th) == -1 { -1 } else { 0 };
                push(&mut out, i, d, 1.0);
            }
        }
        C::Rsi(_, rn, lo, sm) => {
            let r = rsi(&b.c, rn);
            let s = if sm > 0 { sma(&b.c, sm) } else { vec![f64::NAN; n] };
            for i in WARM..n {
                let tr = if sm > 0 { sgn(b.c[i] - s[i]) } else { 0 };
                let d = if ctl {
                    if i % 4 == 0 && (30.0..=70.0).contains(&r[i]) { if sm > 0 { tr } else { -mom(i) } } else { 0 }
                } else if sm > 0 {
                    if tr == 1 && lvx(&r, i, lo) == -1 { 1 } else if tr == -1 && lvx(&r, i, 100.0 - lo) == 1 { -1 } else { 0 }
                } else if lvx(&r, i, lo) == -1 { 1 } else if lvx(&r, i, 100.0 - lo) == 1 { -1 } else { 0 };
                push(&mut out, i, d, 1.0);
            }
        }
        C::Div(_, pv, lb, rn) => {
            let r = rsi(&b.c, rn);
            for hi in [true, false] {
                let x = if hi { &b.h } else { &b.l };
                let sg = if hi { 1.0 } else { -1.0 };
                let mut q: Option<usize> = None;
                let mut p = pv;
                while p + pv < n {
                    if (p - pv..=p + pv).all(|j| sg * (x[j] - x[p]) <= 0.0) {
                        if let Some(q) = q.filter(|&q| p >= 100 && p - q <= lb && r[p].is_finite() && r[q].is_finite() && sg * (x[p] - x[q]) > 0.0) {
                            let dv = sg * (r[p] - r[q]);
                            if (!ctl && dv < 0.0) || (ctl && dv > 0.0) { push(&mut out, p + pv, -sg as i8, 1.0) }
                        }
                        q = Some(p);
                    }
                    p += 1;
                }
            }
        }
        C::Sw(_, nn) => {
            if ctl { for i in WARM..n { push(&mut out, i, mom(i), 2.0) } } else { for (t, d, _, _) in structure(b, nn) { push(&mut out, t, d, 2.0) } }
        }
        C::Ob(_, _) | C::Fvg(_, _) => {
            let zs: Vec<(usize, i8, f64, f64)> = match c {
                C::Ob(_, nn) => structure(b, nn),
                C::Fvg(_, g) => fvgs(b).into_iter().filter(|z| z.0 < n && z.3 - z.2 >= g * b.atr[z.0]).collect(),
                _ => unreachable!(),
            };
            for (t, d, zb, zt) in zs {
                if t < WARM || t + 1 >= n { continue }
                let (zb, zt) = if ctl { // 존을 높이만큼 위/아래로 옮긴 띠(같은 쪽 조건)
                    let hg = zt - zb;
                    let sh = if rng.next(2) == 0 { -hg } else { hg };
                    let (b2, t2) = (zb + sh, zt + sh);
                    if !(hg > 0.0 && ((d == 1 && t2 < b.c[t]) || (d == -1 && b2 > b.c[t]))) { continue }
                    (b2, t2)
                } else { (zb, zt) };
                if !ctl { sig(tk(t), d, zb, zt) }
                if let Some(y) = hold(b, t, d, zb, zt) { out.push((tk(t), y, f64::NAN)) }
            }
        }
        _ => { // 선(5분)
            let ln: Vec<f64> = match c {
                C::Ema(p) => ema(&b.c, p, false), C::Smma(p) => ema(&b.c, p, true),
                C::Vwma(p) => { let (mut a, mut v) = (0.0, 0.0); (0..n).map(|i| { a += b.c[i] * b.v[i]; v += b.v[i]; if i >= p { a -= b.c[i - p] * b.v[i - p]; v -= b.v[i - p] } if i + 1 >= p && v > 0.0 { a / v } else { f64::NAN } }).collect() }
                C::Smad(p) => {
                    let mut dc: BTreeMap<i64, f64> = BTreeMap::new();
                    for i in 0..n { dc.insert(b.t[i].div_euclid(DAY), b.c[i]); }
                    let dv: Vec<(i64, f64)> = dc.into_iter().collect();
                    let m: HashMap<i64, f64> = (p..dv.len()).map(|j| (dv[j].0, dv[j - p..j].iter().map(|x| x.1).sum::<f64>() / p as f64)).collect();
                    (0..n).map(|i| m.get(&b.t[i].div_euclid(DAY)).copied().unwrap_or(f64::NAN)).collect()
                }
                _ => vec![],
            };
            let (mut up, mut dn) = (vec![f64::NAN; n], vec![f64::NAN; n]);
            if let C::Bb(p, k) = c {
                let m = sma(&b.c, p);
                let (mut s2, mut s1) = (0.0, 0.0);
                for i in 0..n {
                    s1 += b.c[i]; s2 += b.c[i] * b.c[i];
                    if i >= p { s1 -= b.c[i - p]; s2 -= b.c[i - p] * b.c[i - p] }
                    if i + 1 >= p { let sd = (s2 / p as f64 - (s1 / p as f64).powi(2)).max(0.0).sqrt(); up[i] = m[i] + k * sd; dn[i] = m[i] - k * sd }
                }
            }
            let bb = matches!(c, C::Bb(..));
            for i in WARM..n {
                let d = if ctl { if i % 4 == 0 { if bb { -mom(i) } else { mom(i) } } else { 0 } }
                    else if bb { if cross(&b.c, &up, i) == 1 { -1 } else if cross(&b.c, &dn, i) == -1 { 1 } else { 0 } }
                    else if ln[i].is_finite() && ln[i - 1].is_finite() { cross(&b.c, &ln, i) } else { 0 };
                push(&mut out, i, d, 1.0);
            }
        }
    }
    out
}

// ── 구간 ─────────────────────────────────────────────────────────────────────
struct Win { s0: i64, s1: i64, t0: i64, mid: i64, t1: i64 }
impl Win {
    /// 0 고르기 · 1 시험 앞 반 · 2 시험 뒤 반
    fn of(&self, t: i64) -> Option<usize> {
        if t >= self.s0 && t < self.s1 { Some(0) } else if t >= self.t0 && t < self.mid { Some(1) } else if t >= self.mid && t < self.t1 { Some(2) } else { None }
    }
}
fn dc(y: i32, m: u32, d: u32) -> i64 { rtbase::days_from_civil(y as i64, m as i64, d as i64) * DAY }
fn win(sym: &str) -> Win {
    // CT_ETF: 고르기 시작 = 현물 ETF 거래 시작일(docs/prereg/etf_period_retest_20261209.md)
    let etf = std::env::var("CT_ETF").is_ok();
    let (s0, t0) = match sym { "ETHUSDT" if etf => (dc(2024, 7, 23), dc(2026, 6, 1)), "BTCUSDT" if etf => (dc(2024, 1, 11), dc(2026, 6, 1)),
                               "ETHUSDT" | "BTCUSDT" => (dc(2024, 1, 1), dc(2026, 6, 1)), "SOXLUSDT" => (dc(2026, 5, 15), dc(2026, 9, 1)), _ => (dc(2026, 4, 7), dc(2026, 9, 1)) };
    let t1 = crate::zzentry::t_end();
    Win { s0, s1: t0, t0, mid: (t0 / DAY + t1 / DAY) / 2 * DAY, t1 }
}

/// 한 경로(실제 또는 위약)의 모든 설정 사건 -- 설정 병렬
fn all_events(k: &K, cs: &[C]) -> Vec<Vec<E3>> {
    let bs: HashMap<usize, B> = TFS.iter().map(|&m| (m, bars(k, m))).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut res: Vec<Vec<E3>> = vec![vec![]; cs.len()];
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..12).map(|_| sc.spawn(|| {
            let mut v = vec![];
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= cs.len() { break v }
                v.push((i, gen(cs[i], &bs, false, &mut Rng(7 + i as u64))));
            }
        })).collect();
        for h in hs { for (i, e) in h.join().unwrap() { res[i] = e } }
    });
    res
}

struct Pick { slot: &'static str, fam_a: bool, c: C, s: i8, nsel: usize, z: f64, def_diff: f64, def_n: usize,
              n: usize, r: f64, p1: f64, diff: f64, lo: f64, p: f64, prev: f64, cn: usize, d2: f64, lo2: f64, h1: f64, h2: f64, holm: bool, verdict: &'static str }

fn asset(dir: &str, sym: &str, rep: &mut String, par: &mut String) {
    let w = win(sym);
    let path = if matches!(sym, "ETHUSDT" | "BTCUSDT") { format!("{dir}/m1l_{sym}.txt") } else { format!("{dir}/m1_{sym}.txt") };
    let k = load_file(&path, w.s0 - 30 * DAY, w.t1); // 앞 30일 = 예열
    let sl = slots();
    let cs: Vec<C> = sl.iter().flat_map(|s| s.grid.iter().copied()).collect();
    let real = all_events(&k, &cs);
    // 위약: 설정 × 구간(0·1·2) × (주장 합, 반대 합, 수) -- 경로별
    let mut pl: Vec<Vec<[[f64; 3]; 3]>> = vec![];
    for dr in 0..NPL {
        let kk = placebo(&k, 0xC0FFEE + 7919 * dr as u64);
        let ev = all_events(&kk, &cs);
        pl.push(ev.iter().map(|e| { let mut a = [[0.0; 3]; 3]; for &(t, y, z) in e { if let Some(j) = w.of(t) { a[j][0] += y; a[j][1] += z; a[j][2] += 1.0 } } a }).collect());
        eprintln!("{sym} 위약 {}/{NPL}", dr + 1);
    }
    let ysel = |e: &E3, s: i8| if s > 0 { e.1 } else { e.2 };
    let p1rate = |ci: usize, s: i8, js: &[usize]| -> Vec<f64> {
        pl.iter().map(|p| { let (mut a, mut n) = (0.0, 0.0); for &j in js { a += if s > 0 { p[ci][j][0] } else { p[ci][j][1] }; n += p[ci][j][2] } a / n }).filter(|x| x.is_finite()).collect()
    };
    let mut picks: Vec<Pick> = vec![];
    let mut rng = Rng(0xD1CE);
    let mut off = 0;
    for s in &sl {
        // 고르기
        let mut best: Option<(usize, i8, f64, usize)> = None;
        for (gi, _) in s.grid.iter().enumerate() {
            let ci = off + gi;
            for sg in if s.signed { vec![1i8, -1] } else { vec![1] } {
                let mut days: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
                for e in &real[ci] { if w.of(e.0) == Some(0) { let x = days.entry(e.0 / DAY).or_default(); x.0 += ysel(e, sg); x.1 += 1.0 } }
                let nn: f64 = days.values().map(|x| x.1).sum();
                if nn < 50.0 { continue }
                let r = days.values().map(|x| x.0).sum::<f64>() / nn;
                let cv = days.values().map(|x| (x.0 - r * x.1).powi(2)).sum::<f64>() / (nn * nn);
                let pk = p1rate(ci, sg, &[0]);
                let p1 = mean(&pk);
                let pv = pk.iter().map(|x| (x - p1).powi(2)).sum::<f64>() / (pk.len().max(2) - 1) as f64;
                let z = (r - p1) / (cv + pv / pk.len().max(1) as f64).sqrt();
                if z.is_finite() && best.is_none_or(|b| z > b.2) { best = Some((gi, sg, z, nn as usize)) }
            }
        }
        // 기본값 시험 성적(보조)
        let dgi = s.grid.iter().position(|&c| c == s.def);
        let (def_diff, def_n) = dgi.map(|gi| {
            let ys: Vec<f64> = real[off + gi].iter().filter(|e| matches!(w.of(e.0), Some(1 | 2))).map(|e| e.1).collect();
            (mean(&ys) - mean(&p1rate(off + gi, 1, &[1, 2])), ys.len())
        }).unwrap_or((f64::NAN, 0));
        let Some((gi, sg, z, nsel)) = best else {
            picks.push(Pick { slot: s.name, fam_a: s.fam_a, c: s.def, s: 1, nsel: 0, z: f64::NAN, def_diff, def_n, n: 0, r: f64::NAN, p1: f64::NAN, diff: f64::NAN, lo: f64::NAN, p: 1.0, prev: 1.0, cn: 0, d2: f64::NAN, lo2: f64::NAN, h1: f64::NAN, h2: f64::NAN, holm: false, verdict: "고를 설정 없음" });
            off += s.grid.len(); continue
        };
        let ci = off + gi;
        let c = s.grid[gi];
        off += s.grid.len();
        // 시험 1회
        let r: Vec<(i64, f64)> = real[ci].iter().filter(|e| matches!(w.of(e.0), Some(1 | 2))).map(|e| (e.0 / DAY, ysel(e, sg))).filter(|x| x.1.is_finite()).collect();
        let bs: HashMap<usize, B> = TFS.iter().map(|&m| (m, bars(&k, m))).collect();
        let cv: Vec<(i64, f64)> = gen(c, &bs, true, &mut Rng(0xBEEF)).iter().filter(|e| matches!(w.of(e.0), Some(1 | 2))).map(|e| (e.0 / DAY, ysel(e, sg))).filter(|x| x.1.is_finite()).collect();
        let pk = p1rate(ci, sg, &[1, 2]);
        let p1 = mean(&pk);
        let p1v = pk.iter().map(|x| (x - p1).powi(2)).sum::<f64>() / (pk.len().max(2) - 1) as f64;
        let rr = mean(&r.iter().map(|x| x.1).collect::<Vec<_>>());
        let mut days: BTreeMap<i64, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
        for &(d, y) in &r { days.entry(d).or_default().0.push(y) }
        for &(d, y) in &cv { days.entry(d).or_default().1.push(y) }
        let dk: Vec<&(Vec<f64>, Vec<f64>)> = days.values().collect();
        let rd: Vec<&(Vec<f64>, Vec<f64>)> = dk.iter().copied().filter(|x| !x.0.is_empty()).collect();
        let (mut bs1, mut bs2) = (vec![], vec![]);
        for _ in 0..NB {
            if rd.is_empty() { break }
            let (mut s1, mut n1) = (0.0, 0.0);
            for _ in 0..rd.len() { let x = rd[rng.next(rd.len())]; s1 += x.0.iter().sum::<f64>(); n1 += x.0.len() as f64 }
            if n1 > 0.0 { bs1.push(s1 / n1) }
            let (mut a1, mut m1, mut a2, mut m2) = (0.0, 0.0, 0.0, 0.0);
            for _ in 0..dk.len() { let x = dk[rng.next(dk.len())]; a1 += x.0.iter().sum::<f64>(); m1 += x.0.len() as f64; a2 += x.1.iter().sum::<f64>(); m2 += x.1.len() as f64 }
            if m1 > 0.0 && m2 > 0.0 { bs2.push(a1 / m1 - a2 / m2) }
        }
        let bm = mean(&bs1);
        let se = (bs1.iter().map(|x| (x - bm).powi(2)).sum::<f64>() / (bs1.len().max(2) - 1) as f64 + p1v / pk.len().max(1) as f64).sqrt();
        let diff = rr - p1;
        let (p, prev) = if se > 0.0 { (1.0 - phi(diff / se), phi(diff / se)) } else { (1.0, 1.0) };
        let cm = mean(&cv.iter().map(|x| x.1).collect::<Vec<_>>());
        let lo2 = if bs2.len() > 10 { qtile(&mut bs2, 0.10) } else { f64::NAN };
        let half = |h: usize| { let ys: Vec<f64> = r.iter().filter(|x| w.of(x.0 * DAY) == Some(h)).map(|x| x.1).collect(); mean(&ys) - mean(&p1rate(ci, sg, &[h])) };
        picks.push(Pick { slot: s.name, fam_a: s.fam_a, c, s: sg, nsel, z, def_diff, def_n, n: r.len(), r: rr, p1, diff, lo: diff - 1.2816 * se, p, prev, cn: cv.len(), d2: rr - cm, lo2, h1: half(1), h2: half(2), holm: false, verdict: "" });
    }
    for fam in [true, false] {
        let mut ix: Vec<usize> = (0..picks.len()).filter(|&i| picks[i].fam_a == fam && picks[i].n > 0).collect();
        ix.sort_by(|&a, &b| picks[a].p.partial_cmp(&picks[b].p).unwrap());
        let m = ix.len();
        for (j, &i) in ix.iter().enumerate() { if picks[i].p <= 0.10 / (m - j) as f64 { picks[i].holm = true } else { break } }
        for &i in &ix {
            let o = &mut picks[i];
            let halves = o.h1 > 0.0 && o.h2 > 0.0;
            o.verdict = if o.holm && o.lo > 0.0 && o.lo2 > 0.0 && halves { "**엄격 통과**" }
                else if o.prev <= 0.10 / m as f64 && o.h1 < 0.0 && o.h2 < 0.0 { "**거꾸로**" }
                else if o.diff > 0.0 && o.d2 > 0.0 && halves && o.n >= 20 { "통과 후보" } else { "불통과" };
        }
    }
    let ds = |t: i64| { let (y, m, d) = rtbase::civil_from_days(t / DAY); format!("{y}-{m:02}-{d:02}") };
    writeln!(rep, "\n## {sym}\n\n고르기 {}~{} · 시험 {}~{} · 설정 {}개(방향 포함 {})\n", ds(w.s0), ds(w.s1 - DAY), ds(w.t0), ds(w.t1 - DAY), cs.len(),
             sl.iter().map(|s| s.grid.len() * if s.signed { 2 } else { 1 }).sum::<usize>()).unwrap();
    writeln!(rep, "| 슬롯 | 고른 설정 | 방향 | 고르기 건수 · z | 시험 건수 | 실제 | P1 | 실제−P1 (하한) | p | 대조(건수) 실제−대조 (하한) | 앞 반 · 뒤 반 | 기본값 시험 실제−P1 | 판정 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
    let pc = |x: f64| format!("{:.1}%", 100.0 * x);
    let pp = |x: f64| format!("{:+.1}", 100.0 * x);
    for o in &picks {
        writeln!(rep, "| {} | {} | {} | {} · {:.2} | {} | {} | {} | {} ({}) | {:.3} | ({}) {} ({}) | {} · {} | {} ({}건) | {} |", o.slot, label(o.c), if o.s > 0 { "따르기" } else { "거스르기" }, o.nsel, o.z, o.n, pc(o.r), pc(o.p1),
                 pp(o.diff), pp(o.lo), o.p, o.cn, pp(o.d2), pp(o.lo2), pp(o.h1), pp(o.h2), pp(o.def_diff), o.def_n, o.verdict).unwrap();
        writeln!(par, "{} {} {:?} {} {}", sym, o.slot, o.c, o.s, if o.verdict.contains("엄격") { "strict" } else if o.verdict == "통과 후보" { "cand" } else if o.verdict.contains("거꾸로") { "rev" } else { "fail" }).unwrap();
    }
}

fn kbuild(dir: &str, sym: &str) {
    let mut files: Vec<String> = std::fs::read_dir(format!("{dir}/kl/{sym}")).unwrap().filter_map(|e| e.ok()).map(|e| e.path().to_string_lossy().into_owned()).filter(|p| p.ends_with(".zip")).collect();
    files.sort();
    let mut all: BTreeMap<i64, String> = BTreeMap::new();
    for f in &files {
        let mut ch = std::process::Command::new("unzip").args(["-p", f]).stdout(std::process::Stdio::piped()).spawn().expect("unzip");
        for line in BufReader::new(ch.stdout.take().unwrap()).lines() {
            let line = line.unwrap();
            if !line.as_bytes().first().is_some_and(u8::is_ascii_digit) { continue }
            let x: Vec<&str> = line.split(',').collect();
            all.insert(x[0].parse().unwrap(), format!("{} {} {} {} {}", x[1], x[2], x[3], x[4], x[5]));
        }
        ch.wait().unwrap();
    }
    let mut s = String::new();
    for (t, v) in &all { writeln!(s, "{t} {v}").unwrap() }
    std::fs::write(format!("{dir}/m1l_{sym}.txt"), s).unwrap();
    eprintln!("{sym}: 1분 {} · 파일 {}", all.len(), files.len());
}

pub fn run(a: &[String]) {
    match a.first().map(String::as_str) {
        Some("kbuild") => return kbuild(&a[1], &a[2]),
        Some("run") => {}
        Some("sigdump") => return sigdump(&a[1], &a[2]),
        _ => { eprintln!("chartune kbuild <폴더> <심볼> | chartune run <폴더> [심볼…] | chartune sigdump <폴더> <params>"); return }
    }
    let dir = &a[1];
    let syms: Vec<&str> = if a.len() > 2 { a[2..].iter().map(String::as_str).collect() } else { vec!["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"] };
    let mut rep = String::from("# 차트 «지표» 칩 자산별 튜닝 → 시험 1회 (사전등록 c15fd8e8)\n\n측정 = 앞 검정과 같음(1 ATR 먼저 · 스윙 2 ATR · ORB 범위 폭 · 존 버팀) · P1 = 1분 부호 뒤집기 20벌 · 날 재표집 2000 · 단위 %p\n");
    let mut par = String::new();
    for sym in syms { asset(dir, sym, &mut rep, &mut par); eprintln!("{sym} 끝") }
    std::fs::write(format!("{dir}/chartune.md"), &rep).unwrap();
    std::fs::write(format!("{dir}/chartune_params.txt"), &par).unwrap();
    println!("{rep}");
}

/// MFE 재채점용(docs/prereg/mfe_rescore_session_20261209.md): 튜닝 설정(params 줄 = 심볼 슬롯 설정 부호 …)의 신호를 ZZ_MFE_DUMP 로 내보냄
fn sigdump(dir: &str, params: &str) {
    use crate::zzentry::{mark, mcell, mcell_off, mflush};
    let sl = slots();
    // params = "default": 슬롯 기본 설정 × 5종목 · 부호 +1 (docs/prereg/mfe_rescore_all_20261209.md chartd)
    let txt = if params == "default" {
        ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"].iter().flat_map(|sym| sl.iter().map(move |s| format!("{sym} d_{} {:?} 1", s.name, s.def)).chain([format!("{sym} d_cci15 {:?} 1", C::Cci(15, 20, 100.0))])).collect::<Vec<_>>().join("\n")
    } else { std::fs::read_to_string(params).unwrap() };
    for l in txt.lines() {
        let (sym, rest) = l.split_once(' ').unwrap();
        let (slot, rest) = rest.split_once(' ').unwrap();
        let (cfg, rest) = rest.split_at(rest.find(')').unwrap() + 1);
        let sg: f64 = rest.split_whitespace().next().unwrap().parse().unwrap();
        let c = sl.iter().flat_map(|s| s.grid.iter().copied().chain([s.def])).find(|c| format!("{c:?}") == cfg).unwrap_or_else(|| panic!("설정 {cfg}"));
        let w = win(sym);
        let f = if std::path::Path::new(&format!("{dir}/m1l_{sym}.txt")).exists() { format!("{dir}/m1l_{sym}.txt") } else { format!("{dir}/m1_{sym}.txt") };
        let k = load_file(&f, w.s0 - 30 * DAY, w.t1);
        let bs: HashMap<usize, B> = TFS.iter().map(|&m| (m, bars(&k, m))).collect();
        mcell(sym, &format!("chart:{slot}"));
        for (t, d, ..) in signals(c, &bs) { if t >= w.s0 { mark(t, d as f64 * sg, f64::NAN) } }
        mcell_off();
        eprintln!("{sym} {slot} 끝");
    }
    mflush();
}

pub fn selftest() {
    // 예열 한도: 4h CCI n50(24000분) 빠짐 · 15m RSI SMA200(3750분) 남음
    let sl = slots();
    let g = |n: &str| sl.iter().find(|s| s.name == n).unwrap().grid.clone();
    assert!(!g("cci").contains(&C::Cci(240, 50, 100.0)) && g("rsi2").contains(&C::Rsi(15, 2, 10.0, 200)));
    for s in &sl { assert!(s.grid.contains(&s.def), "{} 기본값이 격자에 없음", s.name) }
    let w = win("QQQUSDT");
    assert_eq!(w.of(dc(2026, 8, 31)), Some(0));
    assert_eq!(w.of(dc(2026, 9, 1)), Some(1));
    assert_eq!(w.of(dc(2026, 12, 7)), None);
    assert_eq!(sma(&[1.0, 2.0, 3.0], 2)[2], 2.5);
    eprintln!("chartune selftest OK");
}
