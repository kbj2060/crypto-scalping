//! 조건부 기저율 띠 (docs/prereg/conditional_baserate_band_20261213.md)
//!   rtresearch baserate <m1t 폴더> <metrics 폴더>   → 표 출력 · <m1t 폴더>/baserate.md
//! 결정 τ = 15분 정각 · 피쳐 = τ 직전 분까지 · 라벨 = τ 직전 종가 → τ+h 직전 종가 로그수익.
//! B0 = σ̂_h × 학습 z 분위 · B1 = σ̂_h × 같은 상황 칸 z 분위(200건 미만·칸 없음 = B0).
use crate::mfex::{asof, metrics, M};
use crate::Rng;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
const MIN: i64 = 60_000;
const DAY: i64 = 86_400_000;
const STEP: i64 = 15 * MIN;
const HS: [usize; 3] = [15, 60, 240];
const QS: [f64; 3] = [0.1, 0.5, 0.9];
const MINCELL: usize = 200;
fn day0(y: i64, m: i64, d: i64) -> i64 { rtbase::days_from_civil(y, m, d) * DAY }
fn is_stock(s: &str) -> bool { !matches!(s, "ETHUSDT" | "BTCUSDT") }
/// [학습 시작, 보조 시작, 시험 시작, 끝) -- 주식은 보조 없음(보조 시작 = 시험 시작)
fn bounds(sym: &str) -> [i64; 4] {
    let (t0, end) = (crate::zzentry::t0_of(sym), day0(2026, 12, 7));
    if is_stock(sym) { [t0, day0(2026, 9, 1), day0(2026, 9, 1), end] } else { [t0, day0(2026, 1, 1), day0(2026, 6, 1), end] }
}
fn pinball(q: f64, u: f64) -> f64 { u * (q - if u < 0.0 { 1.0 } else { 0.0 }) }
/// 정렬된 표본의 분위(chartind::qtile 과 같은 반올림 색인)
fn qs(v: &mut [f64]) -> [f64; 3] { v.sort_by(f64::total_cmp); QS.map(|p| v[((v.len() - 1) as f64 * p).round() as usize]) }

#[derive(Clone)]
struct P { t: i64, split: u8, ok: [bool; 3], r: [f64; 3], sig: [f64; 3], parts: [u8; 4], has: bool }
impl P { fn cell(&self) -> Option<u16> { self.has.then(|| self.parts[0] as u16 * 24 + self.parts[1] as u16 * 8 + self.parts[2] as u16 * 2 + self.parts[3] as u16) } }

fn build(m: &M, oi: &[(i64, f64)], sym: &str) -> Vec<P> {
    let n = m.n();
    let b = bounds(sym);
    let mut cs = vec![0.0; n + 1]; // cs[i+1] = 분 1..=i 의 로그수익 제곱 합
    for i in 1..n { let r = (m.c[i] / m.c[i - 1]).ln(); cs[i + 1] = cs[i] + if r.is_finite() { r * r } else { 0.0 } }
    let rv = |a: usize, b: usize| (cs[b + 1] - cs[a] + 1e-12).ln(); // 분 a..=b 수익 제곱 합의 로그
    let (mut ps, mut xs, mut ys, mut tr) = (vec![], vec![], vec![], vec![]);
    let mut t = b[0].div_euclid(STEP) * STEP + if b[0].rem_euclid(STEP) == 0 { 0 } else { STEP };
    while t < b[3] {
        let tt = t;
        t += STEP;
        let Some(i) = m.at(tt) else { continue };
        if i < 1440 || !m.real[i] || !m.c[i - 1440].is_finite() { continue }
        let split = if tt < b[1] { 0 } else if tt < b[2] { 1 } else { 2 };
        let send = b[split as usize + 1];
        let ok = HS.map(|h| tt + h as i64 * MIN <= send && i + h < n);
        let r = HS.map(|h| if i + h < n { (m.c[i + h] / m.c[i]).ln() } else { f64::NAN });
        xs.push(vec![rv(i - 14, i), rv(i - 59, i), rv(i - 239, i), rv(i - 1439, i)]);
        ys.push(HS.map(|h| if i + h < n { rv(i + 1, i + h) } else { f64::NAN }));
        let (hi, lo) = (i - 1439..=i).fold((f64::MIN, f64::MAX), |a, k| (a.0.max(m.h[k]), a.1.min(m.l[k])));
        let pos = if hi > lo { (m.c[i] - lo) / (hi - lo) } else { 0.5 };
        let r1 = (m.c[i] / m.c[i - 60]).ln();
        let (o1, o0) = (asof(oi, tt, 15 * MIN), asof(oi, tt - 60 * MIN, 15 * MIN));
        let delta: f64 = (i - 59..=i).map(|k| 2.0 * m.tb[k] - m.v[k]).sum();
        let (s3, has) = match (o1, o0) { (Some(a), Some(z)) => ((r1 < 0.0) as u8 * 2 + !(a > z) as u8, true), _ => (0, false) };
        tr.push((m.c[i] / m.c[i - 240]).ln());
        ps.push(P { t: tt, split, ok, r, sig: [f64::NAN; 3], parts: [0, ((pos * 3.0).floor() as u8).min(2), s3, ((delta > 0.0) != (r1 > 0.0)) as u8], has });
    }
    // σ̂_h: 학습 OLS ln(앞 h 실현분산) ~ [1, ln RV15·60·240·1440]
    for k in 0..3 {
        let tr_ix: Vec<usize> = (0..ps.len()).filter(|&j| ps[j].split == 0 && ps[j].ok[k] && ys[j][k].is_finite()).collect();
        let bb = crate::optfree::ols(&tr_ix.iter().map(|&j| xs[j].clone()).collect::<Vec<_>>(), &tr_ix.iter().map(|&j| ys[j][k]).collect::<Vec<_>>());
        for (j, p) in ps.iter_mut().enumerate() { p.sig[k] = (0.5 * (bb[0] + xs[j].iter().zip(&bb[1..]).map(|(a, c)| a * c).sum::<f64>())).exp() }
    }
    // S1 = 4시간 흐름 / σ̂_240 → 학습 3분위
    let z1: Vec<f64> = ps.iter().zip(&tr).map(|(p, x)| x / p.sig[2]).collect();
    let mut trn: Vec<f64> = ps.iter().zip(&z1).filter(|(p, z)| p.split == 0 && z.is_finite()).map(|x| *x.1).collect();
    trn.sort_by(f64::total_cmp);
    let (c1, c2) = (trn[trn.len() / 3], trn[2 * trn.len() / 3]);
    for (p, z) in ps.iter_mut().zip(&z1) { p.parts[0] = if *z < c1 { 0 } else if *z < c2 { 1 } else { 2 } }
    ps
}

type CellF<'a> = &'a dyn Fn(usize, &P) -> Option<u16>;
type RF<'a> = &'a dyn Fn(usize, &P) -> f64;
struct Ev { d: f64, p: f64, per: Vec<Option<f64>>, cov: f64, dq: [f64; 3], n: usize }

/// 지평 k · 상황 칸 cell · 라벨 r · pool = 5종목 합동 표 · split = 채점 구간
fn eval(ss: &[Vec<P>], k: usize, cell: CellF, rf: RF, pool: bool, split: u8, nb: usize, rng: &mut Rng) -> Ev {
    let g = |s: usize| if pool { 0 } else { s };
    let mut z0: HashMap<usize, Vec<f64>> = HashMap::new();
    let mut z1: HashMap<(usize, u16), Vec<f64>> = HashMap::new();
    for (s, ps) in ss.iter().enumerate() {
        for p in ps.iter().filter(|p| p.split == 0 && p.ok[k]) {
            let z = rf(s, p) / p.sig[k];
            if !z.is_finite() { continue }
            z0.entry(g(s)).or_default().push(z);
            if let Some(c) = cell(s, p) { z1.entry((g(s), c)).or_default().push(z) }
        }
    }
    let q0: HashMap<usize, [f64; 3]> = z0.into_iter().map(|(a, mut v)| (a, qs(&mut v))).collect();
    let q1: HashMap<(usize, u16), [f64; 3]> = z1.into_iter().filter(|x| x.1.len() >= MINCELL).map(|(a, mut v)| (a, qs(&mut v))).collect();
    // 날 → 종목별 [L0, L1, 건, 띠 안, Lq0×3, Lq1×3]
    let mut by: BTreeMap<i64, Vec<[f64; 10]>> = BTreeMap::new();
    for (s, ps) in ss.iter().enumerate() {
        for p in ps.iter().filter(|p| p.split == split && p.ok[k]) {
            let r = rf(s, p);
            if !r.is_finite() || !p.sig[k].is_finite() { continue }
            let a = q0[&g(s)];
            let b = cell(s, p).and_then(|c| q1.get(&(g(s), c)).copied()).unwrap_or(a);
            let e = &mut by.entry(p.t / DAY).or_insert_with(|| vec![[0.0; 10]; ss.len()])[s];
            for (j, q) in QS.iter().enumerate() {
                let (l0, l1) = (pinball(*q, r - p.sig[k] * a[j]), pinball(*q, r - p.sig[k] * b[j]));
                e[0] += l0 / 3.0; e[1] += l1 / 3.0; e[4 + j] += l0; e[7 + j] += l1;
            }
            e[2] += 1.0;
            if r >= p.sig[k] * b[0] && r <= p.sig[k] * b[2] { e[3] += 1.0 }
        }
    }
    let days: Vec<Vec<[f64; 10]>> = by.into_values().collect();
    let stat = |sum: &[[f64; 10]]| -> (Vec<Option<f64>>, f64) {
        let per: Vec<Option<f64>> = sum.iter().map(|x| (x[2] > 0.0).then(|| (x[0] - x[1]) / x[0])).collect();
        let v: Vec<f64> = per.iter().flatten().copied().collect();
        (per, if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 })
    };
    let tot = |pick: &mut dyn FnMut() -> usize, nd: usize| -> Vec<[f64; 10]> {
        let mut acc = vec![[0.0; 10]; ss.len()];
        for _ in 0..nd { let d = &days[pick()]; for s in 0..ss.len() { for j in 0..10 { acc[s][j] += d[s][j] } } }
        acc
    };
    let mut ix = 0usize;
    let all = tot(&mut || { ix += 1; ix - 1 }, days.len());
    let (per, d) = stat(&all);
    let live: Vec<&[f64; 10]> = all.iter().filter(|x| x[2] > 0.0).collect();
    let cov = live.iter().map(|x| x[3] / x[2]).sum::<f64>() / live.len().max(1) as f64;
    let dq = [0, 1, 2].map(|j| { let v: Vec<f64> = live.iter().map(|x| (x[4 + j] - x[7 + j]) / x[4 + j]).collect(); v.iter().sum::<f64>() / v.len().max(1) as f64 });
    let le = if days.is_empty() { nb } else { (0..nb).filter(|_| !(stat(&tot(&mut || rng.next(days.len()), days.len())).1 > 0.0)).count() };
    Ev { d, p: le as f64 / nb as f64, per, cov, dq, n: all.iter().map(|x| x[2] as usize).sum() }
}

fn holm(p: &[f64]) -> Vec<bool> {
    let mut o: Vec<usize> = (0..p.len()).collect();
    o.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let mut ok = vec![false; p.len()];
    for (j, &i) in o.iter().enumerate() { if p[i] <= 0.10 / (p.len() - j) as f64 { ok[i] = true } else { break } }
    ok
}
fn pos(e: &Ev) -> usize { e.per.iter().flatten().filter(|x| **x > 0.0).count() }

pub fn run(a: &[String]) {
    let (dir, met) = (&a[0], &a[1]);
    let ss: Vec<Vec<P>> = SYMS.iter().map(|&s| { let m = M::load(&format!("{dir}/m1t_{s}.txt")); let oi = metrics(met, s)[0].clone(); let p = build(&m, &oi, s); eprintln!("{s}: 결정 시각 {}", p.len()); p }).collect();
    let mut rng = Rng(0x0ba5e7a7e2026121);
    let real: Vec<HashMap<i64, u16>> = ss.iter().map(|ps| ps.iter().filter_map(|p| p.cell().map(|c| (p.t, c))).collect()).collect();
    let full = |_: usize, p: &P| p.cell();
    let rr: Vec<Box<dyn Fn(usize, &P) -> f64>> = (0..3).map(|k| Box::new(move |_: usize, p: &P| p.r[k]) as Box<dyn Fn(usize, &P) -> f64>).collect();
    let mut md = String::from("# 조건부 기저율 띠 결과 원표 (사전등록 docs/prereg/conditional_baserate_band_20261213.md)\n\n");
    writeln!(md, "결정 시각: {}\n", SYMS.iter().zip(&ss).map(|(s, p)| format!("{} {}", &s[..s.len() - 4], p.len())).collect::<Vec<_>>().join(" · ")).unwrap();

    // ① 검정력 대조(먼저): 심은 기울기 δ·σ̂·g(칸)
    md += "## 1. 검정력 대조 (심은 기울기 · 판정 1·2·4 · 씨앗 20)\n\n| δ | 15분 | 1시간 | 4시간 |\n|---|---|---|---|\n";
    let mut power = [[0.0; 3]; 2];
    for (di, &delta) in [0.05, 0.10].iter().enumerate() {
        let mut pass = [0usize; 3];
        for seed in 0..20u64 {
            let mut g = Rng(0x9e3779b97f4a7c15 ^ (seed + 1) * 0x1000193 ^ (di as u64 + 1) << 40);
            let sg: Vec<f64> = (0..72).map(|_| if g.next(2) == 0 { 1.0 } else { -1.0 }).collect();
            let sg = &sg;
            let evs: Vec<Ev> = (0..3).map(|k| {
                let rf = move |_: usize, p: &P| p.r[k] + p.cell().map_or(0.0, |c| delta * p.sig[k] * sg[c as usize]);
                eval(&ss, k, &full, &rf, false, 2, 500, &mut rng)
            }).collect();
            let h = holm(&evs.iter().map(|e| e.p).collect::<Vec<_>>());
            for k in 0..3 { if h[k] && evs[k].d > 0.0 && pos(&evs[k]) >= 4 && (0.75..=0.85).contains(&evs[k].cov) { pass[k] += 1 } }
        }
        for k in 0..3 { power[di][k] = pass[k] as f64 / 20.0 }
        writeln!(md, "| {delta} | {:.0}% | {:.0}% | {:.0}% |", power[di][0] * 100.0, power[di][1] * 100.0, power[di][2] * 100.0).unwrap();
        eprintln!("검정력 δ {delta} 끝");
    }

    // ② 주 판정
    let evs: Vec<Ev> = (0..3).map(|k| eval(&ss, k, &full, &*rr[k], false, 2, 2000, &mut rng)).collect();
    let hm = holm(&evs.iter().map(|e| e.p).collect::<Vec<_>>());
    let mut plc = [[0.0f64; 20]; 3];
    for (j, kd) in (1..=20).map(|j| j as i64 * 3).enumerate() {
        let shift = |s: usize, p: &P| -> Option<u16> {
            let b = bounds(SYMS[s]);
            let (s0, s1) = (b[p.split as usize], b[p.split as usize + 1]);
            let mut t = p.t + kd * DAY;
            if t >= s1 { t = s0 + (t - s1) }
            real[s].get(&t).copied()
        };
        for k in 0..3 { plc[k][j] = eval(&ss, k, &shift, &*rr[k], false, 2, 1, &mut rng).d }
        eprintln!("위약 {kd}일 끝");
    }
    md += "\n## 2. 주 판정 (시험 구간)\n\n| 지평 | 묶음 Δ̄ | 단측 p | Holm | 양수 종목 | 위약 최대 Δ̄ | 띠 안 비율 | q.1 · q.5 · q.9 Δ | 검정력 δ.10 | 판정 | 후보 |\n|---|---|---|---|---|---|---|---|---|---|---|\n";
    for k in 0..3 {
        let e = &evs[k];
        let pmax = plc[k].iter().copied().fold(f64::MIN, f64::max);
        let c = [hm[k] && e.d > 0.0, pos(e) >= 4, e.d > pmax, (0.75..=0.85).contains(&e.cov)];
        let strict = c.iter().all(|x| *x);
        let cand = e.p < 0.10 && e.d > 0.0 && pos(e) >= 3 && c[2];
        let v = if strict { "**통과**" } else if power[1][k] < 0.8 { "불통과(판정 불가 · 검정력 부족)" } else { "불통과" };
        writeln!(md, "| {}분 | {:+.4} | {:.4} | {} | {}/{} | {:+.4} | {:.3} | {:+.4} · {:+.4} · {:+.4} | {:.0}% | {v} | {} |", HS[k], e.d, e.p, if hm[k] { "생존" } else { "—" }, pos(e), e.per.iter().flatten().count(), pmax, e.cov,
            e.dq[0], e.dq[1], e.dq[2], power[1][k] * 100.0, if cand { "○" } else { "✗" }).unwrap();
    }
    md += "\n종목별 Δ (시험 · 건수)\n\n| 지평 | ETH | BTC | SOXL | QQQ | SPY | 결정 시각 합 |\n|---|---|---|---|---|---|---|\n";
    for k in 0..3 { writeln!(md, "| {}분 | {} | {} |", HS[k], evs[k].per.iter().map(|x| x.map_or("—".into(), |v| format!("{v:+.4}"))).collect::<Vec<_>>().join(" | "), evs[k].n).unwrap() }
    writeln!(md, "\n위약 Δ̄ 20벌(3·6·…·60일 밀기)\n").unwrap();
    for k in 0..3 { writeln!(md, "- {}분: {}", HS[k], plc[k].iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" ")).unwrap() }

    // ③ 보조
    md += "\n## 3. 보조 (판정에 안 씀)\n\n| 판 | 15분 Δ̄ (p) | 1시간 | 4시간 |\n|---|---|---|---|\n";
    let sv: [(&str, Box<dyn Fn(usize, &P) -> Option<u16>>); 4] = [
        ("S1 4시간 흐름만", Box::new(|_, p: &P| Some(p.parts[0] as u16))), ("S2 24시간 위치만", Box::new(|_, p: &P| Some(p.parts[1] as u16))),
        ("S3 가격×OI 사분면만", Box::new(|_, p: &P| p.has.then_some(p.parts[2] as u16))), ("S4 CVD 일치만", Box::new(|_, p: &P| Some(p.parts[3] as u16))),
    ];
    let mut row = |nm: &str, f: &dyn Fn(usize) -> Ev| { writeln!(md, "| {nm} | {} |", (0..3).map(|k| { let e = f(k); format!("{:+.4} ({:.3})", e.d, e.p) }).collect::<Vec<_>>().join(" | ")).unwrap() };
    let rng2 = std::cell::RefCell::new(Rng(7));
    row("코인 보조 시험 2026-01~05", &|k| eval(&ss, k, &full, &*rr[k], false, 1, 2000, &mut rng2.borrow_mut()));
    row("5종목 합동 표", &|k| eval(&ss, k, &full, &*rr[k], true, 2, 2000, &mut rng2.borrow_mut()));
    for (nm, f) in &sv { row(nm, &|k| eval(&ss, k, &**f, &*rr[k], false, 2, 2000, &mut rng2.borrow_mut())) }
    std::fs::write(format!("{dir}/baserate.md"), &md).unwrap();
    println!("{md}");
}

pub fn selftest() {
    assert_eq!(pinball(0.9, 1.0), 0.9);
    assert!((pinball(0.9, -1.0) - 0.1).abs() < 1e-12);
    assert_eq!(qs(&mut [5.0, 1.0, 3.0, 2.0, 4.0]), [1.0, 3.0, 5.0]);
    let p = P { t: 0, split: 0, ok: [true; 3], r: [0.0; 3], sig: [1.0; 3], parts: [2, 1, 3, 1], has: true };
    assert_eq!(p.cell(), Some(2 * 24 + 8 + 3 * 2 + 1));
    assert_eq!(holm(&[0.01, 0.04, 0.2]), vec![true, true, false]);
    // 심은 기울기: 칸 0 은 늘 +1, 칸 1 은 늘 −1 → B1 이 B0 를 이김
    let mk = |t: i64, split: u8, c: u8| { let s = if c == 0 { 1.0 } else { -1.0 }; P { t, split, ok: [true; 3], r: [s + 0.01 * ((t / DAY) % 7) as f64; 3], sig: [1.0; 3], parts: [0, 0, 0, c], has: true } };
    let ss = vec![(0..2000).map(|i| mk(i as i64 * DAY / 4, if i < 1000 { 0 } else { 2 }, (i % 2) as u8)).collect::<Vec<_>>()];
    let e = eval(&ss, 0, &|_, p: &P| p.cell(), &|_, p: &P| p.r[0], false, 2, 200, &mut Rng(3));
    assert!(e.d > 0.5 && e.p < 0.01 && e.cov > 0.6, "심은 기울기 Δ {} p {} cov {}", e.d, e.p, e.cov);
    eprintln!("baserate selftest OK");
}
