//! 구간 분석 상자 고정점 4종(2026-12-05) — 사전등록 docs/prereg/range_anchor_profile_20261205.md (81b67533)
//!   anchor <klines1m 폴더> <klines1m_daily 폴더> → tmp/anchor_20261205/results.md
use crate::{boot, Rng};
use std::collections::HashMap;
use std::fmt::Write as _;

const OUT: &str = "tmp/anchor_20261205";
pub const T0: i64 = 1_704_067_200_000; // 2024-01-01 00:00 UTC (ms)
const JUDGE: i64 = 1_767_225_600_000; // 2026-01-01
const MID: i64 = 1_780_272_000_000; // 2026-06-01 (보조 나눔)
const ARMS: [&str; 4] = ["A1 추세 한 다리", "A2 횡보 박스", "A3 세션", "A4 사건"];
const LT: [&str; 3] = ["POC", "VAH", "VAL"];
const XS: [f64; 3] = [0.5, 1.0, 2.0];

pub struct K { pub h: Vec<f64>, pub l: Vec<f64>, pub c: Vec<f64>, pub v: Vec<f64> }

pub fn load_pub(m: &str, d: &str) -> K { load(m, d) }
fn load(m: &str, d: &str) -> K {
    let c = duckdb::Connection::open_in_memory().unwrap();
    let q = format!("select t, h, l, c, v from (select * from read_parquet('{m}/ETHUSDT-1m-202[4-6]-*.parquet') union all select * from read_parquet('{d}/ETHUSDT-1m-2026-1*.parquet')) where t >= {T0} order by t");
    let mut st = c.prepare(&q).unwrap();
    let mut rows = st.query([]).unwrap();
    let mut k = K { h: vec![], l: vec![], c: vec![], v: vec![] };
    let mut last_t = T0 - 60_000;
    while let Some(r) = rows.next().unwrap() {
        let t: i64 = r.get(0).unwrap();
        if t <= last_t { continue } // 월·일 파일 겹침
        while last_t + 60_000 < t { let p = *k.c.last().unwrap(); k.h.push(p); k.l.push(p); k.c.push(p); k.v.push(0.0); last_t += 60_000 } // 빈 분 = 직전 종가·거래량 0
        k.h.push(r.get(1).unwrap()); k.l.push(r.get(2).unwrap()); k.c.push(r.get(3).unwrap()); k.v.push(r.get(4).unwrap());
        last_t = t;
    }
    k
}

/// 5분봉(시가 = 직전 1분 종가) · ATR(288봉 평균 참범위, 그 봉 포함) · σ(직전 288봉 로그수익 표준편차) · 거래량 중앙값(직전 288봉)
pub struct B { pub h: Vec<f64>, pub l: Vec<f64>, pub c: Vec<f64>, pub v: Vec<f64>, pub atr: Vec<f64>, sig: Vec<f64>, vmed: Vec<f64> }
pub fn bars5(k: &K) -> B {
    let n = k.c.len() / 5;
    let mut b = B { h: vec![0.0; n], l: vec![0.0; n], c: vec![0.0; n], v: vec![0.0; n], atr: vec![f64::NAN; n], sig: vec![f64::NAN; n], vmed: vec![f64::NAN; n] };
    for i in 0..n {
        let r = 5 * i..5 * i + 5;
        b.h[i] = k.h[r.clone()].iter().cloned().fold(f64::MIN, f64::max);
        b.l[i] = k.l[r.clone()].iter().cloned().fold(f64::MAX, f64::min);
        b.c[i] = k.c[5 * i + 4];
        b.v[i] = k.v[r].iter().sum();
    }
    let tr: Vec<f64> = (0..n).map(|i| if i == 0 { b.h[0] - b.l[0] } else { b.h[i].max(b.c[i - 1]) - b.l[i].min(b.c[i - 1]) }).collect();
    let mut s = 0.0;
    for i in 0..n { s += tr[i]; if i >= 288 { s -= tr[i - 288] } if i >= 287 { b.atr[i] = s / 288.0 } }
    let ret: Vec<f64> = (0..n).map(|i| if i == 0 { 0.0 } else { (b.c[i] / b.c[i - 1]).ln() }).collect();
    for i in 289..n {
        let w = &ret[i - 288..i];
        let m = w.iter().sum::<f64>() / 288.0;
        b.sig[i] = (w.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 287.0).sqrt();
        let mut vv = b.v[i - 288..i].to_vec();
        vv.sort_by(|a, c| a.partial_cmp(c).unwrap());
        b.vmed[i] = 0.5 * (vv[143] + vv[144]);
    }
    b
}

/// 상자 = 5분봉 [s, e] · τ = 알려진 봉 · arm 0..3
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ev { pub s: usize, pub e: usize, pub tau: usize }

/// A1: 지그재그 — 극값에서 3A 되돌린 봉에서 확정 · 다리 = 직전 확정 극값 ~ 이번 극값 · 길이 6~576
pub fn a1(b: &B) -> Vec<Ev> {
    let mut out = vec![];
    let (mut dir, mut ext, mut ei, mut prev): (f64, f64, usize, Option<usize>) = (1.0, b.h[288], 288, None);
    for k in 289..b.c.len() {
        let thr = 3.0 * b.atr[k];
        if dir > 0.0 {
            if b.h[k] > ext { ext = b.h[k]; ei = k; } else if ext - b.l[k] >= thr {
                if let Some(p) = prev { let len = ei - p + 1; if (6..=576).contains(&len) { out.push(Ev { s: p, e: ei, tau: k }) } }
                prev = Some(ei); dir = -1.0; ext = b.l[k]; ei = k;
            }
        } else if b.l[k] < ext { ext = b.l[k]; ei = k; } else if b.h[k] - ext >= thr {
            if let Some(p) = prev { let len = ei - p + 1; if (6..=576).contains(&len) { out.push(Ev { s: p, e: ei, tau: k }) } }
            prev = Some(ei); dir = 1.0; ext = b.h[k]; ei = k;
        }
    }
    out
}
/// A2: 매시 정각 — 거슬러 고저폭 ≤ 4A 인 가장 긴 구간(24~288봉) · 시작이 직전 사건과 같으면 버림
pub fn a2(b: &B) -> Vec<Ev> {
    let mut out: Vec<Ev> = vec![];
    for k in (300..b.c.len()).filter(|k| (k + 1) % 12 == 0) {
        let lim = 4.0 * b.atr[k];
        let (mut hi, mut lo, mut s) = (f64::MIN, f64::MAX, k);
        for j in (k + 1 - 288..=k).rev() {
            let (h2, l2) = (hi.max(b.h[j]), lo.min(b.l[j]));
            if h2 - l2 > lim { break }
            hi = h2; lo = l2; s = j;
        }
        if k - s + 1 >= 24 && out.last().is_none_or(|e| e.s != s) { out.push(Ev { s, e: k, tau: k }) }
    }
    out
}
/// A3: UTC 세션 아시아 00:00~08:00 · 런던 08:00~13:30 · 뉴욕 13:30~20:00
pub fn a3(b: &B) -> Vec<Ev> {
    let mut out = vec![];
    for d in 1..b.c.len() / 288 {
        for (s, e) in [(0, 96), (96, 162), (162, 240)] { out.push(Ev { s: d * 288 + s, e: d * 288 + e - 1, tau: d * 288 + e - 1 }) }
    }
    out
}
/// A4: |5분 로그수익| ≥ 4σ 또는 거래량 ≥ 5 × 중앙값 → [k, k+23] · 앞 상자 안 새 사건 버림
pub fn a4(b: &B) -> Vec<Ev> {
    let mut out: Vec<Ev> = vec![];
    for k in 289..b.c.len().saturating_sub(24) {
        if out.last().is_some_and(|e| k <= e.e) { continue }
        let r = (b.c[k] / b.c[k - 1]).ln().abs();
        if r >= 4.0 * b.sig[k] || b.v[k] >= 5.0 * b.vmed[k] { out.push(Ev { s: k, e: k + 23, tau: k + 23 }) }
    }
    out
}
/// A0_k: 같은 끝·τ · 길이 = 팔 k 길이 모음을 섞은 것
pub fn a0(ev: &[Ev], seed: u64) -> Vec<Ev> {
    let mut len: Vec<usize> = ev.iter().map(|e| e.e - e.s + 1).collect();
    let mut r = Rng(seed);
    for i in (1..len.len()).rev() { let j = r.next(i + 1); len.swap(i, j) }
    ev.iter().zip(len).filter(|(e, l)| *l <= e.e + 1).map(|(e, l)| Ev { s: e.e + 1 - l, e: e.e, tau: e.tau }).collect()
}

/// A0_4v2(사전등록 9b903933): 같은 끝·τ · 길이 = 다른 팔 길이 모음에서 시드 고정 뽑기
pub fn a0p(ev: &[Ev], pool: &[usize], seed: u64) -> Vec<Ev> {
    let mut r = Rng(seed);
    ev.iter().filter_map(|e| { let l = pool[r.next(pool.len())]; (l <= e.e + 1).then(|| Ev { s: e.e + 1 - l, e: e.e, tau: e.tau }) }).collect()
}

/// 상자 프로파일(1분봉 거래량을 [l, h] 칸에 고르게) → (POC, VAH, VAL) 가격 · 칸 폭 = 첫 종가 × 0.1%
pub fn levels(k: &K, ev: &Ev) -> Option<[f64; 3]> {
    let (m0, m1) = (5 * ev.s, 5 * ev.e + 5);
    let w = k.c[m0] * 0.001;
    let lo = (k.l[m0..m1].iter().cloned().fold(f64::MAX, f64::min) / w).floor() as i64;
    let hi = (k.h[m0..m1].iter().cloned().fold(f64::MIN, f64::max) / w).floor() as i64;
    let mut p = vec![0.0; (hi - lo + 1) as usize];
    for m in m0..m1 {
        if k.v[m] <= 0.0 { continue }
        let (a, z) = ((k.l[m] / w).floor() as i64 - lo, (k.h[m] / w).floor() as i64 - lo);
        let q = k.v[m] / (z - a + 1) as f64;
        for i in a..=z { p[i as usize] += q }
    }
    let (vl, vh, poc) = value_area(&p)?;
    Some([(lo + poc as i64) as f64 * w + w / 2.0, (lo + vh as i64 + 1) as f64 * w, (lo + vl as i64) as f64 * w])
}
/// ind.rs value_area 와 같은 식(칸 = 0..n 연속 · 빈 칸은 다음 찬 칸으로 건너뜀) → (아래 칸, 위 칸, POC 칸)
pub fn value_area(p: &[f64]) -> Option<(usize, usize, usize)> {
    let tot: f64 = p.iter().sum();
    if tot <= 0.0 { return None }
    let poc = (0..p.len()).fold(0, |a, i| if p[i] > p[a] { i } else { a }); // 동률 = 낮은 칸
    let (mut lo, mut hi, mut acc) = (poc, poc, p[poc]);
    while acc < 0.7 * tot - 1e-12 {
        let up = if hi + 1 < p.len() { p[hi + 1] } else { 0.0 };
        let dn = if lo > 0 { p[lo - 1] } else { 0.0 };
        if up == 0.0 && dn == 0.0 {
            let nu = (hi + 1..p.len()).find(|&i| p[i] > 0.0);
            let nd = (0..lo).rev().find(|&i| p[i] > 0.0);
            match (nu, nd) {
                (Some(u), d) if d.is_none() || p[u] >= p[d.unwrap()] => { hi = u; acc += p[u] }
                (_, Some(d)) => { lo = d; acc += p[d] }
                _ => break,
            }
        } else if up >= dn { hi += 1; acc += up } else { lo -= 1; acc += dn }
    }
    Some((lo, hi, poc))
}

#[derive(Debug, PartialEq)]
pub enum Out { NoTouch, Excl, Hit(f64) }
/// 분 m0 부터 1,440분 안 첫 닿음 → 다음 분부터 240분 안 접근 쪽 x 먼저 = 1 · 뚫고 x = 0 · 같은 분 둘 다·없음 = 제외. side = sign(P − L)
pub fn bounce(k: &K, m0: usize, lv: f64, side: f64, x: f64) -> Out {
    let n = k.c.len();
    let Some(t) = (m0..(m0 + 1440).min(n)).find(|&m| k.l[m] <= lv && lv <= k.h[m]) else { return Out::NoTouch };
    for m in t + 1..(t + 241).min(n) {
        let (back, thru) = if side > 0.0 { (k.h[m] >= lv + x, k.l[m] <= lv - x) } else { (k.l[m] <= lv - x, k.h[m] >= lv + x) };
        if back && thru { return Out::Excl }
        if back { return Out::Hit(1.0) }
        if thru { return Out::Hit(0.0) }
    }
    Out::Excl
}

/// 기록 한 줄: arm(0..3 = A1~A4 · 4..7 = A0_k · 8 = A1 끝=지금) · kind(0 레벨 · 1 옆 띠 · 2 양성 · 3 옆+1A · 4 옆−1A · 9 닿음 여부) · x 칸
#[derive(Clone, Copy)]
struct R { arm: u8, day: usize, t: i64, lt: u8, kind: u8, x: u8, dist: u8, v: f64 }

fn measure(k: &K, b: &B, evs: &[Ev], arm: u8, seed: u64, out: &mut Vec<R>) {
    let mut rng = Rng(seed);
    for ev in evs {
        let a = b.atr[ev.tau];
        if !a.is_finite() || a <= 0.0 { continue }
        let Some(lv) = levels(k, ev) else { continue };
        let m0 = 5 * ev.tau + 5; // τ 봉 마감 다음 분
        if m0 + 1440 + 240 >= k.c.len() { continue }
        let p = b.c[ev.tau];
        let t = T0 + m0 as i64 * 60_000;
        let day = m0 / 1440;
        for (li, &l) in lv.iter().enumerate() {
            let d = p - l;
            if d.abs() < 0.2 * a { continue }
            let side = d.signum();
            let dist = if d.abs() < a { 0 } else if d.abs() < 3.0 * a { 1 } else { 2 };
            let r = |kind: u8, x: u8, v: f64| R { arm, day, t, lt: li as u8, kind, x, dist, v };
            let o = bounce(k, m0, l, side, a);
            out.push(r(9, 1, if matches!(o, Out::NoTouch) { 0.0 } else { 1.0 }));
            for (xi, &xm) in XS.iter().enumerate() {
                let o = if xi == 1 { bounce(k, m0, l, side, a) } else { bounce(k, m0, l, side, xm * a) };
                if let Out::Hit(v) = o { out.push(r(0, xi as u8, v)) }
            }
            if arm >= 4 && arm <= 7 { continue } // 대조 상자는 레벨만
            // 옆 띠(시드 고정 무작위 부호 · 같은 쪽 · 0.2A 밖)
            let sg = if rng.next(2) == 0 { 1.0 } else { -1.0 };
            let ok = |q: f64| (p - q).signum() == side && (p - q).abs() >= 0.2 * a;
            let q = [l + sg * a, l - sg * a].into_iter().find(|&q| ok(q));
            if let Some(q) = q { if let Out::Hit(v) = bounce(k, m0, q, side, a) { out.push(r(1, 1, v)) } }
            for (kind, q) in [(3u8, l + a), (4u8, l - a)] { if ok(q) && ok(l + a) && ok(l - a) { if let Out::Hit(v) = bounce(k, m0, q, side, a) { out.push(r(kind, 1, v)) } } }
            // 양성: τ 뒤 4시간 실제 극값
            let w = m0..m0 + 240;
            let ext = if side < 0.0 { w.clone().map(|m| k.h[m]).fold(f64::MIN, f64::max) } else { w.map(|m| k.l[m]).fold(f64::MAX, f64::min) };
            if (p - ext).signum() == side && (p - ext).abs() >= 0.2 * a { if let Out::Hit(v) = bounce(k, m0, ext, side, a) { out.push(r(2, 1, v)) } }
        }
    }
}

fn agg(rs: &[&R]) -> HashMap<usize, (f64, f64)> {
    let mut m: HashMap<usize, (f64, f64)> = HashMap::new();
    for r in rs { let e = m.entry(r.day).or_default(); e.0 += r.v; e.1 += 1.0 }
    m
}
/// a − b 일 블록: (점추정, 단측 90% 하한, 95% 구간, 단측 p)
fn cmp(a: &[&R], b: &[&R]) -> (f64, f64, f64, f64, f64) {
    let (ma, mb) = (agg(a), agg(b));
    let mut days: Vec<usize> = ma.keys().chain(mb.keys()).copied().collect();
    days.sort(); days.dedup();
    let v: Vec<[f64; 4]> = days.iter().map(|d| { let x = ma.get(d).copied().unwrap_or_default(); let y = mb.get(d).copied().unwrap_or_default(); [x.0, x.1, y.0, y.1] }).collect();
    let (est, lo, l95, h95) = boot(&v);
    let mut r = Rng(0x2545_F491_4F6C_DD1D);
    let mut le = 0;
    for _ in 0..2000 {
        let mut s = [0.0; 4];
        for _ in 0..v.len() { let d = v[r.next(v.len())]; for k in 0..4 { s[k] += d[k] } }
        if s[0] / s[1] - s[2] / s[3] <= 0.0 { le += 1 }
    }
    (est, lo, l95, h95, (le as f64 + 1.0) / 2001.0)
}
fn rate(rs: &[&R]) -> String { let n = rs.len(); let s: f64 = rs.iter().map(|r| r.v).sum(); format!("{:.1}% ({}/{})", 100.0 * s / n.max(1) as f64, s as usize, n) }

pub fn run(a: &[String]) {
    std::fs::create_dir_all(OUT).unwrap();
    let k = load(&a[0], &a[1]);
    let b = bars5(&k);
    let evs = [a1(&b), a2(&b), a3(&b), a4(&b)];
    let mut rs: Vec<R> = vec![];
    for (i, e) in evs.iter().enumerate() {
        measure(&k, &b, e, i as u8, 0xA11C_E000 + i as u64, &mut rs);
        measure(&k, &b, &a0(e, 0x5EED_0000 + i as u64), 4 + i as u8, 0, &mut rs);
    }
    let a1now: Vec<Ev> = evs[0].iter().map(|e| Ev { s: e.s, e: e.tau, tau: e.tau }).collect();
    measure(&k, &b, &a1now, 8, 0xA11C_E008, &mut rs);
    let pool: Vec<usize> = evs[..3].iter().flatten().map(|e| e.e - e.s + 1).collect();
    let v2 = a0p(&evs[3], &pool, 0x5EED_A4A4);
    measure(&k, &b, &v2.iter().copied().filter(|e| e.e - e.s < 24).collect::<Vec<_>>(), 10, 0, &mut rs); // 대조 길이 ≤ 24
    measure(&k, &b, &v2.iter().copied().filter(|e| e.e - e.s >= 24).collect::<Vec<_>>(), 11, 0, &mut rs); // > 24
    let mut o = String::new();
    let end = T0 + k.c.len() as i64 * 60_000;
    writeln!(o, "# 결과 원표 — 구간 분석 고정점 4종 (rtresearch anchor)\n\n1분봉 {} 개 · 2024-01-01 ~ {}분 뒤 끝(UTC ms {end}) · 사전등록 81b67533\n", k.c.len(), k.c.len()).unwrap();
    let per = |r: &R, p: u8| match p { 0 => r.t < JUDGE, 1 => r.t >= JUDGE, 2 => r.t >= JUDGE && r.t < MID, _ => r.t >= MID };
    let pick = |arm: u8, kind: u8, x: u8, p: u8| -> Vec<&R> { rs.iter().filter(|r| r.arm == arm && r.kind == kind && r.x == x && per(r, p)).collect() };
    // 사건 수
    writeln!(o, "## 사건\n| 팔 | 사건(전체) | 판정 구간 | 상자 길이 중앙(봉) | 판정 구간 레벨 닿음 a/b | 하루 사건 |\n|---|---|---|---|---|---|").unwrap();
    for (i, e) in evs.iter().enumerate() {
        let mut ln: Vec<usize> = e.iter().map(|x| x.e - x.s + 1).collect(); ln.sort();
        let nj = e.iter().filter(|x| T0 + (5 * x.tau as i64 + 5) * 60_000 >= JUDGE).count();
        let tch = pick(i as u8, 9, 1, 1);
        let days = (end - JUDGE) as f64 / 86_400_000.0;
        writeln!(o, "| {} | {} | {} | {} | {} | {:.1} |", ARMS[i as usize], e.len(), nj, ln[ln.len() / 2], rate(&tch), nj as f64 / days).unwrap();
    }
    // 장치 대조
    writeln!(o, "\n## 장치 대조 (판정 구간 · 팔 묶음)").unwrap();
    let all = |kind: u8| -> Vec<&R> { rs.iter().filter(|r| r.arm < 4 && r.kind == kind && r.x == 1 && per(r, 1)).collect() };
    let (pos, pla) = (all(2), all(1));
    let c = cmp(&pos, &pla);
    writeln!(o, "- 양성(τ 뒤 4시간 실제 극값): {} vs 옆 띠 {} → Δ {:+.3} [{:+.3}, {:+.3}] · 기준 ≥ .90 이고 Δ ≥ +.20", rate(&pos), rate(&pla), c.0, c.2, c.3).unwrap();
    let c = cmp(&all(3), &all(4));
    writeln!(o, "- 음성(옆 +1A vs 옆 −1A): {} vs {} → Δ {:+.3} 95% [{:+.3}, {:+.3}] · 기준 0 포함", rate(&all(3)), rate(&all(4)), c.0, c.2, c.3).unwrap();
    // 주 판정
    writeln!(o, "\n## 주 판정 (판정 2026-01-01~ · 단측 90% Holm 8 · 복제 2024-25 같은 부호)\n| 판정 | 팔 | 레벨 | 대조 | Δ | 90% 하한 | p | 2024-25 Δ |\n|---|---|---|---|---|---|---|---|").unwrap();
    let mut ps: Vec<(String, f64, f64)> = vec![];
    for i in 0..4u8 {
        for (j, (bk, ba)) in [(1u8, i), (0u8, 4 + i)].into_iter().enumerate() {
            let (x, y) = (pick(i, 0, 1, 1), pick(ba, bk, 1, 1));
            let c = cmp(&x, &y);
            let rep = cmp(&pick(i, 0, 1, 0), &pick(ba, bk, 1, 0));
            let name = format!("J{}_{}", j + 1, ARMS[i as usize]);
            writeln!(o, "| {name} | {} | {} | {} | {:+.3} | {:+.3} | {:.4} | {:+.3} |", ARMS[i as usize], rate(&x), rate(&y), c.0, c.1, c.4, rep.0).unwrap();
            ps.push((name, c.4, rep.0));
        }
    }
    let mut ord: Vec<usize> = (0..ps.len()).collect();
    ord.sort_by(|&a, &b| ps[a].1.partial_cmp(&ps[b].1).unwrap());
    writeln!(o, "\n| Holm 순위 | 판정 | p | 문턱 | Holm | 복제 같은 부호 | 결론 |\n|---|---|---|---|---|---|---|").unwrap();
    let mut alive = true;
    for (r, &i) in ord.iter().enumerate() {
        let th = 0.10 / (ps.len() - r) as f64;
        let ok = alive && ps[i].1 <= th;
        if !ok { alive = false }
        let rep = ps[i].2 > 0.0;
        writeln!(o, "| {} | {} | {:.4} | {:.4} | {} | {} | {} |", r + 1, ps[i].0, ps[i].1, th, if ok { "통과" } else { "—" }, if rep { "예" } else { "아니오" },
            if ok && rep { "**통과**" } else if ok || (ps[i].1 < 0.10 && rep) { "통과 후보" } else { "불통과" }).unwrap();
    }
    // 보조
    writeln!(o, "\n## 보조 (판정에 안 씀)").unwrap();
    writeln!(o, "\n### 레벨 종류별 되밀림 (판정 구간 · x = 1A)\n| 팔 | 레벨 | 레벨 | 옆 띠 | Δ1 | 아무 시작 상자 | Δ2 |\n|---|---|---|---|---|---|---|").unwrap();
    for i in 0..4u8 { for lt in 0..3u8 {
        let f = |arm: u8, kind: u8| -> Vec<&R> { rs.iter().filter(|r| r.arm == arm && r.kind == kind && r.x == 1 && r.lt == lt && per(r, 1)).collect() };
        let (x, y, z) = (f(i, 0), f(i, 1), f(4 + i, 0));
        writeln!(o, "| {} | {} | {} | {} | {:+.3} | {} | {:+.3} |", ARMS[i as usize], LT[lt as usize], rate(&x), rate(&y), cmp(&x, &y).0, rate(&z), cmp(&x, &z).0).unwrap();
    } }
    writeln!(o, "\n### 판정 구간 나눔 (26-01~05 / 26-06~) Δ1 · Δ2\n| 팔 | Δ1 앞 | Δ1 뒤 | Δ2 앞 | Δ2 뒤 |\n|---|---|---|---|---|").unwrap();
    for i in 0..4u8 {
        let d = |kb: u8, ab: u8, p: u8| cmp(&pick(i, 0, 1, p), &pick(ab, kb, 1, p)).0;
        writeln!(o, "| {} | {:+.3} | {:+.3} | {:+.3} | {:+.3} |", ARMS[i as usize], d(1, i, 2), d(1, i, 3), d(0, 4 + i, 2), d(0, 4 + i, 3)).unwrap();
    }
    writeln!(o, "\n### 거리별 Δ1 (판정 구간)\n| 팔 | <1A | 1~3A | >3A |\n|---|---|---|---|").unwrap();
    for i in 0..4u8 {
        let mut s = format!("| {} ", ARMS[i as usize]);
        for dd in 0..3u8 {
            let f = |kind: u8| -> Vec<&R> { rs.iter().filter(|r| r.arm == i && r.kind == kind && r.x == 1 && r.dist == dd && per(r, 1)).collect() };
            let (x, y) = (f(0), f(1));
            write!(s, "| {} vs {} ({:+.3}) ", rate(&x), rate(&y), cmp(&x, &y).0).unwrap();
        }
        writeln!(o, "{s}|").unwrap();
    }
    writeln!(o, "\n### 닿음률(24시간 안) 고정점 vs 아무 시작 · x 민감도 Δ2\n| 팔 | 닿음 | 아무 시작 닿음 | Δ2 x=0.5A | Δ2 x=2A |\n|---|---|---|---|---|").unwrap();
    for i in 0..4u8 {
        writeln!(o, "| {} | {} | {} | {:+.3} | {:+.3} |", ARMS[i as usize], rate(&pick(i, 9, 1, 1)), rate(&pick(4 + i, 9, 1, 1)), cmp(&pick(i, 0, 0, 1), &pick(4 + i, 0, 0, 1)).0, cmp(&pick(i, 0, 2, 1), &pick(4 + i, 0, 2, 1)).0).unwrap();
    }
    let (x, y) = (pick(0, 0, 1, 1), pick(8, 0, 1, 1));
    let c = cmp(&y, &x);
    writeln!(o, "\n### A1 끝점: 극값 봉 vs 지금(τ) 까지\n- 극값 봉 끝 {} · 지금까지 {} → 지금 − 극값 {:+.3} [{:+.3}, {:+.3}] · 지금까지 판의 옆 띠 대비 {:+.3}", rate(&x), rate(&y), c.0, c.2, c.3, cmp(&y, &pick(8, 1, 1, 1)).0).unwrap();
    // A4 대조 v2 (사전등록 9b903933)
    let mut ln: Vec<usize> = v2.iter().map(|e| e.e - e.s + 1).collect(); ln.sort();
    let v2p = |kind: u8, x: u8, p: u8, lt: Option<u8>| -> Vec<&R> { rs.iter().filter(|r| (r.arm == 10 || r.arm == 11) && r.kind == kind && r.x == x && per(r, p) && lt.is_none_or(|l| r.lt == l)).collect() };
    let a4 = |x: u8, p: u8, lt: Option<u8>| -> Vec<&R> { rs.iter().filter(|r| r.arm == 3 && r.kind == 0 && r.x == x && per(r, p) && lt.is_none_or(|l| r.lt == l)).collect() };
    let (x, y) = (a4(1, 1, None), v2p(0, 1, 1, None));
    let c = cmp(&x, &y);
    let rep = cmp(&a4(1, 0, None), &v2p(0, 1, 0, None)).0;
    let mut all: Vec<f64> = ps.iter().filter(|p| p.0 != "J2_A4 사건").map(|p| p.1).collect();
    all.push(c.4); all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let holm = all.iter().enumerate().take_while(|(r, p)| **p <= 0.10 / (9 - r) as f64).any(|(_, p)| *p == c.4);
    writeln!(o, "\n## A4 대조 v2 (사전등록 9b903933 · 대조 길이 = A1~A3 모음 · 상자 {}건 · 길이 중앙 {} 봉)\n- J2_A4v2: A4 {} vs 대조 {} → Δ {:+.3} · 90% 하한 {:+.3} · 95% [{:+.3}, {:+.3}] · p {:.4} · 2024-25 Δ {:+.3} · Holm 9 {}",
        v2.len(), ln[ln.len() / 2], rate(&x), rate(&y), c.0, c.1, c.2, c.3, c.4, rep, if holm { "통과" } else { "—" }).unwrap();
    writeln!(o, "- 판정: {}", if c.4 < 0.10 && rep > 0.0 && holm { "**통과**" } else if c.4 < 0.10 && rep > 0.0 { "통과 후보" } else { "불통과" }).unwrap();
    for lt in 0..3u8 { writeln!(o, "- {}: {} vs {} → Δ {:+.3}", LT[lt as usize], rate(&a4(1, 1, Some(lt))), rate(&v2p(0, 1, 1, Some(lt))), cmp(&a4(1, 1, Some(lt)), &v2p(0, 1, 1, Some(lt))).0).unwrap() }
    for (arm, nm) in [(10u8, "대조 ≤24봉"), (11u8, "대조 >24봉")] {
        let z: Vec<&R> = rs.iter().filter(|r| r.arm == arm && r.kind == 0 && r.x == 1 && per(r, 1)).collect();
        writeln!(o, "- {nm}: {} → A4 − 대조 {:+.3}", rate(&z), cmp(&x, &z).0).unwrap();
    }
    writeln!(o, "- 닿음 A4 {} vs 대조 {} · x=0.5A Δ {:+.3} · x=2A Δ {:+.3}", rate(&pick(3, 9, 1, 1)), rate(&v2p(9, 1, 1, None)), cmp(&a4(0, 1, None), &v2p(0, 0, 1, None)).0, cmp(&a4(2, 1, None), &v2p(0, 2, 1, None)).0).unwrap();
    std::fs::write(format!("{OUT}/results.md"), &o).unwrap();
    print!("{o}");
}

pub fn selftest() {
    // value_area: [1,2,8,2,1] 합 14 · 70% = 9.8 → POC 2 → 위아래 같으면 위 먼저(up ≥ dn) → 2..3 = 10 ≥ 9.8
    assert_eq!(value_area(&[1.0, 2.0, 8.0, 2.0, 1.0]), Some((2, 3, 2)));
    assert_eq!(value_area(&[5.0, 0.0, 0.0, 6.0]), Some((0, 3, 3))); // 빈 칸 건너뜀
    assert_eq!(value_area(&[0.0, 0.0]), None);
    // bounce: 레벨 100 · 위에서 접근(side +1) · x 1
    let mk = |hl: &[(f64, f64)]| K { h: hl.iter().map(|x| x.0).collect(), l: hl.iter().map(|x| x.1).collect(), c: hl.iter().map(|x| (x.0 + x.1) / 2.0).collect(), v: vec![1.0; hl.len()] };
    let k = mk(&[(103.0, 102.0), (100.5, 99.8), (100.6, 100.1), (101.2, 100.4)]);
    assert_eq!(bounce(&k, 0, 100.0, 1.0, 1.0), Out::Hit(1.0)); // 닿고 101 위로
    let k = mk(&[(103.0, 102.0), (100.5, 99.8), (100.2, 98.9)]);
    assert_eq!(bounce(&k, 0, 100.0, 1.0, 1.0), Out::Hit(0.0)); // 뚫고 99 아래
    let k = mk(&[(103.0, 102.0), (100.5, 99.8), (101.5, 98.5)]);
    assert_eq!(bounce(&k, 0, 100.0, 1.0, 1.0), Out::Excl); // 같은 분 둘 다
    let k = mk(&[(103.0, 102.0), (104.0, 101.0)]);
    assert_eq!(bounce(&k, 0, 100.0, 1.0, 1.0), Out::NoTouch);
    // a0: 끝·τ 그대로, 길이는 섞인 모음
    let ev = vec![Ev { s: 10, e: 19, tau: 21 }, Ev { s: 30, e: 59, tau: 60 }];
    let z = a0(&ev, 7);
    assert!(z.iter().zip(&ev).all(|(a, b)| a.e == b.e && a.tau == b.tau));
    let mut l: Vec<usize> = z.iter().map(|x| x.e - x.s + 1).collect(); l.sort();
    assert_eq!(l, vec![10, 30]);
    let z = a0p(&ev, &[5, 25, 40], 3); // 40 > e+1 = 20 인 첫 사건은 그 길이면 빠짐
    assert!(z.iter().all(|a| [5, 25, 40].contains(&(a.e - a.s + 1)) && a.s <= a.e));
    // levels: 상자 하나에 한 분(100~100.3 · 칸 0.1) → POC 칸 = 100.0 칸
    let k = K { h: vec![100.3; 5], l: vec![100.0; 5], c: vec![100.0; 5], v: vec![0.0, 0.0, 0.0, 0.0, 4.0] };
    let lv = levels(&k, &Ev { s: 0, e: 0, tau: 0 }).unwrap();
    assert!((lv[0] - 100.05).abs() < 1e-9 && lv[2] <= lv[0] && lv[1] >= lv[0], "{lv:?}");
    eprintln!("anchor selftest ok");
}
