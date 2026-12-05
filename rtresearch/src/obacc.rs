//! 화면 오더블록 «버팀/깨짐» 정확도(2026-12-05 사용자 «저항 OB 15m 정확도 다시») -- rtui/src/ovl.rs ob_calc 판정을 그대로 옮김(2026-12-05 main ba7e5f36):
//!   M초 봉 · 앞뒤 50봉 스윙을 종가로 깬 돌파의 출발 봉 = 존 · 100봉 안 첫 닿음 → 종가가 먼 끝 너머 = 깨짐 / 가까운 끝에서 ATR14 만큼 되밀림 = 버팀 · 100봉 안 둘 다 없음 = 미결.
//!   위약 = 같은 존을 생성 때 ATR14 만큼 옆으로(시드 부호 · 생성 종가 기준 같은 쪽 유지) 옮긴 «옆 띠» -- 같은 판정.
//!   obacc <klines1m> <klines1m_daily>
use crate::{boot, Rng};
use crate::anchor::K;

const N: usize = 50;
const LIFE: usize = 100;
struct Bo { t: i64, h: f64, l: f64, c: f64 }

fn bars(k: &K, m: i64) -> Vec<Bo> {
    let mut b: Vec<Bo> = vec![];
    for i in 0..k.c.len() {
        let t = crate::anchor::T0 / 1000 + 60 * i as i64;
        let t = t - t % m;
        match b.last_mut() { Some(x) if x.t == t => { x.h = x.h.max(k.h[i]); x.l = x.l.min(k.l[i]); x.c = k.c[i]; } _ => b.push(Bo { t, h: k.h[i], l: k.l[i], c: k.c[i] }) }
    }
    b
}
/// (방향 d, 생성 봉 t, lo, hi) -- ovl.rs ob_calc 의 존 찾기 그대로
fn zones(b: &[Bo]) -> Vec<(i8, usize, f64, f64)> {
    let closed = b.len().saturating_sub(1);
    let piv = |p: usize, hi: bool| (p - N..=p + N).all(|j| if hi { b[j].h <= b[p].h } else { b[j].l >= b[p].l });
    let (mut out, mut top, mut top_i, mut top_x, mut btm, mut btm_i, mut btm_x) = (vec![], 0.0, 0usize, true, 0.0, 0usize, true);
    for t in 0..closed {
        if t >= 2 * N { let p = t - N; if piv(p, true) { (top, top_i, top_x) = (b[p].h, p, false); } if piv(p, false) { (btm, btm_i, btm_x) = (b[p].l, p, false); } }
        if !top_x && b[t].c > top { let mut k = t - 1; if t - top_i > 1 { k = top_i + 1; for j in k..t { if b[j].l <= b[k].l { k = j; } } } out.push((1, t, b[k].l, b[k].h)); top_x = true; }
        if !btm_x && b[t].c < btm { let mut k = t - 1; if t - btm_i > 1 { k = btm_i + 1; for j in k..t { if b[j].h >= b[k].h { k = j; } } } out.push((-1, t, b[k].l, b[k].h)); btm_x = true; }
    }
    out
}
/// ob_calc 판정: Some(1) 버팀 · Some(0) 깨짐 · None 미결/안 닿음
fn verdict(b: &[Bo], tr: &[f64], d: i8, k: usize, lo: f64, hi: f64) -> Option<u8> {
    let n = b.len();
    let closed = n.saturating_sub(1);
    let ti = (k + 1..n.min(k + 1 + LIFE)).find(|&j| if d > 0 { b[j].l <= hi } else { b[j].h >= lo })?;
    let j0 = ti.saturating_sub(13);
    let a: f64 = tr[j0..=ti].iter().map(|v| v / (ti - j0 + 1) as f64).sum();
    for x in &b[ti..closed.min(ti + 1 + LIFE)] {
        if if d > 0 { x.c < lo } else { x.c > hi } { return Some(0); }
        if x.t > b[ti].t && if d > 0 { x.h >= hi + a } else { x.l <= lo - a } { return Some(1); }
    }
    None
}

pub fn run(a: &[String]) {
    let k = crate::anchor::load_pub(&a[0], &a[1]);
    let yr = |t: i64| if t < 1_735_689_600 { "2024" } else if t < 1_767_225_600 { "2025" } else { "2026" };
    println!("# 화면 OB 버팀 정확도 (rtui ovl.rs ob_calc 판정) · ETH 2024-01-01 ~ 2026-11-16\n");
    println!("| 봉 | 쪽 | 기간 | 존 | 판정 난 것 | 버팀 | 옆 띠 버팀 | Δ (95% 범위) |\n|---|---|---|---|---|---|---|---|");
    for (m, tf) in [(900i64, "15m"), (300, "5m")] {
        let b = bars(&k, m);
        let tr: Vec<f64> = (0..b.len()).map(|i| if i > 0 { b[i].h.max(b[i - 1].c) - b[i].l.min(b[i - 1].c) } else { b[i].h - b[i].l }).collect();
        let atr = |i: usize| { let j0 = i.saturating_sub(13); tr[j0..=i].iter().sum::<f64>() / (i - j0 + 1) as f64 };
        let mut rng = Rng(0x0B0B_15);
        let mut rec: Vec<(i8, &str, usize, Option<u8>, Option<u8>)> = vec![]; // (d, 해, 날, 실제, 옆 띠)
        for (d, t, lo, hi) in zones(&b) {
            let real = verdict(&b, &tr, d, t, lo, hi);
            let s = atr(t) * if rng.next(2) == 0 { 1.0 } else { -1.0 };
            let same = |q: f64| if d > 0 { hi + q < b[t].c } else { lo + q > b[t].c }; // 지지 = 아래 · 저항 = 위 유지
            let pl = [s, -s].into_iter().find(|&q| same(q)).and_then(|q| verdict(&b, &tr, d, t, lo + q, hi + q));
            rec.push((d, yr(b[t].t), (b[t].t / 86_400) as usize, real, pl));
        }
        for d in [-1i8, 1] {
            for p in ["전체", "2024", "2025", "2026"] {
                let rs: Vec<_> = rec.iter().filter(|r| r.0 == d && (p == "전체" || r.1 == p)).collect();
                let dec: Vec<_> = rs.iter().filter(|r| r.3.is_some()).collect();
                let hold = dec.iter().filter(|r| r.3 == Some(1)).count();
                let pdec: Vec<_> = rs.iter().filter(|r| r.4.is_some()).collect();
                let phold = pdec.iter().filter(|r| r.4 == Some(1)).count();
                let mut days: Vec<usize> = rs.iter().map(|r| r.2).collect(); days.sort(); days.dedup();
                let v: Vec<[f64; 4]> = days.iter().map(|&dd| {
                    let mut x = [0.0; 4];
                    for r in rs.iter().filter(|r| r.2 == dd) { if let Some(o) = r.3 { x[0] += o as f64; x[1] += 1.0 } if let Some(o) = r.4 { x[2] += o as f64; x[3] += 1.0 } }
                    x }).filter(|x| x[1] > 0.0 || x[3] > 0.0).collect();
                let (e, _, l, h) = if v.iter().map(|x| x[1]).sum::<f64>() > 0.0 { boot(&v) } else { (f64::NAN, 0.0, f64::NAN, f64::NAN) };
                println!("| {tf} | {} | {p} | {} | {} | {:.1}% ({hold}/{}) | {:.1}% ({phold}/{}) | {:+.1}%p ({:+.1} ~ {:+.1}) |",
                    if d < 0 { "저항" } else { "지지" }, rs.len(), dec.len(), 100.0 * hold as f64 / dec.len().max(1) as f64, dec.len(),
                    100.0 * phold as f64 / pdec.len().max(1) as f64, pdec.len(), 100.0 * e, 100.0 * l, 100.0 * h);
            }
        }
    }
}

pub fn selftest() {
    // 깨짐: 저항 존 [100, 101] · 닿은 뒤 종가 101.5 → 0 / 버팀: 닿은 뒤 저가가 100 − ATR 아래 → 1
    let mk = |v: &[(f64, f64, f64)]| v.iter().enumerate().map(|(i, &(h, l, c))| Bo { t: i as i64, h, l, c }).collect::<Vec<_>>();
    let b = mk(&[(99.0, 98.0, 98.5), (100.2, 99.0, 100.0), (101.8, 100.0, 101.5), (102.0, 101.0, 101.5)]);
    let tr = vec![1.0; 4];
    assert_eq!(verdict(&b, &tr, -1, 0, 100.0, 101.0), Some(0));
    let b = mk(&[(99.0, 98.0, 98.5), (100.2, 99.0, 99.5), (99.5, 98.5, 98.8), (99.0, 98.0, 98.2)]);
    assert_eq!(verdict(&b, &tr, -1, 0, 100.0, 101.0), Some(1));
    eprintln!("obacc selftest ok");
}
