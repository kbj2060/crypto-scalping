//! 원장식 물타기 꼬리 검정(2026-12-03) — 사전등록 docs/prereg/ledger_avgdown_tail_20261203.md
//!   avgdown <klines1m 폴더> : ETHUSDT 1분봉 2022-01~2026-09 무작위 진입 재생 → tmp/avgdown_20261203/results.md
use crate::Rng;
use std::fmt::Write as _;

const OUT: &str = "tmp/avgdown_20261203";
const F: f64 = 3.0; // 첫 명목/자본
const STEP: f64 = 0.004; // 40bp 마다 추가
const TP: f64 = 0.005; // 평단 +50bp
const TMAX: usize = 4320; // 72h
const MB: usize = 43_200; // 월 블록(30일)

struct K { h: Vec<f64>, l: Vec<f64>, c: Vec<f64>, t: Vec<i64> }

fn load(dir: &str) -> K {
    let c = duckdb::Connection::open_in_memory().unwrap();
    let mut st = c.prepare(&format!("select t, h, l, c from read_parquet('{dir}/ETHUSDT-1m-202[2-6]-*.parquet') order by t")).unwrap();
    let mut rows = st.query([]).unwrap();
    let mut k = K { h: vec![], l: vec![], c: vec![], t: vec![] };
    while let Some(r) = rows.next().unwrap() {
        k.t.push(r.get(0).unwrap()); k.h.push(r.get(1).unwrap()); k.l.push(r.get(2).unwrap()); k.c.push(r.get(3).unwrap());
    }
    k
}

#[derive(Clone, Copy)]
struct Arm { adds: usize, sl: f64, first: f64, eq: f64, fp: f64 } // sl = 다 찬 뒤 평단 손절(0 끔) · first = 첫 명목/자본 · eq = 계좌 손실 손절(0 끔) · fp = 첫 진입가 손절(0 끔)
const BASE: Arm = Arm { adds: 6, sl: 0.0, first: F, eq: 0.0, fp: 0.0 };
#[derive(Clone, Copy)]
struct Cost { mk: f64, tk: f64, thru: f64 }

/// 한 사이클: (자본 대비 수익, 끝 인덱스, 추가 횟수)
fn cycle(k: &K, t0: usize, s: f64, a: Arm, c: Cost) -> (f64, usize, usize) {
    let p0 = k.c[t0];
    let u0 = a.first / p0; // 자본 1 당 수량
    let (mut u, mut cost_basis, mut fee) = (u0, u0 * p0, a.first * c.mk);
    let (mut last, mut n) = (p0, 0usize);
    let pnl = |u: f64, cb: f64, p: f64| s * (u * p - cb);
    let end = (t0 + TMAX).min(k.c.len() - 1);
    for i in t0 + 1..=end {
        let prev = k.c[i - 1];
        let adv = if s > 0.0 { k.l[i] } else { k.h[i] };
        let fav = if s > 0.0 { k.h[i] } else { k.l[i] };
        let worse = |x: f64, y: f64| if s > 0.0 { x.min(y) } else { x.max(y) }; // 내게 더 나쁜 가격
        let mut touched = false;
        while n < a.adds {
            let lv = last * (1.0 - s * STEP);
            if s * (adv - lv * (1.0 - s * c.thru)) > 0.0 { break }
            let px = worse(lv, prev); // 갭이면 더 싸게(롱) 체결
            u += u0 / 3.0; cost_basis += u0 / 3.0 * px; fee += u0 / 3.0 * px * c.mk;
            last = px; n += 1; touched = true;
        }
        let vwap = cost_basis / u;
        let stop = if a.eq > 0.0 { Some((cost_basis - a.eq * s) / u) } // 평가 손실 = 자본 eq 인 가격
            else if a.fp > 0.0 { Some(p0 * (1.0 - s * a.fp)) }
            else if a.sl > 0.0 && n == a.adds { Some(vwap * (1.0 - s * a.sl)) } else { None };
        if let Some(lv) = stop {
            if s * (adv - lv) <= 0.0 {
                let px = worse(lv, prev);
                let r = pnl(u, cost_basis, px) - fee - u * px * c.tk;
                return (r.max(-1.0), i, n);
            }
        }
        if pnl(u, cost_basis, adv) <= -1.0 { return (-1.0, i, n) } // 파산
        if !touched {
            let lv = vwap * (1.0 + s * TP);
            if s * (fav - lv * (1.0 + s * c.thru)) >= 0.0 { return ((pnl(u, cost_basis, lv) - fee - u * lv * c.mk).max(-1.0), i, n) }
        }
    }
    ((pnl(u, cost_basis, k.c[end]) - fee - u * k.c[end] * c.tk).max(-1.0), end, n)
}

fn es1(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let m = (v.len() / 100).max(1);
    v[..m].iter().sum::<f64>() / m as f64
}
fn mean(v: &[f64]) -> f64 { v.iter().sum::<f64>() / v.len() as f64 }
fn q(v: &mut Vec<f64>, p: f64) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * p) as usize] }

pub fn run(a: &[String]) {
    std::fs::create_dir_all(OUT).unwrap();
    let k = load(&a[0]);
    let n = k.c.len();
    let gaps = k.t.windows(2).filter(|w| w[1] - w[0] != 60_000).count();
    let mut o = String::new();
    writeln!(o, "# 결과 원표 — 원장식 물타기 꼬리 (rtresearch avgdown)\n\n1분봉 {n} · 시간 불연속 {gaps}곳 · 첫 명목 {F}배 · 40bp 마다 1/3 추가 · 평단 +50bp 익절 · 72h\n").unwrap();
    let arms = [("B 물타기 없음", Arm { adds: 0, sl: 0.005, ..BASE }), ("A 원장식 물타기", Arm { adds: 6, sl: 0.005, ..BASE }), ("A2 물타기+넓은 손절", Arm { adds: 6, sl: 0.010, ..BASE })];
    let costs = [("엄격", Cost { mk: 2e-4, tk: 5e-4, thru: 0.0 }), ("통과 후보", Cost { mk: 0.0, tk: 4e-4, thru: 0.0 })];

    // ── 독립 진입 20,000 ──
    let mut rng = Rng(0xA7_D0_12_03);
    let ents: Vec<(usize, f64, f64)> = (0..20_000).map(|_| {
        let t = 240 + rng.next(n - TMAX - 241);
        let s = if rng.next(2) == 0 { 1.0 } else { -1.0 };
        let fade = if k.c[t] >= k.c[t - 240] { -1.0 } else { 1.0 };
        (t, s, fade)
    }).collect();
    for (cn, cost) in costs {
        for (sn, fade) in [("무작위 쪽", false), ("페이드 쪽(보조)", true)] {
            if fade && cn != "엄격" { continue }
            let res: Vec<Vec<(f64, usize, usize)>> = arms.iter().map(|&(_, a)| ents.iter().map(|&(t, s, f)| cycle(&k, t, if fade { f } else { s }, a, cost)).collect()).collect();
            writeln!(o, "\n## 독립 진입 20,000 — {cn} 비용 · {sn}\n\n| 팔 | 평균 %/사이클 | 승률 | 물타기 발생 | 중앙 보유(분) | 1% 분위 | 0.1% 분위 | ES1% | 손실≥10% | 손실≥30% | 파산 |\n|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
            for (j, (an, _)) in arms.iter().enumerate() {
                let r: Vec<f64> = res[j].iter().map(|x| x.0).collect();
                let mut hold: Vec<f64> = res[j].iter().zip(&ents).map(|(x, e)| (x.1 - e.0) as f64).collect();
                let cnt = |f: &dyn Fn(f64) -> bool| r.iter().filter(|&&x| f(x)).count();
                writeln!(o, "| {an} | {:+.3} | {:.1}% | {:.1}% | {:.0} | {:+.1}% | {:+.1}% | {:+.2}% | {} | {} | {} |", 100.0 * mean(&r),
                    100.0 * cnt(&|x| x > 0.0) as f64 / r.len() as f64, 100.0 * res[j].iter().filter(|x| x.2 > 0).count() as f64 / r.len() as f64,
                    q(&mut hold, 0.5), 100.0 * q(&mut r.clone(), 0.01), 100.0 * q(&mut r.clone(), 0.001), 100.0 * es1(&mut r.clone()),
                    cnt(&|x| x <= -0.10), cnt(&|x| x <= -0.30), cnt(&|x| x <= -0.999)).unwrap();
            }
            // V1·V2: 월 블록 부트스트랩 (A vs B, A2 vs B)
            let months = n / MB + 1;
            let mut by: Vec<Vec<usize>> = vec![vec![]; months];
            for (i, e) in ents.iter().enumerate() { by[e.0 / MB].push(i) }
            for j in 1..3 {
                let est_d = mean(&res[j].iter().zip(&res[0]).map(|(x, y)| x.0 - y.0).collect::<Vec<_>>());
                let est_r = es1(&mut res[j].iter().map(|x| x.0).collect()) / es1(&mut res[0].iter().map(|x| x.0).collect());
                let mut r2 = Rng(0xB00 + j as u64);
                let (mut bd, mut br) = (Vec::new(), Vec::new());
                for _ in 0..2000 {
                    let (mut va, mut vb) = (Vec::new(), Vec::new());
                    for _ in 0..months { for &i in &by[r2.next(months)] { va.push(res[j][i].0); vb.push(res[0][i].0) } }
                    bd.push(mean(&va.iter().zip(&vb).map(|(x, y)| x - y).collect::<Vec<_>>()));
                    br.push(es1(&mut va) / es1(&mut vb));
                }
                writeln!(o, "\n{} − B: 평균 차 {:+.3}%/사이클 [{:+.3}, {:+.3}] · ES1% 비 {est_r:.2} [{:.2}, {:.2}]", arms[j].0, 100.0 * est_d,
                    100.0 * q(&mut bd, 0.025), 100.0 * q(&mut bd, 0.975), q(&mut br, 0.025), q(&mut br, 0.975)).unwrap();
            }
            if cn == "엄격" && !fade {
                writeln!(o, "\n연도별(엄격·무작위 쪽) 평균 %/사이클 · ES1%:\n\n| 연도 | n | B 평균 | A 평균 | B ES1% | A ES1% |\n|---|---|---|---|---|---|").unwrap();
                for y in 2022..=2026 {
                    let ys = |t: usize| { let d = k.t[t] / 86_400_000; 1970 + (d as f64 / 365.2425) as i64 };
                    let idx: Vec<usize> = (0..ents.len()).filter(|&i| ys(ents[i].0) == y).collect();
                    let g = |j: usize| -> Vec<f64> { idx.iter().map(|&i| res[j][i].0).collect() };
                    writeln!(o, "| {y} | {} | {:+.3}% | {:+.3}% | {:+.2}% | {:+.2}% |", idx.len(), 100.0 * mean(&g(0)), 100.0 * mean(&g(1)), 100.0 * es1(&mut g(0)), 100.0 * es1(&mut g(1))).unwrap();
                }
            }
        }
    }

    // ── V3 연속 계좌 200개(엄격·무작위 쪽) ──
    writeln!(o, "\n## V3 연속 계좌 200개(엄격 · 2022-01~2026-09 복리)\n\n| 팔 | 낙폭≥50% 계좌 | 파산 계좌 | 중앙 최대 낙폭 | 중앙 최종 자본(시작 1) | 중앙 사이클 수 |\n|---|---|---|---|---|---|").unwrap();
    let mut dd50 = [0usize; 3];
    for (j, &(an, arm)) in arms.iter().enumerate() {
        let (mut mdds, mut fins, mut ncs, mut ruin) = (Vec::new(), Vec::new(), Vec::new(), 0);
        for seed in 0..200u64 {
            let mut r = Rng(0x5E0_0000 + seed * 7919 + 1);
            let (mut eq, mut peak, mut mdd, mut t, mut nc) = (1.0f64, 1.0f64, 0.0f64, r.next(240), 0);
            while t + 1 < n - 1 {
                let s = if r.next(2) == 0 { 1.0 } else { -1.0 };
                let (ret, e, _) = cycle(&k, t, s, arm, costs[0].1);
                eq *= 1.0 + ret; nc += 1;
                peak = peak.max(eq); mdd = mdd.max(1.0 - eq / peak);
                if eq <= 1e-6 { ruin += 1; break }
                t = e + r.next(241);
            }
            mdds.push(mdd); fins.push(eq); ncs.push(nc as f64);
        }
        dd50[j] = mdds.iter().filter(|&&m| m >= 0.5).count();
        writeln!(o, "| {an} | {}/200 | {ruin}/200 | {:.1}% | {:.3} | {:.0} |", dd50[j], 100.0 * q(&mut mdds, 0.5), q(&mut fins, 0.5), q(&mut ncs, 0.5)).unwrap();
    }
    // ── 사후 진단(사전등록 밖): 체결 가정·평균 회귀 몫 ──
    writeln!(o, "\n## 사후 진단(사전등록 밖) — 엄격 비용 · 무작위 쪽 · 같은 20,000 진입\n\n| 경우 | B 평균 | A 평균 | A−B [95%] | A 승률 | A 손실≥10% |\n|---|---|---|---|---|---|").unwrap();
    let shuf = shuffled(&k);
    let walk = {
        let mut r = Rng(0x3A1C);
        let mut c = vec![2000.0f64];
        for _ in 1..n { let z = (0..12).map(|_| r.next(1_000_001) as f64 / 1e6).sum::<f64>() - 6.0; c.push(c.last().unwrap() * (1.0 + 5e-4 * z)) }
        K { h: c.clone(), l: c.clone(), t: k.t.clone(), c }
    };
    for (dn, kk, thru, zc) in [("합성 무작위 걸음(σ 5bp/분·꼬리 없음) · 비용 0", &walk, 0.0, true), ("수익 순서 섞기 · 닿음 · 비용 0", &shuf, 0.0, true)] {
        let c = Cost { mk: 0.0, tk: 0.0, thru };
        let _ = zc;
        let rb: Vec<f64> = ents.iter().map(|&(t, s, _)| cycle(kk, t, s, arms[0].1, c).0).collect();
        let ra: Vec<f64> = ents.iter().map(|&(t, s, _)| cycle(kk, t, s, arms[1].1, c).0).collect();
        let sd = |v: &[f64]| (v.iter().map(|x| (x - mean(v)).powi(2)).sum::<f64>() / v.len() as f64).sqrt() / (v.len() as f64).sqrt();
        writeln!(o, "| {dn} | {:+.3}% ±{:.3} | {:+.3}% ±{:.3} | - | {:.1}% | {} |", 100.0 * mean(&rb), 100.0 * sd(&rb), 100.0 * mean(&ra), 100.0 * sd(&ra),
            100.0 * ra.iter().filter(|&&x| x > 0.0).count() as f64 / ra.len() as f64, ra.iter().filter(|&&x| x <= -0.1).count()).unwrap();
    }
    for (dn, kk, thru) in [("관통 2bp", &k, 2e-4), ("관통 5bp", &k, 5e-4), ("수익 순서 섞기(월 안) · 닿음", &shuf, 0.0), ("수익 순서 섞기 · 관통 2bp", &shuf, 2e-4)] {
        let c = Cost { mk: 2e-4, tk: 5e-4, thru };
        let rb: Vec<f64> = ents.iter().map(|&(t, s, _)| cycle(kk, t, s, arms[0].1, c).0).collect();
        let ra: Vec<f64> = ents.iter().map(|&(t, s, _)| cycle(kk, t, s, arms[1].1, c).0).collect();
        let months = n / MB + 1;
        let mut by: Vec<Vec<usize>> = vec![vec![]; months];
        for (i, e) in ents.iter().enumerate() { by[e.0 / MB].push(i) }
        let mut r2 = Rng(0xD1A6);
        let mut bd: Vec<f64> = (0..2000).map(|_| { let mut v = Vec::new(); for _ in 0..months { for &i in &by[r2.next(months)] { v.push(ra[i] - rb[i]) } } mean(&v) }).collect();
        writeln!(o, "| {dn} | {:+.3}% | {:+.3}% | {:+.3} [{:+.3}, {:+.3}] | {:.1}% | {} |", 100.0 * mean(&rb), 100.0 * mean(&ra), 100.0 * (mean(&ra) - mean(&rb)),
            100.0 * q(&mut bd, 0.025), 100.0 * q(&mut bd, 0.975), 100.0 * ra.iter().filter(|&&x| x > 0.0).count() as f64 / ra.len() as f64, ra.iter().filter(|&&x| x <= -0.1).count()).unwrap();
    }
    writeln!(o, "\n연속 계좌(엄격) 관통 체결 감도 — A 원장식 물타기, 시드 200:\n\n| 관통 | 낙폭≥50% | 중앙 최대 낙폭 | 중앙 최종 자본 |\n|---|---|---|---|").unwrap();
    for thru in [2e-4, 5e-4] {
        let (mut mdds, mut fins) = (Vec::new(), Vec::new());
        for seed in 0..200u64 {
            let mut r = Rng(0x5E0_0000 + seed * 7919 + 1);
            let (mut eq, mut peak, mut mdd, mut t) = (1.0f64, 1.0f64, 0.0f64, r.next(240));
            while t + 1 < n - 1 {
                let s = if r.next(2) == 0 { 1.0 } else { -1.0 };
                let (ret, e, _) = cycle(&k, t, s, arms[1].1, Cost { mk: 2e-4, tk: 5e-4, thru });
                eq *= 1.0 + ret; peak = peak.max(eq); mdd = mdd.max(1.0 - eq / peak);
                if eq <= 1e-6 { break }
                t = e + r.next(241);
            }
            mdds.push(mdd); fins.push(eq);
        }
        writeln!(o, "| {:.0}bp | {}/200 | {:.1}% | {:.4} |", thru * 1e4, mdds.iter().filter(|&&m| m >= 0.5).count(), 100.0 * q(&mut mdds, 0.5), q(&mut fins, 0.5)).unwrap();
    }
    std::fs::write(format!("{OUT}/results.md"), &o).unwrap();
    print!("{o}");
}

/// 월(30일) 안에서 1분 수익 순서를 섞은 경로 — 변동성·꼬리 길이는 두고 평균 회귀·추세만 지운다. 고·저는 그 분의 종가 대비 비율 그대로.
fn shuffled(k: &K) -> K {
    let n = k.c.len();
    let mut idx: Vec<usize> = (1..n).collect();
    let mut r = Rng(0x5A1F);
    for blk in idx.chunks_mut(MB) {
        for i in (1..blk.len()).rev() { let j = r.next(i + 1); blk.swap(i, j) }
    }
    let mut o = K { h: vec![k.h[0]], l: vec![k.l[0]], c: vec![k.c[0]], t: k.t.clone() };
    for &j in &idx {
        let c = o.c.last().unwrap() * k.c[j] / k.c[j - 1];
        o.h.push(c * k.h[j] / k.c[j]); o.l.push(c * k.l[j] / k.c[j]); o.c.push(c);
    }
    o
}

pub fn selftest() {
    // 롱: 100 → 99.6(추가 1) → 평단 +50bp 위로 가면 익절. 가격 경로를 손으로 만든다.
    let mk = |c: Vec<f64>| K { h: c.clone(), l: c.clone(), t: (0..c.len() as i64).map(|i| i * 60_000).collect(), c };
    let zero = Cost { mk: 0.0, tk: 0.0, thru: 0.0 };
    let k = mk(vec![100.0, 99.6, 100.5]);
    let (r, e, n) = cycle(&k, 0, 1.0, Arm { adds: 6, sl: 0.005, ..BASE }, zero);
    let (u0, ua) = (0.03, 0.01); // F/100, 1/3
    let vw = (u0 * 100.0 + ua * 99.6) / (u0 + ua);
    assert_eq!((e, n), (2, 1));
    assert!((r - (u0 + ua) * (vw * 1.005 - vw)).abs() < 1e-12, "{r}");
    // 물타기 없음: −50bp 손절 → 자본 −1.5%
    let k = mk(vec![100.0, 99.0]);
    let (r, _, _) = cycle(&k, 0, 1.0, Arm { adds: 0, sl: 0.005, ..BASE }, zero);
    assert!((r + 0.015).abs() < 1e-9, "B 손절 {r}");
    // 숏 거울: 100 → 100.4(추가) → 99.7 아래면 익절
    let k = mk(vec![100.0, 100.4, 99.6]);
    let (r, e, n) = cycle(&k, 0, -1.0, Arm { adds: 6, sl: 0.005, ..BASE }, zero);
    assert_eq!((e, n), (2, 1));
    assert!(r > 0.0);
    // 파산: 9배에서 −12% → −100% 고정
    let k = mk((0..200).map(|i| 100.0 - i as f64 * 0.2).collect());
    let (r, _, _) = cycle(&k, 0, 1.0, Arm { adds: 6, sl: 0.5, ..BASE }, zero);
    assert_eq!(r, -1.0);
    println!("avgdown selftest ok");
}

/// 연속 계좌 200개: (최대 낙폭들, 최종 자본들)
fn accounts(k: &K, arm: Arm, c: Cost) -> (Vec<f64>, Vec<f64>) {
    let n = k.c.len();
    let (mut mdds, mut fins) = (Vec::new(), Vec::new());
    for seed in 0..200u64 {
        let mut r = Rng(0x5E0_0000 + seed * 7919 + 1);
        let (mut eq, mut peak, mut mdd, mut t) = (1.0f64, 1.0f64, 0.0f64, r.next(240));
        while t + 1 < n - 1 {
            let s = if r.next(2) == 0 { 1.0 } else { -1.0 };
            let (ret, e, _) = cycle(k, t, s, arm, c);
            eq *= 1.0 + ret; peak = peak.max(eq); mdd = mdd.max(1.0 - eq / peak);
            if eq <= 1e-6 { break }
            t = e + r.next(241);
        }
        mdds.push(mdd); fins.push(eq);
    }
    (mdds, fins)
}

/// 사전등록 avgdown_final_stop_shape_20261203 (가): 손절 모양 8팔 · 관통 2bp · 엄격 비용
pub fn stops(a: &[String]) {
    std::fs::create_dir_all(OUT).unwrap();
    let k = load(&a[0]);
    let n = k.c.len();
    let c = Cost { mk: 2e-4, tk: 5e-4, thru: 2e-4 };
    let arms = [
        ("V0 다 찬 뒤 평단 −50bp", Arm { sl: 0.005, ..BASE }),
        ("E3 계좌 −3%", Arm { eq: 0.03, ..BASE }),
        ("E5 계좌 −5%", Arm { eq: 0.05, ..BASE }),
        ("E10 계좌 −10%", Arm { eq: 0.10, ..BASE }),
        ("P2 첫 진입가 −2%", Arm { fp: 0.02, ..BASE }),
        ("P3 첫 진입가 −3%", Arm { fp: 0.03, ..BASE }),
        ("P5 첫 진입가 −5%", Arm { fp: 0.05, ..BASE }),
        ("RB2 총 2배 + 첫 진입가 −5%", Arm { first: 2.0 / 3.0, fp: 0.05, ..BASE }),
    ];
    let mut rng = Rng(0xA7_D0_12_03); // 앞 검정과 같은 진입
    let ents: Vec<(usize, f64)> = (0..20_000).map(|_| {
        let t = 240 + rng.next(n - TMAX - 241);
        (t, if rng.next(2) == 0 { 1.0 } else { -1.0 })
    }).collect();
    let months = n / MB + 1;
    let mut by: Vec<Vec<usize>> = vec![vec![]; months];
    for (i, e) in ents.iter().enumerate() { by[e.0 / MB].push(i) }
    let res: Vec<Vec<(f64, usize, usize)>> = arms.iter().map(|&(_, a)| ents.iter().map(|&(t, s)| cycle(&k, t, s, a, c)).collect()).collect();
    let mut o = String::new();
    writeln!(o, "# 결과 원표 (가) — 마지막 손절 모양 · 무작위 진입 20,000 · ETHUSDT 1분 2022-01~2026-09 · 관통 2bp · 엄격 비용\n\n\
| 팔 | 평균 %/사이클 | V0 대비 [95%] | 승률 | 손절 발동 | 중앙 보유(분) | ES1% | 최악 | 손실≥5% | 계좌 중앙 최종 | 계좌 낙폭≥50% | 계좌 중앙 최대 낙폭 | 후보(ES1% > −5%) |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|").unwrap();
    for (j, &(an, arm)) in arms.iter().enumerate() {
        let r: Vec<f64> = res[j].iter().map(|x| x.0).collect();
        let d: Vec<f64> = r.iter().zip(&res[0]).map(|(x, y)| x - y.0).collect();
        let mut r2 = Rng(0xB0B + j as u64);
        let mut bd: Vec<f64> = (0..2000).map(|_| { let mut v = Vec::new(); for _ in 0..months { for &i in &by[r2.next(months)] { v.push(d[i]) } } mean(&v) }).collect();
        // 손절 발동 = 72h 전에 끝났고 손실이며 익절 수준이 아님(익절은 + 이므로 손실 = 손절·파산)
        let stopped = res[j].iter().zip(&ents).filter(|(x, e)| x.0 < 0.0 && x.1 < (e.0 + TMAX).min(n - 1)).count();
        let mut hold: Vec<f64> = res[j].iter().zip(&ents).map(|(x, e)| (x.1 - e.0) as f64).collect();
        let es = es1(&mut r.clone());
        let (mut mdds, mut fins) = accounts(&k, arm, c);
        writeln!(o, "| {an} | {:+.3} | {:+.3} [{:+.3}, {:+.3}] | {:.1}% | {:.1}% | {:.0} | {:+.2}% | {:+.2}% | {:.2}% | {:.4} | {}/200 | {:.1}% | {} |",
            100.0 * mean(&r), 100.0 * mean(&d), 100.0 * q(&mut bd, 0.025), 100.0 * q(&mut bd, 0.975),
            100.0 * r.iter().filter(|&&x| x > 0.0).count() as f64 / r.len() as f64, 100.0 * stopped as f64 / r.len() as f64, q(&mut hold, 0.5),
            100.0 * es, 100.0 * r.iter().cloned().fold(f64::MAX, f64::min), 100.0 * r.iter().filter(|&&x| x <= -0.05).count() as f64 / r.len() as f64,
            q(&mut fins, 0.5), mdds.iter().filter(|&&m| m >= 0.5).count(), 100.0 * q(&mut mdds, 0.5), if es > -0.05 { "예" } else { "아니오" }).unwrap();
    }
    std::fs::write(format!("{OUT}/stops.md"), &o).unwrap();
    print!("{o}");
}
