//! 실원장 ETH 재량 진입 자동화(2026-12-03) — 사전등록 docs/prereg/ledger_footprint_discretion_automation_20261203.md
//!   ledger <원장.jsonl> <lake coin=ETH 폴더> : P1 시점 실력 · P2 복제 AUC · P3 자동 신호 · 보조 → tmp/ledger_fp_20261203/results.md
use crate::{boot, Rng};
use serde_json::Value;
use std::collections::HashMap;
use std::fmt::Write as _;

pub(crate) const D0: i64 = 1_789_430_400 / 60; // 2026-09-15 00:00 UTC (분)
pub(crate) const SPLIT: i64 = 1_794_355_200 / 60; // 2026-11-11 — 설계 | 시험
pub(crate) const D1: i64 = 1_796_169_600 / 60; // 2026-12-02 — 테이프 끝
pub(crate) const NF: usize = 11;
const FN: [&str; NF] = ["d1", "d5", "d15", "r15", "r60", "r240", "pos4h", "poc4h", "absorb", "whale15", "vol5"];
const OUT: &str = "tmp/ledger_fp_20261203";

pub(crate) struct Bars { pub c: Vec<f64>, pub hi: Vec<f64>, pub lo: Vec<f64>, pub b: Vec<f64>, pub s: Vec<f64>, pub wb: Vec<f64>, pub ws: Vec<f64>, pub bad: Vec<bool>, pub poc: Vec<f64>, pub sig: Vec<f64>, pub n: Vec<f64> }

pub(crate) fn load(lake: &str) -> Bars {
    let n = (D1 - D0) as usize;
    let c = duckdb::Connection::open_in_memory().unwrap();
    let src = format!("read_parquet('{lake}/date=*/*.parquet')");
    let (mut cl, mut hi, mut lo) = (vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n]);
    let (mut b, mut s, mut wb, mut ws, mut nn) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut st = c.prepare(&format!(
        "select ts_sec, sum(price_bin*(buy_qty+sell_qty))/sum(buy_qty+sell_qty)*0.1, min(price_bin)*0.1, max(price_bin)*0.1, \
         sum(buy_qty), sum(sell_qty), sum(coalesce(whale_buy_qty,0)), sum(coalesce(whale_sell_qty,0)), sum(coalesce(buy_n,0)+coalesce(sell_n,0))::DOUBLE \
         from {src} where buy_qty+sell_qty>0 group by 1 order by 1")).unwrap();
    let mut rows = st.query([]).unwrap();
    while let Some(r) = rows.next().unwrap() {
        let t: i64 = r.get(0).unwrap();
        let m = t.div_euclid(60) - D0;
        if m < 0 || m >= n as i64 { continue }
        let m = m as usize;
        let g = |k: usize| -> f64 { r.get(k).unwrap() };
        cl[m] = g(1); // 초 순서라 마지막 초가 남는다
        hi[m] = if hi[m].is_nan() { g(3) } else { hi[m].max(g(3)) };
        lo[m] = if lo[m].is_nan() { g(2) } else { lo[m].min(g(2)) };
        b[m] += g(4); s[m] += g(5); wb[m] += g(6); ws[m] += g(7); nn[m] += g(8);
    }
    // 빈 분: 직전 종가 이어 쓰기 · 연속 5분 이상 빈 분 = 구멍
    let mut bad = vec![false; n];
    let mut run = 0usize;
    for m in 0..n {
        if cl[m].is_nan() {
            run += 1;
            if m > 0 { cl[m] = cl[m - 1]; hi[m] = cl[m]; lo[m] = cl[m]; }
            if run >= 5 { for k in m + 1 - run..=m { bad[k] = true } }
        } else { run = 0 }
    }
    // POC: 직전 240분 $1 칸 거래량 최대
    let mut vb: HashMap<usize, Vec<(i64, f64)>> = HashMap::new();
    let mut st = c.prepare(&format!("select ts_sec//60, price_bin//10, sum(buy_qty+sell_qty) from {src} group by 1,2")).unwrap();
    let mut rows = st.query([]).unwrap();
    while let Some(r) = rows.next().unwrap() {
        let m = r.get::<_, i64>(0).unwrap() - D0;
        if m >= 0 && m < n as i64 { vb.entry(m as usize).or_default().push((r.get(1).unwrap(), r.get(2).unwrap())) }
    }
    let mut h: HashMap<i64, f64> = HashMap::new();
    let mut poc = vec![f64::NAN; n];
    for m in 0..n {
        for &(k, v) in vb.get(&m).map(|x| x.as_slice()).unwrap_or(&[]) { *h.entry(k).or_default() += v }
        if m >= 240 {
            for &(k, v) in vb.get(&(m - 240)).map(|x| x.as_slice()).unwrap_or(&[]) { *h.entry(k).or_default() -= v }
        }
        poc[m] = h.iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap().then(b.0.cmp(a.0))).map(|(k, _)| *k as f64 + 0.5).unwrap_or(f64::NAN);
    }
    // σ: 직전 1440분 1분 로그수익 표준편차
    let mut sig = vec![f64::NAN; n];
    let (mut s1, mut s2) = (0.0, 0.0);
    for m in 1..n {
        let r = (cl[m] / cl[m - 1]).ln();
        let r = if r.is_finite() { r } else { 0.0 };
        s1 += r; s2 += r * r;
        if m > 1440 {
            let o = (cl[m - 1440] / cl[m - 1441]).ln();
            let o = if o.is_finite() { o } else { 0.0 };
            s1 -= o; s2 -= o * o;
            sig[m] = ((s2 - s1 * s1 / 1440.0) / 1439.0).max(1e-12).sqrt();
        }
    }
    Bars { c: cl, hi, lo, b, s, wb, ws, bad, poc, sig, n: nn }
}

impl Bars {
    pub(crate) fn n(&self) -> usize { self.c.len() }
    /// 피쳐 창(τ−1439..τ — σ·vol5 가 24h 를 봄) 과 라벨 창(τ+1..τ+h) 모두 구멍 없음
    pub(crate) fn ok(&self, t: usize, h: usize) -> bool {
        t >= 1440 && t + h < self.n() && !self.bad[t - 239..=t + h].iter().any(|&x| x) && self.c[t].is_finite() && self.sig[t].is_finite() && self.poc[t].is_finite()
    }
    pub(crate) fn lab(&self, t: usize, h: usize, s: f64) -> f64 { (self.c[t + h] / self.c[t] - 1.0) * s * 1e4 }
    pub(crate) fn dlt(&self, t: usize, k: usize) -> f64 {
        let (b, s): (f64, f64) = (self.b[t + 1 - k..=t].iter().sum(), self.s[t + 1 - k..=t].iter().sum());
        if b + s > 0.0 { (b - s) / (b + s) } else { 0.0 }
    }
    pub(crate) fn feat(&self, t: usize, s: f64) -> [f64; NF] {
        let p = self.c[t];
        let r = |k: usize| (p / self.c[t - k] - 1.0) * s / (self.sig[t] * (k as f64).sqrt());
        let (mut hi, mut lo) = (f64::MIN, f64::MAX);
        for k in t - 239..=t { hi = hi.max(self.hi[k]); lo = lo.min(self.lo[k]) }
        let pos = if hi > lo { if s > 0.0 { (hi - p) / (hi - lo) } else { (p - lo) / (hi - lo) } } else { 0.5 };
        let poc = (self.poc[t] - p) / p / (self.sig[t] * 240f64.sqrt()) * s;
        let d5 = self.dlt(t, 5);
        let absorb = if (p / self.c[t - 5] - 1.0) * s >= 0.0 { -d5 * s } else { 0.0 };
        let (wb, ws): (f64, f64) = (self.wb[t - 14..=t].iter().sum(), self.ws[t - 14..=t].iter().sum());
        let wh = if wb + ws > 0.0 { (wb - ws) / (wb + ws) * s } else { 0.0 };
        let v5 = |e: usize| -> f64 { (e - 4..=e).map(|k| self.b[k] + self.s[k]).sum() };
        let mut vs: Vec<f64> = (0..288).map(|j| v5(t - 5 * j)).collect();
        vs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let vol = ((v5(t) + 1e-9) / (vs[144] + 1e-9)).ln();
        [self.dlt(t, 1) * s, d5 * s, self.dlt(t, 15) * s, r(15), r(60), r(240), pos, poc, absorb, wh, vol]
    }
}

struct Entry { t: usize, s: f64, real_bp: f64, p1: f64, pv: f64, px: f64, tx: usize }

fn entries(path: &str, bars: &Bars) -> Vec<Entry> {
    let txt = std::fs::read_to_string(path).unwrap();
    let mut v = Vec::new();
    for line in txt.lines().filter(|l| !l.trim().is_empty()) {
        let j: Value = serde_json::from_str(line).unwrap();
        if !j["symbol"].as_str().unwrap_or("").starts_with("ETH") || j["closed"].as_bool() != Some(true) { continue }
        let s = match j["side"].as_str() { Some("LONG") => 1.0, Some("SHORT") => -1.0, _ => continue };
        let ms = j["entry_time"].as_i64().unwrap();
        let t = ms.div_euclid(60_000) - 1 - D0; // 진입 분의 직전(마감) 분
        if t < 0 || t >= bars.n() as i64 { continue }
        let (ep, xp) = (j["entry_price"].as_f64().unwrap_or(f64::NAN), j["exit_price"].as_f64().unwrap_or(f64::NAN));
        let p1 = j["legs"][0][1].as_f64().unwrap_or(f64::NAN);
        let tx = (j["exit_time"].as_i64().unwrap_or(ms).div_euclid(60_000) - 1 - D0).max(t) as usize;
        v.push(Entry { t: t as usize, s, real_bp: (xp / ep - 1.0) * s * 1e4, p1, pv: ep, px: xp, tx });
    }
    v
}

pub(crate) fn day(t: usize) -> usize { t / 1440 }
pub(crate) fn mean(v: &[f64]) -> f64 { v.iter().sum::<f64>() / v.len() as f64 }

/// 일 블록 붓스트랩: 값 (분, 값) → (평균, 단측90 하한, 95% 하한, 95% 상한)
fn dboot(v: &[(usize, f64)]) -> (f64, f64, f64, f64) {
    let mut agg: HashMap<usize, [f64; 4]> = HashMap::new();
    for &(t, x) in v { let a = agg.entry(day(t)).or_default(); a[0] += x; a[1] += 1.0; }
    let a: Vec<[f64; 4]> = agg.into_values().collect();
    if a.is_empty() { return (f64::NAN, f64::NAN, f64::NAN, f64::NAN) }
    boot(&a)
}

/// L2 로지스틱(절편 벌점 없음) 뉴턴법. x 는 표준화된 행, 반환 w[0]=절편.
pub(crate) fn logit(x: &[[f64; NF]], y: &[f64], lam: f64) -> [f64; NF + 1] {
    const K: usize = NF + 1;
    let mut w = [0.0; K];
    for _ in 0..30 {
        let mut g = [0.0; K];
        let mut hm = [[0.0; K]; K];
        for (xi, &yi) in x.iter().zip(y) {
            let mut z = [1.0; K];
            z[1..].copy_from_slice(xi);
            let p = 1.0 / (1.0 + (-(0..K).map(|k| w[k] * z[k]).sum::<f64>()).exp());
            for a in 0..K {
                g[a] += (p - yi) * z[a];
                for b in 0..K { hm[a][b] += p * (1.0 - p) * z[a] * z[b] }
            }
        }
        for a in 1..K { g[a] += lam * w[a]; hm[a][a] += lam }
        // hm · d = g 가우스 소거
        let mut m: Vec<Vec<f64>> = (0..K).map(|a| { let mut r = hm[a].to_vec(); r.push(g[a]); r }).collect();
        for c in 0..K {
            let pv = (c..K).max_by(|&a, &b| m[a][c].abs().partial_cmp(&m[b][c].abs()).unwrap()).unwrap();
            m.swap(c, pv);
            for r in 0..K {
                if r != c { let f = m[r][c] / m[c][c]; for k in c..=K { m[r][k] -= f * m[c][k] } }
            }
        }
        let mut step = 0.0f64;
        for a in 0..K { let d = m[a][K] / m[a][a]; w[a] -= d; step = step.max(d.abs()) }
        if step < 1e-8 { break }
    }
    w
}

fn score(w: &[f64; NF + 1], f: &[f64; NF], mu: &[f64; NF], sd: &[f64; NF]) -> f64 {
    w[0] + (0..NF).map(|k| w[k + 1] * (f[k] - mu[k]) / sd[k]).sum::<f64>()
}

pub fn run(a: &[String]) {
    std::fs::create_dir_all(OUT).unwrap();
    let bars = load(&a[1]);
    let es: Vec<Entry> = entries(&a[0], &bars);
    let split = (SPLIT - D0) as usize;
    let mut o = String::new();
    let nbad = bars.bad.iter().filter(|&&x| x).count();
    writeln!(o, "# 결과 원표 — 실원장 ETH 재량 진입 자동화 (rtresearch ledger)\n\n분 {} · 구멍 분 {nbad} · 원장 ETH 진입(테이프 안) {}\n", bars.n(), es.len()).unwrap();

    // ── P1 시점 실력 ──
    writeln!(o, "## P1 시점 실력 — 고정 지평 정렬 수익(bp) vs 같은 쪽 시각 옮김 대조 2000회\n").unwrap();
    writeln!(o, "| 구간 | h | n (롱/숏) | 평균 | 롱 평균 | 숏 평균 | 대조 평균 | 대조 분위 | 일블록 95% |\n|---|---|---|---|---|---|---|---|---|").unwrap();
    let mut rng = Rng(0x5EED_1203);
    for (name, lo, hi) in [("설계 09-15~11-10", 0, split), ("시험 11-11~12-01", split, bars.n())] {
        for h in [15usize, 60, 240] {
            let sel: Vec<&Entry> = es.iter().filter(|e| e.t >= lo && e.t < hi && bars.ok(e.t, h)).collect();
            if sel.is_empty() { continue }
            let v: Vec<f64> = sel.iter().map(|e| bars.lab(e.t, h, e.s)).collect();
            let side = |s: f64| { let x: Vec<f64> = sel.iter().filter(|e| e.s == s).map(|e| bars.lab(e.t, h, e.s)).collect(); (mean(&x), x.len()) };
            let ((ml, nl), (ms, ns)) = (side(1.0), side(-1.0));
            let m = mean(&v);
            let mut ctl = Vec::with_capacity(2000);
            for _ in 0..2000 {
                let mut acc = 0.0;
                for e in &sel {
                    loop {
                        let off = 30 + rng.next(1411) as i64;
                        let t = e.t as i64 + if rng.next(2) == 0 { off } else { -off };
                        if t >= 0 && (t as usize) < bars.n() && bars.ok(t as usize, h) { acc += bars.lab(t as usize, h, e.s); break }
                    }
                }
                ctl.push(acc / sel.len() as f64);
            }
            let pct = ctl.iter().filter(|&&c| c < m).count() as f64 / 20.0;
            let (_, _, l95, u95) = dboot(&sel.iter().map(|e| (e.t, bars.lab(e.t, h, e.s))).collect::<Vec<_>>());
            writeln!(o, "| {name} | {h} | {} ({nl}/{ns}) | {m:+.1} | {ml:+.1} | {ms:+.1} | {:+.1} | {pct:.1} | [{l95:+.1}, {u95:+.1}] |", sel.len(), mean(&ctl)).unwrap();
        }
    }

    // ── 피쳐 행(분 × 쪽) ──
    let near: Vec<bool> = {
        let mut v = vec![false; bars.n()];
        for e in &es { for k in e.t.saturating_sub(30)..=(e.t + 30).min(bars.n() - 1) { v[k] = true } }
        v
    };
    let mut rows: Vec<(usize, f64, [f64; NF])> = Vec::new(); // 모든 분 × 두 쪽 (60분 라벨 가능)
    for t in 0..bars.n() {
        if !bars.ok(t, 60) { continue }
        for s in [1.0, -1.0] { rows.push((t, s, bars.feat(t, s))) }
    }
    let des: Vec<&(usize, f64, [f64; NF])> = rows.iter().filter(|r| r.0 < split).collect();
    let mut mu = [0.0; NF];
    let mut sd = [0.0; NF];
    for k in 0..NF {
        mu[k] = des.iter().map(|r| r.2[k]).sum::<f64>() / des.len() as f64;
        sd[k] = (des.iter().map(|r| (r.2[k] - mu[k]).powi(2)).sum::<f64>() / des.len() as f64).sqrt().max(1e-12);
    }
    let epos: Vec<&Entry> = es.iter().filter(|e| bars.ok(e.t, 60)).collect();

    // 보조: 진입 상태 서술
    writeln!(o, "\n## 보조 — 진입 분 피쳐(쪽 정렬) vs 모든 분×두 쪽, 표준화 차(진입 평균 − 전체 평균)/전체 sd\n").unwrap();
    writeln!(o, "| 피쳐 | 설계 진입 평균 | 설계 전체 평균 | 설계 차(sd) | 시험 차(sd) |\n|---|---|---|---|---|").unwrap();
    for k in 0..NF {
        let em = |lo: usize, hi: usize| mean(&epos.iter().filter(|e| e.t >= lo && e.t < hi).map(|e| bars.feat(e.t, e.s)[k]).collect::<Vec<_>>());
        let (ed, et) = (em(0, split), em(split, bars.n()));
        writeln!(o, "| {} | {ed:+.3} | {:+.3} | {:+.2} | {:+.2} |", FN[k], mu[k], (ed - mu[k]) / sd[k], (et - mu[k]) / sd[k]).unwrap();
    }

    // ── P2 복제 적합 ──
    let mut x = Vec::new();
    let mut y = Vec::new();
    for r in &des { if !near[r.0] { x.push(r.2.map(|_| 0.0)); let l = x.len() - 1; for k in 0..NF { x[l][k] = (r.2[k] - mu[k]) / sd[k] } y.push(0.0) } }
    for e in epos.iter().filter(|e| e.t < split) {
        let f = bars.feat(e.t, e.s);
        let mut z = [0.0; NF];
        for k in 0..NF { z[k] = (f[k] - mu[k]) / sd[k] }
        x.push(z); y.push(1.0);
    }
    let npos_d = y.iter().filter(|&&v| v == 1.0).count();
    let w = logit(&x, &y, 1.0);
    writeln!(o, "\n## P2 복제 로지스틱(설계: 양성 {npos_d} / 음성 {})\n\n계수(표준화): 절편 {:+.3} · {}\n", y.len() - npos_d, w[0],
        (0..NF).map(|k| format!("{} {:+.3}", FN[k], w[k + 1])).collect::<Vec<_>>().join(" · ")).unwrap();
    let auc_of = |lo: usize, hi: usize| -> (f64, f64, usize) {
        let pos: Vec<(usize, f64)> = epos.iter().filter(|e| e.t >= lo && e.t < hi).map(|e| (e.t, score(&w, &bars.feat(e.t, e.s), &mu, &sd))).collect();
        let mut byd: HashMap<usize, Vec<f64>> = HashMap::new();
        for r in rows.iter().filter(|r| r.0 >= lo && r.0 < hi) { byd.entry(day(r.0)).or_default().push(score(&w, &r.2, &mu, &sd)) }
        for v in byd.values_mut() { v.sort_by(|a, b| a.partial_cmp(b).unwrap()) }
        let days: Vec<usize> = byd.keys().copied().collect();
        // cnt[i][j] = 날 j 음성 중 양성 i 보다 낮은 수 (같으면 반)
        let cnt: Vec<Vec<f64>> = pos.iter().map(|&(_, sc)| days.iter().map(|d| {
            let v = &byd[d];
            let lt = v.partition_point(|&q| q < sc) as f64;
            let le = v.partition_point(|&q| q <= sc) as f64;
            (lt + le) / 2.0
        }).collect()).collect();
        let nneg: Vec<f64> = days.iter().map(|d| byd[d].len() as f64).collect();
        let pday: Vec<usize> = pos.iter().map(|p| days.iter().position(|&d| d == day(p.0)).unwrap()).collect();
        let auc = |mult: &[f64]| -> f64 {
            let (mut num, mut np) = (0.0, 0.0);
            let nn: f64 = (0..days.len()).map(|j| mult[j] * nneg[j]).sum();
            for i in 0..pos.len() {
                let m = mult[pday[i]];
                if m == 0.0 { continue }
                num += m * (0..days.len()).map(|j| mult[j] * cnt[i][j]).sum::<f64>();
                np += m;
            }
            num / (np * nn)
        };
        let est = auc(&vec![1.0; days.len()]);
        let mut r2 = Rng(0xA0C);
        let mut bs: Vec<f64> = (0..2000).map(|_| { let mut m = vec![0.0; days.len()]; for _ in 0..days.len() { m[r2.next(days.len())] += 1.0 } auc(&m) }).filter(|v| v.is_finite()).collect();
        bs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (est, bs[(bs.len() as f64 * 0.10) as usize], pos.len())
    };
    let (ad, _, nd) = auc_of(0, split);
    let (at, at90, nt) = auc_of(split, bars.n());
    writeln!(o, "| 구간 | 진입 n | AUC | 단측90 하한 |\n|---|---|---|---|\n| 설계(적합 안) | {nd} | {ad:.3} | - |\n| 시험 | {nt} | {at:.3} | {at90:.3} |").unwrap();

    // ── P3 자동 신호 ──
    let mut ds: Vec<f64> = des.iter().map(|r| score(&w, &r.2, &mu, &sd)).collect();
    ds.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let thr = ds[(ds.len() as f64 * 0.995) as usize];
    let mut last = [-1_000_000i64; 2];
    let mut sig: Vec<(usize, f64)> = Vec::new();
    for r in rows.iter().filter(|r| r.0 >= split) {
        if score(&w, &r.2, &mu, &sd) < thr { continue }
        let k = (r.1 < 0.0) as usize;
        if (r.0 as i64) - last[k] < 60 { continue }
        last[k] = r.0 as i64;
        sig.push((r.0, r.1));
    }
    writeln!(o, "\n## P3 자동 신호(설계 상위 0.5% 문턱 {thr:+.3}) — 시험 구간 60분 정렬 수익\n").unwrap();
    let nl = sig.iter().filter(|s| s.1 > 0.0).count();
    let raw: Vec<(usize, f64)> = sig.iter().map(|&(t, s)| (t, bars.lab(t, 60, s))).collect();
    let mut tv: Vec<usize> = rows.iter().filter(|r| r.0 >= split && r.1 > 0.0).map(|r| r.0).collect();
    tv.dedup();
    let mut rng3 = Rng(0xC0FFEE);
    let ctl: Vec<f64> = (0..2000).map(|_| mean(&sig.iter().map(|&(_, s)| bars.lab(tv[rng3.next(tv.len())], 60, s)).collect::<Vec<_>>())).collect();
    let m0 = mean(&raw.iter().map(|x| x.1).collect::<Vec<_>>());
    let pct = ctl.iter().filter(|&&c| c < m0).count() as f64 / 20.0;
    let exl: Vec<(usize, f64)> = sig.iter().map(|&(t, s)| (t, bars.lab(t, 60, s) - bars.lab(t, 60, 1.0))).collect();
    let exs: Vec<(usize, f64)> = sig.iter().map(|&(t, s)| (t, bars.lab(t, 60, s) - bars.lab(t, 60, -1.0))).collect();
    writeln!(o, "신호 {} (롱 {nl} · 숏 {}) · 비용 전 평균 {m0:+.1}bp · 무작위 분 대조 분위 {pct:.1} · 모델−롱 {:+.1} · 모델−숏 {:+.1}\n", sig.len(), sig.len() - nl, dboot(&exl).0, dboot(&exs).0).unwrap();
    writeln!(o, "| 비용 | 평균 net | 95% 구간 |\n|---|---|---|").unwrap();
    for (nm, c) in [("엄격 테이커 10bp", 10.0), ("메이커 1.41bp", 1.41)] {
        let (e, _, l, u) = dboot(&raw.iter().map(|&(t, x)| (t, x - c)).collect::<Vec<_>>());
        writeln!(o, "| {nm} | {e:+.1} | [{l:+.1}, {u:+.1}] |").unwrap();
    }

    // ── 보조: 청산 습관 ──
    writeln!(o, "\n## 보조 — 시험 구간 원장 진입: 기계 청산(+50/−40bp·240분) vs 실제 실현 bp\n").unwrap();
    let mut pr = Vec::new();
    for e in es.iter().filter(|e| e.t >= split && bars.ok(e.t, 240) && e.real_bp.is_finite()) {
        let c0 = bars.c[e.t];
        let mut out = bars.lab(e.t, 240, e.s);
        for k in e.t + 1..=e.t + 240 {
            let (up, dn) = ((bars.hi[k] / c0 - 1.0) * 1e4, (bars.lo[k] / c0 - 1.0) * 1e4);
            let (fav, adv) = if e.s > 0.0 { (up, -dn) } else { (-dn, up) };
            if adv >= 40.0 { out = -40.0; break }
            if fav >= 50.0 { out = 50.0; break }
        }
        pr.push((e.t, out, e.real_bp));
    }
    let (dm, _, dl, du) = dboot(&pr.iter().map(|p| (p.0, p.1 - p.2)).collect::<Vec<_>>());
    writeln!(o, "n {} · 기계 평균 {:+.1} (승 {}/{}) · 실제 평균 {:+.1} (승 {}/{}) · 차(기계−실제) {dm:+.1} [{dl:+.1}, {du:+.1}]", pr.len(),
        mean(&pr.iter().map(|p| p.1).collect::<Vec<_>>()), pr.iter().filter(|p| p.1 > 0.0).count(), pr.len(),
        mean(&pr.iter().map(|p| p.2).collect::<Vec<_>>()), pr.iter().filter(|p| p.2 > 0.0).count(), pr.len()).unwrap();

    // 보조(사후 · 사전등록 밖): 실현 수익 로그 분해 = 체결(진입+청산, 기준가 대비) + 물타기(첫 다리→평단) + 보유 중 시장(c0→청산 직전 분)
    writeln!(o, "\n## 보조(사후, 사전등록 밖) — 실현 수익 분해(bp, 로그 합 = 실현)\n\n| 구간 | n | 실현 | 체결(진입+청산) | 물타기 | 보유 중 시장 | 고정 60분 |\n|---|---|---|---|---|---|---|").unwrap();
    for (name, lo, hi) in [("설계", 0, split), ("시험", split, bars.n())] {
        let sel: Vec<&Entry> = es.iter().filter(|e| e.t >= lo && e.t < hi && e.tx < bars.n() && bars.ok(e.t, 60) && e.px.is_finite() && e.p1.is_finite()).collect();
        let f = |g: &dyn Fn(&Entry) -> f64| mean(&sel.iter().map(|e| g(e) * 1e4).collect::<Vec<_>>());
        writeln!(o, "| {name} | {} | {:+.1} | {:+.1} | {:+.1} | {:+.1} | {:+.1} |", sel.len(),
            f(&|e| e.s * (e.px / e.pv).ln()),
            f(&|e| e.s * ((bars.c[e.t] / e.p1).ln() + (e.px / bars.c[e.tx]).ln())),
            f(&|e| e.s * (e.p1 / e.pv).ln()),
            f(&|e| e.s * (bars.c[e.tx] / bars.c[e.t]).ln()),
            f(&|e| bars.lab(e.t, 60, e.s) / 1e4)).unwrap();
    }

    std::fs::write(format!("{OUT}/results.md"), &o).unwrap();
    print!("{o}");
}

pub fn selftest() {
    // 로지스틱: y = 1[x0 > 0] 인 분리 가능한 자료 → 계수 x0 양수·나머지 ≈ 0
    let mut r = Rng(7);
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for _ in 0..4000 {
        let mut z = [0.0; NF];
        for k in 0..NF { z[k] = r.next(2001) as f64 / 1000.0 - 1.0 }
        y.push(if z[0] + (r.next(1001) as f64 / 1000.0 - 0.5) > 0.0 { 1.0 } else { 0.0 });
        x.push(z);
    }
    let w = logit(&x, &y, 1.0);
    assert!(w[1] > 2.0 && (1..NF).all(|k| w[k + 1].abs() < 0.3), "logit {w:?}");
    // 라벨·피쳐 경계: 피쳐는 τ 까지만 — τ+1 이후를 바꿔도 피쳐 불변
    let n = 3000;
    let mut b = Bars { c: (0..n).map(|i| 100.0 + (i as f64 * 0.1).sin()).collect(), hi: vec![0.0; n], lo: vec![0.0; n], b: vec![1.0; n], s: vec![1.0; n],
        wb: vec![0.0; n], ws: vec![0.0; n], bad: vec![false; n], poc: vec![100.0; n], sig: vec![1e-3; n], n: vec![0.0; n] };
    b.hi = b.c.iter().map(|c| c + 0.05).collect();
    b.lo = b.c.iter().map(|c| c - 0.05).collect();
    let f0 = b.feat(2000, 1.0);
    for k in 2001..n { b.c[k] *= 1.5; b.hi[k] = 1e9; b.lo[k] = 0.0; b.b[k] = 99.0 }
    assert_eq!(f0, b.feat(2000, 1.0));
    assert!((b.lab(2000, 60, -1.0) + (b.c[2060] / b.c[2000] - 1.0) * 1e4).abs() < 1e-9);
    println!("ledger selftest ok");
}

/// 사전등록 avgdown_final_stop_shape_20261203 (나): 실원장 다리 그대로 재생하며 손절이 실제 청산 전에 닿으면 그때 정리.
pub fn stops(a: &[String]) {
    let bars = load(&a[1]);
    let txt = std::fs::read_to_string(&a[0]).unwrap();
    struct T { s: f64, eq0: f64, net: f64, legs: Vec<(usize, f64, f64, bool)>, day: String }
    let mut ts = Vec::new();
    for line in txt.lines().filter(|l| !l.trim().is_empty()) {
        let j: Value = serde_json::from_str(line).unwrap();
        if !j["symbol"].as_str().unwrap_or("").starts_with("ETH") || j["legs"].as_array().map_or(true, |v| v.is_empty()) { continue }
        let (Some(eqr), Some(net)) = (j["equity_at_record"].as_f64(), j["net_pnl"].as_f64()) else { continue };
        let s = if j["side"] == "LONG" { 1.0 } else { -1.0 };
        let mut legs = Vec::new();
        let mut ok = true;
        for l in j["legs"].as_array().unwrap() {
            let m = l[0].as_i64().unwrap().div_euclid(60_000) - D0;
            if m < 1 || m >= bars.n() as i64 { ok = false; break }
            legs.push((m as usize, l[1].as_f64().unwrap(), l[2].as_f64().unwrap(), l[3].as_i64() == Some(1)));
        }
        let eq0 = eqr - net;
        if ok && eq0 > 100.0 { ts.push(T { s, eq0, net, legs, day: j["entry_at"].as_str().unwrap_or("")[..10].to_string() }) }
    }
    let mut o = String::new();
    let tot: f64 = ts.iter().map(|t| t.net).sum();
    writeln!(o, "# 결과 원표 (나) — 실원장 다리 재생(테이프 안 {}왕복, 실제 합 ${tot:+.0})\n\n| 팔 | 발동 | 그중 실제 이익 왕복 | $ 변화 | 새 합 | 새 최악(자본 %) | 실제 최악(자본 %) |\n|---|---|---|---|---|---|---|", ts.len()).unwrap();
    let worst_real = ts.iter().map(|t| t.net / t.eq0).fold(f64::MAX, f64::min);
    let mut detail = String::new();
    for (an, eq, fp) in [("E3 계좌 −3%", 0.03, 0.0), ("E5 계좌 −5%", 0.05, 0.0), ("E10 계좌 −10%", 0.10, 0.0), ("P2 첫 진입가 −2%", 0.0, 0.02), ("P3 첫 진입가 −3%", 0.0, 0.03), ("P5 첫 진입가 −5%", 0.0, 0.05)] {
        let (mut hit, mut hit_win, mut dsum, mut worst) = (0, 0, 0.0, f64::MAX);
        for t in &ts {
            let p1 = t.legs[0].1;
            let (m0, m1) = (t.legs[0].0, t.legs.last().unwrap().0);
            let (mut u, mut cb, mut real) = (0.0f64, 0.0f64, 0.0f64);
            let mut li = 0;
            let mut out = t.net;
            for m in m0..m1 {
                while li < t.legs.len() && t.legs[li].0 <= m - (m > m0) as usize { // 이 분 전까지(첫 분은 그 분 다리 포함) 반영
                    let (_, px, q, open) = t.legs[li];
                    if open { u += q; cb += q * px } else if u > 0.0 { let avg = cb / u; real += t.s * q * (px - avg); cb -= q * avg; u -= q }
                    li += 1;
                }
                if m == m0 || u <= 1e-12 { continue }
                let adv = if t.s > 0.0 { bars.lo[m] } else { bars.hi[m] };
                let lv = if eq > 0.0 { (cb - t.s * (eq * t.eq0 + real)) / u } else { p1 * (1.0 - t.s * fp) };
                if t.s * (adv - lv) <= 0.0 {
                    let px = if t.s > 0.0 { lv.min(bars.c[m - 1]) } else { lv.max(bars.c[m - 1]) };
                    out = real + t.s * (u * px - cb) - u * px * 5e-4;
                    break;
                }
            }
            if out != t.net {
                hit += 1; dsum += out - t.net;
                if t.net > 0.0 { hit_win += 1 }
                writeln!(detail, "| {an} | {} | {} | ${:+.0} → ${:+.0} |", t.day, if t.s > 0.0 { "롱" } else { "숏" }, t.net, out).unwrap();
            }
            worst = worst.min(out / t.eq0);
        }
        writeln!(o, "| {an} | {hit} | {hit_win} | ${dsum:+.0} | ${:+.0} | {:+.1}% | {:+.1}% |", tot + dsum, 100.0 * worst, 100.0 * worst_real).unwrap();
    }
    writeln!(o, "\n## 발동 왕복 목록\n\n| 팔 | 진입일 | 쪽 | 실제 → 손절 |\n|---|---|---|---|\n{detail}").unwrap();
    std::fs::write(format!("{OUT}/stops_ledger.md"), &o).unwrap();
    print!("{o}");
}
