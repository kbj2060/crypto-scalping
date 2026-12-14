//! «흡수 중 극값» 5분 안 돌파율 A−C 새 자료 확인(사전등록 docs/prereg/absorb_break5m_20261215.md).
//!   absorb ana [lake tape 폴더] : 5종목 테이프(trade_tape_1s parquet) → tmp/absorb/results.md
//!   absorb selftest
//! 정의 원문 = scripts/research_eth_absorption_line_20260929.py(테이프 부분만 · 호가·빙산 B 뺌).
use std::collections::BTreeMap;
use std::fmt::Write as _;

const W: usize = 60;
const HOLD: usize = 20;
const HITS: usize = 5;
const H5: usize = 300;
const GAP: i64 = 15;
const OFFS: [f64; 4] = [2.0, 5.0, 10.0, 20.0];
const LAKE: &str = "/home/kbj20/crypto-scalping/data/lake/binance/tape";
const SYMS: [(&str, &str); 5] = [("ETH", "ethusdt"), ("BTC", "btcusdt"), ("SOXL", "soxlusdt"), ("QQQ", "qqqusdt"), ("SPY", "spyusdt")];

/// 초 행: (ts_sec, price_bin, buy, sell) -- ts 오름차순.
type Rows = Vec<(i64, i64, f64, f64)>;

#[derive(Clone, Debug)]
struct Ev { t: i64, h: i64, ask: bool, v: f64, vol: f64, brk: [bool; 4], ttb: i64 }

fn load(lake: &str, coin: &str) -> Rows {
    let c = duckdb::Connection::open_in_memory().unwrap();
    let mut st = c.prepare(&format!("select ts_sec, price_bin, buy_qty, sell_qty from read_parquet('{lake}/coin={coin}/date=*/part.parquet') where buy_qty+sell_qty>0 order by 1, 2")).unwrap();
    st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))).unwrap().map(|r| r.unwrap()).collect()
}

/// 미닫이 최댓값(창 길이 w, 뒤쪽 = 지난 w 초 · 앞쪽 = 다음 w 초 [i+1, i+w]). NaN = 체결 없음.
fn roll(x: &[f64], w: usize, max: bool, fwd: bool) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![f64::NAN; n];
    let mut dq: std::collections::VecDeque<usize> = Default::default();
    let better = |a: f64, b: f64| if max { a >= b } else { a <= b };
    let order: Box<dyn Iterator<Item = usize>> = if fwd { Box::new((0..n).rev()) } else { Box::new(0..n) };
    for i in order {
        // 앞쪽: i 의 답 = [i+1, i+w] 이므로 i 를 넣기 전에 낸다
        if fwd {
            while dq.front().is_some_and(|&j| j > i + w) { dq.pop_front(); }
            out[i] = dq.front().map_or(f64::NAN, |&j| x[j]);
        }
        if !x[i].is_nan() {
            while dq.back().is_some_and(|&j| better(x[i], x[j])) { dq.pop_back(); }
            dq.push_back(i);
        }
        if !fwd {
            while dq.front().is_some_and(|&j| j + w <= i) { dq.pop_front(); }
            out[i] = dq.front().map_or(f64::NAN, |&j| x[j]);
        }
    }
    out
}

/// 사건 후보(«버팀» 초 전부, 쪽별) -- 초 t 가 끝난 뒤 아는 것만 · 라벨 t+1..t+300(fwd = 0 이면 라벨 없이 끝 초까지 = 실시간).
fn build(rows: &Rows, bucket: f64, fwd: usize) -> Vec<Ev> {
    if rows.is_empty() { return vec![]; }
    let (t0, t1) = (rows[0].0, rows[rows.len() - 1].0);
    let n = (t1 - t0 + 1) as usize;
    let (mut start, mut end) = (vec![0usize; n], vec![0usize; n]);
    let (mut hi, mut lo, mut cs, mut cw) = (vec![f64::NAN; n], vec![f64::NAN; n], vec![0.0; n], vec![0.0; n]);
    let mut k = 0;
    for i in 0..n {
        start[i] = k;
        while k < rows.len() && rows[k].0 == t0 + i as i64 {
            let (b, q) = (rows[k].1 as f64, rows[k].2 + rows[k].3);
            hi[i] = if hi[i].is_nan() { b } else { hi[i].max(b) };
            lo[i] = if lo[i].is_nan() { b } else { lo[i].min(b) };
            cs[i] += b * q;
            cw[i] += q;
            k += 1;
        }
        end[i] = k;
    }
    // 빈 구간: 연속 체결 초 간격 > 15 의 안쪽 초 → 누적합
    let mut inside = vec![0u32; n + 1];
    let mut last: Option<usize> = None;
    for i in 0..n {
        if end[i] > start[i] {
            if let Some(p) = last { if (i - p) as i64 > GAP { for j in p + 1..i { inside[j + 1] = 1; } } }
            last = Some(i);
        }
    }
    for i in 0..n { inside[i + 1] += inside[i]; }
    let (rhi, rlo) = (roll(&hi, W, true, false), roll(&lo, W, false, false));
    let (vhi, vlo) = (roll(&hi, H5, true, false), roll(&lo, H5, false, false));
    let mut out = vec![];
    for i in W + 1..n.saturating_sub(fwd + 1).max(if fwd == 0 { n } else { 0 }) {
        if cw[i] <= 0.0 || inside[i + fwd + 1] - inside[i - W] > 0 { continue; }
        let cpx = cs[i] / cw[i];
        let (s, e) = (start[i + 1 - W], end[i]);
        let vol = (vhi[i] - vlo[i]) / cpx * 1e4;
        for ask in [true, false] {
            let h = if ask { rhi[i] } else { rlo[i] };
            if if ask { cpx < h - 2.0 } else { cpx > h + 2.0 } { continue; }
            let hb = h as i64;
            let first = rows[s..e].iter().find(|r| r.1 == hb).unwrap().0;
            if t0 + i as i64 - first < HOLD as i64 { continue; }
            let zone = |r: &(i64, i64, f64, f64)| if ask { r.1 >= hb - 1 } else { r.1 <= hb + 1 };
            let q = |r: &(i64, i64, f64, f64)| if ask { r.2 } else { r.3 };
            let mut secs: Vec<i64> = rows[s..e].iter().filter(|r| zone(r) && q(r) > 0.0).map(|r| r.0).collect();
            secs.dedup();
            if secs.len() < HITS { continue; }
            let v: f64 = rows[s..e].iter().filter(|r| zone(r)).map(q).sum();
            let mut brk = [false; 4];
            let mut ttb = -1;
            for (o, off) in OFFS.iter().enumerate().take(if fwd == 0 { 0 } else { 4 }) {
                // 위: 칸 하단 ≥ 라인 상단 × (1+off) · 아래: 칸 상단 ≤ 라인 하단 × (1−off)
                let hit = |j: usize| if ask { hi[j] * bucket >= (h + 1.0) * bucket * (1.0 + off / 1e4) } else { (lo[j] + 1.0) * bucket <= h * bucket * (1.0 - off / 1e4) };
                if let Some(j) = (i + 1..=i + H5).find(|&j| !hi[j].is_nan() && hit(j)) {
                    brk[o] = true;
                    if o == 0 { ttb = (j - i) as i64; }
                } else { break; } // 더 먼 손절은 더 안 걸린다
            }
            out.push(Ev { t: t0 + i as i64, h: hb, ask, v, vol, brk, ttb });
        }
    }
    out
}

fn q(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() { return f64::NAN; }
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// 같은 무리·같은 쪽 300초 안 다시 안 셈.
fn dedup(ev: Vec<&Ev>) -> Vec<Ev> {
    let mut last = [i64::MIN / 2; 2];
    let mut out = vec![];
    for e in ev {
        let k = e.ask as usize;
        if e.t - last[k] >= H5 as i64 { last[k] = e.t; out.push(e.clone()); }
    }
    out
}

struct Sym { name: &'static str, a: Vec<Ev>, c: Vec<Ev>, base: Vec<Ev>, cut: [f64; 4], mid_day: i64, ncal: usize, ntest: usize, q90: [f64; 2], q50: [f64; 2] }

fn layer(cut: &[f64; 4], vol: f64) -> usize { cut.iter().filter(|&&c| vol > c).count() }

fn prep(name: &'static str, rows: &Rows, bucket: f64) -> Option<Sym> {
    let ev = build(rows, bucket, H5);
    let mut days: Vec<i64> = rows.iter().map(|r| r.0.div_euclid(86400)).collect();
    days.dedup();
    let ncal = 14.min(days.len() * 2 / 5);
    if ncal == 0 || days.len() <= ncal { return None; }
    let cal_end = days[ncal] * 86400;
    let tdays = &days[ncal..];
    let mid_day = tdays[tdays.len() / 2];
    let cal: Vec<&Ev> = ev.iter().filter(|e| e.t < cal_end).collect();
    let side_q = |ask: bool, p: f64| q(&mut cal.iter().filter(|e| e.ask == ask).map(|e| e.v).collect::<Vec<_>>(), p);
    let (q90, q50) = ([side_q(false, 0.9), side_q(true, 0.9)], [side_q(false, 0.5), side_q(true, 0.5)]);
    let mut vols: Vec<f64> = cal.iter().map(|e| e.vol).collect();
    let cut = [0.2, 0.4, 0.6, 0.8].map(|p| q(&mut vols, p));
    let test: Vec<&Ev> = ev.iter().filter(|e| e.t >= cal_end).collect();
    let a = dedup(test.iter().copied().filter(|e| e.v >= q90[e.ask as usize]).collect());
    let c = dedup(test.iter().copied().filter(|e| e.v <= q50[e.ask as usize]).collect());
    let base = dedup(test.clone());
    Some(Sym { name, a, c, base, cut, mid_day, ncal, ntest: tdays.len(), q90, q50 })
}

/// 층 통제 Δ = Σ w_k (A_k − C_k), w = A 건수 비중(A·C ≥ 5 인 층) -- 날 가중 m(날 → 뽑힌 횟수)로.
fn delta(s: &Sym, m: &dyn Fn(i64) -> f64, strat: bool) -> f64 {
    let mut cnt = [[0.0f64; 4]; 5]; // 층 × (A n, A brk, C n, C brk)
    for (g, evs) in [(0, &s.a), (2, &s.c)] {
        for e in evs.iter() {
            let w = m(e.t.div_euclid(86400));
            let k = if strat { layer(&s.cut, e.vol) } else { 0 };
            cnt[k][g] += w;
            cnt[k][g + 1] += w * e.brk[0] as u8 as f64;
        }
    }
    let ok: Vec<&[f64; 4]> = cnt.iter().filter(|c| c[0] >= 5.0 && c[2] >= 5.0).collect();
    let na: f64 = ok.iter().map(|c| c[0]).sum();
    if na == 0.0 { return f64::NAN; }
    ok.iter().map(|c| c[0] / na * (c[1] / c[0] - c[3] / c[2])).sum()
}

fn rate(v: &[&Ev], o: usize) -> f64 { v.iter().filter(|e| e.brk[o]).count() as f64 / v.len().max(1) as f64 }

fn ana(lake: &str) {
    let mut syms = vec![];
    for (coin, sym) in SYMS {
        let rows = load(lake, coin);
        eprintln!("{coin}: 행 {}", rows.len());
        if let Some(s) = prep(coin, &rows, rtcollect::tape::bucket(sym)) { syms.push(s); }
    }
    let mut md = String::new();
    let _ = writeln!(md, "# «흡수 중 극값» 5분 안 돌파율 원표 (rtresearch absorb ana)\n\n사전등록 docs/prereg/absorb_break5m_20261215.md (a1546c1d)\n");
    let main: Vec<&Sym> = syms.iter().filter(|s| s.name == "ETH" || s.name == "BTC").collect();
    let all = |_: i64| 1.0;
    let ds: Vec<f64> = main.iter().map(|s| delta(s, &all, true)).collect();
    let s_stat = ds.iter().sum::<f64>() / 2.0;
    // 날짜 블록 부트스트랩(두 종목 같은 날 함께)
    let mut days: Vec<i64> = main.iter().flat_map(|s| s.a.iter().chain(&s.c).map(|e| e.t.div_euclid(86400))).collect();
    days.sort();
    days.dedup();
    let mut st = 20261215u64;
    let mut next = || { st = st.wrapping_add(0x9E3779B97F4A7C15); let mut z = st; z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB); z ^ (z >> 31) };
    let mut bs = vec![];
    for _ in 0..2000 {
        let mut m: BTreeMap<i64, f64> = BTreeMap::new();
        for _ in 0..days.len() { *m.entry(days[(next() % days.len() as u64) as usize]).or_default() += 1.0; }
        let f = |d: i64| *m.get(&d).unwrap_or(&0.0);
        let v: Vec<f64> = main.iter().map(|s| delta(s, &f, true)).collect();
        if v.iter().all(|x| x.is_finite()) { bs.push(v.iter().sum::<f64>() / 2.0); }
    }
    let mb = bs.iter().sum::<f64>() / bs.len() as f64;
    let se = (bs.iter().map(|v| (v - mb).powi(2)).sum::<f64>() / (bs.len() - 1) as f64).sqrt();
    let p = 1.0 - crate::chartind::phi(s_stat / se);
    let pow = |d: f64| crate::chartind::phi(d / se - 1.2816);
    let halves: Vec<f64> = [true, false].iter().map(|&first| {
        main.iter().map(|s| { let md = s.mid_day; delta(s, &move |d| if (d < md) == first { 1.0 } else { 0.0 }, true) }).sum::<f64>() / 2.0
    }).collect();
    let pass = p < 0.10 && ds.iter().all(|&d| d > 0.0) && halves.iter().all(|&h| h > 0.0);
    let _ = writeln!(md, "## 주 판정 (ETH·BTC 시험 구간 · 변동성 5층 통제 Δ = A 돌파율 − C 돌파율, 라인 뒤 2bp)\n");
    let _ = writeln!(md, "| 종목 | 보정/시험 날 | V90 아래/위 | V50 아래/위 | A 건 | C 건 | A 돌파 | C 돌파 | Δ 층 통제 | 원 차이 |\n|---|---|---|---|---|---|---|---|---|---|");
    for s in &syms {
        let (a, c): (Vec<&Ev>, Vec<&Ev>) = (s.a.iter().collect(), s.c.iter().collect());
        let _ = writeln!(md, "| {} | {}/{} | {:.1}/{:.1} | {:.1}/{:.1} | {} | {} | {:.1}% | {:.1}% | {:+.1}pp | {:+.1}pp |", s.name, s.ncal, s.ntest, s.q90[0], s.q90[1], s.q50[0], s.q50[1],
            a.len(), c.len(), rate(&a, 0) * 100.0, rate(&c, 0) * 100.0, delta(s, &all, true) * 100.0, delta(s, &all, false) * 100.0);
    }
    let _ = writeln!(md, "\nS = {:+.2}pp · se {:.2}pp · 단측 p {:.3} · 앞 반 {:+.2} · 뒤 반 {:+.2}pp · 두 종목 양수 {}\n\n검정력(단측 90%): δ=+3pp {:.0}% · δ=+5pp {:.0}% · δ=+9pp {:.0}%\n",
        s_stat * 100.0, se * 100.0, p, halves[0] * 100.0, halves[1] * 100.0, ds.iter().all(|&d| d > 0.0), pow(0.03) * 100.0, pow(0.05) * 100.0, pow(0.09) * 100.0);
    let verdict = if pass { "통과" } else if pow(0.05) < 0.8 { "불통과·판정 불가" } else { "불통과" };
    let _ = writeln!(md, "**판정: {verdict}**\n\n## 보조 (판정에 안 씀)\n\n### 손절 거리별 5분 안 걸림률(라인 뒤 2·5·10·20bp) · 돌파까지 초 중앙\n");
    let _ = writeln!(md, "| 종목 | 무리 | 건 | 2bp | 5bp | 10bp | 20bp | 돌파 초 중앙 |\n|---|---|---|---|---|---|---|---|");
    for s in &syms {
        for (g, v) in [("A 흡수", &s.a), ("C 조용", &s.c), ("버팀 전체", &s.base)] {
            let r: Vec<&Ev> = v.iter().collect();
            let mut tt: Vec<f64> = r.iter().filter(|e| e.ttb > 0).map(|e| e.ttb as f64).collect();
            let _ = writeln!(md, "| {} | {g} | {} | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.0} |", s.name, r.len(), rate(&r, 0) * 100.0, rate(&r, 1) * 100.0, rate(&r, 2) * 100.0, rate(&r, 3) * 100.0, q(&mut tt, 0.5));
        }
    }
    let _ = writeln!(md, "\n### 쪽별(위 극값 = 매수 받아냄 · 아래 = 매도 받아냄) 원 돌파율 2bp\n\n| 종목 | 쪽 | A | C | A−C |\n|---|---|---|---|---|");
    for s in &syms {
        for ask in [true, false] {
            let a: Vec<&Ev> = s.a.iter().filter(|e| e.ask == ask).collect();
            let c: Vec<&Ev> = s.c.iter().filter(|e| e.ask == ask).collect();
            let _ = writeln!(md, "| {} | {} | {:.1}% ({}) | {:.1}% ({}) | {:+.1}pp |", s.name, if ask { "위" } else { "아래" }, rate(&a, 0) * 100.0, a.len(), rate(&c, 0) * 100.0, c.len(), (rate(&a, 0) - rate(&c, 0)) * 100.0);
        }
    }
    let _ = writeln!(md, "\n### 변동성 층별(직전 300초 폭 5분위) 원 돌파율 2bp\n\n| 종목 | 층 | 문턱 bp | A | C |\n|---|---|---|---|---|");
    for s in &syms {
        for k in 0..5 {
            let a: Vec<&Ev> = s.a.iter().filter(|e| layer(&s.cut, e.vol) == k).collect();
            let c: Vec<&Ev> = s.c.iter().filter(|e| layer(&s.cut, e.vol) == k).collect();
            let lo = if k == 0 { 0.0 } else { s.cut[k - 1] };
            let _ = writeln!(md, "| {} | {} | ≥{:.1} | {:.1}% ({}) | {:.1}% ({}) |", s.name, k + 1, lo, rate(&a, 0) * 100.0, a.len(), rate(&c, 0) * 100.0, c.len());
        }
    }
    let _ = writeln!(md, "\n보조 분석 수: 원 차이 · 손절 거리 4종 · 돌파 초 · 쪽별 · 층별 · 버팀 전체 기저 · 주식 선물 3종목 = 7종(종목별).");
    std::fs::create_dir_all("tmp/absorb").unwrap();
    std::fs::write("tmp/absorb/results.md", &md).unwrap();
    println!("{md}");
}

pub fn selftest() {
    // 위 라인 20000 을 100초 두드리다 내려감 → 20초 뒤부터 위 사건 · 2bp 돌파 없음 · V 가 평평한 구간보다 큼
    let base = 1_700_000_000i64;
    let mut rows: Rows = vec![];
    for j in 0..900i64 {
        if (100..200).contains(&j) { rows.push((base + j, 19999, 0.5, 0.5)); rows.push((base + j, 20000, 2.0, 0.1)); }
        else { rows.push((base + j, if j < 100 { 19990 } else { 19985 }, 0.2, 0.2)); }
    }
    let ev = build(&rows, 0.1, H5);
    let a: Vec<&Ev> = ev.iter().filter(|e| e.ask && (base + 100..base + 200).contains(&e.t)).collect();
    assert!(!a.is_empty() && a.iter().all(|e| e.t >= base + 100 + HOLD as i64), "버팀 20초");
    assert!(a.iter().all(|e| !e.brk[0]), "돌파 없음");
    let flat = ev.iter().filter(|e| e.t < base + 100).map(|e| e.v).fold(0.0, f64::max);
    assert!(a.iter().all(|e| e.v > flat), "흡수량");
    // 같은 라인을 200초에 0.3% 위로 뚫음 → 2bp 돌파 · ttb = 뚫은 초 − t
    let mut up = rows.clone();
    up.retain(|r| r.0 < base + 200);
    for j in 200..900i64 { up.push((base + j, 20060, 0.2, 0.2)); }
    let ev = build(&up, 0.1, H5);
    let e = ev.iter().find(|e| e.ask && e.t == base + 150).expect("150초 사건");
    assert!(e.brk[0] && e.brk[3] && e.ttb == 50, "{e:?}");
    // 빈 구간(20초 체결 없음)이 라벨 창 안이면 후보 아님
    let mut gap = rows.clone();
    gap.retain(|r| !(base + 300..base + 320).contains(&r.0));
    assert!(build(&gap, 0.1, H5).iter().all(|e| e.t >= base + 380), "빈 구간"); // [t−60, t+300] 이 300~319 와 겹치면 뺌
    // 미닫이 앞쪽 최댓값 = [i+1, i+w]
    let r = roll(&[1.0, 5.0, f64::NAN, 2.0, 0.0], 2, true, true);
    assert!(r[0] == 5.0 && r[1] == 2.0 && r[2] == 2.0 && r[3] == 0.0 && r[4].is_nan());
    println!("absorb selftest ok");
}

/// 화면 시안·서버 이식용: 최근 테이프 CSV(ts,bin,buy,sell) → 쪽별 마지막 격전 자리(15분 안) + 지금 변동성 층의 손절 거리별 5분 걸림률(lake 전체 버팀 기저).
fn now(lake: &str, coin: &str, csv: &str) {
    let sym = SYMS.iter().find(|s| s.0 == coin).unwrap().1;
    let bucket = rtcollect::tape::bucket(sym);
    let s = prep(SYMS.iter().find(|s| s.0 == coin).unwrap().0, &load(lake, coin), bucket).unwrap();
    let rows: Rows = std::fs::read_to_string(csv).unwrap().lines().map(|l| { let f: Vec<&str> = l.split(',').collect(); (f[0].parse().unwrap(), f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap()) }).collect();
    let ev = build(&rows, bucket, 0);
    let end = rows.last().unwrap().0;
    // 지금 변동성 = 마지막 300초 체결 칸 폭
    let tail: Vec<&(i64, i64, f64, f64)> = rows.iter().filter(|r| r.0 > end - H5 as i64).collect();
    let (hi, lo) = tail.iter().fold((i64::MIN, i64::MAX), |a, r| (a.0.max(r.1), a.1.min(r.1)));
    let vol = (hi - lo) as f64 / lo as f64 * 1e4;
    let k = layer(&s.cut, vol);
    let base: Vec<&Ev> = s.base.iter().filter(|e| layer(&s.cut, e.vol) == k).collect();
    let hit: Vec<String> = (0..4).map(|o| format!("{:.3}", rate(&base, o))).collect();
    let spots: Vec<String> = [true, false].iter().filter_map(|&ask| ev.iter().rev().find(|e| e.ask == ask && e.t > end - 900).map(|e| {
        let px = if ask { (e.h + 1) as f64 * bucket } else { e.h as f64 * bucket };
        format!("{{\"side\":\"{}\",\"px\":{px:.4},\"t\":{},\"strong\":{}}}", if ask { "ask" } else { "bid" }, e.t, e.v >= s.q90[ask as usize])
    })).collect();
    println!("{{\"t\":{end},\"layer\":{},\"vol_bp\":{vol:.1},\"hit\":[{}],\"n\":{},\"spots\":[{}]}}", k + 1, hit.join(","), base.len(), spots.join(","));
}

/// 공격 뒤 방어(10-07 «지정가 = 방어 · 시장가 = 공격» 정의 재구성 -- 원 스크립트 분실): 1초 순공격 |매수−매도| ≥ 직전 2주 99.5분위 = 큰 공격,
/// 공격받은 쪽 ±10bp 지정가 순변화(t+1 → t+11 잔량 변화 + 그 사이 그쪽이 체결로 먹힌 양) < 0 = 물러남 · ≥ 0 = 보강 · 10초 뒤 공격 방향 mid 변화(bp).
/// 띠 = t+1 의 mid 에 고정한 가격 칸(mid 따라 옮기면 이긴 공격 쪽 띠가 더 깊은 잔량으로 들어가 «보강»처럼 보인다 -- 12-15 하루 대조에서 부호 뒤집힘 확인).
fn defense(csv: &str, files: &[String]) {
    let rows: Rows = if csv.ends_with(".parquet") { // 대조용: lake 하루 parquet
        let c = duckdb::Connection::open_in_memory().unwrap();
        let mut st = c.prepare(&format!("select ts_sec, price_bin, buy_qty, sell_qty from read_parquet('{csv}') order by 1")).unwrap();
        st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))).unwrap().map(|r| r.unwrap()).collect()
    } else { std::fs::read_to_string(csv).unwrap().lines().map(|l| { let f: Vec<&str> = l.split(',').collect(); (f[0].parse().unwrap(), f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap()) }).collect() };
    let mut tape: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
    for r in &rows { let e = tape.entry(r.0).or_default(); e.0 += r.2; e.1 += r.3; }
    let c = duckdb::Connection::open_in_memory().unwrap();
    let mut st = c.prepare(&format!("select abs(sum(buy_qty)-sum(sell_qty)) from read_parquet('{LAKE}/coin=ETH/date=*/part.parquet') where ts_sec >= 1796083200 group by ts_sec")).unwrap();
    let mut nets: Vec<f64> = st.query_map([], |r| r.get(0)).unwrap().map(|r| r.unwrap()).collect();
    let thr = q(&mut nets, 0.995);
    let (tick, _, ks, idx_max) = rtcollect::ob5m::coin("ETHUSDT").unwrap();
    // 초 → (mid 칸, 첫 칸, ±30bp 안 칸별 매도 잔량, 매수 잔량) = 그 초 시작 북
    let mut book: BTreeMap<i64, (f64, i64, Vec<f32>, Vec<f32>)> = BTreeMap::new();
    for f in files {
        let mut lines = std::io::BufRead::split(std::io::BufReader::new(flate2::read::GzDecoder::new(std::fs::File::open(f).unwrap())), b'\n').map_while(Result::ok);
        rtcollect::ob5m::replay(&mut lines, tick, ks, idx_max, &mut |t, b, a, bb, ba| {
            let mid = (bb + ba) as f64 / 2.0;
            let w = (mid * 3e-3) as i64;
            let (lo, hi) = ((mid as i64 - w).max(0), (mid as i64 + w).min(a.len() as i64 - 1));
            let sl = |x: &[f64]| x[lo as usize..=hi as usize].iter().map(|&v| v as f32).collect::<Vec<f32>>();
            book.insert(t.div_euclid(1000), (mid, lo, sl(a), sl(b)));
        }, &mut |_| {});
    }
    let mut out = vec![];
    let (mut nr, mut mv) = ([0usize; 2], [0.0f64; 2]);
    for (&s, &(buy, sell)) in &tape {
        let net = buy - sell;
        if net.abs() < thr { continue; }
        let (Some(b1), Some(b11)) = (book.get(&(s + 1)), book.get(&(s + 11))) else { continue };
        let ask = net > 0.0;
        let fills: f64 = (s + 1..=s + 10).filter_map(|k| tape.get(&k)).map(|x| if ask { x.0 } else { x.1 }).sum();
        // 고정 띠: 매도 = [mid1, mid1·(1+10bp)] · 매수 = [mid1·(1−10bp), mid1]
        let (m1, w) = (b1.0 as i64, (b1.0 * 1e-3) as i64);
        let (x0, x1) = if ask { (m1, m1 + w) } else { (m1 - w, m1) };
        let dep = |b: &(f64, i64, Vec<f32>, Vec<f32>)| { let v = if ask { &b.2 } else { &b.3 }; (x0..=x1).filter_map(|x| v.get((x - b.1) as usize)).map(|&q| q as f64).sum::<f64>() };
        let dnet = dep(b11) - dep(b1) + fills;
        let retreat = dnet < 0.0;
        let m = net.signum() * (b11.0 / b1.0 - 1.0) * 1e4;
        nr[retreat as usize] += 1;
        mv[retreat as usize] += m;
        out.push(format!("{{\"t\":{s},\"buy\":{},\"retreat\":{retreat},\"move_bp\":{m:.2}}}", net > 0.0));
    }
    eprintln!("문턱 {thr:.1} ETH/초 · 큰 공격 {} · 보강 {} (10초 {:+.2}bp) · 물러남 {} (10초 {:+.2}bp)", nr[0] + nr[1], nr[0], mv[0] / nr[0].max(1) as f64, nr[1], mv[1] / nr[1].max(1) as f64);
    println!("{{\"thr\":{thr:.1},\"bursts\":[{}]}}", out.join(","));
}

pub fn run(a: &[String]) {
    match a.first().map(String::as_str) {
        Some("defense") => defense(&a[1], &a[2..]),
        Some("now") => now(LAKE, &a[1], &a[2]),
        Some("ana") => ana(a.get(1).map_or(LAKE, String::as_str)),
        _ => selftest(),
    }
}
