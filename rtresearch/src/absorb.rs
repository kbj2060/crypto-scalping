//! «흡수 중 극값» 5분 안 돌파율 A−C 새 자료 확인(사전등록 docs/prereg/absorb_break5m_20261215.md).
//!   absorb ana [lake tape 폴더] : 5종목 테이프(trade_tape_1s parquet) → tmp/absorb/results.md
//!   absorb selftest
//! 정의 원문 = scripts/research_eth_absorption_line_20260929.py(테이프 부분만 · 호가·빙산 B 뺌).
use std::collections::BTreeMap;
use std::fmt::Write as _;
use rtcollect::fight::{build, layer, roll, Ev, Rows, H5, HOLD};

const LAKE: &str = "/home/kbj20/crypto-scalping/data/lake/binance/tape";
const SYMS: [(&str, &str); 5] = [("ETH", "ethusdt"), ("BTC", "btcusdt"), ("SOXL", "soxlusdt"), ("QQQ", "qqqusdt"), ("SPY", "spyusdt")];

fn load(lake: &str, coin: &str) -> Rows {
    let c = duckdb::Connection::open_in_memory().unwrap();
    let mut st = c.prepare(&format!("select ts_sec, price_bin, buy_qty, sell_qty from read_parquet('{lake}/coin={coin}/date=*/part.parquet') where buy_qty+sell_qty>0 order by 1, 2")).unwrap();
    st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))).unwrap().map(|r| r.unwrap()).collect()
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

/// 큰 공격 문턱 = 지난 2주(12-01~) 1초 |매수 − 매도| 99.5분위
fn burst_thr(coin: &str) -> f64 {
    let c = duckdb::Connection::open_in_memory().unwrap();
    let mut st = c.prepare(&format!("select abs(sum(buy_qty)-sum(sell_qty)) from read_parquet('{LAKE}/coin={coin}/date=*/part.parquet') where ts_sec >= 1796083200 group by ts_sec")).unwrap();
    let mut nets: Vec<f64> = st.query_map([], |r| r.get(0)).unwrap().map(|r| r.unwrap()).collect();
    q(&mut nets, 0.995)
}

/// 공격 뒤 방어(10-07 «지정가 = 방어 · 시장가 = 공격» 정의 재구성 -- 원 스크립트 분실 · 계산 = rtcollect::fight::Def):
/// 테이프(CSV 또는 lake 하루 parquet) + 그 시간 depthdiff 파일들 → 큰 공격마다 물러남·보강 · 10초 공격 방향 mid 변화.
fn defense(csv: &str, files: &[String]) {
    let rows: Rows = if csv.ends_with(".parquet") { // 대조용: lake 하루 parquet
        let c = duckdb::Connection::open_in_memory().unwrap();
        let mut st = c.prepare(&format!("select ts_sec, price_bin, buy_qty, sell_qty from read_parquet('{csv}') order by 1")).unwrap();
        st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))).unwrap().map(|r| r.unwrap()).collect()
    } else { std::fs::read_to_string(csv).unwrap().lines().map(|l| { let f: Vec<&str> = l.split(',').collect(); (f[0].parse().unwrap(), f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap()) }).collect() };
    let mut tape: BTreeMap<i64, (f64, f64)> = BTreeMap::new();
    for r in &rows { let e = tape.entry(r.0).or_default(); e.0 += r.2; e.1 += r.3; }
    let thr = burst_thr("ETH");
    let (tick, _, ks, idx_max) = rtcollect::ob5m::coin("ETHUSDT").unwrap();
    let mut d = rtcollect::fight::Def::default();
    let mut out = vec![];
    let fills = |k: i64| tape.get(&k).copied().unwrap_or_default();
    for f in files {
        let mut lines = std::io::BufRead::split(std::io::BufReader::new(flate2::read::GzDecoder::new(std::fs::File::open(f).unwrap())), b'\n').map_while(Result::ok);
        rtcollect::ob5m::replay(&mut lines, tick, ks, idx_max, &mut |t, b, a, bb, ba| {
            d.snap(t, b, a, bb, ba);
            let s = t.div_euclid(1000) - 11;
            if let Some(x) = tape.get(&s) { if let Some(r) = d.eval(s, x.0 - x.1, thr, &fills) { out.push(r); } }
        }, &mut |_| {});
    }
    let (mut nr, mut mv) = ([0usize; 2], [0.0f64; 2]);
    for r in &out { nr[r.2 as usize] += 1; mv[r.2 as usize] += r.3; }
    eprintln!("문턱 {thr:.1} · 큰 공격 {} · 보강 {} (10초 {:+.2}bp) · 물러남 {} (10초 {:+.2}bp)", out.len(), nr[0], mv[0] / nr[0].max(1) as f64, nr[1], mv[1] / nr[1].max(1) as f64);
    let js: Vec<String> = out.iter().map(|r| format!("{{\"t\":{},\"buy\":{},\"retreat\":{},\"move_bp\":{:.2}}}", r.0, r.1, r.2, r.3)).collect();
    println!("{{\"thr\":{thr:.1},\"bursts\":[{}]}}", js.join(","));
}

/// 화면 표(rtserve/src/fight_hits.json): 종목마다 칸 · 변동성 5분위 문턱 · 층별 손절 거리 2·5·10·20bp 5분 걸림률(시험 구간 버팀 전체) · 큰 공격 문턱
fn hits(out: &str) {
    let mut js = vec![];
    for (coin, sym) in SYMS {
        let bucket = rtcollect::tape::bucket(sym);
        let Some(s) = prep(coin, &load(LAKE, coin), bucket) else { continue };
        let hit: Vec<String> = (0..5).map(|k| {
            let b: Vec<&Ev> = s.base.iter().filter(|e| layer(&s.cut, e.vol) == k).collect();
            format!("[{}]", (0..4).map(|o| format!("{:.3}", rate(&b, o))).collect::<Vec<_>>().join(","))
        }).collect();
        js.push(format!("\"{}\":{{\"bucket\":{bucket},\"cut\":[{}],\"hit\":[{}],\"thr\":{:.1}}}", coin.to_lowercase(), s.cut.map(|c| format!("{c:.2}")).join(","), hit.join(","), burst_thr(coin)));
    }
    std::fs::write(out, format!("{{{}}}\n", js.join(","))).unwrap();
    println!("{out}");
}

pub fn run(a: &[String]) {
    match a.first().map(String::as_str) {
        Some("defense") => defense(&a[1], &a[2..]),
        Some("hits") => hits(&a[1]),
        Some("now") => now(LAKE, &a[1], &a[2]),
        Some("ana") => ana(a.get(1).map_or(LAKE, String::as_str)),
        _ => selftest(),
    }
}
