//! 호가 빈칸 두 축(2026-12-06) — 사전등록 docs/prereg/ob_xbook_round_20261206.md(정의·문턱 그대로, 튜닝 0)
//!   xbook panel <from> <to> : ETHUSDT·BTCUSDT 호가 원본 → rtcore::tilt::Book(라이브 기울기와 같은 북·식) → tmp/xbook/<SYM>_<날>.bin(1초 [mid, OBI-10, OBI-25] f64)
//!   xbook ana               : (A) BTC 호가 → ETH · (B) 라운드 넘버 되돌림·가속 → tmp/xbook/results.md
//!   xbook selftest
use crate::walls::{pc_line, pc_stats, Ols, DAY, T_DES, T_END, T_TEST};
use crate::{boot, day_add, Rng};
use serde_json::Value;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};

const OUT: &str = "tmp/xbook";
const SYMS: [&str; 2] = ["ETHUSDT", "BTCUSDT"];
const RS: [i64; 5] = [1, 5, 15, 60, 300];

/// 하루 = 시각 파일 24개를 각자 재생(파일 첫 줄 REST 스냅숏 · tiltic 과 같은 방식) → 초별 [mid, OBI-10, OBI-25]
fn run_day(sym: &str, day: &str) {
    let t0 = crate::walls::day_sec(day);
    let mut v = vec![[f64::NAN; 3]; DAY as usize];
    for h in 0..24 {
        let Ok(f) = std::fs::File::open(format!("data/live/orderflow/depthdiff/{sym}/{day}T{h:02}.jsonl.gz")) else { eprintln!("없음 {sym} {day}T{h:02}"); continue };
        let (mut book, mut cur): (Option<rtcore::tilt::Book>, Option<i64>) = (None, None);
        let mut put = |s: i64, b: &Option<rtcore::tilt::Book>| {
            let i = s - t0;
            if !(0..DAY).contains(&i) { return }
            if let (Some((bb, ba)), Some((o10, o25))) = (b.as_ref().and_then(|b| b.best()), b.as_ref().and_then(|b| b.obi())) {
                v[i as usize] = [(bb + ba) / 2.0, o10, o25];
            }
        };
        for line in BufReader::new(flate2::read::MultiGzDecoder::new(f)).split(b'\n') {
            let Ok(line) = line else { break };
            if line.starts_with(b"{\"_gap\"") { book = None; continue }
            let Ok(m) = serde_json::from_slice::<Value>(&line) else { continue };
            if line.starts_with(b"{\"_snapshot\"") { book = rtcore::tilt::Book::from_snapshot(&m["_snapshot"]); continue }
            if m["e"].as_str() != Some("depthUpdate") { continue }
            let sec = m["T"].as_i64().unwrap_or(0).div_euclid(1000);
            if let Some(c) = cur.filter(|&c| sec > c) {
                put(c, &book); // 빈 초(≤5초)는 그 초 끝 상태 = 직전 상태
                for g in c + 1..sec.min(c + 6) { put(g, &book) }
            }
            cur = Some(sec);
            if let Some(b) = book.as_mut() { if b.apply(&m) == rtcore::tilt::Step::Resync { book = None } }
        }
        if let Some(c) = cur { put(c, &book) }
    }
    let mut w = std::io::BufWriter::new(std::fs::File::create(format!("{OUT}/{sym}_{day}.bin")).unwrap());
    for r in &v { for x in r { w.write_all(&x.to_le_bytes()).unwrap() } }
    println!("{sym} {day}: 유효 {}", v.iter().filter(|r| r[0].is_finite()).count());
}

/// 코인 하나의 열 [mid, OBI-10, OBI-25] (색인 = T_DES 부터 초)
fn load(sym: &str) -> [Vec<f64>; 3] {
    let n = (T_END - T_DES) as usize;
    let mut c = [vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n]];
    let mut day = "2026-10-01".to_string();
    for d in 0..n / DAY as usize {
        if let Ok(mut f) = std::fs::File::open(format!("{OUT}/{sym}_{day}.bin")) {
            let mut buf = vec![];
            f.read_to_end(&mut buf).unwrap();
            for (k, ch) in buf.chunks_exact(24).enumerate() {
                for j in 0..3 { c[j][d * DAY as usize + k] = f64::from_le_bytes(ch[j * 8..j * 8 + 8].try_into().unwrap()) }
            }
        }
        day = day_add(&day, 1);
    }
    c
}

fn ret(mid: &[f64], i: usize, k: i64) -> f64 {
    let j = i as i64 + k;
    if j < 0 || j as usize >= mid.len() { return f64::NAN }
    let (a, b) = if k < 0 { (mid[j as usize], mid[i]) } else { (mid[i], mid[j as usize]) };
    (b / a - 1.0) * 1e4
}

/// y(i) 를 x(i) 로 회귀(설계 구간만 적합) → 전 구간 잔차
fn resid(n: usize, x: &dyn Fn(usize) -> Option<Vec<f64>>, y: &dyn Fn(usize) -> f64) -> Vec<f32> {
    let des = (T_TEST - T_DES) as usize;
    let mut o: Option<Ols> = None;
    for i in 0..des {
        if let (Some(xv), v) = (x(i), y(i)) { if v.is_finite() { o.get_or_insert_with(|| Ols::new(xv.len())).add(&xv, v) } }
    }
    let mut o = o.unwrap();
    o.solve();
    (0..n).map(|i| match (x(i), y(i)) { (Some(xv), v) if v.is_finite() => (v - o.pred(&xv)) as f32, _ => f32::NAN }).collect()
}

// ── (B) 라운드 넘버 ──

/// 다가옴 사건 (초 색인, 레벨, 방향 a: +1 = 아래에서 옴)
fn touches(mid: &[f64], step: f64, off: f64) -> Vec<(usize, f64, i8)> {
    let mut st: HashMap<i64, (bool, i8)> = HashMap::new(); // 레벨 k → (장전, 온 쪽)
    let mut out = vec![];
    let mut prev = f64::NAN;
    for (i, &m) in mid.iter().enumerate() {
        if !m.is_finite() { continue }
        let k0 = ((m - off) / step).floor() as i64;
        for k in [k0, k0 + 1] {
            let l = k as f64 * step + off;
            let d = (m - l).abs() / l * 1e4;
            let e = st.entry(k).or_insert((false, 0));
            let crossed = prev.is_finite() && (prev - l).signum() != (m - l).signum();
            if d > 20.0 {
                *e = (true, if m < l { 1 } else { -1 });
            } else if e.0 && (d <= 2.0 || crossed) {
                out.push((i, l, e.1));
                e.0 = false;
            }
        }
        prev = m;
    }
    out
}

/// (되돌림?: Some(true/false) · 1시간 안 판가름 없음 = None, 넘은 뒤 300초 a 방향 수익 bp)
fn outcome(mid: &[f64], i: usize, l: f64, a: i8) -> (Option<bool>, Option<f64>) {
    let a = a as f64;
    let (mut res, mut acc) = (None, None);
    for j in i + 1..(i + 3601).min(mid.len()) {
        let m = mid[j];
        if !m.is_finite() { continue }
        let x = a * (m / l - 1.0) * 1e4; // 넘어간 쪽 +
        if res.is_none() { if x <= -20.0 { res = Some(true) } else if x >= 20.0 { res = Some(false) } }
        if acc.is_none() && x >= 5.0 {
            let r = ret(mid, j, 300);
            acc = Some(if r.is_finite() { Some(a * r) } else { None });
        }
        if res.is_some() && acc.is_some() { break }
    }
    (res, acc.flatten())
}

/// 날짜별 [되돌림 라운드, 수, 되돌림 가짜, 수] · [가속 합 라운드, 수, 가속 합 가짜, 수]
fn round_aggs(mid: &[f64], step: f64, round: &[f64], fake: &[f64], keep: &dyn Fn(f64) -> bool) -> (Vec<[f64; 4]>, Vec<[f64; 4]>) {
    let nd = mid.len() / DAY as usize;
    let (mut b1, mut b2) = (vec![[0.0; 4]; nd], vec![[0.0; 4]; nd]);
    for (g, offs) in [(0usize, round), (2, fake)] {
        for &off in offs {
            for (i, l, a) in touches(mid, step, off) {
                if g == 0 && !keep(l) { continue } // 걸러내기는 라운드 쪽만(가짜 격자는 그대로 대조)
                let (r, c) = outcome(mid, i, l, a);
                let d = i / DAY as usize;
                if let Some(r) = r { b1[d][g] += r as u8 as f64; b1[d][g + 1] += 1.0 }
                if let Some(c) = c { b2[d][g] += c; b2[d][g + 1] += 1.0 }
            }
        }
    }
    (b1, b2)
}

fn sums(v: &[[f64; 4]]) -> [f64; 4] { v.iter().fold([0.0; 4], |mut s, x| { for k in 0..4 { s[k] += x[k] } s }) }

fn ana() {
    let n = (T_END - T_DES) as usize;
    let [em, e10, e25] = load("ETHUSDT");
    let [bm, b10, b25] = load("BTCUSDT");
    let mut md = String::from("# 호가 빈칸 두 축 — 결과(자동 생성 · xbook ana)\n\n사전등록 docs/prereg/ob_xbook_round_20261206.md · 설계 10-01~10-31 · 시험 11-01~12-05\n\n");
    let cov = |m: &[f64], a: usize, b: usize| m[a..b].iter().filter(|x| x.is_finite()).count() as f64 / (b - a) as f64 * 100.0;
    let des = (T_TEST - T_DES) as usize;
    let _ = writeln!(md, "유효 초: ETH 설계 {:.1}% · 시험 {:.1}% | BTC 설계 {:.1}% · 시험 {:.1}%\n", cov(&em, 0, des), cov(&em, des, n), cov(&bm, 0, des), cov(&bm, des, n));
    // (A)
    let rets = |m: &[f64], i: usize| RS.iter().map(|&k| ret(m, i, -k)).collect::<Vec<f64>>();
    let both = |i: usize| -> Vec<f64> { let mut x = vec![1.0]; x.extend(rets(&em, i)); x.extend(rets(&bm, i)); x };
    let fin = |x: Vec<f64>| x.iter().all(|v| v.is_finite()).then_some(x);
    md += "## (A) 편상관(날짜별 평균)\n\n| 지표 | 지평 | 설계 | 시험 | 시험 90%·하한 | 같은 부호 날 | 위약(|값|) | 11-29~ |\n|---|---|---|---|---|---|---|---|\n";
    let ctl_a = |i: usize| fin({ let mut x = both(i); x.push(e10[i]); x.push(e25[i]); x });
    let ctl_pc = |i: usize| fin(both(i));
    let ctl_rev = |i: usize| fin({ let mut x = both(i); x.push(b10[i]); x.push(b25[i]); x });
    let mut main = HashMap::new();
    for h in [1i64, 5, 15, 60, 300] {
        let fy = resid(n, &ctl_pc, &|i| ret(&em, i, h));
        let p = pc_stats(&resid(n, &ctl_pc, &|i| e25[i]), &fy);
        md += &pc_line("양성 대조 ETH OBI-25(두 코인 수익 통제)", h, &p); md.push('\n');
        if h == 15 { main.insert("pc", p); }
        let fy = resid(n, &ctl_a, &|i| ret(&em, i, h));
        let p = pc_stats(&resid(n, &ctl_a, &|i| b25[i]), &fy);
        md += &pc_line("A BTC OBI-25 → ETH(+ETH 기울기)", h, &p); md.push('\n');
        if h == 15 { main.insert("a", p); }
        eprintln!("A {h} 끝");
    }
    for (name, f, ctl, tgt) in [("보조 BTC OBI-10 → ETH", &b10, &ctl_a as &dyn Fn(usize) -> Option<Vec<f64>>, &em), ("보조 거꾸로 ETH OBI-25 → BTC(+BTC 기울기)", &e25, &ctl_rev, &bm)] {
        let p = pc_stats(&resid(n, ctl, &|i| f[i]), &resid(n, ctl, &|i| ret(tgt, i, 15)));
        md += &pc_line(name, 15, &p); md.push('\n');
    }
    let (pc, a) = (&main["pc"], &main["a"]);
    let ctrl = pc.b[1] > 0.0 && pc.des > 0.0;
    let ap = a.b[1] > 0.0 && a.des > 0.0 && a.test > 0.0 && a.pos >= 0.55 && a.plc >= 0.90;
    let ac = !ap && a.test > 0.0 && a.des > 0.0 && a.pos >= 0.55;
    // (B)
    let fake = [7.0, 13.0, 19.0, 23.0, 31.0, 37.0, 41.0, 43.0];
    let dd = des / DAY as usize;
    md += "\n## (B) 라운드 넘버(ETH 1초 mid · 다가옴 = 20bp 밖에서 ±2bp 안으로)\n\n| 레벨 | 구간 | 되돌림 라운드 | 되돌림 가짜 | 차 [단측 90% 하한] | 넘은 뒤 5분 라운드 | 가짜 | 차 [하한] |\n|---|---|---|---|---|---|---|---|\n";
    let mut bres = HashMap::new();
    for (name, step, round, fk, keep) in [("$50", 50.0, vec![0.0], fake.to_vec(), &(|_l: f64| true) as &dyn Fn(f64) -> bool),
                                          ("$100 만(보조)", 50.0, vec![0.0], fake.to_vec(), &(|l: f64| (l / 100.0).fract().abs() < 1e-9) as &dyn Fn(f64) -> bool),
                                          ("$10(보조)", 10.0, vec![0.0], vec![3.0, 7.0], &(|_l: f64| true) as &dyn Fn(f64) -> bool)] {
        let (b1, b2) = round_aggs(&em, step, &round, &fk, keep);
        for (pn, a0, a1) in [("설계", 0, dd), ("시험", dd, b1.len())] {
            let (s1, s2) = (sums(&b1[a0..a1]), sums(&b2[a0..a1]));
            let (e1, l1, _, _) = boot(&b1[a0..a1]);
            let (e2, l2, _, _) = boot(&b2[a0..a1]);
            let _ = writeln!(md, "| {name} | {pn} | {:.1}% ({:.0}/{:.0}) | {:.1}% ({:.0}/{:.0}) | {:+.1}pp [{:+.1}] | {:+.2}bp ({:.0}) | {:+.2}bp ({:.0}) | {:+.2}bp [{:+.2}] |",
                s1[0] / s1[1] * 100.0, s1[0], s1[1], s1[2] / s1[3] * 100.0, s1[2], s1[3], e1 * 100.0, l1 * 100.0, s2[0] / s2[1], s2[1], s2[2] / s2[3], s2[3], e2, l2);
            if name == "$50" { bres.insert((pn, 1), (e1, l1)); bres.insert((pn, 2), (e2, l2)); }
        }
    }
    let bj = |k: usize| { let (d, t) = (bres[&("설계", k)], bres[&("시험", k)]); (t.1 > 0.0 && d.0 > 0.0, t.0 > 0.0 && d.0 > 0.0) };
    let ((b1p, b1c), (b2p, b2c)) = (bj(1), bj(2));
    let v = |p: bool, c: bool| if p { "통과" } else if c { "통과 후보" } else { "불통과" };
    let _ = writeln!(md, "\n## 판정\n\n- 양성 대조 ETH OBI-25 → ETH 15초: {} (시험 {:+.4} · 하한 {:+.4})\n- **A BTC 호가 → ETH 15초**: {}\n- **B1 라운드 넘버 되돌림**: {}\n- **B2 라운드 넘버 넘으면 가속**: {}",
        if ctrl { "통과" } else { "실패" }, pc.test, pc.b[1], if ctrl { v(ap, ac) } else { "판정 불가(양성 대조 실패)" }, v(b1p, b1c), v(b2p, b2c));
    // 보조: 다가온 큰 벽(벽 연구 touch 파일) 가격이 라운드에 몰리나
    let mut bins = vec![];
    if let Ok(rd) = std::fs::read_dir("tmp/walls") {
        for e in rd.filter_map(|e| e.ok()) {
            if !e.file_name().to_str().unwrap().starts_with("touch_") { continue }
            for l in std::fs::read_to_string(e.path()).unwrap().lines() { if let Some(b) = l.split(',').nth(2).and_then(|x| x.parse::<i64>().ok()) { bins.push(b) } }
        }
    }
    if !bins.is_empty() {
        let sh = |k: i64| bins.iter().filter(|b| *b % k == 0).count() as f64 / bins.len() as f64 * 100.0;
        let _ = writeln!(md, "\n## 보조\n\n- 다가온 큰 벽 {}개 중 가격이 $10 배수 {:.1}%(무작위 기대 1%) · $50 배수 {:.2}%(기대 0.2%) · $1 배수 {:.1}%(기대 10%)", bins.len(), sh(100), sh(500), sh(10));
    }
    std::fs::write(format!("{OUT}/results.md"), &md).unwrap();
    println!("{md}");
}

pub fn run(a: &[String]) {
    match a.first().map(String::as_str) {
        Some("panel") => {
            std::fs::create_dir_all(OUT).unwrap();
            let mut days = vec![a[1].clone()];
            while days.last().unwrap() < &a[2] { let nx = day_add(days.last().unwrap(), 1); days.push(nx); }
            let jobs: Vec<(&str, &String)> = SYMS.iter().flat_map(|s| days.iter().map(move |d| (*s, d))).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            let workers: usize = std::env::var("OFV_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(6);
            std::thread::scope(|sc| {
                for _ in 0..workers {
                    sc.spawn(|| loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if k >= jobs.len() { break }
                        run_day(jobs[k].0, jobs[k].1);
                    });
                }
            });
        }
        Some("ana") => ana(),
        Some("selftest") => selftest(),
        _ => eprintln!("xbook panel <from> <to> | ana | selftest"),
    }
}

pub fn selftest() {
    // 다가옴·되돌림: 2980 → 3000 에 닿고 → 2990 으로 물러남 = $50 레벨 3000, 아래에서(+1), 되돌림
    let mut m: Vec<f64> = (0..200).map(|i| 2980.0 + i as f64 * 0.1).collect(); // 2980 ~ 2999.9
    m.extend((0..200).map(|i| 3000.0 - i as f64 * 0.05)); // 3000 → 2990.05
    let t = touches(&m, 50.0, 0.0);
    assert_eq!(t.len(), 1, "{t:?}");
    assert_eq!((t[0].1, t[0].2), (3000.0, 1));
    assert_eq!(outcome(&m, t[0].0, 3000.0, 1).0, Some(true));
    // 넘어감: 2980 → 3020 에 머묾 → 되돌림 아님 · 5bp(3001.5) 넘은 초부터 300초 수익(+방향)
    let mut m: Vec<f64> = (0..400).map(|i| 2980.0 + i as f64 * 0.1).collect(); // → 3019.9
    m.extend(std::iter::repeat_n(3019.9, 400));
    let t = touches(&m, 50.0, 0.0);
    let (r, c) = outcome(&m, t[0].0, 3000.0, 1);
    assert_eq!(r, Some(false));
    let j = m.iter().position(|&x| (x / 3000.0 - 1.0) * 1e4 >= 5.0).unwrap();
    assert!((c.unwrap() - (3019.9 / m[j] - 1.0) * 1e4).abs() < 1e-9, "{c:?}");
    // 한 초에 레벨을 건너뛰어도(±2bp 밖) 다가옴으로 잡는다 · 재장전 전엔 다시 안 잡는다
    let m = vec![2990.0, 2995.0, 3005.0, 2999.5, 3000.0];
    let t = touches(&m, 50.0, 0.0);
    assert_eq!(t.len(), 1, "{t:?}");
    // 잔차 상관 장치: 심은 신호 → 시험 상관 ≈ 1 · 위약 ≈ 0
    let n = (T_END - T_DES) as usize;
    let mut r = Rng(11);
    let fx: Vec<f32> = (0..n).map(|_| r.next(1000) as f32).collect();
    let p = pc_stats(&fx, &fx);
    assert!(p.test > 0.99 && p.plc > 0.99 && p.b[1] > 0.99, "{}", p.test);
    println!("xbook selftest ok");
}
