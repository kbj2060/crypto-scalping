//! 4시간 MFE «견고 6» 전진 장부 (docs/experiments/mfe_robust6_fwd_prereg_20261209.md)
//!   FWD6_SET=shaky7 이면 «흔들림 7» 칸(docs/experiments/mfe_shaky7_fwd_prereg_20261213.md) -- 날짜·채점·잠금은 같다
//!   fwd6 append <작업 폴더(m1l_*.txt · ev_*.txt)> <장부.tsv>  : 시작(12-07) 이후 240분 창이 다 찬 사건만 덧붙임 · 이미 쓴 사건이 사라지거나 방향이 바뀌면 경고
//!   fwd6 status <장부.tsv>                                     : 칸×종목 건수·날짜만(결과 안 봄)
//!   fwd6 look <장부.tsv> [--force]                             : 점검일 전이면 거부 · --force 는 <장부>.violations 에 기록 후 엶
//! 사건 생성은 연구와 같은 명령(chartune sigdump · zzentry mfezz · mfex) -- 여기는 고르기·채점·잠금만.
use crate::zzentry::{load_m1, mfe_m1};
use crate::Rng;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

const DAY: i64 = 86_400_000;
const NB: usize = 2000;
const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
/// (장부 칸 이름, 연구 사건 칸 이름)
const CELLS: [(&str, &str); 6] = [
    ("sw_l", "chart:sw_l"), ("sw_h", "chart:sw_h"), ("fvg", "chart:fvg"),
    ("zz3", "zz3:R3-5 1% 꼭지 돌파 ∩ CVD·OI → VWMA 반대편 청산"), ("zz4", "zz4:R4-4 다리 안 VWMA 지정가(체결 봉)"), ("fabio", "x:x_fabio 경매 레벨 + 1분 델타"),
];
const CELLS7: [(&str, &str); 7] = [
    ("rsi2", "chart:rsi2"), ("orb_s", "chart:orb_s"), ("cci", "zzind:CCI 1h n20 ±100"), ("d_rsi2", "chart:d_rsi2"), ("d_bb", "chart:d_bb"),
    ("book5", "x:x_book5 호가 ±5% 불균형 분위 → 따르기"), ("chand", "old:chand60 샹들리에 22·3 뒤집힘"),
];
fn cells() -> (&'static str, &'static [(&'static str, &'static str)]) {
    if std::env::var("FWD6_SET").is_ok_and(|s| s == "shaky7") { ("흔들림 7", &CELLS7) } else { ("견고 6", &CELLS) }
}
fn day0(y: i64, m: i64, d: i64) -> i64 { rtbase::days_from_civil(y, m, d) * DAY }
fn start() -> i64 { day0(2026, 12, 7) }
fn interim() -> i64 { day0(2027, 3, 7) }
fn fin() -> i64 { day0(2027, 6, 5) }
fn now_ms() -> i64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as i64 }

/// 장부 한 줄: 칸 종목 알려진 시각 방향 MFE 신호 bp MFE 반대 bp A 기록일
#[derive(Clone, Debug, PartialEq)]
struct Row { cell: String, sym: String, known: i64, side: f64, ms: f64, mo: f64, a: f64 }
fn read_ledger(path: &str) -> Vec<Row> {
    std::fs::read_to_string(path).unwrap_or_default().lines().filter(|l| !l.starts_with('#') && !l.is_empty()).map(|l| {
        let w: Vec<&str> = l.split('\t').collect();
        Row { cell: w[0].into(), sym: w[1].into(), known: w[2].parse().unwrap(), side: w[3].parse().unwrap(), ms: w[4].parse().unwrap(), mo: w[5].parse().unwrap(), a: w[6].parse().unwrap() }
    }).collect()
}

fn append(dir: &str, ledger: &str) {
    let old = read_ledger(ledger);
    let have: HashMap<(String, String, i64), f64> = old.iter().map(|r| ((r.cell.clone(), r.sym.clone(), r.known), r.side)).collect();
    let name: HashMap<&str, &str> = cells().1.iter().map(|&(a, b)| (b, a)).collect();
    let m: HashMap<&str, Vec<[f64; 5]>> = SYMS.iter().filter(|s| std::path::Path::new(&format!("{dir}/m1l_{s}.txt")).exists()).map(|&s| (s, load_m1(&format!("{dir}/m1l_{s}.txt")))).collect();
    // 이번 실행이 만든 사건(시작 이후 · 고른 칸 묶음)
    let mut cur: BTreeMap<(String, String, i64), (f64, f64)> = BTreeMap::new();
    let mut evs: Vec<String> = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path().to_string_lossy().into_owned()).filter(|p| p.rsplit('/').next().is_some_and(|f| f.starts_with("ev_") && f.ends_with(".txt"))).collect();
    evs.sort();
    for f in &evs {
        for l in std::fs::read_to_string(f).unwrap().lines() {
            let w: Vec<&str> = l.split('\t').collect();
            let Some(&cell) = name.get(w[1]) else { continue };
            let known: i64 = w[2].parse().unwrap();
            if known < start() { continue }
            cur.insert((cell.into(), w[0].into(), known), (w[3].parse().unwrap(), w[4].parse().unwrap()));
        }
    }
    // 인과성 감시: 이미 쓴 사건은 이번에도 같은 방향으로 나와야 한다
    let mut warn = String::new();
    for (k, side) in &have {
        match cur.get(k) { Some((s, _)) if s == side => {}, Some((s, _)) => writeln!(warn, "방향 바뀜 {k:?} {side} → {s}").unwrap(), None => writeln!(warn, "사라짐 {k:?}").unwrap() }
    }
    let lnm = |v: f64| (v + 1e-4).ln();
    let mut add = String::new();
    let (mut n_new, mut n_wait) = (0, 0);
    if old.is_empty() && !std::path::Path::new(ledger).exists() { add.push_str("# cell\tsym\tknown_ms\tside\tmfe_sig_bp\tmfe_opp_bp\tA\n") }
    for ((cell, sym, known), (side, rf)) in &cur {
        if have.contains_key(&(cell.clone(), sym.clone(), *known)) { continue }
        let Some((ml, ms)) = m.get(sym.as_str()).and_then(|mm| mfe_m1(mm, *known, *rf)) else { n_wait += 1; continue };
        let (fs, fo) = if *side > 0.0 { (ml, ms) } else { (ms, ml) };
        writeln!(add, "{cell}\t{sym}\t{known}\t{side}\t{:.4}\t{:.4}\t{:.6}", fs * 1e4, fo * 1e4, side * (lnm(ml) - lnm(ms))).unwrap();
        n_new += 1;
    }
    use std::io::Write as _;
    std::fs::OpenOptions::new().create(true).append(true).open(ledger).unwrap().write_all(add.as_bytes()).unwrap();
    if !warn.is_empty() {
        std::fs::OpenOptions::new().create(true).append(true).open(format!("{ledger}.warn")).unwrap().write_all(format!("## {}\n{warn}", now_ms()).as_bytes()).unwrap();
        eprintln!("⚠ 인과성 경고 {}줄 → {ledger}.warn", warn.lines().count());
    }
    eprintln!("fwd6 append: 새 {n_new} · 창 미완 {n_wait} · 장부 {}", old.len() + n_new);
}

fn status(ledger: &str) {
    let rows = read_ledger(ledger);
    let mut n: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for r in &rows { *n.entry((r.cell.as_str(), r.sym.as_str())).or_default() += 1 }
    let days: BTreeSet<i64> = rows.iter().map(|r| r.known / DAY).collect();
    let mut s = format!("{} 전진 장부 · 사건 {} · 날 {} · 첫 {} · 끝 {}\n| 칸 | {} |\n|---|---|---|---|---|---|\n", cells().0, rows.len(), days.len(),
        days.first().map_or("—".into(), |d| rtbase::date_ymd(*d)), days.last().map_or("—".into(), |d| rtbase::date_ymd(*d)), SYMS.map(|s| &s[..s.len() - 4]).join(" | "));
    for &(c, _) in cells().1 { writeln!(s, "| {c} | {} |", SYMS.map(|sy| n.get(&(c, sy)).copied().unwrap_or(0).to_string()).join(" | ")).unwrap() }
    writeln!(s, "중간 점검 2027-03-07 · 최종 2027-06-05 (UTC) · 결과는 `fwd6 look` 으로만, 점검일 전에는 열지 않는다").unwrap();
    print!("{s}");
}

/// 묶음 점수 = 칸 점수(30건+ 종목 평균 A 의 같은 가중)의 같은 가중 평균 · 칸에 자격 종목이 없으면 칸 빠짐
fn bundle(rows: &[&Row], elig: &BTreeSet<(String, String)>) -> f64 {
    let mut acc: BTreeMap<(&str, &str), (f64, f64)> = BTreeMap::new();
    for r in rows { if elig.contains(&(r.cell.clone(), r.sym.clone())) { let e = acc.entry((&r.cell, &r.sym)).or_default(); e.0 += r.a; e.1 += 1.0 } }
    let mut cell: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    for ((c, _), (s, k)) in acc { if k > 0.0 { cell.entry(c).or_default().push(s / k) } }
    let v: Vec<f64> = cell.values().map(|x| x.iter().sum::<f64>() / x.len() as f64).collect();
    if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
}
/// (묶음 A, 단측 p, 자격 칸×종목) -- p = 날 블록 재표집(같은 날 모든 칸·종목 한 블록)
fn score(rows: &[Row], until: i64, rng: &mut Rng) -> (f64, f64, BTreeSet<(String, String)>) {
    let rs: Vec<&Row> = rows.iter().filter(|r| r.known < until).collect();
    let mut n: BTreeMap<(String, String), usize> = BTreeMap::new();
    for r in &rs { *n.entry((r.cell.clone(), r.sym.clone())).or_default() += 1 }
    let elig: BTreeSet<(String, String)> = n.into_iter().filter(|x| x.1 >= 30).map(|x| x.0).collect();
    let a = bundle(&rs, &elig);
    let mut by: BTreeMap<i64, Vec<&Row>> = BTreeMap::new();
    for r in &rs { by.entry(r.known / DAY).or_default().push(r) }
    let d: Vec<Vec<&Row>> = by.into_values().collect();
    if d.is_empty() { return (a, f64::NAN, elig) }
    let le = (0..NB).filter(|_| { let mut s: Vec<&Row> = vec![]; for _ in 0..d.len() { s.extend(d[rng.next(d.len())].iter().copied()) } !(bundle(&s, &elig) > 0.0) }).count();
    (a, le as f64 / NB as f64, elig)
}

fn look(ledger: &str, force: bool) {
    let t = now_ms();
    if t < interim() {
        if !force { eprintln!("거부: 중간 점검일(2027-03-07 UTC) 전 · 건수는 `fwd6 status`"); std::process::exit(2) }
        use std::io::Write as _;
        std::fs::OpenOptions::new().create(true).append(true).open(format!("{ledger}.violations")).unwrap().write_all(format!("{t}\t점검일 전 결과 열람(--force)\n").as_bytes()).unwrap();
        eprintln!("⚠ 점검일 전 열람 → {ledger}.violations 에 기록");
    }
    let rows = read_ledger(ledger);
    let (stage, until) = if t >= fin() { ("최종", fin()) } else { ("중간", interim()) };
    let (a, p, elig) = score(&rows, until, &mut Rng(0x6f776436));
    let verdict = match stage { "최종" => if a > 0.0 && p < 0.10 { "통과(예측 등급)" } else { "불통과" }, _ => if a > 0.0 { "계속" } else { "기각·종료" } };
    println!("{stage} 판정 · 사건 < {} · 묶음 A {a:+.4} · 단측 p {p:.4} · 자격 {}칸×종목 → {verdict}", rtbase::date_ymd(until / DAY), elig.len());
}

pub fn run(a: &[String]) {
    match a.first().map(String::as_str) {
        Some("append") => append(&a[1], &a[2]),
        Some("status") => status(&a[1]),
        Some("look") => look(&a[1], a.get(2).is_some_and(|x| x == "--force")),
        _ => eprintln!("fwd6 append <작업 폴더> <장부> | fwd6 status <장부> | fwd6 look <장부> [--force]"),
    }
}

pub fn selftest() {
    let r = |cell: &str, sym: &str, d: i64, a: f64| Row { cell: cell.into(), sym: sym.into(), known: start() + d * DAY, side: 1.0, ms: 0.0, mo: 0.0, a };
    // 칸 sw_l: ETH 30건 A=+1 · BTC 29건(자격 없음) A=−9 → 칸 +1 · 칸 fvg: ETH 30건 A=−0.5 → 묶음 (+1 − 0.5)/2
    let mut v: Vec<Row> = (0..30).map(|i| r("sw_l", "ETHUSDT", i, 1.0)).collect();
    v.extend((0..29).map(|i| r("sw_l", "BTCUSDT", i, -9.0)));
    v.extend((0..30).map(|i| r("fvg", "ETHUSDT", i, -0.5)));
    let (a, p, elig) = score(&v, fin(), &mut Rng(1));
    assert!((a - 0.25).abs() < 1e-12, "묶음 {a}");
    assert_eq!(elig.len(), 2);
    assert!(p < 0.01, "날마다 +1·−0.5 → 항상 양수 p {p}");
    // until 로 자름: 0~9일만 → 자격 없음 → NaN
    assert!(score(&v, start() + 10 * DAY, &mut Rng(1)).0.is_nan());
    assert!(interim() < fin() && start() < interim());
    eprintln!("fwd6 selftest OK");
}
