//! 하이퍼리퀴드 공개 TWAP·지갑 정보력 → ETH 다음 30분(2026-12-06) — 사전등록 docs/prereg/hl_wallet_twap_signal_20261206.md
//!   hlw <HL ETH 체결 폴더(<UTC 날>.duckdb[.gz])> → tmp/hlw_20261206/results.md
//! 정의·문턱은 사전등록 «정의 (동결)» 절 그대로. 결정 = 봉 t 마감 · 재료 = 봉 ≤ t · 라벨 = c[t+h]/c[t](bp).
use crate::judge::hit;
use crate::Rng;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

const OUT: &str = "tmp/hlw_20261206";
const DAY: usize = 288;
const P_EXP: i64 = 1_790_812_800; // 2026-10-01 00:00 UTC
const P_TEST: i64 = 1_793_491_200; // 2026-11-01
const P_END: i64 = 1_796_515_200; // 2026-12-06
const W2: i64 = 1_792_627_200; // 2026-10-22 = H2 첫 창
const NPL: usize = 200; // 무작위 코호트·원형 이동 횟수
const TOP: usize = 50;

/// wb = (봉 색인, 지갑, 순 테이커 부호 명목) 봉 순 · wo[t]..wo[t+1] = 봉 t 의 줄 · tw = (지갑, 부호, 초, 명목) 0 해시 체결
struct D { b0: i64, c: Vec<f64>, ok: Vec<bool>, flow: Vec<f64>, wb: Vec<(u32, u32, f64)>, wo: Vec<usize>, tw: Vec<(u32, i8, i64, f64)> }

impl D {
    fn n(&self) -> usize { self.c.len() }
    fn sec(&self, t: usize) -> i64 { (self.b0 + t as i64) * 300 }
    fn bar(&self, sec: i64) -> usize { (sec / 300 - self.b0).clamp(0, self.n() as i64) as usize }
    fn ret(&self, t: usize, h: usize) -> f64 {
        if t + h < self.n() && (t..=t + h).all(|i| self.ok[i]) { (self.c[t + h] / self.c[t] - 1.0) * 1e4 } else { f64::NAN }
    }
    fn new(b0: i64, c: Vec<f64>, ok: Vec<bool>, flow: Vec<f64>, mut wb: Vec<(u32, u32, f64)>, tw: Vec<(u32, i8, i64, f64)>) -> D {
        wb.sort_by_key(|r| (r.0, r.1));
        wb.dedup_by(|b, a| a.0 == b.0 && a.1 == b.1 && { a.2 += b.2; true }); // 파일 경계에 걸친 같은 (봉, 지갑)
        let mut wo = vec![0; c.len() + 1];
        for r in &wb { wo[r.0 as usize + 1] += 1 }
        for i in 0..c.len() { wo[i + 1] += wo[i] }
        D { b0, c, ok, flow, wb, wo, tw }
    }
    /// 창 [a, b) 의 지갑 점수: (지갑, 점수, Σ|n|) — 자격(활동 봉 ≥ 100 · Σ|n| ≥ 100만)만. r[t] 는 t+1 < b 까지만(다음 창 봉 안 씀).
    fn scores(&self, a: usize, b: usize) -> Vec<(u32, f64, f64)> {
        let (mut nn, mut sr) = (0.0, 0.0);
        let mut acc: HashMap<u32, [f64; 4]> = HashMap::new(); // Σn·r, Σn, Σ|n|, 활동 봉
        for t in a..b.saturating_sub(1) {
            let r = self.ret(t, 1);
            if !r.is_finite() { continue; }
            nn += 1.0; sr += r;
            for &(_, w, x) in &self.wb[self.wo[t]..self.wo[t + 1]] {
                let e = acc.entry(w).or_default();
                e[0] += x * r; e[1] += x; e[2] += x.abs(); e[3] += 1.0;
            }
        }
        let mut v: Vec<(u32, f64, f64)> = acc.into_iter().filter(|(_, e)| e[3] >= 100.0 && e[2] >= 1e6).map(|(w, e)| (w, (e[0] - e[1] * sr / nn) / e[2], e[2])).collect();
        v.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap().then(x.0.cmp(&y.0))); // 점수 내림차순 · 동점은 지갑 번호(재현)
        v
    }
}

/// (지갑, 부호, 초) 순으로 정렬된 0 해시 체결마다 «선 TWAP 조각인가». 조각 = 앞 조각 시작과 20초 미만이면 같은 조각 ·
/// 달리기 = 조각 시작 사이 ≤ 65초 · 10번째 조각부터 참.
fn twap_lead(rows: &[(u32, i8, i64, f64)]) -> Vec<bool> {
    let (mut key, mut s0, mut k) = ((u32::MAX, 0i8), 0i64, 0u32);
    rows.iter().map(|&(w, sg, s, _)| {
        if (w, sg) != key || s - s0 > 65 { (key, s0, k) = ((w, sg), s, 1) } else if s - s0 >= 20 { s0 = s; k += 1 }
        k >= 10
    }).collect()
}

/// 사건 방향(±1) 또는 0: v[t] ≠ 0 이고 |v[t]| ≥ 직전 2,016봉의 0 아닌 |v| 중앙값(0 아닌 값 50개 미만이면 없음).
fn events(v: &[f64]) -> Vec<f64> {
    let mut buf = vec![];
    (0..v.len()).map(|t| {
        if v[t] == 0.0 { return 0.0; }
        buf.clear();
        buf.extend(v[t.saturating_sub(2016)..t].iter().filter(|x| **x != 0.0).map(|x| x.abs()));
        if buf.len() < 50 { return 0.0; }
        let m = buf.len() / 2;
        let med = *buf.select_nth_unstable_by(m, |a, b| a.partial_cmp(b).unwrap()).1;
        if v[t].abs() >= med { v[t].signum() } else { 0.0 }
    }).collect()
}

fn spearman(x: &[f64], y: &[f64]) -> f64 {
    let rank = |v: &[f64]| { let mut i: Vec<usize> = (0..v.len()).collect(); i.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap()); let mut r = vec![0.0; v.len()]; for (k, &j) in i.iter().enumerate() { r[j] = k as f64 } r };
    let (a, b, n) = (rank(x), rank(y), x.len() as f64);
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for i in 0..x.len() { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma).powi(2); sbb += (b[i] - mb).powi(2) }
    sab / (saa * sbb).sqrt()
}

fn load(dir: &str) -> D {
    std::fs::create_dir_all(OUT).unwrap();
    let mut days: BTreeMap<String, Vec<std::path::PathBuf>> = BTreeMap::new();
    for p in std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()) {
        let nm = p.file_name().unwrap().to_string_lossy().to_string();
        if nm.ends_with(".duckdb") || nm.ends_with(".duckdb.gz") { days.entry(nm[..10].to_string()).or_default().push(p) }
    }
    let con = duckdb::Connection::open_in_memory().unwrap();
    let mut bars: HashMap<i64, (i64, f64, f64)> = HashMap::new(); // 봉 → (마지막 체결 ms, 그 가격, 순 흐름)
    let (mut wid, mut wb, mut tw, mut gaps): (HashMap<String, u32>, Vec<(i64, u32, f64)>, Vec<(u32, i8, i64, f64)>, Vec<(i64, i64)>) = Default::default();
    for (day, ps) in &days {
        let mut src = vec![];
        for (k, p) in ps.iter().enumerate() {
            let s = if p.extension().is_some_and(|e| e == "gz") { // 같은 날 .duckdb 와 .gz 가 둘 다 있을 수 있다 → 둘 다 읽고 tid 로 합침
                let tmp = format!("{OUT}/_tmp{k}.duckdb");
                std::io::copy(&mut flate2::read::GzDecoder::new(std::fs::File::open(p).unwrap()), &mut std::fs::File::create(&tmp).unwrap()).unwrap();
                tmp
            } else { p.to_string_lossy().to_string() };
            match con.execute_batch(&format!("ATTACH '{s}' AS s{k} (READ_ONLY)")) { Ok(_) => src.push(k), Err(e) => eprintln!("{day} 건너뜀({s}): {e}") } // 쓰는 중에 복사된 오늘 파일
        }
        if src.is_empty() { continue; }
        let un = src.iter().map(|k| format!("SELECT ts_ms, tid, hash, side, px, sz, buyer, seller FROM s{k}.hl_trades WHERE coin='ETH' AND buyer<>seller")).collect::<Vec<_>>().join(" UNION ALL ");
        con.execute_batch(&format!("CREATE OR REPLACE TEMP TABLE t AS SELECT ts_ms, tid, hash, px, px*sz AS usd, (CASE WHEN side='B' THEN 1 ELSE -1 END)::INTEGER AS sg, CASE WHEN side='B' THEN buyer ELSE seller END AS w FROM ({un}) QUALIFY row_number() OVER (PARTITION BY tid ORDER BY ts_ms)=1")).unwrap();
        let mut st = con.prepare("SELECT (ts_ms//300000)::BIGINT, max(ts_ms)::BIGINT, last(px ORDER BY ts_ms, tid), sum(sg*usd) FROM t GROUP BY 1").unwrap();
        let mut rows = st.query([]).unwrap();
        while let Some(r) = rows.next().unwrap() {
            let (b, ts, px, f): (i64, i64, f64, f64) = (r.get(0).unwrap(), r.get(1).unwrap(), r.get(2).unwrap(), r.get(3).unwrap());
            let e = bars.entry(b).or_insert((i64::MIN, f64::NAN, 0.0));
            if ts > e.0 { (e.0, e.1) = (ts, px) }
            e.2 += f;
        }
        let mut id = |w: String| { let n = wid.len() as u32; *wid.entry(w).or_insert(n) };
        let mut st = con.prepare("SELECT w, (ts_ms//300000)::BIGINT, sum(sg*usd) FROM t GROUP BY 1, 2").unwrap();
        let mut rows = st.query([]).unwrap();
        while let Some(r) = rows.next().unwrap() { wb.push((r.get(1).unwrap(), id(r.get(0).unwrap()), r.get(2).unwrap())) }
        let mut st = con.prepare("SELECT w, sg, (ts_ms//1000)::BIGINT, sum(usd) FROM t WHERE hash LIKE '0x0000000000000000%' GROUP BY 1, 2, 3").unwrap();
        let mut rows = st.query([]).unwrap();
        while let Some(r) = rows.next().unwrap() { tw.push((id(r.get(0).unwrap()), r.get::<_, i32>(1).unwrap() as i8, r.get(2).unwrap(), r.get(3).unwrap())) }
        for k in src {
            let mut st = con.prepare(&format!("SELECT from_ms, to_ms FROM s{k}.gaps")).unwrap();
            let mut rows = st.query([]).unwrap();
            while let Some(r) = rows.next().unwrap() { gaps.push((r.get(0).unwrap(), r.get(1).unwrap())) }
            drop(rows); drop(st);
            con.execute_batch(&format!("DETACH s{k}")).unwrap();
        }
    }
    let (b0, b1) = (*bars.keys().min().unwrap(), *bars.keys().max().unwrap());
    let n = (b1 - b0) as usize + 1;
    let (mut c, mut ok, mut flow) = (vec![f64::NAN; n], vec![false; n], vec![0.0; n]);
    for (b, (_, px, f)) in &bars { let i = (b - b0) as usize; (c[i], ok[i], flow[i]) = (*px, true, *f) }
    for (f, t) in gaps { for b in f / 300_000..=t / 300_000 { if b >= b0 && b <= b1 { ok[(b - b0) as usize] = false } } }
    println!("봉 {n} · 유효 {} · 지갑 {} · 지갑-봉 {} · 0 해시 (지갑·방향·초) {}", ok.iter().filter(|x| **x).count(), wid.len(), wb.len(), tw.len());
    D::new(b0, c, ok, flow, wb.into_iter().map(|(b, w, x)| ((b - b0) as u32, w, x)).collect(), tw)
}

pub fn run(a: &[String]) {
    let mut d = load(&a[0]);
    let n = d.n();
    let mut o = String::new();
    // ── TWAP: x = 선 TWAP · xa = 0 해시 전체
    d.tw.sort_by_key(|r| (r.0, r.1, r.2));
    let lead = twap_lead(&d.tw);
    let (mut x, mut xa) = (vec![0.0; n], vec![0.0; n]);
    let (mut tot, mut tot_lead) = (0.0, 0.0);
    for (r, &ld) in d.tw.iter().zip(&lead) {
        let t = d.bar(r.2);
        if t >= n { continue; }
        xa[t] += r.1 as f64 * r.3; tot += r.3;
        if ld { x[t] += r.1 as f64 * r.3; tot_lead += r.3 }
    }
    let all_usd: f64 = d.wb.iter().map(|r| r.2.abs()).sum();
    // ── 지갑 코호트: z[0] = 상위 50 · z[1] = 하위 50 · z[2..] = 활동 맞춤 무작위
    let mut z = vec![vec![0.0; n]; 2 + NPL];
    let mut rg = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut prev_top, mut rep, mut rep_n, mut elig_n, mut days_n): (Vec<u32>, f64, f64, usize, usize) = (vec![], 0.0, 0.0, 0, 0);
    let mut day = P_EXP;
    while day < P_END {
        let ds = d.bar(day);
        day += 86400;
        if ds < 10 * DAY || ds >= n { continue; }
        let sc = d.scores(ds - 10 * DAY, ds);
        if sc.len() < TOP { continue; } // 사전등록 = «자격 지갑 중 상위 50» · 50개가 안 되는 날만 코호트 없음
        elig_n += sc.len(); days_n += 1;
        let mut mem: HashMap<u32, Vec<u16>> = HashMap::new();
        let top: Vec<u32> = sc[..TOP].iter().map(|r| r.0).collect();
        for &w in &top { mem.entry(w).or_default().push(0) }
        if sc.len() >= 2 * TOP { for r in &sc[sc.len() - TOP..] { mem.entry(r.0).or_default().push(1) } } // 하위 50(보조)은 상위와 안 겹칠 때만
        let mut by: Vec<usize> = (0..sc.len()).collect(); // Σ|n| 순 → 십분위
        by.sort_by(|&i, &j| sc[i].2.partial_cmp(&sc[j].2).unwrap().then(sc[i].0.cmp(&sc[j].0)));
        let mut dec = vec![0usize; sc.len()];
        for (k, &i) in by.iter().enumerate() { dec[i] = k * 10 / sc.len() }
        for i in 0..TOP {
            let (lo, hi) = ((dec[i] * sc.len()).div_ceil(10), ((dec[i] + 1) * sc.len()).div_ceil(10)); // 순위 k 의 십분위 = k·10/len
            for p in 0..NPL { let j = by[lo + rg.next(hi - lo)]; mem.entry(sc[j].0).or_default().push(2 + p as u16) }
        }
        for t in ds..(ds + DAY).min(n) { for &(_, w, v) in &d.wb[d.wo[t]..d.wo[t + 1]] { if let Some(cs) = mem.get(&w) { for &k in cs { z[k as usize][t] += v } } } }
        if !prev_top.is_empty() { rep += top.iter().filter(|w| prev_top.contains(w)).count() as f64; rep_n += TOP as f64 }
        prev_top = top;
    }
    let (ex, exa) = (events(&x), events(&xa));
    let ez: Vec<Vec<f64>> = z.iter().map(|v| events(v)).collect();
    let rows = |e: &[f64], f: &dyn Fn(usize) -> f64, p0: i64, p1: i64, h: usize, add: f64| -> Vec<(i64, f64, f64)> {
        (6..n).filter(|&t| e[t] != 0.0 && d.sec(t) >= p0 && d.sec(t) < p1 && f(t) != 0.0 && d.ret(t, h).is_finite()).map(|t| (d.sec(t).div_euclid(86400), f(t), d.ret(t, h) + add * f(t).signum())).collect()
    };
    let rate = |e: &dyn Fn(usize) -> f64, h: usize| -> f64 { // 시험 구간 적중률
        let (mut hh, mut m) = (0.0f64, 0.0f64);
        for t in d.bar(P_TEST)..d.bar(P_END).min(n) { let (s, r) = (e(t), d.ret(t, h)); if s != 0.0 && r.is_finite() && r != 0.0 { m += 1.0; if s * r > 0.0 { hh += 1.0 } } }
        hh / m
    };
    writeln!(o, "# 하이퍼리퀴드 공개 TWAP · 지갑 정보력 → ETH 다음 30분 — 결과\n\n사전등록 docs/prereg/hl_wallet_twap_signal_20261206.md · 5분봉 {n}(유효 {}) · {} ~ {} · 하한 = 달력일 블록 단측 90%", d.ok.iter().filter(|v| **v).count(), d.sec(0), d.sec(n - 1) + 300).unwrap();
    writeln!(o, "- 0 해시 명목 = 전체 테이커 명목의 {:.2}% · 그중 선 TWAP(10번째 조각부터) {:.1}%", 100.0 * tot / all_usd, 100.0 * tot_lead / tot).unwrap();
    writeln!(o, "- 지갑 자격 하루 평균 {:.0}개(코호트 있는 날 {}일) · 상위 50 의 다음 날 재등장 {:.1}%\n", elig_n as f64 / days_n as f64, days_n, 100.0 * rep / rep_n).unwrap();
    for (name, p0, p1) in [("탐색 10-01~10-31", P_EXP, P_TEST), ("시험 11-01~12-05", P_TEST, P_END), ("전체", P_EXP, P_END)] {
        writeln!(o, "## {name}\n").unwrap();
        for (tag, e) in [("H1 TWAP(선 TWAP)", &ex), ("H3 지갑 상위 50", &ez[0])] {
            let dir = |t: usize| e[t];
            writeln!(o, "**{tag} · 30분**: {}", hit(&rows(e, &dir, p0, p1, 6, 0.0))).unwrap();
            writeln!(o, "- 5분: {}", hit(&rows(e, &dir, p0, p1, 1, 0.0))).unwrap();
            writeln!(o, "- 1시간: {}", hit(&rows(e, &dir, p0, p1, 12, 0.0))).unwrap();
            writeln!(o, "- 양성 대조(+5bp 심기) 30분: {}", hit(&rows(e, &dir, p0, p1, 6, 5.0))).unwrap();
            writeln!(o, "- 같은 봉 늘 롱: {}", hit(&rows(e, &|_| 1.0, p0, p1, 6, 0.0))).unwrap();
            writeln!(o, "- 같은 봉 늘 숏: {}", hit(&rows(e, &|_| -1.0, p0, p1, 6, 0.0))).unwrap();
            writeln!(o, "- 같은 봉 직전 30분 따라가기: {}", hit(&rows(e, &|t| d.c[t] - d.c[t - 6], p0, p1, 6, 0.0))).unwrap();
            writeln!(o, "- 같은 봉 직전 30분 거스르기: {}", hit(&rows(e, &|t| d.c[t - 6] - d.c[t], p0, p1, 6, 0.0))).unwrap();
            writeln!(o, "- 같은 봉 전체 HL 테이커 흐름 따라가기: {}\n", hit(&rows(e, &|t| d.flow[t], p0, p1, 6, 0.0))).unwrap();
        }
        writeln!(o, "- 보조 0 해시 전체(10번째 전 포함) 30분: {}", hit(&rows(&exa, &|t| exa[t], p0, p1, 6, 0.0))).unwrap();
        writeln!(o, "- 보조 지갑 하위 50 30분: {}\n", hit(&rows(&ez[1], &|t| ez[1][t], p0, p1, 6, 0.0))).unwrap();
    }
    // ── 위약: H1 원형 이동 · H3 활동 맞춤 무작위 코호트(시험 구간 30분 적중률)
    let q = |mut v: Vec<f64>, real: f64| { v.retain(|x| x.is_finite()); v.sort_by(|a, b| a.partial_cmp(b).unwrap()); format!("실제 {:.2}% · 위약 중앙 {:.2}% · 95분위 {:.2}% · 실제 이상인 위약 {}/{}", real * 100.0, v[v.len() / 2] * 100.0, v[v.len() * 95 / 100] * 100.0, v.iter().filter(|&&p| p >= real).count(), v.len()) };
    let mut rg = Rng(0x2545_F491_4F6C_DD1D);
    let pl: Vec<f64> = (0..NPL).map(|_| { let k = DAY + rg.next(n - 2 * DAY); rate(&|t| ex[(t + k) % n], 6) }).collect();
    writeln!(o, "## 위약(시험 구간 · 30분 적중률)\n- H1 원형 이동 {NPL}번: {}", q(pl, rate(&|t| ex[t], 6))).unwrap();
    writeln!(o, "- H3 활동 맞춤 무작위 코호트 {NPL}개: {}\n", q(ez[2..].iter().map(|e| rate(&|t| e[t], 6)).collect(), rate(&|t| ez[0][t], 6))).unwrap();
    // ── H2 지갑 지속성: 이웃 10일 창 3쌍
    writeln!(o, "## H2 지갑 점수 지속성(이웃 10일 창 · 두 창 모두 자격인 지갑)\n").unwrap();
    let win: Vec<HashMap<u32, f64>> = (0..4).map(|k| { let a = d.bar(W2 + k * 10 * 86400); d.scores(a, (a + 10 * DAY).min(n)).into_iter().map(|r| (r.0, r.1)).collect() }).collect();
    let pairs: Vec<(Vec<f64>, Vec<f64>)> = (0..3).map(|k| { let mut ws: Vec<&u32> = win[k].keys().filter(|w| win[k + 1].contains_key(w)).collect(); ws.sort(); (ws.iter().map(|w| win[k][w]).collect(), ws.iter().map(|w| win[k + 1][w]).collect()) }).collect();
    let rs: Vec<f64> = pairs.iter().map(|(a, b)| spearman(a, b)).collect();
    let mut rg = Rng(0x9E37_79B9_7F4A_7C15);
    let mut bs: Vec<f64> = (0..2000).map(|_| pairs.iter().map(|(a, b)| { let i: Vec<usize> = (0..a.len()).map(|_| rg.next(a.len())).collect(); spearman(&i.iter().map(|&j| a[j]).collect::<Vec<_>>(), &i.iter().map(|&j| b[j]).collect::<Vec<_>>()) }).sum::<f64>() / 3.0).collect();
    bs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for (k, nm) in ["10-22~31 → 11-01~10", "11-01~10 → 11-11~20", "11-11~20 → 11-21~30"].iter().enumerate() { writeln!(o, "- {nm}: 순위 상관 {:+.3} (지갑 {}개)", rs[k], pairs[k].0.len()).unwrap(); }
    writeln!(o, "- 3쌍 평균 {:+.3} (하한 {:+.3})", rs.iter().sum::<f64>() / 3.0, bs[199]).unwrap();
    std::fs::write(format!("{OUT}/results.md"), &o).unwrap();
    print!("{o}");
}

pub fn selftest() {
    // TWAP: 30초 간격 12조각(330초 조각엔 5초 뒤 체결이 붙는다) → 10~12번째만 선 TWAP · 170초 뒤는 새 달리기 · 다른 방향은 따로 셈
    let mut rows: Vec<(u32, i8, i64, f64)> = (0..12).map(|k| (1, 1, k * 30, 1.0)).collect();
    rows.extend([(1, 1, 335, 1.0), (1, 1, 500, 1.0), (1, -1, 510, 1.0)]);
    rows.sort_by_key(|r| (r.0, r.1, r.2));
    let ld = twap_lead(&rows);
    let want: Vec<bool> = rows.iter().map(|r| r.1 == 1 && (270..=335).contains(&r.2)).collect();
    assert_eq!(ld, want);
    // 점수: 가격이 오르내림을 번갈아 · A = 오르기 직전 봉에 사고 내리기 직전에 팖(+) · B = 매 봉 삼(n − n̄ = 0 → 0) · C = A 의 반대(−) · 봉 250 은 공백
    let n = 600;
    let c: Vec<f64> = (0..n).map(|i| 100.0 + (i % 2) as f64).collect(); // 짝수 봉 100 → 홀수 봉 101
    let mut ok = vec![true; n]; ok[250] = false;
    let mut wb = vec![];
    for t in 0..n as u32 { let s = if t % 2 == 0 { 1.0 } else { -1.0 }; wb.extend([(t, 0, 1e5 * s), (t, 1, 1e5), (t, 2, -1e5 * s)]) }
    let d = D::new(0, c, ok, vec![0.0; n], wb, vec![]);
    let sc = d.scores(0, n);
    assert_eq!(sc.iter().map(|r| r.0).collect::<Vec<_>>(), vec![0, 1, 2]);
    assert!(sc[0].1 > 90.0 && sc[1].1.abs() < 1e-6 && (sc[0].1 + sc[2].1).abs() < 1e-6, "{sc:?}");
    assert!(d.ret(249, 1).is_nan() && d.ret(250, 1).is_nan() && d.ret(248, 1).is_finite() && d.ret(n - 1, 1).is_nan());
    assert!(d.scores(0, 90).is_empty() && d.scores(0, 150).len() == 3); // 활동 봉 < 100 이면 자격 없음
    // 사건: 0 아닌 값 50개 미만이면 없음 · 중앙값 이상만 · 부호 유지
    let mut v = vec![0.0; 100];
    for i in 0..60 { v[i] = if i % 2 == 0 { 1.0 } else { 3.0 } }
    v.extend([-3.0, 0.5, 0.0]);
    let e = events(&v);
    assert_eq!((e[40], e[100], e[101], e[102]), (0.0, -1.0, 0.0, 0.0));
    assert!((spearman(&[1.0, 2.0, 5.0, 9.0], &[0.1, 0.2, 0.3, 0.4]) - 1.0).abs() < 1e-12 && (spearman(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]) + 1.0).abs() < 1e-12);
    println!("hlw selftest ok");
}
