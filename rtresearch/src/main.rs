//! ETHUSDT 오더플로우 레포트 «들어맞는가» 검증(2026-11-29) — 사전등록 docs/prereg/eth_orderflow_report_verify_20261129.md
//!   panel <YYYY-MM-DD> <YYYY-MM-DD> : 호가 시각 파일 재생 + lake 체결 → tmp/ofv/panel_<날>.bin(1초 행 f64×NC) · events_<날>.csv(호가벽 사건)
//!   ana                             : tmp/ofv 를 읽어 H1~H6 → tmp/ofv/results.md
//!   cap <초>                        : RPI 확인 — /market aggTrade(q·nq) 와 /ws @trade(X) 를 같은 시간 받아 총량 대조
//!   selftest                        : 취소/보충 분해 · 북 동기화 · OLS 자체점검
mod avgdown;
mod ind;
mod trendvol;
mod bounce;
mod ledger;
mod judge;
mod hlw;
mod walls;
mod xbook;
mod optfree;
mod fpx;
mod chartind;
mod chartune;
mod zzentry;
mod mfeold;
mod mfex;
mod fwd6;
mod baserate;
mod fundset;
mod ongap;
mod pairrev;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};

const N: usize = 600_000; // 가격×100 색인(ETH < $6000)
const NC: usize = 20; // t valid bb ba bq aq mid micro obi5 obi10 obi25 raw10 buy$ sell$ e_ask c_ask a_ask e_bid c_bid a_bid
const DD: &str = "data/live/orderflow/depthdiff/ETHUSDT";
const LAKE: &str = "data/lake/binance/tape/coin=ETH";
const OUT: &str = "tmp/ofv";
const SPLIT: i64 = 1_794_700_800; // 2026-11-15 00:00 UTC — 앞 반 / 뒤 반(판정)
const HS: [i64; 8] = [1, 5, 15, 60, 300, 900, 1800, 3600];
const BAND: f64 = 10.0; // 취소/체결·벽 범위 ±bp

/// 체결 lake 칸 = 수집기와 같은 식(price / 0.1 짝수 반올림, rtcollect/src/tape.rs:134). i/100 은 문자열 가격을 읽은 f64 와 같은 값.
fn bin_of(i: usize) -> i64 {
    (i as f64 / 100.0 / 0.1).round_ties_even() as i64
}

/// (취소, 보충). ΔQ + E < 0 이면 그만큼 취소, 아니면 보충 — 레포트 C = max(Qprev − Qnow − E, 0).
fn split_ca(q0: f64, q1: f64, e: f64) -> (f64, f64) {
    let a = q1 - q0 + e;
    if a < 0.0 { (-a, 0.0) } else { (0.0, a) }
}

fn pf(v: &Value) -> f64 {
    v.as_str().and_then(|s| s.parse().ok()).unwrap_or(f64::NAN)
}
fn idx(p: f64) -> Option<usize> {
    let i = (p * 100.0).round();
    (i >= 0.0 && (i as usize) < N).then_some(i as usize)
}

struct Book { bid: Vec<f64>, ask: Vec<f64>, bb: usize, ba: usize, last_u: i64, synced: bool, ok: bool }

impl Book {
    fn new() -> Self {
        Book { bid: vec![0.0; N], ask: vec![0.0; N], bb: 0, ba: 0, last_u: -1, synced: false, ok: false }
    }
    fn levels(&mut self, m: &Value, kb: &str, ka: &str) {
        for (k, bid) in [(kb, true), (ka, false)] {
            for pq in m[k].as_array().into_iter().flatten() {
                if let Some(i) = idx(pf(&pq[0])) {
                    let q = pf(&pq[1]);
                    if bid { self.bid[i] = q } else { self.ask[i] = q }
                }
            }
        }
    }
    /// 시각 파일 첫 줄. null 스냅숏 = 그 시 전부 무효.
    fn reset(&mut self, snap: &Value) {
        self.bid.fill(0.0);
        self.ask.fill(0.0);
        self.synced = false;
        self.ok = snap.is_object();
        if self.ok {
            self.levels(snap, "bids", "asks");
            self.last_u = snap["lastUpdateId"].as_i64().unwrap_or(-1);
            self.full_best();
        }
    }
    fn full_best(&mut self) {
        match (self.bid.iter().rposition(|x| *x > 0.0), self.ask.iter().position(|x| *x > 0.0)) {
            (Some(b), Some(a)) => (self.bb, self.ba) = (b, a),
            _ => self.ok = false,
        }
    }
    /// 바이낸스 선물 규칙: u < lastUpdateId 버림 · 첫 프레임 U ≤ L ≤ u · 이후 pu == 직전 u. 어긋나면 그 시 나머지 무효.
    fn apply(&mut self, m: &Value) {
        if !self.ok {
            return;
        }
        let g = |k: &str| m[k].as_i64().unwrap_or(-1);
        let (uu, u, pu) = (g("U"), g("u"), g("pu"));
        if !self.synced {
            if u < self.last_u {
                return;
            }
            if !(uu <= self.last_u && self.last_u <= u) {
                self.ok = false;
                return;
            }
            self.synced = true;
        } else if pu != self.last_u {
            self.ok = false;
            return;
        }
        self.last_u = u;
        self.levels(m, "b", "a");
        const W: usize = 2000;
        let (lo, hi) = (self.bb.saturating_sub(W), (self.bb + W).min(N - 1));
        match self.bid[lo..=hi].iter().rposition(|x| *x > 0.0) {
            Some(j) => self.bb = lo + j,
            None => return self.full_best(),
        }
        let (lo, hi) = (self.ba.saturating_sub(W), (self.ba + W).min(N - 1));
        match self.ask[lo..=hi].iter().position(|x| *x > 0.0) {
            Some(j) => self.ba = lo + j,
            None => self.full_best(),
        }
    }
}

type Tape = HashMap<i64, Vec<(i64, f64, f64)>>; // 초 → (칸, 테이커 매수 수량, 테이커 매도 수량)

fn load_tape(day: &str) -> Tape {
    let c = duckdb::Connection::open_in_memory().unwrap();
    let mut st = c.prepare(&format!("select ts_sec, price_bin, buy_qty, sell_qty from read_parquet('{LAKE}/date={day}/*.parquet')")).unwrap();
    let mut rows = st.query([]).unwrap();
    let mut t = Tape::new();
    while let Some(r) = rows.next().unwrap() {
        let (s, b): (i64, i64) = (r.get(0).unwrap(), r.get(1).unwrap());
        let (q1, q2): (Option<f64>, Option<f64>) = (r.get(2).unwrap(), r.get(3).unwrap());
        t.entry(s).or_default().push((b, q1.unwrap_or(0.0), q2.unwrap_or(0.0)));
    }
    t
}

/// 초 끝 칸 지도: (초, mid, 안쪽 칸 범위, 칸 → (매도 잔량, 매수 잔량))
type BinMap = (i64, f64, (i64, i64), HashMap<i64, (f64, f64)>);

fn look(m: &BinMap, b: i64) -> Option<(f64, f64)> {
    (m.2 .0..=m.2 .1).contains(&b).then(|| m.3.get(&b).copied().unwrap_or((0.0, 0.0)))
}

fn q95(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * 0.95) as usize]
}

struct State {
    book: Book,
    cur: Option<i64>,
    maps: VecDeque<BinMap>,
    samp: [Vec<f64>; 2],
    thr: [f64; 2],
    hour_key: i64,
    sup: HashMap<(i8, i64), i64>,
    rows: Vec<[f64; NC]>,
    ev: Vec<String>,
    out: bool,
}

impl State {
    fn new() -> Self {
        State { book: Book::new(), cur: None, maps: VecDeque::new(), samp: [vec![], vec![]], thr: [f64::INFINITY; 2], hour_key: i64::MIN,
                sup: HashMap::new(), rows: vec![], ev: vec![], out: true }
    }

    fn get(&self, t: i64) -> Option<&BinMap> {
        self.maps.iter().find(|m| m.0 == t)
    }

    fn hour(&mut self, path: &str, tape: &Tape) {
        let Ok(f) = std::fs::File::open(path) else { return eprintln!("없음 {path}") };
        for line in BufReader::new(flate2::read::MultiGzDecoder::new(f)).split(b'\n') {
            let Ok(line) = line else { self.book.ok = false; break };
            if line.starts_with(b"{\"_gap\"") {
                self.book.ok = false;
                continue;
            }
            let Ok(v) = serde_json::from_slice::<Value>(&line) else { self.book.ok = false; continue };
            if line.starts_with(b"{\"_snapshot\"") {
                self.book.reset(&v["_snapshot"]);
                continue;
            }
            if v["e"].as_str() != Some("depthUpdate") {
                continue;
            }
            let sec = v["T"].as_i64().or(v["E"].as_i64()).unwrap_or(0).div_euclid(1000);
            match self.cur {
                Some(c) if sec - c > 5 => self.cur = Some(sec), // 파일이 빠졌다 — 빈 초를 낡은 북으로 채우지 않는다
                None => self.cur = Some(sec),
                _ => {}
            }
            while self.cur.unwrap() < sec {
                let c = self.cur.unwrap();
                self.emit(c, tape);
                self.cur = Some(c + 1);
            }
            self.book.apply(&v);
        }
        if let Some(c) = self.cur {
            self.emit(c, tape);
            self.cur = Some(c + 1);
        }
        if !(self.book.ok && self.book.synced) && self.out {
            eprintln!("무효로 끝남 {path} (ok {} synced {})", self.book.ok, self.book.synced);
        }
    }

    fn emit(&mut self, s: i64, tape: &Tape) {
        let hk = s.div_euclid(3600);
        if hk != self.hour_key {
            for k in 0..2 {
                self.thr[k] = if self.samp[k].len() > 1000 { q95(&mut self.samp[k]) } else { f64::INFINITY };
                self.samp[k].clear();
            }
            self.hour_key = hk;
        }
        let mut row = [f64::NAN; NC];
        row[0] = s as f64;
        let (mut bu, mut se) = (0.0, 0.0);
        for &(bin, qb, qs) in tape.get(&s).into_iter().flatten() {
            let p = bin as f64 * 0.1;
            bu += qb * p;
            se += qs * p;
        }
        (row[12], row[13]) = (bu, se);
        let b = &self.book;
        let valid = b.ok && b.synced && b.bb < b.ba;
        row[1] = valid as i32 as f64;
        if !valid {
            if self.out {
                self.rows.push(row);
            }
            return;
        }
        let (pb, pa, qb, qa) = (b.bb as f64 / 100.0, b.ba as f64 / 100.0, b.bid[b.bb], b.ask[b.ba]);
        let mid = (pb + pa) / 2.0;
        row[2..8].copy_from_slice(&[pb, pa, qb, qa, mid, (pa * qb + pb * qa) / (qb + qa)]);
        // OBI: ±5/10/25bp 가중 exp(−d/5) · ±10bp 무가중
        let mut acc = [[0.0f64; 2]; 4];
        for (side, arr, start) in [(0usize, &b.bid, b.bb), (1, &b.ask, b.ba)] {
            let mut i = start;
            loop {
                let p = i as f64 / 100.0;
                let d = (p - mid).abs() / mid * 1e4;
                if d > 25.0 {
                    break;
                }
                let q = arr[i];
                if q > 0.0 {
                    let (v, w) = (p * q, (-d / 5.0).exp());
                    if d <= 5.0 { acc[0][side] += v * w }
                    if d <= 10.0 { acc[1][side] += v * w; acc[3][side] += v }
                    acc[2][side] += v * w;
                }
                if side == 0 { if i == 0 { break } i -= 1 } else { i += 1; if i >= N { break } }
            }
        }
        for k in 0..4 {
            let (x, y) = (acc[k][0], acc[k][1]);
            row[8 + k] = if x + y > 0.0 { (x - y) / (x + y) } else { 0.0 };
        }
        // 칸 지도(±30bp, 가장자리 칸 제외)
        let (lo, hi) = (((mid * (1.0 - 30e-4)) * 100.0) as usize, (((mid * (1.0 + 30e-4)) * 100.0) as usize).min(N - 1));
        let mut map: HashMap<i64, (f64, f64)> = HashMap::new();
        for i in lo..=hi {
            if b.ask[i] > 0.0 || b.bid[i] > 0.0 {
                let e = map.entry(bin_of(i)).or_default();
                e.0 += b.ask[i];
                e.1 += b.bid[i];
            }
        }
        let cur: BinMap = (s, mid, (bin_of(lo) + 1, bin_of(hi) - 1), map);
        for (bin, &(a, bq)) in &cur.3 {
            if (*bin as f64 * 0.1 - mid).abs() / mid * 1e4 <= BAND {
                if a > 0.0 { self.samp[0].push(a) }
                if bq > 0.0 { self.samp[1].push(bq) }
            }
        }
        // 2초 창 취소/체결(s−2 끝 → s 끝, 체결 = s−1·s)
        if let Some(m0) = self.get(s - 2) {
            let mut ex: HashMap<i64, (f64, f64)> = HashMap::new();
            for t in [s - 1, s] {
                for &(bin, qb, qs) in tape.get(&t).into_iter().flatten() {
                    let e = ex.entry(bin).or_default();
                    e.0 += qb;
                    e.1 += qs;
                }
            }
            let m3 = self.get(s - 3);
            let mut acc = [0.0f64; 6];
            let mut best: [Option<(f64, i64, f64, f64)>; 2] = [None, None]; // (q0, 칸, 체결, 감소)
            for bin in m0.2 .0..=m0.2 .1 {
                if (bin as f64 * 0.1 - m0.1).abs() / m0.1 * 1e4 > BAND {
                    continue;
                }
                let (Some((a0, b0)), Some((a2, b2))) = (look(m0, bin), look(&cur, bin)) else { continue };
                let (eb, es) = ex.get(&bin).copied().unwrap_or((0.0, 0.0));
                let (c, a) = split_ca(a0, a2, eb);
                (acc[0], acc[1], acc[2]) = (acc[0] + eb, acc[1] + c, acc[2] + a);
                let (c, a) = split_ca(b0, b2, es);
                (acc[3], acc[4], acc[5]) = (acc[3] + es, acc[4] + c, acc[5] + a);
                let Some((a3, b3)) = m3.and_then(|m| look(m, bin)) else { continue };
                for (k, q0, q3, q2, e) in [(0usize, a0, a3, a2, eb), (1, b0, b3, b2, es)] {
                    if q0 >= self.thr[k] && q3 >= self.thr[k] && q2 <= 0.5 * q0 && best[k].is_none_or(|x| q0 > x.0) {
                        best[k] = Some((q0, bin, e, q0 - q2));
                    }
                }
            }
            row[14..20].copy_from_slice(&acc);
            let m0mid = m0.1;
            for (k, w) in best.iter().enumerate() {
                let Some((q0, bin, e, dep)) = *w else { continue };
                let side: i8 = if k == 0 { 1 } else { -1 };
                if self.sup.get(&(side, bin)).is_some_and(|t| s - t < 10) {
                    continue;
                }
                self.sup.insert((side, bin), s);
                let c = (dep - e).max(0.0);
                let es = if c + e > 0.0 { e / (c + e) } else { f64::NAN };
                if self.out {
                    let dist = (bin as f64 * 0.1 - m0mid) / m0mid * 1e4;
                    self.ev.push(format!("{s},{side},{dist:.3},{q0:.4},{:.1},{e:.4},{c:.4},{es:.4}", q0 * bin as f64 * 0.1));
                }
            }
            if self.sup.len() > 5000 {
                self.sup.retain(|_, t| s - *t < 10);
            }
        }
        self.maps.push_back(cur);
        while self.maps.len() > 4 {
            self.maps.pop_front();
        }
        if self.out {
            self.rows.push(row);
        }
    }
}

fn day_add(day: &str, k: i64) -> String {
    // 날짜 문자열 ± k일 (UTC, 2026 안에서만 쓴다)
    let (y, m, d): (i64, i64, i64) = (day[0..4].parse().unwrap(), day[5..7].parse().unwrap(), day[8..10].parse().unwrap());
    let dm = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let mut doy = dm[..(m - 1) as usize].iter().sum::<i64>() + d - 1 + k;
    let mut mm = 0;
    while doy >= dm[mm] {
        doy -= dm[mm];
        mm += 1;
    }
    while doy < 0 {
        mm -= 1;
        doy += dm[mm];
    }
    format!("{y}-{:02}-{:02}", mm + 1, doy + 1)
}

fn run_day(day: &str) {
    let tape = load_tape(day);
    let mut st = State::new();
    st.out = false; // 워밍업: 벽 문턱(직전 1시간 95분위)용 전날 23시
    st.hour(&format!("{DD}/{}T23.jsonl.gz", day_add(day, -1)), &Tape::new());
    st.out = true;
    st.cur = None;
    for h in 0..24 {
        st.hour(&format!("{DD}/{day}T{h:02}.jsonl.gz"), &tape);
    }
    let mut w = BufWriter::new(std::fs::File::create(format!("{OUT}/panel_{day}.bin")).unwrap());
    for r in &st.rows {
        for v in r {
            w.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    std::fs::write(format!("{OUT}/events_{day}.csv"), st.ev.join("\n")).unwrap();
    let ok = st.rows.iter().filter(|r| r[1] == 1.0).count();
    println!("{day}: 초 {} · 유효 {ok} · 벽 사건 {} · 체결 초 {}", st.rows.len(), st.ev.len(), tape.len());
}

// ───────────────────────────── 분석 ─────────────────────────────

/// OLS (정규방정식 · 가우스 소거). x[0]=1 이 상수항.
#[derive(Clone)]
struct Ols { xtx: [[f64; 6]; 6], xty: [f64; 6], b: [f64; 6] }
impl Ols {
    fn new() -> Self { Ols { xtx: [[0.0; 6]; 6], xty: [0.0; 6], b: [0.0; 6] } }
    fn add(&mut self, x: &[f64; 6], y: f64) {
        for i in 0..6 {
            self.xty[i] += x[i] * y;
            for j in 0..6 { self.xtx[i][j] += x[i] * x[j] }
        }
    }
    fn solve(&mut self) {
        let mut a = self.xtx;
        let mut y = self.xty;
        for c in 0..6 {
            let p = (c..6).max_by(|&i, &j| a[i][c].abs().partial_cmp(&a[j][c].abs()).unwrap()).unwrap();
            a.swap(c, p);
            y.swap(c, p);
            for r in 0..6 {
                if r != c && a[c][c] != 0.0 {
                    let f = a[r][c] / a[c][c];
                    for k in 0..6 { a[r][k] -= f * a[c][k] }
                    y[r] -= f * y[c];
                }
            }
        }
        for i in 0..6 { self.b[i] = if a[i][i] != 0.0 { y[i] / a[i][i] } else { 0.0 } }
    }
    fn pred(&self, x: &[f64; 6]) -> f64 { (0..6).map(|i| self.b[i] * x[i]).sum() }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// 날짜 블록 붓스트랩. agg[날] = [합1, 수1, 합2, 수2]; 통계 = 합1/수1 − (수2>0 이면 합2/수2). 반환 (점추정, 단측 90% 하한, 95% 구간).
fn boot(agg: &[[f64; 4]]) -> (f64, f64, f64, f64) {
    let stat = |v: &[[f64; 4]], pick: &mut dyn FnMut() -> usize| {
        let mut s = [0.0; 4];
        for _ in 0..v.len() {
            let d = v[pick()];
            for k in 0..4 { s[k] += d[k] }
        }
        s[0] / s[1] - if s[3] > 0.0 { s[2] / s[3] } else { 0.0 }
    };
    let mut i = 0;
    let est = stat(agg, &mut || { i += 1; i - 1 });
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut bs: Vec<f64> = (0..2000).map(|_| stat(agg, &mut || rng.next(agg.len()))).filter(|x| x.is_finite()).collect();
    bs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| bs[((bs.len() - 1) as f64 * p) as usize];
    (est, q(0.10), q(0.025), q(0.975))
}

struct Data { t0: i64, c: Vec<Vec<f64>>, cb: Vec<f64>, cs: Vec<f64> }

impl Data {
    fn load() -> Self {
        let mut files: Vec<_> = std::fs::read_dir(OUT).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
            .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("panel_")).collect();
        files.sort();
        let mut rows: Vec<[f64; NC]> = vec![];
        for f in files {
            let mut buf = vec![];
            std::fs::File::open(f).unwrap().read_to_end(&mut buf).unwrap();
            for ch in buf.chunks_exact(8 * NC) {
                let mut r = [0.0; NC];
                for k in 0..NC { r[k] = f64::from_le_bytes(ch[k * 8..k * 8 + 8].try_into().unwrap()) }
                rows.push(r);
            }
        }
        let t0 = rows[0][0] as i64;
        let t1 = rows.last().unwrap()[0] as i64;
        let n = (t1 - t0 + 1) as usize;
        let mut c = vec![vec![f64::NAN; n]; NC];
        for r in &rows {
            let i = (r[0] as i64 - t0) as usize;
            for k in 0..NC { c[k][i] = r[k] }
            if r[1] != 1.0 { c[6][i] = f64::NAN }
        }
        let (mut cb, mut cs) = (vec![0.0; n + 1], vec![0.0; n + 1]); // cb[i+1] = Σ_{≤i}
        for i in 0..n {
            cb[i + 1] = cb[i] + if c[12][i].is_finite() { c[12][i] } else { 0.0 };
            cs[i + 1] = cs[i] + if c[13][i].is_finite() { c[13][i] } else { 0.0 };
        }
        Data { t0, c, cb, cs }
    }
    fn n(&self) -> usize { self.c[0].len() }
    fn v(&self, k: usize, i: i64) -> f64 {
        if i < 0 || i as usize >= self.n() { f64::NAN } else { self.c[k][i as usize] }
    }
    fn mid(&self, i: i64) -> f64 { self.v(6, i) }
    fn ret(&self, i: i64, j: i64) -> f64 { (self.mid(j) / self.mid(i) - 1.0) * 1e4 } // bp
    fn ti(&self, i: i64, k: i64) -> f64 {
        if i - k < -1 || i as usize >= self.n() { return f64::NAN }
        let (a, b) = ((i + 1) as usize, (i + 1 - k) as usize);
        let (bu, se) = (self.cb[a] - self.cb[b], self.cs[a] - self.cs[b]);
        if bu + se > 0.0 { (bu - se) / (bu + se) } else { f64::NAN }
    }
    fn vol(&self, i: i64, k: i64) -> f64 {
        let (a, b) = ((i + 1) as usize, (i + 1 - k).max(0) as usize);
        self.cb[a] - self.cb[b] + self.cs[a] - self.cs[b]
    }
    fn past(&self, i: i64) -> [f64; 6] {
        [1.0, self.ret(i - 1, i), self.ret(i - 5, i), self.ret(i - 15, i), self.ret(i - 60, i), self.ret(i - 300, i)]
    }
    fn t(&self, i: i64) -> i64 { self.t0 + i }
    fn day(&self, i: i64) -> usize { ((self.t(i) - self.t0.div_euclid(86400) * 86400) / 86400) as usize }
    fn test(&self, i: i64) -> bool { self.t(i) >= SPLIT }
}

fn fin(x: &[f64]) -> bool { x.iter().all(|v| v.is_finite()) }

fn corr(v: &[(f64, f64)]) -> f64 {
    let n = v.len() as f64;
    let (mx, my) = (v.iter().map(|p| p.0).sum::<f64>() / n, v.iter().map(|p| p.1).sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (x, y) in v {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx).powi(2);
        syy += (y - my).powi(2);
    }
    sxy / (sxx * syy).sqrt()
}

fn qt(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p) as usize]
}

/// 사건 묶음 하나의 표 줄: 지평마다 «건수 · 적중% · 원 평균 bp · 가격통제 잔차 bp [단측90 하한]» (dir = 기대 방향 ±1)
fn ev_line(d: &Data, ctl: &[Ols], evs: &[(i64, f64)], half_test: bool) -> String {
    let mut s = String::new();
    for (hi, &h) in HS.iter().enumerate() {
        let nd = 40;
        let (mut agg_r, mut agg_e) = (vec![[0.0; 4]; nd], vec![[0.0; 4]; nd]);
        let (mut n, mut hit, mut nz) = (0, 0, 0);
        for &(i, dir) in evs {
            if d.test(i) != half_test { continue }
            let x = d.past(i);
            let f = d.ret(i, i + h);
            if !fin(&x) || !f.is_finite() { continue }
            let (raw, res) = (dir * f, dir * (f - ctl[hi].pred(&x)));
            let k = d.day(i);
            agg_r[k][0] += raw; agg_r[k][1] += 1.0;
            agg_e[k][0] += res; agg_e[k][1] += 1.0;
            n += 1;
            if raw != 0.0 { nz += 1; if raw > 0.0 { hit += 1 } }
        }
        let keep = |a: Vec<[f64; 4]>| a.into_iter().filter(|x| x[1] > 0.0).collect::<Vec<_>>();
        let (ar, ae) = (keep(agg_r), keep(agg_e));
        if ae.len() < 3 { s += " | –"; continue }
        let (raw, ..) = boot(&ar);
        let (res, lo, ..) = boot(&ae);
        s += &format!(" | {n} · {:.1}% · {raw:+.2} · **{res:+.2}** [{lo:+.2}]", 100.0 * hit as f64 / nz.max(1) as f64);
    }
    s
}

/// 가격만 대조(지평마다, 앞 반 적합): 직전 1·5·15·60·300초 수익 → 앞 수익
fn fit_ctl(d: &Data) -> Vec<Ols> {
    let n = d.n() as i64;
    let mut ctl = vec![Ols::new(); HS.len()];
    for i in (300..n).step_by(3) {
        if d.test(i) { break }
        let x = d.past(i);
        if !fin(&x) { continue }
        for (k, &h) in HS.iter().enumerate() {
            let f = d.ret(i, i + h);
            if f.is_finite() { ctl[k].add(&x, f) }
        }
    }
    ctl.iter_mut().for_each(|o| o.solve());
    ctl
}

fn ana() {
    let d = Data::load();
    let n = d.n() as i64;
    let mut out = String::new();
    let valid = (0..n).filter(|&i| d.mid(i).is_finite()).count();
    out += &format!("# ETHUSDT 오더플로우 레포트 검증 결과 (rtresearch ana)\n\n격자 {n}초 · 유효(북 동기화) {valid}초 ({:.2}%) · 판정 = 뒤 반(11-15~28) · 앞 반(11-01~14) 은 재현 확인\n\n", 100.0 * valid as f64 / n as f64);

    let ctl = fit_ctl(&d);
    let base_up = |test: bool, h: i64| {
        let (mut up, mut nz) = (0, 0);
        for i in (0..n).step_by(7) {
            if d.test(i) != test { continue }
            let f = d.ret(i, i + h);
            if f.is_finite() && f != 0.0 { nz += 1; if f > 0.0 { up += 1 } }
        }
        100.0 * up as f64 / nz as f64
    };
    out += "## 기준: 무조건 상승 비율(0 제외, %)\n\n| 반 |";
    for h in HS { out += &format!(" {h}s |") }
    out += "\n|---|"; out += &"---|".repeat(HS.len()); out += "\n";
    for (nm, t) in [("앞", false), ("뒤", true)] {
        out += &format!("| {nm} |");
        for h in HS { out += &format!(" {:.1} |", base_up(t, h)) }
        out += "\n";
    }

    // H2a 같은 창: 공격 체결이 가격을 움직였나
    out += "\n## H2a 같은 창 — TI-k 와 같은 k초 가격 변화(겹치지 않는 창)\n\n| k | 반 | 상관 | |TI|≥0.3 일 때 부호 일치 % | 건수 |\n|---|---|---|---|---|\n";
    for k in [1i64, 5, 15, 60] {
        for (nm, t) in [("앞", false), ("뒤", true)] {
            let (mut v, mut agree, mut m) = (vec![], 0, 0);
            for i in (k..n).step_by(k as usize) {
                if d.test(i) != t { continue }
                let (x, r) = (d.ti(i, k), d.ret(i - k, i));
                if !x.is_finite() || !r.is_finite() { continue }
                v.push((x, r));
                if x.abs() >= 0.3 && r != 0.0 { m += 1; if (x > 0.0) == (r > 0.0) { agree += 1 } }
            }
            out += &format!("| {k}s | {nm} | {:+.3} | {:.1} | {m} |\n", corr(&v), 100.0 * agree as f64 / m as f64);
        }
    }

    // H1·H2b 연속 지표 → 앞 수익
    let feats: Vec<(&str, Box<dyn Fn(i64) -> f64 + '_>)> = vec![
        ("OBI-5", Box::new(|i| d.v(8, i))),
        ("OBI-10", Box::new(|i| d.v(9, i))),
        ("OBI-25", Box::new(|i| d.v(10, i))),
        ("OBI-10 무가중", Box::new(|i| d.v(11, i))),
        ("micro−mid bp", Box::new(|i| (d.v(7, i) / d.mid(i) - 1.0) * 1e4)),
        ("TI-1s", Box::new(|i| d.ti(i, 1))),
        ("TI-5s", Box::new(|i| d.ti(i, 5))),
        ("TI-15s", Box::new(|i| d.ti(i, 15))),
        ("TI-60s", Box::new(|i| d.ti(i, 60))),
        ("취소 불균형(매도취소−매수취소)", Box::new(|i| { let (a, b) = (d.v(15, i), d.v(18, i)); if a + b > 0.0 { (a - b) / (a + b) } else { f64::NAN } })),
    ];
    out += "\n## H1·H2b 지표 → 앞 수익: 가격 통제 편상관(뒤 반) · 날짜 양수/14 · 앞 반 편상관\n\n| 지표 |";
    for h in HS { out += &format!(" {h}s |") }
    out += "\n|---|"; out += &"---|".repeat(HS.len()); out += "\n";
    let mut hit_tab = String::from("\n## 상·하위 10% 적중률(뒤 반, 문턱 = 앞 반) — 상위 10% 뒤 상승 % / 하위 10% 뒤 하락 %\n\n| 지표 |");
    for h in HS { hit_tab += &format!(" {h}s |") }
    hit_tab += "\n|---|"; hit_tab += &"---|".repeat(HS.len()); hit_tab += "\n";
    let mut raw_tab = String::from("\n## 참고: 통제 없는 원 상관(뒤 반)\n\n| 지표 |");
    for h in HS { raw_tab += &format!(" {h}s |") }
    raw_tab += "\n|---|"; raw_tab += &"---|".repeat(HS.len()); raw_tab += "\n";
    for (name, f) in &feats {
        // 지표를 가격 과거로 회귀(앞 반) → 잔차
        let mut fx = Ols::new();
        let mut dev_x = vec![];
        for i in (300..n).step_by(3) {
            if d.test(i) { break }
            let (x, p) = (f(i), d.past(i));
            if x.is_finite() && fin(&p) { fx.add(&p, x); dev_x.push(x) }
        }
        fx.solve();
        let (q10, q90) = (qt(&mut dev_x.clone(), 0.1), qt(&mut dev_x, 0.9));
        out += &format!("| {name} |");
        hit_tab += &format!("| {name} |");
        raw_tab += &format!("| {name} |");
        for (hk, &h) in HS.iter().enumerate() {
            let step = (h as usize).clamp(1, 5) as usize;
            let mut by_half = [vec![], vec![]];
            let mut raw = vec![];
            let mut daily: HashMap<usize, Vec<(f64, f64)>> = HashMap::new();
            let (mut up, mut un, mut dn, mut dnn) = (0, 0, 0, 0);
            for i in (300..n - h).step_by(step) {
                let (x, p, fw) = (f(i), d.past(i), d.ret(i, i + h));
                if !x.is_finite() || !fin(&p) || !fw.is_finite() { continue }
                let pair = (x - fx.pred(&p), fw - ctl[hk].pred(&p));
                let t = d.test(i);
                by_half[t as usize].push(pair);
                if t {
                    raw.push((x, fw));
                    daily.entry(d.day(i)).or_default().push(pair);
                    if fw != 0.0 {
                        if x >= q90 { un += 1; if fw > 0.0 { up += 1 } }
                        if x <= q10 { dnn += 1; if fw < 0.0 { dn += 1 } }
                    }
                }
            }
            let pos = daily.values().filter(|v| v.len() > 50 && corr(v) > 0.0).count();
            let nd = daily.values().filter(|v| v.len() > 50).count();
            out += &format!(" **{:+.3}** {pos}/{nd} ({:+.3}) |", corr(&by_half[1]), corr(&by_half[0]));
            hit_tab += &format!(" {:.1} / {:.1} |", 100.0 * up as f64 / un.max(1) as f64, 100.0 * dn as f64 / dnn.max(1) as f64);
            raw_tab += &format!(" {:+.3} |", corr(&raw));
        }
        out += "\n"; hit_tab += "\n"; raw_tab += "\n";
    }
    out += &hit_tab;
    out += &raw_tab;

    // 호가벽 사건
    let mut evs: Vec<(i64, i8, f64, f64, f64)> = vec![]; // (i, side, es, dist, usd)
    let mut files: Vec<_> = std::fs::read_dir(OUT).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("events_")).collect();
    files.sort();
    for f in files {
        for l in std::fs::read_to_string(f).unwrap().lines().filter(|l| !l.is_empty()) {
            let v: Vec<f64> = l.split(',').map(|x| x.parse().unwrap_or(f64::NAN)).collect();
            evs.push((v[0] as i64 - d.t0, v[1] as i8, v[7], v[2], v[4]));
        }
    }
    let days = 28.0;
    let cls = |es: f64| if es >= 0.7 { 0 } else if es <= 0.3 { 1 } else { 2 };
    out += &format!("\n## 호가벽 사건 개요\n\n전체 {} 건 (하루 {:.0}) · ", evs.len(), evs.len() as f64 / days);
    for (side, nm) in [(1i8, "매도벽"), (-1, "매수벽")] {
        let s: Vec<_> = evs.iter().filter(|e| e.1 == side).collect();
        let c = |k| s.iter().filter(|e| cls(e.2) == k).count();
        let mut usd: Vec<f64> = s.iter().map(|e| e.4).collect();
        out += &format!("{nm} {} 건: 소진(체결≥70%) {} · 취소(취소≥70%) {} · 섞임 {} · 벽 명목 중앙 ${:.0}k · ", s.len(), c(0), c(1), c(2), qt(&mut usd, 0.5) / 1e3);
    }
    out += "\n\n표 칸 = 건수 · 기대 방향 적중% · 원 평균 bp · **가격 통제 잔차 bp** [단측 90% 하한]. 기대 방향: 매도벽 사건 = 상승, 매수벽 = 하락.\n";
    let mut tab = |title: &str, rows: Vec<(String, Vec<(i64, f64)>)>| {
        out += &format!("\n### {title}\n\n| 묶음 | 반 |");
        for h in HS { out += &format!(" {h}s |") }
        out += "\n|---|---|"; out += &"---|".repeat(HS.len()); out += "\n";
        for (nm, e) in rows {
            for (hn, t) in [("뒤", true), ("앞", false)] {
                out += &format!("| {nm} | {hn}{} |\n", ev_line(&d, &ctl, &e, t));
            }
        }
    };
    let pick = |side: i8, k: usize| evs.iter().filter(|e| e.1 == side && cls(e.2) == k).map(|e| (e.0, side as f64)).collect::<Vec<_>>();
    tab("H3 벽 소진·취소 뒤 방향", vec![
        ("매도벽 소진 → 상승".into(), pick(1, 0)), ("매도벽 취소 → 상승".into(), pick(1, 1)),
        ("매수벽 소진 → 하락".into(), pick(-1, 0)), ("매수벽 취소 → 하락".into(), pick(-1, 1)),
    ]);
    // H6 레포트 조합
    let combo = |side: i8| evs.iter().filter(|e| e.1 == side && cls(e.2) < 2).filter(|e| {
        let (i, s) = (e.0, side as f64);
        s * d.ti(i, 5) > 0.0 && s * (d.v(8, i) - d.v(8, i - 5)) > 0.0 && s * (d.v(7, i) - d.mid(i)) > 0.0 && s * d.ret(i - 5, i) > 0.0
    }).map(|e| (e.0, side as f64)).collect::<Vec<_>>();
    let (cl, cs) = (combo(1), combo(-1));
    let mut both = cl.clone();
    both.extend(cs.iter().copied());
    // 대조: 같은 네 조건을 벽 사건 없이 아무 초에서(3초 간격) — 벽이 보태는 게 있나
    let mut nowall = vec![];
    for i in (300..n).step_by(3) {
        for s in [1.0, -1.0] {
            if s * d.ti(i, 5) > 0.0 && s * (d.v(8, i) - d.v(8, i - 5)) > 0.0 && s * (d.v(7, i) - d.mid(i)) > 0.0 && s * d.ret(i - 5, i) > 0.0 {
                nowall.push((i, s));
            }
        }
    }
    tab("H6 레포트 LONG/SHORT 조합(벽 사건 + TI-5 + OBI-5 개선 + micro + 5초 반응 같은 쪽)", vec![
        (format!("LONG 조합 (전체 {})", cl.len()), cl), (format!("SHORT 조합 (전체 {})", cs.len()), cs), ("둘 합침".into(), both),
        ("대조: 벽 없이 네 조건만(3초 간격)".into(), nowall),
    ]);
    let mut pc = String::new();
    // 양성 대조: 가격이 벽 칸을 넘어간 사건은 체결 몫이 커야 한다(10-07 실측 87%)
    pc += "\n### 양성 대조 — 취소/체결 분해\n\n";
    for (side, nm) in [(1i8, "매도벽"), (-1, "매수벽")] {
        let (mut cr, mut cr_ex, mut nc, mut nc_ex) = (0, 0, 0, 0);
        for e in evs.iter().filter(|e| e.1 == side) {
            let mv = side as f64 * d.ret(e.0 - 2, e.0);
            if !mv.is_finite() || !e.2.is_finite() { continue }
            if mv >= side as f64 * e.3 { cr += 1; if e.2 >= 0.7 { cr_ex += 1 } } else { nc += 1; if e.2 >= 0.7 { nc_ex += 1 } }
        }
        pc += &format!("- {nm}: 가격이 벽 칸을 넘어간 사건 {cr} 건 중 체결≥70% {:.1}% · 안 넘어간 {nc} 건 중 {:.1}%\n",
                        100.0 * cr_ex as f64 / cr.max(1) as f64, 100.0 * nc_ex as f64 / nc.max(1) as f64);
    }
    let (mut se, mut sb, mut sc, mut sa, mut sce, mut scb, mut sca) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let r: Vec<f64> = (14..20).map(|k| d.v(k, i)).collect();
        if !fin(&r) || !d.mid(i).is_finite() { continue }
        se += r[0] + r[3];
        sc += r[1] + r[4];
        sa += r[2] + r[5];
        sb += (d.v(12, i) + d.v(13, i)) / d.mid(i);
        (sce, scb, sca) = (sce + r[0], scb + r[1], sca + r[2]);
    }
    pc += &format!("- ±{BAND}bp 안 2초 창 합(겹침 포함): 체결 {se:.0} · 추정 취소 {sc:.0} · 추정 보충 {sa:.0} ETH → 취소/체결 {:.1}배 · 보충/체결 {:.1}배 · 그 칸들이 잡은 체결 = 전체 테이커 체결의 {:.1}%(2초 창이라 2배가 정상)\n",
                    sc / se, sa / se, 100.0 * se / sb);
    let _ = (sce, scb, sca);
    // H4 흡수
    let mut vdev: Vec<f64> = (15..n).step_by(15).filter(|&i| !d.test(i)).map(|i| d.vol(i, 15)).collect();
    let v80 = qt(&mut vdev, 0.8);
    let (mut follow, mut absorb) = (vec![], vec![]);
    for i in (300..n).step_by(15) {
        let x = d.ti(i, 15);
        let r = d.ret(i - 15, i);
        if !x.is_finite() || !r.is_finite() || x.abs() < 0.4 || d.vol(i, 15) < v80 { continue }
        let s = x.signum();
        if s * r > 0.0 { follow.push((i, s)) } else { absorb.push((i, -s)) } // 흡수: 레포트 기대 = 흐름 반대
    }
    tab("H4 흡수(강한 흐름인데 같은 15초 가격이 흐름 쪽으로 안 감)", vec![
        ("흡수 → 흐름 반대로 감(레포트)".into(), absorb), ("따라감 → 흐름 쪽 계속(대조)".into(), follow),
    ]);
    // H5 보충
    let mut edev: Vec<f64> = (0..n).step_by(5).filter(|&i| !d.test(i)).map(|i| d.v(14, i)).filter(|x| x.is_finite() && *x > 0.0).collect();
    let mut edev_b: Vec<f64> = (0..n).step_by(5).filter(|&i| !d.test(i)).map(|i| d.v(17, i)).filter(|x| x.is_finite() && *x > 0.0).collect();
    let (e90a, e90b) = (qt(&mut edev, 0.9), qt(&mut edev_b, 0.9));
    let mut g = [vec![], vec![], vec![], vec![]];
    for i in (300..n).step_by(2) {
        let (ea, aa, eb, ab) = (d.v(14, i), d.v(16, i), d.v(17, i), d.v(19, i));
        if ea.is_finite() && ea >= e90a {
            let r = aa / ea;
            if r >= 1.0 { g[0].push((i, 1.0)) } else if r < 0.3 { g[1].push((i, 1.0)) }
        }
        if eb.is_finite() && eb >= e90b {
            let r = ab / eb;
            if r >= 1.0 { g[2].push((i, -1.0)) } else if r < 0.3 { g[3].push((i, -1.0)) }
        }
    }
    let [g0, g1, g2, g3] = g;
    tab("H5 보충(Refill): 매도 쪽 체결 큰 2초 — 보충 많음은 상승 실패해야(레포트)", vec![
        ("매도 쪽 보충/체결 ≥1 → 상승?".into(), g0), ("매도 쪽 보충/체결 <0.3 → 상승?".into(), g1),
        ("매수 쪽 보충/체결 ≥1 → 하락?".into(), g2), ("매수 쪽 보충/체결 <0.3 → 하락?".into(), g3),
    ]);
    out += &pc;
    std::fs::write(format!("{OUT}/results.md"), &out).unwrap();
    println!("{out}");
}

// ───────────────────────── 대시보드 원천 대조(2026-11-29) ─────────────────────────
// ① 호가 띠 기울기 줄: rtserve 가 읽는 래스터(.f32 · 1초 · $0.5칸 · +매수/−매도)로 가중 OBI 를 내도 검증판(호가 diff 북)과 같은 정보인가
// ② 마이크로 화살표: rtcore 가 받는 @bookTicker 로 내도 검증판(호가 diff 최우선)과 같은가

const RAS: &str = "data/live/orderflow/raster/ETHUSDT";
const BTK: &str = "data/live/orderflow/bookticker/ETHUSDT";

/// 래스터 한 줄 → [지금 화면 «불균형»(±0.5% 무가중 · 칸 아랫변 가격 = rtserve heatmap_obi), 가중 OBI-10, 가중 OBI-25]
fn ras_obi(q: &[f32], bin_lo: i64, bin: f64, mid: f64) -> [f64; 3] {
    let mut a = [[0.0f64; 2]; 3];
    for (j, &v) in q.iter().enumerate() {
        if v == 0.0 { continue }
        let side = (v < 0.0) as usize; // 0 매수 · 1 매도
        let (lo, c) = ((bin_lo + j as i64) as f64 * bin, (bin_lo + j as i64) as f64 * bin + bin / 2.0);
        if ((lo - mid) / mid * 100.0).abs() <= 0.5 { a[0][side] += v.abs() as f64 }
        let d = (c - mid).abs() / mid * 1e4;
        let w = c * v.abs() as f64 * (-d / 5.0).exp();
        if d <= 10.0 { a[1][side] += w }
        if d <= 25.0 { a[2][side] += w }
    }
    a.map(|[b, s]| if b + s > 0.0 { (b - s) / (b + s) } else { f64::NAN })
}

/// 래스터 → d 격자 위 [화면 불균형, 가중10, 가중25, 가중25(int8 — 브라우저가 받는 qty_i8: 지난 300초 |수량| 97분위로 ±127, 30초마다 문턱 갱신)]
fn load_ras(d: &Data) -> [Vec<f64>; 4] {
    let mut out: [Vec<f64>; 4] = std::array::from_fn(|_| vec![f64::NAN; d.n()]);
    let mut files: Vec<_> = std::fs::read_dir(RAS).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).collect();
    files.sort();
    let mut ring: VecDeque<Vec<f32>> = VecDeque::new();
    let (mut scale, mut last_s) = (f32::NAN, i64::MIN / 2);
    for f in files {
        let b = std::fs::read(&f).unwrap();
        let nb = u16::from_le_bytes([b[6], b[7]]) as usize;
        let bin = f32::from_le_bytes(b[8..12].try_into().unwrap()) as f64;
        for r in b[32..].chunks_exact(16 + 4 * nb) {
            let ts = i64::from_le_bytes(r[0..8].try_into().unwrap());
            let lo = i32::from_le_bytes(r[8..12].try_into().unwrap()) as i64;
            let mid = f32::from_le_bytes(r[12..16].try_into().unwrap()) as f64;
            let q: Vec<f32> = r[16..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
            let i = ts.div_euclid(1000) - d.t0;
            ring.push_back(q.clone());
            if ring.len() > 300 { ring.pop_front(); }
            if !mid.is_finite() || i < 0 || i as usize >= d.n() { continue }
            let s = ts.div_euclid(1000);
            if s - last_s >= 30 {
                let mut nz: Vec<f32> = ring.iter().flatten().filter(|x| **x != 0.0).map(|x| x.abs()).collect();
                if !nz.is_empty() {
                    let k = ((nz.len() - 1) as f64 * 0.97) as usize;
                    scale = *nz.select_nth_unstable_by(k, |a, b| a.partial_cmp(b).unwrap()).1;
                }
                last_s = s;
            }
            let o = ras_obi(&q, lo, bin, mid);
            for k in 0..3 { out[k][i as usize] = o[k] }
            if scale > 0.0 {
                let q8: Vec<f32> = q.iter().map(|v| ((v / scale).clamp(-1.0, 1.0) * 127.0).round_ties_even()).collect();
                out[3][i as usize] = ras_obi(&q8, lo, bin, mid)[2];
            }
        }
    }
    out
}

/// bookTicker(.bt.gz: 헤더 32B + 행 32B `<qdfdf` ts·매수가·매수량·매도가·매도량) → d 격자 위 그 초 마지막 마이크로−중간가(bp)
fn load_btk(d: &Data) -> Vec<f64> {
    let mut out = vec![f64::NAN; d.n()];
    let mut files: Vec<_> = std::fs::read_dir(BTK).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).collect();
    files.sort();
    for f in files {
        let mut b = vec![];
        flate2::read::MultiGzDecoder::new(std::fs::File::open(&f).unwrap()).read_to_end(&mut b).unwrap();
        for r in b[32..].chunks_exact(32) {
            let ts = i64::from_le_bytes(r[0..8].try_into().unwrap());
            let bid = f64::from_le_bytes(r[8..16].try_into().unwrap());
            let bq = f32::from_le_bytes(r[16..20].try_into().unwrap()) as f64;
            let ask = f64::from_le_bytes(r[20..28].try_into().unwrap());
            let aq = f32::from_le_bytes(r[28..32].try_into().unwrap()) as f64;
            let i = ts.div_euclid(1000) - d.t0;
            if i < 0 || i as usize >= d.n() || !(bid > 0.0 && ask > bid && bq + aq > 0.0) { continue }
            let (mid, micro) = ((bid + ask) / 2.0, (ask * bq + bid * aq) / (bq + aq));
            out[i as usize] = (micro / mid - 1.0) * 1e4;
        }
    }
    out
}

/// 한 지표의 지평별 «가격 통제 편상관 · 날짜 양수/전체» (sel 안 초만 · 지표의 가격 회귀도 sel 안에서)
fn pic_row(d: &Data, ctl: &[Ols], f: &dyn Fn(i64) -> f64, sel: &dyn Fn(i64) -> bool) -> String {
    let n = d.n() as i64;
    let mut fx = Ols::new();
    for i in (300..n).step_by(3) {
        let (x, p) = (f(i), d.past(i));
        if sel(i) && x.is_finite() && fin(&p) { fx.add(&p, x) }
    }
    fx.solve();
    let mut s = String::new();
    for (hk, &h) in HS.iter().enumerate() {
        let mut all = vec![];
        let mut daily: HashMap<usize, Vec<(f64, f64)>> = HashMap::new();
        for i in (300..n - h).step_by((h as usize).clamp(1, 5)) {
            if !sel(i) { continue }
            let (x, p, fw) = (f(i), d.past(i), d.ret(i, i + h));
            if !x.is_finite() || !fin(&p) || !fw.is_finite() { continue }
            let pair = (x - fx.pred(&p), fw - ctl[hk].pred(&p));
            all.push(pair);
            daily.entry(d.day(i)).or_default().push(pair);
        }
        let pos = daily.values().filter(|v| v.len() > 50 && corr(v) > 0.0).count();
        let nd = daily.values().filter(|v| v.len() > 50).count();
        s += &format!(" **{:+.3}** {pos}/{nd} |", corr(&all));
    }
    s
}

fn parity() {
    let d = Data::load();
    let ctl = fit_ctl(&d);
    let [ru, r10, r25, r25q] = load_ras(&d);
    let bt = load_btk(&d);
    let n = d.n() as i64;
    let head = |t: &str| { let mut s = format!("\n## {t}\n\n| 지표 |"); for h in HS { s += &format!(" {h}s |") } s + "\n|---|" + &"---|".repeat(HS.len()) + "\n" };
    let both = |a: &dyn Fn(i64) -> f64, b: &dyn Fn(i64) -> f64, sel: &dyn Fn(i64) -> bool| {
        let v: Vec<(f64, f64)> = (0..n).filter(|&i| sel(i)).map(|i| (a(i), b(i))).filter(|p| p.0.is_finite() && p.1.is_finite()).collect();
        (corr(&v), v.len())
    };
    let mut out = String::from("# 대시보드 원천 대조 — 래스터 OBI · bookTicker 마이크로 (rtresearch parity)\n\n칸 = 가격 통제 편상관(**굵게**) · 날짜 양수/전체. 가격 통제 = 앞 반(11-01~14) 적합.\n");
    let s1 = |i: i64| d.test(i) && ru[i as usize].is_finite();
    out += &head("① 래스터 OBI vs 검증판(호가 diff 북) — 11-15~28, 래스터 있는 초만");
    let rows1: Vec<(&str, Box<dyn Fn(i64) -> f64 + '_>)> = vec![
        ("검증판 가중 OBI-10 (호가 diff)", Box::new(|i| d.v(9, i))),
        ("검증판 가중 OBI-25 (호가 diff)", Box::new(|i| d.v(10, i))),
        ("래스터 가중 OBI-10 (f32)", Box::new(|i| r10[i as usize])),
        ("래스터 가중 OBI-25 (f32)", Box::new(|i| r25[i as usize])),
        ("래스터 가중 OBI-25 (int8 = 브라우저 qty_i8)", Box::new(|i| r25q[i as usize])),
        ("지금 화면 «불균형» ±0.5% 무가중 (래스터)", Box::new(|i| ru[i as usize])),
    ];
    for (nm, f) in &rows1 { out += &format!("| {nm} |{}\n", pic_row(&d, &ctl, f.as_ref(), &s1)) }
    let (c10, m) = both(&|i| d.v(9, i), &|i| r10[i as usize], &s1);
    let (c25, _) = both(&|i| d.v(10, i), &|i| r25[i as usize], &s1);
    let (cq, _) = both(&|i| r25[i as usize], &|i| r25q[i as usize], &s1);
    let (cu, _) = both(&|i| d.v(10, i), &|i| ru[i as usize], &s1);
    out += &format!("\n같은 초 상관({m}초): 검증판↔래스터 OBI-10 {c10:.3} · OBI-25 {c25:.3} · 래스터 f32↔int8 OBI-25 {cq:.3} · 검증판 OBI-25↔화면 불균형 {cu:.3}\n");
    let s2 = |i: i64| d.t(i) < 1_793_923_200 && bt[i as usize].is_finite(); // 11-01~05 (11-06 00:00 UTC 전)
    out += &head("② bookTicker 마이크로 vs 검증판 — 11-01~05, bookTicker 있는 초만");
    let rows2: Vec<(&str, Box<dyn Fn(i64) -> f64 + '_>)> = vec![
        ("검증판 마이크로−중간가 (호가 diff 최우선)", Box::new(|i| (d.v(7, i) / d.mid(i) - 1.0) * 1e4)),
        ("bookTicker 마이크로−중간가", Box::new(|i| bt[i as usize])),
    ];
    for (nm, f) in &rows2 { out += &format!("| {nm} |{}\n", pic_row(&d, &ctl, f.as_ref(), &s2)) }
    let (cb, m2) = both(&|i| (d.v(7, i) / d.mid(i) - 1.0) * 1e4, &|i| bt[i as usize], &s2);
    out += &format!("\n같은 초 상관({m2}초): 검증판↔bookTicker 마이크로 {cb:.3}\n");
    std::fs::write(format!("{OUT}/parity.md"), &out).unwrap();
    println!("{out}");
}

/// 시안용 실데이터 5분 창(11-28 13~22시 UTC 중 5분 움직임이 가장 큰 창) → tmp/ofv/mock/data.json
/// 래스터(화면 호가 띠의 원천) + 같은 초의 검증판 OBI-10·25 · 마이크로−중간가 · 중간가 · 뒤 60초 중간가(무엇이 이어졌는지 보려고)
fn mock() {
    let d = Data::load();
    let day = 1_795_824_000 - d.t0; // 11-28 00:00 UTC
    let ok = |i: i64| d.mid(i).is_finite() && d.v(10, i).is_finite();
    let mut best = (0.0, 0i64);
    for e in ((day + 13 * 3600)..(day + 22 * 3600)).step_by(60) {
        if (e - 300..e + 60).all(ok) {
            let mv = d.ret(e - 300, e).abs();
            if mv > best.0 { best = (mv, e) }
        }
    }
    let e = best.1;
    let (a, z) = (e - 599, e + 60); // «지금»을 앞 5분 안 어디로 옮겨도 띠에 5분 이력이 차도록
    let (lo_p, hi_p) = (a..=z).map(|i| d.mid(i)).fold((f64::MAX, f64::MIN), |(l, h), m| (l.min(m), h.max(m)));
    let mut ras: Vec<serde_json::Value> = vec![serde_json::Value::Null; (z - a + 1) as usize];
    let mut bin = 0.5;
    for f in std::fs::read_dir(RAS).unwrap().filter_map(|x| x.ok()).map(|x| x.path()) {
        let b = std::fs::read(&f).unwrap();
        let t_h = i64::from_le_bytes(b[16..24].try_into().unwrap()) / 1000 - d.t0;
        if t_h + 3600 < a || t_h > z { continue }
        let nb = u16::from_le_bytes([b[6], b[7]]) as usize;
        bin = f32::from_le_bytes(b[8..12].try_into().unwrap()) as f64;
        for r in b[32..].chunks_exact(16 + 4 * nb) {
            let i = i64::from_le_bytes(r[0..8].try_into().unwrap()).div_euclid(1000) - d.t0;
            if i < a || i > z { continue }
            let lo = i32::from_le_bytes(r[8..12].try_into().unwrap()) as i64;
            let (j0, j1) = (((lo_p - 15.0) / bin) as i64 - lo, ((hi_p + 15.0) / bin) as i64 - lo);
            let q: Vec<f64> = (j0.max(0)..=j1.min(nb as i64 - 1))
                .map(|j| f32::from_le_bytes(r[16 + 4 * j as usize..20 + 4 * j as usize].try_into().unwrap()) as f64).collect();
            ras[(i - a) as usize] = serde_json::json!({"lo": lo + j0.max(0), "q": q});
        }
    }
    let col = |k: usize| (a..=z).map(|i| d.v(k, i)).collect::<Vec<_>>();
    let micro: Vec<f64> = (a..=z).map(|i| (d.v(7, i) / d.mid(i) - 1.0) * 1e4).collect();
    let half: Vec<f64> = (a..=z).map(|i| (d.v(3, i) - d.v(2, i)) / 2.0 / d.mid(i) * 1e4).collect();
    let j = serde_json::json!({"t0": d.t(a), "now_idx": 599, "half_bp": half, "bin": bin, "mid": col(6), "obi10": col(9), "obi25": col(10), "micro_bp": micro, "ras": ras,
                               "move_bp": d.ret(e - 300, e), "fwd60_bp": d.ret(e, e + 60)});
    std::fs::create_dir_all(format!("{OUT}/mock")).unwrap();
    std::fs::write(format!("{OUT}/mock/data.json"), j.to_string()).unwrap();
    println!("창 끝 {} · 5분 움직임 {:+.1}bp · 뒤 60초 {:+.1}bp · 가격 {lo_p:.2}~{hi_p:.2}", d.t(e), d.ret(e - 300, e), d.ret(e, e + 60));
}

/// rtcore::tilt::Book(라이브 코드)에 저장된 호가 시각 파일을 그대로 먹여 초 끝 OBI-10·25 를 검증판 패널과 대조 -- 같은 규칙이면 차이 ≈ 0
fn tiltcheck(hours: &[String]) {
    let d = Data::load();
    let (mut n, mut worst, mut v10, mut v25) = (0usize, 0.0f64, vec![], vec![]);
    for h in hours {
        let f = std::fs::File::open(format!("{DD}/{h}.jsonl.gz")).unwrap();
        let mut book: Option<rtcore::tilt::Book> = None;
        let mut cur: Option<i64> = None;
        let mut last: Option<(f64, f64)> = None;
        let mut check = |s: i64, o: Option<(f64, f64)>| {
            let Some((o10, o25)) = o else { return };
            let (p10, p25) = (d.v(9, s - d.t0), d.v(10, s - d.t0));
            if !p25.is_finite() { return }
            worst = worst.max((o25 - p25).abs()).max((o10 - p10).abs());
            v10.push((o10, p10)); v25.push((o25, p25)); n += 1;
        };
        for line in BufReader::new(flate2::read::MultiGzDecoder::new(f)).split(b'\n') {
            let Ok(line) = line else { break };
            let Ok(v) = serde_json::from_slice::<Value>(&line) else { continue };
            if line.starts_with(b"{\"_snapshot\"") { book = rtcore::tilt::Book::from_snapshot(&v["_snapshot"]); continue }
            if v["e"].as_str() != Some("depthUpdate") { continue }
            let sec = v["T"].as_i64().unwrap_or(0).div_euclid(1000);
            if cur.is_some_and(|c| sec > c) { check(cur.unwrap(), last); }
            cur = Some(sec);
            if let Some(b) = book.as_mut() {
                if b.apply(&v) == rtcore::tilt::Step::Resync { book = None; last = None; continue }
                last = b.obi();
            }
        }
    }
    println!("초 {n} · 최대 차 {worst:.2e} · 상관 OBI-10 {:.6} · OBI-25 {:.6}", corr(&v10), corr(&v25));
}

/// 다른 코인 기울기 예측력(2026-11-29 · 사용자 «BTC·SOL·XRP·SOXL 도 켜줘»): 라이브 rtcore::tilt::Book 으로 호가 시각 파일을 재생해
/// 초 끝 (중간가, OBI-10, OBI-25) → 앞 수익과의 가격 통제 편상관(직전 1·5·15·60·300초 수익 OLS 잔차 · 앞 절반 적합 · 뒤 절반 채점 · 날짜 양수)
/// 인자: 심볼 여럿(대문자) -- 폴더 data/live/orderflow/depthdiff/<SYM> 의 11-15~28 시각 파일 전부.
fn tiltic(syms: &[String]) {
    const HZ: [i64; 6] = [1, 5, 15, 60, 300, 900];
    let rows: Vec<String> = std::thread::scope(|sc| {
        let hs: Vec<_> = syms.iter().map(|sym| sc.spawn(move || {
            let dir = format!("data/live/orderflow/depthdiff/{sym}");
            let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path())
                .filter(|p| { let n = p.file_name().unwrap().to_str().unwrap(); n >= "2026-11-15" && n < "2026-11-29" }).collect();
            files.sort();
            let t0 = 1_794_700_800i64; // 11-15 00:00 UTC
            let n = 14 * 86_400usize;
            let (mut mid, mut o10, mut o25) = (vec![f64::NAN; n], vec![f64::NAN; n], vec![f64::NAN; n]);
            for f in files {
                let mut book: Option<rtcore::tilt::Book> = None;
                let mut cur: Option<i64> = None;
                let mut put = |s: i64, b: &Option<rtcore::tilt::Book>| {
                    let i = s - t0;
                    if i < 0 || i as usize >= n { return }
                    if let Some((bb, ba)) = b.as_ref().and_then(|b| b.best()) {
                        if let Some((x, y)) = b.as_ref().and_then(|b| b.obi()) { mid[i as usize] = (bb + ba) / 2.0; o10[i as usize] = x; o25[i as usize] = y; }
                    }
                };
                for line in BufReader::new(flate2::read::MultiGzDecoder::new(std::fs::File::open(&f).unwrap())).split(b'\n') {
                    let Ok(line) = line else { break };
                    if line.starts_with(b"{\"_gap\"") { book = None; continue }
                    let Ok(v) = serde_json::from_slice::<Value>(&line) else { continue };
                    if line.starts_with(b"{\"_snapshot\"") { book = rtcore::tilt::Book::from_snapshot(&v["_snapshot"]); continue }
                    if v["e"].as_str() != Some("depthUpdate") { continue }
                    let sec = v["T"].as_i64().unwrap_or(0).div_euclid(1000);
                    if cur.is_some_and(|c| sec > c) { put(cur.unwrap(), &book); }
                    cur = Some(sec);
                    if let Some(b) = book.as_mut() { if b.apply(&v) == rtcore::tilt::Step::Resync { book = None } }
                }
                if let Some(c) = cur { put(c, &book); }
            }
            let ret = |a: usize, b: usize| (mid[b] / mid[a] - 1.0) * 1e4;
            let past = |i: usize| [1.0, ret(i - 1, i), ret(i - 5, i), ret(i - 15, i), ret(i - 60, i), ret(i - 300, i)];
            let half = n / 2;
            let valid = mid.iter().filter(|x| x.is_finite()).count();
            let mut out = format!("| {sym} | {:.0}% |", 100.0 * valid as f64 / n as f64);
            for (name, x) in [("OBI-25", &o25), ("OBI-10", &o10)] {
                let mut fx = Ols::new();
                for i in (300..half).step_by(3) { let p = past(i); if x[i].is_finite() && fin(&p) { fx.add(&p, x[i]) } }
                fx.solve();
                let mut cells = vec![];
                for &h in &HZ {
                    let mut fy = Ols::new();
                    for i in (300..half).step_by(3) { let p = past(i); let y = ret(i, i + h as usize); if fin(&p) && y.is_finite() { fy.add(&p, y) } }
                    fy.solve();
                    let (mut all, mut daily) = (vec![], HashMap::<usize, Vec<(f64, f64)>>::new());
                    for i in (half..n - h as usize).step_by((h as usize).clamp(1, 5)) {
                        let (p, y) = (past(i), ret(i, i + h as usize));
                        if !x[i].is_finite() || !fin(&p) || !y.is_finite() { continue }
                        let pair = (x[i] - fx.pred(&p), y - fy.pred(&p));
                        all.push(pair); daily.entry(i / 86_400).or_default().push(pair);
                    }
                    let pos = daily.values().filter(|v| v.len() > 50 && corr(v) > 0.0).count();
                    let nd = daily.values().filter(|v| v.len() > 50).count();
                    cells.push(format!("{:+.3} {pos}/{nd}", corr(&all)));
                }
                if name == "OBI-25" { out += &format!(" {} |", cells.join(" | ")); } else { out += &format!(" OBI-10 1초 {} · 60초 {} |", cells[0], cells[3]); }
            }
            out
        })).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    println!("| 종목 | 유효 | OBI-25 1초 | 5초 | 15초 | 60초 | 5분 | 15분 | 참고 |\n|---|---|---|---|---|---|---|---|---|");
    for r in rows { println!("{r}") }
}

// ───────────────────────────── RPI 표본 ─────────────────────────────

fn cap(secs: u64) {
    use futures_util::StreamExt;
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let end = tokio::time::Instant::now() + std::time::Duration::from_secs(secs);
        let one = |url: &'static str| async move {
            let (mut ws, _) = tokio_tungstenite::connect_async(url).await.expect("접속");
            let (mut n, mut q, mut nq, mut diff) = (0u64, 0.0, 0.0, 0u64);
            let mut xs: HashMap<String, (u64, f64)> = HashMap::new();
            loop {
                tokio::select! {
                    _ = tokio::time::sleep_until(end) => break,
                    m = ws.next() => {
                        let Some(Ok(m)) = m else { break };
                        let Ok(t) = m.into_text() else { continue };
                        let Ok(v) = serde_json::from_str::<Value>(&t) else { continue };
                        let qq = pf(&v["q"]);
                        if !qq.is_finite() { continue }
                        n += 1;
                        q += qq;
                        if v.get("nq").is_some() { let x = pf(&v["nq"]); nq += x; if x != qq { diff += 1 } }
                        let e = xs.entry(v["X"].as_str().unwrap_or("-").to_string()).or_default();
                        e.0 += 1;
                        e.1 += qq;
                    }
                }
            }
            println!("{url}\n  메시지 {n} · Σq {q:.3} · Σnq {nq:.3} · nq≠q {diff} · X 종류 {xs:?}");
        };
        tokio::join!(one("wss://fstream.binance.com/market/ws/ethusdt@aggTrade"), one("wss://fstream.binance.com/ws/ethusdt@trade"));
    });
}

/// 경로 실측(2026-11-29 옛 /ws/ 이전용): 주소들을 **동시에** 열어 secs 초 동안 메시지 수를 센다. 실패 모양이 침묵(0건)이라 옛 주소를 양성 대조로 같이 연다.
fn paths(secs: u64, urls: &[String]) {
    use futures_util::StreamExt;
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let end = tokio::time::Instant::now() + std::time::Duration::from_secs(secs);
        let runs = urls.iter().map(|u| async move {
            let (mut n, mut first) = (0u64, String::new());
            match tokio_tungstenite::connect_async(u.as_str()).await {
                Err(e) => first = format!("접속 실패 {e}"),
                Ok((mut ws, _)) => loop {
                    tokio::select! {
                        _ = tokio::time::sleep_until(end) => break,
                        m = ws.next() => {
                            let Some(Ok(m)) = m else { first += " (끊김)"; break };
                            if let Ok(t) = m.into_text() {
                                if t.is_empty() { continue }
                                n += 1;
                                if first.is_empty() { first = t.chars().take(90).collect() }
                            }
                        }
                    }
                },
            }
            println!("{:>7.1}/s  {n:>6}  {u}\n           {first}", n as f64 / secs as f64);
        });
        futures_util::future::join_all(runs).await;
    });
}

// ───────────────────────────── 자체점검 ─────────────────────────────

fn selftest() {
    // 레포트 예: 500 → 200, 체결 250 → 취소 50 · 체결 20 → 취소 280 · 체결 300 인데 그대로 → 보충 300
    assert_eq!(split_ca(500.0, 200.0, 250.0), (50.0, 0.0));
    assert_eq!(split_ca(500.0, 200.0, 20.0), (280.0, 0.0));
    assert_eq!(split_ca(500.0, 500.0, 300.0), (0.0, 300.0));
    assert_eq!(bin_of(174_920), 17_492);
    // 북: 스냅숏 L=10 · 첫 프레임 U≤L≤u · 다음 pu 불일치 = 무효
    let mut b = Book::new();
    b.reset(&serde_json::json!({"lastUpdateId": 10, "bids": [["1700.00", "1"]], "asks": [["1700.01", "2"]]}));
    b.apply(&serde_json::json!({"U": 5, "u": 8, "pu": 4, "b": [["1700.00", "9"]], "a": []})); // u < L → 버림
    assert_eq!(b.bid[170_000], 1.0);
    b.apply(&serde_json::json!({"U": 9, "u": 12, "pu": 8, "b": [["1700.02", "3"]], "a": [["1700.01", "0"], ["1700.03", "1"]]}));
    assert!(b.synced && b.ok && b.bb == 170_002 && b.ba == 170_003);
    b.apply(&serde_json::json!({"U": 14, "u": 15, "pu": 13, "b": [], "a": []}));
    assert!(!b.ok, "pu 끊김은 무효");
    // OLS 가 계수를 되찾는다
    let mut o = Ols::new();
    let mut r = Rng(7);
    for _ in 0..2000 {
        let x = [1.0, r.next(100) as f64, r.next(50) as f64, r.next(30) as f64, r.next(20) as f64, r.next(10) as f64];
        o.add(&x, 2.0 + 0.5 * x[1] - 1.5 * x[3] + 0.25 * x[5]);
    }
    o.solve();
    assert!((o.b[0] - 2.0).abs() < 1e-6 && (o.b[1] - 0.5).abs() < 1e-9 && (o.b[3] + 1.5).abs() < 1e-9);
    // 붓스트랩: 차이 통계
    let (e, ..) = boot(&[[3.0, 1.0, 1.0, 1.0], [5.0, 1.0, 1.0, 1.0]]);
    assert!((e - 3.0).abs() < 1e-12);
    assert_eq!(day_add("2026-11-01", -1), "2026-10-31");
    assert_eq!(day_add("2026-03-01", -1), "2026-02-28");
    println!("selftest ok");
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("panel") => {
            std::fs::create_dir_all(OUT).unwrap();
            let (from, to) = (a[2].clone(), a[3].clone());
            let mut days = vec![from.clone()];
            while days.last().unwrap() < &to {
                let nx = day_add(days.last().unwrap(), 1);
                days.push(nx);
            }
            let next = std::sync::atomic::AtomicUsize::new(0);
            let workers: usize = std::env::var("OFV_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
            std::thread::scope(|sc| {
                for _ in 0..workers {
                    sc.spawn(|| loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if k >= days.len() { break }
                        run_day(&days[k]);
                    });
                }
            });
        }
        Some("ana") => ana(),
        Some("parity") => parity(),
        Some("mock") => mock(),
        Some("tiltcheck") => tiltcheck(&a[2..]),
        Some("tiltic") => tiltic(&a[2..]),
        Some("cap") => cap(a.get(2).and_then(|s| s.parse().ok()).unwrap_or(60)),
        Some("paths") => paths(a[2].parse().unwrap(), &a[3..]),
        Some("selftest") => { ledger::selftest(); avgdown::selftest(); ind::selftest(); trendvol::selftest(); bounce::selftest(); judge::selftest(); hlw::selftest(); walls::selftest(); xbook::selftest(); optfree::selftest(); fpx::selftest(); chartind::selftest(); chartune::selftest(); zzentry::selftest(); mfeold::selftest(); mfex::selftest(); fwd6::selftest(); baserate::selftest(); fundset::selftest(); ongap::selftest(); pairrev::selftest(); selftest() }
        Some("ledger") if a.get(2).map(String::as_str) == Some("stops") => ledger::stops(&a[3..]),
        Some("ledger") => ledger::run(&a[2..]),
        Some("ind") => ind::run(&a[2..]),
        Some("trendvol") if a.get(2).map(String::as_str) == Some("now") => trendvol::now(&a[3..]),
        Some("trendvol") => trendvol::run(&a[2..]),
        Some("bounce") => bounce::run(&a[2..]),
        Some("judge") => judge::run(&a[2..]),
        Some("hlw") => hlw::run(&a[2..]),
        Some("walls") => walls::run(&a[2..]),
        Some("xbook") => xbook::run(&a[2..]),
        Some("optfree") => optfree::run(&a[2..]),
        Some("fpx") => fpx::run(&a[2..]),
        Some("chartind") => chartind::run(&a[2..]),
        Some("chartune") => chartune::run(&a[2..]),
        Some("zzentry") if a.get(2).map(String::as_str) == Some("selftest") => zzentry::selftest(),
        Some("zzentry") => zzentry::run_cli(&a[2..]),
        Some("mfeold") => mfeold::run(&a[2..]),
        Some("mfex") => mfex::run(&a[2..]),
        Some("fwd6") => fwd6::run(&a[2..]),
        Some("baserate") => baserate::run(&a[2..]),
        Some("fundset") => fundset::run(&a[2..]),
        Some("ongap") => ongap::run(&a[2..]),
        Some("pairrev") => pairrev::run(&a[2..]),
        Some("smartdiv") => pairrev::run_smartdiv(&a[2..]),
        Some("hianchor") => pairrev::run_hianchor(&a[2..]),
        Some("volprem") => pairrev::run_volprem(&a[2..]),
        Some("periodic") => pairrev::run_periodic(&a[2..]),
        Some("imom") => pairrev::run_imom(&a[2..]),
        Some("rskew") => pairrev::run_rskew(&a[2..]),
        Some("rskew-check") => pairrev::run_rskew_check(&a[2..]),
        Some("rskew-fwd") => pairrev::run_rskew_fwd(&a[2..]),
        Some("jumprev") => pairrev::run_jumprev(&a[2..]),
        Some("leadlag") => pairrev::run_leadlag(&a[2..]),
        Some("acreg") => pairrev::run_acreg(&a[2..]),
        Some("rskew-mech") => pairrev::run_rskew_mech(&a[2..]),
        Some("prem") => pairrev::run_prem(&a[2..]),
        Some("frog") => pairrev::run_frog(&a[2..]),
        Some("frog-check") => pairrev::run_frog_check(&a[2..]),
        Some("frog-fwd") => pairrev::run_frog_fwd(&a[2..]),
        Some("volret") => pairrev::run_volret(&a[2..]),
        Some("bdconf") => pairrev::run_bdconf(&a[2..]),
        Some("vaconf") => pairrev::run_vaconf(&a[2..]),
        Some("bdshort") => pairrev::run_bdshort(&a[2..]),
        Some("bdcross") => pairrev::run_bdcross(&a[2..]),
        Some("bdring") => pairrev::run_bdring(&a[2..]),
        Some("bdfresh") => pairrev::run_bdfresh(&a[2..]),
        Some("bdstamp") => pairrev::run_bdstamp(&a[2..]),
        Some("bdexc") => pairrev::run_bdexc(&a[2..]),
        Some("ivdir") => pairrev::run_ivdir(&a[2..]),
        Some("pxlead") => pairrev::run_pxlead(&a[2..]),
        Some("bdstk") => pairrev::run_bdstk(&a[2..]),
        Some("bdstk1") => pairrev::run_bdstk1(&a[2..]),
        Some("tsize") => pairrev::run_tsize(&a[2..]),
        Some("impasym") => pairrev::run_impasym(&a[2..]),
        Some("kimp") => pairrev::run_kimp(&a[2..]),
        Some("krvol") => pairrev::run_krvol(&a[2..]),
        Some("bdtrade") => pairrev::run_bdtrade(&a[2..]),
        Some("bdsign") => pairrev::run_bdsign(&a[2..]),
        Some("bdtouch") => pairrev::run_bdtouch(&a[2..]),
        Some("onxfer") => pairrev::run_onxfer(&a[2..]),
        Some("stable") => pairrev::run_stable(&a[2..]),
        Some("bdrel") => pairrev::run_bdrel(&a[2..]),
        Some("illiq") => pairrev::run_illiq(&a[2..]),
        Some("bddepth") => pairrev::run_bddepth(&a[2..]),
        Some("prefomc") => pairrev::run_prefomc(&a[2..]),
        Some("oivol") => pairrev::run_oivol(&a[2..]),
        Some("toi") => pairrev::run_toi(&a[2..]),
        Some("asiacont") => pairrev::run_asiacont(&a[2..]),
        Some("rkurt") => pairrev::run_rkurt(&a[2..]),
        Some("roll") => pairrev::run_roll(&a[2..]),
        Some("tom") => pairrev::run_tom(&a[2..]),
        Some("maxeff") => pairrev::run_maxeff(&a[2..]),
        Some("fng") => pairrev::run_fng(&a[2..]),
        Some("wiki") => pairrev::run_wiki(&a[2..]),
        Some("chain") => pairrev::run_chain(&a[2..]),
        Some("bdusdc") => pairrev::run_bdusdc(&a[2..]),
        Some("bdcm") => pairrev::run_bdcm(&a[2..]),
        Some("exflow") => pairrev::run_exflow(&a[2..]),
        Some("bdcomb") => pairrev::run_bdcomb(&a[2..]),
        Some("spotagg") => pairrev::run_spotagg(&a[2..]),
        Some("qbasis") => pairrev::run_qbasis(&a[2..]),
        Some("accel") => pairrev::run_accel(&a[2..]),
        Some("bfx") => pairrev::run_bfx(&a[2..]),
        Some("usdcflow") => pairrev::run_usdcflow(&a[2..]),
        Some("i2o") => pairrev::run_i2o(&a[2..]),
        Some("usdtprem") => pairrev::run_usdtprem(&a[2..]),
        Some("i2oetf") => pairrev::run_i2oetf(&a[2..]),
        Some("illiqetf") => pairrev::run_illiqetf(&a[2..]),
        Some("tometf") => pairrev::run_tometf(&a[2..]),
        Some("bd24") => pairrev::run_bd24(&a[2..]),
        Some("bd24t") => pairrev::run_bd24t(&a[2..]),
        Some("bd24u") => pairrev::run_bd24u(&a[2..]),
        Some("s2c") => pairrev::run_s2c(&a[2..]),
        Some("hlfs") => pairrev::run_hlfs(&a[2..]),
        Some("cbshare") => pairrev::run_cbshare(&a[2..]),
        Some("bdmk") => pairrev::run_bdmk(&a[2..]),
        Some("bdmk2") => pairrev::run_bdmk2(&a[2..]),
        Some("combo") => pairrev::run_combo(&a[2..]),
        Some("usopen") => pairrev::run_usopen(&a[2..]),
        Some("etfflow") => pairrev::run_etfflow(&a[2..]),
        Some("pspot") => pairrev::run_pspot(&a[2..]),
        Some("howseas") => pairrev::run_howseas(&a[2..]),
        Some("etfrel") => pairrev::run_etfrel(&a[2..]),
        Some("wkrev") => pairrev::run_wkrev(&a[2..]),
        Some("wkmon") => pairrev::run_wkmon(&a[2..]),
        Some("thinrev") => pairrev::run_thinrev(&a[2..]),
        Some("nightrev") => pairrev::run_nightrev(&a[2..]),
        Some("wktail") => pairrev::run_wktail(&a[2..]),
        Some("etfprem") => pairrev::run_etfprem(&a[2..]),
        Some("opex") => pairrev::run_opex(&a[2..]),
        Some("bdwk") => pairrev::run_bdwk(&a[2..]),
        Some("onprem") => pairrev::run_onprem(&a[2..]),
        Some("cronprem") => pairrev::run_cronprem(&a[2..]),
        Some("onwk") => pairrev::run_onwk(&a[2..]),
        Some("prehol") => pairrev::run_prehol(&a[2..]),
        Some("rebal") => pairrev::run_rebal(&a[2..]),
        Some("opexwk") => pairrev::run_opexwk(&a[2..]),
        Some("etfwkrev") => pairrev::run_etfwkrev(&a[2..]),
        Some("rebal2") => pairrev::run_rebal2(&a[2..]),
        Some("rebal3") => pairrev::run_rebal3(&a[2..]),
        Some("etftsmom") => pairrev::run_etftsmom(&a[2..]),
        Some("vixts") => pairrev::run_vixts(&a[2..]),
        Some("etffomc") => pairrev::run_etffomc(&a[2..]),
        Some("etffomc2") => pairrev::run_etffomc2(&a[2..]),
        Some("rebal4") => pairrev::run_rebal4(&a[2..]),
        Some("onprem2") => pairrev::run_onprem2(&a[2..]),
        Some("brrwin") => pairrev::run_brrwin(&a[2..]),
        Some("hallo") => pairrev::run_hallo(&a[2..]),
        Some("nfpday") => pairrev::run_nfpday(&a[2..]),
        Some("vixts2") => pairrev::run_vixts2(&a[2..]),
        Some("pcr") => pairrev::run_pcr(&a[2..]),
        Some("crashb") => pairrev::run_crashb(&a[2..]),
        Some("secmom") => pairrev::run_secmom(&a[2..]),
        Some("rebal5") => pairrev::run_rebal5(&a[2..]),
        Some("bdshort-fwd") => pairrev::run_bdshort_fwd(&a[2..]),
        Some("bdconf-fwd") => pairrev::run_bdconf_fwd(&a[2..]),
        Some("avgdown") if a.get(2).map(String::as_str) == Some("stops") => avgdown::stops(&a[3..]),
        Some("avgdown") => avgdown::run(&a[2..]),
        _ => eprintln!("panel <from> <to> | ana | cap <초> | selftest"),
    }
}
