//! 매크로 국면·4주 편향 2라운드 전진 기록기 = scripts/live_macro_bias_forward_20261028.py(cron 토·일 01:30 UTC -- 일요일은 토요일이 실패했을 때만 쓴다).
//!   결정 금요일 τ 의 Z 를 그 시각에 받은 값으로 계산해 장부(JSONL)에 (τ, 자산)마다 한 줄 -- 덮어쓰기·사후 메움 없음.
//!   계산 = scripts/research_macro_regime_bias_20261028.py(sample_week · feats_for · z_combo · z91) + 판정표 표본기(research_macro_crypto_correlation.sample W)
//!   + research_trend_mid_long_20261015(_asof · liq_score) 를 pandas 비트까지(굴림 sd = pandas roll_var Welford+Kahan · 행 평균 = numpy 짝 합).
//!   원천: FRED(키 = 부르는 쪽) · KOSPI = Yahoo ^KS11 5년 일봉 · 코인 = 바이낸스 현물 1d. 🔴`--parity`(진단 CSV)·`--selftest` 는 안 옮겼다.
use crate::macro_daily::{day_of, fetch_fred, get_json, py_f, stamp, Series, Sleep};
use crate::cron::Get;
use serde_json::{Map, Value};
use std::collections::{BTreeSet, HashSet};
use std::path::Path;

pub const START: &str = "2022-06-01";
/// 1라운드 동결 사양(7b7dcfbd) -- 다르면 기록하지 않는다.
pub const FROZEN_SHA: &str = "e4b0cb86a2d345f9c2c85ecd59b3bd4aec998de9c1d26f5e74e6cbf3622666ff";
const LATE_DAYS: i64 = 2;
pub const YAHOO_KS11: &str = "https://query1.finance.yahoo.com/v8/finance/chart/%5EKS11?range=5y&interval=1d";
pub const BINANCE_SPOT: &str = "https://api.binance.com";
pub const UA: &str = "Mozilla/5.0";
const SD_WEEKS: usize = 104;
const SD_MIN: usize = 52;
const NAN: f64 = f64::NAN;
/// 판정표 SERIES + EXTRA: 이름 → (패널 열, 변환). logpct = 100·ln · bp = 100·값 · raw = 값.
const TABLE: [(&str, &str, &str); 27] = [("S&P500", "SPX", "logpct"), ("KOSPI", "KOSPI", "logpct"), ("금", "GOLD", "logpct"), ("브렌트", "DCOILBRENTEU", "logpct"),
    ("달러지수", "DTWEXBGS", "logpct"), ("USD/JPY", "DEXJPUS", "logpct"), ("USD/CNY", "DEXCHUS", "logpct"), ("EUR/USD", "DEXUSEU", "logpct"),
    ("원/달러", "DEXKOUS", "logpct"), ("2Y금리", "DGS2", "bp"), ("10Y금리", "DGS10", "bp"), ("실질금리", "DFII10", "bp"), ("기대인플레", "T10YIE", "bp"),
    ("2s10s", "T10Y2Y", "bp"), ("기간프리미엄", "THREEFYTP10", "bp"), ("연방기금", "DFF", "bp"), ("VIX", "VIXCLS", "logpct"), ("Baa스프레드", "BAA10Y", "bp"),
    ("HY스프레드", "BAMLH0A0HYM2", "bp"), ("STLFSI", "STLFSI4", "raw"), ("순유동성", "NETLIQ", "logpct"), ("연준BS", "WALCL", "logpct"), ("지준", "WRESBAL", "logpct"),
    ("TGA", "WTREGEN", "logpct"), ("RRP", "RRPONTSYD", "raw"), ("스테이블코인", "STABLE_SUPPLY", "logpct"), ("나스닥", "NASDAQ100", "logpct")];
/// research_trend_mid_long FRED_LAG(발표 지연 일) 중 z91 이 쓰는 넷.
const Z91_IN: [(&str, i64); 4] = [("DTWEXBGS", 10), ("WALCL", 2), ("RRPONTSYD", 1), ("WTREGEN", 2)];

/// 일별 패널(날짜 합집합 · 열마다 NaN = 없음). 열 차례 = 원본 pd.concat(d) 차례(+ NETLIQ).
#[derive(Clone)]
pub struct Panel {
    pub idx: Vec<i64>,
    pub cols: Vec<(String, Vec<f64>)>,
}

impl Panel {
    fn col(&self, k: &str) -> Result<&Vec<f64>, String> {
        self.cols.iter().find(|c| c.0 == k).map(|c| &c.1).ok_or_else(|| format!("KeyError: '{k}'"))
    }
    fn last_valid(&self, k: &str) -> Result<Option<i64>, String> {
        Ok(self.col(k)?.iter().rposition(|v| !v.is_nan()).map(|i| self.idx[i]))
    }
}

fn selected<'a>(fz: &'a Value, asset: &str, model: &str) -> Result<Vec<(&'a str, f64)>, String> {
    let ind = fz["assets"][asset][model]["indicators"].as_object().ok_or_else(|| format!("동결 사양에 {asset} {model} 없음"))?;
    Ok(ind.iter().filter(|(_, s)| s["selected"] == true).map(|(k, s)| (k.as_str(), s["r"].as_f64().unwrap_or(NAN))).collect())
}

fn table(name: &str) -> Result<(&'static str, &'static str), String> {
    TABLE.iter().find(|t| t.0 == name).map(|t| (t.1, t.2)).ok_or_else(|| format!("KeyError: '{name}'"))
}

const ASSETS: [&str; 2] = ["ETH", "BTC"];
const MODELS: [&str; 2] = ["B4", "A"];

fn yahoo_close(get: Get) -> Result<Series, String> {
    let j = get_json(get, YAHOO_KS11, UA, false)?;
    let res = j.get("chart").and_then(|c| c.get("result")).and_then(|r| r.get(0)).ok_or("KeyError: 'chart'")?;
    let close = res.get("indicators").and_then(|i| i.get("quote")).and_then(|q| q.get(0)).and_then(|q| q.get("close")).and_then(Value::as_array).ok_or("KeyError: 'indicators'")?;
    let ts = res.get("timestamp").and_then(Value::as_array).ok_or("KeyError: 'timestamp'")?;
    if ts.len() != close.len() {
        return Err(format!("ValueError: Length of values ({}) does not match length of index ({})", close.len(), ts.len()));
    }
    let mut out = vec![];
    for (t, c) in ts.iter().zip(close) {
        let t = t.as_i64().ok_or("TypeError: timestamp")?;
        if c.is_null() {
            continue; // dropna
        }
        let v = py_f(c)?;
        if !v.is_nan() {
            out.push(((t + 9 * 3600).div_euclid(86_400), v)); // + 9시간 = 한국 장 날짜 · normalize
        }
    }
    Ok(out)
}

/// 현물 1일봉 종가(닫힌 봉만 · 라벨 = 봉 시작 날짜). 1000개 쪽마다 0.3초.
fn binance_close(get: Get, sleep: Sleep, sym: &str, now: f64) -> Result<Series, String> {
    let mut t0 = day_of(START).unwrap() * 86_400_000;
    let mut out = vec![];
    loop {
        let url = format!("{BINANCE_SPOT}/api/v3/klines?symbol={sym}&interval=1d&startTime={t0}&limit=1000");
        let k = get_json(get, &url, crate::macro_daily::UA, false)?;
        let mut page = vec![];
        for x in k.as_array().ok_or("TypeError: klines")? {
            let (o, c, ct) = (x.get(0).and_then(Value::as_i64), x.get(4), x.get(6).and_then(Value::as_f64));
            let (Some(o), Some(c), Some(ct)) = (o, c, ct) else { return Err("IndexError: kline".into()) };
            if ct < now * 1000.0 {
                page.push((o, py_f(c)?));
            }
        }
        let n = page.len();
        out.extend(page);
        if n < 1000 {
            break;
        }
        t0 = out.last().unwrap().0 + 86_400_000;
        sleep(0.3);
    }
    out.into_iter().map(|(o, c)| if o.rem_euclid(86_400_000) == 0 { Ok((o / 86_400_000, c)) } else { Err(format!("바이낸스 일봉 시작이 0시 UTC 가 아님: {o}")) }).collect()
}

/// pd.concat(d, axis=1).sort_index() -- 계열마다 날짜가 겹치면 원본처럼 실패.
fn panel(d: Vec<(String, Series)>) -> Result<Panel, String> {
    let mut idx = BTreeSet::new();
    for (_, s) in &d {
        let mut seen = HashSet::new();
        for &(t, _) in s {
            if !seen.insert(t) {
                return Err("InvalidIndexError: Reindexing only valid with uniquely valued Index objects".into());
            }
            idx.insert(t);
        }
    }
    let idx: Vec<i64> = idx.into_iter().collect();
    let cols = d.into_iter().map(|(k, s)| {
        let mut v = vec![NAN; idx.len()];
        for (t, x) in s {
            v[idx.binary_search(&t).unwrap()] = x;
        }
        (k, v)
    }).collect();
    Ok(Panel { idx, cols })
}

/// fetch_panel: 동결 사양이 고른 지표의 FRED 열(이름 차례) + SPX(SP500) + KOSPI + BTC·ETH + NETLIQ(WALCL − WTREGEN − RRP ffill 5행 ×1000).
pub fn fetch_panel(get: Get, sleep: Sleep, key: Option<&str>, fz: &Value, now: f64) -> Result<Panel, String> {
    let mut cols = BTreeSet::new();
    for a in ASSETS {
        for m in MODELS {
            for (n, _) in selected(fz, a, m)? {
                cols.insert(table(n)?.0.to_string());
            }
        }
    }
    for k in ["SPX", "KOSPI", "NETLIQ"] {
        cols.remove(k);
    }
    cols.extend(["DGS10", "DTWEXBGS", "WALCL", "WTREGEN", "RRPONTSYD"].map(String::from));
    let mut d = vec![];
    for sid in cols {
        let s = fetch_fred(get, sleep, key, &sid, Some(START))?;
        d.push((sid, s));
    }
    d.push(("SPX".into(), fetch_fred(get, sleep, key, "SP500", Some(START))?));
    d.push(("KOSPI".into(), yahoo_close(get)?));
    d.push(("BTC".into(), binance_close(get, sleep, "BTCUSDT", now)?));
    d.push(("ETH".into(), binance_close(get, sleep, "ETHUSDT", now)?));
    let mut p = panel(d)?;
    let rrp = ffill(p.col("RRPONTSYD")?, 5);
    let (w, t) = (p.col("WALCL")?, p.col("WTREGEN")?);
    let nl = (0..p.idx.len()).map(|i| if w[i].is_nan() || t[i].is_nan() { NAN } else { w[i] - t[i] - if rrp[i].is_nan() { 0.0 } else { rrp[i] } * 1000.0 }).collect();
    p.cols.push(("NETLIQ".into(), nl));
    Ok(p)
}

/// DataFrame.ffill(limit) -- 이어진 NaN 중 앞 limit 개만 채운다(행 기준).
fn ffill(x: &[f64], limit: usize) -> Vec<f64> {
    let (mut last, mut run) = (NAN, 0usize);
    x.iter().map(|&v| {
        if !v.is_nan() {
            (last, run) = (v, 0);
            v
        } else {
            run += 1;
            if run <= limit { last } else { NAN }
        }
    }).collect()
}

fn weekday(d: i64) -> i64 {
    (d + 3).rem_euclid(7) // 월 = 0 (1970-01-01 = 목)
}

/// W-FRI 칸 이름 = 그 날 또는 다음 금요일.
pub(crate) fn fri(d: i64) -> i64 {
    d + (4 - weekday(d)).rem_euclid(7)
}

/// 주간 표본: 칸 이름(금요일) · 열.
pub struct Weekly {
    pub labels: Vec<i64>,
    cols: Vec<(String, Vec<f64>)>,
}

impl Weekly {
    fn col(&self, k: &str) -> Result<&Vec<f64>, String> {
        self.cols.iter().find(|c| c.0 == k).map(|c| &c.1).ok_or_else(|| format!("KeyError: '{k}'"))
    }
}

/// research_macro_regime_bias.sample_week(panel, end): end 행에 DGS10 직전 값(표본기 절단 우회) → ffill(10) → W-FRI last →
/// DGS10 마지막 날 뒤 칸 버림 → 코인 마지막 날 뒤 칸의 코인 값 NaN.
pub fn sample_week(p: &Panel, end: Option<i64>) -> Result<Weekly, String> {
    let mut p = p.clone();
    if let Some(end) = end {
        let pos = match p.idx.binary_search(&end) {
            Ok(i) => i,
            Err(i) => {
                p.idx.insert(i, end);
                for c in p.cols.iter_mut() {
                    c.1.insert(i, NAN);
                }
                i
            }
        };
        let dg = &mut p.cols.iter_mut().find(|c| c.0 == "DGS10").ok_or("KeyError: 'DGS10'")?.1;
        dg[pos] = dg[..=pos].iter().rev().copied().find(|v| !v.is_nan()).unwrap_or(NAN);
    }
    let (Some(&d0), Some(&d1)) = (p.idx.first(), p.idx.last()) else { return Err("빈 패널".into()) };
    let (first, nb) = (fri(d0), ((fri(d1) - fri(d0)) / 7 + 1) as usize);
    let cols = p.cols.iter().map(|(k, c)| {
        let mut w = vec![NAN; nb];
        for (i, v) in ffill(c, 10).into_iter().enumerate() {
            if !v.is_nan() {
                w[((fri(p.idx[i]) - first) / 7) as usize] = v;
            }
        }
        (k.clone(), w)
    }).collect::<Vec<_>>();
    let dg_last = p.last_valid("DGS10")?.ok_or("TypeError: '<=' not supported between instances of 'DatetimeArray' and 'NoneType'")?;
    let keep = (0..nb).take_while(|&j| first + 7 * j as i64 <= dg_last).count();
    let mut w = Weekly { labels: (0..keep).map(|j| first + 7 * j as i64).collect(), cols: cols.into_iter().map(|(k, mut v)| { v.truncate(keep); (k, v) }).collect() };
    for a in ["BTC", "ETH"] {
        let Some(lv) = p.last_valid(a)? else { return Err("TypeError: '>' not supported".into()) };
        let labels = w.labels.clone();
        let c = &mut w.cols.iter_mut().find(|c| c.0 == a).unwrap().1;
        for (j, &l) in labels.iter().enumerate() {
            if l > lv {
                c[j] = NAN;
            }
        }
    }
    Ok(w)
}

/// level(w, col, how) → .diff(13).shift(1)
fn feat(w: &Weekly, name: &str) -> Result<Vec<f64>, String> {
    let (col, how) = table(name)?;
    let lv: Vec<f64> = w.col(col)?.iter().map(|&s| match how {
        "logpct" => if s > 0.0 { 100.0 * s.ln() } else { NAN },
        "bp" => 100.0 * s,
        _ => s,
    }).collect();
    Ok((0..lv.len()).map(|i| if i >= 14 { lv[i - 1] - lv[i - 14] } else { NAN }).collect())
}

/// pandas Series.rolling(window, min_periods).std() -- window_aggregations.roll_var(ddof 1: Welford + Kahan 보정 · 같은 값이 창 전체면 0) 의 zsqrt.
/// 입력의 ±inf 는 NaN 으로(pandas _prep_values).
pub fn rolling_std(x: &[f64], window: usize, minp: usize) -> Vec<f64> {
    let v: Vec<f64> = x.iter().map(|&a| if a.is_infinite() { NAN } else { a }).collect();
    let minp = minp.max(1) as f64;
    let (mut nobs, mut mean, mut ssq, mut c_add, mut c_rem) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut same, mut prev) = (0i64, NAN);
    let add = |val: f64, nobs: &mut f64, mean: &mut f64, ssq: &mut f64, comp: &mut f64, same: &mut i64, prev: &mut f64| {
        if val.is_nan() {
            return;
        }
        if val == *prev { *same += 1 } else { *same = 1 }
        *prev = val;
        *nobs += 1.0;
        let prev_mean = *mean - *comp;
        let y = val - *comp;
        let t = y - *mean;
        *comp = t + *mean - y;
        *mean = if *nobs != 0.0 { *mean + t / *nobs } else { 0.0 };
        *ssq += (val - prev_mean) * (val - *mean);
    };
    let mut out = Vec::with_capacity(v.len());
    for i in 0..v.len() {
        let (s, e) = ((i + 1).saturating_sub(window), i + 1);
        if i == 0 || s >= i {
            prev = v[s];
            same = 0;
            (nobs, mean, ssq, c_add, c_rem) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for &x in &v[s..e] {
                add(x, &mut nobs, &mut mean, &mut ssq, &mut c_add, &mut same, &mut prev);
            }
        } else {
            for &val in &v[i.saturating_sub(window)..s] {
                if val.is_nan() {
                    continue;
                }
                nobs -= 1.0;
                if nobs != 0.0 {
                    let prev_mean = mean - c_rem;
                    let y = val - c_rem;
                    let t = y - mean;
                    c_rem = t + mean - y;
                    mean -= t / nobs;
                    ssq -= (val - prev_mean) * (val - mean);
                } else {
                    (mean, ssq) = (0.0, 0.0);
                }
            }
            add(v[i], &mut nobs, &mut mean, &mut ssq, &mut c_add, &mut same, &mut prev);
        }
        let var = if nobs >= minp && nobs > 1.0 {
            if nobs == 1.0 || same as f64 >= nobs { 0.0 } else { ssq / (nobs - 1.0) }
        } else {
            NAN
        };
        out.push(if var < 0.0 { 0.0 } else { var.sqrt() });
    }
    out
}

/// z_combo: Z = 평균_i sign(r_i)·x_i / sd_i(τ 까지 104주 · 최소 52 · sd 0 = 빠짐) -- 행 평균은 numpy 짝 합(NaN → 0) ÷ 개수. 반환 (Z, 개수).
fn z_combo(w: &Weekly, spec: &[(&str, f64)]) -> Result<(Vec<f64>, Vec<i64>), String> {
    let n = w.labels.len();
    let zs = spec.iter().map(|&(k, r)| {
        let x = feat(w, k)?;
        let sd = rolling_std(&x, SD_WEEKS, SD_MIN);
        let sg = if r > 0.0 { 1.0 } else if r < 0.0 { -1.0 } else if r == 0.0 { 0.0 } else { NAN };
        Ok(x.iter().zip(&sd).map(|(&x, &s)| if s > 0.0 { sg * x / s } else { NAN }).collect::<Vec<f64>>())
    }).collect::<Result<Vec<_>, String>>()?;
    let mut z = vec![NAN; n];
    let mut cnt = vec![0i64; n];
    for t in 0..n {
        let row: Vec<f64> = zs.iter().map(|c| if c[t].is_nan() { 0.0 } else { c[t] }).collect();
        cnt[t] = zs.iter().filter(|c| !c[t].is_nan()).count() as i64;
        if cnt[t] > 0 {
            z[t] = crate::ob5m::np_sum(&row) / cnt[t] as f64;
        }
    }
    Ok((z, cnt))
}

/// z91: 10-15 동결 달러·순유동성 점수(_asof 발표 지연 · liq_score W=91 · sd 730일 최소 365) → 주 칸.
fn z91(p: &Panel, labels: &[i64]) -> Result<Vec<f64>, String> {
    let (d0, d1) = (p.idx[0], *p.idx.last().unwrap());
    let ins = Z91_IN.iter().map(|&(k, lag)| {
        let s: Vec<(i64, f64)> = p.idx.iter().zip(p.col(k)?).filter(|x| !x.1.is_nan()).map(|(&d, &v)| (d + lag, v)).collect();
        Ok((d0..=d1).map(|d| { let i = s.partition_point(|x| x.0 <= d); if i > 0 { s[i - 1].1 } else { NAN } }).collect::<Vec<f64>>())
    }).collect::<Result<Vec<_>, String>>()?;
    let (dxy, walcl, rrp, tga) = (&ins[0], &ins[1], &ins[2], &ins[3]);
    let n = dxy.len();
    let nl: Vec<f64> = (0..n).map(|i| walcl[i] / 1e3 - if rrp[i].is_nan() { 0.0 } else { rrp[i] } - tga[i] / 1e3).collect();
    let a: Vec<f64> = (0..n).map(|i| if i >= 91 { -(dxy[i] / dxy[i - 91]).ln() } else { NAN }).collect();
    let b: Vec<f64> = (0..n).map(|i| if i >= 91 { (nl[i] / nl[i - 91]).ln() } else { NAN }).collect();
    let (sa, sb) = (rolling_std(&a, 730, 365), rolling_std(&b, 730, 365));
    Ok(labels.iter().map(|&l| if l < d0 || l > d1 { NAN } else { let i = (l - d0) as usize; a[i] / sa[i] + b[i] / sb[i] }).collect())
}

/// z_rows 한 줄(자산 × 주).
#[derive(Debug, Clone)]
pub struct ZRow {
    pub week: i64,
    pub asset: &'static str,
    pub z_b4: f64,
    pub n_b4: i64,
    pub z_a: f64,
    pub n_a: i64,
    pub z91: f64,
    pub price: f64,
}

/// z_rows(p, end): ETH 모든 주 → BTC 모든 주.
pub fn z_rows(p: &Panel, fz: &Value, end: i64) -> Result<Vec<ZRow>, String> {
    let w = sample_week(p, Some(end))?;
    let zz = z91(p, &w.labels)?;
    let mut out = vec![];
    for a in ASSETS {
        let (zb, nb) = z_combo(&w, &selected(fz, a, "B4")?)?;
        let (za, na) = z_combo(&w, &selected(fz, a, "A")?)?;
        let px = w.col(a)?;
        for (j, &l) in w.labels.iter().enumerate() {
            out.push(ZRow { week: l, asset: a, z_b4: zb[j], n_b4: nb[j], z_a: za[j], n_a: na[j], z91: zz[j], price: px[j] });
        }
    }
    Ok(out)
}

/// 직전 금요일 -- 그 금요일 일봉이 닫힌(토 00:00 UTC 지난) 것.
pub fn decision_tau(now: f64) -> i64 {
    let d = ((now - 86_400.0) / 86_400.0).floor() as i64;
    d - (weekday(d) - 4).rem_euclid(7)
}

fn too_late(now: f64, tau: i64) -> bool {
    now - ((tau + 1) * 86_400) as f64 > (LATE_DAYS * 86_400) as f64
}

/// (τ, 자산) 이 이미 있으면 안 쓴다(덮어쓰기·사후 메움 금지). 반환 = 새 줄 수.
fn append(rows: &[Value], ledger: &Path) -> Result<usize, String> {
    let mut have = HashSet::new();
    if let Ok(t) = std::fs::read_to_string(ledger) {
        for l in t.lines().filter(|l| !l.trim().is_empty()) { // ponytail: 원본은 빈 줄에서 JSONDecodeError 로 죽는다 -- 여기는 건너뛴다
            let r: Value = serde_json::from_str(l).map_err(|e| format!("장부 {}: {e}", ledger.display()))?;
            have.insert((r["tau"].to_string(), r["asset"].to_string()));
        }
    }
    let new: Vec<&Value> = rows.iter().filter(|r| !have.contains(&(r["tau"].to_string(), r["asset"].to_string()))).collect();
    if !new.is_empty() {
        if let Some(d) = ledger.parent() {
            std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
        }
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(ledger).map_err(|e| e.to_string())?;
        let s: String = new.iter().map(|r| rtbase::dumps_default_utf8(r) + "\n").collect();
        std::io::Write::write_all(&mut f, s.as_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(new.len())
}

fn opt(x: f64) -> Value {
    if x.is_nan() { Value::Null } else { Value::from(x) }
}

/// main(): 반환 = 종료코드(0 기록함·이미 있음 · 1 늦음·받기 실패·τ 행 없음 · 2 동결 해시 다름·지표 빠짐).
pub fn record(ledger: &Path, frozen: &Path, key: Option<&str>, now: f64, get: Get, sleep: Sleep) -> i32 {
    let st = stamp(now);
    let tau = decision_tau(now);
    let bytes = match std::fs::read(frozen) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{st} 동결 사양 {}: {e}", frozen.display());
            return 1;
        }
    };
    let sha: String = ring::digest::digest(&ring::digest::SHA256, &bytes).as_ref().iter().map(|b| format!("{b:02x}")).collect();
    if sha != FROZEN_SHA {
        eprintln!("{st} 동결 사양 해시 불일치 {} ≠ {} -- 기록 안 함", &sha[..12], &FROZEN_SHA[..12]);
        return 2;
    }
    if too_late(now, tau) {
        eprintln!("{st} τ {} 는 {LATE_DAYS}일 넘게 지났다 -- 사후 메움 금지, 기록 안 함", rtbase::date_ymd(tau));
        return 1;
    }
    let mut run = || -> Result<i32, String> {
        let fz: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let p = fetch_panel(get, sleep, key, &fz, now)?;
        let z = z_rows(&p, &fz, tau)?;
        let at: Vec<&ZRow> = z.iter().filter(|r| r.week == tau).collect();
        if at.is_empty() {
            eprintln!("{st} τ {} 행 없음 -- 기록 안 함", rtbase::date_ymd(tau));
            return Ok(1);
        }
        let mut short = vec![];
        for a in ASSETS {
            let r = at.iter().find(|r| r.asset == a).unwrap();
            for (m, n) in [("B4", r.n_b4), ("A", r.n_a)] {
                let want = selected(&fz, a, m)?.len() as i64;
                if n != want {
                    short.push(format!("('{a}', '{m}', {n}, {want})"));
                }
            }
        }
        if !short.is_empty() { // 지표가 빠진 채 평균하면 구성이 바뀐다
            eprintln!("{st} τ {} 지표 빠짐 [{}] -- 기록 안 함", rtbase::date_ymd(tau), short.join(", "));
            return Ok(2);
        }
        let mut last = Map::new();
        for (k, _) in &p.cols {
            if let Some(d) = p.last_valid(k)? {
                last.insert(k.clone(), Value::from(rtbase::date_ymd(d)));
            }
        }
        let secs = now.floor() as i64;
        let recorded = format!("{}T{}+00:00", rtbase::date_ymd(secs.div_euclid(86_400)), &stamp(now)[11..]);
        let mut at = at;
        at.sort_by_key(|r| r.asset); // groupby("asset") = BTC → ETH
        let rows: Vec<Value> = at.iter().map(|r| {
            let mut o = Map::new();
            o.insert("tau".into(), rtbase::date_ymd(tau).into());
            o.insert("recorded_utc".into(), recorded.clone().into());
            o.insert("asset".into(), r.asset.into());
            o.insert("z_b4".into(), opt(r.z_b4));
            o.insert("n_b4".into(), r.n_b4.into());
            o.insert("z_a".into(), opt(r.z_a));
            o.insert("n_a".into(), r.n_a.into());
            o.insert("z91".into(), opt(r.z91));
            o.insert("price_tau".into(), opt(r.price));
            o.insert("last_obs".into(), Value::Object(last.clone()));
            o.insert("frozen_sha256".into(), sha.clone().into());
            Value::Object(o)
        }).collect();
        let n = append(&rows, ledger)?;
        let ns = |k: &str| rows.iter().map(|r| r[k].to_string()).collect::<Vec<_>>().join(", ");
        println!("{st} τ {} 새 기록 {n}줄 (n_b4 [{}] · n_a [{}])", rtbase::date_ymd(tau), ns("n_b4"), ns("n_a")); // 값은 판정 전 안 찍는다
        Ok(0)
    };
    run().unwrap_or_else(|e| {
        eprintln!("{st} {}", crate::macro_daily::scrub(&e));
        1
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tau_and_late() {
        let t = |y: i64, m: i64, d: i64, h: i64| (rtbase::days_from_civil(y, m, d) * 86_400 + h * 3600) as f64 + 0.5 * 3600.0;
        let fri = rtbase::days_from_civil(2026, 10, 30);
        assert_eq!(decision_tau(t(2026, 10, 31, 1)), fri); // 토 → 그 전날 금
        assert_eq!(decision_tau(t(2026, 11, 1, 1)), fri); // 일 재시도 → 같은 금
        assert_eq!(decision_tau(t(2026, 10, 30, 23)), fri - 7); // 금 종가 전 → 지난주
        assert!(!too_late(t(2026, 11, 1, 1), fri) && too_late(t(2026, 11, 4, 1), fri));
    }

    #[test]
    fn ffill_limit_and_week_label() {
        let n = NAN;
        let f = ffill(&[n, 1.0, n, n, n, 2.0, n], 2);
        assert!(f[0].is_nan() && f[2] == 1.0 && f[3] == 1.0 && f[4].is_nan() && f[6] == 2.0);
        let fr = rtbase::days_from_civil(2026, 11, 27);
        assert_eq!((fri(fr - 6), fri(fr), fri(fr + 1)), (fr, fr, fr + 7)); // 토~금 = 그 금요일 칸
    }
}
