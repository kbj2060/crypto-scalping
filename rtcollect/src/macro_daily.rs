//! 매크로 일·주 수집기 = scripts/live_macro_daily_collector_20261028.py(cron 매시) -- FRED 계열 · 재무부 DTS TGA · DefiLlama 스테이블코인 · 순유동성.
//!   obs(series, date, value, first_seen, backfill): (series, date) 의 값이 바뀔 때만 새 행(append-only · 그 계열 첫 저장 = backfill 1) · runs = 원천 호출 한 번.
//!   FRED 계열 목록·호출(재시도 3번)·netliq 식 = dashboard/macro_trend.py(SOURCES · fetch_fred · netliq) -- macro_bias 도 fetch_fred 를 같이 쓴다.
//!   🔴키 = FRED_API_KEY(부르는 쪽이 준다 -- main.rs fred_key) · 오류 글의 `api_key=` 는 `***` 로 지운다(원본 run_source 와 같은 식).
//!   ponytail: 원본 `dt.date.today()`·찍는 시각은 서버 지역 시각 -- 여기는 UTC(400일·30일 창 시작이 자정 근처 몇 시간 하루 어긋날 수 있다).
use crate::cboe_summary::civil;
use crate::cron::Get;
use rusqlite::{params, Connection};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

pub const FRED_API: &str = "https://api.stlouisfed.org/fred/series/observations";
pub const DTS_URL: &str = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance";
pub const LLAMA_URL: &str = "https://stablecoins.llama.fi/stablecoincharts/all";
/// 원본은 requests 기본 UA(python-requests/…).
pub const UA: &str = "rtcollect-macro";
/// sorted(macro_trend.SOURCES 의 fred:ID ∪ WALCL·WTREGEN·RRPONTSYD·DGS2). ponytail: SOURCES 에 FRED 계열을 더하면 여기도(정답지가 원본 목록과 대조한다).
pub const FRED_IDS: [&str; 21] = ["BAA10Y", "BAMLH0A0HYM2", "DCOILBRENTEU", "DEXCHUS", "DEXJPUS", "DEXKOUS", "DEXUSEU", "DFF", "DGS10", "DGS2",
    "DTWEXBGS", "NASDAQ100", "RRPONTSYD", "SP500", "STLFSI4", "T10YIE", "THREEFYTP10", "VIXCLS", "WALCL", "WRESBAL", "WTREGEN"];
const FRED_WINDOW_D: i64 = 400;
const DTS_WINDOW_D: i64 = 30;
pub const DDL: [&str; 3] = [
    "CREATE TABLE IF NOT EXISTS obs(series TEXT NOT NULL, date TEXT NOT NULL, value REAL NOT NULL, first_seen INTEGER NOT NULL, backfill INTEGER NOT NULL, PRIMARY KEY(series, date, first_seen))",
    "CREATE TABLE IF NOT EXISTS runs(ts_ms INTEGER NOT NULL, source TEXT NOT NULL, status TEXT NOT NULL, n_new INTEGER)",
    "CREATE VIEW IF NOT EXISTS obs_latest AS SELECT series, date, value, first_seen, backfill FROM obs o WHERE first_seen = (SELECT max(first_seen) FROM obs WHERE series = o.series AND date = o.date)",
];
/// DTS 항목 이름 → 마감 잔고 열(이름이 두 번 바뀌었다 -- 원본 머리 설명).
const TGA_COL: [(&str, &str); 3] = [("Federal Reserve Account", "close_today_bal"), ("Treasury General Account (TGA)", "close_today_bal"),
    ("Treasury General Account (TGA) Closing Balance", "open_today_bal")];

pub type Sleep<'a> = &'a mut dyn FnMut(f64);
/// (일 번호 = 1970-01-01 부터 날 수, 값) -- 날짜 차례.
pub type Series = Vec<(i64, f64)>;

pub fn iso(day: i64) -> String {
    let (y, m, d) = civil(day);
    format!("{y:04}-{m:02}-{d:02}")
}

/// 'YYYY-MM-DD' → 일 번호(그 밖 꼴은 None -- 원본 pd.to_datetime 의 ValueError).
pub fn day_of(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let (y, m, d) = (s[..4].parse().ok()?, s[5..7].parse().ok()?, s[8..].parse().ok()?);
    (1..=12).contains(&m).then_some(())?;
    (1..=31).contains(&d).then(|| crate::cboe_summary::days_from_civil(y, m, d))
}

/// time.strftime('%F %T') 꼴(UTC).
pub fn stamp(t: f64) -> String {
    let s = t.floor() as i64;
    let r = s.rem_euclid(86_400);
    format!("{} {:02}:{:02}:{:02}", iso(s.div_euclid(86_400)), r / 3600, r / 60 % 60, r % 60)
}

/// 오류 글에서 키를 지운다(원본 `re.sub(r"api_key=[^&\s]+", "api_key=***", …)`).
pub fn scrub(e: &str) -> String {
    regex::Regex::new(r"api_key=[^&\s]+").unwrap().replace_all(e, "api_key=***").into_owned()
}

/// python-dotenv 의 한 줄 읽기: `[export ]NAME=값` · 따옴표 안 값 · 따옴표 없으면 ` #` 뒤 주석을 뗀다 · 여러 번이면 마지막.
pub fn dotenv_value(txt: &str, name: &str) -> Option<String> {
    let mut out = None;
    for l in txt.lines() {
        let l = l.trim();
        let l = l.strip_prefix("export ").map_or(l, str::trim_start);
        let Some((k, v)) = l.split_once('=') else { continue };
        if k.trim() != name {
            continue;
        }
        let v = v.trim();
        let v = match v.chars().next() {
            Some(q @ ('"' | '\'')) => v[1..].split_once(q).map_or(v, |(a, _)| a),
            _ => v.split_once(" #").map_or(v, |(a, _)| a).trim_end(),
        };
        out = Some(v.to_string());
    }
    out
}

/// requests raise_for_status 의 글.
fn http_error(st: u16, reason: &str, url: &str) -> String {
    format!("HTTPError: {st} {} Error: {reason} for url: {url}", if st < 500 { "Client" } else { "Server" })
}

/// GET → raise_for_status → .json() (재시도 없음 -- DTS·DefiLlama·바이낸스·Yahoo). 바이낸스·Yahoo 는 원본이 상태를 안 본다(check = false).
pub(crate) fn get_json(get: Get, url: &str, ua: &str, check: bool) -> Result<Value, String> {
    let (st, reason, body) = get(url, ua).map_err(|e| format!("ConnectionError: {e}"))?;
    if check && (400..600).contains(&st) {
        return Err(http_error(st, &reason, url));
    }
    serde_json::from_slice(&body).map_err(|e| format!("JSONDecodeError: {e}"))
}

/// 파이썬 float(x) -- 문자열(앞뒤 공백 허용)·수.
pub(crate) fn py_f(v: &Value) -> Result<f64, String> {
    match v {
        Value::Number(n) => n.as_f64().ok_or_else(|| "ValueError".into()),
        Value::String(s) => s.trim().parse().map_err(|_| format!("ValueError: could not convert string to float: '{s}'")),
        Value::Bool(b) => Ok(*b as i64 as f64),
        _ => Err("TypeError: float() argument must be a string or a real number".into()),
    }
}

fn key_err(k: &str) -> String {
    format!("KeyError: '{k}'")
}

/// macro_trend.parse_fred_json: «.»·빈 값은 버리고 날짜 차례로.
fn parse_fred(j: &Value) -> Result<Series, String> {
    let ob = j.get("observations").and_then(Value::as_array).ok_or_else(|| key_err("observations"))?;
    let mut out = vec![];
    for o in ob {
        let v = o.get("value").ok_or_else(|| key_err("value"))?;
        if matches!(v.as_str(), Some("." | "")) {
            continue;
        }
        let v = py_f(v)?;
        let d = o.get("date").and_then(Value::as_str).ok_or_else(|| key_err("date"))?;
        out.push((day_of(d).ok_or_else(|| format!("ValueError: date {d:?}"))?, v));
    }
    out.sort_by_key(|x| x.0);
    Ok(out)
}

/// 퍼센트 인코딩(영숫자·`-._~` 그대로 -- urlencode 와 같다 · 공백만 다르다: 키에는 없다).
fn enc(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-._~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// macro_trend.fetch_fred(sid, start): 키 없으면 RuntimeError · 3번까지(연결 오류·5xx·429·JSON 깨짐은 2·4초 쉬고 다시 · 그 밖 4xx 는 바로 실패).
pub fn fetch_fred(get: Get, sleep: Sleep, key: Option<&str>, sid: &str, start: Option<&str>) -> Result<Series, String> {
    let key = key.filter(|k| !k.is_empty()).ok_or("RuntimeError: FRED_API_KEY 없음")?;
    let url = format!("{FRED_API}?series_id={}&api_key={}&file_type=json{}", enc(sid), enc(key), start.map(|s| format!("&observation_start={s}")).unwrap_or_default());
    for i in 0..3 {
        let e = match get(&url, UA) {
            Err(e) => format!("ConnectionError: {e}"),
            Ok((st, reason, _)) if (400..600).contains(&st) => {
                let e = http_error(st, &reason, &url);
                if st < 500 && st != 429 {
                    return Err(e); // 잘못된 키·계열은 다시 해도 같다
                }
                e
            }
            Ok((_, _, body)) => match serde_json::from_slice::<Value>(&body) {
                Ok(j) => return parse_fred(&j),
                Err(e) => format!("JSONDecodeError: {e}"),
            },
        };
        if i == 2 {
            return Err(e);
        }
        sleep(2.0 * (i + 1) as f64);
    }
    unreachable!()
}

/// tga_series: 항목 이름에 맞는 열 · 빈 값·"null" 버림 · 같은 날짜는 마지막.
fn tga_series(rows: &[Value]) -> Result<Series, String> {
    let mut out = BTreeMap::new();
    for r in rows {
        let Some(col) = r.get("account_type").and_then(Value::as_str).and_then(|a| TGA_COL.iter().find(|x| x.0 == a)).map(|x| x.1) else { continue };
        let v = match r.get(col) {
            None | Some(Value::Null) => continue,
            Some(Value::String(s)) if s.is_empty() || s == "null" => continue,
            Some(v) => py_f(v)?,
        };
        let d = r.get("record_date").and_then(Value::as_str).ok_or_else(|| key_err("record_date"))?;
        out.insert(d.to_string(), v);
    }
    out.into_iter().map(|(d, v)| day_of(&d).map(|x| (x, v)).ok_or_else(|| format!("ValueError: date {d:?}"))).collect()
}

/// fetch_tga(start): 쪽마다 page[size]=10000 · total-pages 까지.
fn fetch_tga(get: Get, start: Option<&str>) -> Result<Series, String> {
    let (mut rows, mut page) = (vec![], 1);
    loop {
        let url = format!("{DTS_URL}?fields=record_date%2Caccount_type%2Copen_today_bal%2Cclose_today_bal&sort=record_date&page%5Bsize%5D=10000&page%5Bnumber%5D={page}{}",
                          start.map(|s| format!("&filter=record_date%3Agte%3A{s}")).unwrap_or_default());
        let js = get_json(get, &url, UA, true)?;
        rows.extend(js.get("data").and_then(Value::as_array).ok_or_else(|| key_err("data"))?.iter().cloned());
        let tp = js.get("meta").and_then(|m| m.get("total-pages")).and_then(Value::as_i64).ok_or_else(|| key_err("total-pages"))?;
        if page >= tp {
            return tga_series(&rows);
        }
        page += 1;
    }
}

/// 파이썬 참·거짓(bool(x)).
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// macro_trend.fetch_stables: (totalCirculatingUSD or totalCirculating or {}).peggedUSD 가 참인 날만 · 날짜 = 그날 0시.
pub fn fetch_stables(get: Get) -> Result<Series, String> {
    let js = get_json(get, LLAMA_URL, UA, true)?;
    let mut out = vec![];
    for x in js.as_array().ok_or("TypeError: list")? {
        let o = ["totalCirculatingUSD", "totalCirculating"].iter().find_map(|k| x.get(*k).filter(|v| truthy(v)));
        let tot = match o {
            None => None,
            Some(Value::Object(m)) => m.get("peggedUSD"),
            Some(_) => return Err("AttributeError: 'get'".into()),
        };
        let Some(tot) = tot.filter(|v| truthy(v)) else { continue };
        let d = match x.get("date").ok_or_else(|| key_err("date"))? {
            Value::String(s) => s.trim().parse::<i64>().map_err(|_| format!("ValueError: int {s:?}"))?,
            Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)).ok_or("ValueError: int")?,
            _ => return Err("TypeError: int".into()),
        };
        out.push((d.div_euclid(86_400), py_f(tot)?));
    }
    out.sort_by_key(|x| x.0); // ponytail: 원본 sort_index 는 안정 정렬이 아니다 -- 같은 날 두 값(원천에 없다)이면 순서가 다를 수 있다
    Ok(out)
}

/// macro_trend.netliq: WALCL[백만$] − WTREGEN(같은 날짜) − RRP[십억$](달력 일 ffill 5일 · 없으면 0)×1000 -- WTREGEN 없는 날은 뺀다.
pub fn netliq(walcl: &[(i64, f64)], tga: &[(i64, f64)], rrp: &[(i64, f64)]) -> Series {
    let t: HashMap<i64, f64> = tga.iter().copied().collect();
    walcl.iter().filter_map(|&(d, a)| {
        let tv = *t.get(&d)?;
        let i = rrp.partition_point(|x| x.0 <= d);
        let r = if i > 0 && d - rrp[i - 1].0 <= 5 { rrp[i - 1].1 } else { 0.0 };
        let nl = a - tv - r * 1000.0;
        (!nl.is_nan()).then_some((d, nl))
    }).collect()
}

fn latest(con: &Connection, series: &str) -> rusqlite::Result<HashMap<String, f64>> {
    con.prepare_cached("SELECT date, value FROM obs_latest WHERE series = ?")?.query_map([series], |r| Ok((r.get(0)?, r.get(1)?)))?.collect()
}

fn latest_series(con: &Connection, series: &str) -> rusqlite::Result<Series> {
    let mut v: Series = latest(con, series)?.into_iter().filter_map(|(d, x)| day_of(&d).map(|d| (d, x))).collect();
    v.sort_by_key(|x| x.0);
    Ok(v)
}

/// math.isclose(a, b, rel_tol=1e-12, abs_tol=0.0)
fn isclose(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
}

/// merge: (series, date) 의 마지막 값과 다를 때만 새 행 · 그 계열 첫 저장이면 backfill=1. 반환 = 새 행 수.
pub fn merge(con: &Connection, series: &str, s: &[(i64, f64)], now: i64) -> rusqlite::Result<usize> {
    let prev = latest(con, series)?;
    let bf = prev.is_empty() as i64;
    let mut st = con.prepare_cached("INSERT OR IGNORE INTO obs VALUES(?,?,?,?,?)")?;
    let mut n = 0;
    for &(d, v) in s {
        let d = iso(d);
        if v.is_finite() && prev.get(&d).is_none_or(|&p| !isclose(p, v)) {
            st.execute(params![series, d, v, now, bf])?;
            n += 1;
        }
    }
    Ok(n)
}

fn db(e: rusqlite::Error) -> String {
    format!("OperationalError: {e}")
}

/// run_source: 원천 하나(BEGIN · 새 행 · runs ok · COMMIT) -- 실패하면 ROLLBACK 뒤 runs 에 오류 글(키 지움 · 200자). 다른 원천은 계속.
fn run_source(con: &Connection, source: &str, now: &mut dyn FnMut() -> f64, f: impl FnOnce(i64) -> Result<usize, String>) -> rusqlite::Result<bool> {
    let t0 = now() as i64;
    con.execute_batch("BEGIN")?;
    let r = f(t0).and_then(|n| {
        con.execute("INSERT INTO runs VALUES(?,?,?,?)", params![(now() * 1000.0) as i64, source, "ok", n as i64]).map_err(db)?;
        con.execute_batch("COMMIT").map_err(db)?;
        Ok(n)
    });
    match r {
        Ok(n) => {
            if n > 0 {
                println!("{} {source} 새 값 {n}행", stamp(now()));
            }
            Ok(true)
        }
        Err(e) => {
            let _ = con.execute_batch("ROLLBACK");
            let msg: String = scrub(&format!("error:{e}")).chars().take(200).collect();
            con.execute("INSERT INTO runs VALUES(?,?,?,?)", params![(now() * 1000.0) as i64, source, msg, 0])?;
            eprintln!("{} {source} {msg}", stamp(now()));
            Ok(false)
        }
    }
}

/// main(): FRED 계열마다 → dts → llama → netliq. 반환 = 종료코드(하나라도 ok 면 0).
pub fn run(db_path: &Path, key: Option<&str>, get: Get, now: &mut dyn FnMut() -> f64, sleep: Sleep) -> rusqlite::Result<i32> {
    let today = (now() / 86_400.0).floor() as i64;
    let con = crate::store::open_hot(db_path, &DDL)?;
    let mut ok = 0;
    for sid in FRED_IDS {
        ok += run_source(&con, "fred", now, |t0| {
            let start = (!latest(&con, sid).map_err(db)?.is_empty()).then(|| iso(today - FRED_WINDOW_D));
            merge(&con, sid, &fetch_fred(get, sleep, key, sid, start.as_deref())?, t0).map_err(db)
        })? as i32;
    }
    ok += run_source(&con, "dts", now, |t0| {
        let start = (!latest(&con, "DTS_TGA").map_err(db)?.is_empty()).then(|| iso(today - DTS_WINDOW_D));
        merge(&con, "DTS_TGA", &fetch_tga(get, start.as_deref())?, t0).map_err(db)
    })? as i32;
    ok += run_source(&con, "llama", now, |t0| merge(&con, "STABLES_LLAMA", &fetch_stables(get)?, t0).map_err(db))? as i32;
    ok += run_source(&con, "netliq", now, |t0| {
        let [w, t, r] = ["WALCL", "WTREGEN", "RRPONTSYD"].map(|k| latest_series(&con, k));
        let (w, t, r) = (w.map_err(db)?, t.map_err(db)?, r.map_err(db)?);
        if w.is_empty() || t.is_empty() || r.is_empty() {
            return Ok(0);
        }
        merge(&con, "NETLIQ", &netliq(&w, &t, &r), t0).map_err(db)
    })? as i32;
    Ok(if ok > 0 { 0 } else { 1 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dotenv_and_scrub() {
        let t = "# c\nOTHER=1\nexport FRED_API_KEY = 'ab c' \nX=2\n";
        assert_eq!(dotenv_value(t, "FRED_API_KEY").as_deref(), Some("ab c"));
        assert_eq!(dotenv_value("FRED_API_KEY=abc # note\n", "FRED_API_KEY").as_deref(), Some("abc"));
        assert_eq!(dotenv_value("FRED_API_KEY=a\nFRED_API_KEY=\"b\"\n", "FRED_API_KEY").as_deref(), Some("b"));
        assert_eq!(dotenv_value("FRED_API_KEYX=a\n", "FRED_API_KEY"), None);
        assert_eq!(scrub("u?series_id=X&api_key=SECRET&file_type=json api_key=S2"), "u?series_id=X&api_key=***&file_type=json api_key=***");
    }

    #[test]
    fn netliq_rrp_ffill_limit() {
        // RRP 마지막 값이 5일 전이면 쓰고 6일 전이면 0 · WTREGEN 없는 날은 뺀다
        let nl = netliq(&[(10, 100.0), (16, 100.0), (20, 100.0)], &[(10, 1.0), (16, 1.0)], &[(5, 0.01), (10, 0.02)]);
        assert_eq!(nl, vec![(10, 100.0 - 1.0 - 0.02 * 1000.0), (16, 99.0)]);
    }
}
