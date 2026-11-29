//! 매크로 예약 둘 파이썬 일치 시험. 정답지 = tools/gen_macro_fixture.py 가 원본 main() 을 가짜 requests·가짜 시계·지어낸 키로 돌린 것.
//!   macro_daily: 3회차(빈 DB · 다음 날 개정 · 키 없음)의 요청 열·종료코드 · macro_daily.sqlite 덤프(스키마 글자 · obs · runs -- 오류 글까지)
//!   macro_bias: 5장면(토 · 다시 토 · 늦은 수 · 지표 빠진 일 · 동결 해시 다름)의 요청 열·종료코드·장부 글자 + 모든 주 Z·z91·가격·NETLIQ 비트
//!   실행 파일: 127.0.0.1 가짜 FRED·재무부·DefiLlama·Yahoo·바이낸스(RTCOLLECT_TEST=1 -- 바깥 주소면 멈춘다) · 키 = 임시 폴더의 점-env(지어낸 키) · 키가 어디에도 안 찍히는지.
use rusqlite::{types::ValueRef, Connection};
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};
use std::io::{Read, Write};

fn fix() -> (Value, Value) {
    let inp = serde_json::from_str(include_str!("fixtures/macro_input.json")).unwrap();
    let gold = serde_json::from_str(include_str!("fixtures/macro_golden.json")).unwrap();
    (inp, gold)
}

fn tmp(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("rtcollect_macro_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// docs/prereg/macro_regime_bias_4w_frozen_20261028.json 의 사본(변이 시험 사본 폴더에도 있게) -- 해시는 record 가 FROZEN_SHA 와 대조한다.
fn frozen() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/macro_frozen.json")
}

fn dump(db: &std::path::Path) -> Value {
    let c = Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    let rows = |sql: &str| -> Vec<Value> {
        let mut st = c.prepare(sql).unwrap();
        let n = st.column_count();
        st.query_map([], |r| Ok(Value::Array((0..n).map(|j| match r.get_ref(j).unwrap() {
            ValueRef::Null => Value::Null,
            ValueRef::Integer(i) => Value::from(i),
            ValueRef::Real(f) => Value::from(rtcollect::py_float_repr(f)),
            ValueRef::Text(t) => Value::from(String::from_utf8_lossy(t).to_string()),
            ValueRef::Blob(_) => Value::Null,
        }).collect()))).unwrap().map(Result::unwrap).collect()
    };
    let mut out = serde_json::Map::new();
    out.insert("schema".into(), Value::Array(rows("SELECT sql FROM sqlite_master ORDER BY rowid").into_iter().map(|r| r[0].clone()).collect()));
    for t in ["obs", "runs"] {
        out.insert(t.into(), Value::Array(rows(&format!("SELECT * FROM {t} ORDER BY rowid"))));
    }
    Value::Object(out)
}

/// 원본이 찍은 오류 글 중 파이썬 예외 글을 그대로 못 맞추는 것(JSON 해석기·연결 오류 글) -- 예외 이름까지만 견준다.
fn status_eq(a: &Value, b: &Value) -> bool {
    let (Some(a), Some(b)) = (a.as_str(), b.as_str()) else { return a == b };
    let loose = |s: &str| s.starts_with("error:JSONDecodeError") || s.starts_with("error:ConnectionError");
    if loose(b) { a.split(':').take(2).eq(b.split(':').take(2)) } else { a == b }
}

#[test]
fn macro_daily_matches_python() {
    let (inp, gold) = fix();
    let key = inp["key"].as_str().unwrap();
    let d = tmp("daily");
    let db = d.join("macro_daily.sqlite");
    let t0 = inp["daily"]["t0"].as_f64().unwrap();
    for (i, g) in gold["daily"]["rounds"].as_array().unwrap().iter().enumerate() {
        let clock = Cell::new(t0 + i as f64 * 86_400.0);
        let (reqs, k) = (RefCell::new(vec![]), Cell::new(0usize));
        let resps = g["responses"].as_array().unwrap();
        let mut get = |u: &str, _ua: &str| -> Result<(u16, String, Vec<u8>), String> {
            reqs.borrow_mut().push(Value::from(u));
            clock.set(clock.get() + 0.25);
            let r = &resps[k.get()];
            k.set(k.get() + 1);
            if r == "conn" {
                return Err("fake connection refused".into());
            }
            Ok((r[0].as_u64().unwrap() as u16, r[1].as_str().unwrap().into(), r[2].as_str().unwrap().as_bytes().to_vec()))
        };
        let mut sleep = |s: f64| clock.set(clock.get() + s);
        let mut now = || clock.get();
        let rc = rtcollect::macro_daily::run(&db, if i == 2 { None } else { Some(key) }, &mut get, &mut now, &mut sleep).unwrap();
        assert_eq!(Value::from(reqs.borrow().clone()), g["requests"], "{}회차 요청 열", i + 1);
        assert_eq!(rc, g["rc"].as_i64().unwrap() as i32, "{}회차 종료코드", i + 1);
    }
    assert_eq!(json!(rtcollect::macro_daily::FRED_IDS), gold["daily"]["fred_ids"], "FRED 계열 목록(원본 sorted SOURCES ∪ 넷)");
    let (got, want) = (dump(&db), &gold["daily"]["db"]);
    assert_eq!(got["schema"], want["schema"], "스키마 글자");
    assert_eq!(got["obs"], want["obs"], "obs 행(값 repr · first_seen · backfill)");
    let (gr, wr) = (got["runs"].as_array().unwrap(), want["runs"].as_array().unwrap());
    assert_eq!(gr.len(), wr.len(), "runs 행 수");
    for (a, b) in gr.iter().zip(wr) {
        assert!(a[0] == b[0] && a[1] == b[1] && status_eq(&a[2], &b[2]) && a[3] == b[3], "runs 다름: Rust {a} · 파이썬 {b}");
    }
    eprintln!("macro_daily 일치: obs {}행 · runs {}행 · 요청 {}", want["obs"].as_array().unwrap().len(), wr.len(),
              gold["daily"]["rounds"].as_array().unwrap().iter().map(|r| r["requests"].as_array().unwrap().len()).sum::<usize>());
    let _ = std::fs::remove_dir_all(&d);
}

fn qs(u: &str) -> std::collections::HashMap<String, String> {
    u.split_once('?').map_or("", |x| x.1).split('&').filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn iso(d: i64) -> String {
    rtcollect::macro_daily::iso(d)
}

/// gen_macro_fixture.bias_route 그대로: FRED(series_id · observation_start 뒤 · 빠진 장면이면 short_sid 를 short_end 까지) · Yahoo ^KS11 · 바이낸스 klines(startTime·limit).
fn bias_route(inp: &Value, short: bool, u: &str) -> (u16, String) {
    let q = qs(u);
    let b = &inp["bias"];
    if u.contains("api.stlouisfed.org") || u.contains("/fred/series/observations") {
        let sid = &q["series_id"];
        let lo = rtcollect::macro_daily::day_of(&q["observation_start"]).unwrap();
        let obs: Vec<Value> = b["fred"][sid].as_array().unwrap().iter().filter(|x| {
            let d = x[0].as_i64().unwrap();
            d >= lo && !(short && sid == b["short_sid"].as_str().unwrap() && d > b["short_end"].as_i64().unwrap())
        }).map(|x| json!({"date": iso(x[0].as_i64().unwrap()), "value": x[1]})).collect();
        return (200, json!({"observations": obs}).to_string());
    }
    if u.contains("/v8/finance/chart/") {
        let k = b["kospi"].as_array().unwrap();
        let ts: Vec<&Value> = k.iter().map(|x| &x[0]).collect();
        let cl: Vec<&Value> = k.iter().map(|x| &x[1]).collect();
        return (200, json!({"chart": {"result": [{"meta": {"symbol": "^KS11"}, "timestamp": ts, "indicators": {"quote": [{"close": cl}]}}], "error": null}}).to_string());
    }
    if u.contains("/api/v3/klines") {
        let (st, lim): (i64, usize) = (q["startTime"].parse().unwrap(), q["limit"].parse().unwrap());
        let k: Vec<Value> = b["coins"][&q["symbol"]].as_array().unwrap().iter().map(|x| x[0].as_i64().unwrap() * 86_400_000).zip(b["coins"][&q["symbol"]].as_array().unwrap())
            .filter(|(o, _)| *o >= st).take(lim).map(|(o, x)| json!([o, "1", "1", "1", x[1], "1", o + 86_399_999])).collect();
        return (200, Value::from(k).to_string());
    }
    (404, String::new())
}

fn hex(x: f64) -> Value {
    if x.is_nan() {
        return Value::Null;
    }
    // 파이썬 float.hex() 꼴
    if x == 0.0 {
        return Value::from(if x.is_sign_negative() { "-0x0.0p+0" } else { "0x0.0p+0" });
    }
    let b = x.to_bits();
    let (neg, e, m) = (b >> 63 == 1, ((b >> 52) & 0x7ff) as i64, b & ((1u64 << 52) - 1));
    let (lead, exp) = if e == 0 { (0, -1022) } else { (1, e - 1023) };
    let ms = format!("{m:013x}");
    Value::from(format!("{}0x{lead}.{ms}p{}{}", if neg { "-" } else { "" }, if exp >= 0 { "+" } else { "" }, exp))
}

#[test]
fn macro_bias_matches_python() {
    let (inp, gold) = fix();
    let key = inp["key"].as_str().unwrap();
    let d = tmp("bias");
    let ledger = d.join("macro_bias_forward.jsonl");
    let bad = d.join("frozen_bad.json");
    std::fs::write(&bad, [std::fs::read(frozen()).unwrap(), b"\n".to_vec()].concat()).unwrap();
    for s in gold["bias"]["scenarios"].as_array().unwrap() {
        let reqs = RefCell::new(vec![]);
        let short = s["short"].as_bool().unwrap();
        let mut get = |u: &str, ua: &str| -> Result<(u16, String, Vec<u8>), String> {
            reqs.borrow_mut().push(json!([u, if u.contains("finance.yahoo.com") { ua } else { "" }]));
            let (st, body) = bias_route(&inp, short, u);
            Ok((st, "OK".into(), body.into_bytes()))
        };
        let mut sleep = |_s: f64| {};
        let fz = if s["bad_sha"].as_bool().unwrap() { bad.clone() } else { frozen() };
        let rc = rtcollect::macro_bias::record(&ledger, &fz, Some(key), s["now"].as_f64().unwrap(), &mut get, &mut sleep);
        let name = s["name"].as_str().unwrap();
        assert_eq!(rc, s["rc"].as_i64().unwrap() as i32, "{name} 종료코드");
        let want_reqs: Vec<Value> = s["requests"].as_array().unwrap().iter().map(|r| json!([r[0], r[1]])).collect();
        assert_eq!(Value::from(reqs.borrow().clone()), Value::from(want_reqs), "{name} 요청 열(Yahoo 는 UA 까지)");
        assert_eq!(std::fs::read_to_string(&ledger).unwrap_or_default(), s["ledger"].as_str().unwrap(), "{name} 장부 글자");
    }
    // 모든 주: 굴림 sd(104주·730일) · 짝 합 평균 · z91 · 표본기 · NETLIQ 비트
    let fz: Value = serde_json::from_slice(&std::fs::read(frozen()).unwrap()).unwrap();
    let now = gold["bias"]["scenarios"][0]["now"].as_f64().unwrap();
    let mut get = |u: &str, _ua: &str| -> Result<(u16, String, Vec<u8>), String> { let (st, b) = bias_route(&inp, false, u); Ok((st, "OK".into(), b.into_bytes())) };
    let p = rtcollect::macro_bias::fetch_panel(&mut get, &mut |_| {}, Some(key), &fz, now).unwrap();
    let z = rtcollect::macro_bias::z_rows(&p, &fz, rtcollect::macro_bias::decision_tau(now)).unwrap();
    let got: Vec<Value> = z.iter().map(|r| json!([iso(r.week), r.asset, hex(r.z_b4), r.n_b4, hex(r.z_a), r.n_a, hex(r.z91), hex(r.price)])).collect();
    let want = gold["bias"]["z_all"].as_array().unwrap();
    assert_eq!(got.len(), want.len(), "주 수");
    let bad_rows: Vec<String> = got.iter().zip(want).filter(|(a, b)| a != b).take(5).map(|(a, b)| format!("Rust {a}\n파이썬 {b}")).collect();
    assert!(bad_rows.is_empty(), "Z 비트 다름(처음 5줄):\n{}", bad_rows.join("\n"));
    let nl = &p.cols.iter().find(|c| c.0 == "NETLIQ").unwrap().1;
    let got_nl: Vec<Value> = p.idx.iter().zip(nl).filter(|x| !x.1.is_nan()).map(|(&d, &v)| json!([iso(d), hex(v)])).collect();
    assert_eq!(Value::from(got_nl), gold["bias"]["netliq"], "NETLIQ 비트");
    let nz = want.iter().filter(|r| !r[2].is_null()).count();
    eprintln!("macro_bias 일치: 장면 {} · 주×자산 {}줄(z_b4 값 있는 {nz}) · NETLIQ {}", gold["bias"]["scenarios"].as_array().unwrap().len(), want.len(),
              gold["bias"]["netliq"].as_array().unwrap().len());
    let _ = std::fs::remove_dir_all(&d);
}

/// 127.0.0.1 가짜 서버(경로+쿼리 → 응답 함수). 본 요청(경로+쿼리)을 모은다.
fn serve(route: impl Fn(&str) -> (u16, String) + Send + 'static) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", l.local_addr().unwrap());
    let seen = std::sync::Arc::new(std::sync::Mutex::new(vec![]));
    let s2 = seen.clone();
    std::thread::spawn(move || {
        for c in l.incoming() {
            let mut c = c.unwrap();
            let mut buf = vec![0u8; 8192];
            let n = c.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let path = req.split(' ').nth(1).unwrap_or("").to_string();
            s2.lock().unwrap().push(path.clone());
            let (st, body) = route(&path);
            let _ = write!(c, "HTTP/1.1 {st} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        }
    });
    (base, seen)
}

#[test]
fn macro_binaries_against_fake_http() {
    let (inp, gold) = fix();
    let secret = "sekrit_FAKE_key_0042";
    let inp2 = inp.clone();
    let (base, seen) = serve(move |p| {
        if p.starts_with("/fred/") {
            if p.contains("observation_start=2022-06-01") {
                return bias_route(&inp2, false, p);
            }
            if p.contains("series_id=DFF") {
                return (500, String::new()); // 오류 글에 URL(= 키) 이 들어가는 길
            }
            return (200, json!({"observations": [{"date": "2026-11-20", "value": "1.5"}, {"date": "2026-11-27", "value": "."}]}).to_string());
        }
        if p.starts_with("/services/api/fiscal_service/") {
            return (200, json!({"data": [{"record_date": "2026-11-20", "account_type": "Treasury General Account (TGA) Closing Balance", "open_today_bal": "900000"}], "meta": {"total-pages": 1}}).to_string());
        }
        if p.starts_with("/stablecoincharts/") {
            return (200, json!([{"date": "1795000000", "totalCirculatingUSD": {"peggedUSD": 3.0e11}}]).to_string());
        }
        bias_route(&inp2, false, p)
    });
    let d = tmp("bin");
    std::fs::write(d.join(".env"), format!("OTHER=x\nFRED_API_KEY={secret}\n")).unwrap(); // 지어낸 키 -- 실행 파일이 지금 폴더의 점-env 에서 읽는다
    let run = |kind: &str, extra: &[(&str, String)]| {
        let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_rtcollect"));
        c.current_dir(&d).env_remove("FRED_API_KEY").env("RTCOLLECT_KIND", kind).env("RTCOLLECT_TEST", "1");
        for v in ["RTCOLLECT_FRED_BASE", "RTCOLLECT_DTS_BASE", "RTCOLLECT_LLAMA_BASE", "RTCOLLECT_YAHOO_BASE", "RTCOLLECT_BINANCE_SPOT_BASE"] {
            c.env(v, &base);
        }
        c.env("MACRO_DAILY_DB", d.join("md.sqlite")).env("MACRO_BIAS_OUT", d.join("mb.jsonl")).env("MACRO_BIAS_FROZEN", frozen()).env("RTCOLLECT_BAN_FILE", d.join("ban"));
        for (k, v) in extra {
            c.env(k, v);
        }
        c.output().unwrap()
    };
    let o = run("macro_daily", &[]);
    let log = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
    assert_eq!(o.status.code(), Some(0), "{log}");
    assert!(log.contains("api_key=***") && !log.contains(secret), "로그에 키: {log}");
    let con = Connection::open(d.join("md.sqlite")).unwrap();
    let st: Vec<String> = con.prepare("SELECT status FROM runs").unwrap().query_map([], |r| r.get(0)).unwrap().map(Result::unwrap).collect();
    assert_eq!(st.len(), 21 + 3);
    assert!(st.iter().all(|s| !s.contains(secret)) && st.iter().any(|s| s.contains("500 Server Error") && s.contains("api_key=***")), "{st:?}");
    let n_tga: i64 = con.query_row("SELECT count(*) FROM obs WHERE series='DTS_TGA'", [], |r| r.get(0)).unwrap();
    assert_eq!(n_tga, 1);
    {
        let s = seen.lock().unwrap();
        assert!(s.iter().filter(|p| p.starts_with("/fred/")).all(|p| p.contains(&format!("api_key={secret}"))), "점-env 의 키로 불렀다");
        assert_eq!(s.iter().filter(|p| p.contains("series_id=DFF")).count(), 3, "5xx = 3번까지");
    }
    // 편향 기록기: REST 꺼짐 → 아무것도 안 부름 · 켬 → 정답지 «토» 장부와 같은 글자
    let n0 = seen.lock().unwrap().len();
    let s0 = &gold["bias"]["scenarios"][0];
    let off = run("macro_bias", &[("RTCOLLECT_NOW", s0["now"].to_string())]);
    assert_eq!((off.status.code(), seen.lock().unwrap().len()), (Some(0), n0), "REST 꺼짐");
    let on = run("macro_bias", &[("RTCOLLECT_NOW", s0["now"].to_string()), ("RTCOLLECT_REST", "1".into())]);
    let log = format!("{}{}", String::from_utf8_lossy(&on.stdout), String::from_utf8_lossy(&on.stderr));
    assert_eq!(on.status.code(), Some(0), "{log}");
    assert!(!log.contains(secret));
    assert_eq!(std::fs::read_to_string(d.join("mb.jsonl")).unwrap(), s0["ledger"].as_str().unwrap(), "실행 파일 장부 = 정답지");
    std::fs::write(d.join("ban"), format!("{}", rtcollect::rest::wall_s() + 600.0)).unwrap();
    let banned = run("macro_bias", &[("RTCOLLECT_NOW", s0["now"].to_string()), ("RTCOLLECT_REST", "1".into())]);
    assert_eq!(banned.status.code(), Some(1), "밴 파일이 살아 있으면 바이낸스를 안 부르고 실패");
    let py = run("macro_bias", &[("MACRO_BIAS_OUT", "data/live/macro_bias_forward.jsonl".into())]);
    assert_eq!(py.status.code(), Some(2), "파이썬 장부 자리는 TAKEOVER 없이 거부");
    let bad = run("macro_daily", &[("RTCOLLECT_FRED_BASE", "https://api.stlouisfed.org".into())]);
    assert!(!bad.status.success() && String::from_utf8_lossy(&bad.stderr).contains("127.0.0.1 만"), "바깥 주소면 멈춘다");
    let _ = std::fs::remove_dir_all(&d);
}
