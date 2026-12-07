//! 셋째 조각(2026-11-21): 저장소 + 계산(요청 때 REST 없음) 묶음 중 옮긴 것 -- /api/session-alerts · /api/liquidation-5m-signal.
//! 원본 위치는 함수마다. 캐시는 swr.rs(원본 swr_cached 와 같은 ttl·max_stale).

use std::path::PathBuf;
use std::sync::Arc;

use serde_json::{json, Map, Value};

use crate::api::{coin_asset, iso_parse, macro_calendar_payload, now_us, or500};
use crate::py::{self, err, f, item, PyErr, R, V};
use crate::{Config, Handler, Req, Resp};

pub fn routes(p: &str) -> Vec<(&'static str, Handler)> {
    match p {
        "/api/session-alerts" => vec![("GET", session_alerts)],
        "/api/liquidation-5m-signal" => vec![("GET", liquidation_5m_signal)],
        "/api/flow/heatmap" => vec![("GET", flow_heatmap)],
        "/api/footprint-daily" => vec![("GET", fp_daily)],
        "/api/footprint-daily/cells" => vec![("GET", fp_daily_cells)],
        "/api/footprint-4h" => vec![("GET", fp_4h)],
        "/api/footprint-4h/cells" => vec![("GET", fp_4h_cells)],
        "/api/footprint-daily/heat" => vec![("GET", fp_daily_heat)],
        "/api/footprint-4h/heat" => vec![("GET", fp_4h_heat)],
        "/api/footprint-daily/xcvd" => vec![("GET", fp_xcvd)],
        _ => Vec::new(),
    }
}

/// 원본 load_macro_calendar(server.py:3491): swr_cached("macro_calendar", 6h, …, max_stale=600) -- /api/macro-calendar 와 같은 캐시
pub fn macro_calendar_cached(cfg: &Config) -> R<V> {
    let c = cfg.clone();
    cfg.swr.get("macro_calendar", 6.0 * 3600.0, 600.0, Arc::new(move || macro_calendar_payload(&c.live_dir().join("macro_calendar_state.json"), (c.now)())))
}

/// scripts/live_macro_calendar_20260826.py:633 compute_macro_event_alert(창 ±30분 · importance=high 만)
fn macro_event_alert(events: &V, now: f64) -> R<V> {
    let Value::Array(es) = events else { return err("TypeError", "events") };
    let mut active = Vec::new();
    for e in es {
        if py::get(e, "importance")? != Some(&json!("high")) {
            continue;
        }
        let t = match item(e, "time_utc") {
            Ok(Value::String(s)) => s.clone(),
            Ok(v) => return err("TypeError", format!("fromisoformat: argument must be str, not {}", py::type_name(v))),
            Err(_) => continue, // KeyError
        };
        let Some((us, aware)) = iso_parse(&t) else { continue }; // ValueError
        if !aware {
            return err("TypeError", "can't subtract offset-naive and offset-aware datetimes");
        }
        let minutes = (now_us(now) - us) as f64 / 1e6 / 60.0;
        if (-30.0..=30.0).contains(&minutes) {
            active.push(json!({"title_ko": item(e, "title_ko")?, "minutes_from_event": f(py::round_nd(minutes, 1))}));
        }
    }
    Ok(json!({"active": active}))
}

/// GET /api/session-alerts (server.py:4840) -- 달력(6시간 캐시) + 지금 시각으로 매번 계산
fn session_alerts(cfg: &Config, _: &crate::Req) -> Resp {
    or500(macro_calendar_cached(cfg).and_then(|cal| {
        let ev = py::get(&cal, "events")?.cloned().unwrap_or(json!([]));
        Ok(json!({"macro_event_alert": macro_event_alert(&ev, (cfg.now)())?}))
    }))
}

// ───────────────────────── 청산 게이지 (scripts/live_liquidation_5m_signal_20260825.py:144) ─────────────────────────

/// scripts/coin_config.py tail_risk_db_path · tail_risk_table
fn tail_risk(asset: &str) -> (&'static str, &'static str) {
    match asset {
        "btc" => ("tail_risk_btc_sol.duckdb", "tail_risk_1m_btc"),
        "sol" => ("tail_risk_btc_sol.duckdb", "tail_risk_1m_sol"),
        "eth" => ("tail_risk.duckdb", "tail_risk_1m"),
        "xrp" => ("tail_risk_xrp.duckdb", "tail_risk_1m_xrp"),
        "hype" => ("tail_risk_hype.duckdb", "tail_risk_1m_hype"),
        "sndk" => ("tail_risk_sndk.duckdb", "tail_risk_1m_sndk"),
        "soxl" => ("tail_risk_soxl.duckdb", "tail_risk_1m_soxl"),
        "skhynix" => ("tail_risk_skhynix.duckdb", "tail_risk_1m_skhynix"),
        _ => ("tail_risk_mu.duckdb", "tail_risk_1m_mu"),
    }
}

const BAR_MIN: i64 = 30;

/// pandas Timestamp(UTC).isoformat() / datetime.isoformat() -- 마이크로초가 0 이면 안 붙는다
fn iso_utc(us: i64) -> String {
    let secs = us.div_euclid(1_000_000);
    let frac = us.rem_euclid(1_000_000);
    let (y, m, d) = rtbase::civil_from_days(secs.div_euclid(86400));
    let s = secs.rem_euclid(86400);
    let base = format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60);
    if frac == 0 { format!("{base}+00:00") } else { format!("{base}.{frac:06}+00:00") }
}

fn read_tail(db: &PathBuf, table: &str) -> Result<Vec<(i64, Option<f64>, Option<f64>)>, duckdb::Error> {
    let con = duckdb::Connection::open_with_flags(db, duckdb::Config::default().access_mode(duckdb::AccessMode::ReadOnly)?)?;
    let mut st = con.prepare(&format!("SELECT epoch_us(ts), long_usd_1m, short_usd_1m FROM {table} ORDER BY ts DESC LIMIT ?"))?;
    let rows = st.query_map([60i64], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect::<Result<Vec<_>, _>>()?;
    Ok(rows)
}

pub fn liq5m_payload(cfg: &Config, asset: &str) -> R<V> {
    let (file, table) = tail_risk(asset);
    let db = cfg.live_dir().join(file);
    let empty = |e: V| obj(vec![("warmed_up", json!(false)), ("error", e), ("long_usd_5m", Value::Null), ("short_usd_5m", Value::Null), ("bars_used", json!(0)),
        ("bar_start_utc", Value::Null), ("bar_elapsed_sec", Value::Null), ("latest_ts_utc", Value::Null)]);
    if !db.exists() {
        return Ok(empty(json!("db_missing")));
    }
    // 원본: 쓰는 쪽과 잠금이 겹치면 0·0.4·0.8·1.6초 뒤 다시
    let mut last = None;
    let mut rows = Vec::new();
    for delay in [0.0, 0.4, 0.8, 1.6] {
        if delay > 0.0 {
            std::thread::sleep(std::time::Duration::from_secs_f64(delay));
        }
        match read_tail(&db, table) {
            Ok(r) => {
                rows = r;
                last = None;
                break;
            }
            Err(e) => last = Some(e),
        }
    }
    if let Some(e) = last {
        // ponytail: 오류 글자는 duckdb-rs 문구(원본은 파이썬 duckdb 예외 글자) -- 화면은 warmed_up=false 만 본다
        return Ok(empty(json!(format!("db_read_error: {e}"))));
    }
    if rows.is_empty() {
        return Ok(empty(json!("no_rows")));
    }
    let now = now_us((cfg.now)());
    let secs = now.div_euclid(1_000_000);
    let bar_start = (secs - secs.rem_euclid(60 * BAR_MIN)) * 1_000_000; // 분을 30분 단위로 내림 · 초·마이크로초 0
    let in_bar: Vec<&(i64, Option<f64>, Option<f64>)> = rows.iter().filter(|r| r.0 >= bar_start).collect();
    let latest = iso_utc(rows[0].0);
    let elapsed = f((now - bar_start) as f64 / 1e6);
    if in_bar.is_empty() {
        return Ok(obj(vec![("warmed_up", json!(true)), ("error", Value::Null), ("long_usd_5m", f(0.0)), ("short_usd_5m", f(0.0)), ("bars_used", json!(0)),
            ("bar_start_utc", json!(iso_utc(bar_start))), ("bar_elapsed_sec", elapsed), ("latest_ts_utc", json!(latest))]));
    }
    let sum = |k: usize| -> f64 {
        let v: Vec<f64> = in_bar.iter().map(|r| if k == 1 { r.1 } else { r.2 }.unwrap_or(0.0)).collect();
        rtcollect::ob5m::np_sum(&v) // pandas Series.sum = numpy add.reduce(공유 함수)
    };
    Ok(obj(vec![("warmed_up", json!(true)), ("error", Value::Null), ("long_usd_5m", f(sum(1))), ("short_usd_5m", f(sum(2))), ("bars_used", json!(in_bar.len())),
        ("bar_start_utc", json!(iso_utc(bar_start))), ("bar_elapsed_sec", elapsed), ("latest_ts_utc", json!(latest))]))
}

fn obj(pairs: Vec<(&str, V)>) -> V {
    Value::Object(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect::<Map<String, V>>())
}

/// GET /api/liquidation-5m-signal (server.py:4751 · 캐시 LIQUIDATION_5M_SIGNAL_CACHE_SECONDS=1 · max_stale 0)
fn liquidation_5m_signal(cfg: &Config, req: &crate::Req) -> Resp {
    let a = match coin_asset(req) {
        Ok(a) => a,
        Err(r) => return r,
    };
    let c = cfg.clone();
    let key = format!("liquidation_5m:{a}");
    or500(cfg.swr.get(&key, 1.0, 0.0, Arc::new(move || liq5m_payload(&c, &a))).map_err(|PyErr(m)| PyErr(m)))
}

// ───────────────── 일봉·4시간 풋프린트 4(server.py 3714~3751 손잡이 · 3861~3912 엔드포인트 · 계산은 fpd.rs) ─────────────────

/// 원본 FPD 표 + fp_daily(코인마다 DailyFootprint 하나: lake = data_store.LAKE(DATA_LAKE 또는 data/lake) · hot 테이프 = data/hot/binance_tape.sqlite · 맥락 = binance_ctx.sqlite)
/// ponytail: data_store 의 «data/lake 가 없으면 백업 lake» 갈래는 안 옮겼다 -- 서버엔 data/lake 가 있다 · 필요하면 DATA_LAKE 로
fn fpd_of<'a>(cfg: &'a Config, a: &str) -> Option<&'a crate::fpd::Fpd> {
    cfg.fpd.get_or_init(|| {
        let lake = std::env::var("DATA_LAKE").map(PathBuf::from).unwrap_or_else(|_| cfg.root.join("data/lake"));
        crate::fpd::ASSETS.iter().filter_map(|x| {
            let src = crate::fpd::Src { lake: lake.clone(), hist: cfg.root.join("data/footprint_daily"), hot_tape: cfg.root.join("data/hot/binance_tape.sqlite"),
                                        hot_ctx: cfg.root.join("data/hot/binance_ctx.sqlite") };
            crate::fpd::Fpd::new(x.0, src).map(|f| (x.0.to_string(), f))
        }).collect()
    }).get(a)
}

/// _fpd_asset: ?asset= 그대로(소문자로 안 바꿈 · 없으면 eth) · 표 밖 = 400 asset
fn fpd_asset<'a>(cfg: &'a Config, req: &Req) -> Result<(String, &'a crate::fpd::Fpd), Resp> {
    let a = req.q("asset").unwrap_or("eth").to_string();
    match fpd_of(cfg, &a) {
        Some(f) => Ok((a, f)),
        None => Err(crate::http_exc(400, Some("asset"), &[])),
    }
}

/// _iso_day: 없음 = None · 있으면 'YYYY-MM-DD'(date.fromisoformat) 아니면 400 bad_date
fn iso_day_q(req: &Req, k: &str) -> Result<Option<String>, Resp> {
    req.q(k).map(|v| crate::fpd::iso_day(v).ok_or_else(|| crate::http_exc(400, Some("bad_date"), &[]))).transpose()
}

/// _iso_h4: 없음 = None · h4_key(_h4_sec(v)) == v 가 아니면 400 bad_key
fn iso_h4_q(req: &Req, k: &str) -> Result<Option<String>, Resp> {
    req.q(k).map(|v| if crate::fpd::iso_h4(v) { Ok(v.to_string()) } else { Err(crate::http_exc(400, Some("bad_key"), &[])) }).transpose()
}

/// 칸 계산 → swr(30 · 낡은 값 600) · 원본 to_thread 의 예외 = 500(ValueError 만 cells 에서 400 range)
fn fp_swr(cfg: &Config, key: String, f: impl Fn(&crate::fpd::Fpd, f64) -> Result<V, String> + Send + Sync + 'static, a: String) -> R<V> {
    let c = cfg.clone();
    cfg.swr.get(&key, 30.0, 600.0, Arc::new(move || f(fpd_of(&c, &a).unwrap(), (c.now)()).map_err(PyErr)))
}

macro_rules! tri {
    ($e:expr) => {
        match $e {
            Ok(v) => v,
            Err(r) => return r,
        }
    };
}

fn fp_daily(cfg: &Config, req: &Req) -> Resp {
    let (a, _) = tri!(fpd_asset(cfg, req));
    let since = tri!(iso_day_q(req, "since"));
    match fp_swr(cfg, format!("fp_daily_days_{a}"), |f, now| f.days_payload(now), a) {
        Ok(full) => Resp::json(&crate::fpd::cols_since(&full, since.as_deref())),
        Err(_) => crate::server_error(),
    }
}

const CELL_KEYS: [&str; 3] = ["fp_daily_cells_", "fp_4h_cells_", "position_profile:"];

fn fp_daily_cells(cfg: &Config, req: &Req) -> Resp {
    let (a, f) = tri!(fpd_asset(cfg, req));
    let (frm, to) = (tri!(iso_day_q(req, "from")), tri!(iso_day_q(req, "to")));
    let (Some(frm), Some(to)) = (frm, to) else { return crate::http_exc(400, Some("from_to"), &[]) };
    let row = crate::fpd::parse_row(req.q("row"), f.sp.cell);
    cfg.swr.prune_oldest_half(800, &CELL_KEYS);
    let (f2, t2) = (frm.clone(), to.clone());
    match fp_swr(cfg, format!("fp_daily_cells_{a}_{frm}_{to}_{row}"), move |f, now| f.cells_payload(now, &f2, &t2, row), a) {
        Ok(v) => Resp::json(&v),
        Err(PyErr(m)) if m == "range" => crate::http_exc(400, Some("range"), &[]),
        Err(_) => crate::server_error(),
    }
}

fn fp_4h(cfg: &Config, req: &Req) -> Resp {
    let (a, _) = tri!(fpd_asset(cfg, req));
    let since = tri!(iso_h4_q(req, "since"));
    match fp_swr(cfg, format!("fp_4h_days_{a}"), |f, now| f.h4_payload(now), a) {
        Ok(full) => Resp::json(&crate::fpd::cols_since(&full, since.as_deref())),
        Err(_) => crate::server_error(),
    }
}

fn fp_4h_cells(cfg: &Config, req: &Req) -> Resp {
    let (a, f) = tri!(fpd_asset(cfg, req));
    let (frm, to) = (tri!(iso_h4_q(req, "from")), tri!(iso_h4_q(req, "to")));
    let (Some(frm), Some(to)) = (frm, to) else { return crate::http_exc(400, Some("from_to"), &[]) };
    let row = crate::fpd::parse_row(req.q("row"), f.sp.cell);
    let (f2, t2) = (frm.clone(), to.clone());
    match fp_swr(cfg, format!("fp_4h_cells_{a}_{frm}_{to}_{row}"), move |f, now| f.h4_cells_payload(now, &f2, &t2, row), a) {
        Ok(v) => Resp::json(&v),
        Err(_) => crate::server_error(),
    }
}

// ───────────────── 청산 히트맵 2 · 거래소별 CVD·OI(2026-11-30 · server.py _fp_k1h 3684~3695 · api_footprint_4h_heat 3845 · api_footprint_daily_heat 3859 ·
//                   _xcvd_refresh 3705~3782 · api_footprint_daily_xcvd 3784 · 계산은 fpd.rs heat_payload·h4_heat_payload) ─────────────────

/// _fp_k1h: 코인 1시간봉 500개(받은 시각 기준 마감봉만 · swr 600/3600) -- 못 받으면 None(배경 없이 그린다 · 실패는 캐시 안 됨)
fn fp_k1h(cfg: &Config, a: &str, sym: &str) -> Option<V> {
    let (c, sym) = (cfg.clone(), sym.to_string());
    cfg.swr.get(&format!("fp_daily_k1h_{a}"), 600.0, 3600.0, Arc::new(move || {
        let raw = crate::model::fetch_binance(&c, &format!("{}/fapi/v1/klines?symbol={sym}&interval=1h&limit=500", c.rest), Some("fp_daily_heat_klines")).map_err(PyErr)?;
        let now_ms = (c.now)() * 1000.0;
        Ok(match raw {
            Some(Value::Array(rows)) => {
                let mut keep = vec![];
                for r in rows {
                    if (crate::ctx_rest::py_int(r.get(6).ok_or_else(|| PyErr("IndexError".into()))?).map_err(PyErr)? as f64) < now_ms {
                        keep.push(r);
                    }
                }
                Value::Array(keep)
            }
            x => x.unwrap_or(Value::Null),
        })
    })).ok()
}

/// 두 heat: 칸 키 검사 → row → 1시간봉(바깥 캐시보다 먼저 -- 원본 차례) → swr(300 · 낡은 값 1800) · ValueError = 400 range
fn fp_heat(cfg: &Config, req: &Req, h4: bool) -> Resp {
    let (a, f) = tri!(fpd_asset(cfg, req));
    let (frm, to) = if h4 { (tri!(iso_h4_q(req, "from")), tri!(iso_h4_q(req, "to"))) } else { (tri!(iso_day_q(req, "from")), tri!(iso_day_q(req, "to"))) };
    let (Some(frm), Some(to)) = (frm, to) else { return crate::http_exc(400, Some("from_to"), &[]) };
    let row = crate::fpd::parse_row(req.q("row"), f.sp.cell);
    let raw = fp_k1h(cfg, &a, &f.sp.symbol);
    let key = format!("fp_{}_heat_{a}_{frm}_{to}_{row}", if h4 { "4h" } else { "daily" });
    let c = cfg.clone();
    match cfg.swr.get(&key, 300.0, 1800.0, Arc::new(move || {
        let f = fpd_of(&c, &a).unwrap();
        let r = if h4 { f.h4_heat_payload((c.now)(), &frm, &to, row, raw.as_ref()) } else { f.heat_payload((c.now)(), &frm, &to, row, raw.as_ref()) };
        r.map_err(PyErr)
    })) {
        Ok(v) => Resp::json(&v),
        Err(PyErr(m)) if m == "range" => crate::http_exc(400, Some("range"), &[]),
        Err(_) => crate::server_error(),
    }
}

fn fp_daily_heat(cfg: &Config, req: &Req) -> Resp {
    fp_heat(cfg, req, false)
}

fn fp_4h_heat(cfg: &Config, req: &Req) -> Resp {
    fp_heat(cfg, req, true)
}

const XCVD_CCY: [(&str, &str); 3] = [("eth", "ETH"), ("btc", "BTC"), ("xrp", "XRP")]; // 주식은 현물·다른 거래소가 없다
const XCVD_KEYS: [&str; 9] = ["bn_spot", "okx_spot", "okx_fut", "okx_oi", "bybit_oi", "px", "bn_fund", "okx_fund", "bybit_fund"];
const XCVD_VER: i64 = 3;

/// api_footprint_daily_xcvd: FPD 밖 = 400 asset · 주식 = {} · swr 3600/21600
fn fp_xcvd(cfg: &Config, req: &Req) -> Resp {
    let (a, _) = tri!(fpd_asset(cfg, req));
    let Some(&(_, ccy)) = XCVD_CCY.iter().find(|x| x.0 == a) else { return Resp::json(&json!({})) };
    let c = cfg.clone();
    match cfg.swr.get(&format!("fp_xcvd_{a}"), 3600.0, 6.0 * 3600.0, Arc::new(move || xcvd_refresh(&c, &a, ccy))) {
        Ok(v) => Resp::json(&v),
        Err(_) => crate::server_error(),
    }
}

/// UTC 날짜(ms)
fn xday(ms: i64) -> String {
    rtbase::date_ymd(ms.div_euclid(86_400_000))
}

type Rows = Result<Value, String>;

/// _xcvd_refresh: 원천 8개(바이낸스 현물 일봉 · OKX 테이커 현물·계약 · OKX OI · Bybit OI · 펀딩 셋)를 날짜별로 받아 data/live/xcvd/<코인>.json 에 쌓은 것과 합친다.
/// 원천 하나가 죽어도(예외 · 200 아님 · 빈 응답) 나머지·쌓인 값은 그대로 · 전부 비면 RuntimeError(swr 가 옛 응답).
/// 바깥 받기: 바이낸스 선물 fundingRate = model::fetch_binance(한 문) · 현물·OKX·Bybit = ext_get(문 밖 · 현물은 밴 파일이 밴 중이면 안 보냄 -- 원본 가드).
/// 받는 차례(원본 그대로): 바이낸스 현물 → OKX 현물·계약 테이커 → OKX OI → Bybit OI → 펀딩 바이낸스·OKX·Bybit.
fn xcvd_refresh(cfg: &Config, a: &str, ccy: &str) -> R<V> {
    let path = cfg.live_dir().join("xcvd").join(format!("{a}.json"));
    let cur = xcvd_stash(&path)?;
    let mut new: Vec<Map<String, V>> = vec![Map::new(); XCVD_KEYS.len()];
    // 원천마다 오류가 나도 그 행 앞까지 넣은 값은 남긴다(원본 try 안에서 바로 넣음)
    let (mut spot, mut bn_px) = (Map::new(), Map::new());
    let _ = xcvd_bn_spot(cfg, ccy, &mut spot, &mut bn_px);
    (new[xcvd_ix("bn_spot")], new[xcvd_ix("px")]) = (spot, bn_px);
    let mut px = cur.get("px").and_then(V::as_object).cloned().unwrap_or_default();
    px.extend(new[xcvd_ix("px")].clone());
    for (it, k) in [("SPOT", "okx_spot"), ("CONTRACTS", "okx_fut")] {
        let _ = xcvd_okx_taker(cfg, ccy, it, &px, &mut new[xcvd_ix(k)]);
    }
    let _ = xcvd_okx_oi(cfg, ccy, &mut new[xcvd_ix("okx_oi")]);
    let _ = xcvd_bybit_oi(cfg, ccy, &px, &mut new[xcvd_ix("bybit_oi")]);
    for (k, m) in xcvd_funding(cfg, a, ccy) {
        if let Some(m) = m {
            new[xcvd_ix(k)] = m;
        }
    }
    xcvd_merge_write(cfg, a, &path, &cur, &new)
}

fn xcvd_ix(k: &str) -> usize {
    XCVD_KEYS.iter().position(|x| *x == k).unwrap()
}

/// 쌓기 파일(없거나 못 읽으면 빈 것) · 옛 판(v < 2 = OI · v < 3 = 펀딩)의 칸은 버린다.
fn xcvd_stash(path: &std::path::Path) -> R<Map<String, V>> {
    let mut cur = match std::fs::read_to_string(path).ok().and_then(|s| py::loads(&s).ok()) {
        Some(Value::Object(m)) => m,
        Some(v) => return err("AttributeError", format!("'{}' object has no attribute 'get'", py::type_name(&v))),
        None => Map::new(),
    };
    let ver = cur.get("v").and_then(py::num).unwrap_or(0.0);
    if ver < 2.0 {
        cur.retain(|k, _| k != "okx_oi" && k != "bybit_oi");
    }
    if ver < 3.0 {
        cur.retain(|k, _| !["bn_fund", "okx_fund", "bybit_fund"].contains(&k.as_str()));
    }
    Ok(cur)
}

fn ext(cfg: &Config, u: String) -> Rows {
    crate::model::ext_get(cfg, &u)
}

fn arr(v: &V) -> Result<Vec<V>, String> {
    v.as_array().cloned().ok_or_else(|| "TypeError: not iterable".to_string())
}

/// 파이썬 `(x or {}).get(k, [])`
fn obj_get(v: &V, k: &str) -> Rows {
    match v {
        Value::Object(m) => Ok(m.get(k).cloned().unwrap_or(json!([]))),
        v if !rtbase::truthy(v) => Ok(json!([])),
        _ => Err("AttributeError: get".into()),
    }
}

/// 파이썬 `((x or {}).get(p) or [])` 를 path 따라
fn dig_or_empty(mut v: V, path: &[&str]) -> Rows {
    for p in path {
        v = match v {
            Value::Object(m) => m.get(*p).cloned().filter(rtbase::truthy).unwrap_or(json!([])),
            v if !rtbase::truthy(&v) => json!([]),
            _ => return Err("AttributeError: get".into()),
        };
    }
    Ok(v)
}

fn at(r: &V, j: usize) -> Rows {
    r.get(j).cloned().ok_or_else(|| "IndexError".to_string())
}

fn key(r: &V, k: &str) -> Rows {
    r.get(k).cloned().ok_or_else(|| format!("KeyError: {k}"))
}

fn xpf(v: &V) -> Result<f64, String> {
    crate::ctx_rest::py_float(v)
}

fn xpi(v: &V) -> Result<i64, String> {
    crate::ctx_rest::py_int(v)
}

/// 바이낸스 현물 일봉: (테이커 매수 2배 − 거래대금(USDT), 종가) 날짜별 · 밴 중이면 안 보냄.
fn xcvd_bn_spot(cfg: &Config, ccy: &str, spot: &mut Map<String, V>, px: &mut Map<String, V>) -> Result<(), String> {
    let banned = rtbase::ban_left(&cfg.live_dir().join("binance_ban_until"), (cfg.now)()) > 0.0;
    let v = if banned { V::Null } else { ext(cfg, format!("https://api.binance.com/api/v3/klines?symbol={ccy}USDT&interval=1d&limit=1000")).unwrap_or(V::Null) };
    for r in if rtbase::truthy(&v) { arr(&v)? } else { vec![] } {
        let d = xday(xpi(&at(&r, 0)?)?);
        let x = 2.0 * xpf(&at(&r, 10)?)? - xpf(&at(&r, 7)?)?;
        spot.insert(d.clone(), json!(x));
        px.insert(d, json!(xpf(&at(&r, 4)?)?));
    }
    Ok(())
}

const OKX_STAT: &str = "https://www.okx.com/api/v5/rubik/stat";

/// OKX 테이커 순매수(매수 − 매도) 날짜별 · 현물(SPOT)은 그날 종가를 곱해 USD 로(종가 없는 날 뺌) · 날짜 = ts + 8시간(UTC+8 일봉).
fn xcvd_okx_taker(cfg: &Config, ccy: &str, inst: &str, px: &Map<String, V>, m: &mut Map<String, V>) -> Result<(), String> {
    let v = ext(cfg, format!("{OKX_STAT}/taker-volume?ccy={ccy}&instType={inst}&period=1D")).unwrap_or(V::Null);
    for r in arr(&obj_get(&v, "data")?)? {
        let (d, x) = (xday(xpi(&at(&r, 0)?)? + 8 * 3_600_000), xpf(&at(&r, 2)?)? - xpf(&at(&r, 1)?)?); // [ts, 매도, 매수]
        if inst == "CONTRACTS" {
            m.insert(d, json!(x));
        } else if let Some(p) = px.get(&d).and_then(py::num) {
            m.insert(d, json!(x * p));
        }
    }
    Ok(())
}

/// OKX 계약 OI 날짜별(1D 값 = 그 ts(UTC 16시) 스냅숏 -- 그 UTC 날짜)
fn xcvd_okx_oi(cfg: &Config, ccy: &str, m: &mut Map<String, V>) -> Result<(), String> {
    let v = ext(cfg, format!("{OKX_STAT}/contracts/open-interest-volume?ccy={ccy}&period=1D")).unwrap_or(V::Null);
    for r in arr(&obj_get(&v, "data")?)? {
        let x = xpf(&at(&r, 1)?)?;
        m.insert(xday(xpi(&at(&r, 0)?)?), json!(x));
    }
    Ok(())
}

/// Bybit OI × 그날 종가 날짜별(1d 값 = 그날 00:00 스냅숏 = 전날 마감 · 종가 없는 날 뺌)
fn xcvd_bybit_oi(cfg: &Config, ccy: &str, px: &Map<String, V>, m: &mut Map<String, V>) -> Result<(), String> {
    let v = ext(cfg, format!("https://api.bybit.com/v5/market/open-interest?category=linear&symbol={ccy}USDT&intervalTime=1d&limit=200")).unwrap_or(V::Null);
    let res = match v {
        Value::Object(o) => o.get("result").cloned().filter(rtbase::truthy).unwrap_or(json!({})),
        v if !rtbase::truthy(&v) => json!({}),
        _ => return Err("AttributeError: get".into()),
    };
    for r in arr(&obj_get(&res, "list")?)? {
        let d = xday(xpi(&key(&r, "timestamp")?)? - 1);
        if let Some(p) = px.get(&d).and_then(py::num) {
            let x = xpf(&key(&r, "openInterest")?)? * p;
            m.insert(d, json!(x));
        }
    }
    Ok(())
}

/// 펀딩 셋(바이낸스·OKX·Bybit): 셋 다 먼저 받고(원본 차례) 그날 평균으로. 실패한 원천 = None(로그 한 줄).
fn xcvd_funding(cfg: &Config, a: &str, ccy: &str) -> [(&'static str, Option<Map<String, V>>); 3] {
    let srcs: [(&'static str, Rows, &[&str], &str); 3] = [
        ("bn_fund", crate::model::fetch_binance(cfg, &format!("{}/fapi/v1/fundingRate?symbol={ccy}USDT&limit=1000", cfg.rest), None).map(|v| v.unwrap_or(V::Null)), &[], "fundingTime"),
        ("okx_fund", ext(cfg, format!("https://www.okx.com/api/v5/public/funding-rate-history?instId={ccy}-USDT-SWAP&limit=400")), &["data"], "fundingTime"),
        ("bybit_fund", ext(cfg, format!("https://api.bybit.com/v5/market/funding/history?category=linear&symbol={ccy}USDT&limit=200")), &["result", "list"], "fundingRateTimestamp"),
    ];
    srcs.map(|(k, got, path, tk)| {
        let r = got.and_then(|rows| dig_or_empty(if rtbase::truthy(&rows) { rows } else { json!([]) }, path)).and_then(|rows| daily_mean_funding(&rows, tk));
        match r {
            Ok(m) => {
                if m.is_empty() {
                    (cfg.log)(&format!("[xcvd] {a}: {k} 원천 빈 응답(오류 코드일 수 있음) -- 쌓인 값만 씀"));
                }
                (k, Some(m))
            }
            Err(e) => {
                (cfg.log)(&format!("[xcvd] {a}: {k} 실패 {e}").chars().take(200).collect::<String>());
                (k, None)
            }
        }
    })
}

/// 펀딩 행 → 날짜별 평균(정산 수가 가장 많은 날과 같은 수를 가진 날 + 마지막 날만)
fn daily_mean_funding(rows: &V, tk: &str) -> Result<Map<String, V>, String> {
    let mut acc: Vec<(String, Vec<f64>)> = vec![];
    for r in arr(rows)? {
        let d = xday(xpi(&key(&r, tk)?)?);
        let j = match acc.iter().position(|x| x.0 == d) {
            Some(j) => j,
            None => {
                acc.push((d, vec![]));
                acc.len() - 1
            }
        };
        acc[j].1.push(xpf(&key(&r, "fundingRate")?)?);
    }
    let full = acc.iter().map(|x| x.1.len()).max().unwrap_or(0);
    let last = acc.iter().map(|x| x.0.clone()).max();
    let mut m = Map::new();
    for (d, v) in &acc {
        if v.len() == full || Some(d) == last.as_ref() {
            if v.is_empty() {
                return Err("ZeroDivisionError: division by zero".into());
            }
            m.insert(d.clone(), json!(v.iter().fold(0.0, |a, x| a + x) / v.len() as f64));
        }
    }
    Ok(m)
}

/// 쌓인 값 + 새 값(새 값이 이김) · 전부 비면 RuntimeError · readonly 가 아니면 쌓기 파일을 원자적으로 바꿔 씀.
fn xcvd_merge_write(cfg: &Config, a: &str, path: &std::path::Path, cur: &Map<String, V>, new: &[Map<String, V>]) -> R<V> {
    let mut out = Map::new();
    for (j, k) in XCVD_KEYS.iter().enumerate() {
        let mut m = match cur.get(*k) {
            None => Map::new(),
            Some(Value::Object(m)) => m.clone(),
            Some(_) => return err("TypeError", "'dict' required"),
        };
        m.extend(new[j].clone());
        out.insert(k.to_string(), V::Object(m));
    }
    out.insert("v".into(), json!(XCVD_VER));
    if new.iter().all(Map::is_empty) {
        (cfg.log)(&format!("[xcvd] {a}: 모든 원천 실패 -- 쌓인 값만 있음"));
        return err("RuntimeError", "xcvd_all_sources_failed");
    }
    let out = V::Object(out);
    // ponytail: 병행 가동(readonly)이면 쌓기 파일을 쓰지 않는다(파이썬 8787 이 같은 파일을 쓴다) -- 응답만
    if !cfg.readonly {
        let w = || -> std::io::Result<()> {
            std::fs::create_dir_all(path.parent().unwrap())?;
            let tmp = path.with_file_name(format!("{a}.json.{}.tmp", std::process::id()));
            std::fs::write(&tmp, rtbase::dumps_default(&out))?;
            std::fs::rename(&tmp, path)
        };
        w().map_err(|e| PyErr(format!("OSError: {e}")))?;
    }
    Ok(out)
}

// ───────────────── /api/flow/heatmap(server.py api_flow_heatmap 4692~4732 · 계산 heatmap.rs · 읽기 raster_read.rs) ─────────────────

const HEATMAP_SYMBOLS: [&str; 10] = ["ethusdt", "btcusdt", "solusdt", "xrpusdt", "sndkusdt", "soxlusdt", "skhynixusdt", "muusdt", "qqqusdt", "spyusdt"]; // server.py:396
const HEATMAP_MAX_COLS: i128 = 900; // server.py:397

/// 체결 대조 원천: 그 심볼의 흐름 엔진 풋프린트(허브 칸 · 가격 = round(키 × 칸 폭, dp) · 매수·매도 = round(x, 3) -- 원본은 반올림 전 칸 · 문서 §7-2 실측)
fn heatmap_fp(cfg: &Config, symbol: &str) -> Option<crate::heatmap::Fp> {
    if !cfg.flows().iter().any(|a| format!("{a}usdt") == symbol) {
        return None; // 원본 LookupError → fill_source None
    }
    let g = cfg.live.syms.lock().unwrap();
    Some(g.get(symbol).map_or_else(Vec::new, |s| s.fp_bars.iter().map(|(t, (cells, _))| (*t, cells.values().map(|l| (l.0, l.1, l.2)).collect())).collect()))
}

fn flow_heatmap(cfg: &Config, req: &Req) -> Resp {
    let symbol = req.q("symbol").filter(|v| !v.is_empty()).unwrap_or("ethusdt").to_lowercase();
    if !HEATMAP_SYMBOLS.contains(&symbol.as_str()) {
        return crate::http_exc(400, Some("unsupported_symbol"), &[]);
    }
    let (Some(cols), Some(agg)) = (crate::api::py_int_str(req.q("cols").unwrap_or("300")), crate::api::py_int_str(req.q("agg").unwrap_or("3"))) else {
        return crate::http_exc(400, Some("bad_cols_or_agg"), &[]);
    };
    let (cols, agg) = (cols.clamp(10, HEATMAP_MAX_COLS) as usize, agg.clamp(1, 60) as usize);
    let rows_only = req.q("mode") == Some("rows");
    let root = crate::raster_read::default_root(&cfg.root);
    let now_ms = || ((cfg.now)() * 1000.0) as i64;
    let (c, r2, s2) = (cfg.clone(), root.clone(), symbol.clone());
    let mut payload = match cfg.swr.get(&format!("heatmap_{symbol}_{cols}_{agg}_{}", rows_only as i32), 1.0, 0.0, Arc::new(move || {
        crate::heatmap::heatmap_read(&r2, &s2, ((c.now)() * 1000.0) as i64, cols, agg, rows_only, heatmap_fp(&c, &s2).as_ref()).map_err(PyErr)
    })) {
        Ok(v) => v,
        Err(_) => return crate::server_error(),
    };
    // 접근행동(4시간 · 120초 캐시) → rows 에 · 변동 신호 자(300초) · 지금 값(1초) → summary 에. 실패는 삼킨다(원본 try/except pass)
    if rows_only && payload["rows"].as_object().is_some_and(|m| !m.is_empty()) {
        let (r2, s2, t) = (root.clone(), symbol.clone(), now_ms());
        // 빈 맵 = 원본 예외 갈래(한도 넘는 창) → swr 에 넣지 않고(Err) 뒤까지 건너뛴다
        if let Ok(Value::Object(ap)) = cfg.swr.get(&format!("approach_{symbol}"), 120.0, 600.0, Arc::new(move || {
            let m = crate::heatmap::approach_read(&r2, &s2, t);
            if m.is_empty() { Err(PyErr("MemoryError".into())) } else { Ok(Value::Object(m)) }
        })) {
            payload["rows"].as_object_mut().unwrap().extend(ap);
            let (r2, s2) = (root.clone(), symbol.clone());
            let rf = cfg.swr.get(&format!("volsig_ref_{symbol}"), 300.0, 600.0, Arc::new(move || {
                Ok(crate::heatmap::volsig_ref(&r2, &s2, t).map_or(json!({}), |(p, r, s)| json!({"past": p, "refill": r, "score": s})))
            }));
            if let (Ok(rf), true) = (rf, payload["summary"].as_object().is_some_and(|m| !m.is_empty())) {
                let (r2, s2) = (root.clone(), symbol.clone());
                if let Ok(Value::Object(vs)) = cfg.swr.get(&format!("volsig_{symbol}"), 1.0, 0.0, Arc::new(move || {
                    let fv = |k: &str| rf[k].as_array().map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<f64>>());
                    Ok(Value::Object(match (fv("past"), fv("refill"), fv("score")) {
                        (Some(p), Some(r), Some(s)) => crate::heatmap::volsig_read(&r2, &s2, t, &(p.iter().map(|x| *x as f32).collect(), r.iter().map(|x| *x as f32).collect(), s)),
                        _ => Map::new(), // 원본 _volsig_read: ref 가 {} 면 {}
                    }))
                })) {
                    payload["summary"].as_object_mut().unwrap().extend(vs);
                }
            }
        }
    }
    Resp::json(&payload)
}
