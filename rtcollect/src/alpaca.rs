//! Alpaca 무료(Basic · indicative = 지연·추정 시세) 주식 옵션 체인 → CBOE 모양 JSON(src «Alpaca 지연») → cron::save_gz → cboe_summary::write_state.
//! 12-07 사용자 «알파카로 진행하자» -- CBOE 지연 체인이 11-20 부터 403 이라 대신. 요약기·저장 칸은 CBOE 것을 그대로 쓴다(요약에 eq 덧칸만 붙는다).
//! 주소(문서 기준 · 키가 생기면 한 번 대조):
//!   주식 현재가 GET {DATA}/v2/stocks/{SYM}/snapshot?feed=iex → latestTrade{p,t}
//!   옵션 시세 GET {DATA}/v1beta1/options/snapshots/{SYM}?feed=indicative&limit=1000&… → snapshots{OCC: latestQuote{bp,ap,t} · latestTrade{p,t} · dailyBar{v} · impliedVolatility · greeks{delta,gamma}} · next_page_token
//!   미결제 GET {TRADE}/v2/options/contracts?underlying_symbols={SYM}&limit=10000&… → option_contracts[{symbol, open_interest(글자)}] · next_page_token
//! HTTP 는 부르는 쪽이 준다(키 머리 APCA-API-KEY-ID·SECRET 를 붙여서) -- 시험은 가짜.
use serde_json::{json, Map, Value};

pub const DATA: &str = "https://data.alpaca.markets";
pub const TRADE: &str = "https://paper-api.alpaca.markets";
pub const DEFAULT: [&str; 3] = ["QQQ", "SPY", "SOXL"];
/// get(url) → (상태, 본문) · Err = 연결 오류
pub type Get<'a> = &'a mut dyn FnMut(&str) -> Result<(u16, Vec<u8>), String>;
const MAX_PAGES: usize = 40; // ponytail: SPY ±30%·62일 ≈ 1만 줄 = 10쪽 -- 넘으면 잘린 체인(요약은 그대로 돈다)

fn page(get: Get, url: &str) -> Result<Value, String> {
    let (st, body) = get(url)?;
    if st >= 400 {
        return Err(format!("HTTP {st}: {}", String::from_utf8_lossy(&body).chars().take(160).collect::<String>()));
    }
    serde_json::from_slice(&body).map_err(|e| format!("JSON: {e}"))
}

/// next_page_token 을 따라 key 칸을 모은다(배열이면 이어 붙이고 · 객체면 합친다).
fn pages(get: Get, url: &str, key: &str) -> Result<Value, String> {
    let mut acc: Option<Value> = None;
    let mut tok: Option<String> = None;
    for _ in 0..MAX_PAGES {
        let u = match &tok { Some(t) => format!("{url}&page_token={t}"), None => url.to_string() };
        let mut j = page(get, &u)?;
        let part = j[key].take();
        match (&mut acc, part) {
            (None, p) => acc = Some(p),
            (Some(Value::Array(a)), Value::Array(b)) => a.extend(b),
            (Some(Value::Object(a)), Value::Object(b)) => a.extend(b),
            _ => {}
        }
        tok = j["next_page_token"].as_str().filter(|t| !t.is_empty() && t.bytes().all(|c| c.is_ascii_alphanumeric() || b"=+/_-".contains(&c))).map(str::to_string);
        if tok.is_none() {
            break;
        }
    }
    Ok(acc.unwrap_or(Value::Null))
}

/// RFC3339 UTC(«2026-12-04T20:59:59.123Z») → UTC 초. ponytail: Z 만(Alpaca 는 Z 로 준다) -- 오프셋이 붙으면 무시된다.
fn utc_secs(s: &str) -> Option<i64> {
    let n = |a: usize, b: usize| s.get(a..b)?.parse::<i64>().ok();
    Some(rtbase::days_from_civil(n(0, 4)?, n(5, 7)?, n(8, 10)?) * 86_400 + n(11, 13)? * 3600 + n(14, 16)? * 60 + n(17, 19)?)
}

/// UTC 초 → CBOE 꼴 미 동부 «YYYY-MM-DDTHH:MM:SS»
fn et_str(t: i64) -> String {
    let (d, s) = crate::cboe_summary::utc_to_et(t);
    let (y, m, dd) = rtbase::civil_from_days(d);
    format!("{y:04}-{m:02}-{dd:02}T{:02}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
}

/// 옵션 시세(snapshots) + 미결제(contracts) → CBOE 모양 data. seq = 가장 늦은 호가 시각(같으면 수집기가 안 쓴다 -- 장외).
pub fn to_cboe(sym: &str, px: f64, t_utc: i64, snaps: &Map<String, Value>, contracts: &[Value]) -> (Value, String) {
    let oi: std::collections::HashMap<&str, f64> = contracts.iter().filter_map(|c| Some((c["symbol"].as_str()?, rtbase::py_float(&c["open_interest"])?))).collect();
    let n = |v: &Value| v.as_f64().unwrap_or(0.0);
    let mut seq = String::new();
    let mut opts: Vec<(&String, Value)> = snaps.iter().map(|(occ, s)| {
        let qt = s["latestQuote"]["t"].as_str().unwrap_or("");
        if qt > seq.as_str() {
            seq = qt.to_string();
        }
        (occ, json!({"option": occ, "bid": n(&s["latestQuote"]["bp"]), "ask": n(&s["latestQuote"]["ap"]),
            "open_interest": oi.get(occ.as_str()).copied().unwrap_or(0.0),
            "volume": n(&s["dailyBar"]["v"]), // ponytail: 마지막 거래일 일봉 = 장 전엔 어제 거래량
            "last_trade_price": n(&s["latestTrade"]["p"]), "last_trade_time": s["latestTrade"]["t"].as_str().and_then(utc_secs).map_or(String::new(), et_str)}))
    }).collect();
    opts.sort_by(|a, b| a.0.cmp(b.0));
    let mut opts: Vec<Value> = opts.into_iter().map(|o| o.1).collect();
    fill_iv(&mut opts, px, t_utc);
    let data = json!({"symbol": sym, "src": "Alpaca 지연", "current_price": px, "last_trade_time": et_str(t_utc), "iv30": 0, "options": opts});
    (json!({"data": data}), seq)
}

/// iv·감마·델타는 알파카 것(impliedVolatility·greeks)을 버리고 직접 푼다 -- 12-07 실측: 다음 거래일 만기 0/374 가 0 ·
/// 같은 행사가 콜·풋 iv 가 1.5~2배 차(QQQ 12-08 ATM 콜 .59·풋 .40). 행사가마다 OTM 쪽 호가 중간값 → BS(r=0 · 선도 = 현재가 ·
/// 시간 = 주식 체결 시각부터 만기 16:00 ET 달력 시간) iv → 콜·풋 둘 다 같은 iv 로 감마·델타. 못 풀면 0(요약기가 뺀다).
/// ponytail: 선도 = 현재가(배당·금리 무시) · 옵션 호가가 주식보다 늦으면(지연 피드) 그만큼 어긋남 -- 커지면 ATM 콜−풋 패리티 선도로.
fn fill_iv(opts: &mut [Value], px: f64, t: i64) {
    use crate::cboe_summary::{bs_delta, erf_, parse_opt};
    let nc = |x: f64| 0.5 * (1.0 + erf_(x / std::f64::consts::SQRT_2));
    let d1 = |k: f64, sd: f64| ((px / k).ln() + 0.5 * sd * sd) / sd;
    let price = |k: f64, s: f64, y: f64, call: bool| {
        let sd = s * y.sqrt();
        let c = px * nc(d1(k, sd)) - k * nc(d1(k, sd) - sd);
        if call { c } else { c - px + k }
    };
    let yrs = |exp: i64| (exp - t) as f64 / (365.0 * 86400.0);
    let mut ivs = std::collections::HashMap::new();
    for o in opts.iter() {
        let Some((exp, call, k)) = o["option"].as_str().and_then(parse_opt) else { continue };
        let (y, b, a) = (yrs(exp), o["bid"].as_f64().unwrap_or(0.0), o["ask"].as_f64().unwrap_or(0.0));
        let m = (a + b) / 2.0;
        if call != (k >= px) || y <= 0.0 || b <= 0.0 || a < b || !(price(k, 1e-3, y, call) < m && m < price(k, 20.0, y, call)) {
            continue;
        }
        let (mut lo, mut hi) = (1e-3, 20.0);
        for _ in 0..60 {
            let s = (lo + hi) / 2.0;
            if price(k, s, y, call) < m { lo = s } else { hi = s }
        }
        ivs.insert((exp, k.to_bits()), (lo + hi) / 2.0);
    }
    for o in opts.iter_mut() {
        let (s, g, dl) = match o["option"].as_str().and_then(parse_opt) {
            Some((exp, call, k)) if ivs.contains_key(&(exp, k.to_bits())) => {
                let (s, y) = (ivs[&(exp, k.to_bits())], yrs(exp));
                let sd = s * y.sqrt();
                (s, (-0.5 * d1(k, sd).powi(2)).exp() / ((2.0 * std::f64::consts::PI).sqrt() * px * sd), bs_delta(px, k, s * 100.0, y, call))
            }
            _ => (0.0, 0.0, 0.0),
        };
        o["iv"] = json!(s);
        o["gamma"] = json!(g);
        o["delta"] = json!(dl);
    }
}

/// 종목 하나 받아 CBOE 모양으로. 범위 = 현재가 ±30%(요약 gamma_flip 격자와 같다) · 만기 80일 안(cm 60일은 60일 넘는 만기가 있어야 나온다).
pub fn chain(sym: &str, data: &str, trade: &str, get: Get, now: f64) -> Result<(Value, String), String> {
    if sym.is_empty() || sym.len() > 8 || !sym.bytes().all(|b| b.is_ascii_uppercase()) {
        return Err(format!("종목 표기가 이상하다: {sym:?}")); // 신뢰경계: URL·파일 경로
    }
    let st = page(get, &format!("{data}/v2/stocks/{sym}/snapshot?feed=iex"))?;
    let px = st["latestTrade"]["p"].as_f64().filter(|p| *p > 0.0).ok_or("주식 현재가 없음(latestTrade.p)")?;
    let t = st["latestTrade"]["t"].as_str().and_then(utc_secs).unwrap_or(now as i64);
    let (y, m, d) = rtbase::civil_from_days(crate::cboe_summary::utc_to_et(now as i64).0 + 80);
    let q = format!("expiration_date_lte={y:04}-{m:02}-{d:02}&strike_price_gte={:.2}&strike_price_lte={:.2}", px * 0.7, px * 1.3);
    let snaps = pages(get, &format!("{data}/v1beta1/options/snapshots/{sym}?feed=indicative&limit=1000&{q}"), "snapshots")?;
    let snaps = snaps.as_object().filter(|s| !s.is_empty()).ok_or("옵션 시세 0건")?;
    let cons = pages(get, &format!("{trade}/v2/options/contracts?underlying_symbols={sym}&limit=10000&{q}"), "option_contracts")?;
    Ok(to_cboe(sym, px, t, snaps, cons.as_array().map_or(&[][..], |v| v)))
}

/// 종목마다: 받기 → 저장(<out>/<SYM>/<UTC날짜>/<HHMMSS>.json.gz · 호가 시각 같으면 건너뜀) → after(요약). 종료코드 = 하나라도 실패 1.
pub fn run(syms: &[String], out: &std::path::Path, data: &str, trade: &str, get: Get, now: f64, after: &mut dyn FnMut(&std::path::Path) -> Result<(), String>) -> i32 {
    let mut rc = 0;
    for s in syms {
        let r = chain(s, data, trade, get, now).and_then(|(j, seq)| crate::cron::save_gz(&out.join(s), &seq, now, j.to_string().as_bytes()));
        match r.and_then(|p| match p { Some(p) => after(&p).map(|_| Some(p)), None => Ok(None) }) {
            Ok(Some(p)) => println!("{s} 저장 {}", p.display()),
            Ok(None) => println!("{s} 변화 없음(장외)"),
            Err(e) => {
                println!("{s} 실패 {e}");
                rc = 1;
            }
        }
    }
    rc
}

#[cfg(test)]
mod t {
    use super::*;

    #[test]
    fn alpaca_to_cboe_and_summary() {
        // 2026-12-07(월) 15:00 UTC = 10:00 ET · QQQ 600 · 만기 12-07(0DTE)·12-11 · 행사가 590·600·610
        let now = (rtbase::days_from_civil(2026, 12, 7) * 86_400 + 15 * 3600) as f64;
        let mut snaps = Map::new();
        let mut cons = vec![];
        for (e, ed) in [("261207", 0.0), ("261211", 4.0)] {
            for k in [590, 600, 610] {
                for cp in ["C", "P"] {
                    let occ = format!("QQQ{e}{cp}{:08}", k * 1000);
                    let iv = 0.20 + (k as f64 - 600.0).abs() / 1000.0 + ed / 100.0;
                    snaps.insert(occ.clone(), json!({"latestQuote": {"bp": 1.0, "ap": 1.2, "t": format!("2026-12-07T14:59:{:02}Z", k % 60)},
                        "latestTrade": {"p": 1.1, "t": "2026-12-07T14:58:00.5Z"}, "dailyBar": {"v": 10 + k % 7}, "impliedVolatility": iv,
                        "greeks": {"delta": if cp == "C" { 0.5 } else { -0.5 }, "gamma": 0.02}}));
                    cons.push(json!({"symbol": occ, "open_interest": format!("{}", 1000 + k)}));
                }
            }
        }
        let mut gets: Vec<String> = vec![];
        let mut get = |u: &str| -> Result<(u16, Vec<u8>), String> {
            gets.push(u.to_string());
            let b = if u.contains("/v2/stocks/") {
                json!({"latestTrade": {"p": 600.0, "t": "2026-12-07T14:59:30Z"}})
            } else if u.contains("/snapshots/") {
                let (a, b): (Map<String, Value>, Map<String, Value>) = snaps.clone().into_iter().partition(|(k, _)| k.contains("261207"));
                if u.contains("page_token=") { json!({"snapshots": b, "next_page_token": null}) } else { json!({"snapshots": a, "next_page_token": "p2"}) }
            } else {
                json!({"option_contracts": cons, "next_page_token": null})
            };
            Ok((200, b.to_string().into_bytes()))
        };
        assert!(chain("qqq", "D", "T", &mut get, now).is_err(), "소문자 = 거부");
        let (j, seq) = chain("QQQ", "D", "T", &mut get, now).unwrap();
        assert_eq!(seq, "2026-12-07T14:59:50Z", "가장 늦은 호가 시각 = 610 % 60");
        assert_eq!(gets.len(), 4, "주식 1 + 시세 2쪽 + 미결제 1");
        assert!(gets[1].contains("expiration_date_lte=2027-02-25") && gets[1].contains("strike_price_gte=420.00"), "{}", gets[1]);
        let d = &j["data"];
        let row = |s: &str| d["options"].as_array().unwrap().iter().find(|x| x["option"] == s).unwrap().clone();
        let (c, p) = (row("QQQ261211C00600000"), row("QQQ261211P00600000"));
        // ATM r=0: C = F(2N(σ√T/2)−1) · C=1.1·F=600·T=4.2503일 → σ = .04259 (알파카 iv .24 는 버림)
        let iv = c["iv"].as_f64().unwrap();
        assert!(c["iv"] == p["iv"] && (iv - 0.04259).abs() < 1e-4, "{iv}");
        assert!(c["gamma"] == p["gamma"] && c["gamma"].as_f64().unwrap() > 0.0 && (c["delta"].as_f64().unwrap() - p["delta"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        assert_eq!((d["last_trade_time"].as_str(), d["options"].as_array().unwrap().len()), (Some("2026-12-07T09:59:30"), 12));
        assert_eq!(d["options"][0]["option"], "QQQ261207C00590000");
        assert_eq!((d["options"][0]["open_interest"].as_f64(), d["options"][0]["last_trade_time"].as_str()), (Some(1590.0), Some("2026-12-07T09:58:00")));
        let s = crate::cboe_summary::summarize(d, now).unwrap();
        assert_eq!(s["src"], "Alpaca 지연");
        let eq = &s["eq"];
        assert_eq!(eq["k"].as_array().unwrap().len(), 3);
        assert_eq!(eq["curve"].as_array().unwrap().len(), 81);
        let vs = eq["front"]["vol_share"].as_f64().unwrap();
        assert!((vs - 0.5).abs() < 1e-12, "두 만기 거래량 같음 = 반 · {vs}");
        assert!(eq["front"]["gamma_share"].as_f64().unwrap() > 0.49);
        assert!(s["gamma"]["n"].as_i64() == Some(12) && s["expiries"].as_array().unwrap().len() == 2);
        // CBOE 요약에는 덧칸이 안 붙는다
        let mut c = d.clone();
        c.as_object_mut().unwrap().remove("src");
        assert!(crate::cboe_summary::summarize(&c, now).unwrap().get("eq").is_none());
    }
}
