//! 아홉째 조각(2026-11-22): 요청 때 바이낸스 REST 를 부르는 주소 -- 바깥 요청은 전부 model::fetch_binance(→ binance_get 한 문 · RTSERVE_REST 있을 때만).
//! 원본(전부 Read 로 읽은 줄): api_trend(server.py:2743~2760) · trend_rule.trend_payload(dashboard/trend_rule.py:22~68) ·
//!   api_swing_lines(server.py:2762~2794) · swing_lines.swing_state(dashboard/swing_lines.py:17~44) · api_cycle_path(server.py:4820~4845) · fetch_binance_json(1531~1551) · swr_cached(1482~1517) · STALE_GRACE_SECONDS 600(1040).
//! 시험: tests/rest_parity.rs(정답지 = tools/gen_rest_fixture.py · 127.0.0.1 가짜 REST).

use std::sync::Arc;

use serde_json::{json, Value};

use crate::model::fetch_binance;
use crate::py::{round_nd, PyErr, R, V};
use crate::{http_exc, server_error, Config, Handler, Req, Resp, MARKET_ASSETS};

pub fn routes(p: &str) -> Vec<(&'static str, Handler)> {
    let h: Handler = match p {
        "/api/trend" => api_trend,
        "/api/cycle-path" => api_cycle_path,
        "/api/swing-lines" => api_swing_lines,
        "/api/trend-tex" => api_trend_tex,
        _ => return Vec::new(),
    };
    vec![("GET", h)]
}

fn market_symbol(asset: &str) -> Option<&'static str> {
    MARKET_ASSETS.iter().position(|a| *a == asset).map(|i| crate::hub::MARKET_SYMBOL[i])
}

fn klines(cfg: &Config, q: &str, reason: &str) -> R<Vec<Value>> {
    let v = fetch_binance(cfg, &format!("{}/fapi/v1/klines?{q}", cfg.rest), Some(reason)).map_err(PyErr)?;
    v.and_then(|v| v.as_array().cloned()).ok_or_else(|| PyErr(format!("TypeError: '{}' object is not iterable", "NoneType")))
}

fn f64_of(v: &Value) -> f64 {
    v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())).unwrap_or(f64::NAN)
}

// ───────────────────────── /api/trend ─────────────────────────

const LOOKBACKS: [usize; 5] = [7, 14, 28, 56, 90];
const F1_LOOKBACKS: [usize; 4] = [7, 14, 21, 28];

/// trend_rule.trend_payload(22~68) -- 합은 파이썬 sum(왼쪽부터) · log·sqrt = libm(파이썬 math 와 같은 함수)
pub fn trend_payload(c: &[f64], ct: &[i64]) -> V { trend_payload_n(c, ct, 50) }
/// 12-08 자산별 튜닝(docs/experiments/chart_indicators_tuned_per_asset_20261208.md): 일봉 SMA 길이 -- BTC 100(시험 통과 후보) · 나머지 50
/// 12-08 사용자 «통과 안 해도 반영»: SOXL 30 · QQQ 20(둘 다 미통과 · rtui 칩 이름에 «미통과») -- rtui ovl::par smad 와 같게
pub fn sma_days(asset: &str) -> usize { match asset { "btc" => 100, "soxl" => 30, "qqq" => 20, _ => 50 } }
/// trend_payload + «sma50» 칸 길이 sn(키 이름은 그대로 · 길이는 sma_n)
pub fn trend_payload_n(c: &[f64], ct: &[i64], sn: usize) -> V {
    let n = c.len();
    let need = 90 + 2;
    if n < need || c.iter().any(|x| !(*x > 0.0)) {
        return json!({"ok": false, "reason": format!("일봉이 모자랍니다 ({n}/{need})")});
    }
    let votes: Vec<V> = LOOKBACKS.iter().map(|&l| json!({"L": l, "up": c[n - 1] > c[n - 1 - l], "ref_now": c[n - 1 - l], "flip_price": c[n - l]})).collect();
    let ups = LOOKBACKS.iter().filter(|&&l| c[n - 1] > c[n - 1 - l]).count();
    let signal = LOOKBACKS.iter().map(|&l| if c[n - 1] > c[n - 1 - l] { 1i64 } else { -1 }).sum::<i64>() as f64 / 5.0;
    let rets: Vec<f64> = (n - 20..n).map(|i| (c[i] / c[i - 1]).ln()).collect();
    let mu = rets.iter().fold(0.0, |a, r| a + r) / 20.0;
    let vol_ann = (rets.iter().fold(0.0, |a, r| a + (r - mu) * (r - mu)) / 19.0).sqrt() * 365f64.sqrt();
    let size = if vol_ann > 0.0 { let v = signal * 0.5 / vol_ann; let m = if v < 2.0 { v } else { 2.0 }; if m > -2.0 { m } else { -2.0 } } else { 0.0 };
    let sig_at = |i: usize| LOOKBACKS.iter().map(|&l| if c[i] > c[i - l] { 1i64 } else { -1 }).sum::<i64>();
    let sgn = if signal > 0.0 { 1 } else { -1 };
    let mut age = 0;
    for i in (90..n).rev() {
        if (if sig_at(i) > 0 { 1 } else { -1 }) != sgn {
            break;
        }
        age += 1;
    }
    let cmp = |a: f64, b: f64| (a > b) as i64 - (a < b) as i64;
    let f1v: Vec<V> = F1_LOOKBACKS.iter().map(|&l| json!({"L": l, "s": cmp(c[n - 1], c[n - 1 - l]), "ref_now": c[n - 1 - l]})).collect();
    let f1s: i64 = F1_LOOKBACKS.iter().map(|&l| cmp(c[n - 1], c[n - 1 - l])).sum();
    let f1 = json!({"signal": (f1s > 0) as i64 - (f1s < 0) as i64,
        "ups": F1_LOOKBACKS.iter().filter(|&&l| cmp(c[n - 1], c[n - 1 - l]) > 0).count(),
        "downs": F1_LOOKBACKS.iter().filter(|&&l| cmp(c[n - 1], c[n - 1 - l]) < 0).count(), "votes": f1v});
    let sma50: Vec<V> = ((sn - 1).max(n - 14)..n).map(|i| json!({"t": ct[i], "v": round_nd(c[i + 1 - sn..=i].iter().fold(0.0, |a, x| a + x) / sn as f64, 6), "c": c[i]})).collect();
    let mut out = json!({"ok": true, "signal": round_nd(signal, 1), "ups": ups, "n_votes": 5, "votes": votes, "close": c[n - 1], "asof_ms": ct[n - 1],
        "vol_ann": round_nd(vol_ann, 4), "size": round_nd(size, 3), "age_days": age, "lookbacks": LOOKBACKS, "f1": f1, "sma50": sma50});
    if sn != 50 { out["sma_n"] = json!(sn); } // 50 이면 원본 모양 그대로
    out
}

fn api_trend(cfg: &Config, req: &Req) -> Resp {
    let asset = req.q("asset").filter(|a| !a.is_empty()).unwrap_or("eth").to_lowercase();
    let Some(sym) = market_symbol(&asset) else { return http_exc(400, Some("unsupported_asset"), &[]) };
    // 12-08 rtui 지표 팝업에서 사용자가 바꾼 일봉 SMA 길이(&sma=N · 2..=100 · 일봉 120개 중 마감봉) -- 없으면 자산별 기본(sma_days)
    let sn = match req.q("sma") { None => sma_days(&asset), Some(t) => match t.parse::<usize>() { Ok(n) if (2..=100).contains(&n) => n, _ => return http_exc(400, Some("bad_sma"), &[]) } };
    let key = if sn == sma_days(&asset) { format!("trend_{asset}_1d") } else { format!("trend_{asset}_1d_s{sn}") };
    let c = cfg.clone();
    let r = cfg.swr.get(&key, 300.0, 600.0, Arc::new(move || {
        let raw = klines(&c, &format!("symbol={sym}&interval=1d&limit=120"), "trend_upstream_error")?;
        let now_ms = (c.now)() * 1000.0;
        let done: Vec<&Value> = raw.iter().filter(|r| (r[6].as_i64().unwrap_or(i64::MAX) as f64) < now_ms).collect();
        Ok(trend_payload_n(&done.iter().map(|r| f64_of(&r[4])).collect::<Vec<_>>(), &done.iter().map(|r| r[6].as_i64().unwrap_or(0) + 1).collect::<Vec<_>>(), sn))
    }));
    // 원본 except Exception → {"ok": False, "reason": f"{type}: {exc}"}
    Resp::json(&r.unwrap_or_else(|PyErr(m)| json!({"ok": false, "reason": m})))
}

// ───────────────────────── /api/trend-tex ─────────────────────────
// 2026-12-03 «하락의 결»(사용자 시안 B): 하락 추세(4h·24h 둘 다 −)에서 지난 24h 변동성 / 직전 720 정시의 중앙값.
//   > 1.25 = 요란한 하락(4~12h 되돌림 쪽) · < 0.8 = 조용한 하락(이어짐 쪽). 근거 docs/experiments/trend_lowvol_deep_20261203.md · volatile_downtrend_bounce_20261203.md
//   (연구는 1분봉 · 여기는 5분봉 31일 -- 다른 코인 5분 표본 B 에서 같은 결과). 검정한 4코인만.

const TEX_ASSETS: [&str; 4] = ["eth", "btc", "sol", "xrp"];
const B5: i64 = 300_000;

/// 5분봉(열린 시각 t·종가 c, 오름차순) → 마지막 «다 닫힌 정시» 상태. now_ms 이후에 닫히는 봉은 안 쓴다.
pub fn tex_payload(t: &[i64], c: &[f64], now_ms: f64) -> V {
    let n = t.len();
    let Some(i) = (0..n).rev().find(|&i| ((t[i] + B5) as f64) <= now_ms && (t[i] + B5) % 3_600_000 == 0) else { return json!({"ok": false, "reason": "정시 봉 없음"}) };
    let need = 12 * 720 + 288 + 1;
    if i < need || (t[i] - t[i - need]) != need as i64 * B5 || c[i - need..=i].iter().any(|x| !(*x > 0.0)) {
        return json!({"ok": false, "reason": format!("5분봉이 모자라거나 끊김 ({i}/{need})")});
    }
    let rv = |j: usize| (j - 287..=j).map(|k| (c[k] / c[k - 1]).ln().powi(2)).sum::<f64>().sqrt();
    let mut w: Vec<f64> = (1..=720).map(|k| rv(i - 12 * k)).collect();
    w.sort_by(f64::total_cmp);
    let ratio = rv(i) / w[360];
    let (r4, r24) = (c[i] / c[i - 48] - 1.0, c[i] / c[i - 288] - 1.0);
    let state = if !(r4 < 0.0 && r24 < 0.0) { "none" } else if ratio > 1.25 { "loud" } else if ratio < 0.8 { "quiet" } else { "mid" };
    json!({"ok": true, "state": state, "ratio": round_nd(ratio, 3), "r4_bp": round_nd(r4 * 1e4, 1), "r24_bp": round_nd(r24 * 1e4, 1), "asof": t[i] + B5})
}

fn api_trend_tex(cfg: &Config, req: &Req) -> Resp {
    let asset = req.q("asset").filter(|a| !a.is_empty()).unwrap_or("eth").to_lowercase();
    if !TEX_ASSETS.contains(&asset.as_str()) { return Resp::json(&json!({"ok": false, "reason": "검정한 코인 아님"})); }
    let Some(sym) = market_symbol(&asset) else { return http_exc(400, Some("unsupported_asset"), &[]) };
    let c = cfg.clone();
    // ponytail: 5분봉 1500 × 7번(31일+) 을 10분마다 -- 가중치 70/10분. 상태는 정시에만 바뀌니 더 아끼려면 정시 경계에 맞춰 캐시
    let r = cfg.swr.get(&format!("trendtex_{asset}"), 600.0, 1200.0, Arc::new(move || {
        let mut rows: Vec<(i64, f64)> = Vec::new();
        let mut end: Option<i64> = None;
        for _ in 0..7 {
            let q = format!("symbol={sym}&interval=5m&limit=1500{}", end.map_or(String::new(), |e| format!("&endTime={e}")));
            let raw = klines(&c, &q, "trend_tex_upstream_error")?;
            let Some(first) = raw.first().and_then(|r| r[0].as_i64()) else { break };
            rows.extend(raw.iter().filter_map(|r| Some((r[0].as_i64()?, f64_of(&r[4])))));
            end = Some(first - 1);
        }
        rows.sort_by_key(|r| r.0);
        rows.dedup_by_key(|r| r.0);
        let (t, cl): (Vec<i64>, Vec<f64>) = rows.into_iter().unzip();
        Ok(tex_payload(&t, &cl, (c.now)() * 1000.0))
    }));
    Resp::json(&r.unwrap_or_else(|PyErr(m)| json!({"ok": false, "reason": m})))
}

// ───────────────────────── /api/cycle-path ─────────────────────────

/// orders.py:347~353 MANUAL_EXEC_SYMBOLS 값(eth = env DASHBOARD_MANUAL_EXEC_SYMBOL 또는 ETHUSDT)
fn exec_symbols() -> Vec<String> {
    let eth = std::env::var("DASHBOARD_MANUAL_EXEC_SYMBOL").ok().map(|s| s.trim().to_uppercase()).filter(|s| !s.is_empty()).unwrap_or("ETHUSDT".into());
    [eth.as_str(), "SOLUSDC", "XRPUSDC", "BTCUSDC", "SNDKUSDT", "SOXLUSDT"].iter().map(|s| s.to_string()).collect()
}

/// 파이썬 int(글자): 앞뒤 공백 · 부호 · 숫자 사이 밑줄 하나 -- 범위 밖(i64 넘침)은 None(부르는 쪽 범위 검사와 같은 400)
pub fn py_int(s: &str) -> Option<i64> {
    let t = s.trim();
    let (neg, d) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    let b = d.as_bytes();
    if b.is_empty() || !b[0].is_ascii_digit() || !b[b.len() - 1].is_ascii_digit() || d.contains("__") || !b.iter().all(|c| c.is_ascii_digit() || *c == b'_') {
        return None;
    }
    let v: i64 = d.replace('_', "").parse().ok()?;
    Some(if neg { -v } else { v })
}

fn api_cycle_path(cfg: &Config, req: &Req) -> Resp {
    let symbol = req.q("symbol").unwrap_or("").to_uppercase();
    if !crate::hub::MARKET_SYMBOL.contains(&symbol.as_str()) && !exec_symbols().contains(&symbol) {
        return http_exc(400, Some("unsupported_symbol"), &[]);
    }
    let raw = req.q("start").filter(|s| !s.is_empty()).unwrap_or("0");
    let now_ms = ((cfg.now)() * 1000.0) as i64;
    let start = match py_int(raw) {
        Some(s) if now_ms - 30 * 86_400_000 <= s && s <= now_ms => s,
        // 숫자 꼴인데 i64 를 넘는 값도 범위 밖 = 같은 bad_start
        _ => return http_exc(400, Some("bad_start"), &[]),
    };
    let span_min = (now_ms - start) as f64 / 60_000.0;
    let interval = if span_min <= 1490.0 { "1m" } else if span_min <= 7450.0 { "5m" } else { "15m" };
    let c = cfg.clone();
    let sym = symbol.clone();
    // ponytail: 원본처럼 swr 키에 start(ms)가 들어가 키 수 상한·정리 없음 -- 화면은 순환 첫 체결 시각 하나를 보낸다(§9-1)
    let r = cfg.swr.get(&format!("cycle_path:{symbol}:{start}"), 20.0, 0.0, Arc::new(move || {
        let raw = klines(&c, &format!("symbol={sym}&interval={interval}&startTime={start}&limit=1500"), "cycle_path_upstream_error")?;
        Ok(json!({"ok": true, "interval": interval, "rows": raw.iter().map(|r| json!([r[0].as_i64().unwrap_or(0), f64_of(&r[4])])).collect::<Vec<_>>()}))
    }));
    match r {
        Ok(v) => Resp::json(&v),
        // 원본 except web.HTTPException → {"ok": False, "reason": exc.reason, "rows": []} · 그 밖 예외(연결 실패 등)는 500 · RestOff 는 «못 받음» 갈래로
        Err(PyErr(m)) if m.starts_with("HTTP") => Resp::json(&json!({"ok": false, "reason": m.split_once(": ").map_or(m.as_str(), |x| x.1), "rows": []})),
        Err(PyErr(m)) if m.starts_with("RestOff") => Resp::json(&json!({"ok": false, "reason": m, "rows": []})),
        Err(_) => server_error(),
    }
}

// ───────────────────────── /api/swing-lines ─────────────────────────

const SWING_N: usize = 50;
/// 12-08 자산별 튜닝(docs/experiments/chart_indicators_tuned_per_asset_20261208.md): SOXL 1h N10 · 30m N20(시험 통과) · 나머지 50
pub fn swing_n(asset: &str, tf: &str) -> usize { match (asset, tf) { ("soxl", "1h") => 10, ("soxl", "30m") => 20, _ => SWING_N } }

/// swing_lines._pivots: 봉 p 가 앞뒤 sn봉(양끝 포함) 최고(최저)와 같으면 참
fn pivots(x: &[f64], high: bool, sn: usize) -> Vec<bool> {
    let n = x.len();
    let mut out = vec![false; n];
    for p in sn..n.saturating_sub(sn) {
        let w = &x[p - sn..=p + sn];
        let e = if high { w.iter().cloned().fold(f64::NEG_INFINITY, f64::max) } else { w.iter().cloned().fold(f64::INFINITY, f64::min) };
        out[p] = x[p] == e;
    }
    out
}

/// swing_lines.swing_state(25~44)
pub fn swing_state(h: &[f64], l: &[f64], c: &[f64], t: &[i64]) -> V { swing_state_n(h, l, c, t, SWING_N) }
pub fn swing_state_n(h: &[f64], l: &[f64], c: &[f64], t: &[i64], sn: usize) -> V {
    let (ph, pl) = (pivots(h, true, sn), pivots(l, false, sn));
    let (mut top, mut btm, mut trend, mut last): (Option<(f64, V)>, Option<(f64, V)>, i64, V) = (None, None, 0, V::Null);
    for i in 0..c.len() {
        if i >= sn {
            let p = i - sn;
            if ph[p] {
                top = Some((h[p], json!({"price": h[p], "pivot_t": t[p], "known_t": t[i]})));
            }
            if pl[p] {
                btm = Some((l[p], json!({"price": l[p], "pivot_t": t[p], "known_t": t[i]})));
            }
        }
        if let Some((px, _)) = top.as_ref().filter(|(px, _)| c[i] > *px) {
            last = json!({"dir": 1, "kind": if trend == -1 { "CHoCH" } else { "BOS" }, "level": *px, "t": t[i]});
            (top, trend) = (None, 1);
        }
        if let Some((px, _)) = btm.as_ref().filter(|(px, _)| c[i] < *px) {
            last = json!({"dir": -1, "kind": if trend == 1 { "CHoCH" } else { "BOS" }, "level": *px, "t": t[i]});
            (btm, trend) = (None, -1);
        }
    }
    let v = |x: Option<(f64, V)>| x.map_or(V::Null, |x| x.1);
    json!({"hi": v(top), "lo": v(btm), "last_break": last, "trend": trend, "asof_t": t.last()})
}

/// «2h.20,30m.100» → [(tf, N)] -- 12-08 자산별 튜닝 스윙(rtui ovl::par sw) · tf 는 바이낸스 간격 5종 · N 1~200 · 최대 2개 · 틀리면 None
pub fn parse_sw(q: &str) -> Option<Vec<(String, usize)>> {
    let v: Vec<(String, usize)> = q.split(',').map(|x| {
        let (tf, n) = x.split_once('.')?;
        let n: usize = n.parse().ok().filter(|n| (1..=200).contains(n))?;
        ["15m", "30m", "1h", "2h", "4h"].contains(&tf).then(|| (tf.to_string(), n))
    }).collect::<Option<_>>()?;
    (!v.is_empty() && v.len() <= 2 && (v.len() < 2 || v[0].0 != v[1].0)).then_some(v)
}

fn api_swing_lines(cfg: &Config, req: &Req) -> Resp {
    let asset = req.q("asset").filter(|a| !a.is_empty()).unwrap_or("eth").to_lowercase();
    let Some(sym) = market_symbol(&asset) else { return http_exc(400, Some("unsupported_asset"), &[]) };
    let sws = match req.q("sw").filter(|q| !q.is_empty()) {
        None => ["1h", "30m"].map(|tf| (tf.to_string(), swing_n(&asset, tf))).to_vec(),
        Some(q) => match parse_sw(q) { Some(v) => v, None => return http_exc(400, Some("bad_sw"), &[]) },
    };
    let key = format!("swing_{asset}_{}", sws.iter().map(|(t, n)| format!("{t}.{n}")).collect::<Vec<_>>().join(","));
    let c = cfg.clone();
    let r = cfg.swr.get(&key, 60.0, 600.0, Arc::new(move || {
        let mut out = serde_json::Map::new();
        out.insert("ok".into(), json!(true));
        let now_ms = (c.now)() * 1000.0;
        let mut errs = Vec::new();
        for (tf, sn) in &sws {
            let (tf, sn) = (tf.as_str(), *sn);
            // 원본 except Exception → out[tf] = None · f"{tf}: {type(exc).__name__}" (한쪽 실패가 다른 쪽 선을 지우지 않게)
            let raw = match klines(&c, &format!("symbol={sym}&interval={tf}&limit=1000"), "swing_upstream_error") {
                Ok(r) => r,
                Err(PyErr(m)) => {
                    out.insert(tf.into(), V::Null);
                    errs.push(format!("{tf}: {}", m.split(':').next().unwrap_or("")));
                    continue;
                }
            };
            let done: Vec<&Value> = raw.iter().filter(|r| (r[6].as_i64().unwrap_or(i64::MAX) as f64) < now_ms).collect();
            let col = |k: usize| done.iter().map(|r| f64_of(&r[k])).collect::<Vec<_>>();
            out.insert(tf.into(), swing_state_n(&col(2), &col(3), &col(4), &done.iter().map(|r| r[6].as_i64().unwrap_or(0) + 1).collect::<Vec<_>>(), sn));
        }
        if errs.len() == sws.len() {
            return Err(PyErr(format!("RuntimeError: {}", errs.join("; "))));
        }
        if !errs.is_empty() {
            out.insert("partial".into(), json!(errs));
        }
        Ok(V::Object(out))
    }));
    Resp::json(&r.unwrap_or_else(|PyErr(m)| json!({"ok": false, "reason": m})))
}

#[cfg(test)]
mod tests {
    use super::*;
    /// 스윙 sw= 입력 검사(신뢰 경계): 바이낸스 간격 5종 · N 1~200 · 2개까지 · 같은 tf 두 번 안 됨
    #[test]
    fn parse_sw_bounds() {
        assert_eq!(parse_sw("2h.20,30m.100"), Some(vec![("2h".into(), 20), ("30m".into(), 100)]));
        assert_eq!(parse_sw("15m.10"), Some(vec![("15m".into(), 10)]));
        for bad in ["", "1h", "1h.0", "1h.201", "3h.10", "1h.10,1h.20", "1h.10,30m.10,15m.10", "1h.x", "../.10", "1h.10,"] { assert_eq!(parse_sw(bad), None, "{bad:?}"); }
    }
    #[test]
    fn py_int_like_python() {
        use super::py_int;
        for (s, w) in [("12", Some(12)), (" 12 ", Some(12)), ("+5", Some(5)), ("-5", Some(-5)), ("1_000", Some(1000)), ("1__0", None), ("_1", None), ("1_", None), ("", None), ("1.0", None), ("abc", None), ("99999999999999999999", None)] {
            assert_eq!(py_int(s), w, "{s:?}");
        }
    }

    /// 하락의 결: 합성 5분봉 -- 평소 변동 σ, 마지막 24h 만 k배 · 마지막 24h 내림 → 상태 · 덜 닫힌 정시는 안 씀 · 모자라면 ok false
    #[test]
    fn trend_tex() {
        let mk = |k_last: f64, drift: f64| {
            let n = 12 * 720 + 288 + 400;
            let t: Vec<i64> = (0..n as i64).map(|i| 1_790_812_800_000 + i * B5).collect();
            let mut c = vec![2000.0f64];
            for i in 1..n { let s = if i >= n - 288 - 40 { k_last } else { 1.0 }; let z = if i % 2 == 0 { 1.0 } else { -1.0 }; c.push(c[i - 1] * (z * 2e-3 * s + drift).exp()); }
            (t, c)
        };
        let now = |t: &[i64]| (*t.last().unwrap() + B5) as f64;
        let (t, c) = mk(1.6, -2e-4);
        let v = tex_payload(&t, &c, now(&t));
        assert_eq!(v["state"], "loud", "{v}");
        assert!((v["ratio"].as_f64().unwrap() - 1.6).abs() < 0.05, "{v}");
        let (t, c) = mk(0.5, -2e-4);
        assert_eq!(tex_payload(&t, &c, now(&t))["state"], "quiet");
        let (t, c) = mk(1.0, -2e-4);
        assert_eq!(tex_payload(&t, &c, now(&t))["state"], "mid");
        let (t, c) = mk(1.6, 2e-4);
        assert_eq!(tex_payload(&t, &c, now(&t))["state"], "none"); // 상승 추세
        // asof = 마지막 다 닫힌 정시(지금 시각 안 넘음)
        let v = tex_payload(&t, &c, now(&t) - 1.0);
        assert!(v["asof"].as_i64().unwrap() as f64 <= now(&t) - 1.0 && v["asof"].as_i64().unwrap() % 3_600_000 == 0);
        assert_eq!(tex_payload(&t[..500], &c[..500], now(&t))["ok"], false);
        // 실자료 대조(있을 때만): TEX_5M_JSON = [[열린 시각, 종가], ...] -- 연구 rtresearch trendvol now 의 5분 판과 같은 값이어야
        if let Ok(p) = std::env::var("TEX_5M_JSON") {
            let v: Vec<(i64, f64)> = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
            let (t, c): (Vec<i64>, Vec<f64>) = v.into_iter().unzip();
            for (asof, want) in [(1_795_518_000_000i64, "loud"), (1_795_950_000_000, "quiet")] {
                let r = tex_payload(&t, &c, asof as f64);
                eprintln!("asof {asof} → {r}");
                assert_eq!((r["asof"].as_i64().unwrap(), r["state"].as_str().unwrap()), (asof, want));
            }
        }
    }
}
