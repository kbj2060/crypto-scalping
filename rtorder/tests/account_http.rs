//! 계좌 조회 동시화(2026-11-21 여섯째 조각 E): 실제 `Binance`(HTTP) 로 127.0.0.1 가짜 서버에 fetch_account 를 보내 --
//! 원본 정답지(tests/fixtures/desk_fixture.json 의 account 사례 · 파이썬 fetch_account + gather)와 «같은 요청 집합(순서 무관)» · «같은 스냅숏».
include!("common/server.rs");

use rtorder::account::{fetch_account, DEFAULT_TRADE_LIMIT};
use rtorder::http::Binance;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::Arc;

fn qmap(q: &str) -> Map<String, Value> {
    q.split('&').filter(|x| !x.is_empty()).filter_map(|kv| kv.split_once('=')).filter(|(k, _)| !["recvWindow", "timestamp", "signature"].contains(k))
        .map(|(k, v)| (k.to_string(), json!(v))).collect()
}

#[tokio::test]
async fn concurrent_fetch_account_same_request_set_and_snapshot_as_python() {
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/desk_fixture.json")).unwrap()).unwrap();
    let mut n = 0;
    // trades_fail_one(429)은 뺀다: 정답지 생성기가 밴 판정을 상수로 막아 두어 원본은 뒤 요청을 보내지만, 실제로는(Rust·원본 모두) 429 기록 뒤 요청이 밴으로 막힌다
    for name in ["normal_usdc", "multi_assets", "orders_fail", "fold_truncated_resync", "fold_flip_both"] {
        let c = fx["account"].as_array().unwrap().iter().find(|c| c["name"] == name).unwrap();
        let routes: HashMap<String, Value> = c["in"]["routes"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let srv = serve(Arc::new(move |g: &Got| {
            let (path, q) = g.target.split_once('?').unwrap_or((&g.target, ""));
            let m = qmap(q);
            let key = match (m.get("symbol").and_then(Value::as_str), path) {
                (Some(s), "/fapi/v1/userTrades" | "/fapi/v1/openOrders") => format!("{path}?{s}"),
                _ => path.to_string(),
            };
            let r = routes.get(&key).or(routes.get(path)).cloned().unwrap_or(json!({"__status__": 599, "__body__": {"msg": "각본 없음"}}));
            let (status, body) = match r.get("__status__") {
                Some(s) => (s.as_u64().unwrap() as u16, r["__body__"].clone()),
                None => (200, r),
            };
            Act::Send { status, ctype: "application/json".into(), body: body.to_string(), headers: vec![] }
        }));
        local_only(&srv.base);
        let ban = std::env::temp_dir().join(format!("rtorder_account_http_{}_{n}", std::process::id()));
        let _ = std::fs::remove_file(&ban);
        let mut bx = Binance::new(&srv.base, "test_key", "test_secret", std::time::Duration::from_secs(5), ban.clone());
        bx.clock = Arc::new(|| 1_800_000_000.0);
        let syms: Vec<String> = c["in"]["symbols"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().into()).collect();
        let out = fetch_account(&mut bx, &syms, "USDC", DEFAULT_TRADE_LIMIT).await.unwrap();
        // 스냅숏 = 원본과 같다(수는 값으로)
        assert_eq!(norm(&out), norm(&c["out"]), "{name}: 스냅숏");
        // 요청 집합 = 원본과 같다(동시에 보내므로 순서는 안 본다)
        let mut got: Vec<String> = srv.log.lock().unwrap().iter().map(|g| { let (p, q) = g.target.split_once('?').unwrap_or((&g.target, "")); json!([p, qmap(q)]).to_string() }).collect();
        let mut want: Vec<String> = c["calls"].as_array().unwrap().iter().map(|x| x.to_string()).collect();
        got.sort();
        want.sort();
        assert_eq!(got, want, "{name}: 요청 집합");
        let _ = std::fs::remove_file(&ban);
        n += 1;
    }
    assert_eq!(n, 5);
}

/// 수를 f64 로 맞춰 비교(파이썬 int/float 표기 차이 무시).
fn norm(v: &Value) -> Value {
    match v {
        Value::Number(n) => json!(n.as_f64().unwrap()),
        Value::Array(a) => Value::Array(a.iter().map(norm).collect()),
        Value::Object(m) => Value::Object(m.iter().map(|(k, x)| (k.clone(), norm(x))).collect()),
        x => x.clone(),
    }
}

/// 열린 포지션의 entry_at(account.rs `set_entry_at`) -- 2026-11-30 PR 200 양성 대조에서 아무 시험도 못 잡은 경로.
/// 같은 측면에 잘린 열린 왕복(truncated_open)과 안 잘린 열린 왕복이 같이 있으면 **안 잘린 쪽**(시각 순서와 무관 · setdefault) · 잘린 것뿐이면 그것 · 없으면 updated_at.
/// 둘이 같이 생기는 실제 경우 = 7일 창 안에서 단방향↔헤지 모드를 바꿨다: positionSide LONG 묶음은 창이 잘라(첫 체결이 매도) 맞춰 보기 실패 → 전부 잘림 · BOTH 묶음의 롱은 안 잘림.
#[tokio::test]
async fn entry_at_prefers_untruncated_open_trip_then_truncated_then_updated_at() {
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/desk_fixture.json")).unwrap()).unwrap();
    let base = fx["account"].as_array().unwrap().iter().find(|c| c["name"] == "normal_usdc").unwrap()["in"]["routes"].clone();
    const T: i64 = 1_799_990_000_000;
    let fill = |side: &str, qty: &str, dt: i64, ps: &str| json!({"symbol": "ETHUSDC", "side": side, "qty": qty, "price": "2400", "realizedPnl": "0", "commission": "0",
                                                                 "time": T + dt, "id": T + dt, "positionSide": ps, "maker": true});
    let risk = json!([{"symbol": "ETHUSDC", "positionSide": "LONG", "positionAmt": "0.25", "entryPrice": "2400", "markPrice": "2400", "liquidationPrice": "0", "leverage": "10",
                       "notional": "600", "unRealizedProfit": "0", "updateTime": T + 9_000},
                      {"symbol": "ETHUSDC", "positionSide": "SHORT", "positionAmt": "-0.1", "entryPrice": "2400", "markPrice": "2400", "liquidationPrice": "0", "leverage": "10",
                       "notional": "-240", "unRealizedProfit": "0", "updateTime": T + 9_777}]);
    // (이름, 체결, 롱 entry_at 이 되어야 할 진입 시각(T+)) -- 잘린 LONG 묶음: 매도 0.1 → 매수 0.3(닫힘 0.1 + 열림 0.2)
    let cases = [
        ("cut_newer", vec![fill("SELL", "0.1", 1_000, "LONG"), fill("BUY", "0.3", 3_000, "LONG"), fill("BUY", "0.05", 2_000, "BOTH")], 2_000),
        ("cut_older", vec![fill("SELL", "0.1", 1_000, "LONG"), fill("BUY", "0.3", 2_000, "LONG"), fill("BUY", "0.05", 3_000, "BOTH")], 3_000),
        ("cut_only", vec![fill("SELL", "0.1", 1_000, "LONG"), fill("BUY", "0.3", 2_000, "LONG")], 2_000),
    ];
    for (n, (name, fills, want)) in cases.into_iter().enumerate() {
        let mut routes = base.clone();
        routes["/fapi/v2/positionRisk"] = risk.clone();
        routes["/fapi/v1/userTrades?ETHUSDC"] = json!(fills);
        routes["/fapi/v1/openOrders?ETHUSDC"] = json!([]);
        let srv = serve(Arc::new(move |g: &Got| {
            let (path, q) = g.target.split_once('?').unwrap_or((&g.target, ""));
            let key = match qmap(q).get("symbol").and_then(Value::as_str) {
                Some(s) if path != "/fapi/v2/positionRisk" => format!("{path}?{s}"),
                _ => path.to_string(),
            };
            let body = routes.get(&key).or(routes.get(path)).cloned().unwrap_or(json!({"__missing__": key}));
            Act::Send { status: 200, ctype: "application/json".into(), body: body.to_string(), headers: vec![] }
        }));
        local_only(&srv.base);
        let ban = std::env::temp_dir().join(format!("rtorder_entry_at_{}_{n}", std::process::id()));
        let _ = std::fs::remove_file(&ban);
        let mut bx = Binance::new(&srv.base, "test_key", "test_secret", std::time::Duration::from_secs(5), ban.clone());
        bx.clock = Arc::new(|| 1_800_000_000.0);
        let out = fetch_account(&mut bx, &["ETHUSDC".to_string()], "USDC", DEFAULT_TRADE_LIMIT).await.unwrap();
        let _ = std::fs::remove_file(&ban);
        let trades = out["trades"].as_array().unwrap();
        let open: Vec<(i64, bool)> = trades.iter().filter(|t| t["closed"] == json!(false)).map(|t| (t["entry_time"].as_i64().unwrap() - T, t.get("truncated_open") == Some(&json!(true)))).collect();
        let entry_of = |dt: i64| trades.iter().find(|t| t["entry_time"] == json!(T + dt)).unwrap()["entry_at"].clone();
        let pos = |side: &str| out["positions"].as_array().unwrap().iter().find(|p| p["side"] == side).unwrap().clone();
        assert_eq!(pos("LONG")["entry_at"], entry_of(want), "{name}: 열린 왕복 {open:?}");
        if name != "cut_only" {
            assert!(open.contains(&(want, false)) && open.iter().any(|o| o.1), "{name}: 잘린·안 잘린 열린 왕복이 같이 있어야 이 시험이 그 갈래를 본다 {open:?}");
        }
        assert_eq!(pos("SHORT")["entry_at"], pos("SHORT")["updated_at"], "{name}: 열린 왕복 없음 = updated_at");
    }
}

/// 계좌 캐시 나이는 단조 시계로(원본 swr = time.monotonic) -- 2026-11-30 개발기 WSL2 벽시계가 30초마다 −2.9초 뛰는 것 실측.
/// 캐시를 채운 뒤 실제로 수명(0.2초)보다 오래 지났는데 벽시계는 2.9초 뒤로 갔다: 옛 판(벽시계 나이 −2.9초)은 묵은 값을 그대로 줬다 → 새로 읽어야 한다.
#[tokio::test]
async fn wall_clock_step_back_keeps_account_cache_ttl() {
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/desk_fixture.json")).unwrap()).unwrap();
    let routes = fx["account"].as_array().unwrap().iter().find(|c| c["name"] == "normal_usdc").unwrap()["in"]["routes"].clone();
    let srv = serve(Arc::new(move |g: &Got| {
        let (path, q) = g.target.split_once('?').unwrap_or((&g.target, ""));
        let key = match qmap(q).get("symbol").and_then(Value::as_str) {
            Some(s) if path != "/fapi/v2/positionRisk" => format!("{path}?{s}"),
            _ => path.to_string(),
        };
        let body = routes.get(&key).or(routes.get(path)).cloned().unwrap_or(json!({"__missing__": key}));
        Act::Send { status: 200, ctype: "application/json".into(), body: body.to_string(), headers: vec![] }
    }));
    local_only(&srv.base);
    let ban = std::env::temp_dir().join(format!("rtorder_acct_back_{}", std::process::id()));
    let _ = std::fs::remove_file(&ban);
    let wall = Arc::new(std::sync::Mutex::new(1_800_000_000.0));
    let mut bx = Binance::new(&srv.base, "test_key", "test_secret", std::time::Duration::from_secs(5), ban.clone());
    let w2 = wall.clone();
    bx.clock = Arc::new(move || *w2.lock().unwrap());
    let mut acct = rtorder::account::SharedAccount::new("ETHUSDC");
    acct.ttl = 0.2;
    acct.cached(&mut bx, None).await.unwrap();
    let n1 = srv.log.lock().unwrap().len();
    assert!(n1 > 0);
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    *wall.lock().unwrap() -= 2.9;
    acct.cached(&mut bx, None).await.unwrap();
    let _ = std::fs::remove_file(&ban);
    assert!(srv.log.lock().unwrap().len() > n1, "수명(0.2초)이 실제로 지났으면 벽시계가 뒤로 가도 새로 읽는다");
}
