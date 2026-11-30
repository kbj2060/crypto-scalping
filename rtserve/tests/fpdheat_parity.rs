//! 청산 히트맵 2 · 거래소별 CVD·OI(api3.rs · fpd.rs heat): /api/footprint-daily/heat · /api/footprint-4h/heat · /api/footprint-daily/xcvd 가
//! 정답지(tools/gen_fpdheat_fixture.py · 원본 footprint_daily 모듈 + server.py 손잡이 옮겨 적음)와 본문 바이트·상태·보낸 요청 열이 같고,
//! 쌓기 파일(data/live/xcvd/<코인>.json)도 같은 바이트다 -- 127.0.0.1 가짜 REST 만(바깥 접속 없음).
//!     cargo test --release --offline --test fpdheat_parity

mod common;

use common::{request, start_with};
use serde_json::Value;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

type Table = Arc<Mutex<(HashMap<String, (u16, String)>, Vec<String>)>>;

fn fake(st: Table) -> String {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for s in l.incoming() {
            let Ok(mut s) = s else { continue };
            let mut buf = vec![0u8; 65536];
            let mut n = 0;
            while !buf[..n].windows(4).any(|w| w == b"\r\n\r\n") {
                match s.read(&mut buf[n..]) {
                    Ok(0) | Err(_) => break,
                    Ok(k) => n += k,
                }
            }
            let target = String::from_utf8_lossy(&buf[..n]).split(' ').nth(1).unwrap_or("").to_string();
            let mut g = st.lock().unwrap();
            g.1.push(target.clone());
            let (code, body) = g.0.get(&target).cloned().unwrap_or((404, "[]".into()));
            drop(g);
            let _ = s.write_all(format!("HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes());
        }
    });
    format!("http://127.0.0.1:{port}")
}

#[test]
fn fpd_heat_xcvd_match_original() {
    // FPDHEAT_FIXTURE = 양성 대조(변이 사본으로 만든 정답지) 자리
    let p = std::env::var("FPDHEAT_FIXTURE").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gen/fpdheat/fpdheat.json"));
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e} -- rtserve/tools/gen_fpdheat_fixture.py 먼저", p.display()))).unwrap();
    let st: Table = Default::default();
    for (k, v) in fx["rest"].as_object().unwrap() {
        st.lock().unwrap().0.insert(k.clone(), (v[0].as_u64().unwrap() as u16, v[1].as_str().unwrap().to_string()));
    }
    let rest = fake(st.clone());
    let (addr, root) = start_with(fx["files"].as_object().unwrap(), 0, fx["now"].as_f64().unwrap(), "eth,btc,sol,xrp", "fpdheat_parity", move |c| {
        c.rest = rest.clone();
        c.ext = Some(rest);
    });
    let mut bad = Vec::new();
    let cases = fx["cases"].as_array().unwrap();
    for c in cases {
        st.lock().unwrap().1.clear();
        let path = c["path"].as_str().unwrap();
        let g = request(addr, "GET", path, &[]);
        let sent: Vec<Value> = st.lock().unwrap().1.iter().map(|s| Value::from(s.as_str())).collect();
        if g.status as u64 != c["status"].as_u64().unwrap() || g.body != c["body"].as_str().unwrap().as_bytes() || sent != *c["sent"].as_array().unwrap() {
            let (a, b) = (String::from_utf8_lossy(&g.body).to_string(), c["body"].as_str().unwrap().to_string());
            let at = a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
            let ctx = |s: &str| s.get(at.saturating_sub(80)..(at + 80).min(s.len())).unwrap_or("").to_string();
            bad.push(format!("{path}: 상태 {}/{} · 보냄 {:?}/{} · 본문 {} 째 글자부터 다름\n  rust {}\n  정답 {}", g.status, c["status"], sent, c["sent"], at, ctx(&a), ctx(&b)));
        }
    }
    for (rel, want) in fx["after"].as_object().unwrap() {
        let got = std::fs::read_to_string(root.join(rel)).ok();
        if got.as_deref() != want.as_str() {
            bad.push(format!("쌓기 파일 {rel}: rust {:?}\n  정답 {:?}", got.map(|s| s.chars().take(200).collect::<String>()), want.as_str().map(|s| s.chars().take(200).collect::<String>())));
        }
    }
    assert!(bad.is_empty(), "다름 {}/{}:\n{}", bad.len(), cases.len(), bad.join("\n"));
    let heat: usize = cases.iter().filter(|c| c["status"] == 200 && c["path"].as_str().unwrap().contains("/heat")).map(|c| serde_json::from_str::<Value>(c["body"].as_str().unwrap()).unwrap()["heat"].as_object().map_or(0, |m| m.len())).sum();
    assert!(heat > 40, "히트맵 칸이 너무 적다(빈 것끼리 같다): {heat}");
    eprintln!("fpdheat 정답지 {} 요청 · 히트맵 칸 {heat} · 다름 0", cases.len());
}
