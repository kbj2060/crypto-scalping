//! 매크로 추세·옵션 스마일 파일 워커 파이썬 일치 시험. 정답지 = tools/gen_macro_smile_fixture.py 가 원본 워커(macro_body · smile_body · write ·
//!   dashboard/macro_trend.py · server.front_smile)를 가짜 requests·고정 시계로 돌려 쓴 파일 글자.
//!   장면 넷(정상 · 원천 실패 · 일부 실패 · 판정표 없음): 쓴 파일 목록 · 파일 바이트 · 요청 URL 모음(재시도 포함).
//!   🔸예외 하나: 스마일 coef(np.polyfit = LAPACK SVD)는 상대 1e-12 안이면 같다고 보고, 나머지 글자는 바이트로 본다.
//!   실행 파일: 127.0.0.1 가짜 원천(RTCOLLECT_TEST=1 -- 바깥 주소면 멈춘다)에 정상 장면을 물려 한 바퀴(MACRO_SMILE_ONCE=1) 쓴 파일도 같은 대조.
mod common;
use serde_json::{json, Map, Value};
use std::cell::RefCell;
use std::path::{Path, PathBuf};

fn fix() -> (Value, Value) {
    let mut gold: Value = serde_json::from_str(include_str!("fixtures/macro_smile_golden.json")).unwrap();
    // 2026-12-07 5종목: SMILE = eth·btc 만 -- 정답지(원본 4종)에서 XRP·SOL(USDC 선형) 요청·파일을 뺀다.
    // ponytail: 정답지 생성기(tools/gen_macro_smile_fixture.py)는 그대로 -- 다시 만들 때 SMILE_CURS 를 eth·btc 로 줄이면 이 거르기를 지운다.
    for g in gold.as_object_mut().unwrap().values_mut() {
        if let Some(r) = g["requests"].as_array_mut() {
            r.retain(|u| !u.as_str().unwrap_or("").contains("USDC"));
        }
        if let Some(f) = g["files"].as_object_mut() {
            f.retain(|k, _| k != "opt_smile_xrp.json" && k != "opt_smile_sol.json");
        }
    }
    (serde_json::from_str(include_str!("fixtures/macro_smile_input.json")).unwrap(), gold)
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn body<'a>(inp: &'a Value, b: &'a Value) -> &'a str {
    let s = b.as_str().unwrap();
    s.strip_prefix('@').map_or(s, |r| inp["bodies"][r].as_str().unwrap())
}

/// 파일 하나: 스마일 coef 만 상대 1e-9 · 나머지는 바이트.
fn same_file(name: &str, got: &str, want: &str) {
    if got == want {
        return;
    }
    let (g, mut w): (Value, Value) = (serde_json::from_str(got).unwrap(), serde_json::from_str(want).unwrap());
    assert_eq!(rtbase::dumps_default(&w), want, "{name}: 정답지 글자가 dumps 로 되돌아오지 않는다");
    if let (Some(gc), Some(wc)) = (g["coef"].as_array(), w["coef"].as_array()) {
        for (a, b) in gc.iter().zip(wc) {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1e-300), "{name}: coef {a} vs {b}");
        }
        w["coef"] = g["coef"].clone();
        if rtbase::dumps_default(&w) == got {
            eprintln!("{name}: coef 끝자리만 다름(허용) -- Rust {} · 파이썬 {}", g["coef"], want_coef(want));
            return;
        }
    }
    eprintln!("{name}: Rust errors = {}", g["errors"]);
    let i = got.bytes().zip(want.bytes()).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
    let lo = i.saturating_sub(120);
    panic!("{name}: 글자 다름 @{i}\n  Rust   …{}\n  파이썬 …{}", &got[lo.min(got.len())..(i + 120).min(got.len())], &want[lo.min(want.len())..(i + 120).min(want.len())]);
}

fn want_coef(want: &str) -> Value {
    serde_json::from_str::<Value>(want).unwrap()["coef"].clone()
}

fn same_dir(tag: &str, dir: &Path, want: &Value) {
    let mut names: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    let want = want.as_object().unwrap();
    assert_eq!(names, want.keys().cloned().collect::<Vec<_>>(), "{tag}: 쓴 파일 목록");
    for (n, w) in want {
        same_file(&format!("{tag}/{n}"), &std::fs::read_to_string(dir.join(n)).unwrap(), &w.as_str().unwrap().replace("{FIX}", fixtures().to_str().unwrap())); // 정답지의 절대 경로 = 자리표시(워크트리마다 다르다)
    }
}

#[test]
fn macro_smile_matches_python() {
    let (inp, gold) = fix();
    let now = inp["now"].as_f64().unwrap();
    for (name, sc) in inp["scenarios"].as_object().unwrap() {
        let resps = sc["responses"].as_object().unwrap();
        let reqs = RefCell::new(vec![]);
        let mut get = |u: &str, _ua: &str| -> Result<(u16, String, Vec<u8>), String> {
            reqs.borrow_mut().push(u.to_string());
            let r = resps.get(u).unwrap_or_else(|| panic!("{name}: 원본이 안 한 요청 {u}"));
            Ok((r[0].as_u64().unwrap() as u16, r[1].as_str().unwrap().into(), body(&inp, &r[2]).as_bytes().to_vec()))
        };
        let verdict = fixtures().join(if sc["verdict"] == true { "macro_smile_verdict.csv" } else { "no_such_verdict.csv" });
        let dir = common::tmpdir(&format!("macro_smile_{name}"));
        let m = rtcollect::macro_smile::macro_body(&mut get, &mut |_| {}, sc["key"].as_str(), &verdict, now);
        rtcollect::macro_smile::write(&dir, "macro_trend.json", &m).unwrap();
        if name != "verdict_missing" {
            let _ = rtcollect::macro_smile::smile_cycle(&mut get, &dir, &mut || now);
        }
        let g = &gold[name];
        let mut r = reqs.borrow().clone();
        r.sort();
        assert_eq!(json!(r), g["requests"], "{name}: 요청 URL 모음");
        same_dir(name, &dir, &g["files"]);
        if let Some(k) = inp["key"].as_str() {
            assert!(!std::fs::read_to_string(dir.join("macro_trend.json")).unwrap().contains(k), "{name}: 키가 파일에 찍혔다");
        }
        eprintln!("{name}: 파일 {} · 요청 {}", g["files"].as_object().unwrap().len(), r.len());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn binary_once_against_fake_sources() {
    let (inp, gold) = fix();
    let sc = &inp["scenarios"]["normal"];
    // 가짜 원천: 대상(경로?쿼리)마다 원본이 받은 횟수만큼 같은 응답
    let mut routes = Map::new();
    for u in gold["normal"]["requests"].as_array().unwrap() {
        let u = u.as_str().unwrap();
        let r = &sc["responses"][u];
        let target = &u[u.find("://").unwrap() + 3..];
        let target = &target[target.find('/').unwrap()..];
        let e = routes.entry(target.to_string()).or_insert_with(|| json!([]));
        e.as_array_mut().unwrap().push(json!({"status": r[0], "raw": body(&inp, &r[2])}));
    }
    let (base, _log) = common::serve(&routes);
    let dir = common::tmpdir("macro_smile_bin");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_rtcollect"))
        .env("RTCOLLECT_KIND", "macro_smile").env("RTCOLLECT_TEST", "1").env("RTCOLLECT_NOW", inp["now"].to_string()).env("MACRO_SMILE_ONCE", "1")
        .env("MACRO_SMILE_LIVE", &dir).env("MACRO_TREND_VERDICT", fixtures().join("macro_smile_verdict.csv")).env("FRED_API_KEY", inp["key"].as_str().unwrap())
        .env("RTCOLLECT_REST", "1").env("RTCOLLECT_BAN_FILE", dir.join("ban_until_none"))
        .env("RTCOLLECT_DERIBIT_BASE", &base).env("RTCOLLECT_FRED_BASE", &base).env("RTCOLLECT_LLAMA_BASE", &base).env("RTCOLLECT_BINANCE_BASE", &base)
        .output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let _ = std::fs::remove_file(dir.join("ban_until_none"));
    same_dir("실행 파일", &dir, &gold["normal"]["files"]);
    let _ = std::fs::remove_dir_all(&dir);
}
