//! 실행 파일(src/bin/*) 공용: 환경변수 · 종료 · 그림자 출력 자리 지키기 · 시험용 고정 시각 · REST JSON 한 번.
use crate::gate::{Fail, Gate};
use serde_json::Value;
use std::path::PathBuf;

pub fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.into())
}

pub fn die(code: i32, msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(code)
}

/// `<prefix>_OUT`(기본 `default`) 출력 디렉터리. 그 끝 두 칸이 파이썬 원본 자리(`python_at` = (부모, 이름))면
/// `<prefix>_TAKEOVER=1`(전환) 없이는 종료코드 2 -- 그림자가 원본 기록을 덮지 않게. `what` = 그 자리가 누구 것인지.
pub fn shadow_out(prefix: &str, default: &str, python_at: (&str, &str), what: &str) -> PathBuf {
    let out = PathBuf::from(env(&format!("{prefix}_OUT"), default));
    let python = out.file_name() == Some(python_at.1.as_ref()) && out.parent().and_then(|d| d.file_name()) == Some(python_at.0.as_ref());
    if python && env(&format!("{prefix}_TAKEOVER"), "") != "1" {
        die(2, &format!("🔴{} 는 {what} -- 그림자는 다른 경로에(기본 {default}). 전환이면 {prefix}_TAKEOVER=1", out.display()));
    }
    out
}

/// 시험만 쓰는 고정 시각(ms) 환경변수 -- 숫자가 아니면 종료코드 2.
pub fn fixed_now_ms(var: &str) -> Option<i64> {
    std::env::var(var).ok().map(|v| v.parse().unwrap_or_else(|_| die(2, var)))
}

/// `base + path ? k=v&…`
pub fn query_url(base: &str, path: &str, params: &[(&'static str, String)]) -> String {
    let q: Vec<String> = params.iter().map(|(k, v)| format!("{k}={v}")).collect();
    format!("{base}{path}?{}", q.join("&"))
}

/// 원본 urlopen/requests.get · raise_for_status · json -- 바이낸스 주소로 보고 밴 중이면 보내지 않는다.
pub fn get_json(gate: &mut Gate, url: &str) -> Result<Value, String> {
    let (status, body) = gate.send(url, true).map_err(|e| match e {
        Fail::Banned(left) => format!("binance IP ban: {left:.0}s left -- request not sent"),
        Fail::Conn(e) | Fail::Body(e) => e,
    })?;
    if status >= 400 {
        return Err(format!("HTTPError {status}"));
    }
    serde_json::from_str(&body).map_err(|e| format!("JSONDecodeError {e}"))
}
