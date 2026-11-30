//! 방향 전진 기록기 cron 한 회차 -- scripts/live_eth_direction_forward_recorder_20261010.py `--record` 를 옮긴 것(00·08·16 UTC 31분 뒤 · 원본처럼 부르고 끝난다).
//! 3자산(ETH·BTC·SOL) 1일봉 93(형성 봉 뺌) + 5분봉 320(닫힌 봉) → rtmodel::signals::decide → 줄 하나씩 덧붙임.
//!
//! 환경변수(기본값):
//!   RT_DIRFWD_OUT     data/live/rt_dirfwd    eth_direction_forward.jsonl 을 쓰는 디렉터리. 🔴data/live(= 원본 자리)면 종료코드 2(전환 때만 RT_DIRFWD_TAKEOVER=1)
//!   RT_DIRFWD_REST    https://fapi.binance.com
//!   RT_SR_BAN_FILE    data/live/binance_ban_until   (밴 중이면 보내지 않고 실패)
//!   RT_DIRFWD_NOW_MS  (시험만) 고정 시각
//! 종료코드: 0 정상 · 1 실패(시각 밖 · 봉 빠짐 · REST -- 앞 자산 줄은 남는다, 원본과 같음) · 2 설정 거부.
use rtmodel::cli::{die, env, fixed_now_ms, get_json, shadow_out};
use rtmodel::gate::Gate;
use rtmodel::signals::record;
use std::path::PathBuf;
use std::time::Duration;

fn main() {
    let out = shadow_out("RT_DIRFWD", "data/live/rt_dirfwd", ("data", "live"), "원본 기록기의 자리다(eth_direction_forward.jsonl)");
    let now = fixed_now_ms("RT_DIRFWD_NOW_MS").unwrap_or_else(|| (rtbase::wall_s() * 1000.0) as i64);
    let (base, ban) = (env("RT_DIRFWD_REST", "https://fapi.binance.com"), PathBuf::from(env("RT_SR_BAN_FILE", "data/live/binance_ban_until")));
    let mut gate = Gate::new(Duration::from_secs(15), ban); // 모든 바깥 요청의 한 문(rtmodel::gate)
    let mut g = |url: &str| get_json(&mut gate, url);
    match record(&mut g, &base, now, &out.join("eth_direction_forward.jsonl")) {
        Ok(n) => println!("기록 {n}줄 {}", rtmodel::risk_radar::iso(now)),
        Err(e) => die(1, &format!("FAIL {e}")),
    }
}
