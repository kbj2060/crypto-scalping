//! 앞 4시간 MFE(최고 이익) 크기 예측 워커(12-09 · docs/experiments/mfe4h_walkforward_20261209.md) -- cron 15분마다 한 번 부르고 끝난다.
//! 5종목: 5분봉 9,300개(32일) + OI 30.5일 REST → rtmodel::mfe4h 격자·피쳐·예측 → mfe4h_latest.json(원자적 교체 · rtserve /api/mfe4h).
//! 모델 = RT_MFE4H_MODELS/mfe4h_<SYM>.json (개발기 rtresearch `zzentry mfe4h-fit` 이 학습 · 서버로 옮김).
//! ponytail: 캐시 없음 -- 회차마다 32일을 다시 받는다(5종목 ≈ 140 호출 · 15분에 한 번). 호출을 줄여야 하면 rt_radar 처럼 이진 캐시.
//!
//! 환경변수(기본값):
//!   RT_MFE4H_MODELS  data/live/rtmodel · RT_MFE4H_OUT data/live/mfe4h_latest.json · RT_MFE4H_FAPI https://fapi.binance.com
//!   RT_SR_BAN_FILE   data/live/binance_ban_until · RT_MFE4H_NOW_MS (시험만) 고정 시각
//!   RT_MFE4H_B5      (시험만) REST 대신 연구 b5_<SYM>.txt 폴더 -- 끝 9,300봉만 써서 «긴 역사 = 32일 꼬리» 파리티를 잰다
//! 종료코드: 0 = 5종목 정상 · 1 = 한 종목이라도 오류 · 2 = 설정 거부.
use rtmodel::cli::{die, env, fixed_now_ms, get_json, query_url};
use rtmodel::dirrest::{klines, metric};
use rtmodel::gate::Gate;
use rtmodel::mfe4h::{feats, grid, pair_of, to_bp, Bars, Model, NAMES};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

const SYMS: [&str; 5] = ["ETHUSDT", "BTCUSDT", "SOXLUSDT", "QQQUSDT", "SPYUSDT"];
const NBAR: usize = 9300;
const M5: i64 = 300_000;

fn rest_bars(gate: &mut Gate, fapi: &str, sym: &str, now: i64) -> Result<Bars, String> {
    let mut get = |p: &str, q: &[(&'static str, String)]| get_json(gate, &query_url(fapi, p, q));
    let coin = sym.trim_end_matches("USDT");
    let k = klines(&mut get, coin, NBAR, now)?;
    let oi = metric(&mut get, coin, "openInterestHist", "sumOpenInterest", 0, 30.5, now as f64)?; // 밀기 0 = REST 시각(알려진 시각) 그대로
    let kl: Vec<(i64, [f64; 5])> = (0..k.ts.len()).map(|i| (k.ts[i], [k.high[i], k.low[i], k.close[i], k.volume[i], k.tbb[i]])).collect();
    Ok(grid(&kl, &oi))
}

/// 시험: 연구 b5 파일(t o h l c v qv tb oi · OI 는 이미 봉 t 값) 끝 NBAR 봉
fn file_bars(dir: &str, sym: &str) -> Result<Bars, String> {
    let txt = std::fs::read_to_string(format!("{dir}/b5_{sym}.txt")).map_err(|e| e.to_string())?;
    let rows: Vec<Vec<f64>> = txt.lines().map(|l| l.split(' ').map(|x| x.parse().unwrap_or(f64::NAN)).collect()).collect();
    let rows = &rows[rows.len().saturating_sub(NBAR)..];
    let kl: Vec<(i64, [f64; 5])> = rows.iter().filter(|r| r[4].is_finite()).map(|r| (r[0] as i64, [r[2], r[3], r[4], r[5], r[7]])).collect();
    let oi: Vec<(i64, f64)> = rows.iter().filter(|r| r[8].is_finite()).map(|r| (r[0] as i64, r[8])).collect();
    Ok(grid(&kl, &oi))
}

fn main() {
    let mdir = PathBuf::from(env("RT_MFE4H_MODELS", "data/live/rtmodel"));
    let out = PathBuf::from(env("RT_MFE4H_OUT", "data/live/mfe4h_latest.json"));
    let now = fixed_now_ms("RT_MFE4H_NOW_MS").unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64));
    let models: HashMap<&str, Model> = SYMS.iter().map(|s| {
        let p = mdir.join(format!("mfe4h_{s}.json"));
        let t = std::fs::read_to_string(&p).unwrap_or_else(|e| die(2, &format!("{}: {e}", p.display())));
        (*s, serde_json::from_str(&t).unwrap_or_else(|e| die(2, &format!("{}: {e}", p.display()))))
    }).collect();
    let b5 = std::env::var("RT_MFE4H_B5").ok();
    let mut gate = Gate::new(Duration::from_secs(20), PathBuf::from(env("RT_SR_BAN_FILE", "data/live/binance_ban_until")));
    let fapi = env("RT_MFE4H_FAPI", "https://fapi.binance.com");
    let bars: HashMap<&str, Result<Bars, String>> = SYMS.iter().map(|s| (*s, match &b5 { Some(d) => file_bars(d, s), None => rest_bars(&mut gate, &fapi, s, now) })).collect();
    let (mut res, mut errs) = (Map::new(), Map::new());
    for s in SYMS {
        let m = &models[s];
        let r: Result<Value, String> = (|| {
            let me = bars[s].as_ref().map_err(|e| e.clone())?;
            let ot = bars[pair_of(s)].as_ref().map_err(|e| format!("짝 {}: {e}", pair_of(s)))?;
            let t = me.c.iter().rposition(|c| c.is_finite()).ok_or("봉 없음")?;
            let x = *feats(me, ot).get(t).ok_or("피쳐 없음")?;
            let (l, sh) = m.predict(&x);
            let nan: Vec<&str> = (0..x.len()).filter(|&f| !x[f].is_finite()).map(|f| NAMES[f]).collect();
            Ok(json!({"bar_ms": me.t[t], "known_ms": me.t[t] + M5, "close": me.c[t], "long_bp": to_bp(l), "short_bp": to_bp(sh), "nan_feats": nan,
                      "model_from_ms": m.train_from_ms, "model_to_ms": m.train_to_ms}))
        })();
        match r { Ok(v) => { res.insert(s.into(), v); } Err(e) => { eprintln!("{s}: {e}"); errs.insert(s.into(), e.into()); } }
    }
    let ok = errs.is_empty();
    let body = json!({"ok": !res.is_empty(), "updated_ms": now, "horizon_min": 240, "note": "앞 4시간 안 최고 이익 크기 예측(중앙값 · 이 값에 익절 두면 닿을 확률 ≈ 50%) -- 방향 아님", "syms": res, "errors": errs});
    let tmp = out.with_extension("tmp");
    if let Err(e) = std::fs::write(&tmp, serde_json::to_vec(&body).unwrap()).and_then(|_| std::fs::rename(&tmp, &out)) { die(1, &format!("{}: {e}", out.display())) }
    std::process::exit(if ok { 0 } else { 1 })
}
