//! `/api/fight?asset=` -- «매수 vs 매도 힘» 판(rtui force.rs)의 격전 자리 · 방어(12-15).
//!   spots = hot 테이프(data/hot/binance_tape.sqlite) 최근 20분으로 쪽별 마지막 «20초 넘게 버틴 1분 극값»(15분 안) -- rtcollect::fight::build(연구와 같은 함수)
//!   hit   = 지금 변동성 층(직전 300초 체결 폭)의 손절 거리 2·5·10·20bp 5분 걸림률(fight_hits.json = rtresearch absorb hits · 12-15 lake 표)
//!   bursts = ETH 만: 뒤 스레드가 depthdiff 시 파일을 이어 읽고(rtcollect::ob5m::Source·replay) 큰 공격 뒤 10초 방어(rtcollect::fight::Def)를 24시간 쌓는다.
use crate::{Config, Req, Resp};
use rtcollect::fight::{build, layer, Burst, Def, Rows, H5};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

static HITS: std::sync::LazyLock<Value> = std::sync::LazyLock::new(|| serde_json::from_str(include_str!("fight_hits.json")).unwrap());
static BURSTS: Mutex<VecDeque<Burst>> = Mutex::new(VecDeque::new());

fn tape(path: &Path, sym: &str, lo: i64) -> Rows {
    let r = (|| -> rusqlite::Result<Rows> {
        let c = rusqlite::Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        let mut st = c.prepare("SELECT ts_sec, price_bin, coalesce(buy_qty, 0), coalesce(sell_qty, 0) FROM trade_tape_1s WHERE symbol = ? AND ts_sec >= ? ORDER BY ts_sec, price_bin")?;
        let v = st.query_map(rusqlite::params![sym, lo], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?.collect::<Result<Vec<(i64, i64, f64, f64)>, _>>()?;
        Ok(v.into_iter().filter(|r| r.2 + r.3 > 0.0).collect())
    })();
    r.unwrap_or_default()
}

/// 순수 계산(시험용): 최근 테이프 → (spots, 층 0..4, 직전 300초 폭 bp)
pub fn spots(rows: &Rows, bucket: f64) -> (Vec<Value>, Option<(usize, f64)>, i64) {
    let Some(end) = rows.last().map(|r| r.0) else { return (vec![], None, 0) };
    let ev = build(rows, bucket, 0);
    let sp = [true, false].iter().filter_map(|&ask| ev.iter().rev().find(|e| e.ask == ask && e.t > end - 900).map(|e| {
        json!({"side": if ask { "ask" } else { "bid" }, "px": if ask { (e.h + 1) as f64 * bucket } else { e.h as f64 * bucket }, "t": e.t})
    })).collect();
    let (hi, lo) = rows.iter().filter(|r| r.0 > end - H5 as i64).fold((i64::MIN, i64::MAX), |a, r| (a.0.max(r.1), a.1.min(r.1)));
    (sp, (lo > 0).then(|| (0, (hi - lo) as f64 / lo as f64 * 1e4)), end)
}

pub fn api_fight(cfg: &Config, req: &Req) -> Resp {
    let asset = req.q("asset").unwrap_or("eth").to_lowercase();
    let Some(h) = HITS.get(&asset) else { return Resp::json(&json!({"spots": [], "hit": Value::Null, "bursts": []})) };
    let now = (cfg.now)() as i64;
    let rows = tape(&cfg.root.join("data/hot/binance_tape.sqlite"), &format!("{asset}usdt"), now - 1200);
    let (sp, vol, end) = spots(&rows, h["bucket"].as_f64().unwrap_or(0.1));
    let cut: Vec<f64> = h["cut"].as_array().map_or(vec![], |a| a.iter().filter_map(Value::as_f64).collect());
    let hit = match (vol, cut.as_slice()) {
        (Some((_, v)), [a, b, c, d]) if now - end < 60 => { let k = layer(&[*a, *b, *c, *d], v); h["hit"].get(k).cloned().unwrap_or(Value::Null) }
        _ => Value::Null,
    };
    let bursts: Vec<Value> = if asset == "eth" { BURSTS.lock().unwrap().iter().map(|b| json!({"t": b.0, "buy": b.1, "retreat": b.2, "move_bp": (b.3 * 100.0).round() / 100.0})).collect() } else { vec![] };
    Resp::json(&json!({"t": end, "spots": if now - end < 60 { sp } else { vec![] }, "hit": hit, "bursts": bursts}))
}

/// ETH 방어 뒤 스레드(초 s 는 북이 s+20 에 왔을 때 판정 = 화면에 약 20초 늦게): 지난 시 파일부터 이어 읽는다(시작하면 1~2시간 채움) · 끊기면 ob5m 워커처럼 다음 스냅숏에서 다시.
pub fn spawn(root: PathBuf) {
    let Some(thr) = HITS["eth"]["thr"].as_f64() else { return };
    std::thread::spawn(move || {
        let dd = root.join("data/live/orderflow/depthdiff/ETHUSDT");
        let tp = root.join("data/hot/binance_tape.sqlite");
        let (tick, _, ks, idx_max) = rtcollect::ob5m::coin("ETHUSDT").unwrap();
        let wall = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
        let mut src = rtcollect::ob5m::Source::new(&dd, (wall() as i64).div_euclid(3600) - 1, Box::new(wall), Box::new(|s| { std::thread::sleep(std::time::Duration::from_secs_f64(s)); true }));
        let mut d = Def::default();
        // 테이프는 30초씩 묶어 읽는다(초마다 열지 않게) -- 북이 테이프보다 앞서면 테이프가 올 때까지 판정을 미룬다
        let mut flow: std::collections::BTreeMap<i64, (f64, f64)> = Default::default();
        let mut tape_to = 0i64;
        loop {
            src.begin();
            let st = rtcollect::ob5m::replay(&mut src, tick, ks, idx_max, &mut |t, b, a, bb, ba| {
                d.snap(t, b, a, bb, ba);
                let s = t.div_euclid(1000) - 20; // 북은 s+11 까지 이미 있다(고리 40초) · 9초는 hot 테이프 늦음 여유
                if s + 11 > tape_to {
                    for r in tape(&tp, "ethusdt", s - 5) { if r.0 > tape_to { let e = flow.entry(r.0).or_default(); e.0 += r.2; e.1 += r.3; } }
                    tape_to = flow.last_key_value().map_or(tape_to, |x| *x.0);
                    while flow.first_key_value().is_some_and(|x| *x.0 < s - 60) { flow.pop_first(); }
                    if s + 11 > tape_to { return; } // 테이프 아직 -- 이 초는 건너뜀(드묾)
                }
                let fills = |k: i64| flow.get(&k).copied().unwrap_or_default();
                if let Some(x) = flow.get(&s) { if let Some(r) = d.eval(s, x.0 - x.1, thr, &fills) {
                    let mut q = BURSTS.lock().unwrap();
                    q.push_back(r);
                    while q.front().is_some_and(|f| f.0 < s - 86_400) { q.pop_front(); }
                } }
            }, &mut |_| {});
            eprintln!("fight 방어: 사슬 끝 {st} -- 스냅숏에서 다시");
            src.restart(st);
        }
    });
}

#[cfg(test)]
mod t {
    use super::*;
    #[test]
    fn spots_last_per_side() {
        // 위 라인 20000 을 100초 두드리는 중(버팀) → 위 격전 자리 2000.1(칸 상단) -- 마지막 사건 = 지금 두드리는 라인
        let base = 1_700_000_000i64;
        let mut rows: Rows = vec![];
        for j in 0..200i64 {
            if (100..200).contains(&j) { rows.push((base + j, 19999, 0.5, 0.5)); rows.push((base + j, 20000, 2.0, 0.1)); } else { rows.push((base + j, 19985, 0.2, 0.2)); }
        }
        let (sp, vol, end) = spots(&rows, 0.1);
        assert_eq!(end, base + 199);
        assert!(sp.iter().any(|s| s["side"] == "ask" && (s["px"].as_f64().unwrap() - 2000.1).abs() < 1e-6), "{sp:?}");
        assert!(vol.unwrap().1 > 0.0);
        assert_eq!(spots(&vec![], 0.1).0.len(), 0);
    }
}
