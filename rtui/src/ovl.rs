//! 풋프린트 차트 겹침(데스크톱 2단 · 지표 스위치 기본값) -- app.js renderCandleSvg «③ 일봉 SMA50 · 1h·30m 큰 스윙» 조각 · renderDirMarks(dirCalc · 뉴욕 개장 · CCI 1h · RSI2) · dirPill ·
//! 그리고 그 결과로 채운 «지표 방향» 판(renderDirBoard = dirb::board). 자료 = 원본과 같은 주소·주기: /api/trend?asset= 60초 · /api/swing-lines?asset= 60초(모든 자산 · 실패면 마지막 정상값) ·
//! /api/situation 1초(판 «지금 읽기» · ETH) · 캔들 = chartFull(5분봉 1주일).
//! 11-29 여덟째: 하루 VWAP ±1·2σ(③ VWAP 조각 · formingVwap) · 추세 veto 띠(SMA144 ±K·ATR · 형성 봉 한 칸 전진 · 꼬리표) · 오더블록(obFvgCalc · renderObFvg -- 판 줄 · 버팀/깨짐 알약) ·
//! 11-29 아홉째: 선 이름 꼬리표 칸(fpNotes · VWAP·SMA50·스윙 이름 → 현재가 꼬리표와 겹침 회피 · 제자리 색 눈금 + 지시선 · 플롯 위 두 줄 범례 -- notes · add_notes).
//!   ponytail: 범례 왼쪽 끝 = ml + 8(원본은 «선» 단추 오른쪽 + 14 -- 9px 로 줄이는 문턱만 바뀐다) · CODE(앵커·HL 줄임)는 이름을 넣을 때 미리 줄인다 · 화면 밖 이름(↑↓)은 원본도 안 넣는다.
//! 11-29 열둘째: 가격 꼬리표 칸 통째(priceLabels -- levels = 지지1~3·저항1~3(srLevelsLive · 24시간 닿을 확률) · 12h·1일·1주·1달 최대 고통(painFarLevels · ±0.5% 띠) ·
//!   추세 전환(trendFlipLevels · 삼각형) → tags = 화면 밖 빼기 · declutterTagY · 판 옆 왼쪽 상자 · 지시선 · 현재가 알약 자리 + 남이 피할 글 상자(.edge-l · OB·방향 표식·레벨 5분)).
//!   자료 = 1일 지도(Feed::fpl_maps[0]) · /api/liq-tab?asset=all(10분 · S.all) · /api/trend. ponytail: 진입선(«진입» -- 계좌 진입가)·옵션 max pain(fpNotes)은 안 옮김.
//! 12-01: 기본 끔 지표 여덟(볼린저 · EMA 5·20 · VWMA 100(volPre 이어 붙임) · SMMA 21·50 · 주간·앵커 VWAP(market-context profile -- Ext.wv) · 시장 세션 VWAP(vsess = svwap 칸))
//!   -- 계산 ema·smma·bollinger 는 pub(틱 차트도 쓴다) · 스윙 묻기를 모든 자산으로(순수 계산 · OB·방향 표식·레벨 5분은 검정된 코인만 그대로).
//! 안 옮김(ponytail: 기본 끔 = 원본 화면에 안 보임): FVG(mcLine.fvg 끔 · 빗금 칠) · RSI 다이버전스 그림(rdiv 사건 계산은 한다) ·
//!   툴팁(fpTipOn) · 스위치·선 모양 설정(mcLine.st -- 선은 LINE_DEF 기본 모양) · 체결 수량으로 키우는 형성 봉 거래량(lvol -- rtui 는 0 으로 본다).
use crate::data::{fixed_num, to_fixed, Candle};
use crate::dirb::{Cond, Row};
use crate::feed::{Kind, Req};
use crate::fp::{Anchor, Clip, Col, Geo, Prim};
use serde_json::Value;
use std::cell::RefCell;
use std::rc::Rc;

pub type Measure<'a> = &'a dyn Fn(&str, f64, u16) -> f64;
const BG: Col = Col::Rgb(0x16, 0x1a, 0x22); // --bg
/// 12-08 자산별 튜닝(docs/experiments/chart_indicators_tuned_per_asset_20261208.md · 사전등록 c15fd8e8 · tmp/fpx_20261208/chartune_params.txt).
/// ETH = 통과 칸만 튜닝값 · 나머지는 이전 값(사용자가 잘 쓰는 설정 유지). BTC·SOXL·QQQ·SPY = 17칸 전부 튜닝값(12-08 사용자 «통과 안 해도 우선 반영 · 미통과는 태그»).
/// orb = (범위 분, 돌파 창 5분봉, 방향 ±1: −1 = 돌파 반대) · cci = (봉 초, n, ±문턱, 방향) · rsi = (봉 초, RSI 길이, 아래 문턱(위 = 100 − 아래), 추세 SMA(0 = 없음), 방향) ·
/// rdiv = (봉 초, 스윙, 거리 봉, RSI 길이, 방향) · ob = (봉 초, N) · ob5 = 5분 N · fvg = (봉 초, 갭 ≥ ATR14 배) · ema·smma = (빠른, 느린) · bb = (n, σ) ·
/// sw = (tf, 피벗 N, 방향) 큰·작은 스윙(rtserve /api/swing-lines?sw= 로 계산) · smad = 일봉 SMA 길이(이름만 · 선은 rtserve sma_days) · nt = 시험 미통과 칸(이름에 «미통과»)
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Par { pub orb: [Option<(usize, usize, i8)>; 2], pub cci: Option<(i64, usize, f64, i8)>, pub rsi: Option<(i64, usize, f64, usize, i8)>,
                 pub rdiv: Option<(i64, usize, usize, usize, i8)>, pub ob: Option<(i64, usize)>, pub ob5: Option<usize>, pub fvg: Option<(i64, f64)>, pub vwma: usize,
                 pub ema: [usize; 2], pub smma: [usize; 2], pub bb: (usize, f64), pub sw: [(&'static str, usize, i8); 2], pub smad: usize, pub nt: &'static [&'static str],
                 /** 추세 veto (5분봉 SMA 길이, ATR 배수) · VWAP 밴드 σ(안·바깥) · own = 사용자가 바꾼 전통 지표(TUNE 차례 비트 -- 미통과 꼬리 안 붙임) */ pub veto: (usize, f64), pub vb: [f64; 2], pub own: u16,
                 /** 지그재그(zz.rs) (가격 꺾임 % · 레인 배수 = 봉 평균 변동 × · 지난 봉 수 평균) -- 기본 = ML 정답지 1% · 5 · 7 봉 */ pub zz: [f64; 3] }
/// 12-08 이전 값(ETH·BTC · 원본 app.js 와 같음)
pub const LEGACY: Par = Par { orb: [Some((30, 72, 1)), Some((60, 72, 1))], cci: Some((3600, 20, 100.0, 1)), rsi: Some((900, 2, 10.0, 200, 1)), rdiv: Some((900, 5, 60, 14, 1)),
                              ob: Some((900, 50)), ob5: Some(50), fvg: Some((900, 0.0)), vwma: 100, ema: [5, 20], smma: [21, 50], bb: (20, 2.0), sw: [("1h", 50, 1), ("30m", 50, 1)], smad: 50, nt: &[],
                              veto: (144, 1.0), vb: [1.0, 2.0], own: 0, zz: [1.0, 5.0, 7.0] };
/// 12-08 사용자 «전통 지표는 트레이딩뷰처럼 직접 튜닝»: 지표 팝업에서 바꾼 값(자산별 · localStorage rtInd = {자산: {칩: [값]}}) 을 튜닝값 위에 덮는다
pub fn par(asset: &str) -> Par {
    let mut p = par_base(asset);
    USER.with(|u| if let Some(m) = u.borrow()[asset].as_object() {
        for (j, t) in TUNE.iter().enumerate() {
            let Some(v) = m.get(t.0).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).collect::<Vec<_>>()) else { continue };
            if v.len() == t.2.len() && v.iter().zip(t.2).all(|(x, f)| *x >= f.1 && *x <= f.2) { set(&mut p, t.0, &v); p.own |= 1 << j; } // 저장값은 믿지 않는다(범위 밖 = 버림)
        }
    });
    p
}
/// 전통 지표 값 칸(칩 키, 미통과 칸, [(이름, 최소, 최대, 한 칸)]) -- 한 칸 1 = 정수
pub const TUNE: [(&str, &str, &[(&str, f64, f64, f64)]); 10] = [
    ("ema5", "ema_f", &[("길이", 1.0, 500.0, 1.0)]), ("ema20", "ema_s", &[("길이", 1.0, 500.0, 1.0)]), ("vwma", "vwma", &[("길이", 1.0, 500.0, 1.0)]),
    ("smma21", "smma_f", &[("길이", 1.0, 500.0, 1.0)]), ("smma50", "smma_s", &[("길이", 1.0, 500.0, 1.0)]),
    ("bb", "bb", &[("길이", 2.0, 500.0, 1.0), ("표준편차 배수", 0.1, 10.0, 0.1)]), ("veto", "", &[("SMA 길이 · 5분봉", 2.0, 1000.0, 1.0), ("ATR 배수", 0.1, 10.0, 0.1)]),
    ("sma50", "sma_d", &[("일 수", 2.0, 100.0, 1.0)]), ("vwap", "", &[("안쪽 밴드 σ", 0.1, 10.0, 0.1), ("바깥 밴드 σ", 0.1, 10.0, 0.1)]),
    ("zz", "", &[("가격 꺾임 %", 0.1, 10.0, 0.1), ("레인 배수", 1.0, 100.0, 1.0), ("평균 봉 수", 1.0, 60.0, 1.0)]),
];
/// 칩 하나의 지금 값(TUNE 칸 차례)
pub fn vals(p: &Par, k: &str) -> Vec<f64> {
    match k {
        "ema5" => vec![p.ema[0] as f64], "ema20" => vec![p.ema[1] as f64], "vwma" => vec![p.vwma as f64], "smma21" => vec![p.smma[0] as f64], "smma50" => vec![p.smma[1] as f64],
        "bb" => vec![p.bb.0 as f64, p.bb.1], "veto" => vec![p.veto.0 as f64, p.veto.1], "sma50" => vec![p.smad as f64], "vwap" => p.vb.to_vec(), "zz" => p.zz.to_vec(), _ => vec![],
    }
}
fn set(p: &mut Par, k: &str, v: &[f64]) {
    let n = |x: f64| x.round() as usize;
    match k {
        "ema5" => p.ema[0] = n(v[0]), "ema20" => p.ema[1] = n(v[0]), "vwma" => p.vwma = n(v[0]), "smma21" => p.smma[0] = n(v[0]), "smma50" => p.smma[1] = n(v[0]),
        "bb" => p.bb = (n(v[0]), v[1]), "veto" => p.veto = (n(v[0]), v[1]), "sma50" => p.smad = n(v[0]), "vwap" => p.vb = [v[0], v[1]], "zz" => p.zz = [v[0], v[1], v[2]], _ => {}
    }
}
fn owned(p: &Par, slot: &str) -> bool { TUNE.iter().position(|t| t.1 == slot).is_some_and(|j| p.own & (1 << j) != 0) }
thread_local! { static USER: RefCell<Value> = RefCell::new(Value::Null); }
thread_local! { static BOT: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) }; }
/// 왼쪽 위 판(지표 방향 + 매수 vs 매도 힘) 아래 끝(차트 svg y) -- 판을 숨기면 None
pub fn board_bottom() -> Option<f64> { BOT.with(|c| c.get()) }
/// inp.rs 가 rtInd 를 읽거나 바꿀 때 -- 일봉 SMA 길이가 바뀌면 /api/trend 를 바로 다시 묻는다
pub fn set_user(v: &Value) {
    let old = USER.with(|u| std::mem::replace(&mut *u.borrow_mut(), v.clone()));
    if ["eth", "btc", "soxl", "qqq", "spy"].iter().any(|a| old[a]["sma50"] != v[a]["sma50"]) { ST.with(|s| s.borrow_mut().at[0] = f64::NEG_INFINITY); }
}
/// 일봉 SMA 요청 꼬리(«&sma=N» · 사용자가 안 바꿨으면 없음 = 서버 자산별 기본)
fn sma_q(asset: &str) -> String { let p = par(asset); if p.smad == par_base(asset).smad { String::new() } else { format!("&sma={}", p.smad) } }
/// 자산별 튜닝값(사용자 값 없이)
pub fn par_base(asset: &str) -> Par {
    #[cfg(test)]
    if TEST_LEGACY.with(|c| c.get()) { return match asset { "eth" | "btc" => LEGACY, "soxl" => Par { cci: LEGACY.cci, ..OFF }, _ => OFF }; }
    // RSI2 = 5종목 같은 기본값(LEGACY 15분·RSI2·10/90·SMA200) -- 12-09 4시간 MFE 확인: 기본값 5종목 엄격 통과 · 자산별 튜닝값은 고른 뒤 구간 불통과(docs/experiments/rsi2_mfe_confirm_20261209.md)
    match asset {
        "eth" => Par { orb: [Some((45, 72, 1)), Some((60, 144, 1))], ob: Some((900, 10)), ob5: Some(10), ..LEGACY },
        "btc" => Par { orb: [Some((45, 24, 1)), Some((60, 144, 1))], cci: Some((900, 14, 50.0, 1)), rdiv: Some((300, 3, 60, 14, 1)),
                       ob: Some((900, 10)), ob5: Some(20), fvg: Some((900, 0.25)), vwma: 20, ema: [5, 15], smma: [10, 50], bb: (20, 3.0), sw: [("2h", 20, 1), ("30m", 100, 1)], smad: 100,
                       nt: &["cci", "rdiv", "sw_h", "sw_l", "ob", "fvg", "ema_f", "ema_s", "smma_f", "smma_s", "vwma", "bb"], ..LEGACY },
        "soxl" => Par { orb: [Some((15, 144, -1)), Some((60, 72, 1))], cci: Some((7200, 14, 50.0, 1)), rdiv: Some((1800, 5, 30, 7, -1)),
                        ob: Some((900, 10)), ob5: Some(30), fvg: Some((300, 0.0)), vwma: 150, ema: [3, 50], smma: [21, 50], bb: (20, 3.0), sw: [("1h", 10, 1), ("30m", 20, 1)], smad: 30,
                        nt: &["orb_l", "rdiv", "ob", "ob5", "ema_f", "ema_s", "smma_f", "smma_s", "bb", "sma_d"], ..LEGACY },
        "qqq" => Par { orb: [Some((30, 24, -1)), Some((60, 72, 1))], cci: Some((1800, 30, 150.0, -1)), rdiv: Some((900, 3, 60, 14, -1)),
                       ob: Some((900, 30)), ob5: Some(10), fvg: Some((3600, 0.5)), vwma: 20, ema: [10, 89], smma: [30, 40], bb: (10, 1.5), sw: [("1h", 10, -1), ("15m", 20, -1)], smad: 20,
                       nt: &["orb_s", "orb_l", "sw_h", "sw_l", "ob", "fvg", "ema_f", "ema_s", "smma_f", "smma_s", "vwma", "bb", "sma_d"], ..LEGACY },
        "spy" => Par { orb: [Some((20, 24, -1)), Some((60, 144, -1))], cci: Some((1800, 14, 200.0, -1)), rdiv: Some((1800, 3, 30, 14, -1)),
                       ob: Some((1800, 10)), ob5: Some(10), fvg: Some((300, 0.0)), vwma: 100, ema: [3, 20], smma: [10, 100], bb: (10, 1.5), sw: [("1h", 10, -1), ("15m", 10, -1)], smad: 50,
                       nt: &["orb_s", "orb_l", "cci", "rdiv", "sw_h", "sw_l", "ob", "ema_f", "ema_s", "smma_f", "smma_s", "bb"], ..LEGACY },
        _ => OFF,
    }
}
/// 방향 표식·존 칩 끔(선 길이 = 이전 값)
const OFF: Par = Par { orb: [None; 2], cci: None, rsi: None, rdiv: None, ob: None, ob5: None, fvg: None, ..LEGACY };
/// 시험 미통과 칸 꼬리(« 미통과» · 통과·이전 값 = 없음)
/// 12-08 사용자 «미통과는 표시만 · 팝업 마지막 줄에 설명» -- 이름 끝 «*»(차트 꼬리표·판 줄·칩 이름 모두)
pub const NT_MARK: &str = "*";
/// 12-09 «A»: 옛 수익 bp 시험은 미통과지만 4시간 MFE(최대 이익) 재채점·심층 검증 v2 에서 5종목 견고 6칸에 든 차트 칩(스윙 고점·저점 돌파 · FVG 갭 방향) --
/// «*» 자리에 «†»(전진 기록으로 검증 중 · docs/experiments/mfe_candidates_deep_v2_20261209.md · 사전등록 mfe_robust6_fwd_prereg_20261209.md)
pub const MFE_SLOTS: [&str; 3] = ["sw_h", "sw_l", "fvg"];
pub const MFE_MARK: &str = "†";
fn mark(slot: &str) -> &'static str { if MFE_SLOTS.contains(&slot) { MFE_MARK } else { NT_MARK } }
pub fn nt(pr: &Par, slot: &str) -> &'static str { if pr.nt.contains(&slot) && !owned(pr, slot) { mark(slot) } else { "" } }
/// 지표 팝업 칩 이름(자산별 길이·tf · 칩 아래 칸이 전부 미통과면 꼬리) -- ETH = inp::CHIPS 이름 그대로
pub fn chip_name(asset: &str, key: &str, base: &str) -> String {
    let pr = par(asset);
    let all = |ks: &[&str]| if ks.iter().all(|k| pr.nt.contains(k) && !owned(&pr, k)) { mark(ks[0]) } else { "" };
    let sw = |j: usize, slot: &str| format!("{} 스윙{}{}", pr.sw[j].0, rev(pr.sw[j].2), all(&[slot]));
    match key {
        "ema5" => format!("EMA {}{}", pr.ema[0], all(&["ema_f"])), "ema20" => format!("EMA {}{}", pr.ema[1], all(&["ema_s"])),
        "smma21" => format!("SMMA {}{}", pr.smma[0], all(&["smma_f"])), "smma50" => format!("SMMA {}{}", pr.smma[1], all(&["smma_s"])),
        "vwma" => format!("VWMA {}{}", pr.vwma, all(&["vwma"])), "bb" => format!("{}{}", bb_name(pr.bb), all(&["bb"])),
        "sma50" => format!("일봉 SMA{}{}", pr.smad, all(&["sma_d"])), "sw1h" => sw(0, "sw_h"), "sw30m" => sw(1, "sw_l"),
        "veto" if pr.veto != LEGACY.veto => format!("추세 veto {}·{}", pr.veto.0, pr.veto.1), "vwap" if pr.vb != LEGACY.vb => format!("VWAP ±{}·{}σ", pr.vb[0], pr.vb[1]), "zz" if pr.zz != LEGACY.zz => format!("지그재그 {}%·×{}·{}봉", pr.zz[0], pr.zz[1], pr.zz[2]),
        "ob" => format!("{base}{}", all(&["ob", "ob5"])), "fvg" => pr.fvg.map_or(base.into(), |f| format!("FVG {}{}", tf_name(f.0), all(&["fvg"]))),
        "orb" => format!("{base}{}", all(&["orb_s", "orb_l"])), "cci" => pr.cci.map_or(base.into(), |c| format!("CCI {}{}{}", tf_name(c.0), rev(c.3), all(&["cci"]))),
        "rsi2" => pr.rsi.map_or(base.into(), |c| format!("{}{}", rsi_name(c), all(&["rsi2"]))), "rdiv" => pr.rdiv.map_or(base.into(), |c| format!("RSI 다이버전스{}{}", rev(c.4), all(&["rdiv"]))),
        _ => base.into(),
    }
}
/// 스윙 요청 꼬리(«&sw=2h.20,30m.100» · 이전 값 1h·30m N50 이면 없음 = 원본 주소)
fn sw_q(asset: &str) -> String {
    let sw = par(asset).sw;
    if sw.iter().zip(LEGACY.sw).all(|(a, b)| (a.0, a.1) == (b.0, b.1)) { return String::new(); }
    format!("&sw={}.{},{}.{}", sw[0].0, sw[0].1, sw[1].0, sw[1].1)
}
fn bb_name((n, k): (usize, f64)) -> String { if (n, k) == (20, 2.0) { "볼린저".into() } else { format!("볼린저 {n}·{k}σ") } }
fn rsi_name(c: (i64, usize, f64, usize, i8)) -> String { format!("RSI{} 눌림{}{}", c.1, if c.0 == 900 { String::new() } else { format!(" {}", tf_name(c.0)) }, rev(c.4)) }
#[cfg(test)]
thread_local! { pub static TEST_LEGACY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
/// 봉 초 → «15m»·«2h»
fn tf_name(sec: i64) -> String { if sec >= 3600 { format!("{}h", sec / 3600) } else { format!("{}m", sec / 60) } }
/// 방향 −1(튜닝이 고른 «반대로») 칸 이름 꼬리
fn rev(s: i8) -> &'static str { if s < 0 { " 반대" } else { "" } }

// ── dirCalc (DIRCALC-BEGIN ~ END 그대로) ──
/// 사건 하나 -- 없는 칸 = NaN(뉴욕 범위가 72봉 안에 안 뚫리면 d 0 · tk NaN)
#[derive(Clone, Debug)]
pub struct Ev { pub k: &'static str, pub d: i8, pub t: f64, pub tk: f64, pub p: f64, pub s0: f64, pub l: f64, pub hi: f64, pub lo: f64, pub w: f64, pub t_end: f64, pub t_race: f64,
                pub bh: f64, pub bl: f64, pub tq: f64, pub xq: f64, pub tp: f64, pub xp: f64 }
const NO: Ev = Ev { k: "", d: 0, t: f64::NAN, tk: f64::NAN, p: f64::NAN, s0: f64::NAN, l: f64::NAN, hi: f64::NAN, lo: f64::NAN, w: f64::NAN, t_end: f64::NAN, t_race: f64::NAN,
                    bh: f64::NAN, bl: f64::NAN, tq: f64::NAN, xq: f64::NAN, tp: f64::NAN, xp: f64::NAN };
struct B { t: i64, h: f64, l: f64, c: f64, n: i64 }
/// dirBars: 5분봉 → M초 봉 · 마지막 묶음(형성 중) 빼고 · 5분봉이 빠진 묶음 버림
fn bars(c5: &[Candle], m: i64) -> Vec<B> {
    let mut v: Vec<B> = vec![];
    for c in c5 {
        let t = c.time - c.time % m;
        match v.last_mut() { Some(b) if b.t == t => { b.h = b.h.max(c.high); b.l = b.l.min(c.low); b.c = c.close; b.n += 1; } _ => v.push(B { t, h: c.high, l: c.low, c: c.close, n: 1 }) }
    }
    v.pop();
    v.retain(|b| b.n == m / 300);
    v
}
/// dirRsi(Wilder · 첫 차분 0)
fn rsi(c: &[f64], n: usize) -> Vec<f64> {
    let (mut up, mut dn, nf) = (0.0, 0.0, n as f64);
    (0..c.len()).map(|i| {
        let d = if i > 0 { c[i] - c[i - 1] } else { 0.0 };
        let (u, w) = (d.max(0.0), (-d).max(0.0));
        if i == 0 { up = u; dn = w; } else { up += (u - up) / nf; dn += (w - dn) / nf; }
        if i + 1 >= n { if dn == 0.0 { 100.0 } else { 100.0 - 100.0 / (1.0 + up / dn) } } else { f64::NAN }
    }).collect()
}
fn cross(a: &[f64], i: usize, lv: f64) -> i8 { if a[i - 1] <= lv && a[i] > lv { 1 } else if a[i - 1] >= lv && a[i] < lv { -1 } else { 0 } }
/// nyOpens: 평일 뉴욕 09:30 = 서머타임(3월 둘째 일요일 ~ 11월 첫 일요일)이면 13:30 UTC · 아니면 14:30 -- 평일엔 바뀌는 순간(일요일 새벽)이 없어 날짜만 본다
fn ny_opens(t0: i64, t1: i64) -> Vec<i64> {
    let mut out = vec![];
    let mut d = t0.div_euclid(86_400) - 1;
    while d * 86_400 <= t1 {
        let wd = (d + 4).rem_euclid(7); // 0 = 일요일
        let (m, day) = crate::fp::month_day(d);
        let dst = match m { 4..=10 => true, 3 => day - wd >= 8, 11 => day - wd <= 0, _ => false };
        let s = d * 86_400 + if dst { 13 } else { 14 } * 3600 + 1800;
        if (1..=5).contains(&wd) && s >= t0 && s <= t1 { out.push(s); }
        d += 1;
    }
    out
}
/// dirCalc(c5, now) -- 마감 봉만
pub fn dir_calc(c5: &[Candle], now: i64, pr: &Par) -> Vec<Ev> {
    let mut ev = vec![];
    let b5 = bars(c5, 300);
    if b5.is_empty() { return ev; } // 원본은 t0 = 0 부터 날마다 돌지만 사건이 없다
    let idx = |t: i64| b5.binary_search_by_key(&t, |b| b.t).ok();
    for s0 in ny_opens(b5[0].t, now) {
        let Some(i0) = idx(s0) else { continue };
        for (slot, (l, win, sg)) in pr.orb.iter().enumerate().filter_map(|(j, x)| x.map(|x| (j, x))) {
            let m = l / 5;
            if i0 + m > b5.len() || b5[i0 + m - 1].t != s0 + (m as i64 - 1) * 300 { continue; }
            let (mut hi, mut lo) = (f64::NEG_INFINITY, f64::INFINITY);
            for b in &b5[i0..i0 + m] { hi = hi.max(b.h); lo = lo.min(b.l); }
            let w = hi - lo;
            if !(w > 0.0) { continue; }
            let br = (i0 + m..(i0 + m + win).min(b5.len())).find(|&j| b5[j].c > hi || b5[j].c < lo);
            let mut e = Ev { k: if slot == 0 { "orb30" } else { "orb60" }, s0: s0 as f64, l: l as f64, hi, lo, w, t_end: (s0 + l as i64 * 60 + win as i64 * 300) as f64, ..NO };
            if let Some(j) = br { (e.d, e.t, e.tk, e.p, e.t_race) = (sg * if b5[j].c > hi { 1 } else { -1 }, b5[j].t as f64, (b5[j].t + 300) as f64, b5[j].c, (b5[j].t + 73 * 300) as f64); }
            ev.push(e);
        }
    }
    if let Some((tf, n, th, sg)) = pr.cci {
        let b60 = bars(c5, tf);
        let nf = n as f64;
        let tp: Vec<f64> = b60.iter().map(|b| (b.h + b.l + b.c) / 3.0).collect();
        let cci: Vec<f64> = (0..tp.len()).map(|i| {
            if i + 1 < n { return f64::NAN; }
            let mut m = 0.0; for v in &tp[i + 1 - n..=i] { m += v / nf; }
            let mut a = 0.0; for v in &tp[i + 1 - n..=i] { a += (v - m).abs() / nf; }
            if a > 0.0 { (tp[i] - m) / (0.015 * a) } else { f64::NAN }
        }).collect();
        for i in 2 * n..b60.len() {
            let d = if cross(&cci, i, th) == 1 { 1 } else if cross(&cci, i, -th) == -1 { -1 } else { 0 };
            if d != 0 { ev.push(Ev { k: "cci", d: sg * d, t: b60[i].t as f64, tk: (b60[i].t + tf) as f64, p: b60[i].c, bh: b60[i].h, bl: b60[i].l, ..NO }); }
        }
    }
    if let Some((tf, n, lo, sm, sg)) = pr.rsi {
        let b15 = bars(c5, tf);
        let c15: Vec<f64> = b15.iter().map(|b| b.c).collect();
        let r2 = rsi(&c15, n);
        for i in (4 * n).max(sm) + 50..b15.len() {
            let tr = if sm > 0 {
                let mut s = 0.0; for v in &c15[i + 1 - sm..=i] { s += v / sm as f64; }
                let x = c15[i] - s;
                if x > 0.0 { 1 } else if x < 0.0 { -1 } else { 0 }
            } else { 0 };
            let (dn, up) = (cross(&r2, i, lo) == -1, cross(&r2, i, 100.0 - lo) == 1);
            let d = if sm == 0 { if dn { 1 } else if up { -1 } else { 0 } } else if tr == 1 && dn { 1 } else if tr == -1 && up { -1 } else { 0 };
            if d != 0 { ev.push(Ev { k: "rsi2", d: sg * d, t: b15[i].t as f64, tk: (b15[i].t + tf) as f64, p: c15[i], bh: b15[i].h, bl: b15[i].l, ..NO }); }
        }
    }
    let Some((tf, pv, lb, rn, sg)) = pr.rdiv else { return ev };
    let b15 = bars(c5, tf);
    let c15: Vec<f64> = b15.iter().map(|b| b.c).collect();
    let r14 = rsi(&c15, rn);
    for hi_side in [true, false] {
        let x: Vec<f64> = b15.iter().map(|b| if hi_side { b.h } else { b.l }).collect();
        let sd = if hi_side { 1.0 } else { -1.0 };
        let mut q: Option<usize> = None;
        let mut p = pv;
        while p + pv < b15.len() {
            if (p - pv..=p + pv).all(|j| sd * (x[j] - x[p]) <= 0.0) {
                if let Some(q) = q.filter(|&q| p >= 100 && p - q <= lb && r14[p].is_finite() && r14[q].is_finite() && sd * (x[p] - x[q]) > 0.0 && sd * (r14[p] - r14[q]) < 0.0) {
                    let kk = p + pv;
                    ev.push(Ev { k: "rdiv", d: sg * -sd as i8, t: b15[kk].t as f64, tk: (b15[kk].t + tf) as f64, p: c15[kk], bh: b15[kk].h, bl: b15[kk].l, tq: b15[q].t as f64, xq: x[q], tp: b15[p].t as f64, xp: x[p], ..NO });
                }
                q = Some(p);
            }
            p += 1;
        }
    }
    ev
}

// ── 그리기 요소(svg 요소 하나씩 · 문서 차례) ──
#[derive(Debug, Clone)]
pub enum E {
    /// polyline · line
    Poly { pts: Vec<[f64; 2]>, c: Col, a: f64, w: f64, dash: Option<[f64; 2]> },
    Rect { x: f64, y: f64, w: f64, h: f64, rx: f64, fill: Col, fa: f64, stroke: Option<(Col, f64)>, dash: Option<[f64; 2]> },
    /// 삼각형(닫힌 세 점) · 테 = 선(굵기)
    Tri { pts: [[f64; 2]; 3], fill: Col, stroke: Option<(Col, f64)> },
    /// dirPill 왼쪽 색 칸(왼쪽만 둥근 5) · hollow = 칠 없이 테만(오더블록 5분)
    Chip { x: f64, y: f64, w: f64, h: f64, c: Col, hollow: bool },
    /// mid = dominant-baseline middle · halo = 차트 바탕색 테(paint-order stroke)
    Text { x: f64, y: f64, s: String, size: f64, wt: u16, c: Col, anchor: Anchor, mid: bool, halo: bool },
    /// svg polygon = 위 곡선 → 아래 곡선 거꾸로(추세 veto 띠) · 플롯 [mt, pb] 로 자른다
    Band { pts: Vec<[f64; 2]>, c: Col, a: f64, y0: f64, y1: f64 },
    /// FVG 빗금 몸(pattern obHg·obHb: 6px 간격 45° 선 · 굵기 1.2 의 타일 안쪽 반 = 0.6 · 불투명 .55)
    Hatch { x: f64, y: f64, w: f64, h: f64, d: i8 },
    /// 칠 없는 path(M…L…) 여러 토막 -- «레벨 5분» 표식
    Path { segs: Vec<Vec<[f64; 2]>>, c: Col, a: f64, w: f64, dash: Option<[f64; 2]> },
    /// 테 굵기가 1 이 아닌 rect(가격 꼬리표 상자 · 지지·저항 띠) -- sa = 테 불투명
    Tag { x: f64, y: f64, w: f64, h: f64, rx: f64, fill: Col, fa: f64, stroke: Col, sa: f64, sw: f64 },
}

/// 판 줄·조건과 svg 요소 -- lines = 겹침 선 묶음(플롯 자르기) · pills = svg 바로 밑(구조 돌파 알약) · body = #dirmk 자른 몸 · marks = #dirmk 알약
#[derive(Default)]
pub struct Out { pub rows: Vec<Row>, pub cond: Vec<Cond>, pub lines: Vec<E>, pub pills: Vec<E>, pub body: Vec<E>, pub marks: Vec<E>,
                 /** 추세 veto 묶음 · #obfvg 몸(자름)·알약 */ pub veto: Vec<E>, pub ob_body: Vec<E>, pub ob_marks: Vec<E>,
                 /** fpNotes(가격 · 이름 · 색) -- 원본 넣는 차례 */ pub notes: Vec<(f64, String, Col)>, /** 가격 꼬리표 칸(tags) */ pub tags: Tags }

thread_local! { static WIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; static EXT: std::cell::RefCell<Ext> = std::cell::RefCell::new(Ext::default()); }
/// 다른 카드가 받은 자료로 그리는 선(page.rs 가 매 장): pain = 옵션 가까운 만기 max pain(10325 optFront · /api/gex) · hl = HL 고래 실측 청산가(9997 · /api/market-context hl_liq) (가격, 금액, 롱인가) · wv = 주간·앵커 VWAP
#[derive(Clone, Default)]
pub struct Ext { pub pain: Option<f64>, pub hl: Vec<(f64, f64, bool)>, /** 주간 VWAP · 앵커 VWAP 전일고 · 전일저(market-context profile -- 0 = 없음) */ pub wv: [f64; 3] }
pub fn set_ext(e: Ext) { EXT.with(|x| *x.borrow_mut() = e); }
/// 전체화면(page.rs) -- 지표 방향 판 위 16(8666 fpBoard top FPW ? 16 : 6 · 떠 있는 도구 줄 아래)
pub fn set_wide(on: bool) { WIDE.with(|w| w.set(on)); }
fn board_top() -> f64 { if WIDE.with(|w| w.get()) { 16.0 } else { 6.0 } }
pub struct In<'a> {
    pub g: &'a Geo,
    /// 보이는 봉(G.bars · 지금 tf) · chartFull(5분봉) · chartTfK 1·6·12
    pub bars: &'a [Candle], pub c5: &'a [Candle], pub tf_k: i64,
    pub asset: &'a str, pub panned: bool, /** latestLivePriceByAsset(0 = 없음) */ pub price: f64, pub dp: usize,
    pub trend: Option<&'a Value>, pub swing: Option<&'a Value>,
    /// 판 자리(fpBoardBox) -- [x, y, 폭, 높이]
    pub board: [f64; 4],
    /// 현재가 알약 값(없음 = 알약 없음) · riskLevels(levels)
    pub cur: Option<f64>, pub lv: &'a [Lv],
    /// fpWeek.pre(VWMA 앞 100시간 [시각, 종가, 거래량] -- 1m 보기 = 빈 것)
    pub pre: &'a [[f64; 3]],
}

/// measDur(초) -- 25분 · 1시간 30분 · 2일 3시간
pub fn meas_dur(s: f64) -> String {
    let m = (s / 60.0 + 0.5).floor() as i64; // Math.round
    let (d, h, mi) = (m / 1440, (m % 1440) / 60, m % 60);
    if d > 0 { if h > 0 { format!("{d}일 {h}시간") } else { format!("{d}일") } } else if h > 0 { if mi > 0 { format!("{h}시간 {mi}분") } else { format!("{h}시간") } } else { format!("{mi}분") }
}
/// measIdx(봉, 시각) -- 화면 밖은 봉 간격으로 연장
fn meas_idx(b: &[Candle], t: f64) -> f64 {
    let n = b.len();
    let step = if n > 1 { let s = b[n - 1].time - b[n - 2].time; if s != 0 { s as f64 } else { 300.0 } } else { 300.0 };
    if t <= b[0].time as f64 { return (t - b[0].time as f64) / step; }
    if t >= b[n - 1].time as f64 { return (n - 1) as f64 + (t - b[n - 1].time as f64) / step; }
    let (mut lo, mut hi) = (0, n - 1);
    while hi - lo > 1 { let mid = (lo + hi) >> 1; if b[mid].time as f64 <= t { lo = mid } else { hi = mid } }
    lo as f64 + (t - b[lo].time as f64) / (b[hi].time - b[lo].time) as f64
}
fn dcol(d: i8) -> Col { if d > 0 { Col::Good } else if d < 0 { Col::Bad } else { Col::Muted } }
/// dirTri 점(바닥 왼 · 바닥 오른 · 꼭지)
fn tri(cx: f64, cy: f64, d: i8, r: f64) -> [[f64; 2]; 3] { crate::dirb::tri_pts(cx, cy, d, r) }

/// 판 자리(G) -- dirPill 이 쓰는 것
struct Pg { ml: f64, mt: f64, cw: f64, pb: f64 }
/// dirPill -- placed 가 있으면 겹치면 한 줄씩 비킨다(q[3] 0 = 없음 → 알약 높이)
#[allow(clippy::too_many_arguments)]
fn pill(out: &mut Vec<E>, g: &Pg, placed: Option<&mut Vec<[f64; 4]>>, x: f64, y: f64, d: i8, name: &str, sub: &str, anchor: Anchor, small: bool, hollow: bool, m: Measure) {
    let (fs, h, hw, c) = if small { (10.0, 17.0, 16.0, dcol(d)) } else { (11.5, 20.0, 20.0, dcol(d)) };
    let nw = m(name, fs, 700);
    let sw = if sub.is_empty() { 0.0 } else { m(sub, fs - 1.0, 600) + 6.0 };
    let w = (if d != 0 { hw } else { 4.0 }) + nw + sw + 12.0;
    let xr = g.ml + g.cw;
    let l = (g.ml + 2.0).max((xr - 2.0 - w).min(match anchor { Anchor::Start => x, Anchor::End => x - w, Anchor::Middle => x - w / 2.0 }));
    let cl = |t: f64| (g.mt + 1.0).max((g.pb - 1.0 - h).min(t));
    let t0 = cl(y - h / 2.0);
    let mut t = t0;
    if let Some(pl) = placed {
        let hit = |t: f64| pl.iter().any(|q| l < q[0] + q[2] && q[0] < l + w && t < q[1] + (if q[3] != 0.0 { q[3] } else { h }) + 2.0 && q[1] < t + h + 2.0);
        for o in [h + 2.0, -(h + 2.0), 2.0 * (h + 2.0), -2.0 * (h + 2.0), 3.0 * (h + 2.0), -3.0 * (h + 2.0)] { if !hit(t) { break; } t = cl(t0 + o); }
        pl.push([l, t, w, h]);
    }
    out.push(E::Rect { x: l, y: t, w, h, rx: 5.0, fill: Col::ChartBg, fa: 0.94, stroke: Some((c, 0.6)), dash: None });
    if d != 0 {
        out.push(E::Chip { x: l, y: t, w: hw, h, c, hollow });
        out.push(E::Tri { pts: tri(l + hw / 2.0, t + h / 2.0, d, if small { 4.0 } else { 5.0 }), fill: if hollow { c } else { Col::OnFill }, stroke: None });
    }
    let tx = l + (if d != 0 { hw } else { 4.0 }) + 6.0;
    out.push(E::Text { x: tx, y: t + h / 2.0 + 0.5, s: name.into(), size: fs, wt: 700, c: Col::Text, anchor: Anchor::Start, mid: true, halo: false });
    if !sub.is_empty() { out.push(E::Text { x: tx + nw + 6.0, y: t + h / 2.0 + 0.5, s: sub.into(), size: fs - 1.0, wt: 600, c: Col::Muted, anchor: Anchor::Start, mid: true, halo: false }); }
}

/// renderCandleSvg «③ 일봉 SMA50 · 1h·30m 큰 스윙» + renderDirMarks -- 판 줄 차례도 원본대로(SMA50 → 1h 조건·돌파 → 30m → 뉴욕 → CCI → RSI2)
pub fn build(i: &In, m: Measure) -> Out {
    let mut o = Out::default();
    let (g, bars) = (i.g, i.bars);
    if bars.is_empty() { return o; }
    let (ml, mt, cw, pb) = (g.ml, g.mt, g.cw, g.plot_bottom);
    let x_at = |k: usize| g.x_at(k);
    let cx = |k: usize| fixed_num(x_at(k) + g.bw / 2.0, 1);
    let f1 = |v: f64| fixed_num(v, 1);
    let last = &bars[bars.len() - 1];
    if crate::inp::line_on("vwap") { vwap(i, &mut o); } // 지표 팝업 스위치(inp.rs mcLine)
    more(i, &mut o);
    // ── 일봉 SMA50 (/api/trend sma50 = [{t ms, v, c}] · 날 바뀐 곳은 수직) ──
    let s50 = i.trend.filter(|t| t["ok"] == true && crate::inp::line_on("sma50")).and_then(|t| t["sma50"].as_array());
    if let Some(s50) = s50.filter(|s| !s.is_empty() && last.close > 0.0) {
        let ent = |ms: f64| { let mut x = None; for e in s50 { if e["t"].as_f64().is_some_and(|t| t <= ms) { x = Some(e) } else { break } } x };
        let vals: Vec<Option<f64>> = bars.iter().map(|c| ent(c.time as f64 * 1000.0).and_then(|e| e["v"].as_f64())).collect();
        let v50 = vals[vals.len() - 1].unwrap_or(f64::NAN);
        let dc = ent(last.time as f64 * 1000.0).and_then(|e| e["c"].as_f64()).filter(|c| *c > 0.0);
        if v50 > 0.0 {
            let up = dc.unwrap_or(last.close) > v50;
            let mut pts = vec![];
            for (k, v) in vals.iter().enumerate() {
                let Some(v) = v.filter(|v| *v > 0.0) else { continue };
                if let Some(pv) = (k > 0).then(|| vals[k - 1]).flatten().filter(|p| *p > 0.0 && *p != v) { pts.push([f1(x_at(k)), f1(g.y_at(pv))]); pts.push([f1(x_at(k)), f1(g.y_at(v))]); }
                pts.push([cx(k), f1(g.y_at(v))]);
            }
            if pts.len() > 1 { o.lines.push(E::Poly { pts, c: dcol(if up { 1 } else { -1 }), a: 0.8, w: 1.6, dash: Some([10.0, 4.0]) }); }
            let sn = i.trend.and_then(|t| t["sma_n"].as_u64()).unwrap_or(50); // 12-08 자산별 길이(rtserve sma_days · 없으면 50)
            let sd_nt = nt(&par(i.asset), "sma_d");
            o.rows.push(Row { d: if up { 1 } else { -1 }, name: format!("일봉 추세{sd_nt}"), sub: format!("SMA{sn} {} · 오늘 내내", if up { "위" } else { "아래" }) });
            let y50 = g.y_at(v50);
            if y50 > mt + 8.0 && y50 < pb - 2.0 { o.notes.push((v50, format!("SMA{sn}·{}{sd_nt}", if up { "롱" } else { "숏" }), dcol(if up { 1 } else { -1 }))); }
        }
    }
    // ── 1h·30m 큰 스윙(/api/swing-lines) -- 판 있으면 이름은 판 «넘으면/깨면» 줄이 대신(차트 안 이름 = 꼬리표 칸 몫 · 안 옮김) ──
    if let Some(sw) = i.swing.filter(|s| s["ok"] == true) {
        let px = if i.price > 0.0 { i.price } else { last.close };
        let idx_at = |ms: f64| bars.iter().position(|c| c.time as f64 * 1000.0 >= ms);
        let pg = Pg { ml, mt, cw, pb };
        let pr = par(i.asset);
        for (j, (w, dash)) in [(1.5, [12.0, 4.0]), (1.2, [4.0, 3.0])].into_iter().enumerate() { // 큰·작은 스윙(자산별 tf · N 은 요청 sw= 로 서버가)
            if !crate::inp::line_on(["sw1h", "sw30m"][j]) { continue; }
            let (tf, _, sg) = pr.sw[j];
            let tg = format!("{}{}", rev(sg), nt(&pr, ["sw_h", "sw_l"][j]));
            let st = &sw[tf];
            for (side, d) in [("hi", 1i8), ("lo", -1)] {
                let lv = &st[side];
                let Some(price) = lv["price"].as_f64().filter(|p| *p > 0.0) else { continue };
                let Some(i0) = lv["known_t"].as_f64().and_then(idx_at) else { continue };
                let wait = !i.panned && px > 0.0 && if d > 0 { px > price } else { px < price };
                let y = f1(g.y_at(price));
                o.lines.push(E::Poly { pts: vec![[f1(ml.max(x_at(i0))), y], [ml + cw, y]], c: Col::Ink, a: if wait { 0.9 } else { 0.55 }, w, dash: Some(dash) });
                o.cond.push(Cond { d, tf: format!("{tf}{tg}"), v: to_fixed(price, i.dp), wait }); // d = 값 넘음/깨짐(반대 칸은 이름으로만)
                let yr = g.y_at(price);
                if yr > mt + 8.0 && yr < pb - 2.0 { o.notes.push((price, format!("{tf} 스윙 {}{tg}{}", if d > 0 { "고" } else { "저" }, if wait { "·마감 대기" } else { "" }), Col::Ink)); }
            }
            let lb = &st["last_break"];
            let (Some(t), Some(dir), Some(level)) = (lb["t"].as_f64(), lb["dir"].as_f64(), lb["level"].as_f64()) else { continue };
            let Some(ib) = idx_at(t).filter(|&k| k > 0) else { continue };
            let dir = dir as i8;
            let yb = g.y_at(level);
            o.rows.push(Row { d: sg * dir, name: format!("{tf} 구조 돌파{tg}"), sub: format!("{} 전", meas_dur(((last.time as f64 * 1000.0 - t) / 1000.0).max(0.0))) });
            if yb > mt + 8.0 && yb < pb - 2.0 { pill(&mut o.pills, &pg, None, x_at(ib), yb + if dir > 0 { -14.0 } else { 14.0 }, sg * dir, &format!("{tf} 돌파{tg}"), "", Anchor::Middle, false, false, m); }
        }
    }
    // ④ HL 고래 실측 청산가(9997): 롱 = 아래 빨강 · 숏 = 위 초록 · 금액 큰 둘씩 · 점선 1 3 · 굵기 1.2 · .55 · 이름(CODE 10609) «HL 롱청산»
    // max pain(10325): 가까운 만기 · --warn 둥근 점 줄(굵기 2 · .85) · 이름 «max pain» -- 화면 밖이면 안 그린다(11-12 «보이는 것만»)
    let ext = EXT.with(|e| e.borrow().clone());
    for (px, _usd, long) in &ext.hl {
        let y = g.y_at(*px);
        if y < mt || y > pb { continue; }
        let c = if *long { Col::Bad } else { Col::Good };
        o.lines.push(E::Poly { pts: vec![[ml, f1(y)], [ml + cw, f1(y)]], c, a: 0.55, w: 1.2, dash: Some([1.0, 3.0]) });
        o.notes.push((*px, format!("HL {}청산", if *long { "롱" } else { "숏" }), c));
    }
    if let Some(p) = ext.pain {
        let y = g.y_at(p);
        if y >= mt && y <= pb { o.lines.push(E::Poly { pts: vec![[ml, y], [ml + cw, y]], c: Col::Amber, a: 0.85, w: 2.0, dash: Some([0.1, 6.0]) }); /* 둥근 점 줄(draw.rs Dashed on < .5) */ o.notes.push((p, "max pain".into(), Col::Amber)); }
    }
    o.tags = tags(g, &o.notes, i.cur, i.lv, i.board, i.dp, m); // 가격 꼬리표 -- OB·방향 표식 알약이 그 글을 피한다(.edge-l)
    obfvg(i, &mut o, m);
    marks(i, &mut o, m);
    sg_rows(i, &mut o, m);
    if crate::inp::line_on("veto") { veto(i, &mut o); }
    o
}

/// 12-14 연구 S 등급 칩(sg.rs · inp.rs RES) → 판 줄(방향이 있을 때만) + 주말 4h 되돌림 ▲▼.
///   wkrev(docs/experiments/weekend_reversal_4h_20261213.md · 우연 검증 chance_audit_new_passes_20261214.md): 토·일 UTC 매시 τ 의 직전 4h 움직임 x → 다음 4h 는 −x 쪽
///   (순위 IC +.10 · 5종목 · 평일 ≈0 · 크기는 비용보다 작음 = 매매 아님). 표식 = 주말 4시간 눈금(UTC 0·4·…·20시)에서 |x| ≥ 매시 4h 움직임의 1σ(받은 5분봉 전체) 인 것만 · 판 줄 = 마지막 마감 시각.
///   bd5 = ±1%·±5% 같은 쪽일 때만(60분~4h 순위 IC +.03~.05) · btcob = |OBI-25| ≥ .1(ETH 1~60초 편상관 +.015).
fn sg_rows(i: &In, o: &mut Out, m: Measure) {
    let on = crate::inp::line_on;
    let mut placed: Vec<[f64; 4]> = o.tags.edge.iter().map(|e| [e[0], e[1], e[2], 0.0]).chain(rx_boxes(&o.ob_marks)).chain(rx_boxes(&o.marks)).collect(); // marks 와 같이 + 이미 붙은 이름표
    placed.push(i.board);
    if on("wkrev") && i.c5.len() >= 60 { let ev = wkrev(i, o); sg_marks(i, o, &mut placed, &ev, "주말 4h 되돌림", m); }
    if i.asset != "eth" { return; }
    if on("bd5") { sg_marks(i, o, &mut placed, &crate::sg::book_flips(), "호가 깊이", m); }
    if on("btcob") { sg_marks(i, o, &mut placed, &crate::sg::btc_flips(), "BTC 호가 기울기", m); }
    if on("bd5") { if let Some([d1, _, d5]) = crate::sg::book() { if d1 * d5 > 0.0 {
        o.rows.push(Row { d: d1.signum() as i8, name: "호가 깊이".into(), sub: format!("±1% {:+.0}% · ±5% {:+.0}%", d1 * 100.0, d5 * 100.0) });
    } } }
    if on("btcob") { if let Some(x) = crate::sg::btc() { if x.abs() >= 0.1 {
        o.rows.push(Row { d: x.signum() as i8, name: "BTC 호가 기울기".into(), sub: format!("OBI {x:+.2} · 1~60초") });
    } } }
}
/// 주말(토·일 UTC)이고 τ+4h 가 월요일 0시를 안 넘는가(rtresearch wkrev ok_wk 와 같은 정의 · τ = 초)
pub fn weekend4(t: i64) -> bool { let d = (t.div_euclid(86_400) + 4).rem_euclid(7); (d == 6 || d == 0) && t + 4 * 3600 <= (t.div_euclid(86_400) + if d == 6 { 2 } else { 1 }) * 86_400 }
/// 판 줄 + 사건(4h 마감 초, 되돌림 방향) -- 화면 창 5분봉 안 주말 4h 눈금 중 |4h| ≥ 1σ
fn wkrev(i: &In, o: &mut Out) -> Vec<(i64, i8)> {
    let cl: std::collections::HashMap<i64, f64> = i.c5.iter().map(|c| (c.time + 300, c.close)).collect(); // 마감 시각 → 종가
    let x_at = |t: i64| Some((cl.get(&t)? / cl.get(&(t - 4 * 3600))?).ln());
    let (t0, t1) = (i.c5[0].time + 300, i.c5[i.c5.len() - 1].time + 300);
    let xs: Vec<f64> = (t0.div_euclid(3600)..=t1.div_euclid(3600)).filter_map(|k| x_at(k * 3600)).collect(); // 매시 4h 움직임(겹침)
    if xs.len() < 24 { return vec![]; }
    let sd = (xs.iter().map(|x| x * x).sum::<f64>() / xs.len() as f64).sqrt(); // 4h 움직임 크기(평균 0 가정 · ponytail: 화면 창 안 5분봉 기준)
    let th = t1.div_euclid(3600) * 3600;
    if let Some(x) = x_at(th).filter(|x| weekend4(th) && x.abs() >= sd) {
        o.rows.push(Row { d: -x.signum() as i8, name: "주말 4h 되돌림".into(), sub: format!("직전 4h {:+.1}% · 다음 4h 반대 쪽", x * 100.0) });
    }
    (t0.div_euclid(14_400)..=t1.div_euclid(14_400)).map(|k| k * 14_400).filter(|&t| weekend4(t)).filter_map(|t| x_at(t).filter(|x| x.abs() >= sd).map(|x| (t, -x.signum() as i8))).collect()
}
/// 연구 칩 사건(마감 초, 방향) → 그 봉 ▲(저가 아래)·▼(고가 위) + 가장 최근 것에 이름표 -- marks(RSI2 등)와 같은 모양
fn sg_marks(i: &In, o: &mut Out, placed: &mut Vec<[f64; 4]>, ev: &[(i64, i8)], name: &str, m: Measure) {
    let (g, bars) = (i.g, i.bars);
    if bars.is_empty() || !(g.y_max > g.y_min) { return; }
    let step = match i.tf_k { 6 => 1800, 12 => 3600, _ => 300 } as f64;
    let (tv0, tv1) = (bars[0].time as f64, bars[bars.len() - 1].time as f64 + step);
    let (ml, mt, cw, pb) = (g.ml, g.mt, g.cw, g.plot_bottom);
    let y_p = |v: f64| mt + (g.y_max - v) * (pb - mt) / (g.y_max - g.y_min);
    let pg = Pg { ml, mt, cw, pb };
    let vis: Vec<(i64, i8)> = ev.iter().copied().filter(|e| e.0 as f64 > tv0 && e.0 as f64 <= tv1).collect();
    for (n, &(t, d)) in vis.iter().enumerate() {
        let k = meas_idx(bars, t as f64 - 1.0).floor();
        let Some(b) = bars.get(k as usize) else { continue };
        let (xx, y) = (ml + (k + g.x0b + 0.5) * g.slot, if d > 0 { y_p(b.low) + 5.0 } else { y_p(b.high) - 5.0 });
        if xx <= ml || xx >= ml + cw || y <= mt || y >= pb { continue; }
        let pts = if d > 0 { [[xx - 5.0, y + 7.0], [xx + 5.0, y + 7.0], [xx, y]] } else { [[xx - 5.0, y - 7.0], [xx + 5.0, y - 7.0], [xx, y]] };
        o.body.push(E::Tri { pts, fill: dcol(d), stroke: Some((BG, 1.0)) });
        if n == vis.len() - 1 { pill(&mut o.marks, &pg, Some(placed), xx, if d > 0 { y + 20.0 } else { y - 20.0 }, d, name, "", Anchor::Middle, cw < 520.0, false, m); }
    }
}
/// renderDirMarks -- 사건은 chartFull 로 · 보이는 창(과거로 옮기면 그 끝까지 알려진 것만)
fn marks(i: &In, o: &mut Out, m: Measure) {
    let (g, bars) = (i.g, i.bars);
    let pr = par(i.asset);
    let on = |k: &str| crate::inp::line_on(k) && match k { "orb" => pr.orb.iter().any(Option::is_some), "cci" => pr.cci.is_some(), "rsi2" => pr.rsi.is_some(), _ => pr.rdiv.is_some() }; // dirOn(mcLine · 자산별 Par)
    if !(on("orb") || on("cci") || on("rsi2") || on("rdiv")) || i.c5.len() < 300 || !(g.y_max > g.y_min) { return; }
    let ev = dir_memo(i.c5, &pr); // 원본 dirMemo
    let step = match i.tf_k { 6 => 1800, 12 => 3600, _ => 300 } as f64;
    let (tv0, tv1) = (bars[0].time as f64, bars[bars.len() - 1].time as f64 + step);
    let (ml, mt, cw, pb) = (g.ml, g.mt, g.cw, g.plot_bottom);
    let (slot, xr, ch) = (g.slot, ml + cw, pb - mt);
    let x_t = |t: f64| ml + (meas_idx(bars, t) + g.x0b) * slot;
    let y_p = |v: f64| mt + (g.y_max - v) * ch / (g.y_max - g.y_min);
    let x_c = |t_end: f64| ml + (meas_idx(bars, t_end - 1.0).floor() + g.x0b + 0.5) * slot;
    let in_plot = |x: f64, y: f64| x > ml && x < xr && y > mt && y < pb;
    let mut placed: Vec<[f64; 4]> = o.tags.edge.iter().map(|e| [e[0], e[1], e[2], 0.0]).chain(rx_boxes(&o.ob_marks)).collect(); // .edge-l·현재가 숫자 + #obfvg rect[rx] + 판 자리
    placed.push(i.board);
    let pg = Pg { ml, mt, cw, pb };
    let narrow = cw < 520.0;
    let ago = |t: f64| format!("{} 전", meas_dur((tv1 - t).max(0.0)));
    let tri_d = |x: f64, y: f64, d: i8| if d > 0 { [[x - 5.0, y + 7.0], [x + 5.0, y + 7.0], [x, y]] } else { [[x - 5.0, y - 7.0], [x + 5.0, y - 7.0], [x, y]] };
    let born = |e: &Ev| !e.tk.is_nan() && e.tk <= tv1 && e.tk > tv0;
    // 뉴욕 개장 범위(범위가 끝난 것만) -- 꼬리표·판 줄은 가장 최근 개장 하나
    let orbs: Vec<&Ev> = ev.iter().filter(|e| e.k.starts_with("orb") && e.s0 < tv1 && e.t_end.max(if e.t_race.is_nan() { 0.0 } else { e.t_race }) > tv0 && e.s0 + e.l * 60.0 <= tv1).collect();
    let orb_last = orbs.iter().map(|e| e.s0).fold(f64::NEG_INFINITY, f64::max);
    if on("orb") { for e in orbs {
        let big = e.l >= 60.0;
        let (x0, xm, x1) = (ml.max(x_t(e.s0)), x_t(e.s0 + e.l * 60.0), xr.min(x_t(e.t_end.min(tv1))));
        o.body.push(E::Rect { x: x0, y: y_p(e.hi), w: (x1 - x0).max(0.0), h: (y_p(e.lo) - y_p(e.hi)).max(1.0), rx: 0.0, fill: Col::Neutral, fa: if big { 0.05 } else { 0.04 }, stroke: Some((Col::Muted, 0.7)), dash: Some(if big { [6.0, 3.0] } else { [2.0, 3.0] }) });
        if xm > ml && xm < xr { o.body.push(E::Poly { pts: vec![[xm, y_p(e.hi)], [xm, y_p(e.lo)]], c: Col::Muted, a: 0.6, w: 1.0, dash: None }); }
        let lab = e.s0 == orb_last;
        if e.tk.is_nan() || e.tk > tv1 { // 아직 안 뚫림 -- 이름만(OB 꼬리표 pill 모양)
            if lab && y_p(e.hi) > mt && y_p(e.hi) < pb {
                let t_nt = nt(&pr, if e.k == "orb30" { "orb_s" } else { "orb_l" });
                let tag = if narrow { format!("뉴욕 {}분{t_nt}", e.l) } else { format!("뉴욕 개장 {}분 범위{t_nt}", e.l) };
                let (w, h) = (m(&tag, 11.0, 650) + 10.0, 17.0);
                let l = (ml + 2.0).max((xr - 2.0 - w).min(x0 + 6.0 - 5.0));
                let cl = |t: f64| (mt + 1.0).max((pb - 1.0 - h).min(t));
                let t0 = cl(y_p(e.hi) - if big { 11.0 } else { -11.0 } - h / 2.0);
                let hit = |t: f64| placed.iter().any(|q| l < q[0] + q[2] && q[0] < l + w && t < q[1] + h + 2.0 && q[1] < t + h + 2.0);
                let mut t = t0;
                for of in [19.0, -19.0, 38.0, -38.0, 57.0, -57.0] { if !hit(t) { break; } t = cl(t0 + of); }
                placed.push([l, t, w, 0.0]);
                o.marks.push(E::Rect { x: l, y: t, w, h, rx: 4.0, fill: BG, fa: 0.94, stroke: Some((Col::Muted, 0.85)), dash: None });
                o.marks.push(E::Text { x: l + w / 2.0, y: t + h / 2.0 + 0.5, s: tag, size: 11.0, wt: 650, c: Col::Muted, anchor: Anchor::Middle, mid: true, halo: false });
            }
            continue;
        }
        let (x, c, tgt, opp, xe) = (x_c(e.tk), dcol(e.d), e.p + e.d as f64 * e.w, e.p - e.d as f64 * e.w, xr.min(x_t(e.t_race.min(tv1))));
        for (v, op) in [(tgt, 0.75), (opp, 0.35)] { o.body.push(E::Poly { pts: vec![[x, y_p(v)], [xe, y_p(v)]], c, a: op, w: 1.0, dash: Some([3.0, 3.0]) }); }
        o.body.push(E::Tri { pts: tri_d(x, if e.d > 0 { y_p(e.lo) + 4.0 } else { y_p(e.hi) - 4.0 }, e.d), fill: c, stroke: Some((BG, 1.0)) });
        let sl = if e.k == "orb30" { 0 } else { 1 };
        let rv = format!("{}{}", rev(pr.orb[sl].map_or(1, |x| x.2)), nt(&pr, ["orb_s", "orb_l"][sl]));
        if lab { o.rows.push(Row { d: e.d, name: format!("뉴욕 {}분 돌파{rv}", e.l), sub: ago(e.tk) }); }
        if lab && y_p(tgt) > mt && y_p(tgt) < pb {
            let nm = if narrow { format!("뉴욕 {}분{rv}", e.l) } else { format!("뉴욕 {}분 돌파{rv}", e.l) };
            pill(&mut o.marks, &pg, Some(&mut placed), ml.max(x) + 10.0, y_p(tgt), e.d, &nm, "목표선", Anchor::Start, narrow, false, m);
        }
    } }
    let names = [("cci", pr.cci.map(|c| format!("CCI {}{}{}", tf_name(c.0), rev(c.3), nt(&pr, "cci")))), ("rsi2", pr.rsi.map(|c| format!("{}{}", rsi_name(c), nt(&pr, "rsi2")))),
                 ("rdiv", pr.rdiv.map(|c| format!("RSI 다이버전스{}{}", rev(c.4), nt(&pr, "rdiv"))))];
    for (k, short) in names.iter().filter_map(|(k, s)| s.as_deref().map(|s| (*k, s))) {
        if !on(k) { continue; }
        let vis: Vec<&Ev> = ev.iter().filter(|e| e.k == k && born(e)).collect();
        for (n, e) in vis.iter().enumerate() {
            let (x, y, c) = (x_c(e.tk), if e.d > 0 { y_p(e.bl) + 5.0 } else { y_p(e.bh) - 5.0 }, dcol(e.d));
            if k == "rdiv" { let tf = e.tk - e.t; o.body.push(E::Poly { pts: vec![[x_c(e.tq + tf), y_p(e.xq)], [x_c(e.tp + tf), y_p(e.xp)]], c, a: 0.8, w: 1.5, dash: None }); }
            o.body.push(E::Tri { pts: tri_d(x, y, e.d), fill: c, stroke: Some((BG, 1.0)) });
            if n != vis.len() - 1 { continue; } // 꼬리표·판 줄은 그 종류 가장 최근 것 하나
            o.rows.push(Row { d: e.d, name: short.into(), sub: ago(e.tk) });
            if in_plot(x, y) { pill(&mut o.marks, &pg, Some(&mut placed), x, if e.d > 0 { y + 20.0 } else { y - 20.0 }, e.d, short, "", Anchor::Middle, narrow, false, m); }
        }
    }
}

/// rect[rx] 자리(svg 문서 차례) -- 꼬리표 비키기가 남의 알약으로 쓴다
fn rx_boxes(v: &[E]) -> Vec<[f64; 4]> { v.iter().filter_map(|e| match *e { E::Rect { x, y, w, h, rx, .. } if rx > 0.0 => Some([x, y, w, h]), _ => None }).collect() }
/// JS 참(0·NaN·없음 = 거짓)
fn tru(v: Option<f64>) -> Option<f64> { v.filter(|x| *x != 0.0 && !x.is_nan()) }

// ── ③ 하루 VWAP ±σ(mcVwapOf · vsess 끔) ──
/// 4354 formingVwap: 형성 봉에 서버 VWAP 이 없으면 직전 봉 누적에서 잇는다(UTC 00시면 새로) -- 바꿨으면 참 · ponytail: 거래량 = 봉 volume(체결 수량 lvol 은 안 센다)
pub fn forming_vwap(cs: &mut [Candle]) -> bool {
    let n = cs.len();
    if n < 2 || tru(cs[n - 1].vwap).is_some() { return false; }
    let p = cs[n - 2];
    let c = &mut cs[n - 1];
    let v = (if c.volume.is_nan() { 0.0 } else { c.volume }).max(0.0);
    let tp = (c.high + c.low + c.close) / 3.0;
    let new_day = c.time.div_euclid(86_400) != p.time.div_euclid(86_400); // UTC 00시 = 하루 VWAP·아시아 세션이 같이 다시 시작
    let step = |m: Option<f64>, sd: Option<f64>, cc: Option<f64>| {
        let (m, sd, cc) = if new_day { (Some(0.0), 0.0, 0.0) } else { (m, tru(sd).unwrap_or(0.0), cc.unwrap_or(f64::NAN)) };
        let m = m.filter(|_| cc >= 0.0 && cc + v > 0.0)?;
        let n = cc + v;
        let m1 = (m * cc + tp * v) / n;
        Some((m1, ((cc * (sd * sd + m * m) + tp * tp * v) / n - m1 * m1).max(0.0).sqrt(), n))
    };
    match step(p.vwap, p.vsd, p.vcum) { Some((m, sd, n)) => (c.vwap, c.vsd, c.vcum) = (Some(m), Some(sd), Some(n)), None => c.vwap = None }
    match step(p.svwap, p.svsd, p.svcum) {
        Some((m, sd, n)) => (c.svwap, c.svsd, c.svcum, c.sstart, c.sname) = (Some(m), Some(sd), Some(n), if new_day { Some((c.time.div_euclid(86_400) * 86_400) as f64) } else { p.sstart }, if new_day { Some(0) } else { p.sname }),
        None => c.svwap = None,
    }
    true
}
/// 보이는 봉에 형성 봉 VWAP 을 얹는다(tfCandles 의 Object.assign -- 마지막 tf 봉 = 마지막 5분봉 값 · 못 이으면 vwap 만 비운다)
pub fn live_bars(c5: &[Candle], bars: &[Candle], k: i64) -> Vec<Candle> {
    let mut v = bars.to_vec();
    let mut c = c5[c5.len().saturating_sub(2)..].to_vec();
    if !forming_vwap(&mut c) { return v; }
    let z = c[c.len() - 1];
    if let Some(b) = v.last_mut().filter(|b| b.time == crate::view::tft(k, z.time)) {
        b.vwap = z.vwap;
        if z.vwap.is_some() { (b.vsd, b.vcum) = (z.vsd, z.vcum); }
        b.svwap = z.svwap;
        if z.svwap.is_some() { (b.svsd, b.svcum, b.sstart, b.sname) = (z.svsd, z.svcum, z.sstart, z.sname); }
    }
    v
}
fn vwap(i: &In, o: &mut Out) {
    let (g, bars) = (i.g, i.bars);
    let f1 = |v: f64| fixed_num(v, 1);
    let cx = |k: usize| f1(g.x_at(k) + g.bw / 2.0);
    let ses = crate::inp::line_on("vsess"); // mcVwapOf: 켜면 시장 세션 개장부터(seg = 개장 시각 · 이름) · 끄면 하루(seg = UTC 날)
    let vws: Vec<Option<(f64, f64, f64, &str)>> = bars.iter().map(|c| if ses { tru(c.svwap).map(|v| (v, tru(c.svsd).unwrap_or(0.0), c.sstart.unwrap_or(-1.0), c.sname.map_or("세션", |k| crate::data::SESS[k as usize]))) }
                                                             else { tru(c.vwap).map(|v| (v, tru(c.vsd).unwrap_or(0.0), c.time.div_euclid(86_400) as f64, "하루")) }).collect();
    let [b1, b2] = par(i.asset).vb; // 밴드 σ(기본 1·2 · 지표 팝업에서 바꿈)
    for (k, c, a, dash, w) in [(0.0, Col::Ink, 0.9, None, 2.0), (b1, Col::Muted, 0.45, Some([1.0, 4.0]), 1.0), (-b1, Col::Muted, 0.45, Some([1.0, 4.0]), 1.0),
                               (b2, Col::Muted, 0.35, Some([1.0, 6.0]), 1.0), (-b2, Col::Muted, 0.35, Some([1.0, 6.0]), 1.0)] {
        let (mut seg, mut pts) = (None, vec![]);
        let mut flush = |pts: &mut Vec<[f64; 2]>| { if pts.len() > 1 { o.lines.push(E::Poly { pts: std::mem::take(pts), c, a, w, dash }); } pts.clear(); };
        for (j, v) in vws.iter().enumerate() {
            let Some((v, sd, s, _)) = *v else { continue };
            if seg != Some(s) { flush(&mut pts); seg = Some(s); }
            pts.push([cx(j), f1(g.y_at(v + k * sd))]);
        }
        flush(&mut pts);
    }
    if let Some((v, _, _, nm)) = vws.iter().rev().find_map(|v| *v) {
        let y = g.y_at(v);
        if y > g.mt + 8.0 && y < g.plot_bottom - 2.0 { o.notes.push((v, if ses { format!("VWAP·{nm}") } else { "VWAP".into() }, Col::Muted)); }
    }
}

// ── ③ 볼린저 · 이동평균 다섯(mcBollinger · mcEma · mcSmma · mcVwma -- 지금 tf 전체 이력에서 센다) · 주간·앵커 VWAP ──
// 계산 ema·smma·bollinger 는 아래 «이동평균» 묶음(틱 보기와 같이 쓴다)
/// mcVwma: Σ(종가 × 거래량) ÷ Σ거래량 · n봉 중 하나라도 거래량이 없으면 그 점은 없다 -- rows = [(시각, 종가, 거래량)]
fn vwma(rows: &[(f64, f64, f64)], n: usize) -> Vec<(f64, f64)> {
    let (mut pv, mut v, mut have) = (0.0, 0.0, 0);
    rows.iter().enumerate().filter_map(|(j, &(t, c, q))| {
        if q > 0.0 { pv += q * c; v += q; have += 1; }
        if let Some(&(_, oc, qo)) = j.checked_sub(n).map(|k| &rows[k]).filter(|o| o.2 > 0.0) { pv -= qo * oc; v -= qo; have -= 1; }
        (have == n).then(|| (t, pv / v))
    }).collect()
}
/// 1주일 첫 봉 앞 = 서버 volPre(100시간)를 tf 봉으로 묶어 이어 붙인다(이어질 때만 -- 라이브 16시간만 볼 땐 사이가 빈다)
fn vwma_rows(full: &[Candle], pre: &[[f64; 3]], tf_k: i64) -> Vec<(f64, f64, f64)> {
    let (t0, mut rows) = (full.first().map_or(0, |c| c.time) as f64, Vec::<(f64, f64, f64)>::new());
    for &[t, c, q] in pre {
        let tt = crate::view::tft(tf_k, t as i64) as f64;
        if tt >= t0 { continue; }
        match rows.last_mut() { Some(a) if a.0 == tt => { a.1 = c; a.2 += q; } _ => rows.push((tt, c, q)) }
    }
    if rows.last().is_none_or(|a| a.0 + (300 * tf_k) as f64 != t0) { rows.clear(); }
    rows.extend(full.iter().map(|c| (c.time as f64, c.close, c.volume)));
    rows
}
fn val_at(m: &[(f64, f64)], t: f64) -> Option<f64> { m.binary_search_by(|e| e.0.total_cmp(&t)).ok().map(|k| m[k].1) }
/// 볼린저(20, 2σ) · EMA 5·20 · VWMA 100 · SMMA 21·50 · 주간·앵커 VWAP -- 원본 그리는 차례 · 선 모양 = LINE_DEF 기본(mcLine.st 설정은 안 옮김)
fn more(i: &In, o: &mut Out) {
    let on = crate::inp::line_on;
    let (g, bars) = (i.g, i.bars);
    let f1 = |v: f64| fixed_num(v, 1);
    let cx = |k: usize| f1(g.x_at(k) + g.bw / 2.0);
    let full = crate::view::tf_candles(i.c5, i.tf_k); // chartTfFull
    let tc: Vec<(f64, f64)> = full.iter().map(|c| (c.time as f64, c.close)).collect();
    let pr = par(i.asset);
    if on("bb") {
        let bb = bollinger(&tc, pr.bb.0, pr.bb.1);
        for j in [0, 2] {
            let pts: Vec<[f64; 2]> = bars.iter().enumerate().filter_map(|(k, c)| bb.binary_search_by(|e| e.0.total_cmp(&(c.time as f64))).ok().map(|q| [cx(k), f1(g.y_at(bb[q].1[j]))])).collect();
            if pts.len() > 1 { o.lines.push(E::Poly { pts, c: Col::Muted, a: 0.55, w: 1.0, dash: Some([3.0, 3.0]) }); }
        }
    }
    // --ma-*(styles.css 62~67 -- 밝은 테마는 draw.rs light_rgba 가 바꾼다 · 지표 칩 견본과 같은 색)
    let ma: [(&str, f64, Col); 5] = [("ema5", 1.2, Col::Rgb(0xe6, 0xd3, 0x6e)), ("ema20", 1.4, Col::Rgb(0xf0, 0x8f, 0xc6)),
        ("vwma", 1.6, Col::Rgb(0xd3, 0xc2, 0xff)), ("smma21", 1.4, Col::Rgb(0xc3, 0xe8, 0x8d)), ("smma50", 1.6, Col::Rgb(0x8e, 0xcb, 0xff))];
    for (k, w, c) in ma {
        if !on(k) { continue; }
        let m = match k {
            "ema5" => ema(&tc, pr.ema[0]), "ema20" => ema(&tc, pr.ema[1]), "smma21" => smma(&tc, pr.smma[0]), "smma50" => smma(&tc, pr.smma[1]),
            _ => vwma(&vwma_rows(&full, i.pre, i.tf_k), pr.vwma),
        };
        let pts: Vec<[f64; 2]> = bars.iter().enumerate().filter_map(|(q, b)| val_at(&m, b.time as f64).map(|v| [cx(q), f1(g.y_at(v))])).collect();
        if pts.len() > 1 { o.lines.push(E::Poly { pts, c, a: 0.85, w, dash: None }); }
        let Some(v) = bars.iter().rev().find_map(|b| val_at(&m, b.time as f64)) else { continue };
        let y = g.y_at(v);
        if y > g.mt + 8.0 && y < g.plot_bottom - 2.0 { o.notes.push((v, chip_name(i.asset, k, ""), c)); } // 꼬리표 = 칩 이름(자산별 길이 · 미통과)
    }
    // 주간·앵커 VWAP(/api/market-context profile -- 지금 값 하나라 가로선 · 위에서 아래 차례)
    if !on("wvwap") { return; }
    let wv = EXT.with(|e| e.borrow().wv);
    let mut rows: Vec<(f64, &str, Col, [f64; 2], f64, f64)> = [(wv[0], "주간 VWAP", Col::Ink, [8.0, 4.0], 0.55), (wv[1], "앵커 VWAP·전일고", Col::Muted, [2.0, 3.0], 0.7), (wv[2], "앵커 VWAP·전일저", Col::Muted, [2.0, 3.0], 0.7)]
        .into_iter().filter(|r| r.0 > 0.0).map(|(v, nm, c, d, a)| (v, nm, c, d, a, g.y_at(v))).collect();
    rows.sort_by(|a, b| a.5.total_cmp(&b.5));
    for (v, nm, c, dash, a, y) in rows {
        if y < g.mt || y > g.plot_bottom { continue; }
        o.lines.push(E::Poly { pts: vec![[g.ml, f1(y)], [g.ml + g.cw, f1(y)]], c, a, w: 1.2, dash: Some(dash) });
        o.notes.push((v, nm.replace("앵커 VWAP·", "앵커 "), Col::Muted)); // 원본 «앵커·전일고» → 꼬리표·범례 CODE 가 «앵커 전일고»
    }
}

// ── 가격 꼬리표 자료(riskLevels 8509 = nearestLiquidationLevel · painFarLevels · trendFlipLevels -- 셋 다 priceLeft · dashed) ──
/// 한 줄: band = 최대 고통 ±0.5%(화면 밖이면 데스크톱은 뺀다) · marker = 추세 전환(선 대신 플롯 오른쪽 끝 삼각형)
#[derive(Clone, Debug, PartialEq)]
pub struct Lv { pub val: f64, pub c: Col, pub label: String, pub width: f64, pub marker: bool, pub band: Option<[f64; 2]> }
// ── 이동평균(app.js mcEma 6330 · mcSmma 6340 · mcBollinger 6317) -- 입력 [(봉 시각, 종가)] → [(봉 시각, 값)](n 봉째부터 · 원본 Map 넣은 차례). 틱 보기(tick.rs)·5분 겹침(more)이 쓴다 ──
/// EMA(α = 2/(n+1) · 첫 값 = 처음 n봉 단순평균)
pub fn ema(full: &[(f64, f64)], n: usize) -> Vec<(f64, f64)> {
    let (a, nf, mut e) = (2.0 / (n as f64 + 1.0), n as f64, 0.0);
    full.iter().enumerate().filter_map(|(j, &(t, c))| { e = if j < n { e + c / nf } else { e + a * (c - e) }; (j + 1 >= n).then_some((t, e)) }).collect()
}
/// SMMA(Wilder RMA: 첫 값 = 처음 n봉 단순평균 · 그 뒤 (이전 × (n−1) + 종가) ÷ n)
pub fn smma(full: &[(f64, f64)], n: usize) -> Vec<(f64, f64)> {
    let (nf, mut s) = (n as f64, 0.0);
    full.iter().enumerate().filter_map(|(j, &(t, c))| { s = if j < n { s + c / nf } else { (s * (nf - 1.0) + c) / nf }; (j + 1 >= n).then_some((t, s)) }).collect()
}
/// 볼린저(n, k) -- [하단, 중앙, 상단](모분산 · 음수면 0)
pub fn bollinger(full: &[(f64, f64)], n: usize, k: f64) -> Vec<(f64, [f64; 3])> {
    let nf = n as f64;
    (n.max(1) - 1..full.len()).map(|j| {
        let (mut s, mut s2) = (0.0, 0.0);
        for q in &full[j + 1 - n..=j] { s += q.1; s2 += q.1 * q.1; }
        let (m, sd) = (s / nf, 0f64.max(s2 / nf - (s / nf) * (s / nf)).sqrt());
        (full[j].0, [m - k * sd, m, m + k * sd])
    }).collect()
}
fn pct_txt(r: f64) -> String { if r < 1.0 { "<1%".into() } else { format!("{r}%") } }
fn js_round(x: f64) -> f64 { (x + 0.5).floor() }
/// reach24(v) = liqReach(코인, v, latestLivePriceByAsset) -- all = /api/liq-tab?asset=all(S.all) · live 없으면 없음
fn reach24(all: Option<&Value>, asset: &str, v: f64, live: f64) -> Option<f64> {
    let sig = all?["coins"][asset]["sigma_d"].as_f64().filter(|s| *s > 0.0)?;
    (v > 0.0 && live > 0.0).then(|| js_round(crate::liqx::reach((v / live).ln().abs() / sig) * 100.0))
}
/// srLevelsLive(3): 1일 지도(latestLiquidationMap) 지지·저항 -- 지금가 쪽 · 지도 끝(levels_known_until 이 든 tf 봉 · 없으면 마지막 스냅숏 시) 뒤 5분봉이 안 지나간 것 · 서버 차례 3개 ·
///   모자라면 heatmap_bins(무게 5% 이상 · ±5% · 무게 → 가까운 순)로 채워 가격 순. → (저항, 지지) = [(가격, weight_pct)]
pub fn sr_live(map: Option<&Value>, live: f64, cs: &[Candle], tf_k: i64) -> Option<(Vec<(f64, f64)>, Vec<(f64, f64)>)> {
    let map = map.filter(|m| crate::srl::truthy(&m["warmed_up"]))?;
    let cur = if live > 0.0 { live } else { map["current_price"].as_f64().unwrap_or(0.0) };
    if !(cur > 0.0) { return None; }
    let tf_t = |t: f64| if tf_k > 1 { t - t % (300.0 * tf_k as f64) } else { t };
    let since = match map["levels_known_until"].as_str().and_then(crate::data::iso_ms) {
        Some(ms) => tf_t((ms / 1000.0).floor()),
        None => map["heatmap_history"].as_array().and_then(|h| h.last()).and_then(|s| s["ts_utc"].as_str()).and_then(crate::data::iso_ms).map_or(f64::INFINITY, |t| (t / 3600e3).floor() * 3600.0),
    };
    let pw = |v: &Value| (v["price"].as_f64().unwrap_or(f64::NAN), v["weight_pct"].as_f64().unwrap_or(f64::NAN));
    let live_ok = |p: f64, below: bool| p > 0.0 && (if below { p < cur } else { p > cur }) && !cs.iter().any(|c| c.time as f64 >= since && c.low <= p && p <= c.high);
    let pick = |key: &str, below: bool| {
        let lv: Vec<(f64, f64)> = map[key].as_array().into_iter().flatten().map(pw).collect();
        let keep: Vec<(f64, f64)> = lv.iter().copied().filter(|q| live_ok(q.0, below)).take(3).collect();
        if keep.len() >= 3 { return keep; }
        let mut more: Vec<(f64, f64)> = map["heatmap_bins"].as_array().into_iter().flatten().map(pw)
            .filter(|b| !lv.iter().any(|q| q.0 == b.0) && b.1 >= 0.05 && (b.0 - cur).abs() / cur <= 0.05 && live_ok(b.0, below)).collect();
        more.sort_by(|a, b| b.1.total_cmp(&a.1).then((a.0 - cur).abs().total_cmp(&(b.0 - cur).abs())));
        let mut out: Vec<(f64, f64)> = keep.iter().copied().chain(more.into_iter().take(3 - keep.len())).collect();
        out.sort_by(|a, b| if below { b.0.total_cmp(&a.0) } else { a.0.total_cmp(&b.0) });
        out
    };
    Some((pick("resistance_levels", false), pick("support_levels", true)))
}
/// riskLevels(8509 · 풋프린트): nearestLiquidationLevel(지지1~3 → 저항1~3 · «지지1 58%» = 24시간 안 닿을 확률) · painFarLevels(12h·1일·1주·1달 최대 고통 · 같은 쪽 ±0.35% 는 하나로) ·
///   trendFlipLevels(보이는 봉 범위 안 뒤집힘 가격 · 7일선 뺌). map = 1일 지도 · all = S.all · trend = /api/trend · live = latestLivePriceByAsset · cs = 5분봉 · vis = 보이는 봉
#[allow(clippy::too_many_arguments)]
pub fn levels(map: Option<&Value>, all: Option<&Value>, trend: Option<&Value>, live: f64, cs: &[Candle], tf_k: i64, asset: &str, vis: &[Candle]) -> Vec<Lv> {
    let mut out = vec![];
    if let Some((res, sup)) = sr_live(map, live, cs, tf_k) {
        for (lv, c, tag) in sup.iter().enumerate().map(|(i, q)| (q, Col::Good, format!("지지{}", i + 1))).chain(res.iter().enumerate().map(|(i, q)| (q, Col::Bad, format!("저항{}", i + 1)))) {
            let r = reach24(all, asset, lv.0, live);
            out.push(Lv { val: lv.0, c, label: format!("{tag}{}", r.map_or(String::new(), |r| format!(" {}", pct_txt(r)))),
                          width: js_round(1.0 + if lv.1.is_nan() { 0.0 } else { lv.1 } * 3.0).clamp(1.0, 4.0), marker: false, band: None });
        }
    }
    // painFarLevels: (Lv, 위 쪽?, 이름들, 확률 글)
    let mut pf: Vec<(Lv, bool, String, String)> = vec![];
    if let Some(r) = crate::liqx::pain_of(all.map(|a| &a["coins"][asset]).filter(|e| !e.is_null()), live, cs) {
        for (ix, nm) in [(0, "12h"), (1, "1일"), (4, "1주"), (6, "1달")] {
            let Some(q) = r.per[ix] else { continue };
            for (z, c, up) in [(q.dn, Col::Good, false), (q.up, Col::Bad, true)] {
                let Some(z) = z else { continue };
                if let Some(s) = pf.iter_mut().find(|o| o.1 == up && (o.0.val / z.px - 1.0).abs() <= 0.0035) { s.2 = format!("{}·{nm}", s.2); s.0.label = format!("{} 고통 {}", s.2, s.3); continue; }
                let pt = pct_txt(js_round(z.p * 100.0));
                pf.push((Lv { val: z.px, c, label: format!("{nm} 고통 {pt}"), width: 1.0, marker: false, band: Some([z.px * 0.995, z.px * 1.005]) }, up, nm.into(), pt));
            }
        }
    }
    out.extend(pf.into_iter().map(|q| q.0));
    if let (Some(t), false) = (trend.filter(|t| t["ok"] == true), vis.is_empty()) {
        let (lo, hi) = vis.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |a, c| (a.0.min(c.low), a.1.max(c.high)));
        for v in t["votes"].as_array().into_iter().flatten() {
            let fp = v["flip_price"].as_f64().unwrap_or(f64::NAN);
            if v["L"].as_f64() == Some(7.0) || !(fp >= lo && fp <= hi) { continue; }
            out.push(Lv { val: fp, c: Col::Muted, label: format!("추세{}일", v["L"]), width: 1.0, marker: true, band: None });
        }
    }
    out
}

/// 꼬리표 칸 결과 -- v = svg 요소(가격 순 · 선 이름 칸 + 레벨 띠·선·삼각형·지시선·상자·글) · band = 최대 고통 ±0.5% 옅은 띠(bg 캔버스 · 격자 앞) ·
///   cur_y = 현재가 알약 y · edge = 남(OB·방향 표식·레벨 5분)이 피할 글 [왼, 위, 폭, 글 크기](.edge-l · 현재가 숫자 -- 원본은 800 굵기 · <title> 글까지 잰다)
#[derive(Default, Clone)]
pub struct Tags { pub v: Vec<E>, pub band: Vec<E>, pub cur_y: Option<f64>, pub edge: Vec<[f64; 4]> }
/// priceLabels(9166~ · 10588~ · 데스크톱 풋프린트 · legOn · LBL "C"): 현재가(cur = 알약 값) · 레벨(lv) · 선 이름(ns) → 화면 밖 지지·저항·고통 빼기 →
///   겹침 회피(declutterTagY -- 선 이름이 있으면 19 · 없으면 22) → 차례대로 그리기 · 위 범례 두 줄. CODE(앵커·HL 줄임)는 이름을 넣는 쪽이 미리 줄인다
#[allow(clippy::too_many_arguments)]
pub fn tags(g: &Geo, ns: &[(f64, String, Col)], cur: Option<f64>, lv: &[Lv], board: [f64; 4], dp: usize, m: Measure) -> Tags {
    let (mt, pb, f1) = (g.mt, g.plot_bottom, |v: f64| fixed_num(v, 1));
    let clampy = |r: f64| if r < mt { mt + 2.0 } else if r > pb { pb - 2.0 } else { r };
    enum K { Cur(f64), Lv(usize), Note(usize) }
    let mut t = Tags::default();
    // (rawY, realY, 무엇) -- 넣은 차례 = 현재가 → 레벨 → 선 이름(동점 = 이 차례)
    let mut l: Vec<(f64, f64, K)> = cur.filter(|c| *c > 0.0).map(|c| { let r = g.y_at(c); (r, clampy(r), K::Cur(c)) }).into_iter().collect();
    for (j, p) in lv.iter().enumerate() {
        // 12-14 사용자 «띠 → 중간 굵은 선»: 고통 ±0.5% 띠는 안 그린다(band 는 화면 밖 칩 빼기 판정에만 · t.band 는 빈 채)
        let r = g.y_at(p.val);
        if (r < mt || r > pb) && (p.band.is_some() || p.label.starts_with("지지") || p.label.starts_with("저항")) { continue; } // 11-12 화면 밖 칩 안 단다
        l.push((r, clampy(r), K::Lv(j)));
    }
    l.extend(ns.iter().enumerate().map(|(k, n)| { let r = g.y_at(n.0); (r, clampy(r), K::Note(k)) }));
    let gap = if ns.is_empty() { 22.0 } else { 19.0 };
    l.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut adj: Vec<f64> = vec![0.0; l.len()];
    let mut prev = f64::NEG_INFINITY;
    for (k, p) in l.iter().enumerate() { adj[k] = p.1.max(prev + gap).max(mt + 9.0); prev = adj[k]; }
    prev = f64::INFINITY;
    for k in (0..l.len()).rev() { adj[k] = adj[k].min(prev - gap).min(pb - 9.0); prev = adj[k]; }
    let tag_l = |y: f64| if y + 9.0 > board[1] && y - 9.0 < board[1] + board[3] { board[0] + board[2] + 8.0 } else { g.ml + 8.0 }; // tagLeftX(판 옆)
    let mut v = vec![];
    let mut items = vec![];
    for (k, p) in l.iter().enumerate() {
        let label_y = (mt + 9.0).max((pb - 9.0).min(adj[k]));
        match p.2 {
            K::Cur(c) => { // 알약은 fp.rs 가 그린다 -- 밀렸으면 프로파일 오른쪽 끝에서 세로 지시선 · 숫자 상자(data-live label · with-price num)
                t.cur_y = Some(label_y);
                // 12-03 시안 B: 알약이 왼쪽 기둥 위(fp.rs pill) -- 지시선도 왼쪽 끝 · 오른쪽 꼬리표 자리는 안 잡는다
                let lx = g.cols_left().map_or(g.x_rr + 1.0, |b| b.0 - 1.0);
                if (label_y - p.1).abs() > 2.0 { v.push(E::Poly { pts: vec![[lx, f1(p.1)], [lx, f1(label_y)]], c: Col::Accent, a: 0.6, w: 1.0, dash: None }); }
                let w = m(&to_fixed(c, dp), 14.0, 800) + 4.0;
                if g.cols_left().is_none() { t.edge.push([g.x_rr - 9.0 - w, label_y + 4.5 - 15.0, w, 14.0]); }
            }
            K::Note(j) => {
                let (y, c) = (f1(p.1), ns[j].2);
                v.push(E::Poly { pts: vec![[g.ml + g.cw, y], [g.x_rr - 14.0, y]], c, a: 0.3, w: 1.0, dash: Some([2.0, 3.0]) });
                v.push(E::Rect { x: g.x_rr - 13.5, y: y - 1.5, w: 13.0, h: 3.0, rx: 1.5, fill: c, fa: 1.0, stroke: None, dash: None }); // h10 · 굵기 3 둥근 끝
                items.push((&ns[j].1, c));
            }
            K::Lv(j) => {
                let (q, real_y) = (&lv[j], p.1);
                let (off_top, off_bot) = (p.0 < mt, p.0 > pb);
                let op = if off_top || off_bot { 0.72 } else { 1.0 };
                let x_l = if real_y > g.quad_y - 8.0 { g.trade_x0 } else { g.ml }; // 레인 높이 = 프로파일 기둥 쪽만(TRADE_L 0)
                // 12-03 펜 메모 «지지/저항 라인이 호가 프로파일과 같은 띠라 호가가 안 보인다 → 차트 안에서만»: 기둥이 왼쪽(시안 B)이면 오른쪽 끝 = 플롯 끝(호가 띠 위로 안 감)
                let x_r = if g.cols_left().is_some() { g.ml + g.cw } else { g.x_rr + 2.0 };
                if !q.marker && x_r > x_l {
                    // 12-14 사용자 «지지·저항·고통 띠 → 중간 굵은 선»: 실선 2px(전엔 지지·저항 = 세기만큼 두꺼운 반투명 띠 · 고통 = 점선 + ±0.5% 띠)
                    v.push(E::Poly { pts: vec![[x_l, real_y], [x_r, real_y]], c: q.c, a: op, w: 2.0, dash: None });
                }
                let tl = tag_l(label_y);
                if (label_y - real_y).abs() > 2.0 { v.push(E::Poly { pts: vec![[tl + 1.0, f1(real_y)], [tl + 1.0, f1(label_y)]], c: q.c, a: 0.6, w: 1.0, dash: None }); }
                let s = format!("{}{}", q.label, if off_top { "↑" } else if off_bot { "↓" } else { "" });
                v.push(E::Tag { x: tl, y: label_y - 9.0, w: m(&s, 10.5, 700) + 10.0, h: 18.0, rx: 3.0, fill: Col::ChartBg, fa: 1.0, stroke: q.c, sa: 1.0, sw: 1.0 });
                v.push(E::Text { x: tl + 5.0, y: label_y + 4.0, s: s.clone(), size: 10.5, wt: 700, c: q.c, anchor: Anchor::Start, mid: false, halo: false });
                let full = format!("{s}{s} {}", to_fixed(q.val, dp)); // textContent = 글 + <title>(글 가격)
                t.edge.push([tl + 5.0 - 2.0, label_y + 4.0 - 10.5 - 1.0, m(&full, 10.5, 800) + 4.0, 10.5]);
                if q.marker { // markerPoints(ml + cw, realY) -- 꼭짓점이 그 가격 행
                    let (x, y) = (g.ml + g.cw, real_y);
                    v.push(E::Band { pts: vec![[x, y], [x + 8.0, y - 5.0], [x + 8.0, y + 5.0], [x, y]], c: q.c, a: op, y0: f64::NEG_INFINITY, y1: f64::INFINITY });
                }
            }
        }
    }
    if mt >= 44.0 { // 10857 위 범례 두 줄(오른쪽 끝 = 플롯 끝 − 4)
        let (x0, x_end, half) = (g.ml + 8.0, g.ml + g.cw - 4.0, items.len().div_ceil(2));
        let rows = [&items[..half], &items[half..]];
        let row_w = |r: &[(&String, Col)], f: f64| r.iter().fold(-12.0, |a, it| a + 14.0 + m(it.0, f, 700) + 12.0);
        let fs = if rows.iter().map(|r| row_w(r, 10.0)).fold(f64::MIN, f64::max) > x_end - x0 { 9.0 } else { 10.0 };
        let ww = rows.iter().map(|r| row_w(r, fs)).fold(f64::MIN, f64::max);
        for (ri, r) in rows.iter().enumerate() {
            let (mut x, y) = (x_end - ww, mt - 38.0 + ri as f64 * 14.0);
            for (name, c) in r.iter() {
                v.push(E::Rect { x: f1(x) - 1.5, y: y - 5.0, w: 13.0, h: 3.0, rx: 1.5, fill: *c, fa: 1.0, stroke: None, dash: None });
                v.push(E::Text { x: f1(x + 14.0), y, s: name.to_string(), size: fs, wt: 700, c: *c, anchor: Anchor::Start, mid: false, halo: false });
                x += 14.0 + m(name, fs, 700) + 12.0;
            }
        }
    }
    t.v = v;
    t
}

// ── 추세 veto(SMA144 ±K×ATR 히스테리시스 · 서버 값 · 형성 봉 한 칸 전진은 점선) ──
/// 사용자 값 추세 veto: 5분봉에서 서버 trend_veto_rows 와 같은 정의(SMA n · ATR = TR 지수평균 α 1/n adjust · 띠 ±k·ATR 밖으로 나가야 방향이 바뀜) →
///   보이는 봉마다 그 칸과 겹치는 마지막 5분봉 값. ponytail: 형성 중 5분봉도 그대로 넣는다(서버 길은 마감봉 + 형성 봉 한 칸 전진) -- 끝 한 칸이 흔들린다
fn user_veto(i: &In, (n, k): (usize, f64)) -> Vec<(usize, f64, f64, f64)> {
    let c5 = i.c5;
    let (a, nf) = (1.0 / n as f64, n as f64);
    let (mut sum, mut num, mut den, mut cur) = (0.0, 0.0, 0.0, f64::NAN);
    let v: Vec<Option<(f64, f64, f64)>> = c5.iter().enumerate().map(|(j, c)| {
        sum += c.close;
        if j >= n { sum -= c5[j - n].close; }
        let tr = if j == 0 { c.high - c.low } else { (c.high - c.low).max((c.high - c5[j - 1].close).abs()).max((c.low - c5[j - 1].close).abs()) };
        (num, den) = (num * (1.0 - a) + tr, den * (1.0 - a) + 1.0);
        if j + 1 < n { return None; }
        let (sma, atr) = (sum / nf, num / den);
        let (dev, eps) = ((c.close - sma) / sma, k * atr / c.close);
        if dev > eps { cur = 1.0 } else if dev < -eps { cur = -1.0 }
        (sma.is_finite() && atr.is_finite()).then_some((sma, atr, cur))
    }).collect();
    let span = 300 * i.tf_k;
    i.bars.iter().enumerate().filter_map(|(q, b)| {
        let j = c5.partition_point(|c| c.time < b.time + span).checked_sub(1).filter(|&j| c5[j].time + 300 > b.time)?;
        v[j].map(|(s, a, d)| (q, s, a, d))
    }).collect()
}
fn veto(i: &In, o: &mut Out) {
    let (g, bars) = (i.g, i.bars);
    let fin = |v: Option<f64>| v.filter(|x| x.is_finite());
    let pv = par(i.asset).veto;
    let user = pv != LEGACY.veto; // 사용자 값 = 5분봉에서 다시 계산(서버 값은 144·1.0 뿐)
    let mut vp: Vec<(usize, f64, f64, f64)> = if user { user_veto(i, pv) } else { bars.iter().enumerate().filter_map(|(k, c)| Some((k, fin(c.sma)?, fin(c.atr)?, c.veto.unwrap_or(f64::NAN)))).collect() };
    let bk = if user { pv.1 } else { tru(bars.iter().find_map(|c| fin(c.vk))).unwrap_or(1.0) };
    let n = bars.len();
    let mut live = false;
    if let (false, Some(l), Some(&(pi, ps, pa, pv))) = (user, bars.last(), vp.last()) {
        if pi + 2 == n && fin(l.sma).is_none() {
            let pc = &bars[n - 2];
            let (vn, drop) = (pc.vn.unwrap_or(f64::NAN), pc.drop.unwrap_or(f64::NAN));
            if vn > 0.0 && drop.is_finite() && l.close > 0.0 {
                let sma = ps + (l.close - drop) / vn;
                let tr = (l.high - l.low).max((l.high - pc.close).abs()).max((l.low - pc.close).abs());
                let atr = pa + (tr - pa) / vn;
                let (dev, eps) = ((l.close - sma) / sma, bk * atr / l.close);
                vp.push((n - 1, sma, atr, if dev > eps { 1.0 } else if dev < -eps { -1.0 } else { pv }));
                live = true;
            }
        }
    }
    if vp.len() < 2 { return; }
    let f1 = |v: f64| fixed_num(v, 1);
    let cx = |k: usize| g.x_at(k) + g.bw / 2.0;
    let pt = |p: &(usize, f64, f64, f64), v: f64| [f1(cx(p.0)), f1(g.y_at(v))];
    let mut band: Vec<[f64; 2]> = vp.iter().map(|p| pt(p, p.1 + bk * p.2)).collect();
    band.extend(vp.iter().rev().map(|p| pt(p, p.1 - bk * p.2)));
    o.veto.push(E::Band { pts: band, c: Col::Muted, a: 0.14, y0: g.mt, y1: g.plot_bottom });
    let rk = if bk < 1.8 { 2.0 } else { 1.0 };
    for (kk, c, a, dash) in [(bk, Col::Good, 0.62, None), (-bk, Col::Bad, 0.62, None), (rk, Col::Good, 0.30, Some([2.0, 4.0])), (-rk, Col::Bad, 0.30, Some([2.0, 4.0]))] {
        o.veto.push(E::Poly { pts: vp.iter().map(|p| pt(p, p.1 + kk * p.2)).collect(), c, a, w: 1.25, dash });
    }
    let last = vp[vp.len() - 1];
    let side = last.3;
    let col = if side > 0.0 { Col::Good } else if side < 0.0 { Col::Bad } else { Col::Muted };
    let closed = &vp[..vp.len() - live as usize];
    if closed.len() >= 2 { o.veto.push(E::Poly { pts: closed.iter().map(|p| pt(p, p.1)).collect(), c: col, a: 0.85, w: 2.0, dash: None }); }
    if live { let q = closed[closed.len() - 1]; o.veto.push(E::Poly { pts: vec![pt(&q, q.1), pt(&last, last.1)], c: col, a: 0.6, w: 2.0, dash: Some([3.0, 3.0]) }); }
    let lc = bars[last.0].close;
    let z = if last.2 > 0.0 && lc.is_finite() { (lc - last.1).abs() / last.2 } else { f64::NAN };
    let grade = if !z.is_finite() { "" } else if z >= 2.0 { " · 강" } else if z >= 1.0 { " · 보통" } else { " · 약" };
    let s = format!("{}{}", if side > 0.0 { "추세 veto: 롱만" } else if side < 0.0 { "추세 veto: 숏만" } else { "추세 veto: 워밍업" },
                    if side == 0.0 { String::new() } else { format!("{grade}{}", if z.is_finite() { format!(" ({}×ATR)", to_fixed(z, 1)) } else { String::new() }) });
    let y = (g.y_at(last.1) - 5.0).max(g.mt + 10.0).min(g.mt + g.ch - 4.0);
    o.veto.push(E::Text { x: cx(last.0) - 4.0, y, s, size: 9.0, wt: 400, c: col, anchor: Anchor::End, mid: false, halo: true });
}

// ── 오더블록(obFvgCalc · OB 만 -- FVG 는 기본 끔) ──
const OB_N: usize = 50; // 화면 계산 문턱(c5 ≥ 4·50봉) · 존 N 은 Par
const OB_LIFE: usize = 100;
struct Bo { t: i64, o: f64, h: f64, l: f64, c: f64 }
struct Ob { d: i8, t0: i64, tk: i64, k: usize, lo: f64, hi: f64, age: i64, ti: Option<usize>, res: Option<&'static str>, rt: i64 }
/// dir_calc·ob_calc 는 c5(chartFull 5분봉)만 본다 -- 같은 c5(값까지)면 지난 결과(새 체결로 형성 봉이 바뀌거나 1주일·새 봉이 붙으면 다시 센다)
#[derive(Default)]
struct Memo { c5: Vec<Candle>, par: Par, dir: Option<Rc<Vec<Ev>>>, ob: Vec<((i64, usize), Rc<(Vec<Ob>, Vec<Bo>)>)> }
thread_local! { static MEMO: RefCell<Memo> = RefCell::new(Memo::default()); }
fn memo<T>(c5: &[Candle], pr: &Par, f: impl FnOnce(&mut Memo) -> T) -> T {
    MEMO.with(|m| { let mut m = m.borrow_mut(); if m.c5 != c5 || m.par != *pr { *m = Memo { c5: c5.to_vec(), par: *pr, ..Default::default() }; } f(&mut m) })
}
fn dir_memo(c5: &[Candle], pr: &Par) -> Rc<Vec<Ev>> { memo(c5, pr, |m| m.dir.get_or_insert_with(|| Rc::new(dir_calc(c5, c5[c5.len() - 1].time, pr))).clone()) }
fn ob_memo(c5: &[Candle], mm: i64, n: usize) -> Rc<(Vec<Ob>, Vec<Bo>)> {
    MEMO.with(|m| { let mut m = m.borrow_mut(); if m.c5 != c5 { *m = Memo { c5: c5.to_vec(), ..Default::default() }; }
        match m.ob.iter().find(|e| e.0 == (mm, n)) { Some(e) => e.1.clone(), None => { let r = Rc::new(ob_calc(c5, mm, n)); m.ob.push(((mm, n), r.clone())); r } } })
}
/// 5분봉 → M초 봉(빠진 5분봉 묶음도 그대로 · 마지막 = 형성) · 앞뒤 50봉 큰 스윙을 종가로 깬 돌파의 출발 봉 = 오더블록 · 100봉 안 첫 닿음 → 깨짐(종가가 먼 끝 너머)/버팀(가까운 끝 ± ATR14)
fn ob_calc(c5: &[Candle], m: i64, on: usize) -> (Vec<Ob>, Vec<Bo>) {
    let mut b: Vec<Bo> = vec![];
    for c in c5 {
        let t = c.time - c.time % m;
        match b.last_mut() { Some(x) if x.t == t => { x.h = x.h.max(c.high); x.l = x.l.min(c.low); x.c = c.close; } _ => b.push(Bo { t, o: c.open, h: c.high, l: c.low, c: c.close }) }
    }
    let n = b.len();
    let closed = n.saturating_sub(1);
    let piv = |p: usize, hi: bool| (p - on..=p + on).all(|j| if hi { b[j].h <= b[p].h } else { b[j].l >= b[p].l });
    let mut ob: Vec<Ob> = vec![];
    let (mut top, mut top_i, mut top_x, mut btm, mut btm_i, mut btm_x) = (0.0, 0usize, true, 0.0, 0usize, true);
    for t in 0..closed {
        if t >= 2 * on {
            let p = t - on;
            if piv(p, true) { (top, top_i, top_x) = (b[p].h, p, false); }
            if piv(p, false) { (btm, btm_i, btm_x) = (b[p].l, p, false); }
        }
        let mk = |k: usize, d: i8| Ob { d, t0: b[k].t, tk: b[t].t + m, k: t, lo: b[k].l, hi: b[k].h, age: 0, ti: None, res: None, rt: 0 };
        if !top_x && b[t].c > top {
            let mut k = t - 1;
            if t - top_i > 1 { k = top_i + 1; for j in k..t { if b[j].l <= b[k].l { k = j; } } }
            ob.push(mk(k, 1)); top_x = true;
        }
        if !btm_x && b[t].c < btm {
            let mut k = t - 1;
            if t - btm_i > 1 { k = btm_i + 1; for j in k..t { if b[j].h >= b[k].h { k = j; } } }
            ob.push(mk(k, -1)); btm_x = true;
        }
    }
    let tr: Vec<f64> = (0..n).map(|i| if i > 0 { b[i].h.max(b[i - 1].c) - b[i].l.min(b[i - 1].c) } else { b[i].h - b[i].l }).collect();
    for z in &mut ob {
        z.age = closed as i64 - 1 - z.k as i64;
        z.ti = (z.k + 1..n.min(z.k + 1 + OB_LIFE)).find(|&j| if z.d > 0 { b[j].l <= z.hi } else { b[j].h >= z.lo });
        let Some(ti) = z.ti else { continue };
        let j0 = ti.saturating_sub(13);
        let mut a = 0.0; for v in &tr[j0..=ti] { a += v / (ti - j0 + 1) as f64; }
        for x in &b[ti..closed.min(ti + 1 + OB_LIFE)] {
            if if z.d > 0 { x.c < z.lo } else { x.c > z.hi } { (z.res, z.rt) = (Some("깨짐"), x.t); break; }
            if x.t > b[ti].t && if z.d > 0 { x.h >= z.hi + a } else { x.l <= z.lo - a } { (z.res, z.rt) = (Some("버팀"), x.t); break; }
        }
    }
    (ob, b)
}
struct Fvg { d: i8, t0: i64, tk: i64, lo: f64, hi: f64 }
/// obFvgCalc 의 FVG 몫 -- 세 봉 갭(가운데 봉이 그 쪽 몸) · 갭 ≥ gap × ATR14(알려진 봉 · 12-08 튜닝 · 0 = 문턱 없음) · 생긴 뒤 100봉 안 · 아직 안 닿은(일부라도 메우면 뺌) 것
fn fvg_calc(b: &[Bo], mm: i64, gap: f64) -> Vec<Fvg> {
    let (n, mut fv) = (b.len(), vec![]);
    let tr: Vec<f64> = (0..n).map(|i| if i > 0 { b[i].h.max(b[i - 1].c) - b[i].l.min(b[i - 1].c) } else { b[i].h - b[i].l }).collect();
    let atr = |k: usize| if k >= 13 { tr[k - 13..=k].iter().sum::<f64>() / 14.0 } else { f64::NAN }; // rtresearch chartind B.atr 와 같은 정의
    let closed = n.saturating_sub(1);
    for i in 1..closed.saturating_sub(1) {
        let (a, m, c) = (&b[i - 1], &b[i], &b[i + 1]);
        let mut z = None;
        if a.h < c.l && m.c > m.o { z = Some(Fvg { d: 1, t0: m.t, tk: c.t + mm, lo: a.h, hi: c.l }); }
        if a.l > c.h && m.c < m.o { z = Some(Fvg { d: -1, t0: m.t, tk: c.t + mm, lo: c.h, hi: a.l }); }
        let Some(z) = z.filter(|z| gap <= 0.0 || z.hi - z.lo >= gap * atr(i + 1)) else { continue };
        let mut hit = closed as i64 - 1 - (i as i64 + 1) >= OB_LIFE as i64;
        let mut j = i + 2;
        while !hit && j < n { hit = if z.d > 0 { b[j].l <= z.hi } else { b[j].h >= z.lo }; j += 1; }
        if !hit { fv.push(z); }
    }
    fv
}
/// renderObFvg 의 오더블록 몫 -- 지금가 바로 아래·위 살아 있는 존(15분 · 5분 보기면 5분도) · 판 줄 · 닿고 판정 난 존은 2시간 알약
fn obfvg(i: &In, o: &mut Out, m: Measure) {
    let (g, bars, c5) = (i.g, i.bars, i.c5);
    let pr = par(i.asset);
    let obs: Vec<(i64, usize)> = pr.ob.into_iter().chain(pr.ob5.filter(|_| i.tf_k == 1).map(|n| (300, n))).collect(); // 5분 존은 5분 보기에서만(ob 가 5분이 아니라서 겹치지 않음)
    let (ob_on, fvg_on) = (crate::inp::line_on("ob") && !obs.is_empty(), crate::inp::line_on("fvg") && pr.fvg.is_some());
    if !(ob_on || fvg_on) || !(g.y_max > g.y_min) || c5.len() < 4 * OB_N { return; }
    let p = c5[c5.len() - 1].close;
    let (ml, mt, pb, slot, xr) = (g.ml, g.mt, g.plot_bottom, g.slot, g.ml + g.cw);
    let x_t = |t: f64| ml + (meas_idx(bars, t) + g.x0b) * slot;
    let y_p = |v: f64| mt + (g.y_max - v) * (pb - mt) / (g.y_max - g.y_min);
    let pg = Pg { ml, mt, cw: g.cw, pb };
    let mut placed: Vec<[f64; 4]> = o.tags.edge.iter().map(|e| [e[0], e[1], e[2], 0.0]).chain([i.board]).collect(); // .edge-l·현재가 숫자 + 판 자리
    if let Some((ftf, gap)) = pr.fvg.filter(|_| fvg_on) { // FVG(빗금 몸 · 빈 알약 · 판 줄) -- 지금가 바로 아래·위 하나씩
        let fv = fvg_calc(&ob_memo(c5, ftf, OB_N).1, ftf, gap);
        let below = fv.iter().filter(|z| z.hi < p).fold(None::<&Fvg>, |a, z| if a.is_none_or(|a| z.hi > a.hi) { Some(z) } else { a });
        let above = fv.iter().filter(|z| z.lo > p).fold(None::<&Fvg>, |a, z| if a.is_none_or(|a| z.lo < a.lo) { Some(z) } else { a });
        for z in [below, above].into_iter().flatten() {
            if x_t(z.tk as f64) > xr + 0.5 { continue; }
            let (x0, y0, y1) = (ml.max(x_t(z.t0 as f64)), y_p(z.hi), y_p(z.lo));
            o.ob_body.push(E::Hatch { x: x0, y: y0, w: (xr - x0).max(0.0), h: (y1 - y0).max(1.0), d: z.d });
            let right = x0 > ml + g.cw * 0.6;
            if !(z.hi >= g.y_min && z.lo <= g.y_max) { continue; }
            let nm = format!("FVG {}{}", if z.d > 0 { "지지" } else { "저항" }, nt(&pr, "fvg"));
            pill(&mut o.ob_marks, &pg, Some(&mut placed), if right { x0 - 8.0 } else { x0 + 8.0 }, (y0 + y1) / 2.0, z.d, &nm, "", if right { Anchor::End } else { Anchor::Start }, g.cw < 520.0, true, m);
            o.rows.push(Row { d: z.d, name: nm, sub: format!("{}–{} 닿으면", to_fixed(z.lo, i.dp), to_fixed(z.hi, i.dp)) });
        }
    }
    if !ob_on { return; }
    for (mm, on) in obs {
        let ob_nt = nt(&pr, if mm == 300 { "ob5" } else { "ob" });
        let ob_b = ob_memo(c5, mm, on);
        let (ob, b) = (&ob_b.0, &ob_b.1);
        let (tf_n, big) = (tf_name(mm), mm != 300);
        let live: Vec<&Ob> = ob.iter().filter(|z| z.ti.is_none() && z.age < OB_LIFE as i64).collect();
        let below = live.iter().filter(|z| z.hi < p).fold(None::<&&Ob>, |a, z| if a.is_none_or(|a| z.hi > a.hi) { Some(z) } else { a });
        let above = live.iter().filter(|z| z.lo > p).fold(None::<&&Ob>, |a, z| if a.is_none_or(|a| z.lo < a.lo) { Some(z) } else { a });
        for z in [below, above].into_iter().flatten() {
            if x_t(z.tk as f64) > xr + 0.5 { continue; } // 보이는 창 끝까지 아직 안 알려진 존
            let (c, x0, y0, y1) = (dcol(z.d), ml.max(x_t(z.t0 as f64)), y_p(z.hi), y_p(z.lo));
            let h = (y1 - y0).max(2.0);
            o.ob_body.push(E::Rect { x: x0, y: y0, w: (xr - x0).max(0.0), h, rx: 0.0, fill: c, fa: if big { 0.14 } else { 0.08 }, stroke: Some((c, if big { 0.75 } else { 0.6 })), dash: if big { None } else { Some([4.0, 3.0]) } });
            o.ob_body.push(E::Rect { x: x0, y: y0, w: if big { 3.0 } else { 2.0 }, h, rx: 0.0, fill: c, fa: 1.0, stroke: None, dash: None });
            if !(z.hi >= g.y_min && z.lo <= g.y_max) { continue; }
            let hl = (OB_LIFE as i64 - z.age) as f64 * mm as f64 / 3600.0;
            let left = if hl >= 1.0 { format!("{}시간", (hl + 0.5).floor()) } else { format!("{}분", ((hl * 60.0 + 0.5).floor()).max(5.0)) };
            let nm = format!("{} OB {tf_n}{ob_nt}", if z.d > 0 { "지지" } else { "저항" });
            pill(&mut o.ob_marks, &pg, Some(&mut placed), x0 + 12.0, if big { y0 + 12.0 } else { y1 - 12.0 }, z.d, &nm, &left, Anchor::Start, g.cw < 520.0, !big, m);
            o.rows.push(Row { d: z.d, name: nm, sub: format!("{}–{} 닿으면", to_fixed(z.lo, i.dp), to_fixed(z.hi, i.dp)) });
        }
        let t_end = b[b.len() - 1].t + mm;
        for z in ob {
            let (Some(res), Some(ti)) = (z.res, z.ti) else { continue };
            if z.rt + mm < t_end - 7200 { continue; }
            let (x, y) = (x_t((b[ti].t + mm / 2) as f64), y_p(if z.d > 0 { z.hi } else { z.lo }));
            if !(x >= ml && x <= xr && y >= mt && y <= pb) { continue; }
            let (txt, solid, c) = (format!("{res} {tf_n}"), res == "버팀", dcol(z.d));
            let (w, h) = (m(&txt, 11.0, 650) + 10.0, 17.0);
            let l = (ml + 2.0).max((xr - 2.0 - w).min(x - w / 2.0));
            let cl = |t: f64| (mt + 1.0).max((pb - 1.0 - h).min(t));
            let t0 = cl(y - h / 2.0);
            let hit = |t: f64| placed.iter().any(|q| l < q[0] + q[2] && q[0] < l + w && t < q[1] + h + 2.0 && q[1] < t + h + 2.0);
            let mut t = t0;
            for of in [19.0, -19.0, 38.0, -38.0, 57.0, -57.0] { if !hit(t) { break; } t = cl(t0 + of); }
            placed.push([l, t, w, 0.0]);
            o.ob_marks.push(E::Rect { x: l, y: t, w, h, rx: 4.0, fill: if solid { c } else { BG }, fa: 0.94, stroke: Some((c, 0.85)), dash: None });
            o.ob_marks.push(E::Text { x: l + w / 2.0, y: t + h / 2.0 + 0.5, s: txt, size: 11.0, wt: 650, c: if solid { Col::OnFill } else { c }, anchor: Anchor::Middle, mid: true, halo: false });
        }
    }
}

/// 요소 → 그리기 목록. clip = 자르기(겹침 선·#dirmk 몸 = 플롯 · 알약 = 없음)
pub fn prims(v: &[E], clip: Clip) -> Vec<Prim> {
    let mut out = vec![];
    let line = |pts: Vec<[f64; 2]>, c, a, lw, dash: Option<[f64; 2]>| match dash {
        Some([on, off]) => Prim::Dashed { pts, c, a, lw, on, off, clip },
        None => Prim::Line { pts, c, a, lw, dash: None, clip },
    };
    for e in v {
        match e {
            E::Poly { pts, c, a, w, dash } => out.push(line(pts.clone(), *c, *a, *w, *dash)),
            &E::Rect { x, y, w, h, rx, fill, fa, stroke, dash } => {
                out.push(Prim::Rect { x, y, w, h, c: fill, a: fa, rx, clip });
                if let Some((c, a)) = stroke { out.push(line(crate::mt::rr_pts(x, y, w, h, rx), c, a, 1.0, dash)); }
            }
            &E::Tri { pts: p, fill, stroke } => {
                out.push(Prim::Area { pts: vec![p[0], p[2], p[1]], base: p[0][1], c: fill, a: 1.0 });
                if let Some((c, lw)) = stroke { out.push(line(vec![p[0], p[1], p[2], p[0]], c, 1.0, lw, None)); }
            }
            &E::Chip { x, y, w, h, c, hollow: false } => { out.push(Prim::Rect { x, y, w, h, c, a: 1.0, rx: 5.0, clip }); out.push(Prim::Rect { x: x + w / 2.0, y, w: w / 2.0, h, c, a: 1.0, rx: 0.0, clip }); }
            &E::Chip { x, y, w, h, c, hollow: true } => { // 테만: 오른쪽 모서리 각 · 왼쪽 둥근 5
                let arc = |cx: f64, cy: f64, a0: f64| (0..=6).map(move |k| { let q = (a0 + 15.0 * k as f64).to_radians(); [cx + 5.0 * q.cos(), cy + 5.0 * q.sin()] });
                let pts: Vec<[f64; 2]> = [[x + 5.0, y], [x + w, y], [x + w, y + h]].into_iter().chain(arc(x + 5.0, y + h - 5.0, 90.0)).chain(arc(x + 5.0, y + 5.0, 180.0)).collect();
                out.push(line(pts, c, 1.0, 1.0, None));
            }
            E::Text { x, y, s, size, wt, c, anchor, mid, halo } => out.push(Prim::Text { x: *x, y: if *mid { y + size * 0.35 } else { *y }, s: s.clone(), size: *size, wt: *wt, c: *c, a: 1.0, anchor: *anchor, halo: *halo, clip }),
            E::Path { segs, c, a, w, dash } => for sg in segs { out.push(line(sg.clone(), *c, *a, *w, *dash)); },
            &E::Tag { x, y, w, h, rx, fill, fa, stroke, sa, sw } => { out.push(Prim::Rect { x, y, w, h, c: fill, a: fa, rx, clip }); out.push(line(crate::mt::rr_pts(x, y, w, h, rx), stroke, sa, sw, None)); }
            &E::Hatch { x, y, w, h, d } => { // 선 x + y = √2(6k + 0.3) 를 상자로 자른다(타일 x 0~0.6 이 보이는 몫)
                let c = dcol(d);
                let k0 = ((x + y) / 2f64.sqrt() / 6.0).floor() as i64 - 1;
                for k in k0.. {
                    let s = 2f64.sqrt() * (6.0 * k as f64 + 0.3);
                    if s > x + w + y + h { break; }
                    let (ax, bx) = ((s - y - h).max(x), (s - y).min(x + w));
                    if ax < bx { out.push(Prim::Line { pts: vec![[ax, s - ax], [bx, s - bx]], c, a: 0.55, lw: 0.6, dash: None, clip }); }
                }
            }
            &E::Band { ref pts, c, a, y0, y1 } => { let m = pts.len(); for k in 0..m / 2 - 1 { band(pts[k], pts[k + 1], pts[m - 1 - k], pts[m - 2 - k], y0, y1, c, a, 0, &mut out); } }
        }
    }
    out
}

/// 띠 한 칸(위 u0→u1 · 아래 l0→l1 · 같은 x 두 개) → 면(Area = 선과 가로 바닥 사이) 둘: 위 선~h · 아래 선~h(위 선이 다 h 위 · 아래 선이 다 h 아래일 때 정확 -- 아니면 반으로 나눠 다시).
/// 플롯 [y0, y1] 자르기 = 선을 경계에서 끊고 y 를 가둔다(선형 조각이라 정확 -- svg clipPath 대신 · Area 는 자르기가 없다).
#[allow(clippy::too_many_arguments)]
fn band(u0: [f64; 2], u1: [f64; 2], l0: [f64; 2], l1: [f64; 2], y0: f64, y1: f64, c: Col, a: f64, depth: u8, out: &mut Vec<Prim>) {
    let (hi, lo) = (u0[1].max(u1[1]), l0[1].min(l1[1]));
    if hi > lo && depth < 6 && u1[0] > u0[0] {
        let mid = |p: [f64; 2], q: [f64; 2]| [(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0];
        let (um, lm) = (mid(u0, u1), mid(l0, l1));
        band(u0, um, l0, lm, y0, y1, c, a, depth + 1, out);
        band(um, u1, lm, l1, y0, y1, c, a, depth + 1, out);
        return;
    }
    let h = ((hi + lo) / 2.0).clamp(y0, y1); // ponytail: 6번 나눠도 겹치면(띠가 거의 0 폭) 겹친 몫만 두 번 칠한다
    let cut = |p: [f64; 2], q: [f64; 2]| {
        let mut v = vec![p];
        let mut ts: Vec<f64> = [y0, y1].iter().filter_map(|&b| { let t = (b - p[1]) / (q[1] - p[1]); (t > 0.0 && t < 1.0).then_some(t) }).collect();
        ts.sort_by(f64::total_cmp);
        v.extend(ts.iter().map(|t| [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]));
        v.push(q);
        v.into_iter().map(|[x, y]| [x, y.clamp(y0, y1)]).collect::<Vec<_>>()
    };
    out.push(Prim::Area { pts: cut(u0, u1), base: h, c, a });
    out.push(Prim::Area { pts: cut(l0, l1), base: h, c, a });
}

// ── 받기(트렌드 60초 · 스윙 60초 · 상황 1초) ──
// ponytail: 상태를 스레드 지역에 둔다(dirb.rs 와 같은 까닭 -- 공용 Feed 줄을 안 고치려고) · 코인은 페이지마다 하나라 코인 확인을 안 한다
#[derive(Default)]
struct Store { trend: Option<Value>, swing: Option<Value>, sit: Option<Value>, /** /api/trend-tex(하락의 결 · 12-03) */ tex: Option<Value>, at: [f64; 5],
               /** 이번 장 가격 꼬리표(add → add_notes) */ tags: Tags, /** /api/liq-tab?asset=all(S.all -- 24시간 닿을 확률 · 최대 고통 · 코인을 바꿔도 둔다) */ all: Option<Value> }
thread_local! { static ST: RefCell<Store> = RefCell::new(Store { at: [f64::NEG_INFINITY; 5], ..Default::default() }); }
/// 코인을 바꾸면(inp.rs switch) 받은 것·묻기 시각을 비운다(S.all 은 둔다 -- 원본 fetchAll 도 안 지운다)
pub fn reset() { ST.with(|s| { let mut s = s.borrow_mut(); let (all, at) = (s.all.take(), s.at[3]); *s = Store { all, ..Default::default() }; s.at = [f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, at, f64::NEG_INFINITY]; }); }
/// refreshTrend · refreshSwing(모든 자산 -- 12-01 순수 계산 지표) · refreshSituation(ETH 만 -- 판 «지금 읽기»가 ETH 만) ·
///   liq_tab.js fetchAll(10분 · 탭이 꺼져도 -- 풋프린트 «지지1 58%»·최대 고통) -- 숨으면 안 묻는다
pub fn tick(now: f64, hidden: bool, asset: &str, api: &str, out: &mut Vec<Req>) {
    if hidden { return; }
    ST.with(|s| {
        let mut s = s.borrow_mut();
        for (k, (kind, gap, on, path)) in [(Kind::OvlTrend, 60e3, true, format!("/api/trend?asset={asset}{}", sma_q(asset))), (Kind::OvlSwing, 60e3, true, format!("/api/swing-lines?asset={asset}{}", sw_q(asset))),
                                          (Kind::OvlSit, 1e3, asset == "eth", "/api/situation".into()),
                                          (Kind::LiqAll, 600e3, true, "/api/liq-tab?asset=all".into()),
                                          (Kind::OvlTex, 60e3, crate::dirb::TEX_ASSETS.contains(&asset), format!("/api/trend-tex?asset={asset}"))].into_iter().enumerate() {
            if on && now - s.at[k] >= gap { s.at[k] = now; out.push(Req::Get { kind, url: format!("{api}{path}") }); }
        }
    });
}
/// 추세 실패 = {ok: false} · 스윙 실패 = 마지막 정상값 그대로 · 상황 실패 = 없음 · S.all = ok 일 때만 바꾼다
pub fn on_get(kind: &str, body: Option<&str>) {
    let v: Option<Value> = body.and_then(|b| serde_json::from_str(b).ok());
    ST.with(|s| {
        let mut s = s.borrow_mut();
        match kind {
            "OvlTrend" => s.trend = Some(v.unwrap_or_else(|| serde_json::json!({"ok": false}))),
            "OvlSwing" => if v.as_ref().is_some_and(|v| v["ok"] == true) || !s.swing.as_ref().is_some_and(|w| w["ok"] == true) { s.swing = v; },
            "LiqAll" => if v.as_ref().is_some_and(|v| v["ok"] == true) { s.all = v; },
            "OvlTex" => s.tex = v,
            _ => s.sit = v,
        }
    });
}

/// 장면에 얹기(층 = 알약 뒤: 겹침 선 → 돌파 알약 → 추세 veto → #obfvg → #dirmk → 판 · 그 위 꼬리표 칸 = add_notes) -- c5 = chartFull · now = Date.now() ·
///   price = latestLivePriceByAsset · shown = 현재가 알약 값 · map = 1일 지도(latestLiquidationMap) · cs = candleHistoryByAsset(5분봉)
#[allow(clippy::too_many_arguments)]
pub fn add(mut sc: crate::fp::Scene, c5: &[Candle], tf_k: i64, panned: bool, price: f64, shown: f64, asset: &str, map: Option<&Value>, cs: &[Candle], pre: &[[f64; 3]], now: f64, m: Measure) -> crate::fp::Scene {
    let (o, read, tex) = ST.with(|s| {
        let s = s.borrow();
        let read = crate::dirb::read_now(s.sit.as_ref(), asset, now);
        let tex = crate::dirb::tex_of(s.tex.as_ref(), asset, now);
        let g = &sc.g;
        let board = [g.ml + 6.0, g.mt + board_top(), crate::dirb::W, (if crate::dirb::fold() { 48.0 } else { 210.0 + crate::dirb::read_h(read.as_ref()) + crate::dirb::tex_h(tex.as_ref()) }) + crate::force::height().map_or(0.0, |h| h + 8.0)]; // fpBoardBox(접힘 = 48) + 아래 «매수 vs 매도 힘» 판(꼬리표가 피한다)
        let bars = live_bars(c5, &sc.candles, tf_k);
        let lv = levels(map, s.all.as_ref(), s.trend.as_ref(), price, cs, tf_k, asset, &sc.candles);
        let i = In { g, bars: &bars, c5, tf_k, asset, panned, price, dp: sc.dp, trend: s.trend.as_ref(), swing: s.swing.as_ref(), board, cur: Some(shown), lv: &lv, pre };
        (build(&i, m), read, tex)
    });
    ST.with(|s| { let mut s = s.borrow_mut();
        s.tags = o.tags.clone(); });
    sc.insert_before("bg", "painband", prims(&o.tags.band, Clip::No)); // 격자 바로 위(밀도 층 뒤) -- 원본 bgI 차례
    sc.add("ovl_lines", prims(&o.lines, Clip::Plot));
    sc.add("ovl_pills", prims(&o.pills, Clip::No));
    let vt = o.veto.split_last().map_or(vec![], |(t, v)| prims(v, Clip::Plot).into_iter().chain(prims(std::slice::from_ref(t), Clip::No)).collect()); // 꼬리표는 안 자른다
    sc.add("ovl_veto", vt);
    sc.add("obfvg", prims(&o.ob_body, Clip::Plot).into_iter().chain(prims(&o.ob_marks, Clip::No)).collect());
    sc.add("dirmk", prims(&o.body, Clip::Plot).into_iter().chain(prims(&o.marks, Clip::No)).collect());
    let (b, bh) = crate::dirb::board(&o.rows, &o.cond, read.as_ref(), tex.as_ref(), crate::dirb::fold(), sc.g.ml + 6.0, sc.g.mt + board_top(), m).map_or((vec![], -8.0), |(v, h)| (crate::dirb::prims(&v), h));
    sc.add("board", if crate::quiet() { vec![] } else { b });
    let fy = sc.g.mt + board_top() + bh + 8.0;
    let fb = crate::force::board(sc.g.ml + 6.0, fy, m).map_or(vec![], |(v, _)| v); // «매수 vs 매도 힘» 판(12-15) -- 지표 방향 판 바로 아래 · 맨 위 층은 lib.rs(force::take)
    BOT.with(|c| c.set((!crate::quiet()).then(|| fy + crate::force::height().unwrap_or(-8.0)))); // 판 둘 아래 끝 -- 선 주문 상자 기본 자리(ordui tool_box)
    crate::force::stash(if crate::quiet() { vec![] } else { fb });
    sc
}
/// 가격 꼬리표 칸(tags -- add 가 센 것) -- 현재가 알약(fp «pill» 묶음)도 겹침 회피한 자리로 옮긴다
pub fn add_notes(mut sc: crate::fp::Scene) -> crate::fp::Scene {
    let t = ST.with(|s| std::mem::take(&mut s.borrow_mut().tags));
    let pill = sc.groups.iter().find(|q| q.0 == "pill").map(|q| (q.1, q.2)).filter(|q| q.1 > q.0);
    if let (Some((a, b)), Some(cy), None) = (pill, t.cur_y, sc.g.cols_left()) { // 12-03 알약이 왼쪽 기둥 위면 오른쪽 꼬리표와 안 겹친다 -- 제자리(현재가 y)
        let Some(ty) = sc.prims[a..b].iter().find_map(|p| if let Prim::Text { y, .. } = p { Some(*y) } else { None }) else { return sc };
        let dy = cy - (ty - 4.5); // 알약 글 y = labelY + 4.5(앞에 QI 테 rect 가 끼어도)
        for p in &mut sc.prims[a..b] { if let Prim::Rect { y, .. } | Prim::Text { y, .. } = p { *y += dy; } }
    }
    sc.add("notes", prims(&t.v, Clip::No));
    sc
}

#[cfg(test)]
mod t {
    use super::*;
    /// 정답지(원본 app.js) = 12-08 튜닝 전 값 -- 픽스처 읽는 시험은 이전 Par 로 본다
    fn fx(f: &str) -> Value { TEST_LEGACY.with(|c| c.set(true)); serde_json::from_str(&std::fs::read_to_string(format!("{}/compare/fixture/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap() }
    /// 정답지와 같은 지어낸 글 폭
    fn fw(s: &str, z: f64, wt: u16) -> f64 { s.encode_utf16().count() as f64 * z * 0.55 + wt as f64 / 1000.0 }
    fn candles(v: &Value) -> Vec<Candle> { serde_json::from_value(v.clone()).unwrap() }
    fn geo(g: &Value) -> Geo {
        let f = |k: &str| g[k].as_f64().unwrap();
        let (ml, cw, n, mt, ch, lo, hi, x0b) = (f("ml"), f("cw"), f("n"), f("mt"), f("ch"), f("ymin"), f("ymax"), f("x0b"));
        let slot = cw / n;
        Geo { w: 0.0, h: 0.0, ml, mr: 0.0, mt, mb: 0.0, cw, ch, plot_bottom: mt + ch, quad_y: g["quadY"].as_f64().unwrap_or(0.0), lane_top: 0.0, y_min: lo, y_max: hi, y_span: (hi - lo).max(1e-5), slot, x0b, bw: slot * 0.86,
              row_size: 1.0, off: 0.0, row_px: 1.0, current: 0.0, draw_cells: false, trade_x0: ml + cw, trade_w: 0.0, dt_w: 0.0, c_tpo: 0.0, c_del: 0.0, t_anc: 0.0, x_rr: g["xrr"].as_f64().unwrap_or(0.0) }
    }
    fn nm(c: Col) -> &'static str {
        match c { Col::Good => "good", Col::Bad => "bad", Col::Muted => "muted", Col::Neutral => "neutral", Col::Text => "text", Col::OnFill => "on-fill", Col::ChartBg => "chart-bg", Col::Ink => "ink", Col::Accent => "accent", BG => "bg",
                  Col::Rgb(0xe6, 0xd3, 0x6e) => "ma-ema5", Col::Rgb(0xf0, 0x8f, 0xc6) => "ma-ema20", Col::Rgb(0xd3, 0xc2, 0xff) => "ma-vwma", Col::Rgb(0xc3, 0xe8, 0x8d) => "ma-smma21", Col::Rgb(0x8e, 0xcb, 0xff) => "ma-smma50", _ => "?" }
    }
    /// 요소 → [종류, 수, 글](정답지 ovl_js.mjs flat 과 같은 모양)
    fn norm(e: &E) -> (String, Vec<f64>, String) {
        let ds = |d: &Option<[f64; 2]>| d.map_or(vec![], |d| d.to_vec());
        match e {
            E::Poly { pts, c, a, w, dash } => ("poly".into(), [pts.concat(), vec![*a, *w], ds(dash)].concat(), nm(*c).into()),
            E::Rect { x, y, w, h, rx, fill, fa, stroke, dash } => ("rect".into(), [vec![*x, *y, *w, *h, *rx, *fa, stroke.map_or(0.0, |s| s.1)], ds(dash)].concat(), format!("{}|{}", nm(*fill), stroke.map_or("", |s| nm(s.0)))),
            E::Tri { pts, fill, stroke } => ("path".into(), [pts.concat(), vec![stroke.map_or(1.0, |s| s.1)]].concat(), format!("{}|{}", nm(*fill), stroke.map_or("", |s| nm(s.0)))),
            E::Chip { x, y, w, h, c, hollow } => ("chip".into(), vec![*x, *y, *w, *h], if *hollow { format!("none|{}", nm(*c)) } else { format!("{}|none", nm(*c)) }),
            E::Text { x, y, s, size, wt, c, anchor, mid, halo } => ("text".into(), vec![*x, *y, *size, *wt as f64],
                format!("{s}|{}|{}|{}{}", match anchor { Anchor::Start => "start", Anchor::Middle => "middle", Anchor::End => "end" }, if *mid { "middle" } else { "" }, nm(*c), if *halo { "|halo" } else { "" })),
            E::Band { pts, c, a, .. } => ("band".into(), [pts.concat(), vec![*a]].concat(), nm(*c).into()),
            E::Hatch { x, y, w, h, d } => ("rect".into(), vec![*x, *y, *w, *h, 0.0, 1.0, 0.0], format!("url(#{})|", if *d > 0 { "obHg" } else { "obHb" })),
            E::Path { segs, c, a, w, dash } => ("spath".into(), [segs.concat().concat(), vec![*w, *a], ds(dash)].concat(), nm(*c).into()),
            E::Tag { x, y, w, h, rx, fill, fa, stroke, sa, sw } => ("rect".into(), vec![*x, *y, *w, *h, *rx, *fa, *sa, *sw], format!("{}|{}", nm(*fill), nm(*stroke))),
        }
    }
    fn same(k: usize, what: &str, a: &[E], e: &Value) {
        let e = e.as_array().unwrap();
        assert_eq!(a.len(), e.len(), "입력 {k} {what} 요소 수\nrtui {:#?}\n원본 {e:?}", a.iter().map(norm).collect::<Vec<_>>());
        for (j, (x, y)) in a.iter().map(norm).zip(e).enumerate() {
            let yn: Vec<f64> = y[1].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            let ok = x.0 == y[0].as_str().unwrap() && x.2 == y[2].as_str().unwrap() && x.1.len() == yn.len() && x.1.iter().zip(&yn).all(|(p, q)| (p - q).abs() < 1e-6);
            assert!(ok, "입력 {k} {what} {j}\nrtui {x:?}\n원본 {y:?}");
        }
    }

    /// 12-08 자산별 Par: 방향 −1 은 같은 사건의 방향만 뒤집고 · 기본값 Par 는 이전 결과 그대로 · ORB 창은 t_end 에 반영
    #[test]
    fn par_sign_and_legacy() {
        let c5 = candles(&fx("ovl_in.json")[0]["c5"]);
        let now = c5[c5.len() - 1].time;
        let pick = |p: &Par| dir_calc(&c5, now, p).into_iter().map(|e| (e.k, e.d, e.tk.to_bits(), e.t_end.to_bits())).collect::<Vec<_>>();
        let f = Par { cci: Some((1800, 30, 150.0, 1)), rdiv: Some((900, 3, 60, 14, 1)), orb: [Some((15, 144, 1)), None], ..Par::default() };
        let r = Par { cci: Some((1800, 30, 150.0, -1)), rdiv: Some((900, 3, 60, 14, -1)), orb: [Some((15, 144, -1)), None], ..Par::default() };
        let (a, b) = (pick(&f), pick(&r));
        assert!(!a.is_empty() && a.len() == b.len());
        for (x, y) in a.iter().zip(&b) { assert_eq!((x.0, -x.1, x.2, x.3), (y.0, y.1, y.2, y.3)); }
        assert!(a.iter().any(|e| e.0 == "cci") && a.iter().any(|e| e.0 == "orb30"));
        TEST_LEGACY.with(|c| c.set(false));
        assert_eq!(par("eth").cci, LEGACY.cci); // ETH CCI 는 튜닝 불통과 → 이전 값
        assert!(par("spy").cci == Some((1800, 14, 200.0, -1)) && par("soxl").orb[0] == Some((15, 144, -1)));
        // 미통과 꼬리: 통과 칸은 없음 · 미통과는 차트 이름·칩 이름 둘 다 · ETH 칩 이름 = 원본(CHIPS) 그대로
        assert_eq!((nt(&par("spy"), "fvg"), nt(&par("spy"), "cci")), ("", "*"));
        // 12-09 MFE 견고 칩 = «†»(스윙·FVG) · ETH·SOXL 은 원래 꼬리 없음 → 그대로
        assert_eq!((nt(&par("btc"), "fvg"), nt(&par("spy"), "sw_h"), nt(&par("soxl"), "sw_l")), ("†", "†", ""));
        assert_eq!(chip_name("btc", "fvg", "FVG"), "FVG 15m†");
        assert_eq!(chip_name("spy", "cci", "CCI 1h"), "CCI 30m 반대*");
        assert_eq!(chip_name("btc", "ob", "오더블록"), "오더블록"); // ob5 는 후보 통과 → 칩 꼬리 없음
        assert_eq!(chip_name("soxl", "ob", "오더블록"), "오더블록*");
        assert_eq!(chip_name("qqq", "sw30m", "30m 스윙"), "15m 스윙 반대†");
        for c in crate::inp::CHIPS { assert_eq!(chip_name("eth", c.1, c.2), c.2, "eth {}", c.1); }
        assert_eq!((sw_q("eth"), sw_q("btc")), (String::new(), "&sw=2h.20,30m.100".to_string()));
        assert!(LEGACY.nt.is_empty() && par("eth").nt.is_empty());
    }

    /// c5 기억: 형성 봉 종가가 바뀌거나 봉이 붙으면 다시 센다(같으면 같은 Rc)
    #[test]
    fn memo_follows_c5() {
        let c5 = candles(&fx("ovl_in.json")[0]["c5"]);
        let ob = |c: &[Candle], mm| ob_memo(c, mm, 50).0.iter().map(|z| (z.d, z.t0, z.tk, z.lo, z.hi, z.ti, z.res)).collect::<Vec<_>>();
        let ob_fresh = |c: &[Candle], mm| ob_calc(c, mm, 50).0.iter().map(|z| (z.d, z.t0, z.tk, z.lo, z.hi, z.ti, z.res)).collect::<Vec<_>>();
        let dbg = |v: &[Ev]| format!("{v:?}");
        let a = dir_memo(&c5, &LEGACY);
        assert!(Rc::ptr_eq(&a, &dir_memo(&c5, &LEGACY)));
        let mut b5 = c5.clone();
        let n = b5.len();
        b5[n - 1].close = b5[n - 1].high + 50.0; // 형성 봉에 체결
        b5[n - 1].high = b5[n - 1].close;
        assert_eq!(dbg(&dir_memo(&b5, &LEGACY)), dbg(&dir_calc(&b5, b5[n - 1].time, &LEGACY)));
        assert_eq!(ob(&b5, 300), ob_fresh(&b5, 300));
        let short = &c5[..n - 40]; // 봉 수가 바뀜
        assert_eq!(dbg(&dir_memo(short, &LEGACY)), dbg(&dir_calc(short, short[short.len() - 1].time, &LEGACY)));
        assert_eq!((ob(short, 900), ob(short, 300)), (ob_fresh(short, 900), ob_fresh(short, 300)));
        assert_eq!(dbg(&dir_memo(&c5, &LEGACY)), dbg(&a));
        assert_ne!(dbg(&a), dbg(&dir_calc(short, short[short.len() - 1].time, &LEGACY)), "대조가 같은 결과면 이 시험은 아무것도 안 본다");
    }

    /// 정답지 = 원본 dirCalc · SMA50·스윙 조각 · renderDirMarks · dirPill 을 가짜 전역에서 돌린 것(compare/ovl_js.mjs) -- 사건 1e-9 · 판 줄·조건 같음 · svg 요소 차례·수·글·색 · 자리 1e-6
    #[test]
    fn js_parity() {
        let (inp, js) = (fx("ovl_in.json"), std::env::var("OVL_JS").map(|p| serde_json::from_str::<Value>(&std::fs::read_to_string(p).unwrap()).unwrap()).unwrap_or_else(|_| fx("ovl_js.json")));
        let (mut n_ev, mut n_ob, mut n_vt, mut n_nt, mut n_lv, mut n_bd) = (0, 0, 0, 0, 0, 0);
        for (k, (s, d)) in inp.as_array().unwrap().iter().zip(js.as_array().unwrap()).enumerate() {
            let (c5, bars, g) = (candles(&s["c5"]), candles(&d["bars"]), geo(&s["G"]));
            crate::inp::set_lines(&s["ml"]); // 지표 팝업 스위치(없으면 기본값)
            let pf = &s["mctx"]["profile"]; // 주간·앵커 VWAP(page.rs ext 가 market-context 에서 고르는 것)
            set_ext(Ext { wv: ["vwap_week", "avwap_hi", "avwap_lo"].map(|q| pf[q].as_f64().unwrap_or(0.0)), ..Default::default() });
            let pre: Vec<[f64; 3]> = serde_json::from_value(s["pre"].clone()).unwrap_or_default();
            // 사건
            let ev = dir_calc(&c5, c5[c5.len() - 1].time, &LEGACY);
            let je = d["ev"].as_array().unwrap();
            assert_eq!(ev.len(), je.len(), "입력 {k} 사건 수");
            for (a, b) in ev.iter().zip(je) {
                let f = |q: &str| b[q].as_f64().unwrap_or(f64::NAN);
                assert_eq!(a.k, b["k"].as_str().unwrap());
                assert_eq!(a.d as f64, b["d"].as_f64().unwrap_or(0.0), "{a:?}");
                for (x, q) in [(a.t, "t"), (a.tk, "tk"), (a.p, "p"), (a.s0, "s0"), (a.l, "L"), (a.hi, "hi"), (a.lo, "lo"), (a.w, "W"), (a.t_end, "tEnd"), (a.t_race, "tRace"), (a.bh, "bh"), (a.bl, "bl"), (a.tq, "tq"), (a.xq, "xq"), (a.tp, "tp"), (a.xp, "xp")] {
                    assert!((x.is_nan() && f(q).is_nan()) || (x - f(q)).abs() < 1e-9, "입력 {k} 사건 {} {q}: {x} vs {}", a.k, f(q));
                }
            }
            n_ev += ev.len();
            // 판 줄·그림
            let sit = Some(&s["sit"]).filter(|v| !v.is_null());
            let read = crate::dirb::read_now(sit, s["asset"].as_str().unwrap(), s["now"].as_f64().unwrap());
            let board = [g.ml + 6.0, g.mt + board_top(), crate::dirb::W, 210.0 + crate::dirb::read_h(read.as_ref())];
            let nn = |q: &str| Some(&s[q]).filter(|v| !v.is_null());
            // 가격 꼬리표 자료(riskLevels) -- 지지·저항(1일 지도) · 최대 고통(S.all) · 추세 전환(보이는 봉)
            let (price, tf_k, asset) = (s["price"].as_f64().unwrap(), s["tfK"].as_i64().unwrap(), s["asset"].as_str().unwrap());
            let lv = levels(nn("map"), nn("all"), nn("trend"), price, &c5, tf_k, asset, &bars);
            let jl = d["lv"].as_array().unwrap();
            assert_eq!(lv.len(), jl.len(), "입력 {k} 가격줄 수\nrtui {lv:?}\n원본 {jl:?}");
            for (a, b) in lv.iter().zip(jl) {
                let band = b["band"].as_array().map(|q| [q[0].as_f64().unwrap(), q[1].as_f64().unwrap()]);
                assert!((a.val - b["val"].as_f64().unwrap()).abs() < 1e-9 && nm(a.c) == b["c"].as_str().unwrap() && a.label == b["label"].as_str().unwrap() && a.width == b["width"].as_f64().unwrap()
                        && a.marker == b["marker"].as_bool().unwrap() && a.band.is_some() == band.is_some() && a.band.zip(band).is_none_or(|(p, q)| (p[0] - q[0]).abs() < 1e-9 && (p[1] - q[1]).abs() < 1e-9),
                        "입력 {k} 가격줄\nrtui {a:?}\n원본 {b}");
            }
            n_lv += lv.len();
            let i = In { g: &g, bars: &bars, c5: &c5, tf_k, asset, panned: s["panned"].as_bool().unwrap(), price,
                         dp: 1, trend: nn("trend"), swing: nn("swing"), board, cur: (price > 0.0).then_some(price), lv: &lv, pre: &pre };
            // 보이는 봉 = tfCandles(Object.assign) + formingVwap -- 정답지 봉과 필드까지 같아야 한다
            let tfb = crate::view::tf_candles(&c5, i.tf_k);
            let mine = live_bars(&c5, &tfb[tfb.len() - bars.len()..], i.tf_k);
            for (a, b) in mine.iter().zip(&bars) {
                let q = |x: Option<f64>, y: Option<f64>| match (x, y) { (Some(x), Some(y)) => (x - y).abs() < 1e-9, (None, None) => true, _ => false };
                assert!(a.time == b.time && [(a.open, b.open), (a.high, b.high), (a.low, b.low), (a.close, b.close), (a.volume, b.volume)].iter().all(|(x, y)| (x - y).abs() < 1e-9)
                        && [(a.sma, b.sma), (a.atr, b.atr), (a.veto, b.veto), (a.drop, b.drop), (a.vn, b.vn), (a.vk, b.vk), (a.vwap, b.vwap), (a.vsd, b.vsd), (a.vcum, b.vcum),
                           (a.svwap, b.svwap), (a.svsd, b.svsd), (a.svcum, b.svcum), (a.sstart, b.sstart)].iter().all(|(x, y)| q(*x, *y)) && a.sname == b.sname, "입력 {k} 봉\nrtui {a:?}\n원본 {b:?}");
            }
            let o = build(&i, &fw);
            let rows: Vec<Row> = serde_json::from_value(d["rows"].clone()).unwrap();
            let cond: Vec<Cond> = serde_json::from_value(d["cond"].clone()).unwrap();
            assert_eq!(format!("{:?}", o.rows), format!("{rows:?}"), "입력 {k} 판 줄");
            assert_eq!(format!("{:?}", o.cond), format!("{cond:?}"), "입력 {k} 판 조건");
            same(k, "선", &o.lines, &d["lines"]);
            same(k, "돌파 알약", &o.pills, &d["pills"]);
            same(k, "표식", &[o.body.clone(), o.marks.clone()].concat(), &d["dirmk"]);
            same(k, "추세 veto", &o.veto, &d["veto"]);
            same(k, "오더블록", &[o.ob_body.clone(), o.ob_marks.clone()].concat(), &d["obfvg"]);
            // 12-14 «지지·저항·고통 띠 → 중간 굵은 선»: 원본의 레벨 띠(rx 0 · 칠 .22×op) → 가운데 2px 실선 · 레벨 점선(4,4) → 2px 실선 · 고통 띠 없음
            let notes: Vec<Value> = d["notes"].as_array().unwrap().iter().map(|e| {
                let n: Vec<f64> = e[1].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
                let c = e[2].as_str().unwrap().split('|').next().unwrap();
                if e[0] == "rect" && n.len() == 8 && n[4] == 0.0 && n[7] == 0.8 { serde_json::json!(["poly", [n[0], n[1] + n[3] / 2.0, n[0] + n[2], n[1] + n[3] / 2.0, n[5] / 0.22, 2.0], c]) }
                else if e[0] == "poly" && n.len() == 8 && n[6] == 4.0 && n[7] == 4.0 { serde_json::json!(["poly", [n[0], n[1], n[2], n[3], n[4], 2.0], e[2]]) }
                else { e.clone() }
            }).collect();
            same(k, "꼬리표 칸", &o.tags.v, &serde_json::json!(notes));
            assert!(o.tags.band.is_empty(), "입력 {k} 고통 띠는 안 그림");
            n_bd += d["band"].as_array().unwrap().len();
            let jy = d["curY"].as_f64().map(|y| (g.mt + 9.0).max((g.plot_bottom - 9.0).min(y)));
            assert!(match (o.tags.cur_y, jy) { (Some(a), Some(b)) => (a - b).abs() < 1e-9, (None, None) => true, _ => false }, "입력 {k} 현재가 꼬리표 {:?} vs {jy:?}", o.tags.cur_y);
            n_nt += o.tags.v.len();
            n_ob += o.ob_marks.len(); n_vt += o.veto.len();
            assert!(!prims(&o.body, Clip::Plot).is_empty() || o.body.is_empty());
        }
        assert!(n_ev > 200 && n_ob > 30 && n_vt > 100 && n_nt > 150 && n_lv > 200 && n_bd > 15, "{n_ev} {n_ob} {n_vt} {n_nt} {n_lv} {n_bd}");
    }

    /// veto 띠 면 = 두 선 사이 ∩ 플롯 [y0, y1] -- 면 조각 넓이 합 = 촘촘한 표본 넓이(기운 선 · 위·아래 경계를 넘는 칸 · 가운데 h 가 안 서는 칸)
    #[test]
    fn band_area() {
        let area = |v: &[Prim]| v.iter().map(|p| match p { Prim::Area { pts, base, .. } => pts.windows(2).map(|w| ((w[0][1] + w[1][1]) / 2.0 - base).abs() * (w[1][0] - w[0][0])).sum::<f64>(), _ => 0.0 }).sum::<f64>();
        for (u0, u1, l0, l1) in [([0.0, 10.0], [10.0, 30.0], [0.0, 50.0], [10.0, 40.0]), ([0.0, 5.0], [10.0, 44.0], [0.0, 30.0], [10.0, 47.0])] {
            let (y0, y1) = (20.0, 45.0);
            let mut out = vec![];
            band(u0, u1, l0, l1, y0, y1, Col::Muted, 0.14, 0, &mut out);
            let n = 100_000;
            let want: f64 = (0..n).map(|k| { let x = (k as f64 + 0.5) / n as f64; let (u, l) = (u0[1] + (u1[1] - u0[1]) * x, l0[1] + (l1[1] - l0[1]) * x); (l.min(y1) - u.max(y0)).max(0.0) * 10.0 / n as f64 }).sum();
            assert!((area(&out) - want).abs() < 1e-3, "{} vs {want}", area(&out));
        }
    }

    #[test]
    fn helpers() {
        assert_eq!((meas_dur(0.0), meas_dur(89.9), meas_dur(3600.0), meas_dur(5430.0), meas_dur(90_000.0), meas_dur(86_400.0)), ("0분".into(), "1분".into(), "1시간".into(), "1시간 31분".into(), "1일 1시간".into(), "1일".into()));
        // 뉴욕 개장: 2026-10-30(금) 13:30 UTC(서머타임) · 11-02(월) 14:30 UTC · 주말 없음 · 3월 둘째 일요일(2026-03-08) 앞 금요일 14:30 · 뒤 월요일 13:30
        assert_eq!(ny_opens(1_793_318_400, 1_793_750_400), vec![1_793_367_000, 1_793_629_800, 1_793_716_200]);
        assert_eq!(ny_opens(1_772_755_200, 1_773_100_800), vec![1_772_807_400, 1_773_063_000]);
        assert_eq!(rsi(&[1.0, 2.0, 1.0], 2)[1..], [100.0, 100.0 - 100.0 / 1.5]); // 둘째: 위 .25 · 아래 .5
        // RSI2 = 5종목 같은 기본값 · 미통과 꼬리 없음(12-09 MFE 확인)
        for a in ["eth", "btc", "soxl", "qqq", "spy"] { let p = par_base(a); assert!(p.rsi == LEGACY.rsi && !p.nt.contains(&"rsi2"), "{a}"); }
    }

    /// 이동평균·볼린저 = 원본 mcEma·mcSmma·mcBollinger·mcVwma 를 같은 입력(ovl_in.json 0번 c5 · volPre 흉내 30봉)으로 node 에서 돌린 값(1e-9)
    #[test]
    fn ma_js_parity() {
        let c5 = candles(&fx("ovl_in.json")[0]["c5"]);
        let tc: Vec<(f64, f64)> = c5.iter().map(|c| (c.time as f64, c.close)).collect();
        let t0 = c5[0].time as f64;
        let pre: Vec<[f64; 3]> = (0..30).map(|k| [t0 - 300.0 * (30 - k) as f64, 3000.0 + k as f64, 10.0 + k as f64]).collect();
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1.0);
        // (이름, 값, 개수, 첫, 가운데, 끝, 합) -- 볼린저 값 = 하단 + 2 × 중앙 + 3 × 상단
        let one = |nm: &str, v: Vec<(f64, f64)>, n: usize, pts: [(f64, f64); 3], sum: f64| {
            assert_eq!(v.len(), n, "{nm} 개수");
            for (t, x) in pts { assert!(near(val_at(&v, t).unwrap(), x), "{nm} {t}: {:?} vs {x}", val_at(&v, t)); }
            assert!(near(v.iter().map(|e| e.1).sum(), sum), "{nm} 합");
            assert_eq!(v[0].0, pts[0].0, "{nm} 첫 봉");
        };
        one("ema5", ema(&tc, 5), 2294, [(1793146800.0, 3004.442), (1793491200.0, 3058.532358551861), (1793835300.0, 3020.0542587937734)], 7433475.547482418);
        one("ema20", ema(&tc, 20), 2279, [(1793151300.0, 3002.5245000000004), (1793493300.0, 3056.0722641874486), (1793835300.0, 3019.130288830888)], 7388318.819506104);
        one("smma21", smma(&tc, 21), 2278, [(1793151600.0, 3002.6719047619044), (1793493600.0, 3057.3815982149263), (1793835300.0, 3021.0584653519913)], 7385103.370692947);
        one("smma50", smma(&tc, 50), 2249, [(1793160300.0, 3007.001800000001), (1793497800.0, 3076.848643915646), (1793835300.0, 3044.3464287310967)], 7296351.564992174);
        one("vwma", vwma(&vwma_rows(&c5, &pre, 1), 100), 2229, [(1793166300.0, 3014.281840903629), (1793500800.0, 3058.4168565121417), (1793835300.0, 3032.6128050397892)], 7237264.949595586);
        let bb: Vec<(f64, f64)> = bollinger(&tc, 20, 2.0).into_iter().map(|(t, b)| (t, b[0] + 2.0 * b[1] + 3.0 * b[2])).collect();
        one("bb", bb, 2279, [(1793151300.0, 2997.4629212934833 + 2.0 * 3002.5245 + 3.0 * 3007.5860787065167), (1793493300.0, 3051.3538522336253 + 2.0 * 3057.157 + 3.0 * 3062.960147766375),
                             (1793835300.0, 3013.7035388458016 + 2.0 * 3018.6075 + 3.0 * 3023.5114611541985)], 44414182.69685614);
        // 양성 대조: volPre 가 안 이어지면(한 봉 빈다) 첫 점이 69봉 → 99봉 뒤로
        assert_eq!(vwma(&vwma_rows(&c5, &pre[..29], 1), 100)[0].0, t0 + 99.0 * 300.0);
    }

    /// 묻기: 트렌드·스윙 60초 · 상황 1초 · 스윙은 모든 자산(주식도) · 상황은 ETH 만 · 하락의 결은 검정한 4코인만(주식 안 물음) · 스윙 실패 = 마지막 정상값
    #[test]
    fn poll() {
        let mut out = vec![];
        tick(1e6, false, "soxl", "", &mut out);
        assert_eq!(out, vec![Req::Get { kind: Kind::OvlTrend, url: "/api/trend?asset=soxl".into() }, Req::Get { kind: Kind::OvlSwing, url: "/api/swing-lines?asset=soxl&sw=1h.10,30m.20".into() },
                             Req::Get { kind: Kind::LiqAll, url: "/api/liq-tab?asset=all".into() }]);
        out.clear();
        tick(1e6 + 60e3, true, "eth", "", &mut out);
        tick(1e6 + 60e3, false, "eth", "", &mut out);
        tick(1e6 + 60.5e3, false, "eth", "", &mut out);
        assert_eq!(out.iter().map(|r| match r { Req::Get { url, .. } => url.as_str(), _ => "" }).collect::<Vec<_>>(), vec!["/api/trend?asset=eth", "/api/swing-lines?asset=eth", "/api/situation", "/api/trend-tex?asset=eth"]);
        on_get("OvlSwing", Some(r#"{"ok":true,"1h":{}}"#));
        on_get("OvlSwing", None);
        on_get("OvlSwing", Some(r#"{"ok":false}"#));
        on_get("OvlTrend", None);
        on_get("LiqAll", Some(r#"{"ok":true,"coins":{"eth":{"sigma_d":0.03}}}"#));
        on_get("LiqAll", Some(r#"{"ok":false}"#));
        on_get("LiqAll", None);
        ST.with(|s| { let s = s.borrow(); assert!(s.swing.as_ref().unwrap()["1h"].is_object()); assert_eq!(s.trend.as_ref().unwrap()["ok"], false); });
        reset();
        ST.with(|s| { let s = s.borrow(); assert!(s.swing.is_none() && s.trend.is_none() && s.all.as_ref().unwrap()["coins"]["eth"]["sigma_d"] == 0.03); }); // 코인 바꿈 = S.all 만 둔다
    }
}
