//! /api/footprint · /api/market-history · /api/footprint-week 응답 모양(읽는 칸만) + 숫자 글자(app.js 와 같은 반올림).
use serde::Deserialize;

/// /api/footprint 응답(app.js refreshFootprint 가 읽는 칸). 숫자 칸이 없으면 app.js 의 `Number(x) || 기본값` 과 같게 0.
#[derive(Deserialize, Clone, Default, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Footprint {
    #[serde(default)]
    pub bucket: f64,
    pub bars: Vec<FpBar>,
    #[serde(default)]
    pub bar_seconds: f64,
    #[serde(default)]
    pub whale_min_usd: f64,
    #[serde(default)]
    pub retail_max_usd: f64,
    #[serde(default)]
    pub full: bool,
}

#[derive(Deserialize, Clone, PartialEq, Debug)]
pub struct FpBar {
    pub time: i64,
    /// [가격, 매수, 매도, 고래 매수, 고래 매도, 리테일 매수, 리테일 매도] -- 차트는 앞 셋 · 레인·프로파일은 일곱 다
    pub levels: Vec<Vec<f64>>,
    /// 봉 안 누적 델타 [최저, 최고, 마감](서버 1초 체결 순서 -- 레인 꼬리)
    #[serde(default)]
    pub dhl: Option<Vec<f64>>,
    /// 2026-12-10 고래 주문 [가격, 명목 $, 매도 1/0](rtserve hub put_big · 주문 하나 = 같은 가격 되묶음 · ≥ 고래 하한) -- 고래 버블(marks::whale)
    #[serde(default)]
    pub big: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
pub struct MarketHistory {
    #[serde(default)]
    pub candles: Vec<Candle>,
}

/// /api/footprint-week (app.js maybeFetchFpWeek 가 읽는 칸 중 이 카드가 쓰는 것 -- oi 는 OI 레인 · volPre 는 VWMA)
#[derive(Deserialize)]
pub struct Week {
    #[serde(default)]
    pub candles: Vec<Candle>,
    #[serde(default)]
    pub bars: Vec<FpBar>,
    #[serde(default)]
    pub liq: Vec<LiqBar>,
    /// 신규계약 5분 [시각, ΔOI, …](fpWeek.oi)
    #[serde(default)]
    pub oi: Vec<Vec<f64>>,
    /// 1주일 첫 봉 앞 100시간 5분봉 [시각, 종가, 거래량](VWMA 100 이 1주일 첫 봉부터 서게 -- mcVwma)
    #[serde(default, rename = "volPre")]
    pub vol_pre: Vec<[f64; 3]>,
}

/// /api/liquidation-5m-history 응답(app.js refreshLiquidation5mSignal 3257 · 꼬리 3215) -- warmed_up 이 아니면 빈 목록
#[derive(Deserialize, Default)]
pub struct LiqHist {
    #[serde(default)]
    pub warmed_up: bool,
    #[serde(default)]
    pub bars: Vec<LiqBar>,
}

/// 5분 청산 한 봉(ts = ISO 시각 글자 · 금액 = 거래소 합 · okx = 그 봉을 OKX 가 봤나 · okx_detail·bybit·hl = 거래소 몫(있으면))
#[derive(Deserialize, Clone, Debug, PartialEq, Default)]
pub struct LiqBar {
    pub ts: String,
    #[serde(default, deserialize_with = "num")]
    pub long_usd: f64,
    #[serde(default, deserialize_with = "num")]
    pub short_usd: f64,
    #[serde(default, deserialize_with = "num")]
    pub events: f64,
    #[serde(default, deserialize_with = "de_truthy")]
    pub partial: bool,
    #[serde(default, deserialize_with = "de_truthy")]
    pub okx: bool,
    #[serde(default)]
    pub okx_detail: Option<LiqVenue>,
    #[serde(default)]
    pub bybit: Option<LiqVenue>,
    #[serde(default)]
    pub hl: Option<LiqVenue>,
}

#[derive(Deserialize, Clone, Debug, PartialEq, Default)]
pub struct LiqVenue {
    #[serde(default, deserialize_with = "num")]
    pub long_usd: f64,
    #[serde(default, deserialize_with = "num")]
    pub short_usd: f64,
    #[serde(default, deserialize_with = "num")]
    pub n: f64,
}

/// `Number(x) || 0`(null·글자·없음 → 0)
fn num<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
    let v = serde_json::Value::deserialize(d)?;
    Ok(match v { serde_json::Value::Number(n) => n.as_f64().unwrap_or(0.0), serde_json::Value::String(s) => s.trim().parse().unwrap_or(0.0), serde_json::Value::Bool(b) => b as u8 as f64, _ => 0.0 })
}
/// JS `!!x`
fn de_truthy<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> { Ok(truthy(&serde_json::Value::deserialize(d)?)) }

// ── JS 값 흉내(카드 모듈 공용) ──
/// JS 참·거짓 `!!v`(0·NaN·null·빈 글 = 거짓 · 빈 배열·객체 = 참 -- 자바스크립트 규칙, 파이썬과 다르다)
pub fn truthy(v: &serde_json::Value) -> bool {
    use serde_json::Value;
    match v { Value::Null => false, Value::Bool(b) => *b, Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0 && !x.is_nan()), Value::String(s) => !s.is_empty(), _ => true }
}
/// JS Number(v) -- 없음·null = 0 · 빈 글 = 0 · 못 읽는 글·배열·객체 = NaN
pub fn js_number(v: &serde_json::Value) -> f64 {
    use serde_json::Value;
    match v { Value::Number(n) => n.as_f64().unwrap_or(f64::NAN), Value::String(s) => { let s = s.trim(); if s.is_empty() { 0.0 } else { s.parse().unwrap_or(f64::NAN) } } Value::Bool(b) => *b as u8 as f64, Value::Null => 0.0, _ => f64::NAN }
}
/// 수면 그 값 · 아니면 NaN(글자 수도 NaN -- js_number 와 다르다)
pub fn num_or_nan(v: &serde_json::Value) -> f64 { v.as_f64().unwrap_or(f64::NAN) }
/// 수면 그 값 · 아니면 0(JS `x || 0` 중 수만 읽는 쪽)
pub fn num_or_0(v: &serde_json::Value) -> f64 { v.as_f64().unwrap_or(0.0) }

/// Date.parse(ISO 글자) → 초(내림). 받는 꼴: YYYY-MM-DDTHH:MM:SS[.fff][Z|±HH:MM] · 시간대 없으면 UTC 로 본다
// ponytail: JS 는 시간대 없는 날짜+시각을 지역 시각으로 읽는다 -- 서버 ts 는 늘 +00:00/Z 를 단다(fixture 도). 아니면 여기서 tz 를 받는다
pub fn iso_sec(s: &str) -> Option<i64> { iso_ms(s).map(|ms| (ms / 1000.0).floor() as i64) }
/// Date.parse(ISO)(밀리초 · 소수 초 그대로)
pub fn iso_ms(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    let n = |a: usize, l: usize| s.get(a..a + l)?.parse::<i64>().ok();
    if b.len() < 19 { return None; }
    let (y, mo, d, h, mi, se) = (n(0, 4)?, n(5, 2)?, n(8, 2)?, n(11, 2)?, n(14, 2)?, n(17, 2)?);
    let mut i = 19;
    let mut ms = 0.0;
    if b.get(i) == Some(&b'.') { let j = i + 1 + b[i + 1..].iter().take_while(|c| c.is_ascii_digit()).count(); ms = format!("0{}", &s[i..j]).parse::<f64>().ok()?.mul_add(1000.0, 1e-9).floor(); i = j; } // Date.parse = 밀리초까지(아래는 버림)
    let off = match b.get(i) { None | Some(b'Z') => 0, Some(&c) if c == b'+' || c == b'-' => { let v = n(i + 1, 2)? * 3600 + n(i + 4, 2)? * 60; if c == b'+' { v } else { -v } } _ => return None };
    Some((days_from_civil(y, mo, d) * 86_400 + h * 3600 + mi * 60 + se - off) as f64 * 1000.0 + ms)
}
/// new Date(sec*1000).toISOString()
pub fn iso_of(sec: i64) -> String {
    let (d, t) = (sec.div_euclid(86_400), sec.rem_euclid(86_400));
    let (y, m, dd) = civil_from_days(d);
    format!("{y:04}-{m:02}-{dd:02}T{:02}:{:02}:{:02}.000Z", t / 3600, t % 3600 / 60, t % 60)
}
// Howard Hinnant 날짜 식
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}
pub fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m, d)
}

#[derive(Deserialize, Clone, Copy, Debug, PartialEq, Default)]
pub struct Candle {
    pub time: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    /// 형성 중 봉. None = 키 없음(app.js Object.assign 이 덮지 않는다 -- view::tf_candles)
    #[serde(default)]
    pub partial: Option<bool>,
    #[serde(default)]
    pub volume: f64,
    /// 서버가 마감봉에 붙이는 SMA144(없으면 «아직 안 붙었다» -- feed::history_retry_due 의 증상)
    #[serde(default)]
    pub sma: Option<f64>,
    /// 추세 veto(server.py trend_veto_rows · 마감봉만): ATR144 · 측면 ±1/0 · 창에서 빠질 종가 · SMA 길이 · 밴드 배수 -- 차트 겹침(ovl.rs)
    #[serde(default)]
    pub atr: Option<f64>,
    #[serde(default)]
    pub veto: Option<f64>,
    #[serde(default)]
    pub drop: Option<f64>,
    #[serde(default)]
    pub vn: Option<f64>,
    #[serde(default)]
    pub vk: Option<f64>,
    /// 하루 VWAP · 거래량 가중 표준편차 · 누적 거래량(market_ctx.py -- 형성 봉 포함)
    #[serde(default)]
    pub vwap: Option<f64>,
    #[serde(default)]
    pub vsd: Option<f64>,
    #[serde(default)]
    pub vcum: Option<f64>,
    /// 시장 세션 VWAP(vsess 켬 -- 아시아·유럽·미국 개장부터 · sstart = 개장 시각 초 · sname = 세션 이름)
    #[serde(default)]
    pub svwap: Option<f64>,
    #[serde(default)]
    pub svsd: Option<f64>,
    #[serde(default)]
    pub svcum: Option<f64>,
    #[serde(default)]
    pub sstart: Option<f64>,
    /// SESS 의 몇째(글자를 두면 Copy 가 깨진다)
    #[serde(default, deserialize_with = "de_sess")]
    pub sname: Option<u8>,
}
/// 세션 이름(rtserve mhist.rs SESSIONS)
pub const SESS: [&str; 3] = ["아시아", "유럽", "미국"];
/// 모르는 이름 = None(원본 mcVwapOf 의 «세션»)
fn de_sess<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<u8>, D::Error> {
    Ok(Option::<String>::deserialize(d)?.and_then(|s| SESS.iter().position(|n| *n == s)).map(|k| k as u8))
}

impl Candle {
    pub fn partial(&self) -> bool { self.partial == Some(true) }
}

/// JS Number.prototype.toFixed(d) 그대로(rtui 의 유일한 판 -- 11-30 에 data·mt·dirs·ord 4벌을 합침):
/// NaN → "NaN" · ±∞ → "Infinity"/"-Infinity" · 음수 = "-" + |x| 의 결과(−0 은 음수가 아니라 "0.00" · −0.001 → "-0.00") ·
/// 정확히 반인 값은 큰 쪽(Rust `{:.N}` 은 짝수 쪽 -- 42.25 → "42.2" 대 JS "42.3").
// ponytail: |x| ≥ 1e21 이면 JS 는 지수 글자(String(x)) -- 화면 값(가격·금액·%)은 거기 못 미친다.
pub fn to_fixed(x: f64, d: usize) -> String {
    if x.is_nan() { return "NaN".into(); }
    if x.is_infinite() { return if x > 0.0 { "Infinity" } else { "-Infinity" }.into(); }
    let a = x.abs();
    let s = if maybe_tie(a, d) { round_exact_half_up(a, d) } else { format!("{a:.d$}") }; // 동점이 아니면 가장 가까운 쪽 = Rust 와 같다(매 장 수천 번 -- 긴 전개 생략)
    if x < 0.0 { format!("-{s}") } else { s }
}
/// a(≥ 0 · 유한)의 정확한 십진 전개를 d 자리에서 반올림 -- 다음 자리 ≥ 5 면 올림(정확한 전개라 동점도 올림 = JS). 1100 자리 = f64 전개 전부.
fn round_exact_half_up(a: f64, d: usize) -> String {
    let e = format!("{a:.1100}");
    let (ip, fp) = e.split_at(e.find('.').unwrap());
    let fp = &fp[1..];
    let mut digits: Vec<u8> = ip.bytes().chain(fp.bytes().take(d)).map(|b| b - b'0').collect();
    if fp.as_bytes()[d] >= b'5' {
        let mut i = digits.len();
        loop { if i == 0 { digits.insert(0, 1); break; } i -= 1; if digits[i] == 9 { digits[i] = 0; } else { digits[i] += 1; break; } }
    }
    let n = digits.len() - d;
    let s: String = digits.iter().map(|v| (b'0' + v) as char).collect();
    if d == 0 { s } else { format!("{}.{}", &s[..n], &s[n..]) }
}
/// |v|·10^d 가 정확히 «정수 + 0.5» 일 수 있나 -- 그런 수는 2^52 아래에서 곱해도 그대로 나오므로 소수 부분이 0.5 가 아니면 동점이 아니다
pub(crate) fn maybe_tie(v: f64, d: usize) -> bool {
    let y = v.abs() * 10f64.powi(d as i32);
    !(y < 1e15) || y - y.floor() == 0.5
}
/// Number(v.toFixed(d)) -- 동점이 아니면 글자를 거치지 않는다(반올림 방향은 동점 아닐 때 곱의 반올림과 같다 · k/10^d = 글 «k/10^d» 를 읽은 값)
pub fn fixed_num(v: f64, d: usize) -> f64 {
    if v == 0.0 { return 0.0; } // Number("0.00") = +0(−0 도)
    if maybe_tie(v, d) { return to_fixed(v, d).parse().unwrap(); }
    let m = 10f64.powi(d as i32);
    (v * m).round() / m
}

/// `Number(l[i]) || 0` -- 칸 배열이 짧거나 NaN 이면 0
pub fn lv(l: &[f64], i: usize) -> f64 {
    l.get(i).copied().filter(|v| !v.is_nan()).unwrap_or(0.0)
}

/// app.js 6840 fmtFootprintQty
pub fn fmt_qty(v: f64) -> String {
    if !(v > 0.0) { return String::new(); }
    if v >= 1e6 { return to_fixed(v / 1e6, if v >= 1e7 { 0 } else { 1 }) + "M"; }
    if v >= 1000.0 { return to_fixed(v / 1000.0, if v >= 10000.0 { 0 } else { 1 }) + "k"; }
    if v >= 100.0 { return to_fixed(v, 0); }
    to_fixed(v, 1)
}

#[cfg(test)]
mod t {
    /// 원본 JS 값(node `x.toFixed(d)` 로 뽑음 · 11-30) -- −0·작은 음수·NaN·∞·동점·큰 수
    #[test]
    fn to_fixed_matches_js() {
        for (x, d, js) in [(-0.0, 2, "0.00"), (-0.001, 2, "-0.00"), (0.0, 2, "0.00"), (-1.005, 2, "-1.00"), (f64::NAN, 2, "NaN"), (f64::INFINITY, 1, "Infinity"), (f64::NEG_INFINITY, 0, "-Infinity"),
                           (42.25, 1, "42.3"), (-42.25, 1, "-42.3"), (0.125, 2, "0.13"), (2.5, 0, "3"), (-2.5, 0, "-3"), (1000000000000000.1, 2, "1000000000000000.13"), (999.995, 2, "1000.00"),
                           (0.0005, 3, "0.001"), (100000000000000000000.0, 2, "100000000000000000000.00"), (-0.25, 1, "-0.3")] {
            assert_eq!(super::to_fixed(x, d), js, "{x} {d}");
        }
        assert!(super::fixed_num(-0.0, 2).is_sign_positive() && super::fixed_num(-0.001, 2).is_sign_negative()); // Number("0.00") = +0 · Number("-0.00") = −0
    }
    /// 빠른 길(maybe_tie · fixed_num) = 옛 1100 자리 전개 그대로
    #[test]
    fn to_fixed_fast_path() {
        fn slow(v: f64, d: usize) -> String {
            let exact = format!("{:.1100}", v.abs());
            let frac = &exact[exact.find('.').unwrap() + 1..];
            if frac[d..].starts_with('5') && frac[d + 1..].bytes().all(|b| b == b'0') {
                let m = 10f64.powi(d as i32);
                return format!("{}{:.*}", if v < 0.0 { "-" } else { "" }, d, ((v.abs() * m).floor() + 1.0) / m);
            }
            let s = format!("{:.d$}", v.abs()); // JS: 음수 = "-" + |v| 의 결과 · −0 은 음수가 아님
            if v < 0.0 { format!("-{s}") } else { s }
        }
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut vs = vec![42.25, -42.25, 0.05, -0.05, 0.15, 1.005, -0.04, -0.0, 0.0, 0.25, 2.5, -2.5, 1e14 + 0.5, 3e15, 1642.45, 1642.55, 0.125];
        for _ in 0..200_000 {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            let r = (x >> 11) as f64 / (1u64 << 53) as f64;
            vs.push((r - 0.5) * [1.0, 100.0, 5000.0, 1e7][(x % 4) as usize]);
            vs.push(((r * 20000.0).round() + 0.5) / [10.0, 100.0, 1000.0][(x % 3) as usize]); // 동점 근처
        }
        for &v in &vs {
            for d in 0..4 {
                assert_eq!(super::to_fixed(v, d), slow(v, d), "{v} {d}");
                let (a, b) = (super::fixed_num(v, d), slow(v, d).parse::<f64>().unwrap());
                assert!(a.to_bits() == b.to_bits(), "{v} {d}: {a} vs {b}");
            }
        }
    }
    use super::*;
    #[test]
    fn iso() {
        assert_eq!(iso_sec("2026-11-20T06:35:00+00:00"), Some(1_795_156_500));
        assert_eq!(iso_sec("2026-11-20T15:35:00.999+09:00"), Some(1_795_156_500));
        assert_eq!(iso_sec("2026-11-20T06:35:00Z"), Some(1_795_156_500));
        assert_eq!(iso_of(1_795_156_500), "2026-11-20T06:35:00.000Z");
        assert_eq!(iso_sec(&iso_of(951_782_400)), Some(951_782_400)); // 2000-02-29
    }
    #[test]
    fn fmt() {
        assert_eq!(to_fixed(42.25, 1), "42.3");
        assert_eq!(to_fixed(1777.45, 1), "1777.5"); // 1777.45 는 이진수로 1777.4500000000000455 → 위로
        assert_eq!(fmt_qty(0.0), "");
        assert_eq!(fmt_qty(99.95), "100.0"); // 이진 99.95000000000000284 → JS (99.95).toFixed(1) = "100.0"
        assert_eq!(fmt_qty(1234.0), "1.2k");
        assert_eq!(fmt_qty(12345.0), "12k");
        assert_eq!(fmt_qty(2.5e6), "2.5M");
    }
}
